from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, NamedTuple, cast

from dotenv import load_dotenv
from pydantic import Field, ValidationError, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import OCRPage, read_ocr_page

from ..full_book import (
    BookStage,
    Cancellation,
    ConsumedArtifactDependency,
    FullBookCancelled,
    provider_call_activity,
)
from ..progress import normalize_relative_path
from .corrective_vision import semantic_review_vision_evidence
from .glossary import GlossaryArtifact
from .models import (
    GlossaryEntry,
    StrictModel,
    TranslationReviewItem,
    TranslationReviewRequest,
    TranslationVisionEvidence,
    TranslatorProvenance,
    UsageMetadata,
)
from .openrouter import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_REASONING_CONFIG,
    DEFAULT_REVIEW_PROMPT_VERSION,
    INPUT_TOKEN_ESTIMATOR_VERSION,
    MAX_REQUEST_ITEMS,
    ModelPricePolicy,
    ModelReasoningCapability,
    OpenRouterSemanticReviewer,
    ReasoningConfig,
    RegionReviewOutcome,
    Severity,
    TranslationConfigurationError,
    TranslationContextError,
    TranslationLengthError,
    TranslationReviewBatchResult,
    TranslationSchemaError,
    resolve_model_price_policy,
    review_context_tokens,
)
from .receipts import persist_failed_calls
from .revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
    apply_translation_revisions,
)
from .scorecard import (
    CriticalSemanticError,
    CriticalSemanticErrorCategory,
    RegionTranslationScore,
    TranslationCriterion,
    TranslationDisposition,
    TranslationScorecard,
    audit_translation_scorecard,
    write_translation_scorecard,
)
from .workflow import (
    DEFAULT_MAX_API_CONCURRENCY,
    MAX_API_CONCURRENCY,
    TranslationArtifact,
    TranslationPacketError,
    _neighbor_text,
    _sha256_path,
    build_translation_request,
)

REVIEW_PACKET_MANIFEST_NAME = "packet.review-manifest.json"
_MISSING_DRAFT_ENGLISH = "[NO ENGLISH DRAFT]"
_JAPANESE_SCRIPT_PATTERN = re.compile(
    "["
    "\u3040-\u309f"
    "\u30a0-\u30fa"
    "\u30fc-\u30ff"
    "\u31f0-\u31ff"
    "\u3400-\u4dbf"
    "\u4e00-\u9fff"
    "\uf900-\ufaff"
    "\U00020000-\U0002fa1f"
    "]"
)
DEFAULT_MAX_REGIONS_PER_REVIEW_REQUEST = 8
_MAX_ARTIFACT_JSON_BYTES = 16 * 1024 * 1024
_MAX_CHUNK_ARTIFACT_JSON_BYTES = 4 * 1024 * 1024
_MAX_PACKET_MANIFEST_BYTES = 8 * 1024 * 1024
_MISSING_RESPONSE_COST_MESSAGE = (
    "OpenRouter response cost is required for every new reviewed chunk"
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


class TranslationReviewChunkArtifact(StrictModel):
    """One immediately persisted, strictly identified review response."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    source_image_sha256: Sha256
    source_request_sha256: Sha256
    chunk_request_sha256: Sha256
    zdr: bool
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    max_regions_per_review_request: Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)]
    source_region_ids: Annotated[list[str], Field(min_length=1)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    reviewed_at: datetime
    result: TranslationReviewBatchResult

    @field_validator("reviewed_at")
    @classmethod
    def chunk_timestamp_has_timezone(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("reviewed_at must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def chunk_identity_matches_result(self) -> TranslationReviewChunkArtifact:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("review chunk index must be smaller than chunk count")
        if len(self.source_region_ids) > self.max_regions_per_review_request:
            raise ValueError("review chunk exceeds its configured region limit")
        if len(self.source_region_ids) != len(set(self.source_region_ids)):
            raise ValueError("review chunk source region IDs must be unique")
        if self.source_region_ids != self.result.requested_region_ids:
            raise ValueError(
                "review chunk source region IDs must match the batch request"
            )
        returned = [outcome.region_id for outcome in self.result.outcomes]
        if returned != self.source_region_ids:
            raise ValueError(
                "review chunk outcomes must match source region IDs in exact order"
            )
        return self


class TranslationReviewChunkEvidence(StrictModel):
    """Exact provider and billing evidence for one merged review chunk."""

    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    chunk_request_sha256: Sha256
    artifact_path: Annotated[str, Field(min_length=1)]
    artifact_sha256: Sha256
    source_region_ids: Annotated[list[str], Field(min_length=1)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    response_id: str | None = None
    created: int | None = None
    provenance: TranslatorProvenance
    usage: UsageMetadata | None = None
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    cache_hit: bool

    @model_validator(mode="after")
    def evidence_path_is_deterministic_and_confined(
        self,
    ) -> TranslationReviewChunkEvidence:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("review chunk index must be smaller than chunk count")
        expected = (
            f".chunks/p{self.page_index + 1:04d}/"
            f"c{self.chunk_index + 1:04d}.review.json"
        )
        relative = PurePosixPath(self.artifact_path)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or self.artifact_path != expected
        ):
            raise ValueError(
                f"review chunk artifact_path must be the deterministic path {expected}"
            )
        return self


class TranslationReviewArtifact(StrictModel):
    """One strict page review merged from immediately persisted chunks."""

    schema_version: Literal[2] = 2
    document_id: Sha256
    source_image_sha256: Sha256
    source_request_sha256: Sha256
    review_request_sha256: Sha256
    zdr: bool
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    page_index: Annotated[int, Field(ge=0)]
    max_regions_per_review_request: Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)]
    source_region_ids: list[Annotated[str, Field(min_length=1)]]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    reviewed_at: datetime
    chunks: Annotated[list[TranslationReviewChunkEvidence], Field(min_length=1)]
    result: TranslationReviewBatchResult

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_has_timezone(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("reviewed_at must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def source_regions_match_chunks_and_result(self) -> TranslationReviewArtifact:
        if self.source_region_ids != self.result.requested_region_ids:
            raise ValueError(
                "review artifact source region IDs must match the batch request"
            )
        expected_indexes = list(range(len(self.chunks)))
        if [chunk.chunk_index for chunk in self.chunks] != expected_indexes:
            raise ValueError("review chunks must be unique and in exact chunk order")
        if any(chunk.chunk_count != len(self.chunks) for chunk in self.chunks):
            raise ValueError("review chunk_count must equal the evidence count")
        if any(chunk.page_index != self.page_index for chunk in self.chunks):
            raise ValueError("review chunks must belong to the aggregate page")
        merged_ids = [
            region_id for chunk in self.chunks for region_id in chunk.source_region_ids
        ]
        if merged_ids != self.source_region_ids:
            raise ValueError(
                "review chunk region IDs must merge to exact page source order"
            )
        estimated = sum(chunk.estimated_cost for chunk in self.chunks)
        if not math.isclose(
            self.estimated_cost, estimated, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("review estimated_cost must equal the chunk estimate sum")
        expected_usage = _sum_usage_metadata([chunk.usage for chunk in self.chunks])
        if self.result.usage != expected_usage:
            raise ValueError("review usage must equal the exact chunk usage sum")
        expected_cost = _sum_optional_floats([chunk.cost for chunk in self.chunks])
        if not _optional_floats_match(self.result.cost, expected_cost):
            raise ValueError("review cost must equal the exact chunk cost sum")
        expected_latency = _sum_optional_floats(
            [chunk.latency_seconds for chunk in self.chunks]
        )
        if not _optional_floats_match(self.result.latency_seconds, expected_latency):
            raise ValueError("review latency must equal the exact chunk latency sum")
        first_provenance = self.chunks[0].provenance
        expected_provenance = (
            first_provenance
            if all(chunk.provenance == first_provenance for chunk in self.chunks[1:])
            else TranslatorProvenance(
                requested_model=self.model,
                resolved_model="mixed",
                provider=None,
                prompt_version=self.prompt_version,
            )
        )
        if self.result.provenance != expected_provenance:
            raise ValueError(
                "review provenance must preserve exact per-chunk provider evidence"
            )
        expected_response_id = (
            self.chunks[0].response_id if len(self.chunks) == 1 else None
        )
        expected_created = self.chunks[0].created if len(self.chunks) == 1 else None
        if (
            self.result.response_id != expected_response_id
            or self.result.created != expected_created
        ):
            raise ValueError(
                "review response identity is only defined for a single chunk"
            )
        return self


class PacketReviewPage(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    source_ocr_sha256: Sha256
    source_translation_sha256: Sha256
    review_request_sha256: Sha256
    review_path: Annotated[str, Field(min_length=1)]
    review_sha256: Sha256
    revision_path: Annotated[str, Field(min_length=1)]
    revision_sha256: Sha256
    reviewed_translation_path: Annotated[str, Field(min_length=1)]
    reviewed_translation_sha256: Sha256
    scorecard_path: Annotated[str, Field(min_length=1)]
    scorecard_sha256: Sha256
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = ()
    region_count: Annotated[int, Field(gt=0)]
    accepted: Annotated[int, Field(ge=0)]
    revised: Annotated[int, Field(ge=0)]
    needs_review: Annotated[int, Field(ge=0)]
    false_positive: Annotated[int, Field(ge=0)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    cache_hit: bool

    @model_validator(mode="after")
    def validate_page_record(self) -> PacketReviewPage:
        for field_name, suffix in (
            ("review_path", "review"),
            ("revision_path", "revisions"),
            ("reviewed_translation_path", "reviewed"),
            ("scorecard_path", "scorecard"),
        ):
            value: str = getattr(self, field_name)
            relative = PurePosixPath(value)
            expected = f"p{self.page_index + 1:04d}.{suffix}.json"
            if relative.is_absolute() or ".." in relative.parts or value != expected:
                raise ValueError(
                    f"{field_name} must be the deterministic relative path {expected}"
                )
        dispositions = self.accepted + self.revised + self.needs_review
        if dispositions + self.false_positive != self.region_count:
            raise ValueError(
                "reviewed dispositions must cover every scored region once"
            )
        if self.cache_hit and self.actual_cost is not None:
            raise ValueError("cached review pages must not record a new actual cost")
        if not self.cache_hit and self.actual_cost is None:
            raise ValueError("new review pages must record their actual response cost")
        return self


class _ReviewPageFailure(StrictModel):
    schema_version: Literal[1] = 1
    review_request_sha256: Sha256
    review_sha256: Sha256
    reason: Literal["missing_response_cost"]


class TranslationReviewPacketManifest(StrictModel):
    schema_version: Literal[1, 2] = 2
    document_id: Sha256
    glossary_version: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    zdr: bool
    pages: Annotated[list[PacketReviewPage], Field(min_length=1)]
    cache_hits: Annotated[int, Field(ge=0)]
    needs_review: Annotated[int, Field(ge=0)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def validate_packet_totals(self) -> TranslationReviewPacketManifest:
        page_indexes = [page.page_index for page in self.pages]
        if page_indexes != sorted(set(page_indexes)):
            raise ValueError("review pages must be unique and in document order")
        expected_hits = sum(page.cache_hit for page in self.pages)
        if self.cache_hits != expected_hits:
            raise ValueError("review cache_hits must equal the cached page count")
        unresolved = sum(page.needs_review for page in self.pages)
        if self.needs_review != unresolved:
            raise ValueError("review needs_review must equal the unresolved page sum")
        estimated = sum(page.estimated_cost for page in self.pages)
        if not math.isclose(
            self.estimated_cost, estimated, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("review estimated_cost must equal the page estimate sum")
        if self.cache_hits == len(self.pages):
            if self.actual_cost is not None:
                raise ValueError(
                    "an all-cached review packet must have null actual_cost"
                )
        else:
            actual = sum(
                page.actual_cost for page in self.pages if page.actual_cost is not None
            )
            if self.actual_cost is None or not math.isclose(
                self.actual_cost, actual, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("review actual_cost must equal the new page cost sum")
        return self


def read_translation_review_packet_manifest(
    path: Path,
) -> TranslationReviewPacketManifest:
    """Read a bounded, strict semantic review packet manifest."""

    manifest_path = Path(path)
    with manifest_path.open("rb") as stream:
        payload = stream.read(_MAX_PACKET_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_PACKET_MANIFEST_BYTES:
        raise ValueError(
            f"review packet manifest exceeds {_MAX_PACKET_MANIFEST_BYTES} bytes"
        )
    return TranslationReviewPacketManifest.model_validate_json(payload)


class _PagePaths(NamedTuple):
    review: Path
    revision: Path
    reviewed: Path
    scorecard: Path


class _EffectiveReview(NamedTuple):
    disposition: TranslationDisposition
    severity: Severity
    rationale: str | None
    resolved_existing_correction: bool = False


def review_translation_packet(
    ocr_paths: Sequence[Path],
    translation_paths: Sequence[Path],
    *,
    output_dir: Path,
    glossary: GlossaryArtifact,
    model: str,
    context_ocr_paths: Sequence[Path] = (),
    prompt_version: str = DEFAULT_REVIEW_PROMPT_VERSION,
    zdr: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_api_concurrency: int = DEFAULT_MAX_API_CONCURRENCY,
    max_regions_per_review_request: int = DEFAULT_MAX_REGIONS_PER_REVIEW_REQUEST,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    reasoning_capability: ModelReasoningCapability | None = None,
    request_context_limit_tokens: int | None = None,
    allow_unpriced_model: bool = False,
    price_policy: ModelPricePolicy | None = None,
    vision_evidence_paths: Mapping[int, Path] | None = None,
    cancellation: Cancellation | None = None,
    dependency_root: Path | None = None,
) -> TranslationReviewPacketManifest:
    """Review one translated packet into revisions, reviewed pages and scorecards.

    ``context_ocr_paths`` supplies halo-only OCR pages. ``vision_evidence_paths``
    optionally supplies one strict, dedicated crop-vision report per page; its
    findings enter the reviewer request, so the normal page-complete revision
    and scorecard producers remain authoritative.

    ``cancellation`` is a cooperative stop signal. An already-submitted review
    request settles and persists its chunk artifact; no further region chunk is
    dispatched once the signal is observed, and the packet then raises
    `FullBookCancelled` instead of reporting a settled batch.
    """

    targets = [Path(path) for path in ocr_paths]
    drafts = [Path(path) for path in translation_paths]
    if not targets:
        raise ValueError("at least one OCR page is required")
    if len(targets) != len(drafts):
        raise ValueError("each OCR page requires exactly one translation artifact")
    if (
        not isinstance(max_api_concurrency, int)
        or isinstance(max_api_concurrency, bool)
        or max_api_concurrency < 1
        or max_api_concurrency > MAX_API_CONCURRENCY
    ):
        raise ValueError(
            "max_api_concurrency must be an integer between 1 and "
            f"{MAX_API_CONCURRENCY}"
        )
    if (
        not isinstance(max_regions_per_review_request, int)
        or isinstance(max_regions_per_review_request, bool)
        or max_regions_per_review_request < 1
        or max_regions_per_review_request > MAX_REQUEST_ITEMS
    ):
        raise ValueError(
            "max_regions_per_review_request must be an integer between 1 and "
            f"{MAX_REQUEST_ITEMS}"
        )

    pages = [read_ocr_page(path) for path in targets]
    artifacts_in = [_read_translation_artifact(path) for path in drafts]
    document_ids = {page.document_id for page in pages}
    if len(document_ids) != 1:
        raise ValueError("packet OCR pages must belong to one document")
    document_id = pages[0].document_id
    if glossary.document_id != document_id:
        raise ValueError("glossary document_id must match the packet OCR document")
    page_indexes = [page.page_index for page in pages]
    if len(page_indexes) != len(set(page_indexes)):
        raise ValueError("packet OCR page indexes must be unique")
    if page_indexes != sorted(page_indexes):
        raise ValueError("packet OCR pages must be supplied in document order")
    evidence_paths = {
        int(page_index): Path(path)
        for page_index, path in (vision_evidence_paths or {}).items()
    }
    unknown_evidence_pages = sorted(set(evidence_paths) - set(page_indexes))
    if unknown_evidence_pages:
        raise ValueError(
            "vision evidence references unreviewed page indexes: "
            f"{unknown_evidence_pages}"
        )
    vision_evidence = {
        page.page_index: semantic_review_vision_evidence(
            evidence_paths[page.page_index],
            document_id=page.document_id,
            page_index=page.page_index,
            source_image_sha256=page.source_image_sha256,
        )
        for page in pages
        if page.page_index in evidence_paths
    }

    context_pages: dict[int, OCRPage] = {}
    for path in context_ocr_paths:
        halo = read_ocr_page(Path(path))
        if halo.document_id != document_id:
            raise ValueError("context OCR pages must belong to the reviewed document")
        if halo.page_index in context_pages:
            raise ValueError("context OCR page indexes must be unique")
        context_pages[halo.page_index] = halo
    context_path_by_index = {
        page.page_index: Path(path) for page, path in zip(pages, targets, strict=True)
    }
    context_path_by_index.update(
        {read_ocr_page(Path(path)).page_index: Path(path) for path in context_ocr_paths}
    )
    resolved_dependency_root = (
        Path(dependency_root).expanduser().resolve()
        if dependency_root is not None
        else Path(
            os.path.commonpath(
                [
                    str(Path(path).expanduser().resolve().parent)
                    for path in [*targets, *context_ocr_paths]
                ]
            )
        )
    )
    for page in pages:
        context_pages[page.page_index] = page
    dependencies_by_page = {
        page.page_index: tuple(
            ConsumedArtifactDependency(
                prerequisite_page_index=neighbor,
                required_stage=BookStage.OCR,
                artifact_path=_relative_dependency_path(
                    context_path_by_index[neighbor], resolved_dependency_root
                ),
                artifact_sha256=_sha256_path(context_path_by_index[neighbor]),
            )
            for neighbor in (page.page_index - 1, page.page_index + 1)
            if neighbor in context_path_by_index
        )
        for page in pages
    }

    effective_price_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    )
    requests = [
        _build_review_request(
            page,
            artifact,
            glossary=glossary,
            neighbors=context_pages,
            vision_evidence=vision_evidence.get(page.page_index, []),
        )
        for page, artifact in zip(pages, artifacts_in, strict=True)
    ]
    chunk_requests = [
        _context_bound_review_chunks(
            _split_review_request(
                request,
                max_regions_per_review_request,
                glossary=glossary,
            ),
            prompt_version=prompt_version,
            max_output_tokens=max_output_tokens,
            request_context_limit_tokens=request_context_limit_tokens,
        )
        for request in requests
    ]
    request_hashes = [
        _review_request_sha256(
            request,
            artifact=artifact,
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            max_regions_per_review_request=max_regions_per_review_request,
            price_policy=effective_price_policy,
            reasoning=reasoning,
            request_context_limit_tokens=request_context_limit_tokens,
            consumed_dependencies=dependencies_by_page[request.context.page_index],
            effective_glossary_bindings=[
                (item.region_id, chunk.glossary)
                for chunk in page_chunks
                for item in chunk.items
                if chunk.glossary != request.glossary
            ],
        )
        for request, page_chunks, artifact in zip(
            requests, chunk_requests, artifacts_in, strict=True
        )
    ]
    chunk_hashes = [
        [
            _review_chunk_request_sha256(
                request,
                artifact=artifacts_in[page_index],
                chunk_index=chunk_index,
                chunk_count=len(page_chunks),
                model=model,
                prompt_version=prompt_version,
                zdr=zdr,
                max_output_tokens=max_output_tokens,
                max_regions_per_review_request=max_regions_per_review_request,
                price_policy=effective_price_policy,
                reasoning=reasoning,
                request_context_limit_tokens=request_context_limit_tokens,
                consumed_dependencies=dependencies_by_page[request.context.page_index],
            )
            for chunk_index, request in enumerate(page_chunks)
        ]
        for page_index, page_chunks in enumerate(chunk_requests)
    ]
    destination = Path(output_dir)
    paths = [_page_paths(destination, page.page_index) for page in pages]
    chunk_paths = [
        [
            _review_chunk_path(destination, page.page_index, chunk_index)
            for chunk_index in range(len(page_chunks))
        ]
        for page, page_chunks in zip(pages, chunk_requests, strict=True)
    ]
    reviews: list[TranslationReviewArtifact | None] = [
        _cached_review(page_paths.review, artifact, request_sha256)
        for page_paths, artifact, request_sha256 in zip(
            paths, artifacts_in, request_hashes, strict=True
        )
    ]
    aggregate_misses = [index for index, review in enumerate(reviews) if review is None]
    for index, review in enumerate(reviews):
        if review is None:
            continue
        if review.result.cost is None:
            raise TranslationSchemaError(
                "cached page review has no response cost and requires explicit "
                f"resolution: {paths[index].review}",
                model_response=False,
            )
        failure = _matching_page_failure(paths[index].review, review)
        if failure is not None:
            raise TranslationConfigurationError(
                "cached page review is marked as a failed billed response and "
                f"requires explicit resolution: {paths[index].review} "
                f"({failure.reason})"
            )

    chunk_artifacts: list[list[TranslationReviewChunkArtifact | None]] = [
        [None] * len(page_chunks) for page_chunks in chunk_requests
    ]
    chunk_cache_hits: list[list[bool]] = [
        [False] * len(page_chunks) for page_chunks in chunk_requests
    ]
    missing_chunks: list[tuple[int, int]] = []
    for page_index in aggregate_misses:
        for chunk_index, chunk_path in enumerate(chunk_paths[page_index]):
            cached = _cached_review_chunk(
                chunk_path,
                artifact=artifacts_in[page_index],
                request=chunk_requests[page_index][chunk_index],
                chunk_request_sha256=chunk_hashes[page_index][chunk_index],
                page_index=pages[page_index].page_index,
                chunk_index=chunk_index,
                chunk_count=len(chunk_requests[page_index]),
                max_regions_per_review_request=max_regions_per_review_request,
                model=model,
                prompt_version=prompt_version,
                zdr=zdr,
            )
            if cached is None:
                missing_chunks.append((page_index, chunk_index))
                continue
            if cached.result.cost is None:
                raise TranslationConfigurationError(
                    "cached review chunk has no response cost and requires explicit "
                    f"resolution: {chunk_path}"
                )
            chunk_artifacts[page_index][chunk_index] = cached
            chunk_cache_hits[page_index][chunk_index] = True

    estimates = [0.0] * len(pages)
    actual_costs: list[float | None] = [None] * len(pages)
    page_had_new_chunks = [False] * len(pages)
    page_errors: dict[int, Exception] = {}
    if missing_chunks:
        load_dotenv(override=False)
        with ExitStack() as stack:

            def _open_reviewer() -> OpenRouterSemanticReviewer:
                return stack.enter_context(
                    OpenRouterSemanticReviewer(
                        model=model,
                        prompt_version=prompt_version,
                        zdr=zdr,
                        max_tokens=max_output_tokens,
                        allow_unpriced_model=allow_unpriced_model,
                        price_policy=price_policy,
                        reasoning=reasoning,
                        reasoning_capability=reasoning_capability,
                        request_context_limit_tokens=request_context_limit_tokens,
                    )
                )

            reviewer = _open_reviewer()
            chunk_estimates: dict[tuple[int, int], float] = {}
            for page_index, chunk_index in missing_chunks:
                estimate = reviewer.estimate_review_cost(
                    chunk_requests[page_index][chunk_index]
                )
                chunk_estimates[(page_index, chunk_index)] = estimate
                estimates[page_index] += estimate

            worker_count = min(max_api_concurrency, len(missing_chunks))
            reviewers = [reviewer]
            reviewers.extend(_open_reviewer() for _ in range(worker_count - 1))
            pending = iter(missing_chunks)
            lock = threading.Lock()
            blocked = False

            cancelled = False

            def _drain_pending(worker: OpenRouterSemanticReviewer) -> None:
                nonlocal blocked, cancelled
                while True:
                    with lock:
                        if blocked:
                            return
                        # Never dequeue another region chunk after the signal.
                        if cancellation is not None and cancellation.is_cancelled():
                            cancelled = True
                            blocked = True
                            return
                        work = next(pending, None)
                    if work is None:
                        return
                    page_index, chunk_index = work
                    request = chunk_requests[page_index][chunk_index]
                    try:
                        try:
                            result = _review_with_bisection(
                                worker,
                                request,
                                cancellation=cancellation,
                                page_index=pages[page_index].page_index,
                                chunk_index=chunk_index,
                                chunk_count=len(chunk_requests[page_index]),
                            )
                        finally:
                            # A paid response stays accountable even when the
                            # chunk it paid for never settles.
                            _file_billed_failures(
                                chunk_paths[page_index][chunk_index],
                                page=pages[page_index],
                                chunk_index=chunk_index,
                                chunk_count=len(chunk_requests[page_index]),
                                request_sha256=chunk_hashes[page_index][chunk_index],
                                reviewer=worker,
                            )
                        chunk_artifact = _review_chunk_artifact(
                            pages[page_index],
                            artifacts_in[page_index],
                            chunk_request_sha256=chunk_hashes[page_index][chunk_index],
                            request=request,
                            chunk_index=chunk_index,
                            chunk_count=len(chunk_requests[page_index]),
                            max_regions_per_review_request=(
                                max_regions_per_review_request
                            ),
                            model=model,
                            prompt_version=prompt_version,
                            zdr=zdr,
                            estimated_cost=chunk_estimates[work],
                            result=result,
                        )
                        atomic_write_json(
                            chunk_paths[page_index][chunk_index], chunk_artifact
                        )
                    except Exception as error:  # noqa: BLE001 - isolate page failure
                        with lock:
                            page_errors.setdefault(page_index, error)
                            blocked = True
                        return
                    with lock:
                        chunk_artifacts[page_index][chunk_index] = chunk_artifact
                        page_had_new_chunks[page_index] = True
                        if result.cost is None:
                            blocked = True

            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="origami-review",
            ) as executor:
                worker_futures = [
                    executor.submit(_drain_pending, worker) for worker in reviewers
                ]
            for worker_future in worker_futures:
                worker_future.result()
            if cancelled and not page_errors:
                # A real page failure is evidence and still wins below.
                raise FullBookCancelled(
                    "packet review stopped before submitting more requests"
                )

            for page_index, chunk_index in missing_chunks:
                chunk_artifact = chunk_artifacts[page_index][chunk_index]
                if chunk_artifact is None:
                    continue
                cost = chunk_artifact.result.cost
                if cost is None:
                    page_errors[page_index] = TranslationSchemaError(
                        _MISSING_RESPONSE_COST_MESSAGE
                    )
                    continue
                current = actual_costs[page_index]
                actual_costs[page_index] = cost if current is None else current + cost

    for page_index in aggregate_misses:
        page_chunks = chunk_artifacts[page_index]
        if any(chunk is None for chunk in page_chunks):
            continue
        complete_chunks = [chunk for chunk in page_chunks if chunk is not None]
        review = _merge_review_chunks(
            pages[page_index],
            artifacts_in[page_index],
            review_request_sha256=request_hashes[page_index],
            max_regions_per_review_request=max_regions_per_review_request,
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            destination=destination,
            chunk_request_sha256s=chunk_hashes[page_index],
            chunks=complete_chunks,
            cache_hits=chunk_cache_hits[page_index],
        )
        atomic_write_json(paths[page_index].review, review)
        reviews[page_index] = review
        if review.result.cost is None:
            _write_page_failure(paths[page_index].review, review)
            page_errors[page_index] = TranslationSchemaError(
                _MISSING_RESPONSE_COST_MESSAGE
            )

    if page_errors:
        ordered_failures = [
            (pages[index].page_index, page_errors[index])
            for index in sorted(page_errors)
        ]
        if len(ordered_failures) == 1:
            raise ordered_failures[0][1]
        raise TranslationPacketError(ordered_failures)

    page_records: list[PacketReviewPage] = []
    for index, page in enumerate(pages):
        review = reviews[index]
        if review is None:  # pragma: no cover - guarded by the miss loop
            raise RuntimeError("packet review did not produce every page artifact")
        outcomes = review.result.outcomes
        current_english = {
            result.region_id: result.english
            for result in artifacts_in[index].result.results
        }
        effective = [
            _effective_review(
                outcome,
                current_english=current_english[outcome.region_id],
            )
            for outcome in outcomes
        ]
        _finalize_page(
            review,
            effective,
            translation_path=drafts[index],
            page_paths=paths[index],
        )
        counts = Counter(entry.disposition for entry in effective)
        page_records.append(
            PacketReviewPage(
                page_index=page.page_index,
                source_ocr_sha256=_sha256_path(targets[index]),
                source_translation_sha256=_sha256_path(drafts[index]),
                review_request_sha256=review.review_request_sha256,
                consumed_dependencies=dependencies_by_page[page.page_index],
                review_path=paths[index].review.name,
                review_sha256=_sha256_path(paths[index].review),
                revision_path=paths[index].revision.name,
                revision_sha256=_sha256_path(paths[index].revision),
                reviewed_translation_path=paths[index].reviewed.name,
                reviewed_translation_sha256=_sha256_path(paths[index].reviewed),
                scorecard_path=paths[index].scorecard.name,
                scorecard_sha256=_sha256_path(paths[index].scorecard),
                region_count=len(outcomes),
                accepted=counts["accepted"],
                revised=counts["revised"],
                needs_review=counts["needs_review"],
                false_positive=counts["false_positive"],
                estimated_cost=estimates[index],
                actual_cost=actual_costs[index],
                cache_hit=not page_had_new_chunks[index],
            )
        )

    manifest = TranslationReviewPacketManifest(
        document_id=document_id,
        glossary_version=glossary.glossary_version,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        pages=page_records,
        cache_hits=sum(record.cache_hit for record in page_records),
        needs_review=sum(record.needs_review for record in page_records),
        estimated_cost=sum(estimates),
        actual_cost=(
            None
            if not any(page_had_new_chunks)
            else sum(cost for cost in actual_costs if cost is not None)
        ),
    )
    atomic_write_json(destination / REVIEW_PACKET_MANIFEST_NAME, manifest)
    return manifest


def _page_paths(destination: Path, page_index: int) -> _PagePaths:
    stem = f"p{page_index + 1:04d}"
    return _PagePaths(
        review=destination / f"{stem}.review.json",
        revision=destination / f"{stem}.revisions.json",
        reviewed=destination / f"{stem}.reviewed.json",
        scorecard=destination / f"{stem}.scorecard.json",
    )


def _read_translation_artifact(path: Path) -> TranslationArtifact:
    with Path(path).open("rb") as stream:
        payload = stream.read(_MAX_ARTIFACT_JSON_BYTES + 1)
    if len(payload) > _MAX_ARTIFACT_JSON_BYTES:
        raise ValueError(
            f"translation artifact exceeds {_MAX_ARTIFACT_JSON_BYTES} bytes: {path}"
        )
    return TranslationArtifact.model_validate_json(payload)


def _build_review_request(
    page: OCRPage,
    artifact: TranslationArtifact,
    *,
    glossary: GlossaryArtifact,
    neighbors: dict[int, OCRPage],
    vision_evidence: Sequence[TranslationVisionEvidence] = (),
) -> TranslationReviewRequest:
    """Rebuild the translated request and pair every region with its draft English."""

    preceding = neighbors.get(page.page_index - 1)
    following = neighbors.get(page.page_index + 1)
    source_request = build_translation_request(
        page,
        glossary=glossary.accepted_entries,
        preceding_text=[] if preceding is None else _neighbor_text(preceding),
        following_text=[] if following is None else _neighbor_text(following),
    )
    if artifact.document_id != page.document_id or (
        artifact.source_image_sha256 != page.source_image_sha256
        or artifact.page_index != page.page_index
    ):
        raise TranslationConfigurationError(
            "translation artifact does not describe OCR page "
            f"{page.page_index + 1} of this document"
        )
    source_items = {item.region_id: item for item in source_request.items}
    if list(source_items) != artifact.source_region_ids:
        raise TranslationConfigurationError(
            "translation artifact regions do not match their OCR source on page "
            f"{page.page_index + 1}"
        )

    results = {result.region_id: result for result in artifact.result.results}
    items: list[TranslationReviewItem] = []
    for region_id, source_item in source_items.items():
        result = results[region_id]
        if result.source_text != source_item.source_text:
            raise TranslationConfigurationError(
                f"translated source text for region {region_id} no longer matches OCR"
            )
        if result.preserve_tokens != source_item.preserve_tokens:
            raise TranslationConfigurationError(
                f"translated preserve tokens for region {region_id} no longer match OCR"
            )
        draft_english = (
            _MISSING_DRAFT_ENGLISH if result.english is None else result.english
        )
        absent_tokens = (
            []
            if result.english is None
            else [
                token
                for token in source_item.preserve_tokens
                if token not in result.english
            ]
        )
        draft_reasons = []
        if result.review_reason is not None:
            draft_reasons.append(result.review_reason)
        if result.english is None:
            draft_reasons.append("translation produced no English draft")
        if absent_tokens:
            draft_reasons.append(
                "draft omits preserve tokens: " + ", ".join(absent_tokens)
            )
        draft_needs_review = bool(
            result.needs_review or result.english is None or absent_tokens
        )
        items.append(
            TranslationReviewItem(
                region_id=region_id,
                source_text=source_item.source_text,
                draft_english=draft_english,
                preserve_tokens=source_item.preserve_tokens,
                reading_order=source_item.reading_order,
                layout=source_item.layout,
                draft_confidence=result.confidence,
                draft_needs_review=draft_needs_review,
                draft_review_reason=(
                    "; ".join(dict.fromkeys(draft_reasons))
                    if draft_needs_review
                    else None
                ),
            )
        )
    return TranslationReviewRequest(
        items=items,
        context=source_request.context,
        vision_evidence=list(vision_evidence),
        glossary=glossary.accepted_entries,
    )


def _split_review_request(
    request: TranslationReviewRequest,
    max_regions: int,
    *,
    glossary: GlossaryArtifact,
) -> list[TranslationReviewRequest]:
    """Split ordered items without sharing glossary exclusions across regions."""

    items_by_region = {item.region_id: item for item in request.items}
    page_index = request.context.page_index
    for override in glossary.overrides_for_page(page_index):
        if override.region_id not in items_by_region:
            raise ValueError(
                "glossary applicability override targets a missing OCR region on "
                f"page {page_index}: {override.region_id!r}"
            )

    chunks: list[TranslationReviewRequest] = []
    for start in range(0, len(request.items), max_regions):
        base_items = request.items[start : start + max_regions]
        group_items: list[TranslationReviewItem] = []
        group_glossary: list[GlossaryEntry] | None = None
        for item in base_items:
            item_glossary = glossary.applicable_entries(
                page_index=page_index,
                region_id=item.region_id,
                source_text=item.source_text,
            )
            if group_items and item_glossary != group_glossary:
                region_ids = {group.region_id for group in group_items}
                chunks.append(
                    TranslationReviewRequest(
                        items=group_items,
                        context=request.context,
                        glossary=group_glossary or [],
                        vision_evidence=[
                            evidence
                            for evidence in request.vision_evidence
                            if evidence.region_id in region_ids
                        ],
                    )
                )
                group_items = []
            group_items.append(item)
            group_glossary = item_glossary

        region_ids = {group.region_id for group in group_items}
        chunks.append(
            TranslationReviewRequest(
                items=group_items,
                context=request.context,
                glossary=group_glossary or [],
                vision_evidence=[
                    evidence
                    for evidence in request.vision_evidence
                    if evidence.region_id in region_ids
                ],
            )
        )
    return chunks


def _context_bound_review_chunks(
    chunks: Sequence[TranslationReviewRequest],
    *,
    prompt_version: str,
    max_output_tokens: int,
    request_context_limit_tokens: int | None,
) -> list[TranslationReviewRequest]:
    """Rechunk review groups until each planned request fits its context window."""

    if request_context_limit_tokens is None:
        return list(chunks)
    planned: list[TranslationReviewRequest] = []
    for chunk in chunks:
        planned.extend(
            _fit_review_chunk(
                chunk,
                prompt_version=prompt_version,
                max_output_tokens=max_output_tokens,
                request_context_limit_tokens=request_context_limit_tokens,
            )
        )
    return planned


def _fit_review_chunk(
    request: TranslationReviewRequest,
    *,
    prompt_version: str,
    max_output_tokens: int,
    request_context_limit_tokens: int,
) -> list[TranslationReviewRequest]:
    planned_tokens = review_context_tokens(request, prompt_version=prompt_version)
    if planned_tokens + max_output_tokens <= request_context_limit_tokens:
        return [request]
    if len(request.items) == 1:
        raise TranslationContextError.for_indivisible_region(
            stage="semantic review",
            region_id=request.items[0].region_id,
            page_number=request.context.page_index + 1,
            planned_input_tokens=planned_tokens,
            configured_output_tokens=max_output_tokens,
            context_limit_tokens=request_context_limit_tokens,
            estimator_version=INPUT_TOKEN_ESTIMATOR_VERSION,
        )
    split_at = len(request.items) // 2
    return [
        fitted
        for items in (request.items[:split_at], request.items[split_at:])
        for fitted in _fit_review_chunk(
            _review_subrequest(request, items),
            prompt_version=prompt_version,
            max_output_tokens=max_output_tokens,
            request_context_limit_tokens=request_context_limit_tokens,
        )
    ]


def _review_chunk_path(destination: Path, page_index: int, chunk_index: int) -> Path:
    root = Path(destination).resolve()
    candidate = (
        Path(destination)
        / ".chunks"
        / f"p{page_index + 1:04d}"
        / f"c{chunk_index + 1:04d}.review.json"
    )
    if not candidate.resolve(strict=False).is_relative_to(root):
        raise TranslationConfigurationError(
            f"review chunk path escapes the output directory: {candidate}"
        )
    return candidate


def _file_billed_failures(
    chunk_path: Path,
    *,
    page: OCRPage,
    chunk_index: int,
    chunk_count: int,
    request_sha256: str,
    reviewer: OpenRouterSemanticReviewer,
) -> None:
    """File a receipt for every billed response this reviewer rejected.

    The reviewer is drained per chunk, in dispatch order, so a response a
    narrower retry absorbed is still counted against the exact chunk request
    that paid for it.
    """

    persist_failed_calls(
        chunk_path,
        kind="review",
        document_id=page.document_id,
        page_index=page.page_index,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        request_sha256=request_sha256,
        failures=reviewer.drain_billed_failures(),
    )


def _review_request_sha256(
    request: TranslationReviewRequest,
    *,
    artifact: TranslationArtifact,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_output_tokens: int,
    max_regions_per_review_request: int,
    price_policy: ModelPricePolicy,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    request_context_limit_tokens: int | None = None,
    effective_glossary_bindings: Sequence[tuple[str, Sequence[GlossaryEntry]]] = (),
    consumed_dependencies: Sequence[ConsumedArtifactDependency] = (),
) -> str:
    """Digest every input that can change the review, its routing, or its price.

    A reasoning control equal to the historical dispatch default and an absent
    context limit contribute nothing, so already-reviewed pages keep the request
    identities their artifacts record.
    """

    privacy: dict[str, object] = {
        "max_input_price_per_million_tokens": (
            price_policy.input_usd_per_million_tokens
        ),
        "max_output_price_per_million_tokens": (
            price_policy.output_usd_per_million_tokens
        ),
        "max_output_tokens": max_output_tokens,
        "plugins": False,
        "provider_sort": "throughput",
        "tools": False,
        "zdr": zdr,
    }
    if not reasoning.is_dispatch_default:
        privacy["reasoning"] = reasoning.identity()
    if request_context_limit_tokens is not None:
        privacy["input_token_estimator_version"] = INPUT_TOKEN_ESTIMATOR_VERSION
        privacy["request_context_limit_tokens"] = request_context_limit_tokens
    payload = {
        "max_regions_per_review_request": max_regions_per_review_request,
        "model": model,
        "privacy": privacy,
        "prompt_version": prompt_version,
        "request": request.model_dump(mode="json"),
        "source_identity": {
            "document_id": artifact.document_id,
            "source_image_sha256": artifact.source_image_sha256,
            "source_request_sha256": artifact.request_sha256,
        },
    }
    if consumed_dependencies:
        payload["consumed_dependencies"] = [
            dependency.model_dump(mode="json") for dependency in consumed_dependencies
        ]
    if effective_glossary_bindings:
        payload["effective_glossary_bindings"] = [
            {
                "glossary": [
                    entry.model_dump(mode="json") for entry in effective_glossary
                ],
                "region_id": region_id,
            }
            for region_id, effective_glossary in effective_glossary_bindings
        ]
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _review_chunk_request_sha256(
    request: TranslationReviewRequest,
    *,
    artifact: TranslationArtifact,
    chunk_index: int,
    chunk_count: int,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_output_tokens: int,
    max_regions_per_review_request: int,
    price_policy: ModelPricePolicy,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    request_context_limit_tokens: int | None = None,
    consumed_dependencies: Sequence[ConsumedArtifactDependency] = (),
) -> str:
    page_like_request_sha256 = _review_request_sha256(
        request,
        artifact=artifact,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_output_tokens=max_output_tokens,
        max_regions_per_review_request=max_regions_per_review_request,
        price_policy=price_policy,
        reasoning=reasoning,
        request_context_limit_tokens=request_context_limit_tokens,
        consumed_dependencies=consumed_dependencies,
    )
    canonical = json.dumps(
        {
            "chunk_count": chunk_count,
            "chunk_index": chunk_index,
            "request_sha256": page_like_request_sha256,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _review_with_bisection(
    reviewer: OpenRouterSemanticReviewer,
    request: TranslationReviewRequest,
    *,
    cancellation: Cancellation | None = None,
    page_index: int = 0,
    chunk_index: int = 0,
    chunk_count: int = 1,
) -> TranslationReviewBatchResult:
    """Retry length or coverage-limited review as smaller exact-ID requests."""

    try:
        with provider_call_activity(
            cancellation,
            stage=BookStage.REVISE,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            model=getattr(reviewer, "model", "unreported"),
            region_count=len(request.items),
        ):
            return reviewer.review(request)
    except TranslationLengthError:
        if len(request.items) == 1:
            raise
    except TranslationContextError:
        # The provider refused the exact request for context length before
        # generating anything; retry narrower groups without truncating text.
        if len(request.items) == 1:
            raise
    except TranslationSchemaError as exc:
        recoverable = "Structured review region IDs do not match request" in str(
            exc
        ) or "duplicate region IDs" in str(exc)
        if len(request.items) == 1 or not recoverable:
            raise
    split_at = len(request.items) // 2
    results = [
        _review_with_bisection(
            reviewer,
            _review_subrequest(request, items),
            cancellation=cancellation,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
        )
        for items in (request.items[:split_at], request.items[split_at:])
    ]
    provenance = results[0].provenance
    providers: set[str] = set()
    for result in results:
        provider = result.provenance.provider or "unreported"
        if provider.startswith("mixed[") and provider.endswith("]"):
            providers.update(provider[6:-1].split(","))
        else:
            providers.add(provider)
    ordered_providers = sorted(providers)
    if len(ordered_providers) > 1:
        provenance = provenance.model_copy(
            update={"provider": "mixed[" + ",".join(ordered_providers) + "]"}
        )
    usage = _summed_review_usage(results)
    return TranslationReviewBatchResult(
        requested_region_ids=[
            region_id for result in results for region_id in result.requested_region_ids
        ],
        outcomes=[outcome for result in results for outcome in result.outcomes],
        provenance=provenance,
        usage=usage,
        cost=(
            None
            if any(result.cost is None for result in results)
            else sum(cast(float, result.cost) for result in results)
        ),
        latency_seconds=(
            None
            if any(result.latency_seconds is None for result in results)
            else sum(cast(float, result.latency_seconds) for result in results)
        ),
    )


def _review_subrequest(
    request: TranslationReviewRequest,
    items: list[TranslationReviewItem],
) -> TranslationReviewRequest:
    region_ids = {item.region_id for item in items}
    return TranslationReviewRequest(
        items=items,
        context=request.context,
        glossary=request.glossary,
        vision_evidence=[
            evidence
            for evidence in request.vision_evidence
            if evidence.region_id in region_ids
        ],
    )


def _summed_review_usage(
    results: list[TranslationReviewBatchResult],
) -> UsageMetadata | None:
    if any(result.usage is None for result in results):
        return None

    def total(field: str) -> int | None:
        values = [
            cast(int | None, getattr(cast(UsageMetadata, result.usage), field))
            for result in results
        ]
        return (
            None
            if any(value is None for value in values)
            else sum(cast(int, value) for value in values)
        )

    return UsageMetadata(
        requests=total("requests"),
        prompt_tokens=total("prompt_tokens"),
        completion_tokens=total("completion_tokens"),
        reasoning_tokens=total("reasoning_tokens"),
        total_tokens=total("total_tokens"),
        cost=None,
    )


def _review_chunk_artifact(
    page: OCRPage,
    artifact: TranslationArtifact,
    *,
    request: TranslationReviewRequest,
    chunk_request_sha256: str,
    chunk_index: int,
    chunk_count: int,
    max_regions_per_review_request: int,
    model: str,
    prompt_version: str,
    zdr: bool,
    estimated_cost: float,
    result: TranslationReviewBatchResult,
) -> TranslationReviewChunkArtifact:
    expected = [item.region_id for item in request.items]
    _validate_review_result(result, expected)
    return TranslationReviewChunkArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        source_request_sha256=artifact.request_sha256,
        chunk_request_sha256=chunk_request_sha256,
        zdr=zdr,
        model=model,
        prompt_version=prompt_version,
        page_index=page.page_index,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        max_regions_per_review_request=max_regions_per_review_request,
        source_region_ids=expected,
        estimated_cost=estimated_cost,
        reviewed_at=_utc_now(),
        result=result,
    )


def _validate_review_result(
    result: TranslationReviewBatchResult, expected: list[str]
) -> None:
    requested = list(result.requested_region_ids)
    returned = [outcome.region_id for outcome in result.outcomes]
    duplicates = sorted(
        region_id for region_id, count in Counter(returned).items() if count > 1
    )
    if duplicates:
        raise TranslationSchemaError(
            f"review chunk contains duplicate region IDs: {duplicates}"
        )
    if requested != expected or returned != expected:
        missing = sorted(set(expected) - set(returned))
        extra = sorted(set(returned) - set(expected))
        details: list[str] = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        if not details:
            details.append("region order differs from the request")
        raise TranslationSchemaError(
            "review chunk does not match its exact request: " + ", ".join(details)
        )


def read_translation_review_chunk_artifact(
    path: Path,
) -> TranslationReviewChunkArtifact:
    """Read one bounded, strictly validated review chunk."""

    chunk_path = Path(path)
    with chunk_path.open("rb") as stream:
        payload = stream.read(_MAX_CHUNK_ARTIFACT_JSON_BYTES + 1)
    if len(payload) > _MAX_CHUNK_ARTIFACT_JSON_BYTES:
        raise ValueError(
            f"review chunk exceeds {_MAX_CHUNK_ARTIFACT_JSON_BYTES} bytes: {chunk_path}"
        )
    return TranslationReviewChunkArtifact.model_validate_json(payload)


def _cached_review_chunk(
    destination: Path,
    *,
    artifact: TranslationArtifact,
    request: TranslationReviewRequest,
    chunk_request_sha256: str,
    page_index: int,
    chunk_index: int,
    chunk_count: int,
    max_regions_per_review_request: int,
    model: str,
    prompt_version: str,
    zdr: bool,
) -> TranslationReviewChunkArtifact | None:
    if not destination.is_file():
        return None
    existing = read_translation_review_chunk_artifact(destination)
    expected_region_ids = [item.region_id for item in request.items]
    if (
        existing.chunk_request_sha256 == chunk_request_sha256
        and existing.source_request_sha256 == artifact.request_sha256
        and existing.document_id == artifact.document_id
        and existing.source_image_sha256 == artifact.source_image_sha256
        and existing.page_index == page_index
        and existing.chunk_index == chunk_index
        and existing.chunk_count == chunk_count
        and existing.max_regions_per_review_request == max_regions_per_review_request
        and existing.model == model
        and existing.prompt_version == prompt_version
        and existing.zdr == zdr
        and existing.source_region_ids == expected_region_ids
    ):
        return existing
    return None


def _sum_optional_floats(values: Sequence[float | None]) -> float | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _optional_floats_match(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def _sum_optional_ints(values: Sequence[int | None]) -> int | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _sum_usage_metadata(
    usages: Sequence[UsageMetadata | None],
) -> UsageMetadata | None:
    if any(usage is None for usage in usages):
        return None
    complete = [usage for usage in usages if usage is not None]
    return UsageMetadata(
        requests=_sum_optional_ints([usage.requests for usage in complete]),
        prompt_tokens=_sum_optional_ints([usage.prompt_tokens for usage in complete]),
        completion_tokens=_sum_optional_ints(
            [usage.completion_tokens for usage in complete]
        ),
        reasoning_tokens=_sum_optional_ints(
            [usage.reasoning_tokens for usage in complete]
        ),
        total_tokens=_sum_optional_ints([usage.total_tokens for usage in complete]),
        cost=_sum_optional_floats([usage.cost for usage in complete]),
    )


def _sum_review_usage(
    chunks: Sequence[TranslationReviewChunkArtifact],
) -> UsageMetadata | None:
    return _sum_usage_metadata([chunk.result.usage for chunk in chunks])


def _aggregate_review_provenance(
    chunks: Sequence[TranslationReviewChunkArtifact],
    *,
    requested_model: str,
    prompt_version: str,
) -> TranslatorProvenance:
    first = chunks[0].result.provenance
    if all(chunk.result.provenance == first for chunk in chunks[1:]):
        return first
    return TranslatorProvenance(
        requested_model=requested_model,
        resolved_model="mixed",
        provider=None,
        prompt_version=prompt_version,
    )


def _merge_review_chunks(
    page: OCRPage,
    artifact: TranslationArtifact,
    *,
    review_request_sha256: str,
    max_regions_per_review_request: int,
    model: str,
    prompt_version: str,
    zdr: bool,
    destination: Path,
    chunk_request_sha256s: Sequence[str],
    chunks: Sequence[TranslationReviewChunkArtifact],
    cache_hits: Sequence[bool],
) -> TranslationReviewArtifact:
    if not chunks:
        raise TranslationSchemaError(
            "a page review requires at least one chunk", model_response=False
        )
    if len(chunks) != len(cache_hits) or len(chunks) != len(chunk_request_sha256s):
        raise TranslationSchemaError(
            "review chunk evidence does not cover every chunk exactly once",
            model_response=False,
        )
    expected_indexes = list(range(len(chunks)))
    if [chunk.chunk_index for chunk in chunks] != expected_indexes:
        raise TranslationSchemaError(
            "review chunks must be unique and in exact chunk order",
            model_response=False,
        )
    expected_ids = list(artifact.source_region_ids)
    returned_ids = [
        region_id for chunk in chunks for region_id in chunk.source_region_ids
    ]
    duplicates = sorted(
        region_id for region_id, count in Counter(returned_ids).items() if count > 1
    )
    if duplicates:
        raise TranslationSchemaError(
            f"merged review chunks contain duplicate region IDs: {duplicates}",
            model_response=False,
        )
    if returned_ids != expected_ids:
        missing = sorted(set(expected_ids) - set(returned_ids))
        extra = sorted(set(returned_ids) - set(expected_ids))
        details = []
        if missing:
            details.append(f"missing={missing}")
        if extra:
            details.append(f"extra={extra}")
        if not details:
            details.append("region order differs from the page")
        raise TranslationSchemaError(
            "merged review chunks do not match the page: " + ", ".join(details),
            model_response=False,
        )

    evidence: list[TranslationReviewChunkEvidence] = []
    for chunk_index, (chunk, expected_sha256, cache_hit) in enumerate(
        zip(chunks, chunk_request_sha256s, cache_hits, strict=True)
    ):
        if (
            chunk.document_id != page.document_id
            or chunk.source_image_sha256 != page.source_image_sha256
            or chunk.source_request_sha256 != artifact.request_sha256
            or chunk.page_index != page.page_index
            or chunk.chunk_count != len(chunks)
            or chunk.chunk_request_sha256 != expected_sha256
            or chunk.max_regions_per_review_request != max_regions_per_review_request
            or chunk.model != model
            or chunk.prompt_version != prompt_version
            or chunk.zdr != zdr
        ):
            raise TranslationSchemaError(
                f"review chunk {chunk_index + 1} does not match its page identity",
                model_response=False,
            )
        chunk_path = _review_chunk_path(destination, page.page_index, chunk_index)
        evidence.append(
            TranslationReviewChunkEvidence(
                page_index=page.page_index,
                chunk_index=chunk_index,
                chunk_count=len(chunks),
                chunk_request_sha256=chunk.chunk_request_sha256,
                artifact_path=chunk_path.relative_to(destination).as_posix(),
                artifact_sha256=_sha256_path(chunk_path),
                source_region_ids=list(chunk.source_region_ids),
                estimated_cost=chunk.estimated_cost,
                response_id=chunk.result.response_id,
                created=chunk.result.created,
                provenance=chunk.result.provenance,
                usage=chunk.result.usage,
                cost=chunk.result.cost,
                latency_seconds=chunk.result.latency_seconds,
                cache_hit=cache_hit,
            )
        )

    outcomes = [outcome for chunk in chunks for outcome in chunk.result.outcomes]
    aggregate_result = TranslationReviewBatchResult(
        requested_region_ids=expected_ids,
        outcomes=outcomes,
        response_id=chunks[0].result.response_id if len(chunks) == 1 else None,
        created=chunks[0].result.created if len(chunks) == 1 else None,
        provenance=_aggregate_review_provenance(
            chunks, requested_model=model, prompt_version=prompt_version
        ),
        usage=_sum_review_usage(chunks),
        cost=_sum_optional_floats([chunk.result.cost for chunk in chunks]),
        latency_seconds=_sum_optional_floats(
            [chunk.result.latency_seconds for chunk in chunks]
        ),
    )
    return TranslationReviewArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        source_request_sha256=artifact.request_sha256,
        review_request_sha256=review_request_sha256,
        zdr=zdr,
        model=model,
        prompt_version=prompt_version,
        page_index=page.page_index,
        max_regions_per_review_request=max_regions_per_review_request,
        source_region_ids=expected_ids,
        estimated_cost=sum(chunk.estimated_cost for chunk in chunks),
        reviewed_at=max(chunk.reviewed_at for chunk in chunks),
        chunks=evidence,
        result=aggregate_result,
    )


def _cached_review(
    destination: Path,
    artifact: TranslationArtifact,
    review_request_sha256: str,
) -> TranslationReviewArtifact | None:
    if not destination.is_file():
        return None
    try:
        existing = read_translation_review_artifact(destination)
    except (UnicodeDecodeError, ValidationError):
        return None
    if (
        existing.review_request_sha256 == review_request_sha256
        and existing.source_request_sha256 == artifact.request_sha256
        and existing.document_id == artifact.document_id
        and existing.source_image_sha256 == artifact.source_image_sha256
        and existing.page_index == artifact.page_index
    ):
        return existing
    return None


def read_translation_review_artifact(path: Path) -> TranslationReviewArtifact:
    """Read one bounded, strictly validated raw page review."""

    with Path(path).open("rb") as stream:
        payload = stream.read(_MAX_ARTIFACT_JSON_BYTES + 1)
    if len(payload) > _MAX_ARTIFACT_JSON_BYTES:
        raise ValueError(
            f"page review exceeds {_MAX_ARTIFACT_JSON_BYTES} bytes: {path}"
        )
    return TranslationReviewArtifact.model_validate_json(payload)


def _page_failure_path(review_path: Path) -> Path:
    return review_path.with_suffix(".failure.json")


def _write_page_failure(review_path: Path, review: TranslationReviewArtifact) -> None:
    atomic_write_json(
        _page_failure_path(review_path),
        _ReviewPageFailure(
            review_request_sha256=review.review_request_sha256,
            review_sha256=_sha256_path(review_path),
            reason="missing_response_cost",
        ),
    )


def _matching_page_failure(
    review_path: Path, review: TranslationReviewArtifact
) -> _ReviewPageFailure | None:
    failure_path = _page_failure_path(review_path)
    if not failure_path.is_file():
        return None
    failure = _ReviewPageFailure.model_validate_json(
        failure_path.read_text(encoding="utf-8")
    )
    if (
        failure.review_request_sha256 == review.review_request_sha256
        and failure.review_sha256 == _sha256_path(review_path)
    ):
        return failure
    return None


def _normalize_critical_errors(
    errors: Sequence[CriticalSemanticError],
) -> list[CriticalSemanticError]:
    """Merge same-category model findings without discarding distinct evidence."""

    descriptions_by_category: dict[CriticalSemanticErrorCategory, list[str]] = {}
    for error in errors:
        descriptions = descriptions_by_category.setdefault(error.category, [])
        if error.description not in descriptions:
            descriptions.append(error.description)
    return [
        CriticalSemanticError(
            category=category,
            description="; ".join(descriptions),
        )
        for category, descriptions in descriptions_by_category.items()
    ]


def _effective_review(
    outcome: RegionReviewOutcome,
    *,
    current_english: str | None,
) -> _EffectiveReview:
    """Keep real failures blocking, but clear an already-applied exact correction."""

    candidate_english = outcome.corrected_english or current_english
    if candidate_english is not None and _JAPANESE_SCRIPT_PATTERN.search(
        candidate_english
    ):
        return _EffectiveReview(
            "needs_review",
            "critical",
            "English output still contains Japanese script",
        )
    corrected = outcome.corrected_english
    if (
        corrected is not None
        and current_english is not None
        and corrected.strip() == current_english.strip()
        and outcome.disposition == "needs_review"
    ):
        return _EffectiveReview("accepted", "info", None, True)
    critical_errors = _normalize_critical_errors(outcome.critical_errors)
    if critical_errors:
        return _EffectiveReview(
            "needs_review",
            "critical",
            outcome.rationale
            or "; ".join(
                f"{error.category}: {error.description}" for error in critical_errors
            ),
        )
    failed = outcome.failed_criteria()
    if failed:
        return _EffectiveReview(
            "needs_review",
            outcome.severity if outcome.severity in {"error", "critical"} else "error",
            outcome.rationale or "failed review criteria: " + ", ".join(failed),
        )
    if outcome.disposition == "accepted":
        return _EffectiveReview("accepted", "info", None)
    rationale = outcome.rationale
    if rationale is None:
        raise TranslationSchemaError(
            f"reviewed region {outcome.region_id} records no rationale"
        )
    if outcome.severity == "critical":
        return _EffectiveReview("needs_review", "critical", rationale)
    return _EffectiveReview(outcome.disposition, outcome.severity, rationale)


def _revision_file(
    review: TranslationReviewArtifact,
    effective: Sequence[_EffectiveReview],
) -> TranslationRevisionFile:
    accepted_region_ids: list[str] = []
    revisions: list[TranslationRevisionEntry] = []
    for outcome, entry in zip(review.result.outcomes, effective, strict=True):
        if entry.disposition == "accepted" or entry.rationale is None:
            accepted_region_ids.append(outcome.region_id)
            continue
        revisions.append(
            TranslationRevisionEntry(
                region_id=outcome.region_id,
                english=outcome.corrected_english,
                disposition=entry.disposition,
                severity=entry.severity,
                category=outcome.category,
                rationale=entry.rationale,
            )
        )
    return TranslationRevisionFile(
        source_request_sha256=review.source_request_sha256,
        reviewer_model=review.result.provenance.resolved_model,
        reviewer_provider=review.result.provenance.provider,
        accepted_region_ids=accepted_region_ids,
        revisions=revisions,
    )


def _effective_criterion(
    criterion: TranslationCriterion,
    effective: _EffectiveReview,
) -> TranslationCriterion:
    if effective.resolved_existing_correction and criterion.status == "fail":
        return TranslationCriterion(
            status="pass",
            notes="The reviewer's exact correction was already present.",
        )
    return criterion


def _relative_dependency_path(path: Path, root: Path | None) -> str:
    if root is None:
        raise ValueError("dependency_root is required")
    resolved_root = Path(root).expanduser().resolve()
    resolved = Path(path).expanduser().resolve()
    try:
        return normalize_relative_path(resolved.relative_to(resolved_root).as_posix())
    except ValueError as error:
        raise ValueError(f"context dependency escapes its run root: {path}") from error


def _scorecard(
    review: TranslationReviewArtifact,
    effective: Sequence[_EffectiveReview],
) -> TranslationScorecard:
    regions = [
        RegionTranslationScore(
            region_id=outcome.region_id,
            source_meaning_preserved=_effective_criterion(
                outcome.source_meaning_preserved, entry
            ),
            fold_type_and_direction=_effective_criterion(
                outcome.fold_type_and_direction, entry
            ),
            reference_point_or_edge=_effective_criterion(
                outcome.reference_point_or_edge, entry
            ),
            layer_repetition_and_symmetry=_effective_criterion(
                outcome.layer_repetition_and_symmetry, entry
            ),
            measurements_and_labels_preserved=_effective_criterion(
                outcome.measurements_and_labels_preserved, entry
            ),
            terminology_consistency=_effective_criterion(
                outcome.terminology_consistency, entry
            ),
            natural_concise_english=_effective_criterion(
                outcome.natural_concise_english, entry
            ),
            safe_region_length=_effective_criterion(outcome.safe_region_length, entry),
            critical_errors=(
                []
                if entry.resolved_existing_correction
                else _normalize_critical_errors(outcome.critical_errors)
            ),
            disposition=entry.disposition,
            notes=outcome.notes,
        )
        for outcome, entry in zip(review.result.outcomes, effective, strict=True)
    ]
    return TranslationScorecard(
        document_id=review.document_id,
        source_image_sha256=review.source_image_sha256,
        source_request_sha256=review.source_request_sha256,
        page_index=review.page_index,
        requested_region_ids=list(review.result.requested_region_ids),
        regions=regions,
        reviewer=f"{review.result.provenance.resolved_model} ({review.prompt_version})",
        reviewed_at=review.reviewed_at,
    )


def _finalize_page(
    review: TranslationReviewArtifact,
    effective: Sequence[_EffectiveReview],
    *,
    translation_path: Path,
    page_paths: _PagePaths,
) -> None:
    """Apply one page's revisions and audit its scorecard before recording it."""

    atomic_write_json(page_paths.revision, _revision_file(review, effective))
    reviewed = apply_translation_revisions(
        translation_path, page_paths.revision, page_paths.reviewed
    )
    scorecard = _scorecard(review, effective)
    audit_translation_scorecard(reviewed, scorecard)
    write_translation_scorecard(page_paths.scorecard, scorecard)
