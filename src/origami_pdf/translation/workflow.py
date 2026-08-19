from __future__ import annotations

import base64
import hashlib
import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, cast, overload

from dotenv import load_dotenv
from pydantic import Field, JsonValue, ValidationError, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import OCRPage, OCRRegion, read_ocr_page

from ..full_book import (
    BookStage,
    Cancellation,
    ConsumedArtifactDependency,
    FullBookCancelled,
    provider_call_activity,
)
from ..progress import normalize_relative_path
from .cache import translation_cache_key
from .glossary import GlossaryApplicabilityOverride, GlossaryArtifact
from .models import (
    GlossaryEntry,
    StrictModel,
    TranslationBatchResult,
    TranslationContext,
    TranslationItem,
    TranslationLayoutHint,
    TranslationRequest,
    TranslatorProvenance,
    UsageMetadata,
)
from .openrouter import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_REASONING_CONFIG,
    INPUT_TOKEN_ESTIMATOR_VERSION,
    MAX_REQUEST_ITEMS,
    ModelPricePolicy,
    ModelReasoningCapability,
    OpenRouterTranslator,
    ReasoningConfig,
    TranslationConfigurationError,
    TranslationContextError,
    TranslationError,
    TranslationHTTPError,
    TranslationLengthError,
    TranslationRouteUnavailableError,
    TranslationSchemaError,
    TranslationTransientProviderError,
    resolve_model_price_policy,
    translation_context_tokens,
)
from .receipts import persist_failed_calls

_IMAGE_MEDIA_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_LATIN_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]+(?:[./_-][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_MEASUREMENT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*\s*(?:cm|mm|m|°)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
_STRUCTURAL_NUMBER_CONTEXT = re.compile(
    r"(?:第\s*)?\d+(?:[、,]\d+)*(?=\s*(?:図|年|等分|回|段|倍|度))"
)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_NEIGHBOR_TEXT_ITEMS = 64
_MAX_NEIGHBOR_TEXT_UTF8_BYTES = 16 * 1024
_MAX_PACKET_MANIFEST_BYTES = 8 * 1024 * 1024
_MISSING_RESPONSE_COST_MESSAGE = (
    "OpenRouter response cost is required for every new packet page"
)
DEFAULT_MAX_API_CONCURRENCY = 1
MAX_API_CONCURRENCY = 128
DEFAULT_MAX_REGIONS_PER_REQUEST = 20
_MAX_TRANSLATION_ARTIFACT_BYTES = 32 * 1024 * 1024
_MAX_TRANSLATION_CHUNK_ARTIFACT_BYTES = 16 * 1024 * 1024
TRANSLATION_PACKET_MANIFEST_NAME = "packet.translation-manifest.json"


class TranslationFallbackError(TranslationError):
    """Both the primary and configured fallback models failed one request."""

    def __init__(
        self,
        *,
        primary_model: str,
        primary_error: TranslationError,
        fallback_model: str,
        fallback_error: TranslationError,
    ) -> None:
        self.primary_model = primary_model
        self.primary_error = primary_error
        self.fallback_model = fallback_model
        self.fallback_error = fallback_error
        primary_detail = str(primary_error).strip() or type(primary_error).__name__
        fallback_detail = str(fallback_error).strip() or type(fallback_error).__name__
        super().__init__(
            f"primary model {primary_model!r} failed with "
            f"{type(primary_error).__name__}: {primary_detail}; "
            f"fallback model {fallback_model!r} failed with "
            f"{type(fallback_error).__name__}: {fallback_detail}"
        )


class TranslationPacketError(TranslationError):
    """Deterministic aggregate error for a packet run with several failed pages."""

    def __init__(self, page_failures: Sequence[tuple[int, Exception]]) -> None:
        self.page_failures = tuple(page_failures)
        summary = "; ".join(
            f"page {page_index + 1}: {type(error).__name__}: {error}"
            for page_index, error in self.page_failures
        )
        super().__init__(f"{len(self.page_failures)} packet pages failed: {summary}")


class TranslationChunkEvidence(StrictModel):
    schema_version: Literal[1] = 1
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    request_sha256: Sha256
    source_region_ids: Annotated[
        list[Annotated[str, Field(min_length=1)]], Field(min_length=1)
    ]
    provenance: TranslatorProvenance
    response_id: str | None = None
    created: int | None = None
    usage: UsageMetadata | None = None
    #: The pre-dispatch estimate this exact chunk request was dispatched under.
    #: `None` means no estimate was persisted, never that the estimate was zero.
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None


class TranslationChunkArtifact(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    source_image_sha256: Sha256
    page_request_sha256: Sha256
    request_sha256: Sha256
    zdr: bool
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    page_index: Annotated[int, Field(ge=0)]
    chunk_index: Annotated[int, Field(ge=0)]
    chunk_count: Annotated[int, Field(ge=1)]
    max_regions_per_request: (
        Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)] | None
    ) = None
    source_region_ids: Annotated[
        list[Annotated[str, Field(min_length=1)]], Field(min_length=1)
    ]
    #: The estimate computed immediately before this chunk was dispatched.
    #: Chunks persisted before this field existed keep it `None`.
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    result: TranslationBatchResult

    @model_validator(mode="after")
    def validate_chunk(self) -> TranslationChunkArtifact:
        if self.chunk_index >= self.chunk_count:
            raise ValueError("translation chunk index must be less than chunk count")
        if (self.chunk_count > 1) != (self.max_regions_per_request is not None):
            raise ValueError(
                "only split translation chunks record max_regions_per_request"
            )
        if self.source_region_ids != self.result.requested_region_ids:
            raise ValueError(
                "translation chunk source region IDs must match the batch request"
            )
        return self

    def evidence(self) -> TranslationChunkEvidence:
        return TranslationChunkEvidence(
            chunk_index=self.chunk_index,
            chunk_count=self.chunk_count,
            request_sha256=self.request_sha256,
            source_region_ids=self.source_region_ids,
            provenance=self.result.provenance,
            response_id=self.result.response_id,
            created=self.result.created,
            usage=self.result.usage,
            estimated_cost=self.estimated_cost,
            cost=self.result.cost,
            latency_seconds=self.result.latency_seconds,
        )


class TranslationArtifact(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    source_image_sha256: Sha256
    request_sha256: Sha256
    zdr: bool
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    page_index: Annotated[int, Field(ge=0)]
    source_region_ids: list[Annotated[str, Field(min_length=1)]]
    max_regions_per_request: (
        Annotated[int, Field(ge=1, le=MAX_REQUEST_ITEMS)] | None
    ) = None
    chunk_evidence: list[TranslationChunkEvidence] = Field(default_factory=list)
    result: TranslationBatchResult

    @model_validator(mode="after")
    def source_regions_match_result(self) -> TranslationArtifact:
        if self.source_region_ids != self.result.requested_region_ids:
            raise ValueError(
                "translation artifact source region IDs must match the batch request"
            )
        if self.chunk_evidence:
            chunk_indexes = [chunk.chunk_index for chunk in self.chunk_evidence]
            chunk_counts = {chunk.chunk_count for chunk in self.chunk_evidence}
            if chunk_indexes != list(
                range(len(self.chunk_evidence))
            ) or chunk_counts != {len(self.chunk_evidence)}:
                raise ValueError(
                    "translation chunk evidence must be complete and in chunk order"
                )
            if (len(self.chunk_evidence) > 1) != (
                self.max_regions_per_request is not None
            ):
                raise ValueError(
                    "only split translation artifacts record max_regions_per_request"
                )
            evidenced_regions = [
                region_id
                for chunk in self.chunk_evidence
                for region_id in chunk.source_region_ids
            ]
            if evidenced_regions != self.source_region_ids:
                raise ValueError(
                    "translation chunk evidence must cover source regions exactly once "
                    "in source order"
                )
            if [
                result.region_id for result in self.result.results
            ] != self.source_region_ids:
                raise ValueError(
                    "chunked translation results must remain in source region order"
                )
        if self.max_regions_per_request is not None and not self.chunk_evidence:
            raise ValueError(
                "split translation artifacts require complete chunk evidence"
            )
        return self


class PacketTranslationPage(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    request_sha256: Sha256
    translation_path: Annotated[str, Field(min_length=1)]
    translation_sha256: Sha256
    consumed_dependencies: tuple[ConsumedArtifactDependency, ...] = ()
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    cache_hit: bool
    needs_review: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def validate_page_record(self) -> PacketTranslationPage:
        relative = PurePosixPath(self.translation_path)
        expected = f"p{self.page_index + 1:04d}.translation.json"
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or self.translation_path != expected
        ):
            raise ValueError(
                f"translation_path must be the deterministic relative path {expected}"
            )
        if self.cache_hit and self.actual_cost is not None:
            raise ValueError("cached packet pages must not record a new actual cost")
        if not self.cache_hit and self.actual_cost is None:
            raise ValueError("new packet pages must record their actual response cost")
        return self


class _PacketPageFailure(StrictModel):
    schema_version: Literal[1] = 1
    request_sha256: Sha256
    translation_sha256: Sha256
    reason: Literal["missing_response_cost"]


class TranslationPacketManifest(StrictModel):
    schema_version: Literal[1, 2] = 2
    document_id: Sha256
    glossary_version: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    zdr: bool
    pages: Annotated[list[PacketTranslationPage], Field(min_length=1)]
    cache_hits: Annotated[int, Field(ge=0)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def validate_packet_totals(self) -> TranslationPacketManifest:
        page_indexes = [page.page_index for page in self.pages]
        if page_indexes != sorted(set(page_indexes)):
            raise ValueError("packet pages must be unique and in document order")
        expected_hits = sum(page.cache_hit for page in self.pages)
        if self.cache_hits != expected_hits:
            raise ValueError("packet cache_hits must equal the cached page count")
        estimated = sum(page.estimated_cost for page in self.pages)
        if not math.isclose(
            self.estimated_cost, estimated, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("packet estimated_cost must equal the page estimate sum")
        if self.cache_hits == len(self.pages):
            if self.actual_cost is not None:
                raise ValueError("an all-cached packet must have null actual_cost")
        else:
            actual = sum(
                page.actual_cost for page in self.pages if page.actual_cost is not None
            )
            if self.actual_cost is None or not math.isclose(
                self.actual_cost, actual, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("packet actual_cost must equal the new page cost sum")
        return self


def read_translation_packet_manifest(path: Path) -> TranslationPacketManifest:
    """Read a bounded, strict packet manifest."""

    manifest_path = Path(path)
    with manifest_path.open("rb") as stream:
        payload = stream.read(_MAX_PACKET_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_PACKET_MANIFEST_BYTES:
        raise ValueError(
            f"translation packet manifest exceeds {_MAX_PACKET_MANIFEST_BYTES} bytes"
        )
    return TranslationPacketManifest.model_validate_json(payload)


def read_translation_artifact(path: Path) -> TranslationArtifact:
    """Read one bounded, strictly validated translated page."""

    artifact_path = Path(path)
    with artifact_path.open("rb") as stream:
        payload = stream.read(_MAX_TRANSLATION_ARTIFACT_BYTES + 1)
    if len(payload) > _MAX_TRANSLATION_ARTIFACT_BYTES:
        raise ValueError(
            f"translation artifact exceeds {_MAX_TRANSLATION_ARTIFACT_BYTES} bytes: "
            f"{path}"
        )
    return TranslationArtifact.model_validate_json(payload)


def read_translation_chunk_artifact(path: Path) -> TranslationChunkArtifact:
    """Read one bounded, strictly validated persisted translation chunk."""

    chunk_path = Path(path)
    with chunk_path.open("rb") as stream:
        payload = stream.read(_MAX_TRANSLATION_CHUNK_ARTIFACT_BYTES + 1)
    if len(payload) > _MAX_TRANSLATION_CHUNK_ARTIFACT_BYTES:
        raise ValueError(
            f"translation chunk exceeds {_MAX_TRANSLATION_CHUNK_ARTIFACT_BYTES} "
            f"bytes: {path}"
        )
    return TranslationChunkArtifact.model_validate_json(payload)


def build_translation_request(
    page: OCRPage,
    *,
    image_path: Path | None = None,
    glossary: list[GlossaryEntry] | None = None,
    page_title: str | None = None,
    preceding_text: list[str] | None = None,
    following_text: list[str] | None = None,
) -> TranslationRequest:
    """Create a contextual, ordered translation request from normalized OCR."""

    ordered = sorted(page.regions, key=lambda region: region.reading_order)
    if page_title is None:
        page_title = next(
            (
                region.text
                for region in ordered
                if "heading" in region.kind.lower() and region.text.strip()
            ),
            None,
        )

    def layout_hint(region: OCRRegion) -> TranslationLayoutHint:
        xs = [point[0] for point in region.polygon]
        ys = [point[1] for point in region.polygon]
        return TranslationLayoutHint(
            source_box=(min(xs), min(ys), max(xs), max(ys)),
            orientation=region.orientation,
        )

    items = [
        TranslationItem(
            region_id=region.region_id,
            source_text=region.text.strip(),
            preserve_tokens=_preserve_tokens(region.text),
            reading_order=region.reading_order,
            ocr_confidence=region.confidence,
            layout=layout_hint(region),
        )
        for region in ordered
        if region.text.strip()
    ]
    if not items:
        raise ValueError("OCR page contains no non-empty text regions")

    image_data_urls = [] if image_path is None else [_image_data_url(image_path)]
    return TranslationRequest(
        items=items,
        context=TranslationContext(
            page_index=page.page_index,
            page_title=page_title,
            preceding_text=list(preceding_text or []),
            following_text=list(following_text or []),
        ),
        glossary=list(glossary or []),
        image_data_urls=image_data_urls,
    )


def _validate_fallback_config(
    *,
    fallback_model: str | None,
    allow_unpriced_model: bool,
    fallback_price_policy: ModelPricePolicy | None,
) -> None:
    if fallback_model is None:
        if fallback_price_policy is not None:
            raise TranslationConfigurationError(
                "fallback_price_policy requires fallback_model"
            )
        return
    resolve_model_price_policy(
        fallback_model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=fallback_price_policy,
    )


def _translate_with_fallback(
    primary: OpenRouterTranslator,
    fallback: OpenRouterTranslator | None,
    request: TranslationRequest,
    *,
    cancellation: Cancellation | None = None,
    page_index: int = 0,
    chunk_index: int = 0,
    chunk_count: int = 1,
) -> TranslationBatchResult:
    try:
        with provider_call_activity(
            cancellation,
            stage=BookStage.TRANSLATE,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            model=getattr(primary, "model", "unreported"),
            region_count=len(request.items),
        ):
            return primary.translate(request)
    except TranslationSchemaError as exc:
        if fallback is None or not exc.model_response:
            raise
        primary_failure: TranslationError = exc
    except TranslationLengthError as exc:
        if fallback is None:
            raise
        primary_failure = exc
    except TranslationTransientProviderError as exc:
        if fallback is None:
            raise
        primary_failure = exc
    except TranslationHTTPError as exc:
        if fallback is None or not (
            isinstance(exc, TranslationRouteUnavailableError)
            or exc.status_code in {408, 409, 425, 429}
            or 500 <= exc.status_code <= 599
        ):
            raise
        primary_failure = exc

    try:
        with provider_call_activity(
            cancellation,
            stage=BookStage.TRANSLATE,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            model=getattr(fallback, "model", "unreported"),
            region_count=len(request.items),
        ):
            return fallback.translate(request)
    except TranslationError as fallback_failure:
        raise TranslationFallbackError(
            primary_model=primary.model,
            primary_error=primary_failure,
            fallback_model=fallback.model,
            fallback_error=fallback_failure,
        ) from fallback_failure


def _translate_with_bisection(
    primary: OpenRouterTranslator,
    fallback: OpenRouterTranslator | None,
    request: TranslationRequest,
    *,
    cancellation: Cancellation | None = None,
    page_index: int = 0,
    chunk_index: int = 0,
    chunk_count: int = 1,
) -> TranslationBatchResult:
    try:
        return _translate_with_fallback(
            primary,
            fallback,
            request,
            cancellation=cancellation,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
        )
    except TranslationError as exc:
        bisectable_failure = (
            exc.primary_error if isinstance(exc, TranslationFallbackError) else exc
        )
        if (
            len(request.items) == 1
            or not isinstance(
                bisectable_failure,
                (
                    TranslationLengthError,
                    TranslationContextError,
                    TranslationSchemaError,
                ),
            )
            or (
                isinstance(bisectable_failure, TranslationSchemaError)
                and not bisectable_failure.model_response
            )
        ):
            raise

    split_at = len(request.items) // 2
    results = [
        _translate_with_bisection(
            primary,
            fallback,
            request.model_copy(update={"items": list(items)}),
            cancellation=cancellation,
            page_index=page_index,
            chunk_index=chunk_index,
            chunk_count=chunk_count,
        )
        for items in (request.items[:split_at], request.items[split_at:])
    ]
    provenances = [result.provenance for result in results]
    provenance = provenances[0]
    if any(candidate != provenance for candidate in provenances[1:]):
        provenance = TranslatorProvenance(
            requested_model=primary.model,
            resolved_model="mixed",
            provider=None,
            prompt_version=primary.prompt_version,
        )
    ordered_results = [
        translated.model_copy(update={"translator": provenance})
        for result in results
        for translated in result.results
    ]
    usages = [result.usage for result in results]
    usage = None
    if any(item is not None for item in usages):
        usage = UsageMetadata(
            requests=_sum_optional(
                [item.requests if item is not None else None for item in usages]
            ),
            prompt_tokens=_sum_optional(
                [item.prompt_tokens if item is not None else None for item in usages]
            ),
            completion_tokens=_sum_optional(
                [
                    item.completion_tokens if item is not None else None
                    for item in usages
                ]
            ),
            reasoning_tokens=_sum_optional(
                [item.reasoning_tokens if item is not None else None for item in usages]
            ),
            total_tokens=_sum_optional(
                [item.total_tokens if item is not None else None for item in usages]
            ),
            cost=_sum_optional(
                [item.cost if item is not None else None for item in usages]
            ),
        )
    return TranslationBatchResult(
        requested_region_ids=[item.region_id for item in request.items],
        results=ordered_results,
        provenance=provenance,
        usage=usage,
        cost=_sum_optional([result.cost for result in results]),
        latency_seconds=_sum_optional([result.latency_seconds for result in results]),
    )


def translate_ocr_page(
    ocr_path: Path,
    *,
    output_path: Path,
    model: str,
    image_path: Path | None = None,
    glossary: list[GlossaryEntry] | None = None,
    page_title: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    zdr: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_regions_per_request: int = DEFAULT_MAX_REGIONS_PER_REQUEST,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    reasoning_capability: ModelReasoningCapability | None = None,
    request_context_limit_tokens: int | None = None,
    allow_unpriced_model: bool = False,
    price_policy: ModelPricePolicy | None = None,
    fallback_model: str | None = None,
    fallback_price_policy: ModelPricePolicy | None = None,
) -> tuple[TranslationArtifact, bool]:
    """Translate one OCR page, returning ``(artifact, cache_hit)``."""

    _validate_max_regions_per_request(max_regions_per_request)
    effective_price_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    )
    _validate_fallback_config(
        fallback_model=fallback_model,
        allow_unpriced_model=allow_unpriced_model,
        fallback_price_policy=fallback_price_policy,
    )
    page = read_ocr_page(Path(ocr_path))
    request = build_translation_request(
        page,
        image_path=image_path,
        glossary=glossary,
        page_title=page_title,
    )
    chunk_requests = _context_bound_chunks(
        _chunk_requests(request, max_regions_per_request),
        prompt_version=prompt_version,
        max_output_tokens=max_output_tokens,
        request_context_limit_tokens=request_context_limit_tokens,
    )
    request_sha256 = _request_sha256(
        request,
        page=page,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_output_tokens=max_output_tokens,
        price_policy=effective_price_policy,
        max_regions_per_request=(
            max_regions_per_request if len(chunk_requests) > 1 else None
        ),
        reasoning=reasoning,
        request_context_limit_tokens=request_context_limit_tokens,
    )
    destination = Path(output_path)
    existing = _cached_artifact(destination, page, request_sha256)
    if existing is not None:
        return existing, True

    chunk_hashes = _chunk_request_hashes(
        chunk_requests,
        page=page,
        page_request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_output_tokens=max_output_tokens,
        max_regions_per_request=max_regions_per_request,
        price_policy=effective_price_policy,
        reasoning=reasoning,
        request_context_limit_tokens=request_context_limit_tokens,
    )
    chunks = [
        _cached_chunk_artifact(
            _chunk_artifact_path(destination, page, chunk_index),
            page=page,
            page_request_sha256=request_sha256,
            chunk_request_sha256=chunk_hash,
            chunk_index=chunk_index,
            chunk_count=len(chunk_requests),
            max_regions_per_request=(
                max_regions_per_request if len(chunk_requests) > 1 else None
            ),
        )
        for chunk_index, chunk_hash in enumerate(chunk_hashes)
    ]
    missing = [index for index, chunk in enumerate(chunks) if chunk is None]
    if missing:
        load_dotenv(override=False)
        with ExitStack() as stack:
            translator = stack.enter_context(
                OpenRouterTranslator(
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
            fallback = (
                stack.enter_context(
                    OpenRouterTranslator(
                        model=fallback_model,
                        prompt_version=prompt_version,
                        zdr=zdr,
                        max_tokens=max_output_tokens,
                        allow_unpriced_model=allow_unpriced_model,
                        price_policy=fallback_price_policy,
                        reasoning=reasoning,
                        request_context_limit_tokens=request_context_limit_tokens,
                    )
                )
                if fallback_model is not None
                else None
            )
            for chunk_index in missing:
                # The estimate is computed before the request leaves, so a
                # persisted chunk always records what it was dispatched under.
                estimated_cost = translator.estimate_request_cost(
                    chunk_requests[chunk_index]
                ) + (
                    fallback.estimate_request_cost(chunk_requests[chunk_index])
                    if fallback is not None
                    else 0.0
                )
                chunk_path = _chunk_artifact_path(destination, page, chunk_index)
                try:
                    result = _translate_with_bisection(
                        translator,
                        fallback,
                        chunk_requests[chunk_index],
                        cancellation=None,
                        page_index=page.page_index,
                        chunk_index=chunk_index,
                        chunk_count=len(chunk_requests),
                    )
                finally:
                    # A paid response stays accountable even when the chunk it
                    # was dispatched for never settles.
                    _file_billed_failures(
                        chunk_path,
                        page=page,
                        chunk_index=chunk_index,
                        chunk_count=len(chunk_requests),
                        request_sha256=chunk_hashes[chunk_index],
                        translators=(translator, fallback),
                    )
                chunk = _translation_chunk_artifact(
                    page,
                    chunk_requests[chunk_index],
                    page_request_sha256=request_sha256,
                    request_sha256=chunk_hashes[chunk_index],
                    model=model,
                    prompt_version=prompt_version,
                    zdr=zdr,
                    chunk_index=chunk_index,
                    chunk_count=len(chunk_requests),
                    max_regions_per_request=(
                        max_regions_per_request if len(chunk_requests) > 1 else None
                    ),
                    estimated_cost=estimated_cost,
                    result=result,
                )
                atomic_write_json(chunk_path, chunk)
                chunks[chunk_index] = chunk

    artifact = _merge_translation_chunks(
        page,
        request,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_regions_per_request=(
            max_regions_per_request if len(chunk_requests) > 1 else None
        ),
        chunks=_complete_chunks(chunks),
    )
    atomic_write_json(destination, artifact)
    return artifact, not missing


def translate_ocr_packet(
    ocr_paths: list[Path],
    *,
    output_dir: Path,
    glossary: GlossaryArtifact,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    zdr: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_api_concurrency: int = DEFAULT_MAX_API_CONCURRENCY,
    max_regions_per_request: int = DEFAULT_MAX_REGIONS_PER_REQUEST,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    reasoning_capability: ModelReasoningCapability | None = None,
    request_context_limit_tokens: int | None = None,
    allow_unpriced_model: bool = False,
    price_policy: ModelPricePolicy | None = None,
    fallback_model: str | None = None,
    fallback_price_policy: ModelPricePolicy | None = None,
    cancellation: Cancellation | None = None,
    context_ocr_paths: Sequence[Path] = (),
    context_ocr_paths_by_page: Mapping[int, Sequence[Path]] | None = None,
    dependency_root: Path | None = None,
) -> TranslationPacketManifest:
    """Translate an ordered OCR packet with resumable region chunks.

    `cancellation` is a cooperative stop signal: an already-submitted request
    settles and persists its chunk artifact, and no further page or region chunk
    is dispatched once the signal is observed. A stopped packet raises
    `FullBookCancelled` so no caller mistakes it for a settled batch.
    """

    if not ocr_paths:
        raise ValueError("at least one OCR page is required")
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
    _validate_max_regions_per_request(max_regions_per_request)
    paths = [Path(path) for path in ocr_paths]
    pages = [read_ocr_page(path) for path in paths]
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
    if context_ocr_paths and context_ocr_paths_by_page is not None:
        raise ValueError("supply either global or per-page context OCR paths, not both")
    if context_ocr_paths_by_page is None:
        context_paths_by_page = {
            page_index: tuple(Path(path) for path in context_ocr_paths)
            for page_index in page_indexes
        }
    else:
        unknown_consumers = sorted(set(context_ocr_paths_by_page) - set(page_indexes))
        if unknown_consumers:
            raise ValueError(
                f"context OCR paths name unknown target pages: {unknown_consumers}"
            )
        context_paths_by_page = {
            page_index: tuple(
                Path(path) for path in context_ocr_paths_by_page.get(page_index, ())
            )
            for page_index in page_indexes
        }
    all_context_paths = tuple(
        dict.fromkeys(
            path
            for page_index in page_indexes
            for path in context_paths_by_page[page_index]
        )
    )
    context_page_by_path = {path: read_ocr_page(path) for path in all_context_paths}
    if any(
        context_page.document_id != document_id
        for context_page in context_page_by_path.values()
    ):
        raise ValueError("context OCR pages must belong to the packet document")
    resolved_dependency_root = (
        Path(dependency_root).expanduser().resolve()
        if dependency_root is not None
        else Path(
            os.path.commonpath(
                [
                    str(path.expanduser().resolve().parent)
                    for path in [*paths, *all_context_paths]
                ]
            )
        )
    )
    dependencies_by_page: dict[int, tuple[ConsumedArtifactDependency, ...]] = {}
    reference_text_by_page: dict[int, list[str]] = {}
    for page_index in page_indexes:
        context_pairs = sorted(
            (
                (context_page_by_path[path], path)
                for path in context_paths_by_page[page_index]
            ),
            key=lambda item: item[0].page_index,
        )
        context_indexes = [context_page.page_index for context_page, _ in context_pairs]
        if len(context_indexes) != len(set(context_indexes)):
            raise ValueError("context OCR page indexes must be unique per consumer")
        if set(context_indexes) & set(page_indexes):
            raise ValueError("context OCR pages must not be translation targets")
        dependencies_by_page[page_index] = tuple(
            ConsumedArtifactDependency(
                prerequisite_page_index=context_page.page_index,
                required_stage=BookStage.OCR,
                artifact_path=_relative_dependency_path(path, resolved_dependency_root),
                artifact_sha256=_sha256_path(path),
            )
            for context_page, path in context_pairs
        )
        reference_text_by_page[page_index] = _reference_context_text(
            [context_page for context_page, _ in context_pairs]
        )
    effective_price_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    )
    _validate_fallback_config(
        fallback_model=fallback_model,
        allow_unpriced_model=allow_unpriced_model,
        fallback_price_policy=fallback_price_policy,
    )

    requests = [
        build_translation_request(
            page,
            glossary=glossary.accepted_entries,
            preceding_text=[
                *reference_text_by_page[page.page_index],
                *(
                    _neighbor_text(pages[index - 1])
                    if index > 0 and pages[index - 1].page_index == page.page_index - 1
                    else []
                ),
            ],
            following_text=(
                _neighbor_text(pages[index + 1])
                if index + 1 < len(pages)
                and pages[index + 1].page_index == page.page_index + 1
                else []
            ),
        )
        for index, page in enumerate(pages)
    ]
    chunk_requests = [
        _context_bound_chunks(
            _chunk_requests_with_glossary(
                request,
                glossary=glossary,
                max_regions_per_request=max_regions_per_request,
            ),
            prompt_version=prompt_version,
            max_output_tokens=max_output_tokens,
            request_context_limit_tokens=request_context_limit_tokens,
        )
        for request in requests
    ]
    request_hashes = [
        _request_sha256(
            request,
            page=page,
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            price_policy=effective_price_policy,
            max_regions_per_request=(
                max_regions_per_request if len(page_chunks) > 1 else None
            ),
            reasoning=reasoning,
            request_context_limit_tokens=request_context_limit_tokens,
            glossary_applicability=glossary.overrides_for_page(page.page_index),
            consumed_dependencies=dependencies_by_page[page.page_index],
        )
        for page, request, page_chunks in zip(
            pages, requests, chunk_requests, strict=True
        )
    ]
    chunk_hashes = [
        _chunk_request_hashes(
            page_chunks,
            page=page,
            page_request_sha256=request_sha256,
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            max_regions_per_request=max_regions_per_request,
            price_policy=effective_price_policy,
            reasoning=reasoning,
            request_context_limit_tokens=request_context_limit_tokens,
        )
        for page, page_chunks, request_sha256 in zip(
            pages, chunk_requests, request_hashes, strict=True
        )
    ]
    destination = Path(output_dir)
    output_paths = [
        destination / f"p{page.page_index + 1:04d}.translation.json" for page in pages
    ]
    artifacts = [
        _cached_artifact(path, page, request_sha256)
        for path, page, request_sha256 in zip(
            output_paths, pages, request_hashes, strict=True
        )
    ]
    page_cache_hits = [artifact is not None for artifact in artifacts]
    estimates = [0.0] * len(pages)
    actual_costs: list[float | None] = [None] * len(pages)
    cached_chunks: list[list[TranslationChunkArtifact | None]] = []
    missing_chunks: list[list[int]] = []

    # Structural preflight is deliberately complete before constructing a client.
    for index, artifact in enumerate(artifacts):
        if artifact is not None:
            if artifact.result.cost is None:
                raise TranslationSchemaError(
                    "cached packet translation has no response cost and requires "
                    f"explicit resolution: {output_paths[index]}",
                    model_response=False,
                )
            failure = _matching_page_failure(
                output_paths[index],
                artifact,
                request_sha256=request_hashes[index],
            )
            if failure is not None:
                raise TranslationConfigurationError(
                    "cached packet translation is marked as a failed billed response "
                    "and requires explicit resolution: "
                    f"{output_paths[index]} ({failure.reason})"
                )
            cached_chunks.append([])
            missing_chunks.append([])
            continue

        page_chunks = [
            _cached_chunk_artifact(
                _chunk_artifact_path(output_paths[index], pages[index], chunk_index),
                page=pages[index],
                page_request_sha256=request_hashes[index],
                chunk_request_sha256=chunk_hash,
                chunk_index=chunk_index,
                chunk_count=len(chunk_requests[index]),
                max_regions_per_request=(
                    max_regions_per_request if len(chunk_requests[index]) > 1 else None
                ),
            )
            for chunk_index, chunk_hash in enumerate(chunk_hashes[index])
        ]
        missing = [
            chunk_index
            for chunk_index, chunk in enumerate(page_chunks)
            if chunk is None
        ]
        invalid_cost_chunks = [
            chunk.chunk_index
            for chunk in page_chunks
            if chunk is not None and chunk.result.cost is None
        ]
        if invalid_cost_chunks:
            raise TranslationConfigurationError(
                "cached packet translation chunks have no response cost and require "
                f"explicit resolution: {output_paths[index]} chunks "
                f"{invalid_cost_chunks}"
            )
        cached_chunks.append(page_chunks)
        missing_chunks.append(missing)

    for index, missing in enumerate(missing_chunks):
        if artifacts[index] is not None or missing:
            continue
        artifact = _merge_translation_chunks(
            pages[index],
            requests[index],
            request_sha256=request_hashes[index],
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_regions_per_request=(
                max_regions_per_request if len(chunk_requests[index]) > 1 else None
            ),
            chunks=_complete_chunks(cached_chunks[index]),
        )
        atomic_write_json(output_paths[index], artifact)
        artifacts[index] = artifact
        page_cache_hits[index] = True

    pages_to_call = [index for index, missing in enumerate(missing_chunks) if missing]
    page_errors: dict[int, Exception] = {}
    if pages_to_call:
        load_dotenv(override=False)
        with ExitStack() as stack:

            def _open_translator(
                requested_model: str,
                requested_price_policy: ModelPricePolicy | None,
                *,
                capability: ModelReasoningCapability | None = None,
            ) -> OpenRouterTranslator:
                return stack.enter_context(
                    OpenRouterTranslator(
                        model=requested_model,
                        prompt_version=prompt_version,
                        zdr=zdr,
                        max_tokens=max_output_tokens,
                        allow_unpriced_model=allow_unpriced_model,
                        price_policy=requested_price_policy,
                        reasoning=reasoning,
                        reasoning_capability=capability,
                        request_context_limit_tokens=request_context_limit_tokens,
                    )
                )

            worker_count = min(max_api_concurrency, len(pages_to_call))
            estimator = _open_translator(
                model, price_policy, capability=reasoning_capability
            )
            fallback_estimator = (
                _open_translator(fallback_model, fallback_price_policy)
                if fallback_model is not None
                else None
            )
            # Every dispatched chunk keeps its own pre-dispatch estimate, so a
            # partial page still shows what each paid request was estimated at.
            chunk_estimates: dict[tuple[int, int], float] = {}
            for index in pages_to_call:
                for chunk_index in missing_chunks[index]:
                    planned = chunk_requests[index][chunk_index]
                    estimate = estimator.estimate_request_cost(planned)
                    if fallback_estimator is not None:
                        estimate += fallback_estimator.estimate_request_cost(planned)
                    chunk_estimates[(index, chunk_index)] = estimate
                estimates[index] = sum(
                    chunk_estimates[(index, chunk_index)]
                    for chunk_index in missing_chunks[index]
                )
            translators = [estimator]
            translators.extend(
                _open_translator(model, price_policy) for _ in range(worker_count - 1)
            )
            fallback_translators = [fallback_estimator]
            fallback_translators.extend(
                (
                    _open_translator(fallback_model, fallback_price_policy)
                    if fallback_model is not None
                    else None
                )
                for _ in range(worker_count - 1)
            )

            pending = iter(pages_to_call)
            lock = threading.Lock()
            blocked = False

            cancelled = False

            def _stop_requested() -> bool:
                return cancellation is not None and cancellation.is_cancelled()

            def _drain_pending(
                worker: OpenRouterTranslator,
                fallback_worker: OpenRouterTranslator | None,
            ) -> None:
                nonlocal blocked, cancelled
                while True:
                    with lock:
                        if blocked:
                            return
                        # Never dequeue another page after the stop signal.
                        if _stop_requested():
                            cancelled = True
                            blocked = True
                            return
                        index = next(pending, None)
                    if index is None:
                        return
                    try:
                        page_actual_cost = 0.0
                        for chunk_index in missing_chunks[index]:
                            if _stop_requested():
                                # Chunks already answered are persisted, so this
                                # page resumes from its own cached evidence.
                                with lock:
                                    cancelled = True
                                    blocked = True
                                return
                            chunk_path = _chunk_artifact_path(
                                output_paths[index], pages[index], chunk_index
                            )
                            try:
                                result = _translate_with_bisection(
                                    worker,
                                    fallback_worker,
                                    chunk_requests[index][chunk_index],
                                    cancellation=cancellation,
                                    page_index=pages[index].page_index,
                                    chunk_index=chunk_index,
                                    chunk_count=len(chunk_requests[index]),
                                )
                            finally:
                                # A paid response stays accountable even when
                                # the chunk it paid for never settles.
                                _file_billed_failures(
                                    chunk_path,
                                    page=pages[index],
                                    chunk_index=chunk_index,
                                    chunk_count=len(chunk_requests[index]),
                                    request_sha256=chunk_hashes[index][chunk_index],
                                    translators=(worker, fallback_worker),
                                )
                            chunk = _translation_chunk_artifact(
                                pages[index],
                                chunk_requests[index][chunk_index],
                                page_request_sha256=request_hashes[index],
                                request_sha256=chunk_hashes[index][chunk_index],
                                model=model,
                                prompt_version=prompt_version,
                                zdr=zdr,
                                chunk_index=chunk_index,
                                chunk_count=len(chunk_requests[index]),
                                max_regions_per_request=(
                                    max_regions_per_request
                                    if len(chunk_requests[index]) > 1
                                    else None
                                ),
                                estimated_cost=chunk_estimates[(index, chunk_index)],
                                result=result,
                            )
                            atomic_write_json(chunk_path, chunk)
                            cached_chunks[index][chunk_index] = chunk
                            if result.cost is None:
                                if all(
                                    cached is not None
                                    for cached in cached_chunks[index]
                                ):
                                    failed_artifact = _merge_translation_chunks(
                                        pages[index],
                                        requests[index],
                                        request_sha256=request_hashes[index],
                                        model=model,
                                        prompt_version=prompt_version,
                                        zdr=zdr,
                                        max_regions_per_request=(
                                            max_regions_per_request
                                            if len(chunk_requests[index]) > 1
                                            else None
                                        ),
                                        chunks=_complete_chunks(cached_chunks[index]),
                                    )
                                    atomic_write_json(
                                        output_paths[index], failed_artifact
                                    )
                                    _write_page_failure(
                                        output_paths[index],
                                        failed_artifact,
                                        reason="missing_response_cost",
                                    )
                                raise TranslationSchemaError(
                                    _MISSING_RESPONSE_COST_MESSAGE
                                )
                            page_actual_cost += result.cost
                        artifact = _merge_translation_chunks(
                            pages[index],
                            requests[index],
                            request_sha256=request_hashes[index],
                            model=model,
                            prompt_version=prompt_version,
                            zdr=zdr,
                            max_regions_per_request=(
                                max_regions_per_request
                                if len(chunk_requests[index]) > 1
                                else None
                            ),
                            chunks=_complete_chunks(cached_chunks[index]),
                        )
                        atomic_write_json(output_paths[index], artifact)
                    except Exception as error:  # noqa: BLE001 - isolate page failure
                        with lock:
                            page_errors[index] = error
                            blocked = True
                        return
                    with lock:
                        artifacts[index] = artifact
                        actual_costs[index] = page_actual_cost
                        page_cache_hits[index] = False

            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="origami-translation",
            ) as executor:
                worker_futures = [
                    executor.submit(_drain_pending, worker, fallback_worker)
                    for worker, fallback_worker in zip(
                        translators, fallback_translators, strict=True
                    )
                ]
            for worker_future in worker_futures:
                worker_future.result()
            if cancelled and not page_errors:
                # A real page failure is evidence and still wins below.
                raise FullBookCancelled(
                    "packet translation stopped before submitting more requests"
                )

    if page_errors:
        ordered_failures = [
            (pages[index].page_index, page_errors[index])
            for index in sorted(page_errors)
        ]
        if len(ordered_failures) == 1:
            raise ordered_failures[0][1]
        raise TranslationPacketError(ordered_failures)

    page_records: list[PacketTranslationPage] = []
    for index, (path, page, artifact) in enumerate(
        zip(paths, pages, artifacts, strict=True)
    ):
        if artifact is None:  # pragma: no cover - guarded by orchestration
            raise RuntimeError("packet translation did not produce every page artifact")
        translation_path = output_paths[index]
        page_records.append(
            PacketTranslationPage(
                page_index=page.page_index,
                source_ocr_sha256=_sha256_path(path),
                source_image_sha256=page.source_image_sha256,
                request_sha256=request_hashes[index],
                translation_path=translation_path.name,
                translation_sha256=_sha256_path(translation_path),
                consumed_dependencies=dependencies_by_page[page.page_index],
                estimated_cost=estimates[index],
                actual_cost=actual_costs[index],
                cache_hit=page_cache_hits[index],
                needs_review=sum(
                    result.needs_review for result in artifact.result.results
                ),
            )
        )

    new_actual_costs = [cost for cost in actual_costs if cost is not None]
    manifest = TranslationPacketManifest(
        document_id=document_id,
        glossary_version=glossary.glossary_version,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        pages=page_records,
        cache_hits=sum(page_cache_hits),
        estimated_cost=sum(estimates),
        actual_cost=sum(new_actual_costs) if new_actual_costs else None,
    )
    atomic_write_json(destination / TRANSLATION_PACKET_MANIFEST_NAME, manifest)
    return manifest


def _request_sha256(
    request: TranslationRequest,
    *,
    page: OCRPage,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_output_tokens: int,
    price_policy: ModelPricePolicy,
    max_regions_per_request: int | None = None,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    request_context_limit_tokens: int | None = None,
    glossary_applicability: Sequence[GlossaryApplicabilityOverride] = (),
    consumed_dependencies: Sequence[ConsumedArtifactDependency] = (),
) -> str:
    privacy_settings = _request_privacy_settings(
        zdr=zdr,
        max_output_tokens=max_output_tokens,
        price_policy=price_policy,
        reasoning=reasoning,
        request_context_limit_tokens=request_context_limit_tokens,
    )
    if max_regions_per_request is not None:
        privacy_settings["max_regions_per_request"] = max_regions_per_request
    if glossary_applicability:
        applicability_settings: list[JsonValue] = []
        for override in glossary_applicability:
            applicability_setting: dict[str, JsonValue] = {
                "decision": override.decision,
                "page_index": override.page_index,
                "proposed_english": override.proposed_english,
                "region_id": override.region_id,
                "source_term": override.source_term,
            }
            applicability_settings.append(applicability_setting)
        privacy_settings["glossary_applicability"] = applicability_settings
    if consumed_dependencies:
        privacy_settings["consumed_dependencies"] = cast(
            list[JsonValue],
            [
                dependency.model_dump(mode="json")
                for dependency in consumed_dependencies
            ],
        )
    return translation_cache_key(
        request,
        model=model,
        prompt_version=prompt_version,
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        privacy_settings=privacy_settings,
    )


def _request_privacy_settings(
    *,
    zdr: bool,
    max_output_tokens: int,
    price_policy: ModelPricePolicy,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    request_context_limit_tokens: int | None = None,
) -> dict[str, JsonValue]:
    """Describe every routing and request choice that can change a response.

    A reasoning control equal to the historical dispatch default and an absent
    context limit contribute nothing, so a run configured the way this codebase
    has always dispatched keeps the request identities its artifacts record. Any
    deliberate change enters the identity, along with the estimator version that
    produced the planning bound.
    """

    settings: dict[str, JsonValue] = {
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
        settings["reasoning"] = cast(dict[str, JsonValue], reasoning.identity())
    if request_context_limit_tokens is not None:
        settings["input_token_estimator_version"] = INPUT_TOKEN_ESTIMATOR_VERSION
        settings["request_context_limit_tokens"] = request_context_limit_tokens
    return settings


def _context_bound_chunks(
    chunks: Sequence[TranslationRequest],
    *,
    prompt_version: str,
    max_output_tokens: int,
    request_context_limit_tokens: int | None,
) -> list[TranslationRequest]:
    """Rechunk region groups until each planned request fits its context window.

    Splitting never truncates content: a group that does not fit is divided into
    smaller exact groups. One region that still does not fit is a configuration
    block a reviewer can inspect, never a shortened prompt.
    """

    if request_context_limit_tokens is None:
        return list(chunks)
    planned: list[TranslationRequest] = []
    for chunk in chunks:
        planned.extend(
            _fit_translation_chunk(
                chunk,
                prompt_version=prompt_version,
                max_output_tokens=max_output_tokens,
                request_context_limit_tokens=request_context_limit_tokens,
            )
        )
    return planned


def _fit_translation_chunk(
    request: TranslationRequest,
    *,
    prompt_version: str,
    max_output_tokens: int,
    request_context_limit_tokens: int,
) -> list[TranslationRequest]:
    planned_tokens = translation_context_tokens(request, prompt_version=prompt_version)
    if planned_tokens + max_output_tokens <= request_context_limit_tokens:
        return [request]
    if len(request.items) == 1:
        raise TranslationContextError.for_indivisible_region(
            stage="translation",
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
        for fitted in _fit_translation_chunk(
            request.model_copy(update={"items": list(items)}),
            prompt_version=prompt_version,
            max_output_tokens=max_output_tokens,
            request_context_limit_tokens=request_context_limit_tokens,
        )
    ]


def _validate_max_regions_per_request(value: int) -> None:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
        or value > MAX_REQUEST_ITEMS
    ):
        raise ValueError(
            "max_regions_per_request must be an integer between 1 and "
            f"{MAX_REQUEST_ITEMS}"
        )


def _chunk_requests(
    request: TranslationRequest, max_regions_per_request: int
) -> list[TranslationRequest]:
    return [
        request.model_copy(
            update={"items": request.items[start : start + max_regions_per_request]}
        )
        for start in range(0, len(request.items), max_regions_per_request)
    ]


def _chunk_requests_with_glossary(
    request: TranslationRequest,
    *,
    glossary: GlossaryArtifact,
    max_regions_per_request: int,
) -> list[TranslationRequest]:
    page_overrides = glossary.overrides_for_page(request.context.page_index)
    if not page_overrides:
        return _chunk_requests(request, max_regions_per_request)

    items_by_region = {item.region_id: item for item in request.items}
    for override in page_overrides:
        item = items_by_region.get(override.region_id)
        if item is None:
            raise ValueError(
                "glossary applicability override targets a missing OCR region on "
                f"page {request.context.page_index}: {override.region_id!r}"
            )
        glossary.applicable_entries(
            page_index=request.context.page_index,
            region_id=item.region_id,
            source_text=item.source_text,
        )

    chunks: list[TranslationRequest] = []
    for base_chunk in _chunk_requests(request, max_regions_per_request):
        group_items: list[TranslationItem] = []
        group_glossary: list[GlossaryEntry] | None = None
        for item in base_chunk.items:
            item_glossary = glossary.applicable_entries(
                page_index=request.context.page_index,
                region_id=item.region_id,
                source_text=item.source_text,
            )
            if group_items and item_glossary != group_glossary:
                chunks.append(
                    base_chunk.model_copy(
                        update={"items": group_items, "glossary": group_glossary}
                    )
                )
                group_items = []
            group_items.append(item)
            group_glossary = item_glossary
        chunks.append(
            base_chunk.model_copy(
                update={"items": group_items, "glossary": group_glossary or []}
            )
        )
    return chunks


def _chunk_request_hashes(
    requests: Sequence[TranslationRequest],
    *,
    page: OCRPage,
    page_request_sha256: str,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_output_tokens: int,
    max_regions_per_request: int,
    price_policy: ModelPricePolicy,
    reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
    request_context_limit_tokens: int | None = None,
) -> list[str]:
    chunk_count = len(requests)
    hashes: list[str] = []
    for chunk_index, request in enumerate(requests):
        privacy_settings = _request_privacy_settings(
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            price_policy=price_policy,
            reasoning=reasoning,
            request_context_limit_tokens=request_context_limit_tokens,
        )
        privacy_settings.update(
            {
                "chunk_count": chunk_count,
                "chunk_index": chunk_index,
                "full_request_sha256": page_request_sha256,
            }
        )
        if chunk_count > 1:
            privacy_settings["max_regions_per_request"] = max_regions_per_request
        hashes.append(
            translation_cache_key(
                request,
                model=model,
                prompt_version=prompt_version,
                document_id=page.document_id,
                source_image_sha256=page.source_image_sha256,
                privacy_settings=privacy_settings,
            )
        )
    return hashes


def _chunk_artifact_path(
    translation_path: Path, page: OCRPage, chunk_index: int
) -> Path:
    output_root = Path(translation_path).parent.resolve()
    chunk_root = Path(translation_path).parent / ".chunks"
    resolved_chunk_root = chunk_root.resolve()
    if not resolved_chunk_root.is_relative_to(output_root):
        raise ValueError("translation chunk directory escapes the output directory")
    candidate = (
        resolved_chunk_root
        / f"p{page.page_index + 1:04d}"
        / f"c{chunk_index + 1:04d}.translation-chunk.json"
    ).resolve()
    if not candidate.is_relative_to(resolved_chunk_root):
        raise ValueError("translation chunk path escapes its cache directory")
    return candidate


def _file_billed_failures(
    chunk_path: Path,
    *,
    page: OCRPage,
    chunk_index: int,
    chunk_count: int,
    request_sha256: str,
    translators: Sequence[OpenRouterTranslator | None],
) -> None:
    """File a receipt for every billed response these adapters rejected.

    The adapters are drained per chunk, in dispatch order, so a response a
    fallback route or a narrower retry absorbed is still counted against the
    exact chunk request that paid for it.
    """

    persist_failed_calls(
        chunk_path,
        kind="translation",
        document_id=page.document_id,
        page_index=page.page_index,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        request_sha256=request_sha256,
        failures=tuple(
            failure
            for translator in translators
            if translator is not None
            for failure in translator.drain_billed_failures()
        ),
    )


def _cached_chunk_artifact(
    path: Path,
    *,
    page: OCRPage,
    page_request_sha256: str,
    chunk_request_sha256: str,
    chunk_index: int,
    chunk_count: int,
    max_regions_per_request: int | None,
) -> TranslationChunkArtifact | None:
    payload = _read_bounded(path, _MAX_TRANSLATION_CHUNK_ARTIFACT_BYTES)
    if payload is None:
        return None
    try:
        existing = TranslationChunkArtifact.model_validate_json(payload)
    except (UnicodeDecodeError, ValidationError):
        return None
    if (
        existing.document_id == page.document_id
        and existing.source_image_sha256 == page.source_image_sha256
        and existing.page_index == page.page_index
        and existing.page_request_sha256 == page_request_sha256
        and existing.request_sha256 == chunk_request_sha256
        and existing.chunk_index == chunk_index
        and existing.chunk_count == chunk_count
        and existing.max_regions_per_request == max_regions_per_request
    ):
        return existing
    return None


def _translation_chunk_artifact(
    page: OCRPage,
    request: TranslationRequest,
    *,
    page_request_sha256: str,
    request_sha256: str,
    model: str,
    prompt_version: str,
    zdr: bool,
    chunk_index: int,
    chunk_count: int,
    max_regions_per_request: int | None,
    estimated_cost: float | None,
    result: TranslationBatchResult,
) -> TranslationChunkArtifact:
    return TranslationChunkArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        page_request_sha256=page_request_sha256,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        page_index=page.page_index,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        max_regions_per_request=max_regions_per_request,
        source_region_ids=[item.region_id for item in request.items],
        estimated_cost=estimated_cost,
        result=result,
    )


def _complete_chunks(
    chunks: Sequence[TranslationChunkArtifact | None],
) -> list[TranslationChunkArtifact]:
    if any(chunk is None for chunk in chunks):
        raise TranslationSchemaError(
            "translation chunks are incomplete", model_response=False
        )
    return [chunk for chunk in chunks if chunk is not None]


def _merge_translation_chunks(
    page: OCRPage,
    request: TranslationRequest,
    *,
    request_sha256: str,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_regions_per_request: int | None,
    chunks: Sequence[TranslationChunkArtifact],
) -> TranslationArtifact:
    if not chunks:
        raise TranslationSchemaError(
            "translation chunk merge requires at least one chunk",
            model_response=False,
        )
    expected_indexes = list(range(len(chunks)))
    if [chunk.chunk_index for chunk in chunks] != expected_indexes or any(
        chunk.chunk_count != len(chunks) for chunk in chunks
    ):
        raise TranslationSchemaError(
            "translation chunks must be complete and in deterministic order",
            model_response=False,
        )
    expected_region_ids = [item.region_id for item in request.items]
    chunk_region_ids = [
        region_id for chunk in chunks for region_id in chunk.source_region_ids
    ]
    if chunk_region_ids != expected_region_ids:
        raise TranslationSchemaError(
            "translation chunks have duplicate, missing, or out-of-order target regions",
            model_response=False,
        )

    results_by_id = {}
    for chunk in chunks:
        for result in chunk.result.results:
            if result.region_id in results_by_id:
                raise TranslationSchemaError(
                    f"duplicate translation result for region {result.region_id}",
                    model_response=False,
                )
            results_by_id[result.region_id] = result
    missing = [
        region_id for region_id in expected_region_ids if region_id not in results_by_id
    ]
    expected_region_set = set(expected_region_ids)
    extra = [
        region_id for region_id in results_by_id if region_id not in expected_region_set
    ]
    if missing or extra:
        raise TranslationSchemaError(
            f"translation chunk merge mismatch: missing={missing}, extra={extra}",
            model_response=False,
        )

    if len(chunks) == 1:
        merged_result = chunks[0].result.model_copy(
            update={
                "results": [
                    results_by_id[region_id] for region_id in expected_region_ids
                ]
            }
        )
    else:
        provenances = [chunk.result.provenance for chunk in chunks]
        aggregate_provenance = provenances[0]
        if any(provenance != aggregate_provenance for provenance in provenances[1:]):
            aggregate_provenance = TranslatorProvenance(
                requested_model=model,
                resolved_model="mixed",
                provider=None,
                prompt_version=prompt_version,
            )
        ordered_results = [
            results_by_id[region_id].model_copy(
                update={"translator": aggregate_provenance}
            )
            for region_id in expected_region_ids
        ]
        usages = [chunk.result.usage for chunk in chunks]
        merged_usage = None
        if any(usage is not None for usage in usages):
            merged_usage = UsageMetadata(
                requests=_sum_optional(
                    [usage.requests if usage is not None else None for usage in usages]
                ),
                prompt_tokens=_sum_optional(
                    [
                        usage.prompt_tokens if usage is not None else None
                        for usage in usages
                    ]
                ),
                completion_tokens=_sum_optional(
                    [
                        usage.completion_tokens if usage is not None else None
                        for usage in usages
                    ]
                ),
                reasoning_tokens=_sum_optional(
                    [
                        usage.reasoning_tokens if usage is not None else None
                        for usage in usages
                    ]
                ),
                total_tokens=_sum_optional(
                    [
                        usage.total_tokens if usage is not None else None
                        for usage in usages
                    ]
                ),
                cost=_sum_optional(
                    [usage.cost if usage is not None else None for usage in usages]
                ),
            )
        merged_result = TranslationBatchResult(
            requested_region_ids=expected_region_ids,
            results=ordered_results,
            provenance=aggregate_provenance,
            usage=merged_usage,
            cost=_sum_optional([chunk.result.cost for chunk in chunks]),
            latency_seconds=_sum_optional(
                [chunk.result.latency_seconds for chunk in chunks]
            ),
        )
    return _translation_artifact(
        page,
        request,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        result=merged_result,
        max_regions_per_request=max_regions_per_request,
        chunk_evidence=[chunk.evidence() for chunk in chunks],
    )


@overload
def _sum_optional(values: Sequence[int | None]) -> int | None: ...


@overload
def _sum_optional(values: Sequence[float | None]) -> float | None: ...


def _sum_optional(values: Sequence[int | float | None]) -> int | float | None:
    if any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _read_bounded(path: Path, max_bytes: int) -> bytes | None:
    artifact_path = Path(path)
    if not artifact_path.is_file():
        return None
    try:
        with artifact_path.open("rb") as stream:
            payload = stream.read(max_bytes + 1)
    except OSError:
        return None
    if len(payload) > max_bytes:
        return None
    return payload


def _cached_artifact(
    destination: Path, page: OCRPage, request_sha256: str
) -> TranslationArtifact | None:
    payload = _read_bounded(destination, _MAX_TRANSLATION_ARTIFACT_BYTES)
    if payload is None:
        return None
    try:
        existing = TranslationArtifact.model_validate_json(payload)
    except (UnicodeDecodeError, ValidationError):
        return None
    if (
        existing.request_sha256 == request_sha256
        and existing.document_id == page.document_id
        and existing.source_image_sha256 == page.source_image_sha256
        and existing.page_index == page.page_index
    ):
        return existing
    return None


def _page_failure_path(translation_path: Path) -> Path:
    return translation_path.with_suffix(".failure.json")


def _write_page_failure(
    translation_path: Path,
    artifact: TranslationArtifact,
    *,
    reason: Literal["missing_response_cost"],
) -> None:
    atomic_write_json(
        _page_failure_path(translation_path),
        _PacketPageFailure(
            request_sha256=artifact.request_sha256,
            translation_sha256=_sha256_path(translation_path),
            reason=reason,
        ),
    )


def _matching_page_failure(
    translation_path: Path,
    artifact: TranslationArtifact,
    *,
    request_sha256: str,
) -> _PacketPageFailure | None:
    failure_path = _page_failure_path(translation_path)
    if not failure_path.is_file():
        return None
    failure = _PacketPageFailure.model_validate_json(
        failure_path.read_text(encoding="utf-8")
    )
    if (
        failure.request_sha256 == request_sha256 == artifact.request_sha256
        and failure.translation_sha256 == _sha256_path(translation_path)
    ):
        return failure
    return None


def _translation_artifact(
    page: OCRPage,
    request: TranslationRequest,
    *,
    request_sha256: str,
    model: str,
    prompt_version: str,
    zdr: bool,
    result: TranslationBatchResult,
    max_regions_per_request: int | None = None,
    chunk_evidence: list[TranslationChunkEvidence] | None = None,
) -> TranslationArtifact:
    return TranslationArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        page_index=page.page_index,
        source_region_ids=[item.region_id for item in request.items],
        max_regions_per_request=max_regions_per_request,
        chunk_evidence=list(chunk_evidence or []),
        result=result,
    )


def _relative_dependency_path(path: Path, root: Path | None) -> str:
    if root is None:
        raise ValueError("dependency_root is required")
    resolved_root = Path(root).expanduser().resolve()
    resolved = Path(path).expanduser().resolve()
    try:
        return normalize_relative_path(resolved.relative_to(resolved_root).as_posix())
    except ValueError as error:
        raise ValueError(f"context dependency escapes its run root: {path}") from error


def _reference_context_text(pages: Sequence[OCRPage]) -> list[str]:
    """Return one bounded, source-labelled reference context sequence."""

    candidates: list[str] = []
    for page in sorted(pages, key=lambda item: item.page_index):
        candidates.append(f"[Reference source page {page.page_index + 1}]")
        candidates.extend(_neighbor_text(page))
    bounded: list[str] = []
    used_bytes = 0
    for text in candidates[:_MAX_NEIGHBOR_TEXT_ITEMS]:
        encoded = text.encode("utf-8")
        remaining = _MAX_NEIGHBOR_TEXT_UTF8_BYTES - used_bytes
        if remaining <= 0:
            break
        if len(encoded) > remaining:
            encoded = encoded[:remaining]
            while encoded:
                try:
                    text = encoded.decode("utf-8")
                    break
                except UnicodeDecodeError as error:
                    encoded = encoded[: error.start]
            if not encoded:
                break
        bounded.append(text)
        used_bytes += len(encoded)
    return bounded


def _neighbor_text(page: OCRPage) -> list[str]:
    texts = [region.text.strip() for region in page.regions if region.text.strip()]
    bounded: list[str] = []
    used_bytes = 0
    for text in texts[:_MAX_NEIGHBOR_TEXT_ITEMS]:
        encoded = text.encode("utf-8")
        remaining = _MAX_NEIGHBOR_TEXT_UTF8_BYTES - used_bytes
        if remaining <= 0:
            break
        if len(encoded) > remaining:
            truncated = encoded[:remaining]
            while truncated:
                try:
                    bounded.append(truncated.decode("utf-8"))
                    break
                except UnicodeDecodeError:
                    truncated = truncated[:-1]
            break
        bounded.append(text)
        used_bytes += len(encoded)
    return bounded


def _preserve_tokens(text: str) -> list[str]:
    measurements = list(_MEASUREMENT_TOKEN.finditer(text))
    tokens: list[tuple[int, str]] = []
    tokens.extend(
        (match.start(), match.group(0))
        for match in _LATIN_TOKEN.finditer(text)
        if not any(
            match.start() < measurement.end() and measurement.start() < match.end()
            for measurement in measurements
        )
    )
    tokens.extend(
        (match.start(), re.sub(r"\s+", " ", match.group(0))) for match in measurements
    )
    for context in _STRUCTURAL_NUMBER_CONTEXT.finditer(text):
        tokens.extend(
            (context.start() + match.start(), match.group(0))
            for match in _NUMBER_TOKEN.finditer(context.group(0))
        )
    stripped = text.strip()
    if _NUMBER_TOKEN.fullmatch(stripped):
        tokens.append((text.index(stripped), stripped))
    tokens.sort(key=lambda item: item[0])
    return list(dict.fromkeys(token for _, token in tokens))


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_data_url(path: Path) -> str:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    media_type = _IMAGE_MEDIA_TYPES.get(image_path.suffix.lower())
    if media_type is None:
        supported = ", ".join(sorted(_IMAGE_MEDIA_TYPES))
        raise ValueError(f"unsupported image type; expected one of: {supported}")
    data = image_path.read_bytes()
    if not data:
        raise ValueError(f"image is empty: {image_path}")
    if len(data) > _MAX_IMAGE_BYTES:
        raise ValueError(
            f"image exceeds the {_MAX_IMAGE_BYTES // (1024 * 1024)} MiB request limit"
        )
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{media_type};base64,{encoded}"
