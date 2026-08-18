from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

import httpx
from pydantic import Field, ValidationError, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import OCRPage, read_ocr_page
from origami_pdf.run import sha256_file

from .models import (
    NonEmptyString,
    RegionId,
    StrictModel,
    TranslationResult,
    TranslationVisionEvidence,
)
from .scorecard import (
    RegionTranslationScore,
    TranslationScorecard,
    audit_translation_scorecard,
    read_translation_scorecard,
)
from .vision import (
    DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    MAX_VISION_OUTPUT_TOKENS,
    VISION_BENCHMARK_REPORT_NAME,
    VISION_CROP_MANIFEST_NAME,
    VISION_PROMPT_VERSION,
    VisionAttempt,
    VisionBenchmarkReport,
    VisionCandidate,
    VisionCropManifest,
    benchmark_vision_crops,
    read_vision_crop_manifest,
)
from .workflow import TranslationArtifact

VISION_CORRECTIVE_QUEUE_NAME = "vision-corrective.queue.json"
VISION_CORRECTIVE_REPORT_NAME = "vision-corrective.report.json"
_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024

EligibilityKind = Literal[
    "blocking_translation_ambiguity",
    "ocr_ambiguity",
    "meaning_ambiguity",
    "diagram_ambiguity",
]
VisionCorrectiveDisposition = Literal["proposed_revision", "needs_review"]

_SEMANTIC_CRITERIA = {
    "source_meaning_preserved": "meaning_ambiguity",
    "fold_type_and_direction": "diagram_ambiguity",
    "reference_point_or_edge": "diagram_ambiguity",
    "layer_repetition_and_symmetry": "diagram_ambiguity",
    "measurements_and_labels_preserved": "diagram_ambiguity",
}
_ELIGIBLE_REVIEW_CATEGORIES: Mapping[str, EligibilityKind] = {
    "ocr": "ocr_ambiguity",
    "ocr_ambiguity": "ocr_ambiguity",
    "meaning": "meaning_ambiguity",
    "meaning_ambiguity": "meaning_ambiguity",
    "semantic": "meaning_ambiguity",
    "semantic_ambiguity": "meaning_ambiguity",
    "diagram": "diagram_ambiguity",
    "diagram_ambiguity": "diagram_ambiguity",
    "visual_evidence": "diagram_ambiguity",
    "fold_direction_or_type": "diagram_ambiguity",
    "reference_point": "diagram_ambiguity",
    "layer_count_repetition_or_symmetry": "diagram_ambiguity",
    "measurement_or_label_loss": "diagram_ambiguity",
}


class VisionCorrectiveConfig(StrictModel):
    """Opt-in routes for the bounded crop-vision corrective stage."""

    candidate: VisionCandidate
    fallback_candidate: VisionCandidate | None = None
    zdr: bool = False
    max_output_tokens: Annotated[int, Field(gt=0, le=MAX_VISION_OUTPUT_TOKENS)] = (
        DEFAULT_VISION_MAX_OUTPUT_TOKENS
    )
    timeout_seconds: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 60.0
    prompt_version: NonEmptyString = VISION_PROMPT_VERSION

    @model_validator(mode="after")
    def fallback_is_distinct(self) -> VisionCorrectiveConfig:
        if (
            self.fallback_candidate is not None
            and self.fallback_candidate.model == self.candidate.model
        ):
            raise ValueError("corrective primary and fallback models must be distinct")
        return self


DEFAULT_CORRECTIVE_VISION_PRIMARY = VisionCandidate(
    model="openai/gpt-5.6-terra",
    provider="openai",
    endpoint_tag="openai:gpt-5.6-terra",
    pricing_snapshot_utc="2026-08-17",
    input_usd_per_million_tokens=2.0,
    output_usd_per_million_tokens=12.0,
    internal_reasoning_usd_per_million_tokens=12.0,
    image_token_model="openai56_32px_grid",
    output_token_parameter="max_tokens",
)
DEFAULT_CORRECTIVE_VISION_FALLBACK = VisionCandidate(
    model="google/gemini-3.7-flash",
    provider="google-ai-studio",
    endpoint_tag="google-ai-studio:gemini-3.7-flash",
    pricing_snapshot_utc="2026-08-16T04:50:19Z",
    input_usd_per_million_tokens=0.75,
    output_usd_per_million_tokens=3.75,
    internal_reasoning_usd_per_million_tokens=3.75,
    image_token_model="gemini3_fixed",
    output_token_parameter="max_tokens",
)
DEFAULT_CORRECTIVE_VISION_CONFIG = VisionCorrectiveConfig(
    candidate=DEFAULT_CORRECTIVE_VISION_PRIMARY,
    fallback_candidate=DEFAULT_CORRECTIVE_VISION_FALLBACK,
    zdr=False,
)


class VisionEligibilityEvidence(StrictModel):
    kind: EligibilityKind
    source: Literal["translation_ambiguity", "review_finding", "scorecard"]
    rationale: NonEmptyString


class VisionCorrectiveQueueEntry(StrictModel):
    region_id: RegionId
    reading_order: Annotated[int, Field(ge=0)]
    source_text_sha256: Sha256
    prior_english: NonEmptyString | None
    eligibility: Annotated[list[VisionEligibilityEvidence], Field(min_length=1)]
    confined_region_crop_path: NonEmptyString
    confined_region_crop_sha256: Sha256
    adjacent_diagram_crop_path: NonEmptyString
    adjacent_diagram_crop_sha256: Sha256

    @model_validator(mode="after")
    def crop_paths_are_confined(self) -> VisionCorrectiveQueueEntry:
        for value in (
            self.confined_region_crop_path,
            self.adjacent_diagram_crop_path,
        ):
            relative = PurePosixPath(value)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    "corrective crop paths must be confined relative paths"
                )
        if self.confined_region_crop_path == self.adjacent_diagram_crop_path:
            raise ValueError("corrective routing requires two distinct crop paths")
        return self


class VisionCorrectiveQueue(StrictModel):
    schema_version: Literal[1] = 1
    request_sha256: Sha256
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    reviewed_translation_sha256: Sha256
    scorecard_sha256: Sha256
    crop_manifest_path: NonEmptyString | None
    crop_manifest_sha256: Sha256 | None
    candidate: VisionCandidate
    fallback_candidate: VisionCandidate | None = None
    zdr: bool
    max_output_tokens: Annotated[int, Field(gt=0, le=MAX_VISION_OUTPUT_TOKENS)]
    prompt_version: NonEmptyString
    requested_region_ids: list[RegionId]
    entries: list[VisionCorrectiveQueueEntry]

    @model_validator(mode="after")
    def entries_cover_request_exactly(self) -> VisionCorrectiveQueue:
        observed = [entry.region_id for entry in self.entries]
        if self.requested_region_ids != observed:
            raise ValueError(
                "corrective queue entries must exactly match requested regions"
            )
        if len(observed) != len(set(observed)):
            raise ValueError("corrective queue region IDs must be unique")
        has_crops = bool(self.entries)
        if has_crops != (self.crop_manifest_path is not None):
            raise ValueError("non-empty corrective queues require a crop manifest path")
        if has_crops != (self.crop_manifest_sha256 is not None):
            raise ValueError(
                "non-empty corrective queues require a crop manifest digest"
            )
        return self


class VisionCorrectiveDecision(StrictModel):
    region_id: RegionId
    confined_region_crop_path: NonEmptyString
    adjacent_diagram_crop_path: NonEmptyString
    alternatives: list[NonEmptyString]
    proposed_english: NonEmptyString | None
    rationale: NonEmptyString
    disposition: VisionCorrectiveDisposition
    attempt: VisionAttempt

    @model_validator(mode="after")
    def disposition_matches_evidence(self) -> VisionCorrectiveDecision:
        if self.attempt.region_id != self.region_id:
            raise ValueError("corrective decision and attempt region IDs must match")
        success = self.attempt.success
        if (
            success is not None
            and success.finding.uncertainty == "blocking"
            and self.disposition != "needs_review"
        ):
            raise ValueError("blocking visual ambiguity must remain needs_review")
        if self.disposition == "proposed_revision":
            if success is None:
                raise ValueError(
                    "a proposed revision requires successful vision evidence"
                )
            finding = success.finding
            if (
                not finding.is_textual
                or finding.uncertainty == "blocking"
                or self.proposed_english != finding.english_instruction
            ):
                raise ValueError(
                    "a proposed revision requires non-blocking textual evidence"
                )
        elif self.proposed_english is not None:
            raise ValueError("unresolved corrective decisions cannot carry a revision")

        return self


class VisionCorrectiveReport(StrictModel):
    schema_version: Literal[1] = 1
    queue_path: NonEmptyString
    queue_sha256: Sha256
    request_sha256: Sha256
    crop_manifest_path: NonEmptyString | None
    crop_manifest_sha256: Sha256 | None
    benchmark_report_path: NonEmptyString | None
    benchmark_report_sha256: Sha256 | None
    requested_region_ids: list[RegionId]
    decisions: list[VisionCorrectiveDecision]
    network_requests: Annotated[int, Field(ge=0)]
    cache_hits: Annotated[int, Field(ge=0)]
    estimated_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    needs_review: Annotated[
        int,
        Field(
            ge=0,
            description="Queued corrective decisions that remain unresolved",
        ),
    ]

    @model_validator(mode="after")
    def decisions_cover_queue_exactly(self) -> VisionCorrectiveReport:
        observed = [decision.region_id for decision in self.decisions]
        if observed != self.requested_region_ids:
            raise ValueError(
                "corrective decisions must exactly cover the queued regions"
            )
        expected_unresolved = sum(
            decision.disposition == "needs_review" for decision in self.decisions
        )
        if self.needs_review != expected_unresolved:
            raise ValueError("corrective needs_review total is inconsistent")
        empty = not self.requested_region_ids
        optional_paths = (
            self.crop_manifest_path,
            self.crop_manifest_sha256,
            self.benchmark_report_path,
            self.benchmark_report_sha256,
        )
        if empty:
            if any(value is not None for value in optional_paths):
                raise ValueError(
                    "empty corrective reports cannot claim vision artifacts"
                )
            if any(
                value != 0
                for value in (
                    self.network_requests,
                    self.cache_hits,
                    self.estimated_network_cost,
                    self.actual_network_cost,
                )
            ):
                raise ValueError("empty corrective reports cannot claim vision usage")
        elif any(value is None for value in optional_paths):
            raise ValueError(
                "non-empty corrective reports require all vision artifacts"
            )
        return self


def run_vision_corrective_stage(
    ocr_json: Path,
    source_image: Path,
    reviewed_translation_json: Path,
    scorecard_json: Path,
    output_dir: Path,
    *,
    config: VisionCorrectiveConfig,
    client_factory: Callable[[VisionCandidate], httpx.Client] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> VisionCorrectiveReport:
    """Route only review-blocked visual ambiguity through two bounded crops.

    The normal translation packet is not involved. Successful provider calls are
    reused by the existing crop-vision cache, and a completed report is adopted
    only when every source/configuration identity still matches exactly.
    """

    ocr_path = Path(ocr_json)
    image_path = Path(source_image)
    translation_path = Path(reviewed_translation_json)
    score_path = Path(scorecard_json)
    destination = Path(output_dir)
    page = read_ocr_page(ocr_path)
    artifact = _read_translation_artifact(translation_path)
    scorecard = read_translation_scorecard(score_path)
    _audit_sources(page, artifact, scorecard, ocr_path, image_path)

    eligible = _eligible_regions(page, artifact, scorecard)
    requested = [region_id for region_id, _ in eligible]
    manifest: VisionCropManifest | None = None
    if requested:
        from .vision import create_vision_crop_manifest

        manifest = create_vision_crop_manifest(
            ocr_path,
            image_path,
            requested,
            destination,
            page_index=page.page_index,
        )

    queue = _build_queue(
        page,
        artifact,
        eligible,
        manifest,
        destination,
        ocr_path=ocr_path,
        image_path=image_path,
        translation_path=translation_path,
        scorecard_path=score_path,
        config=config,
    )
    destination.mkdir(parents=True, exist_ok=True)
    queue_path = destination / VISION_CORRECTIVE_QUEUE_NAME
    atomic_write_json(queue_path, queue)
    queue_sha = sha256_file(queue_path)

    report_path = destination / VISION_CORRECTIVE_REPORT_NAME
    cached = _read_cached_report(report_path, queue, queue_sha)
    if cached is not None:
        return cached

    if not requested:
        report = VisionCorrectiveReport(
            queue_path=VISION_CORRECTIVE_QUEUE_NAME,
            queue_sha256=queue_sha,
            request_sha256=queue.request_sha256,
            crop_manifest_path=None,
            crop_manifest_sha256=None,
            benchmark_report_path=None,
            benchmark_report_sha256=None,
            requested_region_ids=[],
            decisions=[],
            network_requests=0,
            cache_hits=0,
            estimated_network_cost=0.0,
            actual_network_cost=0.0,
            needs_review=0,
        )
        atomic_write_json(report_path, report)
        return report

    candidates = [config.candidate]
    if config.fallback_candidate is not None:
        candidates.append(config.fallback_candidate)
    benchmark = benchmark_vision_crops(
        ocr_path,
        image_path,
        requested,
        candidates,
        destination,
        page_index=page.page_index,
        zdr=config.zdr,
        max_output_tokens=config.max_output_tokens,
        timeout=config.timeout_seconds,
        prompt_version=config.prompt_version,
        client_factory=client_factory,
        monotonic=monotonic,
        stop_after_success=True,
    )
    persisted_manifest = read_vision_crop_manifest(
        destination / VISION_CROP_MANIFEST_NAME
    )
    _verify_manifest_matches_queue(queue, persisted_manifest)
    decisions = _decisions(queue, benchmark)
    report = VisionCorrectiveReport(
        queue_path=VISION_CORRECTIVE_QUEUE_NAME,
        queue_sha256=queue_sha,
        request_sha256=queue.request_sha256,
        crop_manifest_path=VISION_CROP_MANIFEST_NAME,
        crop_manifest_sha256=sha256_file(destination / VISION_CROP_MANIFEST_NAME),
        benchmark_report_path=VISION_BENCHMARK_REPORT_NAME,
        benchmark_report_sha256=sha256_file(destination / VISION_BENCHMARK_REPORT_NAME),
        requested_region_ids=requested,
        decisions=decisions,
        network_requests=benchmark.network_requests,
        cache_hits=benchmark.cache_hits,
        estimated_network_cost=benchmark.estimated_network_cost,
        actual_network_cost=benchmark.actual_network_cost,
        needs_review=sum(
            decision.disposition == "needs_review" for decision in decisions
        ),
    )
    atomic_write_json(report_path, report)
    return report


def read_vision_corrective_queue(path: Path) -> VisionCorrectiveQueue:
    return VisionCorrectiveQueue.model_validate_json(_read_bounded(Path(path)))


def read_vision_corrective_report(path: Path) -> VisionCorrectiveReport:
    return VisionCorrectiveReport.model_validate_json(_read_bounded(Path(path)))


def reviewed_unresolved_region_ids(
    reviewed_translation_json: Path,
    scorecard_json: Path,
    *,
    document_id: str,
    page_index: int,
) -> tuple[RegionId, ...]:
    """Return unresolved regions from the authoritative reviewed page artifacts.

    ``VisionCorrectiveReport.needs_review`` describes only regions that entered
    the visual correction queue. An empty queue therefore says nothing about the
    page's semantic disposition. The reviewed translation and its audited
    scorecard remain the authority for whether a no-op corrective stage may
    advance.
    """

    artifact = _read_translation_artifact(Path(reviewed_translation_json))
    if artifact.document_id != document_id or artifact.page_index != page_index:
        raise ValueError("reviewed translation belongs to another source page")
    scorecard = read_translation_scorecard(Path(scorecard_json))
    audit_translation_scorecard(artifact, scorecard)
    score_dispositions = {
        score.region_id: score.disposition for score in scorecard.regions
    }
    return tuple(
        result.region_id
        for result in artifact.result.results
        if result.needs_review
        or (result.review is not None and result.review.status == "needs_review")
        or score_dispositions[result.region_id] == "needs_review"
    )


def semantic_review_vision_evidence(
    report_path: Path,
    *,
    document_id: str,
    page_index: int,
    source_image_sha256: str,
) -> list[TranslationVisionEvidence]:
    """Load successful crop findings for a page-complete semantic re-review."""

    path = Path(report_path)
    report = read_vision_corrective_report(path)
    queue_path = (path.parent / report.queue_path).resolve()
    root = path.parent.resolve()
    if not queue_path.is_relative_to(root):
        raise ValueError("vision corrective queue path escapes its evidence directory")
    if sha256_file(queue_path) != report.queue_sha256:
        raise ValueError("vision corrective queue digest does not match its report")
    queue = read_vision_corrective_queue(queue_path)
    if (
        queue.document_id != document_id
        or queue.page_index != page_index
        or queue.source_image_sha256 != source_image_sha256
        or queue.request_sha256 != report.request_sha256
    ):
        raise ValueError("vision corrective evidence belongs to another source page")
    _verify_persisted_report_artifacts(path, report)
    report_sha = sha256_file(path)
    evidence: list[TranslationVisionEvidence] = []
    for decision in report.decisions:
        success = decision.attempt.success
        if success is None:
            continue
        finding = success.finding
        evidence.append(
            TranslationVisionEvidence(
                region_id=decision.region_id,
                evidence_path=path.name,
                evidence_sha256=report_sha,
                observed_source=finding.observed_source,
                is_textual=finding.is_textual,
                english_instruction=finding.english_instruction,
                uncertainty=finding.uncertainty,
                alternatives=list(finding.candidate_interpretations or []),
                rationale=finding.evidence_description,
            )
        )
    return evidence


def _audit_sources(
    page: OCRPage,
    artifact: TranslationArtifact,
    scorecard: TranslationScorecard,
    ocr_path: Path,
    image_path: Path,
) -> None:
    if page.document_id != artifact.document_id:
        raise ValueError("OCR and reviewed translation document identities differ")
    if page.page_index != artifact.page_index:
        raise ValueError("OCR and reviewed translation page indexes differ")
    if page.source_image_sha256 != artifact.source_image_sha256:
        raise ValueError("OCR and reviewed translation image identities differ")
    if sha256_file(image_path) != page.source_image_sha256:
        raise ValueError("source image does not match the OCR artifact")
    if not ocr_path.is_file():
        raise ValueError("OCR artifact is missing")
    audit_translation_scorecard(artifact, scorecard)


def _eligible_regions(
    page: OCRPage,
    artifact: TranslationArtifact,
    scorecard: TranslationScorecard,
) -> list[tuple[str, list[VisionEligibilityEvidence]]]:
    regions = {region.region_id: region for region in page.regions}
    results = {result.region_id: result for result in artifact.result.results}
    scores = {score.region_id: score for score in scorecard.regions}
    eligible: list[tuple[str, list[VisionEligibilityEvidence]]] = []
    for region_id in artifact.source_region_ids:
        if region_id not in regions:
            raise ValueError(
                f"reviewed translation region is missing from OCR: {region_id}"
            )
        result = results[region_id]
        score = scores[region_id]
        review_status = result.review.status if result.review is not None else None
        if (
            not result.needs_review
            or review_status != "needs_review"
            or score.disposition != "needs_review"
        ):
            continue
        evidence = _eligibility_evidence(result, score)
        if evidence:
            eligible.append((region_id, evidence))
    return eligible


def _eligibility_evidence(
    result: TranslationResult, score: RegionTranslationScore
) -> list[VisionEligibilityEvidence]:
    evidence: list[VisionEligibilityEvidence] = []
    for ambiguity in result.ambiguities:
        if ambiguity.blocking:
            evidence.append(
                VisionEligibilityEvidence(
                    kind="blocking_translation_ambiguity",
                    source="translation_ambiguity",
                    rationale=ambiguity.description,
                )
            )
    if result.review is not None:
        for finding in result.review.findings:
            normalized = (
                finding.category.strip().lower().replace("-", "_").replace(" ", "_")
            )
            kind = _ELIGIBLE_REVIEW_CATEGORIES.get(normalized)
            if finding.requires_human_review and kind is not None:
                evidence.append(
                    VisionEligibilityEvidence(
                        kind=kind,
                        source="review_finding",
                        rationale=finding.message,
                    )
                )
    for critical in score.critical_errors:
        evidence.append(
            VisionEligibilityEvidence(
                kind="diagram_ambiguity",
                source="scorecard",
                rationale=critical.description,
            )
        )
    for field_name, kind in _SEMANTIC_CRITERIA.items():
        criterion = getattr(score, field_name)
        if criterion.status == "fail" and criterion.notes is not None:
            evidence.append(
                VisionEligibilityEvidence(
                    kind=kind,  # type: ignore[arg-type]
                    source="scorecard",
                    rationale=criterion.notes,
                )
            )
    unique: list[VisionEligibilityEvidence] = []
    seen: set[tuple[str, str, str]] = set()
    for item in evidence:
        identity = (item.kind, item.source, item.rationale)
        if identity not in seen:
            seen.add(identity)
            unique.append(item)
    return unique


def _build_queue(
    page: OCRPage,
    artifact: TranslationArtifact,
    eligible: Sequence[tuple[str, list[VisionEligibilityEvidence]]],
    manifest: VisionCropManifest | None,
    destination: Path,
    *,
    ocr_path: Path,
    image_path: Path,
    translation_path: Path,
    scorecard_path: Path,
    config: VisionCorrectiveConfig,
) -> VisionCorrectiveQueue:
    ocr_regions = {region.region_id: region for region in page.regions}
    results = {result.region_id: result for result in artifact.result.results}
    crops = (
        {}
        if manifest is None
        else {record.region_id: record for record in manifest.regions}
    )
    entries = []
    for region_id, evidence in eligible:
        crop = crops[region_id]
        result = results[region_id]
        entries.append(
            VisionCorrectiveQueueEntry(
                region_id=region_id,
                reading_order=ocr_regions[region_id].reading_order,
                source_text_sha256=_sha(result.source_text.encode("utf-8")),
                prior_english=result.english,
                eligibility=evidence,
                confined_region_crop_path=crop.tight.relative_path,
                confined_region_crop_sha256=crop.tight.png_sha256,
                adjacent_diagram_crop_path=crop.context.relative_path,
                adjacent_diagram_crop_sha256=crop.context.png_sha256,
            )
        )
    crop_manifest_sha = (
        None
        if manifest is None
        else sha256_file(destination / VISION_CROP_MANIFEST_NAME)
    )
    payload = {
        "candidate": config.candidate.model_dump(mode="json"),
        "fallback_candidate": (
            None
            if config.fallback_candidate is None
            else config.fallback_candidate.model_dump(mode="json")
        ),
        "document_id": page.document_id,
        "entries": [entry.model_dump(mode="json") for entry in entries],
        "max_output_tokens": config.max_output_tokens,
        "page_index": page.page_index,
        "prompt_version": config.prompt_version,
        "source_ocr_sha256": sha256_file(ocr_path),
        "source_image_sha256": sha256_file(image_path),
        "reviewed_translation_sha256": sha256_file(translation_path),
        "scorecard_sha256": sha256_file(scorecard_path),
        "zdr": config.zdr,
    }
    return VisionCorrectiveQueue(
        request_sha256=_canonical_sha(payload),
        document_id=page.document_id,
        page_index=page.page_index,
        source_ocr_sha256=payload["source_ocr_sha256"],
        source_image_sha256=payload["source_image_sha256"],
        reviewed_translation_sha256=payload["reviewed_translation_sha256"],
        scorecard_sha256=payload["scorecard_sha256"],
        crop_manifest_path=(
            VISION_CROP_MANIFEST_NAME if manifest is not None else None
        ),
        crop_manifest_sha256=crop_manifest_sha,
        candidate=config.candidate,
        fallback_candidate=config.fallback_candidate,
        zdr=config.zdr,
        max_output_tokens=config.max_output_tokens,
        prompt_version=config.prompt_version,
        requested_region_ids=[entry.region_id for entry in entries],
        entries=entries,
    )


def _decisions(
    queue: VisionCorrectiveQueue, benchmark: VisionBenchmarkReport
) -> list[VisionCorrectiveDecision]:
    attempts_by_region: dict[str, list[VisionAttempt]] = {
        region_id: [] for region_id in queue.requested_region_ids
    }
    for attempt in benchmark.attempts:
        if attempt.region_id not in attempts_by_region:
            raise ValueError("vision attempt references an unexpected region")
        attempts_by_region[attempt.region_id].append(attempt)
    decisions: list[VisionCorrectiveDecision] = []
    for entry in queue.entries:
        region_attempts = attempts_by_region[entry.region_id]
        if not region_attempts:
            raise ValueError("corrective region has no vision attempt")
        attempt = next(
            (item for item in region_attempts if item.success is not None),
            region_attempts[-1],
        )
        success = attempt.success
        if success is None:
            failure = attempt.failure
            if failure is None:
                raise ValueError("failed vision attempt has no failure evidence")
            decisions.append(
                VisionCorrectiveDecision(
                    region_id=entry.region_id,
                    confined_region_crop_path=entry.confined_region_crop_path,
                    adjacent_diagram_crop_path=entry.adjacent_diagram_crop_path,
                    alternatives=[],
                    proposed_english=None,
                    rationale=failure.message,
                    disposition="needs_review",
                    attempt=attempt,
                )
            )
            continue
        finding = success.finding
        alternatives = list(finding.candidate_interpretations or [])
        proposed = (
            finding.english_instruction
            if finding.is_textual and finding.uncertainty != "blocking"
            else None
        )
        decisions.append(
            VisionCorrectiveDecision(
                region_id=entry.region_id,
                confined_region_crop_path=entry.confined_region_crop_path,
                adjacent_diagram_crop_path=entry.adjacent_diagram_crop_path,
                alternatives=alternatives,
                proposed_english=proposed,
                rationale=finding.evidence_description,
                disposition=(
                    "proposed_revision" if proposed is not None else "needs_review"
                ),
                attempt=attempt,
            )
        )
    return decisions


def _verify_manifest_matches_queue(
    queue: VisionCorrectiveQueue, manifest: VisionCropManifest
) -> None:
    if manifest.requested_region_ids != queue.requested_region_ids:
        raise ValueError("persisted crop manifest does not exactly cover the queue")
    records = {record.region_id: record for record in manifest.regions}
    for entry in queue.entries:
        record = records[entry.region_id]
        if (
            record.tight.relative_path != entry.confined_region_crop_path
            or record.tight.png_sha256 != entry.confined_region_crop_sha256
            or record.context.relative_path != entry.adjacent_diagram_crop_path
            or record.context.png_sha256 != entry.adjacent_diagram_crop_sha256
        ):
            raise ValueError(
                "persisted crop evidence differs from the corrective queue"
            )


def _verify_persisted_report_artifacts(
    path: Path, report: VisionCorrectiveReport
) -> None:
    root = path.parent.resolve()
    for relative, expected in (
        (report.crop_manifest_path, report.crop_manifest_sha256),
        (report.benchmark_report_path, report.benchmark_report_sha256),
    ):
        if relative is None:
            continue
        candidate = (root / relative).resolve()
        if (
            not candidate.is_relative_to(root)
            or not candidate.is_file()
            or sha256_file(candidate) != expected
        ):
            raise ValueError(
                f"vision corrective evidence artifact is missing or changed: {relative}"
            )


def _read_cached_report(
    path: Path, queue: VisionCorrectiveQueue, queue_sha: str
) -> VisionCorrectiveReport | None:
    if not path.is_file():
        return None
    try:
        report = read_vision_corrective_report(path)
    except (OSError, UnicodeDecodeError, ValidationError, ValueError):
        return None
    if (
        report.request_sha256 != queue.request_sha256
        or report.queue_sha256 != queue_sha
    ):
        return None
    if report.requested_region_ids != queue.requested_region_ids:
        return None
    if any(decision.attempt.status == "failure" for decision in report.decisions):
        # Keep successful per-region calls in the lower-level vision cache, but
        # retry only failed calls when this corrective stage is resumed.
        return None
    allowed_models = {queue.candidate.model}
    if queue.fallback_candidate is not None:
        allowed_models.add(queue.fallback_candidate.model)
    for entry, decision in zip(queue.entries, report.decisions, strict=True):
        if (
            decision.region_id != entry.region_id
            or decision.attempt.requested_model not in allowed_models
            or decision.confined_region_crop_path != entry.confined_region_crop_path
            or decision.adjacent_diagram_crop_path != entry.adjacent_diagram_crop_path
        ):
            return None
    try:
        _verify_persisted_report_artifacts(path, report)
    except (OSError, ValueError):
        return None
    return report


def _read_translation_artifact(path: Path) -> TranslationArtifact:
    return TranslationArtifact.model_validate_json(_read_bounded(path))


def _read_bounded(path: Path) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_ARTIFACT_BYTES + 1)
    if len(payload) > _MAX_ARTIFACT_BYTES:
        raise ValueError(f"artifact exceeds {_MAX_ARTIFACT_BYTES} bytes: {path}")
    return payload


def _canonical_sha(payload: Mapping[str, object]) -> str:
    return _sha(
        json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    )


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
