from __future__ import annotations

import math
import re
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

NonEmptyString = Annotated[str, Field(min_length=1)]
RegionId = Annotated[str, Field(min_length=1, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")]
_BASE64_PAYLOAD_RE = re.compile(r"[A-Za-z0-9+/]*={0,2}")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class GlossarySource(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    region_id: RegionId
    evidence_text: NonEmptyString


class GlossaryEntry(StrictModel):
    source_term: NonEmptyString
    normalized_variants: list[NonEmptyString] = Field(default_factory=list)
    english: NonEmptyString
    part_of_speech: NonEmptyString | None = None
    sources: list[GlossarySource] = Field(default_factory=list)
    provenance: Literal["document", "bundled_default"] = Field(
        default="document",
        exclude_if=lambda value: value == "document",
    )
    status: Literal["candidate", "accepted", "rejected"]
    notes: str | None = None

    @field_validator("normalized_variants")
    @classmethod
    def variants_are_unique(cls, variants: list[str]) -> list[str]:
        if len(variants) != len(set(variants)):
            raise ValueError("normalized glossary variants must be unique")
        return variants

    @model_validator(mode="after")
    def accepted_entries_have_review_provenance(self) -> GlossaryEntry:
        if (
            self.status == "accepted"
            and self.provenance == "document"
            and not self.sources
        ):
            raise ValueError(
                "accepted document glossary entries require at least one source"
            )
        if self.provenance == "bundled_default":
            if self.status != "accepted":
                raise ValueError("bundled default glossary entries must be accepted")
            if self.sources:
                raise ValueError(
                    "bundled default glossary entries must not claim document sources"
                )
        return self


class TranslationContext(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    step_number: NonEmptyString | None = None
    page_title: NonEmptyString | None = None
    preceding_text: list[NonEmptyString] = Field(default_factory=list)
    following_text: list[NonEmptyString] = Field(default_factory=list)
    notes: str | None = None


class TranslationLayoutHint(StrictModel):
    source_box: tuple[float, float, float, float]
    orientation: Literal["horizontal", "vertical", "unknown"]

    @field_validator("source_box")
    @classmethod
    def source_box_is_normalized(
        cls, box: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        left, top, right, bottom = box
        if not all(math.isfinite(value) for value in box):
            raise ValueError("source_box coordinates must be finite")
        if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
            raise ValueError("source_box must be a positive normalized rectangle")
        return box


class TranslationItem(StrictModel):
    region_id: RegionId
    source_text: NonEmptyString
    preserve_tokens: list[NonEmptyString] = Field(default_factory=list)
    reading_order: Annotated[int, Field(ge=0)] | None = None
    ocr_confidence: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    layout: TranslationLayoutHint | None = None

    @field_validator("preserve_tokens")
    @classmethod
    def preserve_tokens_are_unique(cls, tokens: list[str]) -> list[str]:
        if len(tokens) != len(set(tokens)):
            raise ValueError("preserve tokens must be unique")
        return tokens


class TranslationRequest(StrictModel):
    items: Annotated[list[TranslationItem], Field(min_length=1)]
    context: TranslationContext
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    image_data_urls: list[NonEmptyString] = Field(default_factory=list, repr=False)

    @field_validator("image_data_urls")
    @classmethod
    def images_are_local_data_urls(cls, urls: list[str]) -> list[str]:
        for url in urls:
            header, separator, encoded = url.partition(",")
            if separator != "," or header not in {
                "data:image/gif;base64",
                "data:image/jpeg;base64",
                "data:image/png;base64",
                "data:image/webp;base64",
            }:
                raise ValueError(
                    "images must be base64 data URLs for GIF, JPEG, PNG, or WebP"
                )
            if (
                not encoded
                or len(encoded) % 4 != 0
                or _BASE64_PAYLOAD_RE.fullmatch(encoded) is None
            ):
                raise ValueError("image data URL contains invalid base64")
        return urls

    @model_validator(mode="after")
    def request_is_consistent(self) -> TranslationRequest:
        region_ids = [item.region_id for item in self.items]
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("translation request region IDs must be unique")
        if any(entry.status != "accepted" for entry in self.glossary):
            raise ValueError("translation request glossary entries must be accepted")
        return self


class TranslationReviewItem(StrictModel):
    region_id: RegionId
    source_text: NonEmptyString
    draft_english: NonEmptyString
    preserve_tokens: list[NonEmptyString] = Field(default_factory=list)
    reading_order: Annotated[int, Field(ge=0)] | None = None
    draft_confidence: Literal["high", "medium", "low"]
    draft_needs_review: bool
    draft_review_reason: NonEmptyString | None = None
    layout: TranslationLayoutHint | None = None

    @field_validator("preserve_tokens")
    @classmethod
    def preserve_tokens_are_unique(cls, tokens: list[str]) -> list[str]:
        if len(tokens) != len(set(tokens)):
            raise ValueError("preserve tokens must be unique")
        return tokens

    @model_validator(mode="after")
    def draft_is_reviewable(self) -> TranslationReviewItem:
        if self.draft_needs_review and self.draft_review_reason is None:
            raise ValueError(
                "draft_review_reason is required when draft_needs_review is true"
            )
        if not self.draft_needs_review and self.draft_review_reason is not None:
            raise ValueError(
                "draft_review_reason must be null when draft_needs_review is false"
            )
        absent = [
            token for token in self.preserve_tokens if token not in self.draft_english
        ]
        if absent and not self.draft_needs_review:
            raise ValueError(f"draft English omits preserve tokens: {absent}")
        return self


class TranslationVisionEvidence(StrictModel):
    """Bounded crop finding supplied to the semantic reviewer as evidence."""

    region_id: RegionId
    evidence_path: NonEmptyString
    evidence_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    observed_source: str
    is_textual: bool
    english_instruction: NonEmptyString | None
    uncertainty: Literal["none", "low", "moderate", "blocking"]
    alternatives: list[NonEmptyString] = Field(default_factory=list)
    rationale: NonEmptyString

    @model_validator(mode="after")
    def uncertainty_controls_proposal(self) -> TranslationVisionEvidence:
        if self.uncertainty == "blocking" and self.english_instruction is not None:
            raise ValueError("blocking vision evidence cannot propose English")
        if self.is_textual and self.uncertainty != "blocking":
            if self.english_instruction is None:
                raise ValueError(
                    "non-blocking textual vision evidence requires English"
                )
        elif self.english_instruction is not None:
            raise ValueError(
                "English is only allowed for non-blocking textual vision evidence"
            )
        return self


class TranslationReviewRequest(StrictModel):
    items: Annotated[list[TranslationReviewItem], Field(min_length=1)]
    context: TranslationContext
    glossary: list[GlossaryEntry] = Field(default_factory=list)
    vision_evidence: list[TranslationVisionEvidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def request_is_consistent(self) -> TranslationReviewRequest:
        region_ids = [item.region_id for item in self.items]
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("review request region IDs must be unique")
        if any(entry.status != "accepted" for entry in self.glossary):
            raise ValueError("review request glossary entries must be accepted")
        evidence_ids = [evidence.region_id for evidence in self.vision_evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("vision evidence region IDs must be unique")
        unknown = sorted(set(evidence_ids) - set(region_ids))
        if unknown:
            raise ValueError(
                f"vision evidence contains unrequested region IDs: {unknown}"
            )
        return self


class TranslationAmbiguity(StrictModel):
    description: NonEmptyString
    options: list[NonEmptyString] = Field(default_factory=list)
    blocking: bool


class TranslatorProvenance(StrictModel):
    requested_model: NonEmptyString
    resolved_model: NonEmptyString
    provider: NonEmptyString | None
    prompt_version: NonEmptyString


class ReviewerFinding(StrictModel):
    region_id: RegionId
    severity: Literal["info", "warning", "error", "critical"]
    category: NonEmptyString
    message: NonEmptyString
    suggested_english: NonEmptyString | None = None
    requires_human_review: bool


class TranslationReview(StrictModel):
    status: Literal["accepted", "revised", "needs_review", "false_positive"]
    model: NonEmptyString
    provider: NonEmptyString | None = None
    findings: list[ReviewerFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def false_positive_is_resolved_and_evidenced(self) -> TranslationReview:
        if self.status != "false_positive":
            return self
        if not self.findings or any(
            not finding.message.strip() for finding in self.findings
        ):
            raise ValueError("false-positive reviews require evidence")
        if any(finding.severity == "critical" for finding in self.findings):
            raise ValueError("false-positive reviews cannot carry critical findings")
        if any(finding.suggested_english is not None for finding in self.findings):
            raise ValueError("false-positive reviews cannot suggest English")
        if any(finding.requires_human_review for finding in self.findings):
            raise ValueError("false-positive reviews must be resolved")
        return self


class TranslationResult(StrictModel):
    region_id: RegionId
    source_text: NonEmptyString
    english: NonEmptyString | None
    glossary_terms: list[NonEmptyString]
    preserve_tokens: list[NonEmptyString]
    confidence: Literal["high", "medium", "low"]
    ambiguities: list[TranslationAmbiguity]
    needs_review: bool
    review_reason: NonEmptyString | None
    translator: TranslatorProvenance
    review: TranslationReview | None = None

    @model_validator(mode="after")
    def review_state_is_consistent(self) -> TranslationResult:
        if self.needs_review and self.review_reason is None:
            raise ValueError("review_reason is required when needs_review is true")
        if not self.needs_review and self.review_reason is not None:
            raise ValueError("review_reason must be null when needs_review is false")
        if self.ambiguities and not self.needs_review:
            raise ValueError("results with ambiguities must require review")
        if self.confidence == "low" and not self.needs_review:
            raise ValueError("low-confidence results must require review")
        if len(self.glossary_terms) != len(set(self.glossary_terms)):
            raise ValueError("glossary terms must be unique")
        if len(self.preserve_tokens) != len(set(self.preserve_tokens)):
            raise ValueError("preserve tokens must be unique")
        review = self.review
        if review is not None and review.status == "false_positive":
            if self.english is not None:
                raise ValueError("false-positive results cannot carry English")
            if self.needs_review:
                raise ValueError("false-positive results must be review-resolved")
            if any(finding.region_id != self.region_id for finding in review.findings):
                raise ValueError(
                    "false-positive review evidence must reference the result region"
                )
        elif self.english is None:
            raise ValueError("textual translation results require English")
        return self


class UsageMetadata(StrictModel):
    #: Successfully settled provider responses represented by this usage record.
    #: Aggregates leave this unknown when any constituent record predates it.
    requests: Annotated[int, Field(ge=1)] | None = None
    prompt_tokens: Annotated[int, Field(ge=0)] | None = None
    completion_tokens: Annotated[int, Field(ge=0)] | None = None
    total_tokens: Annotated[int, Field(ge=0)] | None = None
    #: Provider-reported reasoning tokens. Absent metadata stays unknown; it is
    #: never estimated from the visible completion.
    reasoning_tokens: Annotated[int, Field(ge=0)] | None = None
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None


class BilledResponse(StrictModel):
    """One provider response's sanitized identity, provenance, and metering.

    It is parsed before any strict model-content validation, so a response the
    provider already billed stays accountable even when its content is
    rejected. It never carries model content, prompt text, or raw response
    bytes.
    """

    schema_version: Literal[1] = 1
    response_id: str | None = None
    created: int | None = None
    provenance: TranslatorProvenance
    usage: UsageMetadata | None = None
    #: Provider-measured cost, or this run's priced completion when the
    #: provider metered tokens but reported no cost. `None` means neither was
    #: available; it never means the response was free.
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    #: The pre-dispatch estimate this exact request was dispatched under.
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None


class FailedModelResponse(StrictModel):
    """One billed response whose model content failed strict validation."""

    schema_version: Literal[1] = 1
    billed: BilledResponse
    #: Sanitized by the adapter before it reaches here. It reports why strict
    #: validation rejected the response, never the rejected content itself.
    reason: NonEmptyString


class TranslationBatchResult(StrictModel):
    requested_region_ids: Annotated[list[RegionId], Field(min_length=1)]
    results: Annotated[list[TranslationResult], Field(min_length=1)]
    response_id: str | None = None
    created: int | None = None
    provenance: TranslatorProvenance
    usage: UsageMetadata | None = None
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def results_match_request_one_to_one(self) -> TranslationBatchResult:
        requested = self.requested_region_ids
        returned = [result.region_id for result in self.results]
        if len(requested) != len(set(requested)):
            raise ValueError("requested region IDs must be unique")
        if len(returned) != len(set(returned)):
            raise ValueError("translation result region IDs must be unique")
        missing = sorted(set(requested) - set(returned))
        extra = sorted(set(returned) - set(requested))
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            raise ValueError(
                "translation results do not match request: " + ", ".join(details)
            )
        for result in self.results:
            if result.translator != self.provenance:
                raise ValueError(
                    f"translator provenance mismatch for region {result.region_id}"
                )
        return self


class ReviewerBatchResult(StrictModel):
    requested_region_ids: Annotated[list[RegionId], Field(min_length=1)]
    status: Literal["accepted", "revised", "needs_review"]
    model: NonEmptyString
    provider: NonEmptyString | None = None
    findings: list[ReviewerFinding]

    @model_validator(mode="after")
    def findings_reference_requested_regions(self) -> ReviewerBatchResult:
        if len(self.requested_region_ids) != len(set(self.requested_region_ids)):
            raise ValueError("requested region IDs must be unique")
        unknown = sorted(
            {finding.region_id for finding in self.findings}
            - set(self.requested_region_ids)
        )
        if unknown:
            raise ValueError(f"review findings contain unknown region IDs: {unknown}")
        return self
