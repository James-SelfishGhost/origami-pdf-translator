from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json

from .models import NonEmptyString, RegionId, StrictModel

if TYPE_CHECKING:
    from .workflow import TranslationArtifact

CriterionStatus = Literal["pass", "fail", "not_applicable"]
TranslationDisposition = Literal[
    "accepted", "revised", "needs_review", "false_positive"
]
CriticalSemanticErrorCategory = Literal[
    "fold_direction_or_type",
    "reference_point",
    "layer_count_repetition_or_symmetry",
    "measurement_or_label_loss",
]

_MAX_SCORECARD_JSON_BYTES = 16 * 1024 * 1024


class TranslationCriterion(StrictModel):
    status: CriterionStatus
    notes: NonEmptyString | None = None

    @field_validator("notes", mode="before")
    @classmethod
    def blank_notes_are_absent(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value


class CriticalSemanticError(StrictModel):
    category: CriticalSemanticErrorCategory
    description: NonEmptyString


class RegionTranslationScore(StrictModel):
    region_id: RegionId
    source_meaning_preserved: TranslationCriterion
    fold_type_and_direction: TranslationCriterion
    reference_point_or_edge: TranslationCriterion
    layer_repetition_and_symmetry: TranslationCriterion
    measurements_and_labels_preserved: TranslationCriterion
    terminology_consistency: TranslationCriterion
    natural_concise_english: TranslationCriterion
    safe_region_length: TranslationCriterion
    critical_errors: list[CriticalSemanticError] = Field(default_factory=list)
    disposition: TranslationDisposition
    notes: NonEmptyString | None = None

    @field_validator("notes", mode="before")
    @classmethod
    def blank_notes_are_absent(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def disposition_matches_review(self) -> RegionTranslationScore:
        categories = [error.category for error in self.critical_errors]
        if len(categories) != len(set(categories)):
            raise ValueError("critical semantic error categories must be unique")

        criteria = {
            "source meaning": self.source_meaning_preserved,
            "fold type/direction": self.fold_type_and_direction,
            "reference point/edge": self.reference_point_or_edge,
            "layer/repetition/symmetry": self.layer_repetition_and_symmetry,
            "measurements/labels": self.measurements_and_labels_preserved,
            "terminology consistency": self.terminology_consistency,
            "natural concise English": self.natural_concise_english,
            "safe region length": self.safe_region_length,
        }
        failed = [
            name for name, criterion in criteria.items() if criterion.status == "fail"
        ]

        if self.disposition in {"accepted", "revised"}:
            if self.critical_errors:
                raise ValueError(
                    "regions with critical semantic errors must be needs_review"
                )
            if failed:
                raise ValueError(
                    "regions with failed criteria must be needs_review: "
                    + ", ".join(failed)
                )
        if self.disposition == "false_positive" and self.critical_errors:
            raise ValueError(
                "false-positive regions cannot carry critical semantic errors"
            )
        return self


class TranslationScorecard(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    source_image_sha256: Sha256
    source_request_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    requested_region_ids: Annotated[list[RegionId], Field(min_length=1)]
    regions: Annotated[list[RegionTranslationScore], Field(min_length=1)]
    reviewer: NonEmptyString
    reviewed_at: datetime

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_has_timezone(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("reviewed_at must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def regions_cover_request_exactly_once(self) -> TranslationScorecard:
        requested = self.requested_region_ids
        scored = [region.region_id for region in self.regions]
        if len(requested) != len(set(requested)):
            raise ValueError("requested region IDs must be unique")
        if len(scored) != len(set(scored)):
            raise ValueError("scorecard region IDs must be unique")
        missing = sorted(set(requested) - set(scored))
        extra = sorted(set(scored) - set(requested))
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            raise ValueError(
                "scorecard regions do not match request: " + ", ".join(details)
            )
        return self


def audit_translation_scorecard(
    artifact: TranslationArtifact,
    scorecard: TranslationScorecard,
) -> None:
    """Verify scorecard identity and preservation against reviewed results."""

    identity_mismatches: list[str] = []
    if scorecard.document_id != artifact.document_id:
        identity_mismatches.append("document_id")
    if scorecard.source_image_sha256 != artifact.source_image_sha256:
        identity_mismatches.append("source_image_sha256")
    if scorecard.source_request_sha256 != artifact.request_sha256:
        identity_mismatches.append("source_request_sha256")
    if scorecard.page_index != artifact.page_index:
        identity_mismatches.append("page_index")
    if identity_mismatches:
        raise ValueError(
            "scorecard source identity mismatch: " + ", ".join(identity_mismatches)
        )

    requested = artifact.result.requested_region_ids
    if scorecard.requested_region_ids != requested:
        raise ValueError(
            "scorecard requested region IDs do not match the translation artifact"
        )
    if artifact.source_region_ids != requested:
        raise ValueError(
            "translation artifact source region IDs do not match its batch request"
        )

    scores_by_region = {score.region_id: score for score in scorecard.regions}
    for result in artifact.result.results:
        score = scores_by_region[result.region_id]
        review_status = result.review.status if result.review is not None else None
        if score.disposition == "false_positive":
            if review_status != "false_positive" or result.english is not None:
                raise ValueError(
                    f"false-positive score for region {result.region_id} does not "
                    "match a reviewed false-positive translation result"
                )
            continue
        if review_status == "false_positive":
            raise ValueError(
                f"false-positive region {result.region_id} cannot be scored as "
                f"{score.disposition}"
            )
        if score.disposition == "needs_review":
            continue
        if result.english is None:
            raise ValueError(
                f"accepted translation for region {result.region_id} has no English"
            )
        absent_tokens = [
            token for token in result.preserve_tokens if token not in result.english
        ]
        if absent_tokens:
            raise ValueError(
                f"accepted English for region {result.region_id} is missing "
                f"preserved tokens: {absent_tokens}"
            )


def read_translation_scorecard(path: Path) -> TranslationScorecard:
    """Read one bounded, strictly validated semantic scorecard."""

    path = Path(path)
    with path.open("rb") as stream:
        payload = stream.read(_MAX_SCORECARD_JSON_BYTES + 1)
    if len(payload) > _MAX_SCORECARD_JSON_BYTES:
        raise ValueError(
            "translation scorecard exceeds "
            f"{_MAX_SCORECARD_JSON_BYTES} byte input limit: {path}"
        )
    return TranslationScorecard.model_validate_json(payload)


def write_translation_scorecard(path: Path, scorecard: TranslationScorecard) -> None:
    """Atomically persist one deterministic semantic scorecard."""

    atomic_write_json(Path(path), scorecard)
