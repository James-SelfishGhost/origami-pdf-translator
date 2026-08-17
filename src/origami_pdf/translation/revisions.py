from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json

from .models import ReviewerFinding, StrictModel, TranslationReview
from .workflow import TranslationArtifact


class TranslationRevisionEntry(StrictModel):
    region_id: Annotated[str, Field(min_length=1)]
    english: Annotated[str, Field(min_length=1)] | None = None
    disposition: Literal["revised", "needs_review", "false_positive"] = "revised"
    severity: Literal["info", "warning", "error", "critical"]
    category: Annotated[str, Field(min_length=1)] = "translation"
    rationale: Annotated[str, Field(min_length=1)]

    @model_validator(mode="after")
    def validate_disposition(self) -> TranslationRevisionEntry:
        if self.disposition == "revised" and self.english is None:
            raise ValueError("revised entries require corrected English")
        if self.disposition == "revised" and self.severity == "critical":
            raise ValueError("critical findings must remain needs_review")
        if self.disposition == "false_positive":
            if not self.rationale.strip():
                raise ValueError("false-positive entries require a rationale")
            if self.english is not None:
                raise ValueError("false-positive entries cannot carry English")
            if self.severity == "critical":
                raise ValueError("false-positive entries cannot be critical")
        return self


class TranslationRevisionFile(StrictModel):
    schema_version: Annotated[int, Field(ge=1)] = 1
    source_request_sha256: Sha256
    reviewer_model: Annotated[str, Field(min_length=1)]
    reviewer_provider: Annotated[str, Field(min_length=1)] | None = None
    accepted_region_ids: list[Annotated[str, Field(min_length=1)]]
    revisions: list[TranslationRevisionEntry]
    reviewer: Annotated[str, Field(min_length=1)] | None = None
    reviewed_at: datetime | None = None

    @field_validator("reviewer")
    @classmethod
    def reviewer_is_not_blank(cls, reviewer: str | None) -> str | None:
        if reviewer is not None and not reviewer.strip():
            raise ValueError("reviewer must not be blank")
        return reviewer

    @field_validator("reviewed_at")
    @classmethod
    def reviewed_at_has_timezone(cls, reviewed_at: datetime | None) -> datetime | None:
        if reviewed_at is not None and (
            reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None
        ):
            raise ValueError("reviewed_at must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def validate_human_provenance(self) -> TranslationRevisionFile:
        if (self.reviewer is None) != (self.reviewed_at is None):
            raise ValueError("reviewer and reviewed_at must be provided together")
        return self

    @model_validator(mode="after")
    def validate_region_sets(self) -> TranslationRevisionFile:
        accepted = self.accepted_region_ids
        revised = [entry.region_id for entry in self.revisions]
        if len(accepted) != len(set(accepted)):
            raise ValueError("accepted region IDs must be unique")
        if len(revised) != len(set(revised)):
            raise ValueError("revised region IDs must be unique")
        overlap = sorted(set(accepted) & set(revised))
        if overlap:
            raise ValueError(f"accepted and revised region IDs overlap: {overlap}")
        return self


def apply_translation_revisions(
    artifact_path: Path,
    revision_path: Path,
    output_path: Path,
) -> TranslationArtifact:
    """Apply an explicit, provenance-bearing review without modifying the source artifact."""

    resolved_artifact_path = Path(artifact_path).expanduser().resolve(strict=True)
    resolved_revision_path = Path(revision_path).expanduser().resolve(strict=True)
    resolved_output_path = Path(output_path).expanduser().resolve(strict=False)
    if resolved_output_path == resolved_artifact_path:
        raise ValueError("revision output must not overwrite the translation artifact")
    if resolved_output_path == resolved_revision_path:
        raise ValueError("revision output must not overwrite the revision file")

    artifact = TranslationArtifact.model_validate_json(
        resolved_artifact_path.read_text(encoding="utf-8")
    )
    revision = TranslationRevisionFile.model_validate_json(
        resolved_revision_path.read_text(encoding="utf-8")
    )
    if revision.source_request_sha256 != artifact.request_sha256:
        raise ValueError("revision source hash does not match translation artifact")

    requested = set(artifact.source_region_ids)
    accepted = set(revision.accepted_region_ids)
    revisions = {entry.region_id: entry for entry in revision.revisions}
    reviewed = accepted | set(revisions)
    if reviewed != requested:
        missing = sorted(requested - reviewed)
        extra = sorted(reviewed - requested)
        raise ValueError(f"review region mismatch: missing={missing}, extra={extra}")

    results = []
    for result in artifact.result.results:
        entry = revisions.get(result.region_id)
        if entry is None:
            review = TranslationReview(
                status="accepted",
                model=revision.reviewer_model,
                provider=revision.reviewer_provider,
            )
            results.append(
                result.model_copy(
                    update={
                        "confidence": "high",
                        "ambiguities": [],
                        "needs_review": False,
                        "review_reason": None,
                        "review": review,
                    }
                )
            )
            continue

        if entry.english is not None:
            absent_tokens = [
                token for token in result.preserve_tokens if token not in entry.english
            ]
            if absent_tokens:
                raise ValueError(
                    f"revision omitted preserve tokens for region {result.region_id}: "
                    f"{absent_tokens}"
                )
        finding = ReviewerFinding(
            region_id=result.region_id,
            severity=entry.severity,
            category=entry.category,
            message=entry.rationale,
            suggested_english=entry.english,
            requires_human_review=entry.disposition == "needs_review",
        )
        if entry.disposition == "needs_review":
            review = TranslationReview(
                status="needs_review",
                model=revision.reviewer_model,
                provider=revision.reviewer_provider,
                findings=[finding],
            )
            results.append(
                result.model_copy(
                    update={
                        "english": (
                            result.english if entry.english is None else entry.english
                        ),
                        "needs_review": True,
                        "review_reason": entry.rationale,
                        "review": review,
                    }
                )
            )
            continue
        if entry.disposition == "false_positive":
            review = TranslationReview(
                status="false_positive",
                model=revision.reviewer_model,
                provider=revision.reviewer_provider,
                findings=[finding],
            )
            results.append(
                result.model_copy(
                    update={
                        "english": None,
                        "confidence": "high",
                        "ambiguities": [],
                        "needs_review": False,
                        "review_reason": None,
                        "review": review,
                    }
                )
            )
            continue
        review = TranslationReview(
            status="revised",
            model=revision.reviewer_model,
            provider=revision.reviewer_provider,
            findings=[finding],
        )
        results.append(
            result.model_copy(
                update={
                    "english": entry.english,
                    "confidence": "high",
                    "ambiguities": [],
                    "needs_review": False,
                    "review_reason": None,
                    "review": review,
                }
            )
        )

    reviewed_batch = artifact.result.model_copy(update={"results": results})
    reviewed_artifact = artifact.model_copy(update={"result": reviewed_batch})
    reviewed_artifact = TranslationArtifact.model_validate(
        reviewed_artifact.model_dump(mode="json")
    )
    atomic_write_json(resolved_output_path, reviewed_artifact)
    return reviewed_artifact
