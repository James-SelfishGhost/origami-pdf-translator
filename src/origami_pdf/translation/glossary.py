from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json

from .models import GlossaryEntry, NonEmptyString, RegionId, StrictModel

_MAX_GLOSSARY_JSON_BYTES = 8 * 1024 * 1024


class GlossaryApplicabilityOverride(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    region_id: RegionId
    source_term: NonEmptyString
    decision: Literal["include", "exclude"]
    reviewer: NonEmptyString
    reviewed_at: datetime
    reason: NonEmptyString
    proposed_english: NonEmptyString | None = None

    @field_validator("reviewer", "reason", "proposed_english")
    @classmethod
    def human_text_is_not_blank(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("glossary applicability human text must not be blank")
        return value

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_is_timezone_aware(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError(
                "glossary applicability review timestamp must be timezone-aware"
            )
        return reviewed_at

    @model_validator(mode="after")
    def proposal_is_an_include_decision(self) -> GlossaryApplicabilityOverride:
        if self.decision == "exclude" and self.proposed_english is not None:
            raise ValueError("excluded glossary applicability cannot propose English")
        return self

    @property
    def authoritative_content(self) -> dict[str, object]:
        """Return binding content, excluding review-evidence metadata."""

        return {
            "decision": self.decision,
            "page_index": self.page_index,
            "proposed_english": self.proposed_english,
            "region_id": self.region_id,
            "source_term": self.source_term,
        }


class GlossaryArtifact(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    glossary_version: NonEmptyString
    reviewer: NonEmptyString
    reviewed_at: datetime
    entries: list[GlossaryEntry] = Field(default_factory=list)
    applicability_overrides: list[GlossaryApplicabilityOverride] = Field(
        default_factory=list
    )

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_is_timezone_aware(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("glossary review timestamp must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def terms_variants_and_overrides_are_consistent(self) -> GlossaryArtifact:
        terms: dict[str, GlossaryEntry] = {}
        for entry in self.entries:
            for term in (entry.source_term, *entry.normalized_variants):
                if term in terms:
                    raise ValueError(
                        f"duplicate glossary canonical term or variant: {term!r}"
                    )
                terms[term] = entry

        seen_overrides: set[tuple[int, str, str]] = set()
        for override in self.applicability_overrides:
            entry = terms.get(override.source_term)
            if entry is None:
                raise ValueError(
                    "glossary applicability source_term must match a canonical "
                    "term or normalized variant"
                )
            if entry.status != "accepted":
                raise ValueError(
                    "glossary applicability overrides require a globally accepted entry"
                )
            identity = (
                override.page_index,
                override.region_id,
                entry.source_term,
            )
            if identity in seen_overrides:
                raise ValueError(
                    "duplicate glossary applicability override for page, region, and term"
                )
            seen_overrides.add(identity)
        return self

    @property
    def accepted_entries(self) -> list[GlossaryEntry]:
        """Return the reviewed entries that may be sent for translation."""

        return [entry for entry in self.entries if entry.status == "accepted"]

    def applicable_entries(
        self,
        *,
        page_index: int,
        region_id: str,
        source_text: str,
    ) -> list[GlossaryEntry]:
        """Return accepted bindings after exact overrides for one source region."""

        applicable = list(self.accepted_entries)
        for override in self.applicability_overrides:
            if override.page_index != page_index or override.region_id != region_id:
                continue
            entry = next(
                entry
                for entry in self.accepted_entries
                if override.source_term
                in (entry.source_term, *entry.normalized_variants)
            )
            occurrences = (entry.source_term, *entry.normalized_variants)
            if not any(term in source_text for term in occurrences):
                raise ValueError(
                    "glossary applicability override has no matching Japanese "
                    f"source occurrence on page {page_index}, region {region_id!r}"
                )
            if override.decision == "exclude":
                applicable = [
                    candidate
                    for candidate in applicable
                    if candidate.source_term != entry.source_term
                ]
        return applicable

    def overrides_for_page(
        self, page_index: int
    ) -> list[GlossaryApplicabilityOverride]:
        """Return one page's overrides in stable binding-identity order."""

        return sorted(
            (
                override
                for override in self.applicability_overrides
                if override.page_index == page_index
            ),
            key=lambda override: (override.region_id, override.source_term),
        )

    @property
    def authoritative_content(self) -> dict[str, object]:
        """Return glossary content that affects binding and cache identity."""

        return {
            "accepted_entries": [
                entry.model_dump(mode="json") for entry in self.accepted_entries
            ],
            "applicability_overrides": [
                override.authoritative_content
                for override in sorted(
                    self.applicability_overrides,
                    key=lambda item: (
                        item.page_index,
                        item.region_id,
                        item.source_term,
                    ),
                )
            ],
            "document_id": self.document_id,
            "glossary_version": self.glossary_version,
        }


def _read_bounded(path: Path) -> bytes:
    with path.open("rb") as stream:
        payload = stream.read(_MAX_GLOSSARY_JSON_BYTES + 1)
    if len(payload) > _MAX_GLOSSARY_JSON_BYTES:
        raise ValueError(
            f"glossary artifact exceeds {_MAX_GLOSSARY_JSON_BYTES} byte input limit: {path}"
        )
    return payload


def read_glossary(path: Path) -> GlossaryArtifact:
    """Read and strictly validate one reviewed glossary artifact."""

    path = Path(path)
    return GlossaryArtifact.model_validate_json(_read_bounded(path))


def write_glossary(path: Path, glossary: GlossaryArtifact) -> None:
    """Atomically persist one reviewed glossary artifact as deterministic JSON."""

    atomic_write_json(Path(path), glossary)
