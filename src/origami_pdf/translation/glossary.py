from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json

from .models import GlossaryEntry, NonEmptyString, StrictModel

_MAX_GLOSSARY_JSON_BYTES = 8 * 1024 * 1024


class GlossaryArtifact(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    glossary_version: NonEmptyString
    reviewer: NonEmptyString
    reviewed_at: datetime
    entries: list[GlossaryEntry] = Field(default_factory=list)

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_is_timezone_aware(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("glossary review timestamp must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def terms_and_variants_are_unique(self) -> GlossaryArtifact:
        seen: set[str] = set()
        for entry in self.entries:
            for term in (entry.source_term, *entry.normalized_variants):
                if term in seen:
                    raise ValueError(
                        f"duplicate glossary canonical term or variant: {term!r}"
                    )
                seen.add(term)
        return self

    @property
    def accepted_entries(self) -> list[GlossaryEntry]:
        """Return the reviewed entries that may be sent for translation."""

        return [entry for entry in self.entries if entry.status == "accepted"]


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
