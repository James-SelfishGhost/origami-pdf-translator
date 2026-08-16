from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal

import pytest
from pydantic import ValidationError

from origami_pdf.translation import (
    GlossaryArtifact,
    GlossaryEntry,
    GlossarySource,
    TranslationContext,
    TranslationItem,
    TranslationRequest,
    read_glossary,
    write_glossary,
)

DOCUMENT_ID = "a" * 64


def source(*, region_id: str = "p0001-r0001") -> GlossarySource:
    return GlossarySource(
        page_index=0,
        region_id=region_id,
        evidence_text="谷折り",
    )


def entry(
    *,
    source_term: str = "谷折り",
    variants: list[str] | None = None,
    status: Literal["candidate", "accepted", "rejected"] = "accepted",
) -> GlossaryEntry:
    return GlossaryEntry(
        source_term=source_term,
        normalized_variants=variants or [],
        english="valley fold",
        sources=[source()] if status == "accepted" else [],
        status=status,
    )


def artifact(*entries: GlossaryEntry) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="fold-terms-v1",
        reviewer="reviewer@example.test",
        reviewed_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC),
        entries=list(entries),
    )


def test_reviewed_glossary_round_trips_atomically(tmp_path) -> None:
    glossary = artifact(
        entry(variants=["谷折"]),
        entry(source_term="仮語", status="candidate"),
        entry(source_term="旧語", status="rejected"),
    )
    path = tmp_path / "reviewed-glossary.json"

    write_glossary(path, glossary)

    restored = read_glossary(path)
    assert restored == glossary
    assert restored.schema_version == 1
    assert [item.source_term for item in restored.accepted_entries] == ["谷折り"]


def test_glossary_rejects_duplicate_canonical_terms_and_variants() -> None:
    with pytest.raises(ValidationError, match="duplicate glossary canonical term"):
        artifact(
            entry(variants=["谷折"]),
            entry(source_term="谷折", status="candidate"),
        )


def test_glossary_reader_rejects_unknown_fields(tmp_path) -> None:
    payload = artifact(entry()).model_dump(mode="json")
    payload["unexpected"] = True
    path = tmp_path / "invalid-glossary.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        read_glossary(path)


def test_glossary_rejects_naive_review_timestamp() -> None:
    with pytest.raises(ValidationError, match="timezone-aware"):
        GlossaryArtifact(
            document_id=DOCUMENT_ID,
            glossary_version="fold-terms-v1",
            reviewer="reviewer@example.test",
            reviewed_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC).replace(
                tzinfo=None
            ),
            entries=[],
        )


def test_accepted_entry_requires_source_provenance() -> None:
    with pytest.raises(ValidationError, match="require at least one source"):
        GlossaryEntry(
            source_term="谷折り",
            english="valley fold",
            status="accepted",
        )


@pytest.mark.parametrize("status", ["candidate", "rejected"])
def test_translation_request_rejects_unaccepted_glossary_entries(status: str) -> None:
    with pytest.raises(ValidationError, match="glossary entries must be accepted"):
        TranslationRequest(
            items=[TranslationItem(region_id="p0001-r0001", source_text="谷折り")],
            context=TranslationContext(page_index=0),
            glossary=[entry(status=status)],
        )
