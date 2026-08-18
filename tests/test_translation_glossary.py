from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from origami_pdf.book_workflow import glossary_identity
from origami_pdf.translation import (
    GlossaryApplicabilityOverride,
    GlossaryArtifact,
    GlossaryEntry,
    GlossarySource,
    TranslationContext,
    TranslationItem,
    TranslationRequest,
    default_glossary,
    read_glossary,
    seed_default_glossary,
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


def artifact(
    *entries: GlossaryEntry,
    overrides: list[GlossaryApplicabilityOverride] | None = None,
) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="fold-terms-v1",
        reviewer="reviewer@example.test",
        reviewed_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC),
        entries=list(entries),
        applicability_overrides=list(overrides or []),
    )


def override(
    *,
    source_term: str = "谷折り",
    decision: Literal["include", "exclude"] = "include",
    reviewer: str = "region-reviewer@example.test",
    reviewed_at: datetime | None = None,
    reason: str = "Checked against the source region.",
    proposed_english: str | None = None,
    region_id: str = "p0001-r0001",
) -> GlossaryApplicabilityOverride:
    return GlossaryApplicabilityOverride(
        page_index=0,
        region_id=region_id,
        source_term=source_term,
        decision=decision,
        reviewer=reviewer,
        reviewed_at=reviewed_at or datetime(2026, 8, 16, 9, 0, tzinfo=UTC),
        reason=reason,
        proposed_english=proposed_english,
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


def test_bundled_default_glossary_is_reviewed_reusable_and_document_bound(
    tmp_path: Path,
) -> None:
    glossary = default_glossary(DOCUMENT_ID)
    terms = {item.source_term: item.english for item in glossary.entries}

    assert glossary.document_id == DOCUMENT_ID
    assert glossary.glossary_version == "origami-fukui-v1"
    assert len(glossary.entries) == 38
    assert terms["谷折り線"] == "valley fold line"
    assert terms["中割折り"] == "inside reverse fold"
    assert terms["裏も同様に"] == "repeat behind"
    assert all(item.status == "accepted" for item in glossary.entries)
    assert all(item.provenance == "bundled_default" for item in glossary.entries)
    assert all(not item.sources for item in glossary.entries)

    destination = tmp_path / "glossary" / "accepted.json"
    assert seed_default_glossary(destination, document_id=DOCUMENT_ID) is True
    assert read_glossary(destination) == glossary

    replacement = artifact(entry())
    write_glossary(destination, replacement)
    assert seed_default_glossary(destination, document_id=DOCUMENT_ID) is False
    assert read_glossary(destination) == replacement


def test_legacy_glossary_without_applicability_overrides_is_compatible() -> None:
    payload = artifact(entry()).model_dump(mode="json")
    payload.pop("applicability_overrides")

    restored = GlossaryArtifact.model_validate_json(json.dumps(payload))

    assert restored.applicability_overrides == []
    assert restored.accepted_entries == [entry()]


def test_glossary_rejects_duplicate_canonical_terms_and_variants() -> None:
    with pytest.raises(ValidationError, match="duplicate glossary canonical term"):
        artifact(
            entry(variants=["谷折"]),
            entry(source_term="谷折", status="candidate"),
        )


def test_exact_region_applicability_includes_and_excludes_only_the_bound_term() -> None:
    valley = entry(variants=["谷折"])
    mountain = entry(source_term="山折り")
    excluded = artifact(
        valley,
        mountain,
        overrides=[override(source_term="谷折", decision="exclude")],
    )
    included = artifact(
        valley,
        mountain,
        overrides=[
            override(
                decision="include",
                proposed_english="valley crease",
            )
        ],
    )

    assert excluded.applicable_entries(
        page_index=0,
        region_id="p0001-r0001",
        source_text="点線で谷折して戻す",
    ) == [mountain]
    assert included.applicable_entries(
        page_index=0,
        region_id="p0001-r0001",
        source_text="点線で谷折りする",
    ) == [valley, mountain]
    assert excluded.applicable_entries(
        page_index=0,
        region_id="p0001-r9999",
        source_text="谷折り",
    ) == [valley, mountain]


def test_applicability_override_requires_a_source_occurrence() -> None:
    glossary = artifact(
        entry(variants=["谷折"]),
        overrides=[override(decision="exclude")],
    )

    with pytest.raises(ValueError, match="no matching Japanese source occurrence"):
        glossary.applicable_entries(
            page_index=0,
            region_id="p0001-r0001",
            source_text="山折りする",
        )


def test_applicability_identity_uses_only_authoritative_content() -> None:
    binding = override(proposed_english="valley crease")
    glossary = artifact(entry(), overrides=[binding])
    evidence_edit = artifact(
        entry(),
        overrides=[
            binding.model_copy(
                update={
                    "reviewer": "second-reviewer@example.test",
                    "reviewed_at": datetime(2026, 8, 16, 10, 0, tzinfo=UTC),
                    "reason": "More detailed review evidence.",
                }
            )
        ],
    )
    binding_edit = artifact(
        entry(),
        overrides=[binding.model_copy(update={"proposed_english": "valley fold"})],
    )
    assert evidence_edit.authoritative_content == glossary.authoritative_content
    accepted = glossary.authoritative_content["accepted_entries"]
    assert isinstance(accepted, list)
    assert "provenance" not in accepted[0]
    assert glossary_identity(evidence_edit) == glossary_identity(glossary)
    assert binding_edit.authoritative_content != glossary.authoritative_content
    assert glossary_identity(binding_edit) != glossary_identity(glossary)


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
            reviewed_at=datetime(2026, 8, 15, 12, 30, tzinfo=UTC).replace(tzinfo=None),
            entries=[],
        )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"reviewer": "   "}, "must not be blank"),
        (
            {
                "reviewed_at": datetime(2026, 8, 16, 9, 0, tzinfo=UTC).replace(
                    tzinfo=None
                )
            },
            "timezone-aware",
        ),
        (
            {"decision": "exclude", "proposed_english": "valley crease"},
            "cannot propose English",
        ),
    ],
)
def test_applicability_override_strict_human_validation(
    changes: dict[str, object], message: str
) -> None:
    payload = override().model_dump()
    payload.update(changes)

    with pytest.raises(ValidationError, match=message):
        GlossaryApplicabilityOverride.model_validate(payload)


def test_applicability_override_requires_an_accepted_known_term() -> None:
    with pytest.raises(ValidationError, match="globally accepted"):
        artifact(
            entry(status="candidate"),
            overrides=[override()],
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
