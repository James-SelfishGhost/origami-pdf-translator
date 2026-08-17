from datetime import UTC, datetime
from pathlib import Path

import pytest

from origami_pdf.translation import (
    ReviewerFinding,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationResult,
    TranslationReview,
    TranslatorProvenance,
    apply_translation_revisions,
)
from origami_pdf.translation.revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
)


def test_legacy_model_revision_file_validates_without_human_provenance() -> None:
    legacy = {
        "schema_version": 1,
        "source_request_sha256": "a" * 64,
        "reviewer_model": "reviewer/model",
        "reviewer_provider": "provider",
        "accepted_region_ids": ["r1"],
        "revisions": [],
    }

    revision = TranslationRevisionFile.model_validate(legacy)

    assert revision.model_dump(mode="json", exclude_none=True) == legacy


def test_human_revision_provenance_round_trips_with_model_provenance() -> None:
    revision = TranslationRevisionFile(
        source_request_sha256="a" * 64,
        reviewer_model="reviewer/model",
        reviewer_provider="provider",
        accepted_region_ids=["r1"],
        revisions=[],
        reviewer="Ada Lovelace",
        reviewed_at=datetime(2026, 8, 16, 12, 30, tzinfo=UTC),
    )

    round_tripped = TranslationRevisionFile.model_validate_json(
        revision.model_dump_json()
    )

    assert round_tripped == revision
    assert round_tripped.reviewer_model == "reviewer/model"
    assert round_tripped.reviewer_provider == "provider"
    assert round_tripped.reviewer == "Ada Lovelace"
    assert round_tripped.reviewed_at == datetime(2026, 8, 16, 12, 30, tzinfo=UTC)


@pytest.mark.parametrize(
    ("reviewer", "reviewed_at"),
    [
        pytest.param("Ada Lovelace", None, id="missing-reviewed-at"),
        pytest.param(
            None,
            datetime(2026, 8, 16, tzinfo=UTC),
            id="missing-reviewer",
        ),
        pytest.param("", datetime(2026, 8, 16, tzinfo=UTC), id="empty"),
        pytest.param("   ", datetime(2026, 8, 16, tzinfo=UTC), id="blank"),
        pytest.param(
            "Ada Lovelace",
            datetime(2026, 8, 16, tzinfo=UTC).replace(tzinfo=None),
            id="naive-timestamp",
        ),
    ],
)
def test_human_revision_provenance_requires_complete_valid_identity(
    reviewer: str | None,
    reviewed_at: datetime | None,
) -> None:
    with pytest.raises(ValueError):
        TranslationRevisionFile(
            source_request_sha256="a" * 64,
            reviewer_model="reviewer/model",
            accepted_region_ids=["r1"],
            revisions=[],
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )


def test_revision_application_rejects_translation_artifact_output_collision_before_read(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    artifact_bytes = b"not valid translation JSON\n"
    artifact_path.write_bytes(artifact_bytes)
    revision_path.write_text("not valid revision JSON\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite the translation artifact"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            artifact_path,
        )

    assert artifact_path.read_bytes() == artifact_bytes


def test_revision_application_rejects_revision_file_output_collision_before_read(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    revision_bytes = b"not valid revision JSON\n"
    artifact_path.write_text("not valid translation JSON\n", encoding="utf-8")
    revision_path.write_bytes(revision_bytes)

    with pytest.raises(ValueError, match="must not overwrite the revision file"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            revision_path,
        )

    assert revision_path.read_bytes() == revision_bytes


def test_revision_application_detects_symlink_output_collision(tmp_path: Path) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    output_path = tmp_path / "output.json"
    artifact_path.write_text("not valid translation JSON\n", encoding="utf-8")
    revision_path.write_text("not valid revision JSON\n", encoding="utf-8")
    output_path.symlink_to(artifact_path)

    with pytest.raises(ValueError, match="must not overwrite the translation artifact"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            output_path,
        )


def test_needs_review_revision_applies_proposed_english_while_remaining_blocked(
    tmp_path: Path,
) -> None:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    result = TranslationResult(
        region_id="r1",
        source_text="Aまで折る",
        english="Fold to A.",
        glossary_terms=[],
        preserve_tokens=["A"],
        confidence="high",
        ambiguities=[],
        needs_review=False,
        review_reason=None,
        translator=provenance,
    )
    artifact = TranslationArtifact(
        document_id="a" * 64,
        source_image_sha256="b" * 64,
        request_sha256="c" * 64,
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=0,
        source_region_ids=["r1"],
        result=TranslationBatchResult(
            requested_region_ids=["r1"],
            results=[result],
            provenance=provenance,
        ),
    )
    revision = TranslationRevisionFile(
        source_request_sha256=artifact.request_sha256,
        reviewer_model="reviewer/model",
        reviewer_provider="provider",
        accepted_region_ids=[],
        revisions=[
            TranslationRevisionEntry(
                region_id="r1",
                disposition="needs_review",
                severity="critical",
                category="reference_point",
                rationale="The OCR does not identify which point is A.",
                english="Fold the edge to A.",
            )
        ],
        reviewer="Ada Lovelace",
        reviewed_at=datetime(2026, 8, 16, 12, 30, tzinfo=UTC),
    )
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    output_path = tmp_path / "reviewed.json"
    artifact_path.write_text(artifact.model_dump_json(), encoding="utf-8")
    revision_path.write_text(revision.model_dump_json(), encoding="utf-8")
    revision_bytes = revision_path.read_bytes()

    reviewed = apply_translation_revisions(
        artifact_path,
        revision_path,
        output_path,
    )

    reviewed_result = reviewed.result.results[0]
    assert reviewed_result.english == "Fold the edge to A."
    assert reviewed_result.needs_review is True
    assert reviewed_result.review_reason == revision.revisions[0].rationale
    assert reviewed_result.review is not None
    assert reviewed_result.review.status == "needs_review"
    assert reviewed_result.review.findings[0].requires_human_review is True
    assert reviewed_result.review.model == revision.reviewer_model
    assert reviewed_result.review.provider == revision.reviewer_provider
    assert revision_path.read_bytes() == revision_bytes


def test_critical_revision_cannot_be_auto_accepted() -> None:
    with pytest.raises(ValueError, match="critical findings"):
        TranslationRevisionEntry(
            region_id="r1",
            english="Fold to A.",
            disposition="revised",
            severity="critical",
            rationale="Fold direction changed.",
        )


def test_false_positive_review_requires_resolved_noncritical_evidence() -> None:
    with pytest.raises(ValueError, match="require evidence"):
        TranslationReview(
            status="false_positive",
            model="reviewer/model",
        )

    with pytest.raises(ValueError, match="cannot carry critical"):
        TranslationReview(
            status="false_positive",
            model="reviewer/model",
            findings=[
                ReviewerFinding(
                    region_id="r1",
                    severity="critical",
                    category="visual_evidence",
                    message="The crop is inconclusive.",
                    suggested_english=None,
                    requires_human_review=False,
                )
            ],
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"english": "Not text."}, "cannot carry English"),
        ({"severity": "critical"}, "cannot be critical"),
        ({"rationale": " "}, "require a rationale"),
    ),
)
def test_false_positive_revision_rejects_invalid_content(
    overrides: dict[str, str],
    message: str,
) -> None:
    values = {
        "region_id": "r1",
        "disposition": "false_positive",
        "severity": "warning",
        "rationale": "The crop shows a diagram marker rather than text.",
    }
    values.update(overrides)

    with pytest.raises(ValueError, match=message):
        TranslationRevisionEntry(**values)


def test_false_positive_revision_preserves_exact_batch_coverage_without_english(
    tmp_path: Path,
) -> None:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    results = [
        TranslationResult(
            region_id=region_id,
            source_text=source_text,
            english=english,
            glossary_terms=[],
            preserve_tokens=[],
            confidence="high",
            ambiguities=[],
            needs_review=False,
            review_reason=None,
            translator=provenance,
        )
        for region_id, source_text, english in (
            ("text", "折る", "Fold."),
            ("marker", "○", "Circle."),
        )
    ]
    false_positive_review = TranslationReview(
        status="false_positive",
        model="reviewer/model",
        findings=[
            ReviewerFinding(
                region_id="marker",
                severity="warning",
                category="visual_evidence",
                message="The crop shows a diagram marker rather than text.",
                suggested_english=None,
                requires_human_review=False,
            )
        ],
    )
    with pytest.raises(ValueError, match="cannot carry English"):
        TranslationResult.model_validate(
            {
                **results[1].model_dump(mode="json"),
                "review": false_positive_review.model_dump(mode="json"),
            }
        )
    artifact = TranslationArtifact(
        document_id="a" * 64,
        source_image_sha256="b" * 64,
        request_sha256="c" * 64,
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=0,
        source_region_ids=["text", "marker"],
        result=TranslationBatchResult(
            requested_region_ids=["text", "marker"],
            results=results,
            provenance=provenance,
        ),
    )
    revision = TranslationRevisionFile(
        source_request_sha256=artifact.request_sha256,
        reviewer_model="reviewer/model",
        accepted_region_ids=["text"],
        revisions=[
            TranslationRevisionEntry(
                region_id="marker",
                disposition="false_positive",
                severity="warning",
                category="visual_evidence",
                rationale="The crop shows a diagram marker rather than text.",
            )
        ],
    )
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    output_path = tmp_path / "reviewed.json"
    artifact_path.write_text(artifact.model_dump_json(), encoding="utf-8")
    revision_path.write_text(revision.model_dump_json(), encoding="utf-8")

    reviewed = apply_translation_revisions(
        artifact_path,
        revision_path,
        output_path,
    )

    assert reviewed.source_region_ids == ["text", "marker"]
    assert reviewed.result.requested_region_ids == ["text", "marker"]
    assert [result.region_id for result in reviewed.result.results] == [
        "text",
        "marker",
    ]
    marker = reviewed.result.results[1]
    assert marker.english is None
    assert marker.needs_review is False
    assert marker.review is not None
    assert marker.review.status == "false_positive"
    assert marker.review.findings[0].message == revision.revisions[0].rationale


@pytest.mark.parametrize(
    ("source_request_sha256", "accepted_region_ids", "english", "message"),
    [
        pytest.param(
            "d" * 64,
            [],
            "Fold to A.",
            "source hash",
            id="source-hash",
        ),
        pytest.param(
            "c" * 64,
            ["extra"],
            "Fold to A.",
            "review region mismatch",
            id="exact-coverage",
        ),
        pytest.param(
            "c" * 64,
            [],
            "Fold.",
            "omitted preserve tokens",
            id="preserve-token",
        ),
    ],
)
def test_human_revision_application_remains_strict(
    tmp_path: Path,
    source_request_sha256: str,
    accepted_region_ids: list[str],
    english: str,
    message: str,
) -> None:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    artifact = TranslationArtifact(
        document_id="a" * 64,
        source_image_sha256="b" * 64,
        request_sha256="c" * 64,
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=0,
        source_region_ids=["r1"],
        result=TranslationBatchResult(
            requested_region_ids=["r1"],
            results=[
                TranslationResult(
                    region_id="r1",
                    source_text="Aまで折る",
                    english="Fold to A.",
                    glossary_terms=[],
                    preserve_tokens=["A"],
                    confidence="high",
                    ambiguities=[],
                    needs_review=False,
                    review_reason=None,
                    translator=provenance,
                )
            ],
            provenance=provenance,
        ),
    )
    revision = TranslationRevisionFile(
        source_request_sha256=source_request_sha256,
        reviewer_model="reviewer/model",
        reviewer_provider="provider",
        accepted_region_ids=accepted_region_ids,
        revisions=[
            TranslationRevisionEntry(
                region_id="r1",
                english=english,
                severity="warning",
                rationale="Human-corrected translation.",
            )
        ],
        reviewer="Ada Lovelace",
        reviewed_at=datetime(2026, 8, 16, 12, 30, tzinfo=UTC),
    )
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    output_path = tmp_path / "reviewed.json"
    artifact_path.write_text(artifact.model_dump_json(), encoding="utf-8")
    revision_path.write_text(revision.model_dump_json(), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        apply_translation_revisions(artifact_path, revision_path, output_path)

    assert not output_path.exists()
