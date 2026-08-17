from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from origami_pdf.translation import (
    CriticalSemanticError,
    RegionTranslationScore,
    ReviewerFinding,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationCriterion,
    TranslationResult,
    TranslationReview,
    TranslationScorecard,
    TranslatorProvenance,
    audit_translation_scorecard,
)
from origami_pdf.translation.scorecard import (
    read_translation_scorecard,
    write_translation_scorecard,
)

DOCUMENT_ID = "a" * 64
SOURCE_IMAGE_SHA256 = "b" * 64
REQUEST_SHA256 = "c" * 64


def criterion(status: str = "pass") -> TranslationCriterion:
    notes = "The reviewed translation is incorrect." if status == "fail" else None
    return TranslationCriterion(status=status, notes=notes)  # type: ignore[arg-type]


def region_score(
    region_id: str,
    *,
    disposition: str = "accepted",
    **overrides: Any,
) -> RegionTranslationScore:
    values: dict[str, Any] = {
        "region_id": region_id,
        "source_meaning_preserved": criterion(),
        "fold_type_and_direction": criterion(),
        "reference_point_or_edge": criterion(),
        "layer_repetition_and_symmetry": criterion(),
        "measurements_and_labels_preserved": criterion(),
        "terminology_consistency": criterion(),
        "natural_concise_english": criterion(),
        "safe_region_length": criterion(),
        "critical_errors": [],
        "disposition": disposition,
    }
    values.update(overrides)
    return RegionTranslationScore(**values)


def translation_artifact(
    *,
    english: str | None = "Fold to A, leaving 10 mm.",
    false_positive: bool = False,
) -> TranslationArtifact:
    provenance = TranslatorProvenance(
        requested_model="provider/model",
        resolved_model="provider/model-version",
        provider="provider",
        prompt_version="v1",
    )
    review = (
        TranslationReview(
            status="false_positive",
            model="reviewer/model",
            provider="provider",
            findings=[
                ReviewerFinding(
                    region_id="r1",
                    severity="warning",
                    category="visual_evidence",
                    message="The crop shows a diagram marker rather than text.",
                    suggested_english=None,
                    requires_human_review=False,
                )
            ],
        )
        if false_positive
        else None
    )
    result = TranslationResult(
        region_id="r1",
        source_text="Aまで10 mm残して折る",
        english=english,
        glossary_terms=[],
        preserve_tokens=["A", "10 mm"],
        confidence="high",
        ambiguities=[],
        needs_review=False,
        review_reason=None,
        translator=provenance,
        review=review,
    )
    batch = TranslationBatchResult(
        requested_region_ids=["r1"],
        results=[result],
        provenance=provenance,
    )
    return TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=SOURCE_IMAGE_SHA256,
        request_sha256=REQUEST_SHA256,
        zdr=True,
        model="provider/model",
        prompt_version="v1",
        page_index=0,
        source_region_ids=["r1"],
        result=batch,
    )


def scorecard(**overrides: Any) -> TranslationScorecard:
    values: dict[str, Any] = {
        "document_id": DOCUMENT_ID,
        "source_image_sha256": SOURCE_IMAGE_SHA256,
        "source_request_sha256": REQUEST_SHA256,
        "page_index": 0,
        "requested_region_ids": ["r1"],
        "regions": [region_score("r1")],
        "reviewer": "semantic-review@example.com",
        "reviewed_at": datetime(2026, 8, 15, 12, 0, tzinfo=UTC),
    }
    values.update(overrides)
    return TranslationScorecard(**values)


def test_scorecard_requires_exact_region_coverage() -> None:
    with pytest.raises(ValidationError, match=r"missing=\['r2'\]"):
        scorecard(requested_region_ids=["r1", "r2"])

    with pytest.raises(ValidationError, match=r"extra=\['r2'\]"):
        scorecard(regions=[region_score("r1"), region_score("r2")])

    with pytest.raises(ValidationError, match="scorecard region IDs must be unique"):
        scorecard(regions=[region_score("r1"), region_score("r1")])


def test_scorecard_rejects_unknown_fields_and_naive_review_time() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        TranslationCriterion.model_validate({"status": "pass", "unexpected": True})
    assert (
        TranslationCriterion.model_validate({"status": "pass", "notes": ""}).notes
        is None
    )

    with pytest.raises(ValidationError, match="timezone-aware"):
        scorecard(
            reviewed_at=datetime(2026, 8, 15, 12, 0, tzinfo=UTC).replace(tzinfo=None)
        )


@pytest.mark.parametrize(
    "category",
    [
        "fold_direction_or_type",
        "reference_point",
        "layer_count_repetition_or_symmetry",
        "measurement_or_label_loss",
    ],
)
def test_accepted_or_revised_region_cannot_have_critical_error(
    category: Any,
) -> None:
    critical = CriticalSemanticError(
        category=category,
        description="The accepted English contains a critical semantic error.",
    )
    for disposition in ("accepted", "revised"):
        with pytest.raises(ValidationError, match="must be needs_review"):
            region_score(
                "r1",
                disposition=disposition,
                critical_errors=[critical],
            )

    needs_review = region_score(
        "r1",
        disposition="needs_review",
        critical_errors=[critical],
    )
    assert needs_review.disposition == "needs_review"


def test_accepted_or_revised_region_cannot_fail_critical_criterion() -> None:
    for disposition in ("accepted", "revised"):
        with pytest.raises(
            ValidationError, match="failed criteria must be needs_review"
        ):
            region_score(
                "r1",
                disposition=disposition,
                fold_type_and_direction=criterion("fail"),
            )


def test_audit_rejects_lost_preservation_token() -> None:
    with pytest.raises(ValueError, match=r"missing preserved tokens: \['10 mm'\]"):
        audit_translation_scorecard(
            translation_artifact(english="Fold to A."),
            scorecard(),
        )


def test_audit_rejects_source_request_hash_mismatch() -> None:
    reviewed = scorecard(source_request_sha256="d" * 64)
    with pytest.raises(ValueError, match="source_request_sha256"):
        audit_translation_scorecard(translation_artifact(), reviewed)


def test_audit_accepts_passing_reviewed_artifact() -> None:
    artifact = translation_artifact()
    reviewed = scorecard()

    assert audit_translation_scorecard(artifact, reviewed) is None
    assert reviewed.schema_version == 1
    assert reviewed.regions[0].disposition == "accepted"


def test_false_positive_score_cannot_carry_critical_error() -> None:
    critical = CriticalSemanticError(
        category="reference_point",
        description="The crop remains semantically ambiguous.",
    )

    with pytest.raises(ValidationError, match="cannot carry critical"):
        region_score(
            "r1",
            disposition="false_positive",
            critical_errors=[critical],
        )


def test_false_positive_score_requires_matching_resolved_review() -> None:
    failed_inapplicable_criterion = region_score(
        "r1",
        disposition="false_positive",
        fold_type_and_direction=criterion("fail"),
    )
    false_positive_scorecard = scorecard(regions=[failed_inapplicable_criterion])
    false_positive_artifact = translation_artifact(
        english=None,
        false_positive=True,
    )

    assert (
        audit_translation_scorecard(
            false_positive_artifact,
            false_positive_scorecard,
        )
        is None
    )
    with pytest.raises(ValueError, match="cannot be scored as accepted"):
        audit_translation_scorecard(false_positive_artifact, scorecard())
    with pytest.raises(ValueError, match="does not match"):
        audit_translation_scorecard(
            translation_artifact(),
            false_positive_scorecard,
        )


def test_scorecard_round_trips_strictly(tmp_path: Path) -> None:
    reviewed = scorecard()
    destination = tmp_path / "scorecard.json"

    write_translation_scorecard(destination, reviewed)

    assert read_translation_scorecard(destination) == reviewed
