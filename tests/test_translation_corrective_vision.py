from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

import origami_pdf.translation.review as translation_review
from origami_pdf.book_workflow import BookWorkflowConfig, build_full_book_spec
from origami_pdf.full_book import BookStage
from origami_pdf.manifest import atomic_write_json
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.review_queue import ReviewCategory
from origami_pdf.translation import (
    CriticalSemanticError,
    RegionReviewOutcome,
    RegionTranslationScore,
    ReviewerFinding,
    TranslationAmbiguity,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationCriterion,
    TranslationResult,
    TranslationReview,
    TranslationReviewBatchResult,
    TranslationScorecard,
    TranslatorProvenance,
    UsageMetadata,
    VisionCandidate,
    VisionCorrectiveConfig,
    VisionCorrectiveDecision,
    read_translation_scorecard,
    read_vision_corrective_queue,
    read_vision_crop_manifest,
    review_translation_packet,
    run_vision_corrective_stage,
)
from origami_pdf.translation.glossary import GlossaryArtifact

API_KEY = "corrective-vision-test-key"
DOCUMENT_ID = hashlib.sha256(b"book.pdf").hexdigest()
MODEL = "z-ai/glm-5.2"
REGION_IDS = ("p0001-r0001", "p0001-r0002")
BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
PROVENANCE = TranslatorProvenance(
    requested_model=MODEL,
    resolved_model=MODEL,
    provider="fixture",
    prompt_version="translation-test-v1",
)


class _NoBilledReviewCalls:
    def drain_billed_failures(self) -> tuple[object, ...]:
        return ()


def candidate() -> VisionCandidate:
    return VisionCandidate(
        model="google/gemini-3.1-flash-lite",
        provider="google-vertex",
        endpoint_tag="google-vertex:vision",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=0.25,
        output_usd_per_million_tokens=1.5,
        internal_reasoning_usd_per_million_tokens=1.5,
        image_token_model="gemini3_fixed",
    )


def criterion(status: str = "pass", notes: str | None = None) -> TranslationCriterion:
    return TranslationCriterion(status=status, notes=notes)  # type: ignore[arg-type]


def fixture_artifacts(
    tmp_path: Path, *, second_visual_ambiguity: bool = False
) -> tuple[Path, Path, Path, Path, TranslationArtifact]:
    image_path = tmp_path / "source.png"
    image = Image.new("RGB", (600, 500), "white")
    for x in range(90, 510):
        image.putpixel((x, 205), (20, 20, 20))
    image.save(image_path, format="PNG")
    image_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
    regions = (
        OCRRegion(
            region_id=REGION_IDS[0],
            page_index=0,
            polygon=((0.15, 0.4), (0.35, 0.4), (0.35, 0.46), (0.15, 0.46)),
            text="点Aまで谷折り",
            confidence=0.5,
            orientation="horizontal",
            reading_order=0,
            kind="text",
            backend=BACKEND,
        ),
        OCRRegion(
            region_id=REGION_IDS[1],
            page_index=0,
            polygon=((0.55, 0.4), (0.8, 0.4), (0.8, 0.46), (0.55, 0.46)),
            text="折り目をつける",
            confidence=0.9,
            orientation="horizontal",
            reading_order=1,
            kind="text",
            backend=BACKEND,
        ),
    )
    page = OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha,
        page_index=0,
        width_px=600,
        height_px=500,
        regions=regions,
        backend=BACKEND,
    )
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, page)

    results: list[TranslationResult] = []
    for index, region in enumerate(regions):
        visual = index == 0 or second_visual_ambiguity
        finding = ReviewerFinding(
            region_id=region.region_id,
            severity="critical" if visual else "error",
            category="ocr_ambiguity" if visual else "terminology",
            message=(
                "OCR and the adjacent point marker leave the target ambiguous."
                if visual
                else "Terminology needs editorial review."
            ),
            suggested_english=None,
            requires_human_review=True,
        )
        results.append(
            TranslationResult(
                region_id=region.region_id,
                source_text=region.text,
                english="Valley-fold to point A." if index == 0 else "Make a crease.",
                glossary_terms=[],
                preserve_tokens=["A"] if index == 0 else [],
                confidence="medium",
                ambiguities=(
                    [
                        TranslationAmbiguity(
                            description="The OCR may name point A or point B.",
                            options=["point A", "point B"],
                            blocking=True,
                        )
                    ]
                    if visual
                    else []
                ),
                needs_review=True,
                review_reason=finding.message,
                translator=PROVENANCE,
                review=TranslationReview(
                    status="needs_review",
                    model="review-model",
                    provider="fixture",
                    findings=[finding],
                ),
            )
        )
    artifact = TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha,
        request_sha256=hashlib.sha256(b"reviewed translation").hexdigest(),
        zdr=True,
        model=MODEL,
        prompt_version="translation-test-v1",
        page_index=0,
        source_region_ids=list(REGION_IDS),
        result=TranslationBatchResult(
            requested_region_ids=list(REGION_IDS),
            results=results,
            provenance=PROVENANCE,
            cost=0.001,
        ),
    )
    translation_path = tmp_path / "reviewed.json"
    atomic_write_json(translation_path, artifact)

    scores: list[RegionTranslationScore] = []
    for index, region_id in enumerate(REGION_IDS):
        visual = index == 0 or second_visual_ambiguity
        scores.append(
            RegionTranslationScore(
                region_id=region_id,
                source_meaning_preserved=criterion(),
                fold_type_and_direction=criterion(),
                reference_point_or_edge=criterion(),
                layer_repetition_and_symmetry=criterion(),
                measurements_and_labels_preserved=criterion(),
                terminology_consistency=(
                    criterion()
                    if visual
                    else criterion("fail", "Use the accepted glossary term.")
                ),
                natural_concise_english=criterion(),
                safe_region_length=criterion(),
                critical_errors=(
                    [
                        CriticalSemanticError(
                            category="reference_point",
                            description="The diagram target cannot be resolved from text.",
                        )
                    ]
                    if visual
                    else []
                ),
                disposition="needs_review",
                notes="Blocked semantic review.",
            )
        )
    scorecard = TranslationScorecard(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_sha,
        source_request_sha256=artifact.request_sha256,
        page_index=0,
        requested_region_ids=list(REGION_IDS),
        regions=scores,
        reviewer="semantic-review-model",
        reviewed_at=datetime(2026, 8, 16, tzinfo=UTC),
    )
    scorecard_path = tmp_path / "scorecard.json"
    atomic_write_json(scorecard_path, scorecard)
    return ocr_path, image_path, translation_path, scorecard_path, artifact


def vision_response(
    region_id: str,
    *,
    blocking: bool = False,
    model: str | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    finding = {
        "region_id": region_id,
        "observed_source": "点Aまで谷折り",
        "is_textual": True,
        "english_instruction": None if blocking else "Valley-fold to point A.",
        "uncertainty": "blocking" if blocking else "low",
        "evidence_description": (
            "The crop does not distinguish point A from point B."
            if blocking
            else "The confined text and adjacent diagram identify point A."
        ),
        "candidate_interpretations": (
            ["Valley-fold to point A.", "Valley-fold to point B."]
            if blocking
            else ["Valley-fold to point A."]
        ),
    }
    return {
        "id": f"vision-{region_id}",
        "model": model or candidate().model,
        "provider": provider or "Google Vertex",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps(finding)},
            }
        ],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 60,
            "total_tokens": 1260,
            "cost": 0.0008,
            "completion_tokens_details": {"reasoning_tokens": 5},
            "prompt_tokens_details": {"cached_tokens": 0},
        },
        "cost": 0.0009,
    }


def requested_region(request: httpx.Request) -> str:
    payload = json.loads(request.content)
    context = json.loads(payload["messages"][1]["content"][0]["text"])
    return context["region_id"]


def run_corrective(
    paths: tuple[Path, Path, Path, Path, TranslationArtifact],
    output: Path,
    handler: Any,
):
    ocr, image, reviewed, scorecard, _ = paths
    return run_vision_corrective_stage(
        ocr,
        image,
        reviewed,
        scorecard,
        output,
        config=VisionCorrectiveConfig(candidate=candidate()),
        client_factory=lambda _: httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_book_corrective_stage_is_opt_in() -> None:
    glossary = GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="test-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 16, tzinfo=UTC),
        entries=[],
    )
    normal = build_full_book_spec(
        BookWorkflowConfig(reference_pages=(0,)),
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=glossary,
    )
    corrective = build_full_book_spec(
        BookWorkflowConfig(
            reference_pages=(0,),
            vision_corrective=VisionCorrectiveConfig(candidate=candidate()),
        ),
        document_id=DOCUMENT_ID,
        page_count=1,
        glossary=glossary,
    )

    assert BookStage.VISION_CORRECT not in normal.stages
    assert corrective.stages == tuple(BookStage)
    assert (
        normal.stage_configuration(BookStage.TRANSLATE).config_sha256
        == corrective.stage_configuration(BookStage.TRANSLATE).config_sha256
    )


def test_eligibility_exact_crops_and_dedicated_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    paths = fixture_artifacts(tmp_path)
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return httpx.Response(200, json=vision_response(requested_region(request)))

    output = tmp_path / "corrective"
    report = run_corrective(paths, output, handler)
    assert report.requested_region_ids == [REGION_IDS[0]]
    queue = read_vision_corrective_queue(output / "vision-corrective.queue.json")
    assert queue.requested_region_ids == [REGION_IDS[0]]
    assert {item.kind for item in queue.entries[0].eligibility} == {
        "blocking_translation_ambiguity",
        "ocr_ambiguity",
        "diagram_ambiguity",
    }

    manifest = read_vision_crop_manifest(output / "crop-manifest.json")
    crops = manifest.regions[0]
    assert crops.tight.pixel_box != (0, 0, 600, 500)
    assert crops.context.pixel_box != (0, 0, 600, 500)
    assert crops.tight.area_ratio < crops.context.area_ratio < 0.70
    assert queue.entries[0].confined_region_crop_path == crops.tight.relative_path
    assert queue.entries[0].adjacent_diagram_crop_path == crops.context.relative_path
    content = payloads[0]["messages"][1]["content"]
    assert [part["type"] for part in content] == ["text", "image_url", "image_url"]

    decision = report.decisions[0]
    assert decision.disposition == "proposed_revision"
    assert decision.alternatives == ["Valley-fold to point A."]
    success = decision.attempt.success
    assert success is not None
    provenance = success.provenance
    assert provenance.requested_model == candidate().model
    assert provenance.resolved_model == candidate().model
    assert provenance.provider == "Google Vertex"
    assert provenance.zdr is False
    assert provenance.usage.total_tokens == 1260
    assert provenance.actual_cost == 0.0009
    assert provenance.tight_crop_sha256 == crops.tight.png_sha256
    assert provenance.context_crop_sha256 == crops.context.png_sha256


def test_unresolved_visual_ambiguity_stays_needs_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    paths = fixture_artifacts(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=vision_response(requested_region(request), blocking=True)
        )

    report = run_corrective(paths, tmp_path / "blocked", handler)
    decision = report.decisions[0]
    assert report.needs_review == 1
    assert decision.disposition == "needs_review"
    assert decision.proposed_english is None
    invalid = decision.model_dump()
    invalid["disposition"] = "proposed_revision"
    invalid["proposed_english"] = "Valley-fold to point A."
    with pytest.raises(ValidationError, match="blocking visual ambiguity"):
        VisionCorrectiveDecision.model_validate(invalid)


def test_resume_reuses_success_and_retries_only_failed_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    paths = fixture_artifacts(tmp_path, second_visual_ambiguity=True)
    calls = {region_id: 0 for region_id in REGION_IDS}

    def handler(request: httpx.Request) -> httpx.Response:
        region_id = requested_region(request)
        calls[region_id] += 1
        if region_id == REGION_IDS[1] and calls[region_id] == 1:
            return httpx.Response(503, json={"error": {"message": "temporary"}})
        return httpx.Response(200, json=vision_response(region_id))

    output = tmp_path / "resume"
    first = run_corrective(paths, output, handler)
    second = run_corrective(paths, output, handler)
    assert [item.attempt.status for item in first.decisions] == ["success", "failure"]
    assert calls == {REGION_IDS[0]: 1, REGION_IDS[1]: 2}
    assert second.cache_hits == 1
    assert second.network_requests == 1
    assert [item.attempt.status for item in second.decisions] == ["success", "success"]


def test_corrective_vision_uses_fallback_only_after_primary_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    paths = fixture_artifacts(tmp_path, second_visual_ambiguity=True)
    primary = candidate()
    fallback = primary.model_copy(
        update={
            "model": "google/fallback-vision",
            "provider": "Fallback Provider",
            "endpoint_tag": "fallback:vision",
        }
    )
    calls: list[tuple[str, str]] = []

    def client_factory(route: VisionCandidate) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            region_id = requested_region(request)
            calls.append((route.model, region_id))
            if route.model == primary.model and region_id == REGION_IDS[1]:
                return httpx.Response(
                    503, json={"error": {"message": "primary unavailable"}}
                )
            return httpx.Response(
                200,
                json=vision_response(
                    region_id,
                    model=route.model,
                    provider=route.provider,
                ),
            )

        return httpx.Client(transport=httpx.MockTransport(handler))

    ocr, image, reviewed, scorecard, _ = paths
    report = run_vision_corrective_stage(
        ocr,
        image,
        reviewed,
        scorecard,
        tmp_path / "fallback",
        config=VisionCorrectiveConfig(
            candidate=primary,
            fallback_candidate=fallback,
        ),
        client_factory=client_factory,
    )

    assert calls == [
        (primary.model, REGION_IDS[0]),
        (primary.model, REGION_IDS[1]),
        (fallback.model, REGION_IDS[1]),
    ]
    assert report.network_requests == 3
    assert [decision.attempt.requested_model for decision in report.decisions] == [
        primary.model,
        fallback.model,
    ]
    assert all(decision.attempt.status == "success" for decision in report.decisions)


def test_vision_finding_is_re_scored_by_page_consistent_semantic_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    paths = fixture_artifacts(tmp_path)
    report_dir = tmp_path / "vision"
    run_corrective(
        paths,
        report_dir,
        lambda request: httpx.Response(
            200, json=vision_response(requested_region(request))
        ),
    )
    captured = []

    class FakeReviewer(_NoBilledReviewCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_review_cost(self, request: Any) -> float:
            return 0.001

        def review(self, request: Any) -> TranslationReviewBatchResult:
            captured.append(request)
            outcomes = []
            evidenced = {item.region_id: item for item in request.vision_evidence}
            for item in request.items:
                common = {
                    "source_meaning_preserved": criterion(),
                    "fold_type_and_direction": criterion(),
                    "reference_point_or_edge": criterion(),
                    "layer_repetition_and_symmetry": criterion(),
                    "measurements_and_labels_preserved": criterion(),
                    "terminology_consistency": criterion(),
                    "natural_concise_english": criterion(),
                    "safe_region_length": criterion(),
                    "critical_errors": [],
                }
                if item.region_id in evidenced:
                    outcomes.append(
                        RegionReviewOutcome(
                            region_id=item.region_id,
                            disposition="revised",
                            corrected_english=evidenced[
                                item.region_id
                            ].english_instruction,
                            severity="warning",
                            category="vision_corrective",
                            rationale="Bounded visual evidence resolves point A.",
                            notes="Re-scored by the semantic reviewer.",
                            **common,
                        )
                    )
                else:
                    outcomes.append(
                        RegionReviewOutcome(
                            region_id=item.region_id,
                            disposition="accepted",
                            corrected_english=None,
                            severity="info",
                            category="semantic",
                            rationale=None,
                            notes="No change required on re-review.",
                            **common,
                        )
                    )
            reviewer = TranslatorProvenance(
                requested_model=MODEL,
                resolved_model=MODEL,
                provider="semantic-provider",
                prompt_version="semantic-with-vision-v1",
            )
            return TranslationReviewBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                outcomes=outcomes,
                response_id="semantic-vision-1",
                provenance=reviewer,
                usage=UsageMetadata(
                    prompt_tokens=100,
                    completion_tokens=20,
                    total_tokens=120,
                    cost=0.002,
                ),
                cost=0.002,
                latency_seconds=0.1,
            )

    monkeypatch.setattr(translation_review, "OpenRouterSemanticReviewer", FakeReviewer)
    ocr, _, reviewed, _, _ = paths
    output = tmp_path / "semantic"
    glossary = GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="test-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 16, tzinfo=UTC),
        entries=[],
    )
    manifest = review_translation_packet(
        [ocr],
        [reviewed],
        output_dir=output,
        glossary=glossary,
        model=MODEL,
        prompt_version="semantic-with-vision-v1",
        vision_evidence_paths={0: report_dir / "vision-corrective.report.json"},
    )

    assert len(captured) == 1
    assert [item.region_id for item in captured[0].vision_evidence] == [REGION_IDS[0]]
    assert not hasattr(captured[0], "image_data_urls")
    assert manifest.pages[0].revised == 1
    assert manifest.pages[0].accepted == 1
    assert manifest.pages[0].needs_review == 0
    scorecard = read_translation_scorecard(output / "p0001.scorecard.json")
    assert [score.disposition for score in scorecard.regions] == [
        "revised",
        "accepted",
    ]
    reviewed_page = TranslationArtifact.model_validate_json(
        (output / "p0001.reviewed.json").read_bytes()
    )
    assert all(not result.needs_review for result in reviewed_page.result.results)
    assert {
        result.review.model
        for result in reviewed_page.result.results
        if result.review is not None
    } == {MODEL}
    assert ReviewCategory.VISION_CORRECTIVE_EVIDENCE.value == (
        "vision_corrective_evidence"
    )
