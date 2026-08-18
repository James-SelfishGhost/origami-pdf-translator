from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import pytest

import origami_pdf.translation.review as translation_review
from origami_pdf.manifest import atomic_write_json
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.translation import (
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_REVIEW_PROMPT_VERSION,
    REVIEW_PACKET_MANIFEST_NAME,
    CriticalSemanticError,
    GlossaryApplicabilityOverride,
    GlossaryArtifact,
    GlossaryEntry,
    GlossarySource,
    RegionReviewOutcome,
    ReviewerFinding,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationConfigurationError,
    TranslationCriterion,
    TranslationLengthError,
    TranslationRequest,
    TranslationResult,
    TranslationReview,
    TranslationReviewArtifact,
    TranslationReviewBatchResult,
    TranslationReviewRequest,
    TranslationRevisionFile,
    TranslationSchemaError,
    TranslationTransportError,
    TranslatorProvenance,
    UsageMetadata,
    build_translation_request,
    read_translation_review_artifact,
    read_translation_review_packet_manifest,
    read_translation_scorecard,
    review_translation_packet,
)

BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
DOCUMENT_ID = "a" * 64
MODEL = DEFAULT_OPENROUTER_MODEL
CRITERIA = (
    "source_meaning_preserved",
    "fold_type_and_direction",
    "reference_point_or_edge",
    "layer_repetition_and_symmetry",
    "measurements_and_labels_preserved",
    "terminology_consistency",
    "natural_concise_english",
    "safe_region_length",
)
TRANSLATOR = TranslatorProvenance(
    requested_model=MODEL,
    resolved_model=MODEL,
    provider="fixture",
    prompt_version=DEFAULT_PROMPT_VERSION,
)
REVIEWER = TranslatorProvenance(
    requested_model=MODEL,
    resolved_model=MODEL,
    provider="fixture",
    prompt_version=DEFAULT_REVIEW_PROMPT_VERSION,
)


class _NoBilledReviewCalls:
    def drain_billed_failures(self) -> tuple[object, ...]:
        return ()


def _ocr_page(page_index: int, texts: Sequence[str]) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=f"{page_index + 1:064x}",
        page_index=page_index,
        width_px=1000,
        height_px=1000,
        regions=tuple(
            OCRRegion(
                region_id=f"p{page_index + 1:04d}-r{order + 1:04d}",
                page_index=page_index,
                text=text,
                polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2)),
                confidence=0.9,
                reading_order=order,
                kind="paragraph",
                backend=BACKEND,
            )
            for order, text in enumerate(texts)
        ),
        backend=BACKEND,
    )


def _draft_english(request: TranslationRequest, region_id: str) -> str:
    item = next(item for item in request.items if item.region_id == region_id)
    return " ".join(["Fold the paper.", *item.preserve_tokens])


def _translation_artifact(page: OCRPage) -> TranslationArtifact:
    request = build_translation_request(page)
    results = [
        TranslationResult(
            region_id=item.region_id,
            source_text=item.source_text,
            english=_draft_english(request, item.region_id),
            glossary_terms=[],
            preserve_tokens=item.preserve_tokens,
            confidence="high",
            ambiguities=[],
            needs_review=False,
            review_reason=None,
            translator=TRANSLATOR,
        )
        for item in request.items
    ]
    return TranslationArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        request_sha256=f"{page.page_index + 1:064d}",
        model=MODEL,
        prompt_version=DEFAULT_PROMPT_VERSION,
        zdr=True,
        page_index=page.page_index,
        source_region_ids=[item.region_id for item in request.items],
        result=TranslationBatchResult(
            requested_region_ids=[item.region_id for item in request.items],
            results=results,
            provenance=TRANSLATOR,
            cost=0.0005,
        ),
    )


def _write_page(
    tmp_path: Path, page_index: int, texts: Sequence[str]
) -> tuple[Path, Path]:
    page = _ocr_page(page_index, texts)
    ocr_path = tmp_path / f"ocr-{page_index}.json"
    translation_path = tmp_path / f"p{page_index + 1:04d}.translation.json"
    write_ocr_page(ocr_path, page)
    atomic_write_json(translation_path, _translation_artifact(page))
    return ocr_path, translation_path


def _glossary() -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="reviewed-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
        entries=[],
    )


def _glossary_with_valley_applicability(
    decision: Literal["include", "exclude"],
) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="reviewed-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
        entries=[
            GlossaryEntry(
                source_term="山折り",
                english="mountain fold",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p0001-r0001",
                        evidence_text="山折り",
                    )
                ],
                status="accepted",
            ),
            GlossaryEntry(
                source_term="谷折り",
                english="valley fold",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p0001-r0002",
                        evidence_text="谷折り",
                    )
                ],
                status="accepted",
            ),
        ],
        applicability_overrides=[
            GlossaryApplicabilityOverride(
                page_index=0,
                region_id="p0001-r0002",
                source_term="谷折り",
                decision=decision,
                reviewer="human@example.test",
                reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
                reason="This occurrence was reviewed in page context.",
            )
        ],
    )


def _glossary_terms(request: TranslationReviewRequest) -> list[str]:
    return [entry.source_term for entry in request.glossary]


def test_review_context_planner_recommends_semantic_review_safe_limit() -> None:
    page = _ocr_page(0, ["山折り"])
    request = translation_review._build_review_request(
        page,
        _translation_artifact(page),
        glossary=_glossary(),
        neighbors={},
    )
    planned_input = translation_review.review_context_tokens(
        request, prompt_version=DEFAULT_REVIEW_PROMPT_VERSION
    )
    configured_output = 321
    context_limit = planned_input + configured_output - 1

    with pytest.raises(translation_review.TranslationContextError) as raised:
        translation_review._fit_review_chunk(
            request,
            prompt_version=DEFAULT_REVIEW_PROMPT_VERSION,
            max_output_tokens=configured_output,
            request_context_limit_tokens=context_limit,
        )

    assert str(raised.value) == (
        f"semantic review region p0001-r0001 on page 1 plans {planned_input} input "
        f"tokens plus a configured output limit of {configured_output} tokens, which "
        f"exceeds the {context_limit}-token context limit "
        f"({translation_review.INPUT_TOKEN_ESTIMATOR_VERSION}). "
        "Set workflow.review_max_output_tokens to at most 320 tokens, or raise "
        "workflow.review_request_context_limit_tokens."
    )


def _outcome(
    region_id: str,
    *,
    disposition: str = "accepted",
    corrected_english: str | None = None,
    severity: str = "info",
    rationale: str | None = None,
    failed: Sequence[str] = (),
    critical_errors: Sequence[CriticalSemanticError] = (),
    notes: str | None = None,
) -> RegionReviewOutcome:
    criteria = {
        name: TranslationCriterion(status="fail" if name in failed else "pass")
        for name in CRITERIA
    }
    return RegionReviewOutcome(
        region_id=region_id,
        critical_errors=list(critical_errors),
        disposition=disposition,  # type: ignore[arg-type]
        corrected_english=corrected_english,
        severity=severity,  # type: ignore[arg-type]
        category="semantic",
        rationale=rationale,
        notes=notes,
        **criteria,
    )


def _accept_all(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
    return [_outcome(item.region_id) for item in request.items]


class _Recorder:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.instances = 0
        self.calls: list[str] = []
        self.reviewed: list[int] = []
        self.requests: list[TranslationReviewRequest] = []
        self.in_flight = 0
        self.peak_in_flight = 0


def _install_reviewer(
    monkeypatch: pytest.MonkeyPatch,
    *,
    outcomes: Callable[
        [TranslationReviewRequest], list[RegionReviewOutcome]
    ] = _accept_all,
    cost: float | None = 0.001,
    estimate: float = 0.002,
    before_review: Callable[[int], None] | None = None,
    max_items_before_length: int | None = None,
    max_items_before_schema: int | None = None,
    provider_for_request: Callable[[TranslationReviewRequest], str] | None = None,
) -> _Recorder:
    recorder = _Recorder()

    class FakeReviewer(_NoBilledReviewCalls):
        def __init__(self, **_: object) -> None:
            with recorder.lock:
                recorder.instances += 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_review_cost(self, request: TranslationReviewRequest) -> float:
            with recorder.lock:
                recorder.calls.append(f"estimate:{request.context.page_index}")
            return estimate

        def review(
            self, request: TranslationReviewRequest
        ) -> TranslationReviewBatchResult:
            page_index = request.context.page_index
            with recorder.lock:
                recorder.calls.append(f"review:{page_index}")
                recorder.reviewed.append(page_index)
                recorder.requests.append(request)
                recorder.in_flight += 1
                recorder.peak_in_flight = max(
                    recorder.peak_in_flight, recorder.in_flight
                )
            try:
                if before_review is not None:
                    before_review(page_index)
                if (
                    max_items_before_length is not None
                    and len(request.items) > max_items_before_length
                ):
                    raise TranslationLengthError("finish_reason=length")
                if (
                    max_items_before_schema is not None
                    and len(request.items) > max_items_before_schema
                ):
                    raise TranslationSchemaError(
                        "Structured review region IDs do not match request: "
                        f"missing=['{request.items[-1].region_id}']"
                    )
                return TranslationReviewBatchResult(
                    requested_region_ids=[item.region_id for item in request.items],
                    outcomes=outcomes(request),
                    provenance=REVIEWER.model_copy(
                        update={
                            "provider": (
                                REVIEWER.provider
                                if provider_for_request is None
                                else provider_for_request(request)
                            )
                        }
                    ),
                    usage=UsageMetadata(
                        requests=1,
                        prompt_tokens=len(request.items),
                        completion_tokens=2,
                        reasoning_tokens=1,
                        total_tokens=len(request.items) + 2,
                    ),
                    cost=cost,
                )
            finally:
                with recorder.lock:
                    recorder.in_flight -= 1

    monkeypatch.setattr(translation_review, "OpenRouterSemanticReviewer", FakeReviewer)
    return recorder


def test_review_chunks_isolate_exact_glossary_exclusion() -> None:
    page = _ocr_page(0, ["山折り", "谷折り", "山折り"])
    glossary = _glossary_with_valley_applicability("exclude")
    request = translation_review._build_review_request(
        page,
        _translation_artifact(page),
        glossary=glossary,
        neighbors={page.page_index: page},
    )

    chunks = translation_review._split_review_request(
        request,
        8,
        glossary=glossary,
    )

    assert [item.region_id for chunk in chunks for item in chunk.items] == [
        item.region_id for item in request.items
    ]
    assert [len(chunk.items) for chunk in chunks] == [1, 1, 1]
    assert [_glossary_terms(chunk) for chunk in chunks] == [
        ["山折り", "谷折り"],
        ["山折り"],
        ["山折り", "谷折り"],
    ]
    assert all(chunk.context == request.context for chunk in chunks)


@pytest.mark.parametrize("failure_kind", ["length", "coverage"])
def test_review_bisects_length_and_coverage_limited_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    ocr_path, translation_path = _write_page(
        tmp_path,
        0,
        ("山折り", "谷折り", "裏返す"),
    )
    recorder = _install_reviewer(
        monkeypatch,
        max_items_before_length=1 if failure_kind == "length" else None,
        max_items_before_schema=1 if failure_kind == "coverage" else None,
        provider_for_request=lambda request: request.items[0].region_id,
    )

    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=tmp_path / "review",
        glossary=_glossary(),
        model=MODEL,
        max_regions_per_review_request=3,
    )
    assert manifest.needs_review == 0
    assert [len(request.items) for request in recorder.requests] == [3, 1, 2, 1, 1]
    assert manifest.actual_cost == pytest.approx(0.003)
    artifact = read_translation_review_artifact(
        tmp_path / "review" / manifest.pages[0].review_path
    )
    assert artifact.result.provenance.provider == (
        "mixed[p0001-r0001,p0001-r0002,p0001-r0003]"
    )
    assert artifact.result.usage is not None
    assert artifact.result.usage.requests == 3
    assert artifact.result.usage.prompt_tokens == 3
    assert artifact.result.usage.completion_tokens == 6
    assert artifact.result.usage.reasoning_tokens == 3
    assert artifact.result.usage.total_tokens == 9


def test_review_can_recover_a_missing_english_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("裏返す",))
    artifact = TranslationArtifact.model_validate_json(
        translation_path.read_text(encoding="utf-8")
    )
    missing = artifact.result.results[0].model_copy(
        update={
            "english": None,
            "needs_review": False,
            "review_reason": None,
            "review": TranslationReview(
                status="false_positive",
                model=MODEL,
                findings=[
                    ReviewerFinding(
                        region_id=artifact.result.results[0].region_id,
                        severity="info",
                        category="ocr_false_positive",
                        message="Initial review classified this as non-text.",
                        requires_human_review=False,
                    )
                ],
            ),
        }
    )
    atomic_write_json(
        translation_path,
        artifact.model_copy(
            update={"result": artifact.result.model_copy(update={"results": [missing]})}
        ),
    )

    def outcomes(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
        assert request.items[0].draft_english == "[NO ENGLISH DRAFT]"
        return [
            _outcome(
                request.items[0].region_id,
                disposition="revised",
                corrected_english="Turn it over.",
                severity="warning",
                rationale="Recovered the missing translation from the source.",
            )
        ]

    _install_reviewer(monkeypatch, outcomes=outcomes)
    output_dir = tmp_path / "review"
    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    assert manifest.needs_review == 0
    assert manifest.pages[0].revised == 1
    reviewed = TranslationArtifact.model_validate_json(
        (output_dir / manifest.pages[0].reviewed_translation_path).read_text(
            encoding="utf-8"
        )
    )
    assert reviewed.result.results[0].english == "Turn it over."


def test_review_blocks_accepted_english_that_retains_japanese_script(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("使用した紙",))
    artifact = TranslationArtifact.model_validate_json(
        translation_path.read_text(encoding="utf-8")
    )
    retained = artifact.result.results[0].model_copy(
        update={"english": "Washi paper (格紙)"}
    )
    atomic_write_json(
        translation_path,
        artifact.model_copy(
            update={
                "result": artifact.result.model_copy(update={"results": [retained]})
            }
        ),
    )
    _install_reviewer(monkeypatch)

    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=tmp_path / "review",
        glossary=_glossary(),
        model=MODEL,
    )

    assert manifest.needs_review == 1
    revision = TranslationRevisionFile.model_validate_json(
        (tmp_path / "review" / manifest.pages[0].revision_path).read_text(
            encoding="utf-8"
        )
    )
    assert revision.revisions[0].disposition == "needs_review"
    assert revision.revisions[0].rationale == (
        "English output still contains Japanese script"
    )


def test_review_glossary_override_requires_exact_source_occurrence() -> None:
    page = _ocr_page(0, ["山折り", "山折り"])
    glossary = _glossary_with_valley_applicability("exclude")
    request = translation_review._build_review_request(
        page,
        _translation_artifact(page),
        glossary=glossary,
        neighbors={page.page_index: page},
    )

    with pytest.raises(ValueError, match="no matching Japanese source occurrence"):
        translation_review._split_review_request(
            request,
            8,
            glossary=glossary,
        )


def test_review_glossary_change_invalidates_only_exact_region_and_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page_zero = _write_page(tmp_path, 0, ["山折り", "谷折り", "山折り"])
    page_one = _write_page(tmp_path, 1, ["山折り"])
    output_dir = tmp_path / "review"
    recorder = _install_reviewer(monkeypatch)

    first = review_translation_packet(
        [page_zero[0], page_one[0]],
        [page_zero[1], page_one[1]],
        output_dir=output_dir,
        glossary=_glossary_with_valley_applicability("include"),
        model=MODEL,
        max_regions_per_review_request=1,
    )
    first_page_zero = read_translation_review_artifact(output_dir / "p0001.review.json")
    first_page_one_bytes = (output_dir / "p0002.review.json").read_bytes()
    recorder.calls.clear()
    recorder.reviewed.clear()
    recorder.requests.clear()

    second = review_translation_packet(
        [page_zero[0], page_one[0]],
        [page_zero[1], page_one[1]],
        output_dir=output_dir,
        glossary=_glossary_with_valley_applicability("exclude"),
        model=MODEL,
        max_regions_per_review_request=1,
    )
    second_page_zero = read_translation_review_artifact(
        output_dir / "p0001.review.json"
    )

    first_chunk_hashes = {
        chunk.source_region_ids[0]: chunk.chunk_request_sha256
        for chunk in first_page_zero.chunks
    }
    second_chunk_hashes = {
        chunk.source_region_ids[0]: chunk.chunk_request_sha256
        for chunk in second_page_zero.chunks
    }
    assert {
        region_id
        for region_id in first_chunk_hashes
        if first_chunk_hashes[region_id] != second_chunk_hashes[region_id]
    } == {"p0001-r0002"}
    assert [chunk.cache_hit for chunk in second_page_zero.chunks] == [
        True,
        False,
        True,
    ]
    assert recorder.reviewed == [0]
    assert [
        item.region_id for request in recorder.requests for item in request.items
    ] == ["p0001-r0002"]
    assert [_glossary_terms(request) for request in recorder.requests] == [["山折り"]]
    assert first.pages[0].review_request_sha256 != second.pages[0].review_request_sha256
    assert first.pages[1].review_request_sha256 == second.pages[1].review_request_sha256
    assert second.pages[1].cache_hit is True
    assert (output_dir / "p0002.review.json").read_bytes() == first_page_one_bytes
    assert (
        first_page_zero.prompt_version
        == second_page_zero.prompt_version
        == DEFAULT_REVIEW_PROMPT_VERSION
    )


def test_review_accepts_revises_and_resolves_false_positives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path, translation_path = _write_page(
        tmp_path, 0, ("Aを谷折りする", "裏返す", "◆")
    )
    output_dir = tmp_path / "review"

    def outcomes(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
        accepted, revised, graphical = request.items
        return [
            _outcome(accepted.region_id, notes="faithful"),
            _outcome(
                revised.region_id,
                disposition="revised",
                corrected_english="Turn the paper over.",
                severity="warning",
                rationale="the draft dropped the turn-over action",
            ),
            _outcome(
                graphical.region_id,
                disposition="false_positive",
                severity="info",
                rationale="the region is a diagram glyph, not instruction text",
            ),
        ]

    recorder = _install_reviewer(monkeypatch, outcomes=outcomes)
    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    assert recorder.calls == ["estimate:0", "review:0"]
    record = manifest.pages[0]
    assert (record.accepted, record.revised, record.needs_review) == (1, 1, 0)
    assert record.false_positive == 1
    assert record.region_count == 3
    assert record.cache_hit is False
    assert record.actual_cost == pytest.approx(0.001)
    assert record.estimated_cost == pytest.approx(0.002)
    assert manifest.needs_review == 0
    assert manifest.actual_cost == pytest.approx(0.001)
    assert record.review_path == "p0001.review.json"
    assert record.revision_path == "p0001.revisions.json"
    assert record.reviewed_translation_path == "p0001.reviewed.json"
    assert record.scorecard_path == "p0001.scorecard.json"
    assert (
        read_translation_review_packet_manifest(
            output_dir / REVIEW_PACKET_MANIFEST_NAME
        )
        == manifest
    )

    revision = TranslationRevisionFile.model_validate_json(
        (output_dir / record.revision_path).read_text(encoding="utf-8")
    )
    assert revision.source_request_sha256 == f"{1:064d}"
    assert revision.accepted_region_ids == ["p0001-r0001"]
    assert [entry.region_id for entry in revision.revisions] == [
        "p0001-r0002",
        "p0001-r0003",
    ]
    assert revision.revisions[0].english == "Turn the paper over."
    assert revision.revisions[1].english is None

    reviewed = TranslationArtifact.model_validate_json(
        (output_dir / record.reviewed_translation_path).read_text(encoding="utf-8")
    )
    statuses = {
        result.region_id: (
            result.review.status if result.review is not None else None,
            result.english,
            result.needs_review,
        )
        for result in reviewed.result.results
    }
    assert statuses["p0001-r0001"] == ("accepted", "Fold the paper. A", False)
    assert statuses["p0001-r0002"] == ("revised", "Turn the paper over.", False)
    assert statuses["p0001-r0003"] == ("false_positive", None, False)

    scorecard = read_translation_scorecard(output_dir / record.scorecard_path)
    assert [region.disposition for region in scorecard.regions] == [
        "accepted",
        "revised",
        "false_positive",
    ]
    assert scorecard.requested_region_ids == reviewed.result.requested_region_ids
    assert scorecard.source_request_sha256 == reviewed.request_sha256
    assert scorecard.reviewed_at.tzinfo is not None
    assert scorecard.reviewer == f"{MODEL} ({DEFAULT_REVIEW_PROMPT_VERSION})"
    review = read_translation_review_artifact(output_dir / record.review_path)
    assert scorecard.reviewed_at == review.reviewed_at
    assert review.review_request_sha256 == record.review_request_sha256
    assert (output_dir / "p0001.review.failure.json").exists() is False


def test_review_never_clears_critical_or_failed_criteria(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("Aを谷折りする", "裏返す"))
    output_dir = tmp_path / "review"

    def outcomes(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
        critical, failing = request.items
        return [
            _outcome(
                critical.region_id,
                disposition="accepted",
                critical_errors=[
                    CriticalSemanticError(
                        category="fold_direction_or_type",
                        description="the draft turned a mountain fold into a valley fold",
                    ),
                    CriticalSemanticError(
                        category="fold_direction_or_type",
                        description="the draft omits the repeated fold on the back side",
                    ),
                    CriticalSemanticError(
                        category="reference_point",
                        description="the draft names the wrong target edge",
                    ),
                ],
            ),
            _outcome(
                failing.region_id,
                disposition="revised",
                corrected_english="Turn the paper over.",
                severity="warning",
                rationale="wording polish",
                failed=("reference_point_or_edge",),
            ),
        ]

    _install_reviewer(monkeypatch, outcomes=outcomes)
    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    record = manifest.pages[0]
    assert (record.accepted, record.revised, record.needs_review) == (0, 0, 2)
    assert manifest.needs_review == 2
    raw_review = read_translation_review_artifact(output_dir / record.review_path)
    assert [
        error.category for error in raw_review.result.outcomes[0].critical_errors
    ] == [
        "fold_direction_or_type",
        "fold_direction_or_type",
        "reference_point",
    ]

    revision = TranslationRevisionFile.model_validate_json(
        (output_dir / record.revision_path).read_text(encoding="utf-8")
    )
    assert revision.accepted_region_ids == []
    assert [entry.region_id for entry in revision.revisions] == [
        "p0001-r0001",
        "p0001-r0002",
    ]
    entries = {entry.region_id: entry for entry in revision.revisions}
    critical_entry = entries["p0001-r0001"]
    assert critical_entry.disposition == "needs_review"
    assert critical_entry.severity == "critical"
    assert "mountain fold" in critical_entry.rationale
    assert "repeated fold" in critical_entry.rationale
    assert "wrong target edge" in critical_entry.rationale
    assert entries["p0001-r0002"].disposition == "needs_review"
    assert entries["p0001-r0002"].severity == "error"

    reviewed = TranslationArtifact.model_validate_json(
        (output_dir / record.reviewed_translation_path).read_text(encoding="utf-8")
    )
    for result in reviewed.result.results:
        assert result.needs_review is True
        assert result.review is not None
        assert result.review.status == "needs_review"
        assert result.review.findings[0].requires_human_review is True
    unresolved = {
        result.region_id: result.english for result in reviewed.result.results
    }
    assert unresolved["p0001-r0002"] == "Turn the paper over."

    scorecard = read_translation_scorecard(output_dir / record.scorecard_path)
    assert scorecard.requested_region_ids == ["p0001-r0001", "p0001-r0002"]
    assert [region.region_id for region in scorecard.regions] == [
        "p0001-r0001",
        "p0001-r0002",
    ]
    assert [region.disposition for region in scorecard.regions] == [
        "needs_review",
        "needs_review",
    ]
    critical_errors = scorecard.regions[0].critical_errors
    assert [error.category for error in critical_errors] == [
        "fold_direction_or_type",
        "reference_point",
    ]
    assert critical_errors[0].description == (
        "the draft turned a mountain fold into a valley fold; "
        "the draft omits the repeated fold on the back side"
    )
    assert critical_errors[1].description == "the draft names the wrong target edge"
    assert scorecard.regions[1].reference_point_or_edge.status == "fail"


def test_review_clears_an_exact_correction_already_present_in_draft(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("裏返す",))
    output_dir = tmp_path / "review"

    def outcomes(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
        item = request.items[0]
        return [
            _outcome(
                item.region_id,
                disposition="needs_review",
                corrected_english=item.draft_english,
                severity="critical",
                rationale="the exact correction is already present",
                critical_errors=[
                    CriticalSemanticError(
                        category="measurement_or_label_loss",
                        description="stale evidence describes the prior draft",
                    )
                ],
            )
        ]

    _install_reviewer(monkeypatch, outcomes=outcomes)
    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    assert manifest.needs_review == 0
    assert manifest.pages[0].accepted == 1
    reviewed = TranslationArtifact.model_validate_json(
        (output_dir / manifest.pages[0].reviewed_translation_path).read_text(
            encoding="utf-8"
        )
    )
    assert reviewed.result.results[0].needs_review is False


def test_review_can_recover_a_draft_that_lost_a_preserve_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("Aを谷折りする",))
    artifact = TranslationArtifact.model_validate_json(
        translation_path.read_text(encoding="utf-8")
    )
    tampered = artifact.result.results[0].model_copy(
        update={"english": "Valley-fold the corner."}
    )
    atomic_write_json(
        translation_path,
        artifact.model_copy(
            update={
                "result": artifact.result.model_copy(update={"results": [tampered]})
            }
        ),
    )

    def outcomes(request: TranslationReviewRequest) -> list[RegionReviewOutcome]:
        item = request.items[0]
        assert item.draft_needs_review is True
        assert item.draft_review_reason == "draft omits preserve tokens: A"
        return [
            _outcome(
                item.region_id,
                disposition="revised",
                corrected_english="Valley-fold point A.",
                severity="warning",
                rationale="Restore the missing diagram label.",
            )
        ]

    _install_reviewer(monkeypatch, outcomes=outcomes)
    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=tmp_path / "review",
        glossary=_glossary(),
        model=MODEL,
    )
    assert manifest.needs_review == 0


def test_review_estimates_every_miss_before_dispatch_without_a_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = [
        _write_page(tmp_path, index, (f"{index}枚目を折る",)) for index in range(3)
    ]
    recorder = _install_reviewer(monkeypatch, estimate=25.0)
    manifest = review_translation_packet(
        [ocr for ocr, _ in pairs],
        [translation for _, translation in pairs],
        output_dir=tmp_path / "review",
        glossary=_glossary(),
        model=MODEL,
    )

    assert recorder.calls == [
        "estimate:0",
        "estimate:1",
        "estimate:2",
        "review:0",
        "review:1",
        "review:2",
    ]
    assert manifest.estimated_cost == pytest.approx(75.0)
    assert manifest.actual_cost == pytest.approx(0.003)


def test_review_reuses_cached_pages_and_halo_context_across_packets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = [
        _write_page(tmp_path, index, (f"{index}枚目を折る",)) for index in range(3)
    ]
    output_dir = tmp_path / "review"
    recorder = _install_reviewer(monkeypatch)
    packet = review_translation_packet(
        [ocr for ocr, _ in pairs],
        [translation for _, translation in pairs],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    assert recorder.reviewed == [0, 1, 2]
    middle = packet.pages[1]
    review = read_translation_review_artifact(output_dir / middle.review_path)
    assert review.page_index == 1

    cached = review_translation_packet(
        [ocr for ocr, _ in pairs],
        [translation for _, translation in pairs],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )
    assert cached.cache_hits == 3
    assert cached.actual_cost is None
    assert cached.estimated_cost == 0.0
    assert recorder.reviewed == [0, 1, 2]

    chunked = review_translation_packet(
        [pairs[1][0]],
        [pairs[1][1]],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
        context_ocr_paths=[pairs[0][0], pairs[2][0]],
    )
    assert chunked.pages[0].review_request_sha256 == middle.review_request_sha256
    assert chunked.cache_hits == 1
    assert recorder.reviewed == [0, 1, 2]

    without_halo = review_translation_packet(
        [pairs[1][0]],
        [pairs[1][1]],
        output_dir=tmp_path / "no-halo",
        glossary=_glossary(),
        model=MODEL,
    )
    assert without_halo.pages[0].review_request_sha256 != middle.review_request_sha256
    assert recorder.reviewed == [0, 1, 2, 1]


def test_review_bounded_concurrency_keeps_source_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = [
        _write_page(tmp_path, index, (f"{index}枚目を折る",)) for index in range(4)
    ]
    output_dir = tmp_path / "review"
    dispatched = threading.Barrier(3)
    release_second = threading.Event()
    release_first = threading.Event()
    completions: list[int] = []

    def before_review(page_index: int) -> None:
        if page_index < 3:
            dispatched.wait(timeout=10)
        if page_index == 2:
            release_second.set()
        elif page_index == 1:
            assert release_second.wait(timeout=10)
            release_first.set()
        elif page_index == 0:
            assert release_first.wait(timeout=10)
        completions.append(page_index)

    recorder = _install_reviewer(monkeypatch, before_review=before_review)
    manifest = review_translation_packet(
        [ocr for ocr, _ in pairs],
        [translation for _, translation in pairs],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
        max_api_concurrency=3,
    )

    assert recorder.peak_in_flight == 3
    assert recorder.instances == 3
    assert sorted(completions) == [0, 1, 2, 3]
    assert completions.index(2) < completions.index(1) < completions.index(0)
    assert [page.page_index for page in manifest.pages] == [0, 1, 2, 3]
    assert [page.review_path for page in manifest.pages] == [
        "p0001.review.json",
        "p0002.review.json",
        "p0003.review.json",
        "p0004.review.json",
    ]
    for page in manifest.pages:
        review = read_translation_review_artifact(output_dir / page.review_path)
        assert review.page_index == page.page_index


def test_review_page_failure_keeps_siblings_and_resumes_that_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs = [
        _write_page(tmp_path, index, (f"{index}枚目を折る",)) for index in range(3)
    ]
    output_dir = tmp_path / "review"
    dispatched = threading.Barrier(3)
    failing = True

    def before_review(page_index: int) -> None:
        if not failing:
            return
        dispatched.wait(timeout=10)
        if page_index == 1:
            raise TranslationTransportError("OpenRouter request failed: boom")

    recorder = _install_reviewer(monkeypatch, before_review=before_review)
    with pytest.raises(TranslationTransportError, match="boom"):
        review_translation_packet(
            [ocr for ocr, _ in pairs],
            [translation for _, translation in pairs],
            output_dir=output_dir,
            glossary=_glossary(),
            model=MODEL,
            max_api_concurrency=3,
        )

    assert sorted(recorder.reviewed) == [0, 1, 2]
    assert (output_dir / "p0001.review.json").is_file()
    assert (output_dir / "p0003.review.json").is_file()
    assert not (output_dir / "p0002.review.json").exists()
    assert not (output_dir / REVIEW_PACKET_MANIFEST_NAME).exists()

    failing = False
    recorder.reviewed.clear()
    manifest = review_translation_packet(
        [ocr for ocr, _ in pairs],
        [translation for _, translation in pairs],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
        max_api_concurrency=3,
    )

    assert recorder.reviewed == [1]
    assert manifest.cache_hits == 2
    assert [page.cache_hit for page in manifest.pages] == [True, False, True]
    assert manifest.estimated_cost == pytest.approx(0.002)
    assert manifest.actual_cost == pytest.approx(0.001)
    for page in manifest.pages:
        for relative in (
            page.review_path,
            page.revision_path,
            page.reviewed_translation_path,
            page.scorecard_path,
        ):
            assert (output_dir / relative).is_file()


def test_review_persists_a_billed_page_without_a_reported_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path, translation_path = _write_page(tmp_path, 0, ("Aを谷折りする",))
    output_dir = tmp_path / "review"
    recorder = _install_reviewer(monkeypatch, cost=None)

    with pytest.raises(TranslationSchemaError, match="response cost is required"):
        review_translation_packet(
            [ocr_path],
            [translation_path],
            output_dir=output_dir,
            glossary=_glossary(),
            model=MODEL,
        )

    assert recorder.reviewed == [0]
    review_path = output_dir / "p0001.review.json"
    assert review_path.is_file()
    failure_path = output_dir / "p0001.review.failure.json"
    assert failure_path.is_file()
    persisted = TranslationReviewArtifact.model_validate_json(
        review_path.read_text(encoding="utf-8")
    )
    assert persisted.result.cost is None
    assert not (output_dir / REVIEW_PACKET_MANIFEST_NAME).exists()

    with pytest.raises(RuntimeError, match="requires explicit resolution"):
        review_translation_packet(
            [ocr_path],
            [translation_path],
            output_dir=output_dir,
            glossary=_glossary(),
            model=MODEL,
        )
    assert recorder.reviewed == [0]


def test_review_rejects_mismatched_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_ocr, first_translation = _write_page(tmp_path, 0, ("一枚目",))
    second_ocr, second_translation = _write_page(tmp_path, 1, ("二枚目",))
    recorder = _install_reviewer(monkeypatch)

    with pytest.raises(ValueError, match="exactly one translation artifact"):
        review_translation_packet(
            [first_ocr, second_ocr],
            [first_translation],
            output_dir=tmp_path / "review",
            glossary=_glossary(),
            model=MODEL,
        )
    with pytest.raises(ValueError, match="document order"):
        review_translation_packet(
            [second_ocr, first_ocr],
            [second_translation, first_translation],
            output_dir=tmp_path / "review",
            glossary=_glossary(),
            model=MODEL,
        )
    with pytest.raises(TranslationConfigurationError, match="does not describe OCR"):
        review_translation_packet(
            [first_ocr],
            [second_translation],
            output_dir=tmp_path / "review",
            glossary=_glossary(),
            model=MODEL,
        )
    with pytest.raises(ValueError, match="max_api_concurrency"):
        review_translation_packet(
            [first_ocr],
            [first_translation],
            output_dir=tmp_path / "review",
            glossary=_glossary(),
            model=MODEL,
            max_api_concurrency=0,
        )
    assert recorder.calls == []
    assert not (tmp_path / "review").exists()


def test_review_chunks_nineteen_regions_with_full_context_and_exact_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preceding_ocr, _ = _write_page(tmp_path, 0, ("前の手順",))
    target_ocr, target_translation = _write_page(
        tmp_path,
        1,
        tuple(f"領域{index + 1}を折る" for index in range(19)),
    )
    following_ocr, _ = _write_page(tmp_path, 2, ("次の手順",))
    requests: list[TranslationReviewRequest] = []

    class ChunkReviewer(_NoBilledReviewCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_review_cost(self, request: TranslationReviewRequest) -> float:
            return 0.2

        def review(
            self, request: TranslationReviewRequest
        ) -> TranslationReviewBatchResult:
            requests.append(request)
            chunk_number = len(requests)
            provider = "provider-a" if chunk_number < 3 else "provider-b"
            provenance = REVIEWER.model_copy(
                update={"provider": provider, "resolved_model": f"resolved-{provider}"}
            )
            return TranslationReviewBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                outcomes=_accept_all(request),
                response_id=f"response-{chunk_number}",
                created=chunk_number,
                provenance=provenance,
                usage=UsageMetadata(
                    requests=1,
                    prompt_tokens=chunk_number,
                    completion_tokens=2,
                    reasoning_tokens=1,
                    total_tokens=chunk_number + 2,
                    cost=0.0001 * chunk_number,
                ),
                cost=0.001 * chunk_number,
                latency_seconds=0.1 * chunk_number,
            )

    monkeypatch.setattr(translation_review, "OpenRouterSemanticReviewer", ChunkReviewer)
    output_dir = tmp_path / "review"
    manifest = review_translation_packet(
        [target_ocr],
        [target_translation],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
        context_ocr_paths=[preceding_ocr, following_ocr],
    )

    assert [len(request.items) for request in requests] == [8, 8, 3]
    assert all(request.context == requests[0].context for request in requests)
    assert all(request.glossary == requests[0].glossary for request in requests)
    assert requests[0].context.preceding_text == ["前の手順"]
    assert requests[0].context.following_text == ["次の手順"]
    merged_request_ids = [
        item.region_id for request in requests for item in request.items
    ]

    review = read_translation_review_artifact(output_dir / "p0002.review.json")
    assert review.source_region_ids == merged_request_ids
    assert [len(chunk.source_region_ids) for chunk in review.chunks] == [8, 8, 3]
    assert [chunk.provenance.provider for chunk in review.chunks] == [
        "provider-a",
        "provider-a",
        "provider-b",
    ]
    assert [chunk.cache_hit for chunk in review.chunks] == [False, False, False]
    assert review.result.provenance.provider is None
    assert review.result.provenance.resolved_model == "mixed"
    assert review.result.usage is not None
    assert review.result.usage.requests == 3
    assert review.result.usage.prompt_tokens == 6
    assert review.result.usage.completion_tokens == 6
    assert review.result.usage.reasoning_tokens == 3
    assert review.result.usage.total_tokens == 12
    assert review.result.usage.cost == pytest.approx(0.0006)
    assert review.result.cost == pytest.approx(0.006)
    assert review.result.latency_seconds == pytest.approx(0.6)
    assert review.estimated_cost == pytest.approx(0.6)
    assert manifest.estimated_cost == pytest.approx(0.6)
    assert manifest.actual_cost == pytest.approx(0.006)
    scorecard = read_translation_scorecard(output_dir / "p0002.scorecard.json")
    assert [region.region_id for region in scorecard.regions] == merged_request_ids
    assert all(
        getattr(region, criterion).status == "pass"
        for region in scorecard.regions
        for criterion in CRITERIA
    )


def test_review_persists_completed_chunks_and_resumes_only_the_missing_chunk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path, translation_path = _write_page(
        tmp_path,
        0,
        tuple(f"領域{index + 1}を折る" for index in range(19)),
    )
    reviewed_first_ids: list[str] = []
    fail_last_chunk = True

    class LateFailureReviewer(_NoBilledReviewCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_review_cost(self, request: TranslationReviewRequest) -> float:
            return 0.1

        def review(
            self, request: TranslationReviewRequest
        ) -> TranslationReviewBatchResult:
            nonlocal fail_last_chunk
            reviewed_first_ids.append(request.items[0].region_id)
            if fail_last_chunk and len(reviewed_first_ids) == 3:
                fail_last_chunk = False
                raise TranslationTransportError("late chunk failure")
            return TranslationReviewBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                outcomes=_accept_all(request),
                provenance=REVIEWER,
                cost=0.001,
            )

    monkeypatch.setattr(
        translation_review, "OpenRouterSemanticReviewer", LateFailureReviewer
    )
    output_dir = tmp_path / "review"
    with pytest.raises(TranslationTransportError, match="late chunk failure"):
        review_translation_packet(
            [ocr_path],
            [translation_path],
            output_dir=output_dir,
            glossary=_glossary(),
            model=MODEL,
        )

    chunk_dir = output_dir / ".chunks" / "p0001"
    assert (chunk_dir / "c0001.review.json").is_file()
    assert (chunk_dir / "c0002.review.json").is_file()
    assert not (chunk_dir / "c0003.review.json").exists()
    assert not (output_dir / "p0001.review.json").exists()

    manifest = review_translation_packet(
        [ocr_path],
        [translation_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=MODEL,
    )

    assert reviewed_first_ids == [
        "p0001-r0001",
        "p0001-r0009",
        "p0001-r0017",
        "p0001-r0017",
    ]
    assert manifest.estimated_cost == pytest.approx(0.1)
    assert manifest.actual_cost == pytest.approx(0.001)
    review = read_translation_review_artifact(output_dir / "p0001.review.json")
    assert [chunk.cache_hit for chunk in review.chunks] == [True, True, False]
    assert review.result.cost == pytest.approx(0.003)


@pytest.mark.parametrize("malformed", ["missing", "duplicate"])
def test_review_rejects_missing_or_duplicate_chunk_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, malformed: str
) -> None:
    ocr_path, translation_path = _write_page(
        tmp_path, 0, ("一つ目を折る", "二つ目を折る")
    )

    class MalformedReviewer(_NoBilledReviewCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_review_cost(self, request: TranslationReviewRequest) -> float:
            return 0.1

        def review(
            self, request: TranslationReviewRequest
        ) -> TranslationReviewBatchResult:
            outcomes = (
                [_outcome(request.items[0].region_id)]
                if malformed == "missing"
                else [
                    _outcome(request.items[0].region_id),
                    _outcome(request.items[0].region_id),
                ]
            )
            return TranslationReviewBatchResult.model_construct(
                requested_region_ids=[item.region_id for item in request.items],
                outcomes=outcomes,
                provenance=REVIEWER,
                cost=0.001,
            )

    monkeypatch.setattr(
        translation_review, "OpenRouterSemanticReviewer", MalformedReviewer
    )
    with pytest.raises(TranslationSchemaError, match=malformed):
        review_translation_packet(
            [ocr_path],
            [translation_path],
            output_dir=tmp_path / "review",
            glossary=_glossary(),
            model=MODEL,
        )
