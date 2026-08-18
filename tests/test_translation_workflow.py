from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import pytest

import origami_pdf.translation.workflow as translation_workflow
from origami_pdf.full_book import BookStage
from origami_pdf.ocr import (
    BackendMetadata,
    OCRPage,
    OCRRegion,
    write_ocr_page,
)
from origami_pdf.translation import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    FAILED_CALL_GLOB,
    PINNED_MODEL_PRICING,
    BilledResponse,
    FailedModelResponse,
    GlossaryApplicabilityOverride,
    GlossaryArtifact,
    GlossaryEntry,
    GlossarySource,
    TranslationArtifact,
    TranslationBatchResult,
    TranslationConfigurationError,
    TranslationFallbackError,
    TranslationHTTPError,
    TranslationLengthError,
    TranslationPacketError,
    TranslationProviderError,
    TranslationRequest,
    TranslationResult,
    TranslationRouteUnavailableError,
    TranslationSchemaError,
    TranslationTransientProviderError,
    TranslationTransportError,
    TranslatorProvenance,
    UsageMetadata,
    build_translation_request,
    read_failed_call_artifact,
    read_translation_packet_manifest,
    translate_ocr_packet,
    translate_ocr_page,
)

BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
DOCUMENT_ID = "a" * 64
SOURCE_IMAGE_SHA256 = "b" * 64


class _NoBilledTranslationCalls:
    def estimate_request_cost(self, _: TranslationRequest) -> float:
        return 0.0

    def drain_billed_failures(self) -> tuple[object, ...]:
        return ()


def region(region_id: str, text: str, reading_order: int) -> OCRRegion:
    return OCRRegion(
        region_id=region_id,
        page_index=0,
        text=text,
        polygon=(
            (0.1, 0.1),
            (0.9, 0.1),
            (0.9, 0.2),
            (0.1, 0.2),
        ),
        confidence=0.9,
        reading_order=reading_order,
        kind="paragraph",
        backend=BACKEND,
    )


def page(*regions: OCRRegion) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=SOURCE_IMAGE_SHA256,
        page_index=0,
        width_px=1000,
        height_px=1000,
        regions=tuple(regions),
        backend=BACKEND,
    )


def test_request_preserves_structural_numbers_labels_and_measurements() -> None:
    request = build_translation_request(
        page(
            region("prose", "2013年の2、3図で18等分", 0),
            region("title", "1枚の紙からつくる", 1),
            region("label", "Aから10 mm谷折り", 2),
            region("wrapped-measurement", "高さ90\ncm", 3),
            region("step", "12", 4),
        )
    )

    assert request.items[0].preserve_tokens == ["2013", "2", "3", "18"]
    assert request.items[1].preserve_tokens == []
    assert request.items[2].preserve_tokens == ["A", "10 mm"]
    assert request.items[3].preserve_tokens == ["90 cm"]
    assert request.items[4].preserve_tokens == ["12"]
    assert request.items[0].layout is not None
    assert request.items[0].layout.source_box == (0.1, 0.1, 0.9, 0.2)
    assert request.items[0].layout.orientation == "unknown"


def test_request_preserves_reading_order() -> None:
    request = build_translation_request(
        page(
            region("first", "先", 1),
            region("second", "後", 2),
        )
    )

    assert [item.region_id for item in request.items] == ["first", "second"]


def test_translation_context_planner_accepts_boundary_and_recommends_safe_limit() -> (
    None
):
    request = build_translation_request(page(region("oversized", "山折り", 0)))
    planned_input = translation_workflow.translation_context_tokens(
        request, prompt_version=DEFAULT_PROMPT_VERSION
    )
    configured_output = 257

    assert translation_workflow._fit_translation_chunk(
        request,
        prompt_version=DEFAULT_PROMPT_VERSION,
        max_output_tokens=configured_output,
        request_context_limit_tokens=planned_input + configured_output,
    ) == [request]

    context_limit = planned_input + configured_output - 1
    with pytest.raises(translation_workflow.TranslationContextError) as raised:
        translation_workflow._fit_translation_chunk(
            request,
            prompt_version=DEFAULT_PROMPT_VERSION,
            max_output_tokens=configured_output,
            request_context_limit_tokens=context_limit,
        )

    assert str(raised.value) == (
        f"translation region oversized on page 1 plans {planned_input} input tokens "
        f"plus a configured output limit of {configured_output} tokens, which exceeds "
        f"the {context_limit}-token context limit "
        f"({translation_workflow.INPUT_TOKEN_ESTIMATOR_VERSION}). "
        "Set workflow.translation_max_output_tokens to at most 256 tokens, or raise "
        "workflow.translation_request_context_limit_tokens."
    )


def test_translation_context_planner_reports_no_positive_output_capacity() -> None:
    request = build_translation_request(page(region("input-full", "谷折り", 0)))
    planned_input = translation_workflow.translation_context_tokens(
        request, prompt_version=DEFAULT_PROMPT_VERSION
    )

    with pytest.raises(translation_workflow.TranslationContextError) as raised:
        translation_workflow._fit_translation_chunk(
            request,
            prompt_version=DEFAULT_PROMPT_VERSION,
            max_output_tokens=1,
            request_context_limit_tokens=planned_input,
        )

    assert str(raised.value) == (
        f"translation region input-full on page 1 plans {planned_input} input tokens "
        "plus a configured output limit of 1 token, which exceeds the "
        f"{planned_input}-token context limit "
        f"({translation_workflow.INPUT_TOKEN_ESTIMATOR_VERSION}). "
        "The context limit minus planned input is 0 tokens, so no positive "
        "workflow.translation_max_output_tokens value can fit; raise "
        f"workflow.translation_request_context_limit_tokens above {planned_input} "
        "tokens."
    )


def test_translate_workflow_persists_ocr_source_identities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    output_path = tmp_path / "translation.json"
    write_ocr_page(ocr_path, page(region("r1", "折る", 0)))
    provenance = TranslatorProvenance(
        requested_model=DEFAULT_OPENROUTER_MODEL,
        resolved_model=DEFAULT_OPENROUTER_MODEL,
        provider="fixture",
        prompt_version=DEFAULT_PROMPT_VERSION,
    )
    batch = TranslationBatchResult(
        requested_region_ids=["r1"],
        results=[
            TranslationResult(
                region_id="r1",
                source_text="折る",
                english="Fold.",
                glossary_terms=[],
                preserve_tokens=[],
                confidence="high",
                ambiguities=[],
                needs_review=False,
                review_reason=None,
                translator=provenance,
            )
        ],
        provenance=provenance,
        cost=0.0001,
    )

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def translate(self, _: object) -> TranslationBatchResult:
            return batch

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    artifact, cache_hit = translate_ocr_page(
        ocr_path,
        output_path=output_path,
        model=DEFAULT_OPENROUTER_MODEL,
    )

    assert cache_hit is False
    assert artifact.document_id == DOCUMENT_ID
    assert artifact.source_image_sha256 == SOURCE_IMAGE_SHA256
    restored = translation_workflow.TranslationArtifact.model_validate_json(
        output_path.read_text(encoding="utf-8")
    )
    assert restored.document_id == DOCUMENT_ID
    assert restored.source_image_sha256 == SOURCE_IMAGE_SHA256


def _packet_page(
    page_index: int, text: str, *, document_id: str = DOCUMENT_ID
) -> OCRPage:
    return OCRPage(
        document_id=document_id,
        source_image_sha256=f"{page_index + 1:064x}",
        page_index=page_index,
        width_px=1000,
        height_px=1000,
        regions=(
            OCRRegion(
                region_id=f"p{page_index + 1:04d}-r0001",
                page_index=page_index,
                text=text,
                polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2)),
                confidence=None,
                reading_order=0,
                kind="paragraph",
                backend=BACKEND,
            ),
        ),
        backend=BACKEND,
    )


def _dense_packet_page(page_index: int, count: int) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=f"{page_index + 1:064x}",
        page_index=page_index,
        width_px=1000,
        height_px=1000,
        regions=tuple(
            OCRRegion(
                region_id=f"p{page_index + 1:04d}-r{region_index + 1:04d}",
                page_index=page_index,
                text=f"text {region_index}",
                polygon=((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2)),
                confidence=0.9,
                reading_order=region_index,
                kind="paragraph",
                backend=BACKEND,
            )
            for region_index in range(count)
        ),
        backend=BACKEND,
    )


def _glossary() -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="reviewed-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
        entries=[],
    )


def _applicability_glossary(
    *, decision: Literal["include", "exclude"] = "exclude", page_index: int = 0
) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="reviewed-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
        entries=[
            GlossaryEntry(
                source_term="谷折り",
                normalized_variants=["谷折"],
                english="valley fold",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p0001-r0001",
                        evidence_text="谷折り",
                    )
                ],
                status="accepted",
            )
        ],
        applicability_overrides=[
            GlossaryApplicabilityOverride(
                page_index=page_index,
                region_id=f"p{page_index + 1:04d}-r0001",
                source_term="谷折り",
                decision=decision,
                reviewer="region-reviewer@example.test",
                reviewed_at=datetime(2026, 8, 16, tzinfo=UTC),
                reason="Checked the exact OCR source region.",
            )
        ],
    )


def test_request_chunks_apply_exclusion_only_to_the_exact_region() -> None:
    glossary = _applicability_glossary()
    source_page = _packet_page(0, "谷折り")
    second_region = source_page.regions[0].model_copy(
        update={
            "region_id": "p0001-r0002",
            "text": "unrelated",
            "reading_order": 1,
        }
    )
    source_page = source_page.model_copy(
        update={"regions": (*source_page.regions, second_region)}
    )
    request = build_translation_request(
        source_page,
        glossary=glossary.accepted_entries,
    )

    chunks = translation_workflow._chunk_requests_with_glossary(
        request,
        glossary=glossary,
        max_regions_per_request=20,
    )

    assert [[item.region_id for item in chunk.items] for chunk in chunks] == [
        ["p0001-r0001"],
        ["p0001-r0002"],
    ]
    assert chunks[0].glossary == []
    assert chunks[1].glossary == glossary.accepted_entries


def test_unrelated_page_requests_remain_byte_equivalent() -> None:
    glossary = _applicability_glossary(page_index=0)
    request = build_translation_request(
        _packet_page(1, "unrelated"),
        glossary=glossary.accepted_entries,
    )
    baseline = translation_workflow._chunk_requests(request, 20)

    scoped = translation_workflow._chunk_requests_with_glossary(
        request,
        glossary=glossary,
        max_regions_per_request=20,
    )

    assert [item.model_dump_json() for item in scoped] == [
        item.model_dump_json() for item in baseline
    ]


def test_request_chunking_rejects_override_without_japanese_occurrence() -> None:
    glossary = _applicability_glossary()
    request = build_translation_request(
        _packet_page(0, "山折り"),
        glossary=glossary.accepted_entries,
    )

    with pytest.raises(ValueError, match="no matching Japanese source occurrence"):
        translation_workflow._chunk_requests_with_glossary(
            request,
            glossary=glossary,
            max_regions_per_request=20,
        )


def test_applicability_cache_identity_ignores_evidence_metadata() -> None:
    source_page = _packet_page(0, "谷折り")
    glossary = _applicability_glossary(decision="include")
    request = build_translation_request(
        source_page,
        glossary=glossary.accepted_entries,
    )
    binding = glossary.applicability_overrides[0]
    evidence_edit = binding.model_copy(
        update={
            "reviewer": "second-reviewer@example.test",
            "reviewed_at": datetime(2026, 8, 16, 1, tzinfo=UTC),
            "reason": "Expanded evidence without changing the decision.",
        }
    )
    proposal_edit = binding.model_copy(update={"proposed_english": "valley crease"})
    common = {
        "page": source_page,
        "model": DEFAULT_OPENROUTER_MODEL,
        "prompt_version": DEFAULT_PROMPT_VERSION,
        "zdr": True,
        "max_output_tokens": translation_workflow.DEFAULT_MAX_OUTPUT_TOKENS,
        "price_policy": PINNED_MODEL_PRICING[DEFAULT_OPENROUTER_MODEL],
    }

    original_hash = translation_workflow._request_sha256(
        request,
        **common,
        glossary_applicability=[binding],
    )
    evidence_hash = translation_workflow._request_sha256(
        request,
        **common,
        glossary_applicability=[evidence_edit],
    )
    proposal_hash = translation_workflow._request_sha256(
        request,
        **common,
        glossary_applicability=[proposal_edit],
    )

    assert evidence_hash == original_hash
    assert proposal_hash != original_hash


def _batch(
    request: TranslationRequest,
    *,
    cost: float | None = 0.001,
    requested_model: str = DEFAULT_OPENROUTER_MODEL,
    provider: str = "fixture",
    usage: UsageMetadata | None = None,
) -> TranslationBatchResult:
    provenance = TranslatorProvenance(
        requested_model=requested_model,
        resolved_model=requested_model,
        provider=provider,
        prompt_version=DEFAULT_PROMPT_VERSION,
    )
    return TranslationBatchResult(
        requested_region_ids=[item.region_id for item in request.items],
        results=[
            TranslationResult(
                region_id=item.region_id,
                source_text=item.source_text,
                english="Translated " + " ".join(item.preserve_tokens),
                glossary_terms=[],
                preserve_tokens=item.preserve_tokens,
                confidence="high",
                ambiguities=[],
                needs_review=False,
                review_reason=None,
                translator=provenance,
            )
            for item in request.items
        ],
        provenance=provenance,
        usage=usage,
        cost=cost,
    )


def test_packet_cache_context_sparse_pages_and_strict_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths: list[Path] = []
    for page_index, text in ((0, "first"), (1, "second"), (10, "sparse")):
        path = tmp_path / f"ocr-{page_index}.json"
        write_ocr_page(path, _packet_page(page_index, text))
        ocr_paths.append(path)
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        instances = 0
        translated: list[TranslationRequest] = []

        def __init__(self, **_: object) -> None:
            type(self).instances += 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.002

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            type(self).translated.append(request)
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    manifest = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
    )

    assert [page.translation_path for page in manifest.pages] == [
        "p0001.translation.json",
        "p0002.translation.json",
        "p0011.translation.json",
    ]
    assert FakeTranslator.instances == 1
    assert len(FakeTranslator.translated) == 3
    assert FakeTranslator.translated[0].context.following_text == ["second"]
    assert FakeTranslator.translated[1].context.preceding_text == ["first"]
    assert FakeTranslator.translated[1].context.following_text == []
    assert FakeTranslator.translated[2].context.preceding_text == []
    restored = read_translation_packet_manifest(
        output_dir / translation_workflow.TRANSLATION_PACKET_MANIFEST_NAME
    )
    assert restored == manifest
    with pytest.raises(ValueError):
        type(manifest).model_validate({**manifest.model_dump(), "unexpected": True})

    cached = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
    )
    assert cached.cache_hits == 3
    assert cached.actual_cost is None
    assert FakeTranslator.instances == 1
    assert len(FakeTranslator.translated) == 3

    write_ocr_page(ocr_paths[2], _packet_page(10, "changed sparse page"))
    changed = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
    )
    assert changed.cache_hits == 2
    assert FakeTranslator.instances == 2
    assert len(FakeTranslator.translated) == 4


def test_packet_reports_the_exact_provider_call_while_it_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(12, "slow request"))

    class ActivityToken:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.active: dict[str, object] | None = None

        def is_cancelled(self) -> bool:
            return False

        @contextmanager
        def provider_call(self, **details: object) -> Generator[None]:
            self.calls.append(details)
            self.active = details
            try:
                yield
            finally:
                self.active = None

    token = ActivityToken()

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, **kwargs: object) -> None:
            self.model = str(kwargs["model"])

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            assert token.active == {
                "stage": BookStage.TRANSLATE,
                "page_index": 12,
                "chunk_index": 0,
                "chunk_count": 1,
                "model": DEFAULT_OPENROUTER_MODEL,
                "region_count": 1,
            }
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    translate_ocr_packet(
        [ocr_path],
        output_dir=tmp_path / "translation",
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        cancellation=token,
    )

    assert token.active is None
    assert len(token.calls) == 1


def test_packet_failures_preserve_billed_artifacts_without_retrying_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "first"))

    class FakeTranslator(_NoBilledTranslationCalls):
        calls = 0
        response_cost: float | None = 0.001

        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.02

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            type(self).calls += 1
            return _batch(request, cost=type(self).response_cost)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    costly_dir = tmp_path / "costly"
    manifest = translate_ocr_packet(
        [ocr_path],
        output_dir=costly_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
    )
    assert FakeTranslator.calls == 1
    assert manifest.estimated_cost == pytest.approx(0.02)
    assert manifest.actual_cost == pytest.approx(0.001)
    assert (costly_dir / "p0001.translation.json").is_file()

    missing_dir = tmp_path / "missing"
    FakeTranslator.response_cost = None
    with pytest.raises(RuntimeError, match="response cost"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=missing_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
        )
    assert FakeTranslator.calls == 2
    assert (missing_dir / "p0001.translation.json").is_file()
    with pytest.raises(RuntimeError, match="requires explicit resolution"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=missing_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
        )
    assert FakeTranslator.calls == 2


def test_packet_rejects_mixed_documents_and_duplicate_pages(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    duplicate = tmp_path / "duplicate.json"
    mixed = tmp_path / "mixed.json"
    write_ocr_page(first, _packet_page(0, "first"))
    write_ocr_page(duplicate, _packet_page(0, "duplicate"))
    write_ocr_page(mixed, _packet_page(1, "mixed", document_id="c" * 64))

    with pytest.raises(ValueError, match="unique"):
        translate_ocr_packet(
            [first, duplicate],
            output_dir=tmp_path / "out",
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
        )
    with pytest.raises(ValueError, match="one document"):
        translate_ocr_packet(
            [first, mixed],
            output_dir=tmp_path / "out",
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
        )


def _packet_pages(tmp_path: Path, count: int) -> list[Path]:
    paths: list[Path] = []
    for page_index in range(count):
        path = tmp_path / f"packet-ocr-{page_index}.json"
        write_ocr_page(path, _packet_page(page_index, f"page {page_index}"))
        paths.append(path)
    return paths


def test_packet_rejects_out_of_range_api_concurrency(tmp_path: Path) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "first"))

    for concurrency in (0, -1, translation_workflow.MAX_API_CONCURRENCY + 1):
        with pytest.raises(ValueError, match="max_api_concurrency"):
            translate_ocr_packet(
                [ocr_path],
                output_dir=tmp_path / "out",
                glossary=_glossary(),
                model=DEFAULT_OPENROUTER_MODEL,
                max_api_concurrency=concurrency,
            )
    assert not (tmp_path / "out").exists()


def test_packet_bounded_concurrency_keeps_source_order_despite_late_completions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths = _packet_pages(tmp_path, 4)
    output_dir = tmp_path / "translation"
    dispatched = threading.Barrier(3)
    release_second = threading.Event()
    release_first = threading.Event()

    class FakeTranslator(_NoBilledTranslationCalls):
        state = threading.Lock()
        instances = 0
        in_flight = 0
        peak_in_flight = 0
        completions: list[int] = []

        def __init__(self, **_: object) -> None:
            with FakeTranslator.state:
                type(self).instances += 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.002

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            page_index = request.context.page_index
            with FakeTranslator.state:
                type(self).in_flight += 1
                type(self).peak_in_flight = max(
                    type(self).peak_in_flight, type(self).in_flight
                )
            try:
                if page_index < 3:
                    dispatched.wait(timeout=10)
                if page_index == 2:
                    release_second.set()
                elif page_index == 1:
                    assert release_second.wait(timeout=10)
                    release_first.set()
                elif page_index == 0:
                    assert release_first.wait(timeout=10)
                with FakeTranslator.state:
                    type(self).completions.append(page_index)
                return _batch(request)
            finally:
                with FakeTranslator.state:
                    type(self).in_flight -= 1

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    manifest = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        max_api_concurrency=3,
    )

    assert FakeTranslator.peak_in_flight == 3
    assert FakeTranslator.instances == 3
    completions = FakeTranslator.completions
    assert sorted(completions) == [0, 1, 2, 3]
    assert completions.index(2) < completions.index(1) < completions.index(0)
    assert [page.page_index for page in manifest.pages] == [0, 1, 2, 3]
    assert [page.translation_path for page in manifest.pages] == [
        "p0001.translation.json",
        "p0002.translation.json",
        "p0003.translation.json",
        "p0004.translation.json",
    ]
    assert manifest.cache_hits == 0
    assert manifest.estimated_cost == pytest.approx(0.008)
    assert manifest.actual_cost == pytest.approx(0.004)
    for record in manifest.pages:
        artifact = TranslationArtifact.model_validate_json(
            (output_dir / record.translation_path).read_text(encoding="utf-8")
        )
        assert artifact.page_index == record.page_index
        assert artifact.request_sha256 == record.request_sha256
        assert artifact.result.results[0].source_text == f"page {record.page_index}"


def test_packet_structural_preflight_dispatches_nothing_when_a_page_is_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths = _packet_pages(tmp_path, 4)
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        instances = 0
        estimated = 0

        def __init__(self, **_: object) -> None:
            type(self).instances += 1

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            type(self).estimated += 1
            if type(self).estimated == 4:
                raise TranslationConfigurationError(
                    "translation request exceeds the 128-item limit"
                )
            return 0.02

        def translate(self, _: TranslationRequest) -> TranslationBatchResult:
            raise AssertionError("no page may be dispatched after a failed preflight")

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(TranslationConfigurationError, match="item limit"):
        translate_ocr_packet(
            ocr_paths,
            output_dir=output_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_api_concurrency=4,
        )
    assert FakeTranslator.instances == 1
    assert FakeTranslator.estimated == 4
    assert not output_dir.exists()


def test_packet_large_estimates_dispatch_and_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths = _packet_pages(tmp_path, 4)
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 5.0

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    manifest = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
    )
    assert manifest.cache_hits == 0
    assert manifest.estimated_cost == pytest.approx(20.0)
    assert manifest.actual_cost == pytest.approx(0.004)
    assert [page.estimated_cost for page in manifest.pages] == [pytest.approx(5.0)] * 4


def test_packet_concurrent_page_failure_keeps_siblings_and_resumes_that_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths = _packet_pages(tmp_path, 3)
    output_dir = tmp_path / "translation"
    dispatched = threading.Barrier(3)

    class FakeTranslator(_NoBilledTranslationCalls):
        state = threading.Lock()
        translated: list[int] = []
        failing = True

        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.002

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            page_index = request.context.page_index
            with FakeTranslator.state:
                type(self).translated.append(page_index)
            if type(self).failing:
                dispatched.wait(timeout=10)
                if page_index == 1:
                    raise TranslationTransportError("OpenRouter request failed: boom")
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(TranslationTransportError, match="boom"):
        translate_ocr_packet(
            ocr_paths,
            output_dir=output_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_api_concurrency=3,
        )

    assert sorted(FakeTranslator.translated) == [0, 1, 2]
    assert (output_dir / "p0001.translation.json").is_file()
    assert (output_dir / "p0003.translation.json").is_file()
    assert not (output_dir / "p0002.translation.json").exists()
    assert not (
        output_dir / translation_workflow.TRANSLATION_PACKET_MANIFEST_NAME
    ).exists()

    FakeTranslator.failing = False
    FakeTranslator.translated.clear()
    manifest = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        max_api_concurrency=3,
    )
    assert FakeTranslator.translated == [1]
    assert manifest.cache_hits == 2
    assert [page.page_index for page in manifest.pages] == [0, 1, 2]
    assert [page.cache_hit for page in manifest.pages] == [True, False, True]
    assert manifest.estimated_cost == pytest.approx(0.002)
    assert manifest.actual_cost == pytest.approx(0.001)


def test_packet_multiple_concurrent_failures_raise_one_ordered_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths = _packet_pages(tmp_path, 3)
    output_dir = tmp_path / "translation"
    dispatched = threading.Barrier(3)

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.002

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            page_index = request.context.page_index
            dispatched.wait(timeout=10)
            if page_index in (0, 2):
                raise TranslationTransportError(
                    f"OpenRouter request failed: page {page_index} down"
                )
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(TranslationPacketError) as caught:
        translate_ocr_packet(
            ocr_paths,
            output_dir=output_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_api_concurrency=3,
        )

    assert [index for index, _ in caught.value.page_failures] == [0, 2]
    message = str(caught.value)
    assert message.startswith("2 packet pages failed: page 1: ")
    assert message.index("page 1: ") < message.index("page 3: ")
    assert "page 0 down" in message
    assert "page 2 down" in message
    assert (output_dir / "p0002.translation.json").is_file()


@pytest.mark.parametrize(
    "failure",
    [
        TranslationSchemaError("invalid structured response"),
        TranslationLengthError("finish_reason=length"),
        TranslationTransientProviderError("finish_reason=error"),
        TranslationRouteUnavailableError(
            404, "No endpoints found that can handle the requested parameters"
        ),
        TranslationHTTPError(429, "rate limited"),
        TranslationHTTPError(503, "provider unavailable"),
    ],
)
def test_corrective_fallback_triggers_for_recoverable_primary_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    ocr_path = tmp_path / "ocr.json"
    output_path = tmp_path / "translation.json"
    write_ocr_page(ocr_path, _packet_page(0, "fold"))
    calls: list[str] = []

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, *, model: str, **_: object) -> None:
            self.model = model

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            calls.append(self.model)
            if self.model == DEFAULT_OPENROUTER_MODEL:
                raise failure
            return _batch(
                request,
                cost=0.006,
                requested_model=self.model,
                provider="terra-provider",
            )

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    artifact, cache_hit = translate_ocr_page(
        ocr_path,
        output_path=output_path,
        model=DEFAULT_OPENROUTER_MODEL,
        fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    )

    assert cache_hit is False
    assert calls == [DEFAULT_OPENROUTER_MODEL, DEFAULT_CORRECTIVE_FALLBACK_MODEL]
    assert artifact.result.provenance.requested_model == (
        DEFAULT_CORRECTIVE_FALLBACK_MODEL
    )
    assert artifact.result.provenance.provider == "terra-provider"
    assert artifact.result.cost == pytest.approx(0.006)


def test_fallback_failure_preserves_both_models_and_typed_causes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "fold"))
    calls: list[str] = []
    primary_error = TranslationSchemaError(
        "structured response contains duplicate region IDs"
    )
    fallback_error = TranslationRouteUnavailableError(
        404, "No endpoints found that can handle the requested parameters"
    )

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, *, model: str, **_: object) -> None:
            self.model = model

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.0

        def translate(self, _: TranslationRequest) -> TranslationBatchResult:
            calls.append(self.model)
            if self.model == DEFAULT_OPENROUTER_MODEL:
                raise primary_error
            raise fallback_error

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(TranslationFallbackError) as caught:
        translate_ocr_page(
            ocr_path,
            output_path=tmp_path / "translation.json",
            model=DEFAULT_OPENROUTER_MODEL,
            fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
        )

    assert calls == [DEFAULT_OPENROUTER_MODEL, DEFAULT_CORRECTIVE_FALLBACK_MODEL]
    failure = caught.value
    assert failure.primary_model == DEFAULT_OPENROUTER_MODEL
    assert failure.primary_error is primary_error
    assert failure.fallback_model == DEFAULT_CORRECTIVE_FALLBACK_MODEL
    assert failure.fallback_error is fallback_error
    assert primary_error.args == ("structured response contains duplicate region IDs",)
    assert fallback_error.args == (
        "No endpoints found that can handle the requested parameters",
    )
    message = str(failure)
    assert f"primary model {DEFAULT_OPENROUTER_MODEL!r}" in message
    assert f"fallback model {DEFAULT_CORRECTIVE_FALLBACK_MODEL!r}" in message
    assert "TranslationSchemaError" in message
    assert "TranslationRouteUnavailableError" in message
    assert "duplicate region IDs" in message
    assert "No endpoints found" in message


@pytest.mark.parametrize(
    "failure",
    [
        TranslationTransportError("connection reset"),
        TranslationHTTPError(401, "unauthorized"),
        TranslationHTTPError(404, "generic route lookup failed"),
        TranslationProviderError("content filter"),
        TranslationSchemaError("persisted chunk invariant", model_response=False),
    ],
)
def test_corrective_fallback_never_masks_transport_or_provider_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Exception,
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "fold"))
    calls: list[str] = []

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, *, model: str, **_: object) -> None:
            self.model = model

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def translate(self, _: TranslationRequest) -> TranslationBatchResult:
            calls.append(self.model)
            raise failure

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(type(failure), match=str(failure)):
        translate_ocr_page(
            ocr_path,
            output_path=tmp_path / "translation.json",
            model=DEFAULT_OPENROUTER_MODEL,
            fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
        )

    assert calls == [DEFAULT_OPENROUTER_MODEL]


def test_packet_chunks_dense_page_with_full_context_order_and_mixed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = [
        _packet_page(0, "previous"),
        _dense_packet_page(1, 45),
        _packet_page(2, "following"),
    ]
    ocr_paths: list[Path] = []
    for source_page in pages:
        path = tmp_path / f"ocr-{source_page.page_index}.json"
        write_ocr_page(path, source_page)
        ocr_paths.append(path)
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        dense_requests: list[TranslationRequest] = []

        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.01

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            if request.context.page_index != 1:
                return _batch(request)
            type(self).dense_requests.append(request)
            ordinal = len(type(self).dense_requests)
            provider = "provider-a" if ordinal != 2 else "provider-b"
            provenance = TranslatorProvenance(
                requested_model=DEFAULT_OPENROUTER_MODEL,
                resolved_model=f"resolved-{provider}",
                provider=provider,
                prompt_version=DEFAULT_PROMPT_VERSION,
            )
            results = [
                TranslationResult(
                    region_id=item.region_id,
                    source_text=item.source_text,
                    english=f"English {item.region_id}",
                    glossary_terms=[],
                    preserve_tokens=item.preserve_tokens,
                    confidence="high",
                    ambiguities=[],
                    needs_review=False,
                    review_reason=None,
                    translator=provenance,
                )
                for item in reversed(request.items)
            ]
            return TranslationBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                results=results,
                provenance=provenance,
                usage=UsageMetadata(
                    requests=1,
                    prompt_tokens=len(request.items),
                    completion_tokens=len(request.items) * 2,
                    reasoning_tokens=len(request.items) * 4,
                    total_tokens=len(request.items) * 3,
                    cost=ordinal / 100,
                ),
                cost=ordinal / 100,
                latency_seconds=float(ordinal),
            )

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        max_regions_per_request=20,
    )

    dense_requests = FakeTranslator.dense_requests
    assert [len(request.items) for request in dense_requests] == [20, 20, 5]
    assert all(
        request.context == dense_requests[0].context for request in dense_requests
    )
    assert dense_requests[0].context.preceding_text == ["previous"]
    assert dense_requests[0].context.following_text == ["following"]
    assert all(
        request.glossary == _glossary().accepted_entries for request in dense_requests
    )
    artifact = TranslationArtifact.model_validate_json(
        (output_dir / "p0002.translation.json").read_text(encoding="utf-8")
    )
    expected_region_ids = [
        f"p0002-r{region_index + 1:04d}" for region_index in range(45)
    ]
    assert artifact.source_region_ids == expected_region_ids
    assert [
        result.region_id for result in artifact.result.results
    ] == expected_region_ids
    assert [len(chunk.source_region_ids) for chunk in artifact.chunk_evidence] == [
        20,
        20,
        5,
    ]
    assert [chunk.provenance.provider for chunk in artifact.chunk_evidence] == [
        "provider-a",
        "provider-b",
        "provider-a",
    ]
    assert artifact.result.provenance.provider is None
    assert artifact.result.provenance.resolved_model == "mixed"
    assert artifact.result.cost == pytest.approx(0.06)
    assert artifact.result.latency_seconds == pytest.approx(6.0)
    assert artifact.result.usage is not None
    assert artifact.result.usage.requests == 3
    assert artifact.result.usage.prompt_tokens == 45
    assert artifact.result.usage.completion_tokens == 90
    assert artifact.result.usage.reasoning_tokens == 180
    assert artifact.result.usage.total_tokens == 135
    assert artifact.result.usage.cost == pytest.approx(0.06)


@pytest.mark.parametrize(
    "failure",
    [
        TranslationSchemaError("malformed structured response"),
        TranslationLengthError("finish_reason=length"),
    ],
)
def test_translation_bisects_model_content_failures_to_exact_ids(
    failure: TranslationSchemaError | TranslationLengthError,
) -> None:
    request = build_translation_request(
        _dense_packet_page(0, 3),
        glossary=_glossary().accepted_entries,
    )

    class FakeTranslator(_NoBilledTranslationCalls):
        model = DEFAULT_OPENROUTER_MODEL
        prompt_version = DEFAULT_PROMPT_VERSION
        calls: list[int] = []

        def translate(self, current: TranslationRequest) -> TranslationBatchResult:
            type(self).calls.append(len(current.items))
            if len(current.items) > 1:
                raise failure
            usage = UsageMetadata(
                requests=1,
                prompt_tokens=1,
                completion_tokens=2,
                reasoning_tokens=(
                    None if current.items[0].region_id.endswith("0002") else 1
                ),
                total_tokens=3,
            )
            return _batch(current, usage=usage)

    result = translation_workflow._translate_with_bisection(
        FakeTranslator(),
        None,
        request,
    )

    assert FakeTranslator.calls == [3, 1, 2, 1, 1]
    assert result.requested_region_ids == [item.region_id for item in request.items]
    assert [item.region_id for item in result.results] == result.requested_region_ids
    assert result.usage is not None
    assert result.usage.requests == 3
    assert result.usage.prompt_tokens == 3
    assert result.usage.completion_tokens == 6
    assert result.usage.reasoning_tokens is None
    assert result.usage.total_tokens == 9


def test_length_bisection_persists_every_billed_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    output_path = tmp_path / "translation.json"
    write_ocr_page(ocr_path, _dense_packet_page(0, 3))
    calls: list[int] = []

    class FakeTranslator(_NoBilledTranslationCalls):
        def __init__(self, *, model: str, prompt_version: str, **_: object) -> None:
            self.model = model
            self.prompt_version = prompt_version
            self._failures: list[FailedModelResponse] = []

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.004

        def drain_billed_failures(self) -> tuple[FailedModelResponse, ...]:
            drained = tuple(self._failures)
            self._failures.clear()
            return drained

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            calls.append(len(request.items))
            if len(request.items) > 1:
                provenance = TranslatorProvenance(
                    requested_model=self.model,
                    resolved_model=self.model,
                    provider="fixture-provider",
                    prompt_version=self.prompt_version,
                )
                self._failures.append(
                    FailedModelResponse(
                        billed=BilledResponse(
                            response_id=f"gen-length-{len(request.items)}",
                            provenance=provenance,
                            usage=UsageMetadata(
                                requests=1,
                                prompt_tokens=10,
                                completion_tokens=5,
                                total_tokens=15,
                                cost=0.002,
                            ),
                            cost=0.002,
                            estimated_cost=0.004,
                            latency_seconds=0.2,
                        ),
                        reason="finish_reason=length",
                    )
                )
                raise TranslationLengthError("finish_reason=length")
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    artifact, cache_hit = translate_ocr_page(
        ocr_path,
        output_path=output_path,
        model=DEFAULT_OPENROUTER_MODEL,
    )

    assert cache_hit is False
    assert calls == [3, 1, 2, 1, 1]
    assert artifact.source_region_ids == [
        "p0001-r0001",
        "p0001-r0002",
        "p0001-r0003",
    ]
    receipt_paths = sorted((tmp_path / ".chunks" / "p0001").glob(FAILED_CALL_GLOB))
    receipts = [read_failed_call_artifact(path) for path in receipt_paths]
    assert [receipt.attempt for receipt in receipts] == [1, 2]
    assert [receipt.failure.billed.response_id for receipt in receipts] == [
        "gen-length-3",
        "gen-length-2",
    ]
    assert [receipt.failure.billed.cost for receipt in receipts] == [0.002, 0.002]
    assert all(receipt.failure.reason == "finish_reason=length" for receipt in receipts)


def test_packet_fallback_preserves_primary_chunks_and_resumes_mixed_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _dense_packet_page(0, 45))
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        calls: list[tuple[str, int]] = []

        def __init__(self, *, model: str, **_: object) -> None:
            self.model = model

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.02 if self.model == DEFAULT_CORRECTIVE_FALLBACK_MODEL else 0.01

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            type(self).calls.append((self.model, len(request.items)))
            if (
                self.model == DEFAULT_OPENROUTER_MODEL
                and request.items[0].region_id >= "p0001-r0041"
            ):
                raise TranslationRouteUnavailableError(
                    404,
                    "No endpoints found that can handle the requested parameters",
                )
            if self.model == DEFAULT_CORRECTIVE_FALLBACK_MODEL:
                return _batch(
                    request,
                    cost=0.006,
                    requested_model=self.model,
                    provider="terra-provider",
                    usage=UsageMetadata(
                        prompt_tokens=10,
                        completion_tokens=20,
                        total_tokens=30,
                        cost=0.006,
                    ),
                )
            return _batch(
                request,
                requested_model=self.model,
                provider="primary-provider",
                usage=UsageMetadata(
                    prompt_tokens=2,
                    completion_tokens=4,
                    total_tokens=6,
                    cost=0.001,
                ),
            )

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    with pytest.raises(
        TranslationRouteUnavailableError,
        match="No endpoints found that can handle the requested parameters",
    ):
        translate_ocr_packet(
            [ocr_path],
            output_dir=output_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_regions_per_request=20,
        )
    chunk_dir = output_dir / ".chunks" / "p0001"
    primary_chunk_bytes = {
        name: (chunk_dir / name).read_bytes()
        for name in (
            "c0001.translation-chunk.json",
            "c0002.translation-chunk.json",
        )
    }
    assert FakeTranslator.calls[:2] == [
        (DEFAULT_OPENROUTER_MODEL, 20),
        (DEFAULT_OPENROUTER_MODEL, 20),
    ]
    assert all(model == DEFAULT_OPENROUTER_MODEL for model, _ in FakeTranslator.calls)
    assert not (chunk_dir / "c0003.translation-chunk.json").exists()

    FakeTranslator.calls.clear()
    manifest = translate_ocr_packet(
        [ocr_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
        max_regions_per_request=20,
    )

    assert FakeTranslator.calls == [
        (DEFAULT_OPENROUTER_MODEL, 5),
        (DEFAULT_CORRECTIVE_FALLBACK_MODEL, 5),
    ]
    assert {
        name: (chunk_dir / name).read_bytes() for name in primary_chunk_bytes
    } == primary_chunk_bytes
    artifact = TranslationArtifact.model_validate_json(
        (output_dir / "p0001.translation.json").read_text(encoding="utf-8")
    )
    assert artifact.model == DEFAULT_OPENROUTER_MODEL
    assert artifact.zdr is True
    assert [chunk.provenance.requested_model for chunk in artifact.chunk_evidence] == [
        DEFAULT_OPENROUTER_MODEL,
        DEFAULT_OPENROUTER_MODEL,
        DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    ]
    assert [chunk.provenance.provider for chunk in artifact.chunk_evidence] == [
        "primary-provider",
        "primary-provider",
        "terra-provider",
    ]
    assert artifact.chunk_evidence[2].cost == pytest.approx(0.006)
    assert artifact.chunk_evidence[2].usage is not None
    assert artifact.chunk_evidence[2].usage.total_tokens == 30
    assert artifact.result.provenance.resolved_model == "mixed"
    assert artifact.result.provenance.requested_model == DEFAULT_OPENROUTER_MODEL
    assert artifact.result.provenance.provider is None
    assert all(
        result.translator == artifact.result.provenance
        for result in artifact.result.results
    )
    assert artifact.result.cost == pytest.approx(0.008)
    assert artifact.result.usage is not None
    assert artifact.result.usage.total_tokens == 42
    assert manifest.actual_cost == pytest.approx(0.006)
    assert manifest.estimated_cost == pytest.approx(0.03)

    class ForbiddenTranslator:
        def __init__(self, **_: object) -> None:
            raise AssertionError("a complete fallback artifact must be reused")

    monkeypatch.setattr(
        translation_workflow, "OpenRouterTranslator", ForbiddenTranslator
    )
    resumed = translate_ocr_packet(
        [ocr_path],
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        fallback_model=DEFAULT_CORRECTIVE_FALLBACK_MODEL,
        max_regions_per_request=20,
    )
    assert resumed.cache_hits == 1
    assert resumed.actual_cost is None


def test_packet_chunk_size_change_invalidates_only_changed_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_paths: list[Path] = []
    for source_page in (_packet_page(0, "single"), _dense_packet_page(1, 45)):
        path = tmp_path / f"ocr-{source_page.page_index}.json"
        write_ocr_page(path, source_page)
        ocr_paths.append(path)
    output_dir = tmp_path / "translation"

    class FakeTranslator(_NoBilledTranslationCalls):
        calls: list[tuple[int, int]] = []

        def __init__(self, **_: object) -> None:
            pass

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def estimate_request_cost(self, _: TranslationRequest) -> float:
            return 0.01

        def translate(self, request: TranslationRequest) -> TranslationBatchResult:
            type(self).calls.append((request.context.page_index, len(request.items)))
            return _batch(request)

    monkeypatch.setattr(translation_workflow, "OpenRouterTranslator", FakeTranslator)
    first = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        max_regions_per_request=20,
    )
    first_single_hash = first.pages[0].request_sha256
    FakeTranslator.calls.clear()

    changed = translate_ocr_packet(
        ocr_paths,
        output_dir=output_dir,
        glossary=_glossary(),
        model=DEFAULT_OPENROUTER_MODEL,
        max_regions_per_request=25,
    )
    assert FakeTranslator.calls == [(1, 25), (1, 20)]
    assert [page.cache_hit for page in changed.pages] == [True, False]
    assert changed.pages[0].request_sha256 == first_single_hash
    assert changed.pages[1].request_sha256 != first.pages[1].request_sha256


def test_packet_refuses_chunk_cache_symlink_escape_before_client_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "single"))
    output_dir = tmp_path / "translation"
    output_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (output_dir / ".chunks").symlink_to(outside, target_is_directory=True)

    class ForbiddenTranslator:
        def __init__(self, **_: object) -> None:
            raise AssertionError(
                "chunk confinement must fail before client construction"
            )

    monkeypatch.setattr(
        translation_workflow, "OpenRouterTranslator", ForbiddenTranslator
    )
    with pytest.raises(ValueError, match="escapes"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=output_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
        )
