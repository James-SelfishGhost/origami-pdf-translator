from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import pytest

import origami_pdf.translation.workflow as translation_workflow
from origami_pdf.ocr import (
    BackendMetadata,
    OCRPage,
    OCRRegion,
    write_ocr_page,
)
from origami_pdf.translation import (
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    GlossaryArtifact,
    TranslationBatchResult,
    TranslationRequest,
    TranslationResult,
    TranslatorProvenance,
    build_translation_request,
    read_translation_packet_manifest,
    translate_ocr_packet,
    translate_ocr_page,
)

BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
DOCUMENT_ID = "a" * 64
SOURCE_IMAGE_SHA256 = "b" * 64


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
            region("step", "12", 3),
        )
    )

    assert request.items[0].preserve_tokens == ["2013", "2", "3", "18"]
    assert request.items[1].preserve_tokens == []
    assert request.items[2].preserve_tokens == ["A", "10 mm"]
    assert request.items[3].preserve_tokens == ["12"]


def test_request_preserves_reading_order() -> None:
    request = build_translation_request(
        page(
            region("first", "先", 1),
            region("second", "後", 2),
        )
    )

    assert [item.region_id for item in request.items] == ["first", "second"]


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

    class FakeTranslator:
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


def _packet_page(page_index: int, text: str, *, document_id: str = DOCUMENT_ID) -> OCRPage:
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


def _glossary() -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=DOCUMENT_ID,
        glossary_version="reviewed-v1",
        reviewer="human@example.test",
        reviewed_at=datetime(2026, 8, 15, tzinfo=UTC),
        entries=[],
    )


def _batch(request: TranslationRequest, *, cost: float | None = 0.001) -> TranslationBatchResult:
    provenance = TranslatorProvenance(
        requested_model=DEFAULT_OPENROUTER_MODEL,
        resolved_model=DEFAULT_OPENROUTER_MODEL,
        provider="fixture",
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

    class FakeTranslator:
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
        max_estimated_run_dollars=0.01,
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
        max_estimated_run_dollars=0.01,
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
        max_estimated_run_dollars=0.01,
    )
    assert changed.cache_hits == 2
    assert FakeTranslator.instances == 2
    assert len(FakeTranslator.translated) == 4


def test_packet_failures_preserve_billed_artifacts_without_retrying_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = tmp_path / "ocr.json"
    write_ocr_page(ocr_path, _packet_page(0, "first"))

    class FakeTranslator:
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
    with pytest.raises(RuntimeError, match="run ceiling"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=tmp_path / "preflight",
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_estimated_run_dollars=0.01,
        )
    assert FakeTranslator.calls == 0

    actual_dir = tmp_path / "actual"
    FakeTranslator.response_cost = 0.04
    with pytest.raises(RuntimeError, match="actual OpenRouter packet cost"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=actual_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_estimated_run_dollars=0.03,
        )
    assert FakeTranslator.calls == 1
    assert (actual_dir / "p0001.translation.json").is_file()
    with pytest.raises(RuntimeError, match="requires explicit resolution"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=actual_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_estimated_run_dollars=0.03,
        )
    assert FakeTranslator.calls == 1

    missing_dir = tmp_path / "missing"
    FakeTranslator.response_cost = None
    with pytest.raises(RuntimeError, match="response cost"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=missing_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_estimated_run_dollars=0.03,
        )
    assert FakeTranslator.calls == 2
    assert (missing_dir / "p0001.translation.json").is_file()
    with pytest.raises(RuntimeError, match="requires explicit resolution"):
        translate_ocr_packet(
            [ocr_path],
            output_dir=missing_dir,
            glossary=_glossary(),
            model=DEFAULT_OPENROUTER_MODEL,
            max_estimated_run_dollars=0.03,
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
