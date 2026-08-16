from __future__ import annotations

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
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
    build_translation_request,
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


def test_request_preserves_labels_measurements_and_standalone_step_numbers() -> None:
    request = build_translation_request(
        page(
            region("prose", "第2弾として1作を追加", 0),
            region("label", "Aから10 mm谷折り", 1),
            region("step", "12", 2),
        )
    )

    assert request.items[0].preserve_tokens == []
    assert request.items[1].preserve_tokens == ["A", "10 mm"]
    assert request.items[2].preserve_tokens == ["12"]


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
        prompt_version="origami-translation-v1",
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
