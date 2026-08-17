import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import origami_pdf.ocr.artifacts as artifacts_module
from origami_pdf.ocr import (
    BackendMetadata,
    FixtureOCRBackend,
    ModelWeight,
    ModelWeightFile,
    OCRBackend,
    OCRPage,
    OCRRegion,
    normalize_box,
    normalize_polygon,
    read_ocr_pages,
    write_ocr_pages,
)

BACKEND = BackendMetadata(name="test", version="1", device="cpu")
DOCUMENT_ID = hashlib.sha256(b"source.pdf").hexdigest()
SOURCE_IMAGE = b"rendered page"
SOURCE_IMAGE_SHA256 = hashlib.sha256(SOURCE_IMAGE).hexdigest()


def region(*, page_index: int = 0, reading_order: int = 0) -> OCRRegion:
    return OCRRegion(
        region_id=f"region-{reading_order}",
        page_index=page_index,
        polygon=((0.1, 0.2), (0.4, 0.2), (0.4, 0.3), (0.1, 0.3)),
        text="折り紙",
        confidence=0.9,
        orientation="horizontal",
        reading_order=reading_order,
        kind="text",
        backend=BACKEND,
    )


def page(page_index: int = 0) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=SOURCE_IMAGE_SHA256,
        page_index=page_index,
        width_px=100,
        height_px=200,
        regions=(region(page_index=page_index),),
        backend=BACKEND,
    )


def test_polygon_is_canonical_and_rejects_invalid_coordinates() -> None:
    normalized = normalize_polygon(
        [(40, 60), (10, 60), (10, 40), (40, 40)], width_px=100, height_px=200
    )
    assert normalized == ((0.1, 0.2), (0.4, 0.2), (0.4, 0.3), (0.1, 0.3))

    with pytest.raises(ValueError, match="inclusive range"):
        OCRRegion(
            **{
                **region().model_dump(),
                "polygon": ((-0.1, 0.0), (0.5, 0.0), (0.5, 0.5)),
            }
        )
    with pytest.raises(ValueError, match="non-zero area"):
        OCRRegion(
            **{
                **region().model_dump(),
                "polygon": ((0.0, 0.0), (0.5, 0.5), (1.0, 1.0)),
            }
        )
    with pytest.raises(ValueError, match=r"\[x, y\] pairs"):
        normalize_polygon([[0, 0, 1], [1, 0], [1, 1]], width_px=1, height_px=1)


def test_box_normalization_uses_top_left_origin() -> None:
    assert normalize_box([20, 10, 80, 50], width_px=100, height_px=100) == (
        (0.2, 0.1),
        (0.8, 0.1),
        (0.8, 0.5),
        (0.2, 0.5),
    )
    with pytest.raises(ValueError, match="x2 > x1"):
        normalize_box([20, 10, 10, 50], width_px=100, height_px=100)


def test_models_are_strict_and_page_invariants_are_enforced() -> None:
    with pytest.raises(ValidationError):
        OCRPage(
            document_id=DOCUMENT_ID,
            source_image_sha256=SOURCE_IMAGE_SHA256,
            page_index="0",
            width_px=100,
            height_px=200,
            regions=(),
            backend=BACKEND,
        )
    missing_identity = page().model_dump(mode="python")
    missing_identity.pop("source_image_sha256")
    with pytest.raises(ValidationError, match="source_image_sha256"):
        OCRPage.model_validate(missing_identity)
    invalid_identity = page().model_dump(mode="python")
    invalid_identity["document_id"] = "not-a-sha256"
    with pytest.raises(ValidationError, match="document_id"):
        OCRPage.model_validate(invalid_identity)

    with pytest.raises(ValueError, match="must match"):
        OCRPage(
            document_id=DOCUMENT_ID,
            source_image_sha256=SOURCE_IMAGE_SHA256,
            page_index=1,
            width_px=100,
            height_px=200,
            regions=(region(page_index=0),),
            backend=BACKEND,
        )


def test_ocr_models_and_artifact_reads_are_bounded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    oversized_region = region().model_dump(mode="python")
    oversized_region["text"] = "x" * 20_001
    with pytest.raises(ValidationError, match="text"):
        OCRRegion.model_validate(oversized_region)

    oversized_polygon = region().model_dump(mode="python")
    oversized_polygon["polygon"] = tuple((0.1, 0.2) for _ in range(65))
    with pytest.raises(ValidationError, match="64 points"):
        OCRRegion.model_validate(oversized_polygon)

    oversized_page = page().model_dump(mode="python")
    oversized_page["regions"] = tuple(
        {
            **region(reading_order=index).model_dump(mode="python"),
            "region_id": f"region-{index}",
        }
        for index in range(1_025)
    )
    with pytest.raises(ValidationError, match="1024"):
        OCRPage.model_validate(oversized_page)

    artifact = tmp_path / "oversized.json"
    artifact.write_bytes(b"0123456789")
    monkeypatch.setattr(artifacts_module, "_MAX_OCR_JSON_BYTES", 8)
    with pytest.raises(ValueError, match="byte input limit"):
        artifacts_module.read_ocr_page(artifact)


def test_fixture_backend_and_artifacts_are_deterministic(tmp_path: Path) -> None:
    artifact = tmp_path / "ocr" / "pages.json"
    expected = page()
    write_ocr_pages(artifact, [expected])
    assert read_ocr_pages(artifact) == (expected,)
    payload = json.loads(artifact.read_text(encoding="utf-8"))[0]
    assert payload["document_id"] == DOCUMENT_ID
    assert payload["source_image_sha256"] == SOURCE_IMAGE_SHA256

    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    first_image.write_bytes(SOURCE_IMAGE)
    second_image.write_bytes(SOURCE_IMAGE)
    backend = FixtureOCRBackend.from_artifact(artifact)
    assert isinstance(backend, OCRBackend)
    first = backend.recognize(first_image, 0, document_id=DOCUMENT_ID)
    second = backend.recognize(second_image, 0, document_id=DOCUMENT_ID)
    assert first == second
    assert first.backend.name == "fixture"
    assert all(item.backend == first.backend for item in first.regions)
    with pytest.raises(ValueError, match="document_id"):
        backend.recognize(first_image, 0, document_id="0" * 64)
    second_image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source_image_sha256"):
        backend.recognize(second_image, 0, document_id=DOCUMENT_ID)
    with pytest.raises(KeyError, match="available page indexes: 0"):
        backend.recognize(first_image, 1, document_id=DOCUMENT_ID)


def test_model_weight_provenance_is_strict_and_backward_compatible() -> None:
    weight_file = ModelWeightFile(
        relpath="model.safetensors",
        size_bytes=7,
        sha256="a" * 64,
    )
    weight = ModelWeight(
        name="text_detector",
        repo_id="acme/det",
        revision="cafe" * 10,
        source="huggingface",
        license="CC-BY-NC-SA-4.0",
        cache_path="~/.cache/huggingface/hub/models--acme--det",
        files=(weight_file,),
    )
    metadata = BackendMetadata(
        name="test", version="1", device="cpu", weights=(weight,)
    )
    assert metadata.weights[0].files[0].size_bytes == 7

    # Artifacts written before weight provenance existed still validate.
    legacy = BackendMetadata.model_validate(
        {"name": "test", "version": "1", "device": "cpu", "details": {}}
    )
    assert legacy.weights == ()

    with pytest.raises(ValidationError):
        ModelWeightFile(relpath="model.safetensors", size_bytes=7, sha256="not-hex")
    with pytest.raises(ValidationError):
        ModelWeight(
            name="empty",
            source="huggingface",
            cache_path="~/cache",
            files=(),
        )
    with pytest.raises(ValidationError):
        weight.name = "mutated"  # type: ignore[misc]
