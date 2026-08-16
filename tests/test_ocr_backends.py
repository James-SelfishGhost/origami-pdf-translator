import builtins
import hashlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from origami_pdf.ocr import (
    PADDLE_INSTALL_GUIDANCE,
    YOMITOKU_INSTALL_GUIDANCE,
    PaddleOCRBackend,
    UnavailableBackendError,
    YomiTokuBackend,
)

DOCUMENT_ID = hashlib.sha256(b"source.pdf").hexdigest()


def _block_optional_imports(monkeypatch: pytest.MonkeyPatch, names: set[str]) -> None:
    original_import = builtins.__import__

    def blocked(name: str, *args: object, **kwargs: object) -> object:
        if name.split(".", 1)[0] in names:
            raise ModuleNotFoundError(name=name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)


def test_yomitoku_unavailable_error_has_exact_install_guidance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10)).save(image)
    _block_optional_imports(monkeypatch, {"cv2", "yomitoku"})

    with pytest.raises(UnavailableBackendError) as caught:
        YomiTokuBackend().recognize(image, 0, document_id=DOCUMENT_ID)
    assert str(caught.value) == (
        "YomiToku backend is unavailable. Install it with: " + YOMITOKU_INSTALL_GUIDANCE
    )


def test_paddle_unavailable_error_has_exact_install_guidance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (10, 10)).save(image)
    _block_optional_imports(monkeypatch, {"paddleocr"})

    with pytest.raises(UnavailableBackendError) as caught:
        PaddleOCRBackend().recognize(image, 0, document_id=DOCUMENT_ID)
    assert str(caught.value) == (
        "PaddleOCR PP-StructureV3 backend is unavailable. Install it with: "
        + PADDLE_INSTALL_GUIDANCE
    )


def test_yomitoku_top_level_and_figure_paragraphs_are_complete_and_deduplicated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)

    cv2 = ModuleType("cv2")
    cv2.imread = lambda path: object()  # type: ignore[attr-defined]
    yomitoku = ModuleType("yomitoku")

    class Analyzer:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["device"] == "cpu"

        def __call__(self, pixels: object) -> tuple[object, None, None]:
            assert pixels is not None
            results = SimpleNamespace(
                paragraphs=[
                    SimpleNamespace(
                        box=[100, 10, 180, 90],
                        contents="縦書き",
                        direction="vertical",
                        order=2,
                        role="caption",
                    ),
                    SimpleNamespace(
                        box=[10, 10, 80, 30],
                        contents="first",
                        direction="horizontal",
                        order=0,
                        role=None,
                    ),
                ],
                figures=[
                    SimpleNamespace(
                        order=1,
                        paragraphs=[
                            SimpleNamespace(
                                box=[10, 10, 80, 30],
                                contents="first",
                                direction="horizontal",
                                order=0,
                                role=None,
                            ),
                            SimpleNamespace(
                                box=[10, 40, 80, 60],
                                contents="figure label",
                                direction="horizontal",
                                order=1,
                                role="caption",
                            ),
                        ],
                    )
                ],
            )
            return results, None, None

    yomitoku.DocumentAnalyzer = Analyzer  # type: ignore[attr-defined]
    yomitoku.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "yomitoku", yomitoku)

    page = YomiTokuBackend().recognize(image, 0, document_id=DOCUMENT_ID)
    assert [region.text for region in page.regions] == [
        "first",
        "figure label",
        "縦書き",
    ]
    assert page.regions[2].orientation == "vertical"
    assert page.regions[2].polygon == (
        (0.5, 0.1),
        (0.9, 0.1),
        (0.9, 0.9),
        (0.5, 0.9),
    )
    assert [region.reading_order for region in page.regions] == [0, 1, 2]
    assert page.document_id == DOCUMENT_ID
    assert page.source_image_sha256 == hashlib.sha256(image.read_bytes()).hexdigest()


def test_paddle_merges_parsing_blocks_with_unmatched_ocr_labels(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)
    paddleocr = ModuleType("paddleocr")

    class Prediction:
        json = {
            "res": {
                "parsing_res_list": [
                    {
                        "block_bbox": [100, 20, 180, 60],
                        "block_label": "Text",
                        "block_content": "second",
                        "block_order": 2,
                    },
                    {
                        "block_bbox": [10, 10, 80, 30],
                        "block_label": "Document Title",
                        "block_content": "first",
                        "block_order": 1,
                    },
                ],
                "overall_ocr_res": {
                    "rec_polys": [
                        [[10, 10], [80, 10], [80, 30], [10, 30]],
                        [[10, 70], [90, 70], [90, 90], [10, 90]],
                    ],
                    "rec_texts": ["first", "OCR-only label"],
                    "rec_scores": [0.99, 0.95],
                    "textline_orientation_angles": [0, 0],
                },
            }
        }

    class Pipeline:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["device"] == "cpu"

        def predict(self, *, input: str) -> list[Prediction]:
            assert input == str(image)
            return [Prediction()]

    paddleocr.PPStructureV3 = Pipeline  # type: ignore[attr-defined]
    paddleocr.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)

    page = PaddleOCRBackend().recognize(image, 0, document_id=DOCUMENT_ID)
    assert [region.text for region in page.regions] == [
        "first",
        "second",
        "OCR-only label",
    ]
    assert page.regions[0].kind == "document_title"
    assert [region.reading_order for region in page.regions] == [0, 1, 2]
    assert page.document_id == DOCUMENT_ID
    assert page.source_image_sha256 == hashlib.sha256(image.read_bytes()).hexdigest()


def test_paddle_public_ocr_polygons_and_vertical_order_are_normalized(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (100, 200)).save(image)
    paddleocr = ModuleType("paddleocr")

    class Prediction:
        json = {
            "res": {
                "overall_ocr_res": {
                    "rec_polys": [
                        [[10, 20], [20, 20], [20, 100], [10, 100]],
                        [[70, 20], [80, 20], [80, 100], [70, 100]],
                    ],
                    "rec_texts": ["left", "right"],
                    "rec_scores": [0.8, 0.9],
                    "textline_orientation_angles": [90, 90],
                }
            }
        }

    class Pipeline:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["device"] == "cpu"

        def predict(self, *, input: str) -> list[Prediction]:
            assert input == str(image)
            return [Prediction()]

    paddleocr.PPStructureV3 = Pipeline  # type: ignore[attr-defined]
    paddleocr.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)

    page = PaddleOCRBackend().recognize(image, 0, document_id=DOCUMENT_ID)
    assert [region.text for region in page.regions] == ["right", "left"]
    assert all(region.orientation == "vertical" for region in page.regions)
    assert page.regions[0].polygon == (
        (0.7, 0.1),
        (0.8, 0.1),
        (0.8, 0.5),
        (0.7, 0.5),
    )
    assert page.regions[0].confidence == 0.9
