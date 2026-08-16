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
    IncompatibleBackendError,
    PaddleOCRBackend,
    UnavailableBackendError,
    YomiTokuBackend,
)
from origami_pdf.ocr.weights import huggingface_weight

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
                    {
                        "block_bbox": [0, 0, 200, 100],
                        "block_label": "Image",
                        "block_content": "OCR-only label",
                        "block_order": 3,
                    },
                ],
                "overall_ocr_res": {
                    "rec_polys": [
                        [[10, 10], [80, 10], [80, 30], [10, 30]],
                        [[10, 70], [90, 70], [90, 90], [10, 90]],
                        [[100, 70], [120, 70], [120, 90], [100, 90]],
                    ],
                    "rec_texts": ["first", "OCR-only label", "  "],
                    "rec_scores": [0.99, 0.95, 0.5],
                    "textline_orientation_angles": [0, 0, 0],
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


def test_paddle_public_ocr_polygons_have_unknown_text_direction(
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
                    "textline_orientation_angles": [1, 1],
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
    assert [region.text for region in page.regions] == ["left", "right"]
    assert all(region.orientation == "unknown" for region in page.regions)
    assert page.regions[0].polygon == (
        (0.1, 0.1),
        (0.2, 0.1),
        (0.2, 0.5),
        (0.1, 0.5),
    )
    assert page.regions[0].confidence == 0.8


def _fake_hf_snapshot(cache: Path, repo_id: str, content: bytes) -> tuple[str, str]:
    """Build a minimal HF hub cache entry; returns (revision, sha256)."""

    revision = "cafe" * 10
    digest = hashlib.sha256(content).hexdigest()
    repo_dir = cache / f"models--{repo_id.replace('/', '--')}"
    (repo_dir / "blobs").mkdir(parents=True)
    (repo_dir / "blobs" / digest).write_bytes(content)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(revision, encoding="utf-8")
    snapshot = repo_dir / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "model.safetensors").symlink_to(repo_dir / "blobs" / digest)
    return revision, digest

def test_huggingface_weight_rejects_cache_escape_and_hashes_actual_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = tmp_path / "hf-cache"
    revision, named_digest = _fake_hf_snapshot(cache, "acme/safe", b"weights")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))
    repo_dir = cache / "models--acme--safe"
    blob = repo_dir / "blobs" / named_digest
    blob.write_bytes(b"tampered")

    observed = huggingface_weight("acme/safe", name="safe", license=None)
    assert observed is not None
    assert observed.revision == revision
    assert observed.files[0].sha256 == hashlib.sha256(b"tampered").hexdigest()
    assert observed.files[0].sha256 != named_digest

    external = tmp_path / "external.bin"
    external.write_bytes(b"private")
    (repo_dir / "snapshots" / revision / "model.safetensors").unlink()
    (repo_dir / "snapshots" / revision / "model.safetensors").symlink_to(external)
    with pytest.raises(RuntimeError, match="escapes its allowed root"):
        huggingface_weight("acme/safe", name="unsafe", license=None)


def test_huggingface_weight_rejects_symlinked_ref(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache = tmp_path / "hf-cache"
    repo_dir = cache / "models--acme--linked"
    (repo_dir / "refs").mkdir(parents=True)
    external_ref = tmp_path / "revision"
    external_ref.write_text("cafe" * 10, encoding="utf-8")
    (repo_dir / "refs" / "main").symlink_to(external_ref)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))

    assert huggingface_weight("acme/linked", name="linked", license=None) is None



@pytest.mark.parametrize("variable", ["HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"])
def test_huggingface_weight_honors_standard_cache_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, variable: str
) -> None:
    for name in (
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HF_HOME",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.delenv(name, raising=False)
    configured = tmp_path / variable.lower()
    monkeypatch.setenv(variable, str(configured))
    cache = (
        configured / "huggingface" / "hub"
        if variable == "XDG_CACHE_HOME"
        else configured
    )
    _fake_hf_snapshot(cache, "acme/env", b"weights")

    assert huggingface_weight("acme/env", name="env", license=None) is not None


def test_yomitoku_records_weight_provenance_and_explicit_misses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)
    cache = tmp_path / "hf-cache"
    revision, digest = _fake_hf_snapshot(cache, "acme/det", b"weights")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache))

    cv2 = ModuleType("cv2")
    cv2.imread = lambda path: object()  # type: ignore[attr-defined]
    yomitoku = ModuleType("yomitoku")
    configs = {
        "text_recognizer": {
            "model_name": "tiny",
            "dynamic_width": True,
            "batch_bucketing": False,
        }
    }

    class Analyzer:
        def __init__(self, **kwargs: object) -> None:
            assert kwargs["configs"] == configs
            self.text_detector = SimpleNamespace(
                _cfg=SimpleNamespace(hf_hub_repo="acme/det")
            )
            self.layout = SimpleNamespace(
                layout_parser=SimpleNamespace(
                    _cfg=SimpleNamespace(hf_hub_repo="acme/missing")
                )
            )

        def __call__(self, pixels: object) -> tuple[object, None, None]:
            results = SimpleNamespace(
                paragraphs=[
                    SimpleNamespace(
                        box=[10, 10, 80, 30],
                        contents="first",
                        direction="horizontal",
                        order=0,
                        role=None,
                    )
                ],
                figures=[],
                tables=[],
            )
            return results, None, None

    yomitoku.DocumentAnalyzer = Analyzer  # type: ignore[attr-defined]
    yomitoku.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "yomitoku", yomitoku)

    backend = YomiTokuBackend(configs=configs)
    backend.recognize(image, 0, document_id=DOCUMENT_ID)

    assert len(backend.metadata.weights) == 1
    weight = backend.metadata.weights[0]
    assert weight.name == "text_detector"
    assert weight.repo_id == "acme/det"
    assert weight.revision == revision
    assert weight.source == "huggingface"
    assert weight.license == "CC-BY-NC-SA-4.0"
    # The digest is recomputed from bytes, even for content-addressed blob names.
    assert len(weight.files) == 1
    assert weight.files[0].relpath == "model.safetensors"
    assert weight.files[0].size_bytes == 7
    assert weight.files[0].sha256 == digest
    assert str(Path.home()) not in weight.cache_path
    # The uncached repo is an explicit miss, never fabricated provenance.
    assert backend.metadata.details["weights_missing"] == "acme/missing"
    assert backend.metadata.details["config.text_recognizer.model_name"] == "tiny"
    assert backend.metadata.details["config.text_recognizer.dynamic_width"] is True
    assert backend.metadata.details["config.text_recognizer.batch_bucketing"] is False

def test_yomitoku_does_not_cache_analyzer_when_provenance_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (20, 20)).save(image)
    cv2 = ModuleType("cv2")
    cv2.imread = lambda path: object()  # type: ignore[attr-defined]
    yomitoku = ModuleType("yomitoku")
    constructions = 0

    class Analyzer:
        def __init__(self, **kwargs: object) -> None:
            nonlocal constructions
            constructions += 1

    yomitoku.DocumentAnalyzer = Analyzer  # type: ignore[attr-defined]
    yomitoku.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "yomitoku", yomitoku)
    backend = YomiTokuBackend()

    def fail_provenance(
        analyzer: object,
    ) -> tuple[dict[str, object], tuple[object, ...]]:
        raise RuntimeError("unsafe model cache")

    monkeypatch.setattr(backend, "_collect_weights", fail_provenance)
    with pytest.raises(RuntimeError, match="unsafe model cache"):
        backend.recognize(image, 0, document_id=DOCUMENT_ID)
    with pytest.raises(RuntimeError, match="unsafe model cache"):
        backend.recognize(image, 0, document_id=DOCUMENT_ID)

    assert constructions == 2
    assert backend._analyzer is None



def test_yomitoku_table_cells_are_normalized_not_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)

    cv2 = ModuleType("cv2")
    cv2.imread = lambda path: object()  # type: ignore[attr-defined]
    yomitoku = ModuleType("yomitoku")

    class Analyzer:
        def __init__(self, **kwargs: object) -> None:
            pass

        def __call__(self, pixels: object) -> tuple[object, None, None]:
            results = SimpleNamespace(
                paragraphs=[
                    SimpleNamespace(
                        box=[10, 10, 80, 30],
                        contents="body",
                        direction="horizontal",
                        order=0,
                        role=None,
                    )
                ],
                figures=[],
                tables=[
                    SimpleNamespace(
                        order=1,
                        cells=[
                            SimpleNamespace(box=[100, 10, 180, 50], contents="セル"),
                            SimpleNamespace(box=[100, 50, 180, 90], contents=""),
                        ],
                    )
                ],
            )
            return results, None, None

    yomitoku.DocumentAnalyzer = Analyzer  # type: ignore[attr-defined]
    yomitoku.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "yomitoku", yomitoku)

    backend = YomiTokuBackend()
    page = backend.recognize(image, 0, document_id=DOCUMENT_ID)

    assert [(region.text, region.kind) for region in page.regions] == [
        ("body", "text"),
        ("セル", "table_cell"),
    ]
    # The documented cell schema has no direction field.
    assert page.regions[1].orientation == "unknown"
    # A fake analyzer exposes no model configs; that stays explicit.
    assert (
        backend.metadata.details["weights_unresolved"]
        == "analyzer exposes no hf_hub_repo model configs"
    )


def test_paddle_defaults_records_weights_and_resolved_recognition_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)
    cache = tmp_path / "pdx-cache"
    model_dir = cache / "official_models" / "Fake-Layout"
    model_dir.mkdir(parents=True)
    (model_dir / "README.md").write_text(
        "---\nlicense: apache-2.0\n---\n# Fake-Layout\n", encoding="utf-8"
    )
    (model_dir / "inference.pdiparams").write_bytes(b"params")
    monkeypatch.setenv("PADDLE_PDX_CACHE_HOME", str(cache))

    paddleocr = ModuleType("paddleocr")

    class Pipeline:
        def __init__(self, **kwargs: object) -> None:
            # OCR-only Japanese benchmark profile is the constructor default.
            assert kwargs["device"] == "cpu"
            assert kwargs["lang"] == "japan"
            assert kwargs["use_doc_orientation_classify"] is False
            assert kwargs["use_doc_unwarping"] is False
            assert kwargs["use_formula_recognition"] is False
            assert kwargs["use_table_recognition"] is False
            assert kwargs["use_chart_recognition"] is False
            assert kwargs["use_seal_recognition"] is False
            assert kwargs["use_region_detection"] is False
            assert kwargs["use_textline_orientation"] is False
            self._merged_paddlex_config = {
                "SubModules": {
                    "LayoutDetection": {
                        "model_name": "Fake-Layout",
                        "model_dir": None,
                    },
                    # Disabled branches are pruned, not reported as missing.
                    "ChartRecognition": {
                        "model_name": "Fake-Chart",
                        "model_dir": None,
                    },
                },
                "SubPipelines": {
                    "GeneralOCR": {
                        "SubModules": {
                            "TextRecognition": {
                                "model_name": "Fake-Rec",
                                "model_dir": None,
                            }
                        }
                    }
                },
                "use_chart_recognition": False,
            }

        def predict(self, *, input: str) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(
                    json={
                        "res": {
                            "parsing_res_list": [
                                {
                                    "block_bbox": [10, 10, 80, 30],
                                    "block_label": "Text",
                                    "block_content": "hello",
                                    "block_order": 1,
                                }
                            ]
                        }
                    }
                )
            ]

    paddleocr.PPStructureV3 = Pipeline  # type: ignore[attr-defined]
    paddleocr.__version__ = "test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)

    backend = PaddleOCRBackend()
    page = backend.recognize(image, 0, document_id=DOCUMENT_ID)

    # parsing_res_list blocks document no direction field.
    assert page.regions[0].orientation == "unknown"

    details = backend.metadata.details
    assert details["option.lang"] == "japan"
    assert details["option.use_table_recognition"] is False
    assert details["resolved.text_recognition_model"] == "Fake-Rec"
    # Configured-but-uncached models are explicit misses; disabled branches
    # (Fake-Chart) are neither weights nor misses.
    assert details["weights_missing"] == "Fake-Rec"

    assert len(backend.metadata.weights) == 1
    weight = backend.metadata.weights[0]
    assert weight.name == "Fake-Layout"
    assert weight.source == "paddlex-official-models"
    assert weight.license == "apache-2.0"
    assert str(Path.home()) not in weight.cache_path
    hashed = {file.relpath: file.sha256 for file in weight.files}
    assert hashed["inference.pdiparams"] == hashlib.sha256(b"params").hexdigest()


def test_paddle_maps_option_and_dependency_errors_without_swallowing_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    image = tmp_path / "page.png"
    Image.new("RGB", (200, 100)).save(image)
    paddleocr = ModuleType("paddleocr")
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)
    paddleocr.__version__ = "test"  # type: ignore[attr-defined]

    class RejectsOptions:
        def __init__(self, **kwargs: object) -> None:
            # The public constructor rejects unknown arguments with ValueError.
            raise ValueError("Unknown argument: bogus")

    paddleocr.PPStructureV3 = RejectsOptions  # type: ignore[attr-defined]
    with pytest.raises(IncompatibleBackendError, match="Unknown argument: bogus"):
        PaddleOCRBackend(bogus=1).recognize(image, 0, document_id=DOCUMENT_ID)

    class DependencyError(Exception):
        pass

    def missing_runtime(**kwargs: object) -> object:
        # paddleocr wraps a paddlex DependencyError in RuntimeError when the
        # PaddlePaddle runtime is not installed.
        try:
            raise DependencyError("paddlepaddle is not installed")
        except DependencyError as error:
            raise RuntimeError("A dependency error occurred") from error

    paddleocr.PPStructureV3 = missing_runtime  # type: ignore[attr-defined]
    with pytest.raises(UnavailableBackendError, match=PADDLE_INSTALL_GUIDANCE):
        PaddleOCRBackend().recognize(image, 0, document_id=DOCUMENT_ID)

    def real_failure(**kwargs: object) -> object:
        raise RuntimeError("inference blew up")

    paddleocr.PPStructureV3 = real_failure  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="inference blew up"):
        PaddleOCRBackend().recognize(image, 0, document_id=DOCUMENT_ID)
