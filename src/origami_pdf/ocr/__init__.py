from .artifacts import read_ocr_page, read_ocr_pages, write_ocr_page, write_ocr_pages
from .base import (
    IncompatibleBackendError,
    OCRBackend,
    OCRBackendError,
    UnavailableBackendError,
)
from .fixture import FixtureOCRBackend
from .models import (
    BackendMetadata,
    ModelWeight,
    ModelWeightFile,
    OCRPage,
    OCRRegion,
    Orientation,
    Point,
    Polygon,
    canonicalize_polygon,
    normalize_box,
    normalize_polygon,
)
from .paddle import PADDLE_INSTALL_GUIDANCE, PaddleOCRBackend
from .visualization import backend_color, render_page_comparison
from .workflow import (
    BenchmarkArtifacts,
    BenchmarkDisagreements,
    Disagreement,
    RegionSnapshot,
    benchmark_config_id,
    benchmark_directory,
    find_disagreements,
    load_truth_pages,
    run_ocr_benchmark,
)
from .yomitoku import YOMITOKU_INSTALL_GUIDANCE, YomiTokuBackend

__all__ = [
    "PADDLE_INSTALL_GUIDANCE",
    "YOMITOKU_INSTALL_GUIDANCE",
    "BackendMetadata",
    "BenchmarkArtifacts",
    "BenchmarkDisagreements",
    "Disagreement",
    "FixtureOCRBackend",
    "IncompatibleBackendError",
    "ModelWeight",
    "ModelWeightFile",
    "OCRBackend",
    "OCRBackendError",
    "OCRPage",
    "OCRRegion",
    "Orientation",
    "PaddleOCRBackend",
    "Point",
    "Polygon",
    "RegionSnapshot",
    "UnavailableBackendError",
    "YomiTokuBackend",
    "backend_color",
    "benchmark_config_id",
    "benchmark_directory",
    "canonicalize_polygon",
    "find_disagreements",
    "load_truth_pages",
    "normalize_box",
    "normalize_polygon",
    "read_ocr_page",
    "read_ocr_pages",
    "render_page_comparison",
    "run_ocr_benchmark",
    "write_ocr_page",
    "write_ocr_pages",
]
