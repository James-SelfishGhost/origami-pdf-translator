import hashlib
import json
import re
from pathlib import Path

import pytest
from PIL import Image

from origami_pdf.manifest import PageArtifact
from origami_pdf.ocr import (
    BackendMetadata,
    BenchmarkDisagreements,
    FixtureOCRBackend,
    OCRPage,
    OCRRegion,
    benchmark_config_id,
    benchmark_directory,
    find_disagreements,
    load_truth_pages,
    read_ocr_page,
    render_page_comparison,
    run_ocr_benchmark,
    write_ocr_page,
)
from origami_pdf.ocr.visualization import _HEADER_HEIGHT, _PANEL_GAP

DOCUMENT_ID = hashlib.sha256(b"origami-doc").hexdigest()
TRUTH_METADATA = BackendMetadata(name="truth", version="1", device="none")
PAGE_SIZE = (64, 48)
POLYGON_ONE = ((0.1, 0.1), (0.5, 0.1), (0.5, 0.3), (0.1, 0.3))
POLYGON_TWO = ((0.1, 0.5), (0.5, 0.5), (0.5, 0.7), (0.1, 0.7))
POLYGON_EXTRA = ((0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9))


def _write_page_image(
    run_dir: Path, page_index: int, color: tuple[int, int, int]
) -> PageArtifact:
    relative = f"pages/p{page_index + 1:04d}/source-300dpi.png"
    path = run_dir / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", PAGE_SIZE, color).save(path, format="PNG")
    data = path.read_bytes()
    return PageArtifact(
        page_index=page_index,
        width_px=PAGE_SIZE[0],
        height_px=PAGE_SIZE[1],
        source_image=relative,
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _region(
    page_index: int,
    region_id: str,
    polygon: tuple[tuple[float, float], ...],
    text: str,
    order: int,
) -> OCRRegion:
    return OCRRegion(
        region_id=region_id,
        page_index=page_index,
        polygon=polygon,
        text=text,
        reading_order=order,
        backend=TRUTH_METADATA,
    )


def _page(artifact: PageArtifact, regions: tuple[OCRRegion, ...]) -> OCRPage:
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=artifact.sha256,
        page_index=artifact.page_index,
        width_px=artifact.width_px,
        height_px=artifact.height_px,
        regions=regions,
        backend=TRUTH_METADATA,
    )


@pytest.fixture
def rendered_pages(tmp_path: Path) -> tuple[Path, tuple[PageArtifact, ...]]:
    run_dir = tmp_path / "runs" / DOCUMENT_ID
    artifacts = (
        _write_page_image(run_dir, 0, (250, 250, 245)),
        _write_page_image(run_dir, 1, (240, 245, 250)),
    )
    return run_dir, artifacts


def _alpha_pages(artifacts: tuple[PageArtifact, ...]) -> tuple[OCRPage, ...]:
    return (
        _page(
            artifacts[0],
            (
                _region(0, "a-r1", POLYGON_ONE, "折り紙", 0),
                _region(0, "a-r2", POLYGON_TWO, "山折り", 1),
            ),
        ),
        _page(artifacts[1], (_region(1, "a-r3", POLYGON_ONE, "hello", 0),)),
    )


def _beta_pages(artifacts: tuple[PageArtifact, ...]) -> tuple[OCRPage, ...]:
    return (
        _page(
            artifacts[0],
            (
                _region(0, "b-r1", POLYGON_ONE, "折り 紙", 0),
                _region(0, "b-r2", POLYGON_TWO, "谷折り", 1),
                _region(0, "b-r3", POLYGON_EXTRA, "余分", 2),
            ),
        ),
        _page(artifacts[1], ()),
    )


class _CountingBackend:
    def __init__(self, inner: FixtureOCRBackend) -> None:
        self.inner = inner
        self.calls: list[int] = []

    @property
    def metadata(self) -> BackendMetadata:
        return self.inner.metadata

    def recognize(self, image: Path, page_index: int, *, document_id: str) -> OCRPage:
        self.calls.append(page_index)
        return self.inner.recognize(image, page_index, document_id=document_id)


def test_benchmark_persists_contained_artifacts_at_stable_paths(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    run_dir, artifacts = rendered_pages
    backends = {
        "alpha": FixtureOCRBackend(_alpha_pages(artifacts)),
        "beta": FixtureOCRBackend(_beta_pages(artifacts)),
    }

    result = run_ocr_benchmark(
        backends,
        artifacts,
        run_dir=run_dir,
        document_id=DOCUMENT_ID,
        dpi=300,
        backend_details={"alpha": {"config_tier": "lite"}},
        constructor_seconds={"alpha": 0.25, "beta": 0.5},
        rss_probe=lambda: 123.5,
    )

    assert re.fullmatch(r"[0-9a-f]{16}", result.config_id)
    assert result.benchmark_dir == benchmark_directory(run_dir, 300, result.config_id)
    assert result.benchmark_dir == (
        run_dir / "benchmarks" / "ocr" / "300dpi" / result.config_id
    )
    contained = [
        result.report_json_path,
        result.report_summary_path,
        result.disagreements_path,
        *result.overlay_paths,
        *(path for paths in result.raw_page_paths.values() for path in paths),
    ]
    for path in contained:
        assert path.is_file()
        assert path.is_relative_to(result.benchmark_dir)

    assert result.report_json_path == result.benchmark_dir / "report.json"
    assert result.report_summary_path == result.benchmark_dir / "report.txt"
    assert result.disagreements_path == result.benchmark_dir / "disagreements.json"
    assert result.overlay_paths == (
        result.benchmark_dir / "overlays" / "p0001.png",
        result.benchmark_dir / "overlays" / "p0002.png",
    )
    assert result.raw_page_paths == {
        "alpha": (
            result.benchmark_dir / "raw" / "alpha" / "p0001.json",
            result.benchmark_dir / "raw" / "alpha" / "p0002.json",
        ),
        "beta": (
            result.benchmark_dir / "raw" / "beta" / "p0001.json",
            result.benchmark_dir / "raw" / "beta" / "p0002.json",
        ),
    }

    persisted = read_ocr_page(result.raw_page_paths["alpha"][0])
    produced = backends["alpha"].recognize(
        run_dir / artifacts[0].source_image, 0, document_id=DOCUMENT_ID
    )
    assert persisted == produced

    report = json.loads(result.report_json_path.read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    assert [entry["backend"] for entry in report["results"]] == ["alpha", "beta"]
    by_backend = {entry["backend"]: entry for entry in report["results"]}
    alpha_details = by_backend["alpha"]["metadata"]["details"]
    assert alpha_details["config_tier"] == "lite"
    assert alpha_details["constructor_seconds"] == 0.25
    assert by_backend["beta"]["metadata"]["details"]["constructor_seconds"] == 0.5
    for entry in report["results"]:
        assert entry["metadata"]["details"]["runtime_scope"] == (
            "lazy-load-plus-selected-pages"
        )
    for entry in report["results"]:
        assert entry["peak_rss_mib"] == 123.5
        assert entry["character_error_rate"] is None
        assert entry["region_recall"] is None
        assert entry["false_region_rate"] is None
        assert entry["reading_order_accuracy"] is None
        assert entry["mean_polygon_iou"] is None
    assert "No automatic winner" in result.report_summary_path.read_text(
        encoding="utf-8"
    )

    stored = BenchmarkDisagreements.model_validate_json(
        result.disagreements_path.read_text(encoding="utf-8")
    )
    assert stored == result.disagreements
    assert stored.backend_metadata["alpha"].details["config_tier"] == "lite"


def test_benchmark_config_id_is_deterministic_and_collision_free(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    _, artifacts = rendered_pages
    metadata = {
        "alpha": BackendMetadata(name="alpha", version="1", device="cpu"),
        "beta": BackendMetadata(name="beta", version="1", device="cpu"),
    }
    base = {
        "document_id": DOCUMENT_ID,
        "dpi": 300,
        "artifacts": artifacts,
        "backends": metadata,
        "backend_details": {"alpha": {"config_tier": "lite"}},
        "truth": None,
    }

    baseline = benchmark_config_id(**base)
    assert re.fullmatch(r"[0-9a-f]{16}", baseline)
    assert benchmark_config_id(**base) == baseline

    variants = [
        {**base, "artifacts": artifacts[:1]},
        {**base, "dpi": 72},
        {**base, "backends": dict(reversed(metadata.items()))},
        {**base, "backend_details": {"alpha": {"config_tier": "full"}}},
        {**base, "truth": _alpha_pages(artifacts)},
        {**base, "iou_threshold": 0.75},
    ]
    identifiers = [benchmark_config_id(**variant) for variant in variants]
    assert baseline not in identifiers
    assert len(set(identifiers)) == len(identifiers)


def test_benchmark_runs_each_backend_exactly_once_per_page(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    run_dir, artifacts = rendered_pages
    alpha = _CountingBackend(FixtureOCRBackend(_alpha_pages(artifacts)))
    beta = _CountingBackend(FixtureOCRBackend(_beta_pages(artifacts)))

    run_ocr_benchmark(
        {"alpha": alpha, "beta": beta},
        artifacts,
        run_dir=run_dir,
        document_id=DOCUMENT_ID,
        dpi=300,
    )

    assert alpha.calls == [0, 1]
    assert beta.calls == [0, 1]


def test_benchmark_requires_two_backends_pages_and_safe_labels(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    run_dir, artifacts = rendered_pages
    alpha = FixtureOCRBackend(_alpha_pages(artifacts))
    beta = FixtureOCRBackend(_beta_pages(artifacts))

    with pytest.raises(ValueError, match="at least two distinct backends"):
        run_ocr_benchmark(
            {"alpha": alpha},
            artifacts,
            run_dir=run_dir,
            document_id=DOCUMENT_ID,
            dpi=300,
        )
    with pytest.raises(ValueError, match="at least one rendered page"):
        run_ocr_benchmark(
            {"alpha": alpha, "beta": beta},
            (),
            run_dir=run_dir,
            document_id=DOCUMENT_ID,
            dpi=300,
        )
    with pytest.raises(ValueError, match="not filesystem-safe"):
        run_ocr_benchmark(
            {"alpha": alpha, "../beta": beta},
            artifacts,
            run_dir=run_dir,
            document_id=DOCUMENT_ID,
            dpi=300,
        )


def test_overlays_are_deterministic_and_keep_original_pixels(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    run_dir, artifacts = rendered_pages
    image_path = run_dir / artifacts[0].source_image
    pages = {
        "alpha": _alpha_pages(artifacts)[0],
        "beta": _beta_pages(artifacts)[0],
    }
    first_path = run_dir / "overlay-a.png"
    second_path = run_dir / "overlay-b.png"

    render_page_comparison(image_path, pages, first_path)
    render_page_comparison(image_path, pages, second_path)

    assert first_path.read_bytes() == second_path.read_bytes()
    width, height = PAGE_SIZE
    with Image.open(first_path) as overlay, Image.open(image_path) as original:
        assert overlay.size == (
            width * 3 + _PANEL_GAP * 2,
            _HEADER_HEIGHT + height,
        )
        original_panel = overlay.crop(
            (0, _HEADER_HEIGHT, width, _HEADER_HEIGHT + height)
        )
        assert original_panel.tobytes() == original.convert("RGB").tobytes()
        alpha_left = width + _PANEL_GAP
        alpha_panel = overlay.crop(
            (alpha_left, _HEADER_HEIGHT, alpha_left + width, _HEADER_HEIGHT + height)
        )
        assert alpha_panel.tobytes() != original_panel.tobytes()


def test_find_disagreements_reports_backend_only_and_differing_texts(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]],
) -> None:
    _, artifacts = rendered_pages

    disagreements = find_disagreements(
        {"alpha": _alpha_pages(artifacts), "beta": _beta_pages(artifacts)},
        document_id=DOCUMENT_ID,
    )

    assert disagreements.backends == ("alpha", "beta")
    assert disagreements.page_indexes == (0, 1)
    assert set(disagreements.backend_metadata) == {"alpha", "beta"}
    assert [
        (entry.page_index, entry.kind, entry.backend, entry.region.region_id)
        for entry in disagreements.disagreements
    ] == [
        (0, "differing_text", "alpha", "a-r2"),
        (0, "backend_only", "beta", "b-r3"),
        (1, "backend_only", "alpha", "a-r3"),
    ]
    differing = disagreements.disagreements[0]
    assert differing.other_backend == "beta"
    assert differing.other_region is not None
    assert differing.other_region.region_id == "b-r2"
    assert differing.region.text == "山折り"
    assert differing.other_region.text == "谷折り"
    assert differing.iou > 0.9
    assert all(
        entry.other_region is None and entry.iou == 0.0
        for entry in disagreements.disagreements[1:]
    )


def test_load_truth_pages_refuses_every_mismatch(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]], tmp_path: Path
) -> None:
    _run_dir, artifacts = rendered_pages
    truth_pages = _alpha_pages(artifacts)
    truth_dir = tmp_path / "truth"
    for page in truth_pages:
        write_ocr_page(truth_dir / f"p{page.page_index + 1:04d}.json", page)

    assert (
        load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID) == truth_pages
    )

    with pytest.raises(ValueError, match="truth directory does not exist"):
        load_truth_pages(tmp_path / "absent", artifacts, document_id=DOCUMENT_ID)

    with pytest.raises(ValueError, match="document_id mismatch"):
        load_truth_pages(truth_dir, artifacts, document_id="b" * 64)

    (truth_dir / "p0002.json").unlink()
    with pytest.raises(ValueError, match="missing truth page artifact"):
        load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID)
    write_ocr_page(truth_dir / "p0002.json", truth_pages[1])

    wrong_hash = truth_pages[0].model_copy(update={"source_image_sha256": "c" * 64})
    write_ocr_page(truth_dir / "p0001.json", wrong_hash)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID)

    wrong_dims = truth_pages[0].model_copy(update={"width_px": 999, "height_px": 999})
    write_ocr_page(truth_dir / "p0001.json", wrong_dims)
    with pytest.raises(ValueError, match="dimensions mismatch"):
        load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID)

    write_ocr_page(truth_dir / "p0001.json", truth_pages[1])
    write_ocr_page(truth_dir / "p0002.json", truth_pages[0])
    with pytest.raises(ValueError, match="page_index mismatch"):
        load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID)


def test_benchmark_scores_against_validated_truth(
    rendered_pages: tuple[Path, tuple[PageArtifact, ...]], tmp_path: Path
) -> None:
    run_dir, artifacts = rendered_pages
    truth_pages = _alpha_pages(artifacts)
    truth_dir = tmp_path / "truth"
    for page in truth_pages:
        write_ocr_page(truth_dir / f"p{page.page_index + 1:04d}.json", page)
    truth = load_truth_pages(truth_dir, artifacts, document_id=DOCUMENT_ID)

    result = run_ocr_benchmark(
        {
            "alpha": FixtureOCRBackend(truth_pages),
            "beta": FixtureOCRBackend(_beta_pages(artifacts)),
        },
        artifacts,
        run_dir=run_dir,
        document_id=DOCUMENT_ID,
        dpi=300,
        truth=truth,
    )

    by_backend = {entry.backend: entry for entry in result.report.results}
    assert by_backend["alpha"].character_error_rate == 0.0
    assert by_backend["beta"].character_error_rate is not None
    assert by_backend["beta"].character_error_rate > 0.0
    for entry in by_backend.values():
        assert entry.region_recall is not None
        assert entry.false_region_rate is not None
        assert entry.reading_order_accuracy is not None
        assert entry.mean_polygon_iou is not None
