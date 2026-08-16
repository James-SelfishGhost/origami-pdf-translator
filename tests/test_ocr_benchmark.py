import hashlib
import json
from pathlib import Path

import pytest

from origami_pdf.ocr import BackendMetadata, FixtureOCRBackend, OCRPage, OCRRegion
from origami_pdf.ocr.benchmark import (
    benchmark_backends,
    character_error_rate,
    region_recall,
    write_benchmark_results,
)

METADATA = BackendMetadata(name="truth", version="1", device="none")
DOCUMENT_ID = hashlib.sha256(b"source.pdf").hexdigest()
SOURCE_IMAGE = b"rendered page"
SOURCE_IMAGE_SHA256 = hashlib.sha256(SOURCE_IMAGE).hexdigest()


def make_page(
    text: str | None = "abc",
    *,
    page_index: int = 0,
    polygon: tuple[tuple[float, float], ...] = (
        (0.1, 0.1),
        (0.4, 0.1),
        (0.4, 0.3),
        (0.1, 0.3),
    ),
) -> OCRPage:
    regions = (
        (
            OCRRegion(
                region_id="r0",
                page_index=page_index,
                polygon=polygon,
                text=text,
                confidence=1.0,
                orientation="horizontal",
                reading_order=0,
                kind="text",
                backend=METADATA,
            ),
        )
        if text is not None
        else ()
    )
    return OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=SOURCE_IMAGE_SHA256,
        page_index=page_index,
        width_px=100,
        height_px=100,
        regions=regions,
        backend=METADATA,
    )


def test_character_error_rate_handles_unicode_and_empty_inputs() -> None:
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "extra") == 1.0
    assert character_error_rate("abc", "") == 1.0
    assert character_error_rate("折り紙", "折る紙") == pytest.approx(1 / 3)
    assert character_error_rate("a", "abc") == 2.0


def test_region_recall_handles_empty_and_missing_predictions() -> None:
    empty = make_page(None)
    truth = make_page()
    overlap = make_page(
        "prediction",
        polygon=((0.2, 0.1), (0.5, 0.1), (0.5, 0.3), (0.2, 0.3)),
    )

    assert region_recall((empty,), (empty,)) == 1.0
    assert region_recall((empty,), (truth,)) == 1.0
    assert region_recall((truth,), (empty,)) == 0.0
    assert region_recall((truth,), (overlap,), iou_threshold=0.51) == 0.0
    assert region_recall((truth,), (overlap,), iou_threshold=0.5) == 1.0


def test_benchmark_emits_all_metrics_and_both_output_formats(tmp_path: Path) -> None:
    truth = make_page("abc")
    exact = FixtureOCRBackend((truth,))
    changed = FixtureOCRBackend((make_page("axc"),))
    image = tmp_path / "page.png"
    image.write_bytes(SOURCE_IMAGE)
    ticks = iter((10.0, 10.25, 20.0, 20.5))

    report = benchmark_backends(
        {"exact": exact, "changed": changed},
        (image,),
        document_id=DOCUMENT_ID,
        truth=(truth,),
        clock=lambda: next(ticks),
    )
    assert [result.backend for result in report.results] == ["exact", "changed"]
    assert report.results[0].runtime_seconds == 0.25
    assert report.results[0].region_count == 1
    assert report.results[0].character_error_rate == 0.0
    assert report.results[0].region_recall == 1.0
    assert report.results[1].character_error_rate == pytest.approx(1 / 3)

    json_path = tmp_path / "results" / "benchmark.json"
    summary_path = tmp_path / "results" / "benchmark.txt"
    write_benchmark_results(report, json_path=json_path, summary_path=summary_path)
    machine = json.loads(json_path.read_text(encoding="utf-8"))
    assert [item["backend"] for item in machine["results"]] == ["exact", "changed"]
    summary = summary_path.read_text(encoding="utf-8")
    assert "exact | 0.2500 | 1 | 0.0000 | 1.0000" in summary
    assert "No automatic winner is selected" in summary


def test_benchmark_preserves_noncontiguous_document_page_indexes(
    tmp_path: Path,
) -> None:
    truth = make_page("page nine", page_index=8)
    backend = FixtureOCRBackend((truth,))
    image = tmp_path / "p0009.png"
    image.write_bytes(SOURCE_IMAGE)
    ticks = iter((1.0, 1.1))

    report = benchmark_backends(
        {"fixture": backend},
        (image,),
        document_id=DOCUMENT_ID,
        truth=(truth,),
        page_indexes=(8,),
        clock=lambda: next(ticks),
    )

    assert report.page_count == 1
    assert report.results[0].character_error_rate == 0.0


def test_benchmark_scores_empty_truth_and_predictions(tmp_path: Path) -> None:
    empty = make_page(None)
    backend = FixtureOCRBackend((empty,))
    image = tmp_path / "empty.png"
    image.write_bytes(SOURCE_IMAGE)
    ticks = iter((1.0, 1.0))

    result = benchmark_backends(
        {"empty": backend},
        (image,),
        document_id=DOCUMENT_ID,
        truth=(empty,),
        clock=lambda: next(ticks),
    ).results[0]
    assert result.region_count == 0
    assert result.character_error_rate == 0.0
    assert result.region_recall == 1.0
