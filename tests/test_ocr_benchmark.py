import hashlib
import json
from pathlib import Path

import pytest

import origami_pdf.ocr.benchmark as benchmark_module
from origami_pdf.ocr import BackendMetadata, FixtureOCRBackend, OCRPage, OCRRegion
from origami_pdf.ocr.benchmark import (
    BackendRun,
    benchmark_backends,
    canonicalize_text,
    character_error_rate,
    evaluate_backend_runs,
    evaluate_predictions,
    region_recall,
    write_benchmark_results,
)

METADATA = BackendMetadata(name="truth", version="1", device="none")
DOCUMENT_ID = hashlib.sha256(b"source.pdf").hexdigest()
SOURCE_IMAGE = b"rendered page"
SOURCE_IMAGE_SHA256 = hashlib.sha256(SOURCE_IMAGE).hexdigest()

LEFT_POLYGON = ((0.1, 0.1), (0.4, 0.1), (0.4, 0.3), (0.1, 0.3))
RIGHT_POLYGON = ((0.5, 0.5), (0.8, 0.5), (0.8, 0.7), (0.5, 0.7))


def make_page(
    text: str | None = "abc",
    *,
    page_index: int = 0,
    polygon: tuple[tuple[float, float], ...] = LEFT_POLYGON,
) -> OCRPage:
    entries = ((text, polygon),) if text is not None else ()
    return make_regions_page(entries, page_index=page_index)


def make_regions_page(
    entries: tuple[tuple[str, tuple[tuple[float, float], ...]], ...],
    *,
    page_index: int = 0,
    document_id: str = DOCUMENT_ID,
    source_image_sha256: str = SOURCE_IMAGE_SHA256,
    width_px: int = 100,
    height_px: int = 100,
) -> OCRPage:
    regions = tuple(
        OCRRegion(
            region_id=f"r{order}",
            page_index=page_index,
            polygon=polygon,
            text=text,
            confidence=1.0,
            orientation="horizontal",
            reading_order=order,
            kind="text",
            backend=METADATA,
        )
        for order, (text, polygon) in enumerate(entries)
    )
    return OCRPage(
        document_id=document_id,
        source_image_sha256=source_image_sha256,
        page_index=page_index,
        width_px=width_px,
        height_px=height_px,
        regions=regions,
        backend=METADATA,
    )


def test_character_error_rate_handles_unicode_and_empty_inputs() -> None:
    assert character_error_rate("", "") == 0.0
    assert character_error_rate("", "extra") == 1.0
    assert character_error_rate("abc", "") == 1.0
    assert character_error_rate("折り紙", "折る紙") == pytest.approx(1 / 3)
    assert character_error_rate("a", "abc") == 2.0


def test_canonicalize_text_normalizes_unicode_and_drops_whitespace() -> None:
    assert canonicalize_text("折り紙\u3000の 本\n") == "折り紙の本"
    assert canonicalize_text("か\u3099み") == canonicalize_text("がみ")
    assert canonicalize_text(" \t\n\u3000") == ""


def test_evaluator_cer_is_segmentation_neutral_across_split_regions() -> None:
    truth = make_regions_page((("折り紙の本", LEFT_POLYGON),))
    split = make_regions_page(
        (("折り紙 ", LEFT_POLYGON), ("の本\n", RIGHT_POLYGON)),
    )

    result = evaluate_predictions(
        "split", METADATA, (split,), runtime_seconds=0.0, truth=(truth,)
    )

    assert result.character_error_rate == 0.0
    assert result.region_count == 2


def test_evaluator_without_truth_leaves_metrics_unscored() -> None:
    result = evaluate_predictions(
        "raw", METADATA, (make_page(),), runtime_seconds=1.0
    )

    assert result.region_count == 1
    assert result.character_error_rate is None
    assert result.region_recall is None
    assert result.false_region_rate is None
    assert result.reading_order_accuracy is None
    assert result.mean_polygon_iou is None
    assert result.peak_rss_mib is None


def test_false_predictions_raise_false_region_rate() -> None:
    truth = make_regions_page((("abc", LEFT_POLYGON),))
    noisy = make_regions_page((("abc", LEFT_POLYGON), ("ghost", RIGHT_POLYGON)))

    result = evaluate_predictions(
        "noisy", METADATA, (noisy,), runtime_seconds=0.0, truth=(truth,)
    )

    assert result.region_recall == 1.0
    assert result.false_region_rate == pytest.approx(0.5)
    assert result.mean_polygon_iou == pytest.approx(1.0)
    assert result.reading_order_accuracy == 1.0


def test_swapped_reading_order_scores_zero_accuracy() -> None:
    truth = make_regions_page((("first", LEFT_POLYGON), ("second", RIGHT_POLYGON)))
    swapped = make_regions_page(
        (("second", RIGHT_POLYGON), ("first", LEFT_POLYGON)),
    )

    result = evaluate_predictions(
        "swapped", METADATA, (swapped,), runtime_seconds=0.0, truth=(truth,)
    )

    assert result.region_recall == 1.0
    assert result.false_region_rate == 0.0
    assert result.reading_order_accuracy == 0.0
    assert result.mean_polygon_iou == pytest.approx(1.0)


def test_missed_polygons_lower_mean_iou_honestly() -> None:
    truth = make_regions_page((("abc", LEFT_POLYGON), ("def", RIGHT_POLYGON)))
    partial = make_regions_page((("abc", LEFT_POLYGON),))

    result = evaluate_predictions(
        "partial", METADATA, (partial,), runtime_seconds=0.0, truth=(truth,)
    )

    assert result.region_recall == pytest.approx(0.5)
    assert result.false_region_rate == 0.0
    assert result.mean_polygon_iou == pytest.approx(0.5)
    assert result.reading_order_accuracy == 1.0

def test_mean_polygon_iou_clamps_floating_point_overshoot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        benchmark_module,
        "polygon_iou",
        lambda left, right: 1.00000001,
    )

    result = evaluate_predictions(
        "test",
        METADATA,
        (make_page(),),
        runtime_seconds=0.0,
        truth=(make_page(),),
    )

    assert result.mean_polygon_iou == 1.0



def test_evaluator_rejects_mismatched_identities() -> None:
    prediction = make_page()
    other_document = make_regions_page(
        (("abc", LEFT_POLYGON),),
        document_id=hashlib.sha256(b"other.pdf").hexdigest(),
    )
    other_image = make_regions_page(
        (("abc", LEFT_POLYGON),),
        source_image_sha256=hashlib.sha256(b"other image").hexdigest(),
    )
    other_size = make_regions_page((("abc", LEFT_POLYGON),), width_px=200)
    other_index = make_regions_page((("abc", LEFT_POLYGON),), page_index=1)

    with pytest.raises(ValueError, match="document_id"):
        evaluate_predictions(
            "b", METADATA, (prediction,), runtime_seconds=0.0, truth=(other_document,)
        )
    with pytest.raises(ValueError, match="source_image_sha256"):
        evaluate_predictions(
            "b", METADATA, (prediction,), runtime_seconds=0.0, truth=(other_image,)
        )
    with pytest.raises(ValueError, match="dimensions"):
        evaluate_predictions(
            "b", METADATA, (prediction,), runtime_seconds=0.0, truth=(other_size,)
        )
    with pytest.raises(ValueError, match="page indexes"):
        evaluate_predictions(
            "b", METADATA, (prediction,), runtime_seconds=0.0, truth=(other_index,)
        )
    with pytest.raises(ValueError, match="ascending order"):
        evaluate_predictions(
            "b",
            METADATA,
            (prediction, prediction),
            runtime_seconds=0.0,
        )


def test_evaluate_backend_runs_requires_matching_page_sets() -> None:
    with pytest.raises(ValueError, match="at least one backend run"):
        evaluate_backend_runs({})
    runs = {
        "one": BackendRun(
            metadata=METADATA, pages=(make_page(),), runtime_seconds=1.0
        ),
        "two": BackendRun(
            metadata=METADATA,
            pages=(make_page(page_index=3),),
            runtime_seconds=1.0,
        ),
    }
    with pytest.raises(ValueError, match="same page indexes"):
        evaluate_backend_runs(runs)


def test_evaluate_backend_runs_reports_recorded_resources(tmp_path: Path) -> None:
    truth = make_page("abc")
    runs = {
        "exact": BackendRun(
            metadata=METADATA,
            pages=(make_page("abc"),),
            runtime_seconds=1.5,
            peak_rss_mib=512.0,
        ),
        "changed": BackendRun(
            metadata=METADATA,
            pages=(make_page("axc"),),
            runtime_seconds=2.5,
        ),
    }

    report = evaluate_backend_runs(runs, truth=(truth,))

    assert report.schema_version == 2
    assert report.page_count == 1
    assert report.truth_region_count == 1
    assert report.results[0].peak_rss_mib == 512.0
    assert report.results[1].peak_rss_mib is None
    assert report.results[1].character_error_rate == pytest.approx(1 / 3)

    json_path = tmp_path / "benchmark.json"
    summary_path = tmp_path / "benchmark.txt"
    write_benchmark_results(report, json_path=json_path, summary_path=summary_path)
    machine = json.loads(json_path.read_text(encoding="utf-8"))
    assert machine["schema_version"] == 2
    exact = machine["results"][0]
    assert exact["false_region_rate"] == 0.0
    assert exact["reading_order_accuracy"] == 1.0
    assert exact["mean_polygon_iou"] == 1.0
    assert exact["peak_rss_mib"] == 512.0
    summary = summary_path.read_text(encoding="utf-8")
    assert "Peak RSS (MiB)" in summary
    assert "exact | 1.5000 | 512.0 | 1 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000" in summary
    assert "changed | 2.5000 | n/a | 1 |" in summary
    assert "No automatic winner is selected" in summary
    assert "recorded config tier" in summary
    assert "reading order is adapter-limited" in summary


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
        rss_probe=lambda: 256.0,
    )
    assert [result.backend for result in report.results] == ["exact", "changed"]
    assert report.results[0].runtime_seconds == 0.25
    assert report.results[0].region_count == 1
    assert report.results[0].character_error_rate == 0.0
    assert report.results[0].region_recall == 1.0
    assert report.results[0].false_region_rate == 0.0
    assert report.results[0].reading_order_accuracy == 1.0
    assert report.results[0].mean_polygon_iou == pytest.approx(1.0)
    assert report.results[0].peak_rss_mib == 256.0
    assert report.results[1].character_error_rate == pytest.approx(1 / 3)

    json_path = tmp_path / "results" / "benchmark.json"
    summary_path = tmp_path / "results" / "benchmark.txt"
    write_benchmark_results(report, json_path=json_path, summary_path=summary_path)
    machine = json.loads(json_path.read_text(encoding="utf-8"))
    assert [item["backend"] for item in machine["results"]] == ["exact", "changed"]
    summary = summary_path.read_text(encoding="utf-8")
    assert (
        "exact | 0.2500 | 256.0 | 1 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000"
        in summary
    )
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
    assert report.results[0].peak_rss_mib is None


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
    assert result.false_region_rate == 0.0
    assert result.reading_order_accuracy == 1.0
    assert result.mean_polygon_iou == 1.0
