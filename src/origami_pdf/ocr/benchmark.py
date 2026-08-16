from __future__ import annotations

import os
import sys
import tempfile
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .base import OCRBackend
from .models import BackendMetadata, OCRPage, OCRRegion, Polygon


class BackendBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    backend: str = Field(min_length=1)
    metadata: BackendMetadata
    runtime_seconds: float = Field(ge=0.0)
    region_count: int = Field(ge=0)
    character_error_rate: float | None = Field(default=None, ge=0.0)
    region_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    false_region_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    reading_order_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_polygon_iou: float | None = Field(default=None, ge=0.0, le=1.0)
    peak_rss_mib: float | None = Field(default=None, ge=0.0)


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: int = Field(default=2, ge=1)
    page_count: int = Field(ge=0)
    truth_region_count: int | None = Field(default=None, ge=0)
    results: tuple[BackendBenchmark, ...]

    @model_validator(mode="after")
    def validate_backend_names(self) -> BenchmarkReport:
        names = [result.backend for result in self.results]
        if len(names) != len(set(names)):
            raise ValueError("benchmark backend labels must be unique")
        return self

    def human_summary(self) -> str:
        lines = [
            f"OCR benchmark: {self.page_count} page(s)",
            "",
            (
                "Backend | Runtime (s) | Peak RSS (MiB) | Regions | CER | "
                "Region recall | False region rate | Reading order | Mean IoU"
            ),
            "--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:",
        ]
        for result in self.results:
            rss = (
                "n/a" if result.peak_rss_mib is None else f"{result.peak_rss_mib:.1f}"
            )
            lines.append(
                f"{result.backend} | {result.runtime_seconds:.4f} | {rss} | "
                f"{result.region_count} | "
                f"{_format_ratio(result.character_error_rate)} | "
                f"{_format_ratio(result.region_recall)} | "
                f"{_format_ratio(result.false_region_rate)} | "
                f"{_format_ratio(result.reading_order_accuracy)} | "
                f"{_format_ratio(result.mean_polygon_iou)}"
            )
        lines.extend(
            [
                "",
                (
                    "No automatic winner is selected. Compare speed, memory, "
                    "segmentation, text accuracy, region coverage, and reading "
                    "order for the target documents."
                ),
                (
                    "Caveat: runtime includes lazy model loading plus every "
                    "selected page; interpret it with each backend's recorded "
                    "config tier. Peak RSS is the sequential benchmark "
                    "process high-water mark, so later backends include models "
                    "left resident by earlier backends and are not isolated "
                    "memory measurements. Paddle's 0/1 textline-orientation "
                    "output describes 0/180-degree rotation, so this adapter "
                    "cannot derive writing direction and its vertical-page "
                    "reading order is adapter-limited."
                ),
            ]
        )
        return "\n".join(lines)


class BackendRun(BaseModel):
    """Already-produced backend output ready for scoring without re-running.

    `runtime_seconds` and `peak_rss_mib` are recorded by the caller (for
    example from the run manifest of the process that produced `pages`);
    evaluation never fabricates them.
    """

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    metadata: BackendMetadata
    pages: tuple[OCRPage, ...]
    runtime_seconds: float = Field(ge=0.0)
    peak_rss_mib: float | None = Field(default=None, ge=0.0)


def canonicalize_text(text: str) -> str:
    """Canonicalize text for segmentation-neutral CER comparison.

    Applies Unicode NFC normalization, then drops every whitespace code point
    (ASCII spaces, tabs, newlines, and the ideographic space U+3000). OCR
    backends disagree about where regions and lines split and about inserted
    spacing, so after canonicalization the character error rate measures
    character accuracy independent of segmentation choices.
    """

    return "".join(
        character
        for character in unicodedata.normalize("NFC", text)
        if not character.isspace()
    )


def character_error_rate(truth: str, prediction: str) -> float:
    """Compute Unicode code-point edit distance divided by reference length.

    An empty reference and prediction is exact (0.0). A non-empty prediction
    against an empty reference is fully erroneous (1.0), avoiding division by
    zero while keeping this edge case directly comparable.
    """

    if not truth:
        return 0.0 if not prediction else 1.0
    previous = list(range(len(prediction) + 1))
    for truth_index, truth_character in enumerate(truth, start=1):
        current = [truth_index]
        for prediction_index, prediction_character in enumerate(prediction, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[prediction_index] + 1,
                    previous[prediction_index - 1]
                    + (truth_character != prediction_character),
                )
            )
        previous = current
    return previous[-1] / len(truth)


def region_recall(
    truth_pages: Sequence[OCRPage],
    predicted_pages: Sequence[OCRPage],
    *,
    iou_threshold: float = 0.5,
) -> float:
    """Calculate maximum one-to-one polygon matches over all truth regions."""

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    truth_total = sum(len(page.regions) for page in truth_pages)
    if truth_total == 0:
        return 1.0
    predicted_by_page = {page.page_index: page.regions for page in predicted_pages}
    matched = sum(
        len(
            _page_matches(
                page.regions,
                predicted_by_page.get(page.page_index, ()),
                iou_threshold,
            )
        )
        for page in truth_pages
    )
    return matched / truth_total


def polygon_iou(first: Polygon, second: Polygon) -> float:
    first_area = abs(_polygon_area(first))
    second_area = abs(_polygon_area(second))
    intersection = _clip_polygon(list(first), second)
    intersection_area = (
        abs(_polygon_area(tuple(intersection))) if len(intersection) >= 3 else 0.0
    )
    union = first_area + second_area - intersection_area
    return intersection_area / union if union > 0.0 else 0.0


def process_peak_rss_mib() -> float | None:
    """Return this process's kernel-recorded peak RSS in MiB.

    `ru_maxrss` is reported in bytes on macOS and in kibibytes on Linux; both
    are converted. Returns None where the `resource` module is unavailable.
    In-process peaks are monotonic, so a backend measured later in the same
    process inherits earlier peaks; run backends in separate processes (or
    inject a recorded value) for strict per-backend attribution.
    """

    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX platforms only
        return None
    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return peak / (1024.0 * 1024.0)
    return peak / 1024.0


def evaluate_predictions(
    backend: str,
    metadata: BackendMetadata,
    predictions: Sequence[OCRPage],
    *,
    runtime_seconds: float,
    truth: Sequence[OCRPage] | None = None,
    peak_rss_mib: float | None = None,
    iou_threshold: float = 0.5,
) -> BackendBenchmark:
    """Score already-produced OCR pages without re-running the backend.

    Truth pages, when provided, must align one-to-one with the predictions:
    identical page indexes in the same order, one shared document, and
    matching page dimensions and source-image hashes. Text accuracy compares
    `canonicalize_text` document text, so region and line segmentation never
    changes the character error rate. Task metrics use a maximum one-to-one
    polygon matching at `iou_threshold`:

    - `region_recall`: matched truth regions / all truth regions.
    - `false_region_rate`: unmatched predicted regions / all predicted
      regions (0.0 when nothing was predicted).
    - `reading_order_accuracy`: concordant ordered pairs of matched regions /
      all ordered pairs, per page (vacuously 1.0 below two matches).
    - `mean_polygon_iou`: matched IoU summed over all truth regions, so every
      missed truth region honestly contributes 0.0.

    `runtime_seconds` and `peak_rss_mib` are recorded exactly as supplied by
    the caller. Without truth every accuracy metric is None (unscored), never
    fabricated. No winner is derived.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in [0, 1]")
    predicted_pages = tuple(predictions)
    _validate_page_sequence(predicted_pages, label=f"{backend} prediction")
    truth_pages = tuple(truth) if truth is not None else None
    character_error: float | None = None
    recall: float | None = None
    false_rate: float | None = None
    order_accuracy: float | None = None
    mean_iou: float | None = None
    if truth_pages is not None:
        _validate_page_sequence(truth_pages, label="truth")
        _validate_alignment(truth_pages, predicted_pages, backend=backend)
        character_error = character_error_rate(
            _document_text(truth_pages), _document_text(predicted_pages)
        )
        recall, false_rate, order_accuracy, mean_iou = _task_metrics(
            truth_pages, predicted_pages, iou_threshold
        )
    return BackendBenchmark(
        backend=backend,
        metadata=metadata,
        runtime_seconds=runtime_seconds,
        region_count=sum(len(page.regions) for page in predicted_pages),
        character_error_rate=character_error,
        region_recall=recall,
        false_region_rate=false_rate,
        reading_order_accuracy=order_accuracy,
        mean_polygon_iou=mean_iou,
        peak_rss_mib=peak_rss_mib,
    )


def evaluate_backend_runs(
    runs: Mapping[str, BackendRun],
    *,
    truth: Sequence[OCRPage] | None = None,
    iou_threshold: float = 0.5,
) -> BenchmarkReport:
    """Score persisted per-backend OCR outputs into one comparable report.

    Every backend run must cover the same page-index set so rows stay
    directly comparable. Runtime and peak RSS come from each `BackendRun` as
    recorded by the caller. No backend is ranked or auto-selected.
    """

    if not runs:
        raise ValueError("at least one backend run is required")
    labels = list(runs)
    reference_indexes = tuple(page.page_index for page in runs[labels[0]].pages)
    truth_pages = tuple(truth) if truth is not None else None
    results: list[BackendBenchmark] = []
    for label in labels:
        run = runs[label]
        if tuple(page.page_index for page in run.pages) != reference_indexes:
            raise ValueError("every backend run must cover the same page indexes")
        results.append(
            evaluate_predictions(
                label,
                run.metadata,
                run.pages,
                runtime_seconds=run.runtime_seconds,
                truth=truth_pages,
                peak_rss_mib=run.peak_rss_mib,
                iou_threshold=iou_threshold,
            )
        )
    return BenchmarkReport(
        page_count=len(reference_indexes),
        truth_region_count=(
            sum(len(page.regions) for page in truth_pages)
            if truth_pages is not None
            else None
        ),
        results=tuple(results),
    )


def benchmark_backends(
    backends: Mapping[str, OCRBackend],
    images: Sequence[Path],
    *,
    document_id: str,
    truth: Sequence[OCRPage] | None = None,
    page_indexes: Sequence[int] | None = None,
    iou_threshold: float = 0.5,
    clock: Callable[[], float] = time.perf_counter,
    rss_probe: Callable[[], float | None] | None = None,
) -> BenchmarkReport:
    """Run every backend over the same pages without ranking or auto-selection.

    `rss_probe`, when provided, is called after each backend finishes and its
    value is recorded as that backend's `peak_rss_mib` (see
    `process_peak_rss_mib` for an in-process probe and its attribution
    caveat). Without a probe the field stays None.
    """

    image_paths = tuple(Path(image) for image in images)
    indexes = (
        tuple(range(len(image_paths))) if page_indexes is None else tuple(page_indexes)
    )
    if len(indexes) != len(image_paths):
        raise ValueError("page_indexes must contain one index per image")
    if any(index < 0 for index in indexes):
        raise ValueError("page_indexes must be zero or greater")
    if list(indexes) != sorted(set(indexes)):
        raise ValueError("page_indexes must be unique and in ascending order")
    truth_pages = tuple(truth) if truth is not None else None
    if truth_pages is not None:
        truth_indices = [page.page_index for page in truth_pages]
        if truth_indices != sorted(truth_indices) or len(truth_indices) != len(
            set(truth_indices)
        ):
            raise ValueError(
                "truth pages must have unique page indexes in ascending order"
            )
        if truth_indices != list(indexes):
            raise ValueError("truth page indexes must match page_indexes")
        if any(page.document_id != document_id for page in truth_pages):
            raise ValueError("truth pages must match document_id")

    results: list[BackendBenchmark] = []
    for label, backend in backends.items():
        started = clock()
        pages = tuple(
            backend.recognize(image, page_index, document_id=document_id)
            for page_index, image in zip(indexes, image_paths, strict=True)
        )
        elapsed = max(0.0, clock() - started)
        results.append(
            evaluate_predictions(
                label,
                backend.metadata,
                pages,
                runtime_seconds=elapsed,
                truth=truth_pages,
                peak_rss_mib=rss_probe() if rss_probe is not None else None,
                iou_threshold=iou_threshold,
            )
        )
    return BenchmarkReport(
        page_count=len(image_paths),
        truth_region_count=(
            sum(len(page.regions) for page in truth_pages)
            if truth_pages is not None
            else None
        ),
        results=tuple(results),
    )


def write_benchmark_results(
    report: BenchmarkReport,
    *,
    json_path: Path,
    summary_path: Path,
) -> None:
    """Atomically emit both machine-readable JSON and a human summary."""

    _atomic_text(Path(json_path), report.model_dump_json(indent=2) + "\n")
    _atomic_text(Path(summary_path), report.human_summary() + "\n")


def _format_ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _validate_page_sequence(pages: Sequence[OCRPage], *, label: str) -> None:
    indexes = [page.page_index for page in pages]
    if indexes != sorted(set(indexes)):
        raise ValueError(
            f"{label} pages must have unique page indexes in ascending order"
        )
    if len({page.document_id for page in pages}) > 1:
        raise ValueError(f"{label} pages must belong to a single document")


def _validate_alignment(
    truth_pages: Sequence[OCRPage],
    predicted_pages: Sequence[OCRPage],
    *,
    backend: str,
) -> None:
    truth_indexes = [page.page_index for page in truth_pages]
    predicted_indexes = [page.page_index for page in predicted_pages]
    if truth_indexes != predicted_indexes:
        raise ValueError(
            f"truth page indexes must match {backend} prediction page indexes"
        )
    for truth_page, predicted_page in zip(truth_pages, predicted_pages, strict=True):
        if truth_page.document_id != predicted_page.document_id:
            raise ValueError(
                f"truth and {backend} predictions must share one document_id"
            )
        if truth_page.source_image_sha256 != predicted_page.source_image_sha256:
            raise ValueError(
                f"truth page {truth_page.page_index} source_image_sha256 does not "
                f"match {backend} predictions"
            )
        if (truth_page.width_px, truth_page.height_px) != (
            predicted_page.width_px,
            predicted_page.height_px,
        ):
            raise ValueError(
                f"truth page {truth_page.page_index} dimensions do not match "
                f"{backend} predictions"
            )


def _task_metrics(
    truth_pages: Sequence[OCRPage],
    predicted_pages: Sequence[OCRPage],
    iou_threshold: float,
) -> tuple[float, float, float, float]:
    """Aggregate (recall, false-region rate, reading-order accuracy, mean IoU).

    Reading-order pairs compare matched regions within one page: pages are
    already totally ordered by page_index, and stored region order equals
    reading order (an `OCRPage` invariant), so a pair is concordant when the
    matched prediction indexes rise with the truth indexes. Mean IoU divides
    by the total truth-region count so unmatched truth regions count as 0.0.
    """

    predicted_by_page = {page.page_index: page.regions for page in predicted_pages}
    truth_total = 0
    predicted_total = sum(len(page.regions) for page in predicted_pages)
    matched_total = 0
    iou_total = 0.0
    concordant_pairs = 0
    ordered_pairs = 0
    for truth_page in truth_pages:
        truth_total += len(truth_page.regions)
        matches = _page_matches(
            truth_page.regions,
            predicted_by_page.get(truth_page.page_index, ()),
            iou_threshold,
        )
        matched_total += len(matches)
        iou_total += sum(iou for _, _, iou in matches)
        for first in range(len(matches)):
            for second in range(first + 1, len(matches)):
                ordered_pairs += 1
                if matches[first][1] < matches[second][1]:
                    concordant_pairs += 1
    recall = matched_total / truth_total if truth_total else 1.0
    false_rate = (
        (predicted_total - matched_total) / predicted_total if predicted_total else 0.0
    )
    order_accuracy = concordant_pairs / ordered_pairs if ordered_pairs else 1.0
    mean_iou = min(1.0, iou_total / truth_total) if truth_total else 1.0
    return recall, false_rate, order_accuracy, mean_iou


def _page_matches(
    truth_regions: Sequence[OCRRegion],
    predicted_regions: Sequence[OCRRegion],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    """Maximum one-to-one (truth, prediction, IoU) matches above the threshold.

    Candidate predictions are tried in descending-IoU order, so ties in
    matching cardinality prefer higher-overlap pairs. The result is sorted by
    truth index.
    """

    ious = [
        [
            polygon_iou(truth.polygon, predicted.polygon)
            for predicted in predicted_regions
        ]
        for truth in truth_regions
    ]
    adjacency = [
        [
            index
            for score, index in sorted(
                ((row[index], index) for index in range(len(predicted_regions))),
                reverse=True,
            )
            if score + 1e-12 >= iou_threshold
        ]
        for row in ious
    ]
    matching = _maximum_bipartite_matching(adjacency)
    return sorted(
        (truth_index, prediction_index, ious[truth_index][prediction_index])
        for prediction_index, truth_index in matching.items()
    )


def _maximum_bipartite_matching(adjacency: list[list[int]]) -> dict[int, int]:
    """Return a maximum prediction-index -> truth-index one-to-one matching."""

    prediction_matches: dict[int, int] = {}

    def augment(truth_index: int, seen: set[int]) -> bool:
        for prediction_index in adjacency[truth_index]:
            if prediction_index in seen:
                continue
            seen.add(prediction_index)
            previous_truth = prediction_matches.get(prediction_index)
            if previous_truth is None or augment(previous_truth, seen):
                prediction_matches[prediction_index] = truth_index
                return True
        return False

    for truth_index in range(len(adjacency)):
        augment(truth_index, set())
    return prediction_matches


def _document_text(pages: Sequence[OCRPage]) -> str:
    return canonicalize_text(
        "".join(
            region.text
            for page in sorted(pages, key=lambda item: item.page_index)
            for region in page.regions
        )
    )


def _polygon_area(polygon: Polygon) -> float:
    if len(polygon) < 3:
        return 0.0
    return 0.5 * sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1], strict=True)
    )


def _clip_polygon(
    subject: list[tuple[float, float]], clip: Polygon
) -> list[tuple[float, float]]:
    output = subject
    for edge_start, edge_end in zip(clip, clip[1:] + clip[:1], strict=True):
        input_points = output
        output = []
        if not input_points:
            break
        previous = input_points[-1]
        for current in input_points:
            current_inside = _inside(current, edge_start, edge_end)
            previous_inside = _inside(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output.append(
                        _intersection(previous, current, edge_start, edge_end)
                    )
                output.append(current)
            elif previous_inside:
                output.append(_intersection(previous, current, edge_start, edge_end))
            previous = current
    return output


def _inside(
    point: tuple[float, float],
    edge_start: tuple[float, float],
    edge_end: tuple[float, float],
) -> bool:
    return (
        (edge_end[0] - edge_start[0]) * (point[1] - edge_start[1])
        - (edge_end[1] - edge_start[1]) * (point[0] - edge_start[0])
    ) >= -1e-12


def _intersection(
    line_start: tuple[float, float],
    line_end: tuple[float, float],
    edge_start: tuple[float, float],
    edge_end: tuple[float, float],
) -> tuple[float, float]:
    line_dx = line_end[0] - line_start[0]
    line_dy = line_end[1] - line_start[1]
    edge_dx = edge_end[0] - edge_start[0]
    edge_dy = edge_end[1] - edge_start[1]
    denominator = line_dx * edge_dy - line_dy * edge_dx
    if abs(denominator) <= 1e-15:
        return line_end
    offset_x = edge_start[0] - line_start[0]
    offset_y = edge_start[1] - line_start[1]
    scale = (offset_x * edge_dy - offset_y * edge_dx) / denominator
    return (line_start[0] + scale * line_dx, line_start[1] + scale * line_dy)


def _atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)
