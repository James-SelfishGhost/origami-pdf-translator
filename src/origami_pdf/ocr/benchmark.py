from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .base import OCRBackend
from .models import BackendMetadata, OCRPage, Polygon


class BackendBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    backend: str = Field(min_length=1)
    metadata: BackendMetadata
    runtime_seconds: float = Field(ge=0.0)
    region_count: int = Field(ge=0)
    character_error_rate: float | None = Field(default=None, ge=0.0)
    region_recall: float | None = Field(default=None, ge=0.0, le=1.0)


class BenchmarkReport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: int = Field(default=1, ge=1)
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
            "Backend | Runtime (s) | Regions | CER | Region recall",
            "--- | ---: | ---: | ---: | ---:",
        ]
        for result in self.results:
            cer = (
                "n/a"
                if result.character_error_rate is None
                else f"{result.character_error_rate:.4f}"
            )
            recall = (
                "n/a" if result.region_recall is None else f"{result.region_recall:.4f}"
            )
            lines.append(
                f"{result.backend} | {result.runtime_seconds:.4f} | "
                f"{result.region_count} | {cer} | {recall}"
            )
        lines.extend(
            [
                "",
                (
                    "No automatic winner is selected. Compare speed, segmentation, "
                    "text accuracy, and region recall for the target documents."
                ),
            ]
        )
        return "\n".join(lines)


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
    truth_regions = [region for page in truth_pages for region in page.regions]
    if not truth_regions:
        return 1.0
    predicted_by_page = {
        page.page_index: tuple(page.regions) for page in predicted_pages
    }
    matched = 0
    for truth_page in truth_pages:
        predictions = predicted_by_page.get(truth_page.page_index, ())
        adjacency: list[list[int]] = []
        for truth_region in truth_page.regions:
            scored = [
                (polygon_iou(truth_region.polygon, predicted.polygon), index)
                for index, predicted in enumerate(predictions)
            ]
            adjacency.append(
                [
                    index
                    for score, index in sorted(scored, reverse=True)
                    if score + 1e-12 >= iou_threshold
                ]
            )
        matched += _maximum_bipartite_matches(adjacency)
    return matched / len(truth_regions)


def _maximum_bipartite_matches(adjacency: list[list[int]]) -> int:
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

    return sum(augment(truth_index, set()) for truth_index in range(len(adjacency)))


def polygon_iou(first: Polygon, second: Polygon) -> float:
    first_area = abs(_polygon_area(first))
    second_area = abs(_polygon_area(second))
    intersection = _clip_polygon(list(first), second)
    intersection_area = (
        abs(_polygon_area(tuple(intersection))) if len(intersection) >= 3 else 0.0
    )
    union = first_area + second_area - intersection_area
    return intersection_area / union if union > 0.0 else 0.0


def benchmark_backends(
    backends: Mapping[str, OCRBackend],
    images: Sequence[Path],
    *,
    document_id: str,
    truth: Sequence[OCRPage] | None = None,
    page_indexes: Sequence[int] | None = None,
    iou_threshold: float = 0.5,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchmarkReport:
    """Run every backend over the same pages without ranking or auto-selection."""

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
        prediction_text = _document_text(pages)
        results.append(
            BackendBenchmark(
                backend=label,
                metadata=backend.metadata,
                runtime_seconds=elapsed,
                region_count=sum(len(page.regions) for page in pages),
                character_error_rate=(
                    character_error_rate(_document_text(truth_pages), prediction_text)
                    if truth_pages is not None
                    else None
                ),
                region_recall=(
                    region_recall(truth_pages, pages, iou_threshold=iou_threshold)
                    if truth_pages is not None
                    else None
                ),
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


def _document_text(pages: Sequence[OCRPage]) -> str:
    return "\n".join(
        region.text
        for page in sorted(pages, key=lambda item: item.page_index)
        for region in page.regions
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
