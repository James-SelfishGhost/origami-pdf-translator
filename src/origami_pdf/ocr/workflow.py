"""Benchmark workflow: run backends once, persist raw output, score, compare."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..manifest import PageArtifact, Sha256, atomic_write_json
from .artifacts import read_ocr_page, write_ocr_page
from .base import OCRBackend
from .benchmark import (
    BackendRun,
    BenchmarkReport,
    canonicalize_text,
    evaluate_backend_runs,
    polygon_iou,
    process_peak_rss_mib,
    write_benchmark_results,
)
from .models import BackendMetadata, MetadataValue, OCRPage, OCRRegion
from .visualization import render_page_comparison

_BACKEND_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class RegionSnapshot(_StrictModel):
    """Identity and raw text of one region participating in a disagreement."""

    region_id: str = Field(min_length=1)
    text: str


class Disagreement(_StrictModel):
    """One pairwise divergence between two backends on one page.

    `backend_only` records a `backend` region left unmatched against
    `other_backend`; `differing_text` records a maximum-overlap match whose
    texts differ after `canonicalize_text`. Raw texts are preserved.
    """

    page_index: int = Field(ge=0)
    kind: Literal["backend_only", "differing_text"]
    backend: str = Field(min_length=1)
    other_backend: str = Field(min_length=1)
    iou: float = Field(ge=0.0, le=1.0)
    region: RegionSnapshot
    other_region: RegionSnapshot | None = None

    @model_validator(mode="after")
    def validate_shape(self) -> Disagreement:
        if self.backend == self.other_backend:
            raise ValueError("a disagreement must involve two distinct backends")
        if self.kind == "backend_only":
            if self.other_region is not None:
                raise ValueError("backend_only disagreements carry no other_region")
            if self.iou != 0.0:
                raise ValueError("backend_only disagreements have zero overlap")
        elif self.other_region is None:
            raise ValueError("differing_text disagreements carry both regions")
        return self


class BenchmarkDisagreements(_StrictModel):
    """Machine-readable pairwise disagreements for one benchmark run."""

    schema_version: int = Field(default=1, ge=1)
    document_id: Sha256
    backends: tuple[str, ...] = Field(min_length=2)
    backend_metadata: dict[str, BackendMetadata]
    page_indexes: tuple[int, ...]
    disagreements: tuple[Disagreement, ...] = ()

    @model_validator(mode="after")
    def validate_consistency(self) -> BenchmarkDisagreements:
        if len(set(self.backends)) != len(self.backends):
            raise ValueError("backend labels must be unique")
        if set(self.backend_metadata) != set(self.backends):
            raise ValueError(
                "backend_metadata must cover exactly the benchmarked backends"
            )
        if list(self.page_indexes) != sorted(set(self.page_indexes)):
            raise ValueError("page_indexes must be unique and in ascending order")
        if any(index < 0 for index in self.page_indexes):
            raise ValueError("page_indexes must be zero or greater")
        known_backends = set(self.backends)
        known_pages = set(self.page_indexes)
        for entry in self.disagreements:
            if entry.backend not in known_backends:
                raise ValueError(f"unknown disagreement backend: {entry.backend!r}")
            if entry.other_backend not in known_backends:
                raise ValueError(
                    f"unknown disagreement backend: {entry.other_backend!r}"
                )
            if entry.page_index not in known_pages:
                raise ValueError(
                    f"disagreement page_index {entry.page_index} was not benchmarked"
                )
        return self


def _match_regions(
    first: Sequence[OCRRegion], second: Sequence[OCRRegion]
) -> tuple[list[tuple[OCRRegion, OCRRegion, float]], list[OCRRegion], list[OCRRegion]]:
    """Greedily pair regions by maximum polygon overlap; leftovers are one-sided."""

    scored = [
        (polygon_iou(first[i].polygon, second[j].polygon), i, j)
        for i in range(len(first))
        for j in range(len(second))
    ]
    scored = [(iou, i, j) for iou, i, j in scored if iou > 0.0]
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    matched_first: dict[int, tuple[int, float]] = {}
    matched_second: set[int] = set()
    for iou, i, j in scored:
        if i in matched_first or j in matched_second:
            continue
        matched_first[i] = (j, iou)
        matched_second.add(j)
    pairs = [
        (first[i], second[j], iou)
        for i, (j, iou) in sorted(matched_first.items())
    ]
    first_only = [
        region for i, region in enumerate(first) if i not in matched_first
    ]
    second_only = [
        region for j, region in enumerate(second) if j not in matched_second
    ]
    return pairs, first_only, second_only


def find_disagreements(
    pages_by_backend: Mapping[str, Sequence[OCRPage]],
    *,
    document_id: str,
    backend_metadata: Mapping[str, BackendMetadata] | None = None,
) -> BenchmarkDisagreements:
    """Compare every backend pair per page by maximum polygon overlap.

    Matched regions whose texts differ after `canonicalize_text` become
    `differing_text` entries; unmatched regions become `backend_only`
    entries against that comparison partner. `backend_metadata` (for example
    with an injected config tier) defaults to each backend's page metadata.
    """

    labels = tuple(pages_by_backend)
    if len(labels) < 2:
        raise ValueError("disagreements require at least two backends")
    indexed: dict[str, dict[int, OCRPage]] = {}
    page_indexes: tuple[int, ...] | None = None
    for label in labels:
        pages = tuple(pages_by_backend[label])
        if any(page.document_id != document_id for page in pages):
            raise ValueError(f"backend {label!r} pages must match document_id")
        by_index = {page.page_index: page for page in pages}
        if len(by_index) != len(pages):
            raise ValueError(f"backend {label!r} produced duplicate page indexes")
        indexes = tuple(sorted(by_index))
        if page_indexes is None:
            page_indexes = indexes
        elif indexes != page_indexes:
            raise ValueError("every backend must cover the same page indexes")
        indexed[label] = by_index
    assert page_indexes is not None
    if not page_indexes:
        raise ValueError("disagreements require at least one compared page")

    entries: list[Disagreement] = []
    for page_index in page_indexes:
        for first_label, second_label in combinations(labels, 2):
            first_page = indexed[first_label][page_index]
            second_page = indexed[second_label][page_index]
            pairs, first_only, second_only = _match_regions(
                first_page.regions, second_page.regions
            )
            for first_region, second_region, iou in pairs:
                if canonicalize_text(first_region.text) == canonicalize_text(
                    second_region.text
                ):
                    continue
                entries.append(
                    Disagreement(
                        page_index=page_index,
                        kind="differing_text",
                        backend=first_label,
                        other_backend=second_label,
                        iou=min(1.0, iou),
                        region=RegionSnapshot(
                            region_id=first_region.region_id,
                            text=first_region.text,
                        ),
                        other_region=RegionSnapshot(
                            region_id=second_region.region_id,
                            text=second_region.text,
                        ),
                    )
                )
            for owner, partner, regions in (
                (first_label, second_label, first_only),
                (second_label, first_label, second_only),
            ):
                entries.extend(
                    Disagreement(
                        page_index=page_index,
                        kind="backend_only",
                        backend=owner,
                        other_backend=partner,
                        iou=0.0,
                        region=RegionSnapshot(
                            region_id=region.region_id, text=region.text
                        ),
                    )
                    for region in regions
                )
    metadata = (
        dict(backend_metadata)
        if backend_metadata is not None
        else {label: indexed[label][page_indexes[0]].backend for label in labels}
    )
    return BenchmarkDisagreements(
        document_id=document_id,
        backends=labels,
        backend_metadata=metadata,
        page_indexes=page_indexes,
        disagreements=tuple(entries),
    )


def load_truth_pages(
    truth_dir: Path,
    artifacts: Sequence[PageArtifact],
    *,
    document_id: str,
) -> tuple[OCRPage, ...]:
    """Load strict `pXXXX.json` truth pages, refusing any artifact mismatch.

    Every rendered page must have a truth file whose document id, page index,
    pixel dimensions, and source-image SHA-256 match the rendered artifact.
    Truth is never fabricated: a missing or mismatched file is an error.
    """

    directory = Path(truth_dir)
    if not directory.is_dir():
        raise ValueError(f"truth directory does not exist: {directory}")
    pages: list[OCRPage] = []
    for artifact in artifacts:
        path = directory / f"p{artifact.page_index + 1:04d}.json"
        if not path.is_file():
            raise ValueError(f"missing truth page artifact: {path}")
        page = read_ocr_page(path)
        if page.document_id != document_id:
            raise ValueError(f"truth page document_id mismatch: {path}")
        if page.page_index != artifact.page_index:
            raise ValueError(f"truth page page_index mismatch: {path}")
        if (page.width_px, page.height_px) != (artifact.width_px, artifact.height_px):
            raise ValueError(f"truth page dimensions mismatch: {path}")
        if page.source_image_sha256 != artifact.sha256:
            raise ValueError(f"truth page source-image SHA-256 mismatch: {path}")
        pages.append(page)
    return tuple(pages)


def benchmark_config_id(
    *,
    document_id: str,
    dpi: int,
    artifacts: Sequence[PageArtifact],
    backends: Mapping[str, BackendMetadata],
    backend_details: Mapping[str, Mapping[str, MetadataValue]] | None = None,
    truth: Sequence[OCRPage] | None = None,
    iou_threshold: float = 0.5,
) -> str:
    """Derive the 16-hex content id of one benchmark configuration.

    Hashes canonical JSON for every stable input that shapes the output:
    document, DPI, ordered rendered-page identities, ordered backend labels
    with post-load package/model-weight metadata, stable backend details, and
    exact truth pages (or an explicit no-truth marker). Volatile measurements
    such as timings never feed this id.
    """

    payload = {
        "document_id": document_id,
        "dpi": dpi,
        "iou_threshold": iou_threshold,
        "pages": [artifact.model_dump(mode="json") for artifact in artifacts],
        "backends": [
            [label, metadata.model_dump(mode="json")]
            for label, metadata in backends.items()
        ],
        "backend_details": {
            label: dict(details)
            for label, details in (backend_details or {}).items()
        },
        "truth": (
            [page.model_dump(mode="json") for page in truth]
            if truth is not None
            else None
        ),
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def benchmark_directory(run_dir: Path, dpi: int, config_id: str) -> Path:
    """Return the stable benchmark artifact directory for one configuration."""

    return Path(run_dir) / "benchmarks" / "ocr" / f"{dpi}dpi" / config_id


@dataclass(frozen=True, slots=True)
class BenchmarkArtifacts:
    """Every artifact produced by one benchmark run, all inside the run."""

    config_id: str
    benchmark_dir: Path
    report: BenchmarkReport
    report_json_path: Path
    report_summary_path: Path
    disagreements: BenchmarkDisagreements
    disagreements_path: Path
    raw_page_paths: dict[str, tuple[Path, ...]]
    overlay_paths: tuple[Path, ...]


def _validate_prediction(page: OCRPage, artifact: PageArtifact, label: str) -> None:
    if page.page_index != artifact.page_index:
        raise ValueError(
            f"backend {label!r} returned page_index {page.page_index} "
            f"for rendered page {artifact.page_index}"
        )
    if page.source_image_sha256 != artifact.sha256:
        raise ValueError(
            f"backend {label!r} OCR source image SHA-256 does not match "
            f"the rendered page artifact for page {artifact.page_index + 1}"
        )
    if (page.width_px, page.height_px) != (artifact.width_px, artifact.height_px):
        raise ValueError(
            f"backend {label!r} page dimensions do not match the rendered "
            f"page artifact for page {artifact.page_index + 1}"
        )


def _enriched_metadata(
    metadata: BackendMetadata, extra: Mapping[str, MetadataValue] | None
) -> BackendMetadata:
    if not extra:
        return metadata
    return metadata.model_copy(update={"details": {**metadata.details, **extra}})


def run_ocr_benchmark(
    backends: Mapping[str, OCRBackend],
    artifacts: Sequence[PageArtifact],
    *,
    run_dir: Path,
    document_id: str,
    dpi: int,
    truth: Sequence[OCRPage] | None = None,
    backend_details: Mapping[str, Mapping[str, MetadataValue]] | None = None,
    constructor_seconds: Mapping[str, float] | None = None,
    iou_threshold: float = 0.5,
    clock: Callable[[], float] = time.perf_counter,
    rss_probe: Callable[[], float | None] = process_peak_rss_mib,
) -> BenchmarkArtifacts:
    """Run every backend exactly once per rendered page and persist the bakeoff.

    Artifacts land under `benchmark_directory(run_dir, dpi, config_id)`, where
    the config id is content-derived via `benchmark_config_id` so differing
    page selections, backend orders, tiers, or truth never collide: raw
    per-backend OCR pages (`raw/<backend>/pXXXX.json`), the machine report
    (`report.json`), the human summary (`report.txt`), per-page comparison
    overlays (`overlays/pXXXX.png`), and pairwise disagreements
    (`disagreements.json`). Truth pages come pre-validated from
    `load_truth_pages`; without them accuracy metrics stay unscored.
    `backend_details` entries (for example a config tier) are merged into that
    backend's recorded metadata in both the report and the disagreement
    artifact and feed the config id; `constructor_seconds` records each
    backend's adapter-constructor duration in the same details without feeding
    the id (adapters load lazily, so it excludes model initialization).
    Recorded runtimes cover lazy model loading plus every selected page,
    labeled via the `runtime_scope` detail. No winner is selected.
    """

    labels = tuple(backends)
    if len(labels) < 2:
        raise ValueError("benchmarking requires at least two distinct backends")
    for label in labels:
        if _BACKEND_LABEL.fullmatch(label) is None:
            raise ValueError(f"backend label is not filesystem-safe: {label!r}")
    if backend_details is not None and not set(backend_details) <= set(labels):
        unknown = sorted(set(backend_details) - set(labels))
        raise ValueError(f"backend_details for unknown backend(s): {unknown}")
    if constructor_seconds is not None and not set(constructor_seconds) <= set(
        labels
    ):
        unknown = sorted(set(constructor_seconds) - set(labels))
        raise ValueError(f"constructor_seconds for unknown backend(s): {unknown}")
    ordered = tuple(artifacts)
    if not ordered:
        raise ValueError("benchmarking requires at least one rendered page")
    if [a.page_index for a in ordered] != sorted({a.page_index for a in ordered}):
        raise ValueError("rendered pages must be unique and in document order")

    run_directory = Path(run_dir)
    truth_pages = tuple(truth) if truth is not None else None

    runs: dict[str, BackendRun] = {}
    raw_page_paths: dict[str, tuple[Path, ...]] = {}
    pages_by_backend: dict[str, tuple[OCRPage, ...]] = {}
    recorded_metadata: dict[str, BackendMetadata] = {}
    for label in labels:
        backend = backends[label]
        pages: list[OCRPage] = []
        started = clock()
        for artifact in ordered:
            page = backend.recognize(
                run_directory / artifact.source_image,
                artifact.page_index,
                document_id=document_id,
            )
            _validate_prediction(page, artifact, label)
            pages.append(page)
        elapsed = max(0.0, clock() - started)
        peak_rss_mib = rss_probe()
        pages_by_backend[label] = tuple(pages)
        measured: dict[str, MetadataValue] = {
            "runtime_scope": "lazy-load-plus-selected-pages"
        }
        if constructor_seconds is not None and label in constructor_seconds:
            measured["constructor_seconds"] = float(constructor_seconds[label])
        recorded_metadata[label] = _enriched_metadata(
            backend.metadata,
            {
                **(
                    backend_details.get(label, {})
                    if backend_details is not None
                    else {}
                ),
                **measured,
            },
        )
        runs[label] = BackendRun(
            metadata=recorded_metadata[label],
            pages=tuple(pages),
            runtime_seconds=elapsed,
            peak_rss_mib=peak_rss_mib,
        )

    # Resolve the directory only after every lazy backend has loaded. At this
    # point metadata includes the installed package version and exact model
    # weight checksums; changing either must produce a new benchmark identity.
    config_id = benchmark_config_id(
        document_id=document_id,
        dpi=dpi,
        artifacts=ordered,
        backends={label: backends[label].metadata for label in labels},
        backend_details=backend_details,
        truth=truth_pages,
        iou_threshold=iou_threshold,
    )
    benchmark_dir = benchmark_directory(run_directory, dpi, config_id)
    for label in labels:
        paths: list[Path] = []
        for page in pages_by_backend[label]:
            raw_path = (
                benchmark_dir / "raw" / label / f"p{page.page_index + 1:04d}.json"
            )
            write_ocr_page(raw_path, page)
            paths.append(raw_path)
        raw_page_paths[label] = tuple(paths)

    report = evaluate_backend_runs(
        runs, truth=truth_pages, iou_threshold=iou_threshold
    )
    report_json_path = benchmark_dir / "report.json"
    report_summary_path = benchmark_dir / "report.txt"
    write_benchmark_results(
        report, json_path=report_json_path, summary_path=report_summary_path
    )

    overlay_paths: list[Path] = []
    for position, artifact in enumerate(ordered):
        overlay_path = benchmark_dir / "overlays" / f"p{artifact.page_index + 1:04d}.png"
        render_page_comparison(
            run_directory / artifact.source_image,
            {label: pages_by_backend[label][position] for label in labels},
            overlay_path,
        )
        overlay_paths.append(overlay_path)

    disagreements = find_disagreements(
        pages_by_backend,
        document_id=document_id,
        backend_metadata=recorded_metadata,
    )
    disagreements_path = benchmark_dir / "disagreements.json"
    atomic_write_json(disagreements_path, disagreements)

    return BenchmarkArtifacts(
        config_id=config_id,
        benchmark_dir=benchmark_dir,
        report=report,
        report_json_path=report_json_path,
        report_summary_path=report_summary_path,
        disagreements=disagreements,
        disagreements_path=disagreements_path,
        raw_page_paths=raw_page_paths,
        overlay_paths=tuple(overlay_paths),
    )
