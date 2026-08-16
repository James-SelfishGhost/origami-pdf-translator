from __future__ import annotations

import importlib
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from PIL import Image

from ..run import sha256_file
from ._normalize import RawRegion, build_page, orientation, value
from .base import IncompatibleBackendError, UnavailableBackendError
from .models import BackendMetadata, MetadataValue, ModelWeight, OCRPage, normalize_box
from .weights import (
    YOMITOKU_MODEL_LICENSE,
    huggingface_revision,
    huggingface_weight,
    installed_package_versions,
    local_model_weight,
    yomitoku_repo_configs,
)

YOMITOKU_INSTALL_GUIDANCE = "uv sync --extra ocr-yomitoku"


class YomiTokuBackend:
    """Lazy adapter for YomiToku's public ``DocumentAnalyzer`` result schema."""

    def __init__(
        self,
        *,
        device: str = "cpu",
        configs: dict[str, Any] | None = None,
    ) -> None:
        self._device = device
        self._configs = dict(configs or {})
        self._analyzer: Any = None
        self._cv2: Any = None
        self._metadata = BackendMetadata(
            name="yomitoku",
            version=None,
            device=device,
            details=self._config_details(),
        )

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    def _config_details(self) -> dict[str, MetadataValue]:
        details: dict[str, MetadataValue] = {
            "adapter": "DocumentAnalyzer",
            "normalization_version": "3",
        }

        def visit(node: object, prefix: str) -> None:
            if isinstance(node, dict):
                for key, child in sorted(node.items(), key=lambda item: str(item[0])):
                    child_prefix = f"{prefix}.{key}" if prefix else str(key)
                    visit(child, child_prefix)
            elif node is None or isinstance(node, (str, int, float, bool)):
                details[f"config.{prefix}"] = node
            else:
                details[f"config.{prefix}"] = str(node)

        visit(self._configs, "")
        return details

    def _load(self) -> None:
        if self._analyzer is not None:
            return
        try:
            cv2 = importlib.import_module("cv2")
            yomitoku = importlib.import_module("yomitoku")
        except (ImportError, ModuleNotFoundError) as error:
            raise UnavailableBackendError(
                f"YomiToku backend is unavailable. Install it with: {YOMITOKU_INSTALL_GUIDANCE}"
            ) from error

        analyzer_type = getattr(yomitoku, "DocumentAnalyzer", None)
        if analyzer_type is None:
            raise IncompatibleBackendError(
                "Installed YomiToku does not export DocumentAnalyzer. "
                f"Install a current compatible release with: {YOMITOKU_INSTALL_GUIDANCE}"
            )
        try:
            version = importlib_metadata.version("yomitoku")
        except importlib_metadata.PackageNotFoundError:
            version = getattr(yomitoku, "__version__", None)
        try:
            analyzer = analyzer_type(
                configs=self._configs,
                device=self._device,
                visualize=False,
            )
        except TypeError as error:
            raise IncompatibleBackendError(
                "Installed YomiToku has an incompatible DocumentAnalyzer constructor. "
                f"Install a current compatible release with: {YOMITOKU_INSTALL_GUIDANCE}"
            ) from error
        details, weights = self._collect_weights(analyzer)
        metadata = BackendMetadata(
            name="yomitoku",
            version=str(version) if version is not None else None,
            device=self._device,
            details=details,
            weights=weights,
        )
        self._analyzer = analyzer
        self._cv2 = cv2
        self._metadata = metadata

    def _collect_weights(
        self, analyzer: object
    ) -> tuple[dict[str, MetadataValue], tuple[ModelWeight, ...]]:
        """Resolve the analyzer's post-load cache snapshot; misses stay explicit."""

        details = self._config_details()
        details["provenance_scope"] = "post-load-cache-snapshot"
        details.update(
            installed_package_versions(
                ("yomitoku", "onnxruntime", "torch", "transformers", "opencv-python")
            )
        )
        repos = yomitoku_repo_configs(analyzer)
        if not repos:
            details["weights_unresolved"] = (
                "analyzer exposes no hf_hub_repo model configs"
            )
            return details, ()
        resolved: list[ModelWeight] = []
        missing: list[str] = []
        revisions = {
            repo_id: huggingface_revision(repo_id) for repo_id in set(repos.values())
        }
        for module_path, repo_id in sorted(repos.items()):
            revision = revisions[repo_id]
            weight = huggingface_weight(
                repo_id,
                name=module_path,
                license=YOMITOKU_MODEL_LICENSE,
                revision=revision,
            )
            if huggingface_revision(repo_id) != revision:
                raise RuntimeError(
                    f"Hugging Face revision changed while recording {repo_id!r}"
                )
            if weight is None:
                missing.append(repo_id)
            else:
                resolved.append(weight)
        detector = getattr(analyzer, "text_detector", None)
        detector_repo = repos.get("text_detector")
        if detector_repo and getattr(detector, "infer_onnx", False):
            constants = importlib.import_module("yomitoku.constants")
            onnx_path = (
                Path(constants.ROOT_DIR)
                / "onnx"
                / f"{detector_repo.rsplit('/', 1)[-1]}.onnx"
            )
            runtime_weight = local_model_weight(
                onnx_path,
                name="text_detector.runtime_onnx",
                source="yomitoku-generated-onnx",
                license=YOMITOKU_MODEL_LICENSE,
            )
            if runtime_weight is None:
                missing.append(str(onnx_path.name))
            else:
                resolved.append(runtime_weight)
        if missing:
            details["weights_missing"] = ", ".join(missing)
        return details, tuple(resolved)

    def recognize(self, image: Path, page_index: int, *, document_id: str) -> OCRPage:
        if page_index < 0:
            raise ValueError("page_index must be 0 or greater")
        image = Path(image)
        if not image.is_file():
            raise FileNotFoundError(image)
        source_image_sha256 = sha256_file(image)
        self._load()

        with Image.open(image) as opened:
            width_px, height_px = opened.size
        pixels = self._cv2.imread(str(image))
        if pixels is None:
            raise ValueError(f"YomiToku could not decode image: {image}")
        output = self._analyzer(pixels)
        if not isinstance(output, tuple) or len(output) != 3:
            raise IncompatibleBackendError(
                "YomiToku DocumentAnalyzer returned an unsupported value; expected "
                "(results, ocr_visualization, layout_visualization). "
                f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
            )
        results = output[0]
        paragraphs = _result_sequence(results, "paragraphs")
        figures = _result_sequence(results, "figures", optional=True)

        raw_regions = [
            _paragraph_region(
                paragraph,
                location=f"paragraph {index}",
                width_px=width_px,
                height_px=height_px,
            )
            for index, paragraph in enumerate(paragraphs)
        ]
        for figure_index, figure in enumerate(figures):
            figure_order = _nonnegative_order(value(figure, "order"))
            figure_paragraphs = _result_sequence(
                figure, "paragraphs", location=f"figure {figure_index}"
            )
            for paragraph_index, paragraph in enumerate(figure_paragraphs):
                paragraph_order = _nonnegative_order(value(paragraph, "order"))
                raw_regions.append(
                    _paragraph_region(
                        paragraph,
                        location=(f"figure {figure_index} paragraph {paragraph_index}"),
                        width_px=width_px,
                        height_px=height_px,
                        provider_order=figure_order,
                        use_paragraph_order=False,
                        provider_suborder=(
                            paragraph_order
                            if paragraph_order is not None
                            else paragraph_index
                        ),
                    )
                )
        tables = _result_sequence(results, "tables", optional=True)
        for table_index, table in enumerate(tables):
            raw_regions.extend(
                _table_cell_regions(
                    table,
                    table_index=table_index,
                    width_px=width_px,
                    height_px=height_px,
                )
            )

        return build_page(
            page_index=page_index,
            document_id=document_id,
            source_image_sha256=source_image_sha256,
            width_px=width_px,
            height_px=height_px,
            raw_regions=_deduplicate(raw_regions),
            backend=self.metadata,
        )


def _result_sequence(
    record: object,
    name: str,
    *,
    optional: bool = False,
    location: str = "results",
) -> list[object]:
    items = value(record, name, None if optional else ...)
    if optional and items is None:
        return []
    if not isinstance(items, (list, tuple)):
        raise IncompatibleBackendError(
            f"YomiToku {location} does not expose the documented {name} list. "
            f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
        )
    return list(items)


def _paragraph_region(
    paragraph: object,
    *,
    location: str,
    width_px: int,
    height_px: int,
    provider_order: int | None = None,
    provider_suborder: int = 0,
    use_paragraph_order: bool = True,
) -> RawRegion:
    box = value(paragraph, "box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise IncompatibleBackendError(
            f"YomiToku {location} has no valid [x1, y1, x2, y2] box. "
            f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
        )
    contents = value(paragraph, "contents")
    if contents is not None and not isinstance(contents, str):
        raise IncompatibleBackendError(
            f"YomiToku {location} contents are not text. "
            f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
        )
    return RawRegion(
        polygon=normalize_box(box, width_px=width_px, height_px=height_px),
        text=contents or "",
        orientation=orientation(value(paragraph, "direction")),
        provider_order=(
            _nonnegative_order(value(paragraph, "order"))
            if use_paragraph_order
            else provider_order
        ),
        provider_suborder=provider_suborder,
        kind=_kind(value(paragraph, "role")),
    )


def _table_cell_regions(
    table: object,
    *,
    table_index: int,
    width_px: int,
    height_px: int,
) -> list[RawRegion]:
    """Normalize documented table cells so their text is never dropped."""

    table_order = _nonnegative_order(value(table, "order"))
    cells = _result_sequence(table, "cells", location=f"table {table_index}")
    regions: list[RawRegion] = []
    for cell_index, cell in enumerate(cells):
        box = value(cell, "box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise IncompatibleBackendError(
                f"YomiToku table {table_index} cell {cell_index} has no valid "
                "[x1, y1, x2, y2] box. "
                f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
            )
        contents = value(cell, "contents")
        if contents is not None and not isinstance(contents, str):
            raise IncompatibleBackendError(
                f"YomiToku table {table_index} cell {cell_index} contents are "
                "not text. "
                f"Reinstall a current release with: {YOMITOKU_INSTALL_GUIDANCE}"
            )
        if not contents or not contents.strip():
            continue
        regions.append(
            RawRegion(
                polygon=normalize_box(box, width_px=width_px, height_px=height_px),
                text=contents,
                # The documented cell schema has row/col geometry but no
                # direction field, so orientation stays unknown.
                orientation="unknown",
                provider_order=table_order,
                provider_suborder=cell_index,
                kind="table_cell",
            )
        )
    return regions


def _nonnegative_order(order: object) -> int | None:
    if isinstance(order, int) and not isinstance(order, bool) and order >= 0:
        return order
    return None


def _deduplicate(regions: list[RawRegion]) -> list[RawRegion]:
    unique: list[RawRegion] = []
    seen: set[tuple[tuple[tuple[float, float], ...], str]] = set()
    for region in regions:
        identity = (region.polygon, region.text)
        if identity not in seen:
            seen.add(identity)
            unique.append(region)
    return unique


def _kind(role: object) -> str:
    if not isinstance(role, str) or not role.strip():
        return "text"
    return role.strip().lower().replace(" ", "_")
