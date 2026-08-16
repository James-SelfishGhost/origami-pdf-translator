from __future__ import annotations

import importlib
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from PIL import Image

from ..run import sha256_file
from ._normalize import RawRegion, build_page, confidence, value
from .base import IncompatibleBackendError, UnavailableBackendError
from .models import (
    BackendMetadata,
    MetadataValue,
    ModelWeight,
    OCRPage,
    normalize_box,
    normalize_polygon,
)
from .weights import (
    installed_package_versions,
    paddlex_submodels,
    paddlex_text_recognition_model,
    paddlex_weight,
)

PADDLE_INSTALL_GUIDANCE = "uv sync --extra ocr-paddle"

# OCR-only Japanese benchmark profile. A default PP-StructureV3 eagerly
# downloads and loads formula/table/chart/seal/region models that do not feed
# this adapter's text output (13 model directories, 247.78 s for the initial
# page-9 CPU run). Layout plus text detection/recognition feed
# parsing_res_list and overall_ocr_res. Paddle's textline-orientation output is
# a 0/1 rotation class for 0/180 degrees, not horizontal/vertical direction,
# so it stays disabled and every Paddle text direction remains unknown.
# Callers may override any option for an explicitly recorded configuration.
DEFAULT_PIPELINE_OPTIONS: dict[str, bool | str] = {
    "lang": "japan",
    "use_doc_orientation_classify": False,
    "use_doc_unwarping": False,
    "use_formula_recognition": False,
    "use_table_recognition": False,
    "use_chart_recognition": False,
    "use_seal_recognition": False,
    "use_region_detection": False,
    "use_textline_orientation": False,
}

_NON_TEXT_LAYOUT_KINDS = frozenset(
    {"image", "figure", "chart", "table", "seal", "formula"}
)


@runtime_checkable
class _ArrayLike(Protocol):
    def tolist(self) -> object: ...


def _is_dependency_error(error: BaseException) -> bool:
    """True when an exception chain contains a paddlex DependencyError."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ == "DependencyError":
            return True
        current = current.__cause__ or current.__context__
    return False


class PaddleOCRBackend:
    """Lazy adapter for PaddleOCR's public PP-StructureV3 JSON result."""

    def __init__(self, *, device: str = "cpu", **pipeline_options: Any) -> None:
        self._device = device
        self._pipeline_options = {**DEFAULT_PIPELINE_OPTIONS, **pipeline_options}
        self._pipeline: Any = None
        self._metadata = BackendMetadata(
            name="paddleocr-ppstructurev3",
            version=None,
            device=device,
            details=self._option_details(),
        )

    def _option_details(self) -> dict[str, MetadataValue]:
        """Record the adapter and every effective pipeline toggle/tier."""

        details: dict[str, MetadataValue] = {
            "adapter": "PPStructureV3",
            "normalization_version": "4",
        }
        for option, setting in sorted(self._pipeline_options.items()):
            details[f"option.{option}"] = (
                setting
                if isinstance(setting, (str, int, float, bool)) or setting is None
                else str(setting)
            )
        return details

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    def _load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            paddleocr = importlib.import_module("paddleocr")
        except (ImportError, ModuleNotFoundError) as error:
            raise UnavailableBackendError(
                "PaddleOCR PP-StructureV3 backend is unavailable. "
                f"Install it with: {PADDLE_INSTALL_GUIDANCE}"
            ) from error
        pipeline_type = getattr(paddleocr, "PPStructureV3", None)
        if pipeline_type is None:
            raise IncompatibleBackendError(
                "Installed PaddleOCR does not export PPStructureV3. "
                f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
            )
        try:
            version = importlib_metadata.version("paddleocr")
        except importlib_metadata.PackageNotFoundError:
            version = getattr(paddleocr, "__version__", None)
        try:
            self._pipeline = pipeline_type(
                device=self._device, **self._pipeline_options
            )
        except (TypeError, ValueError) as error:
            # The public constructor rejects unknown or invalid arguments
            # with ValueError ("Unknown argument: ...") and signature
            # mismatches with TypeError.
            raise IncompatibleBackendError(
                "Installed PaddleOCR rejected the PPStructureV3 constructor "
                f"options: {error}. Install a current compatible release "
                f"with: {PADDLE_INSTALL_GUIDANCE}"
            ) from error
        except RuntimeError as error:
            if _is_dependency_error(error):
                # paddleocr maps a missing PaddlePaddle runtime (paddlex
                # DependencyError) to RuntimeError during pipeline creation.
                raise UnavailableBackendError(
                    "PaddleOCR is installed but a required runtime dependency "
                    "such as PaddlePaddle is missing. "
                    f"Install it with: {PADDLE_INSTALL_GUIDANCE}"
                ) from error
            raise
        details, weights = self._collect_weights()
        self._metadata = BackendMetadata(
            name="paddleocr-ppstructurev3",
            version=str(version) if version is not None else None,
            device=self._device,
            details=details,
            weights=weights,
        )

    def _collect_weights(
        self,
    ) -> tuple[dict[str, MetadataValue], tuple[ModelWeight, ...]]:
        """Resolve configured submodel caches; misses stay explicit."""

        details = self._option_details()
        details.update(
            installed_package_versions(
                ("paddleocr", "paddlepaddle", "paddlex", "opencv-python")
            )
        )
        config = getattr(self._pipeline, "_merged_paddlex_config", None)
        if not isinstance(config, dict):
            details["weights_unresolved"] = (
                "pipeline exposes no merged PaddleX config with model names"
            )
            return details, ()
        details["resolved.text_recognition_model"] = paddlex_text_recognition_model(
            config
        )
        submodels = paddlex_submodels(config)
        if not submodels:
            details["weights_unresolved"] = (
                "pipeline exposes no merged PaddleX config with model names"
            )
            return details, ()
        resolved: list[ModelWeight] = []
        missing: list[str] = []
        for model_name, model_dir in sorted(submodels.items()):
            weight = paddlex_weight(model_name, model_dir)
            if weight is None:
                missing.append(model_name)
            else:
                resolved.append(weight)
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

        try:
            predictions = self._pipeline.predict(input=str(image))
        except (TypeError, ValueError) as error:
            raise IncompatibleBackendError(
                "Installed PaddleOCR rejected the PPStructureV3.predict "
                f"options: {error}. Install a current compatible release "
                f"with: {PADDLE_INSTALL_GUIDANCE}"
            ) from error
        prediction = _one_prediction(predictions)
        payload = getattr(prediction, "json", None)
        if not isinstance(payload, dict):
            raise IncompatibleBackendError(
                "PaddleOCR PP-StructureV3 result does not expose the documented json dictionary. "
                f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
            )
        if set(payload) == {"res"} and isinstance(payload["res"], dict):
            payload = payload["res"]

        has_parsing = "parsing_res_list" in payload
        has_ocr = "overall_ocr_res" in payload
        if not has_parsing and not has_ocr:
            raise IncompatibleBackendError(
                "PaddleOCR PP-StructureV3 JSON has neither parsing_res_list nor overall_ocr_res. "
                f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
            )
        parsing_regions = (
            _parsing_regions(
                payload["parsing_res_list"], width_px=width_px, height_px=height_px
            )
            if has_parsing
            else []
        )
        ocr_regions = (
            _ocr_regions(
                payload["overall_ocr_res"], width_px=width_px, height_px=height_px
            )
            if has_ocr
            else []
        )
        return build_page(
            page_index=page_index,
            document_id=document_id,
            source_image_sha256=source_image_sha256,
            width_px=width_px,
            height_px=height_px,
            raw_regions=_merge_regions(parsing_regions, ocr_regions),
            backend=self.metadata,
        )


# Public Paddle output may be a list or a lazy prediction iterator.
def _one_prediction(predictions: object) -> object:
    if isinstance(predictions, (str, bytes, dict)):
        raise IncompatibleBackendError(
            "PaddleOCR PP-StructureV3.predict did not return a prediction iterator. "
            f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
        )
    try:
        iterator = iter(predictions)  # type: ignore[arg-type]
        prediction = next(iterator)
    except (TypeError, StopIteration) as error:
        raise IncompatibleBackendError(
            "PaddleOCR PP-StructureV3.predict returned no page result. "
            f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
        ) from error
    try:
        next(iterator)
    except StopIteration:
        return prediction
    raise IncompatibleBackendError(
        "PaddleOCR returned multiple results for one image; pass a single rendered page image."
    )


def _sequence(value_: object, field: str) -> list[Any]:
    if isinstance(value_, _ArrayLike):
        value_ = value_.tolist()
    if not isinstance(value_, (list, tuple)):
        raise IncompatibleBackendError(
            f"PaddleOCR field {field} has an unsupported shape. "
            f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
        )
    return list(value_)


def _polygon_or_box(
    raw: object, *, width_px: int, height_px: int, field: str
) -> tuple[tuple[float, float], ...]:
    values = _sequence(raw, field)
    if len(values) == 4 and all(isinstance(item, (int, float)) for item in values):
        return normalize_box(values, width_px=width_px, height_px=height_px)
    points = [_sequence(point, field) for point in values]
    return normalize_polygon(points, width_px=width_px, height_px=height_px)


def _parsing_regions(
    blocks: object, *, width_px: int, height_px: int
) -> list[RawRegion]:
    parsed_blocks = _sequence(blocks, "parsing_res_list")
    regions: list[RawRegion] = []
    for index, block in enumerate(parsed_blocks):
        bbox = value(block, "block_bbox")
        content = value(block, "block_content")
        if bbox is None:
            raise IncompatibleBackendError(
                f"PaddleOCR parsing block {index} has no block_bbox. "
                f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
            )
        if not isinstance(content, str) or not content:
            continue
        order = value(block, "block_order")
        label = value(block, "block_label", "text")
        kind = (
            label.strip().lower().replace(" ", "_")
            if isinstance(label, str) and label.strip()
            else "text"
        )
        # PP-Structure may attach page-wide OCR text to an image/figure block.
        # Treating that block as a text region suppresses every precise
        # overall_ocr_res polygon and makes safe glyph masking impossible.
        if kind in _NON_TEXT_LAYOUT_KINDS:
            continue
        regions.append(
            RawRegion(
                polygon=_polygon_or_box(
                    bbox, width_px=width_px, height_px=height_px, field="block_bbox"
                ),
                text=content,
                # The documented parsing_res_list block schema has no
                # direction field, so orientation stays unknown.
                orientation="unknown",
                provider_order=order if isinstance(order, int) and order >= 0 else None,
                kind=kind,
            )
        )
    return regions


def _ocr_regions(raw_ocr: object, *, width_px: int, height_px: int) -> list[RawRegion]:
    if not isinstance(raw_ocr, dict):
        raise IncompatibleBackendError(
            "PaddleOCR overall_ocr_res is not a dictionary. "
            f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
        )
    polygons = _sequence(raw_ocr.get("rec_polys"), "rec_polys")
    texts = _sequence(raw_ocr.get("rec_texts"), "rec_texts")
    scores = _sequence(raw_ocr.get("rec_scores"), "rec_scores")
    if not (len(polygons) == len(texts) == len(scores)):
        raise IncompatibleBackendError(
            "PaddleOCR rec_polys, rec_texts, and rec_scores lengths differ. "
            f"Install a current compatible release with: {PADDLE_INSTALL_GUIDANCE}"
        )

    regions: list[RawRegion] = []
    for index, (polygon, text, score) in enumerate(
        zip(polygons, texts, scores, strict=True)
    ):
        if not isinstance(text, str):
            raise IncompatibleBackendError(f"PaddleOCR rec_texts[{index}] is not text")
        if not text.strip():
            continue
        regions.append(
            RawRegion(
                polygon=_polygon_or_box(
                    polygon, width_px=width_px, height_px=height_px, field="rec_polys"
                ),
                text=text,
                confidence=confidence(score),
                # Paddle exposes only a 0/1 rotation class for 0/180 degrees,
                # not horizontal-versus-vertical writing direction.
                orientation="unknown",
            )
        )
    return regions


def _merge_regions(
    parsing_regions: list[RawRegion], ocr_regions: list[RawRegion]
) -> list[RawRegion]:
    merged = list(parsing_regions)
    identities = {(region.polygon, region.text) for region in merged}
    for region in ocr_regions:
        identity = (region.polygon, region.text)
        if identity in identities or any(
            _parsing_region_contains_text(parsed, region) for parsed in parsing_regions
        ):
            continue
        identities.add(identity)
        merged.append(region)
    return merged


def _parsing_region_contains_text(
    parsing_region: RawRegion, ocr_region: RawRegion
) -> bool:
    parsing_text = "".join(parsing_region.text.split())
    ocr_text = "".join(ocr_region.text.split())
    if not ocr_text or ocr_text not in parsing_text:
        return False
    parse_left, parse_top, parse_right, parse_bottom = _bounds(parsing_region.polygon)
    ocr_left, ocr_top, ocr_right, ocr_bottom = _bounds(ocr_region.polygon)
    center_x = (ocr_left + ocr_right) / 2
    center_y = (ocr_top + ocr_bottom) / 2
    return (
        parse_left <= center_x <= parse_right and parse_top <= center_y <= parse_bottom
    )


def _bounds(
    polygon: tuple[tuple[float, float], ...],
) -> tuple[float, float, float, float]:
    xs = tuple(point[0] for point in polygon)
    ys = tuple(point[1] for point in polygon)
    return min(xs), min(ys), max(xs), max(ys)
