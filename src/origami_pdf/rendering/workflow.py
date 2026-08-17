from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader, PdfWriter

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import read_ocr_page
from origami_pdf.pdf import preflight_pdf
from origami_pdf.run import sha256_file
from origami_pdf.translation import TranslationArtifact

from .audit import AuditReport, AuditStatus, audit_pdf
from .cleanup import CleanupConfig, clean_page, cleanup_polygon_mask
from .models import (
    CleanupRegion,
    Disposition,
    NormalizedBox,
    NormalizedPolygon,
    ProtectedMarker,
    RegionDisposition,
    ResolvedTextPlacement,
    SourcePolygon,
    TextPlacement,
    normalized_box_pixel_bounds,
    normalized_box_polygon,
)
from .typeset import TypesetConfig, typeset_page

_JAPANESE_PATTERN = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
)
# A reviewed cleanup mask may only extend the OCR polygon it already contains,
# and only far enough to reach glyph pixels the detector clipped off. The widest
# repair a human has accepted reached 0.0205 normalized past one edge (a trailing
# glyph plus a four-pixel antialias margin), so the cap sits just above it.
_MAX_CLEANUP_OVERRIDE_EXPANSION = 0.025
_CLEANUP_OVERRIDE_TOLERANCE = 1e-9
# A reviewed exclusion protects source ink the cleanup mask would erase. It may
# reach just past that mask so the mask's antialiasing feather cannot nibble the
# protected edge, but never far enough to shield a neighbouring region's pixels.
_MAX_CLEANUP_EXCLUSION_MARGIN = 0.005
_MAX_MARKER_DIMENSION_PX = 48
_MARKER_GROWTH_MARGIN_PX = 16
_MARKER_SEARCH_PADDING_PX = _MAX_MARKER_DIMENSION_PX + _MARKER_GROWTH_MARGIN_PX
_MAX_SUPPLEMENTAL_CLEANUP_AREA = 0.01
_MAX_SUPPLEMENTAL_CLEANUP_DISTANCE = 0.2


class PageProofArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[5] = 5
    document_id: Sha256
    source_image_sha256: Sha256
    output_pdf_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    cleaned_image: str
    output_pdf: str
    source_reference_pdf: str
    placements: tuple[ResolvedTextPlacement, ...]
    dispositions: tuple[RegionDisposition, ...]
    audit: AuditReport


class ProofAuditError(RuntimeError):
    """Raised after a non-passing proof and its audit evidence are persisted."""

    def __init__(self, artifact: PageProofArtifact, artifact_path: Path) -> None:
        self.artifact = artifact
        self.artifact_path = artifact_path
        super().__init__(
            f"proof audit status is {artifact.audit.status}; "
            f"evidence persisted at {artifact_path}"
        )


#: The only audit tolerances a run may configure. Every other audit threshold is
#: a fixed acceptance floor, so an unknown key is a configuration error rather
#: than a silently ignored setting.
_CONFIGURABLE_AUDIT_TOLERANCES = frozenset(
    {"box_tolerance_pt", "minimum_font_size_pt", "minimum_text_contrast_ratio"}
)


def _resolved_audit_tolerances(
    tolerances: Mapping[str, float] | None,
) -> Mapping[str, float]:
    """Validate one configured tolerance mapping against the supported keys."""

    if not tolerances:
        return {}
    unknown = sorted(set(tolerances) - _CONFIGURABLE_AUDIT_TOLERANCES)
    if unknown:
        raise ValueError(f"unsupported audit tolerances: {unknown}")
    minimum_font_size_pt = tolerances.get("minimum_font_size_pt")
    if minimum_font_size_pt is not None and minimum_font_size_pt < 6.0:
        raise ValueError("minimum_font_size_pt must be at least the 6 pt floor")
    minimum_text_contrast_ratio = tolerances.get("minimum_text_contrast_ratio")
    if minimum_text_contrast_ratio is not None and minimum_text_contrast_ratio < 4.5:
        raise ValueError("minimum_text_contrast_ratio must be at least the 4.5:1 floor")
    box_tolerance_pt = tolerances.get("box_tolerance_pt")
    if box_tolerance_pt is not None and box_tolerance_pt < 0.0:
        raise ValueError("box_tolerance_pt must not be negative")
    return dict(tolerances)


def render_page_proof(
    source_pdf: Path,
    source_image: Path,
    ocr_json: Path,
    translation_json: Path,
    output_pdf: Path,
    *,
    artifact_json: Path | None = None,
    bundle_dir: Path | None = None,
    post_clean_ocr_json: Path | None = None,
    typeset_config: TypesetConfig | None = None,
    cleanup_config: CleanupConfig | None = None,
    audit_tolerances: Mapping[str, float] | None = None,
    placement_overrides: Mapping[str, NormalizedBox] | None = None,
    placement_orientation_overrides: (
        Mapping[str, Literal["horizontal", "vertical"]] | None
    ) = None,
    cleanup_overrides: Mapping[str, NormalizedBox] | None = None,
    cleanup_exclusions: Mapping[str, Sequence[NormalizedBox]] | None = None,
    marker_cleanup_overrides: Mapping[str, Sequence[NormalizedBox]] | None = None,
    supplemental_cleanup_overrides: (
        Mapping[str, Sequence[NormalizedBox]] | None
    ) = None,
) -> PageProofArtifact:
    """Clean, typeset, and audit one translated page against its source geometry."""

    ocr_page = read_ocr_page(Path(ocr_json))
    translation = TranslationArtifact.model_validate_json(
        Path(translation_json).read_text(encoding="utf-8")
    )
    source_document_id = sha256_file(Path(source_pdf))
    source_image_sha256 = sha256_file(Path(source_image))
    identity_mismatches: list[str] = []
    if ocr_page.document_id != source_document_id:
        identity_mismatches.append("OCR document_id does not match source PDF")
    if translation.document_id != source_document_id:
        identity_mismatches.append("translation document_id does not match source PDF")
    if ocr_page.source_image_sha256 != source_image_sha256:
        identity_mismatches.append(
            "OCR source_image_sha256 does not match source image"
        )
    if translation.source_image_sha256 != source_image_sha256:
        identity_mismatches.append(
            "translation source_image_sha256 does not match source image"
        )
    if identity_mismatches:
        raise ValueError("identity mismatch: " + "; ".join(identity_mismatches))
    with Image.open(source_image) as source_opened:
        source_opened.load()
        source_rgb = source_opened.convert("RGB")
        source_image_size = source_rgb.size
        source_pixels = np.asarray(source_rgb, dtype=np.uint8)
    if source_image_size != (ocr_page.width_px, ocr_page.height_px):
        raise ValueError(
            "source image dimensions do not match OCR canonical dimensions: "
            f"{source_image_size} != {(ocr_page.width_px, ocr_page.height_px)}"
        )
    if translation.page_index != ocr_page.page_index:
        raise ValueError("translation and OCR page indexes do not match")

    source_regions = tuple(
        SourcePolygon.from_region(region) for region in ocr_page.regions
    )
    result_by_region = {
        result.region_id: result for result in translation.result.results
    }
    requested_ids = {region.region_id for region in ocr_page.regions}
    if set(result_by_region) != requested_ids:
        missing = sorted(requested_ids - set(result_by_region))
        extra = sorted(set(result_by_region) - requested_ids)
        raise ValueError(
            f"translation/OCR region mismatch: missing={missing}, extra={extra}"
        )
    overrides = dict(placement_overrides or {})
    unexpected_overrides = sorted(set(overrides) - requested_ids)
    if unexpected_overrides:
        raise ValueError(
            f"placement overrides reference unknown regions: {unexpected_overrides}"
        )
    orientation_overrides = dict(placement_orientation_overrides or {})
    unexpected_orientation_overrides = sorted(
        set(orientation_overrides) - requested_ids
    )
    if unexpected_orientation_overrides:
        raise ValueError(
            "placement orientation overrides reference unknown regions: "
            f"{unexpected_orientation_overrides}"
        )
    cleanup_boxes = dict(cleanup_overrides or {})
    unexpected_cleanup_overrides = sorted(set(cleanup_boxes) - requested_ids)
    if unexpected_cleanup_overrides:
        raise ValueError(
            "cleanup overrides reference unknown regions: "
            f"{unexpected_cleanup_overrides}"
        )
    exclusion_boxes = {
        region_id: tuple(boxes)
        for region_id, boxes in (cleanup_exclusions or {}).items()
    }
    unexpected_cleanup_exclusions = sorted(set(exclusion_boxes) - requested_ids)
    if unexpected_cleanup_exclusions:
        raise ValueError(
            "cleanup exclusions reference unknown regions: "
            f"{unexpected_cleanup_exclusions}"
        )
    empty_cleanup_exclusions = sorted(
        region_id for region_id, boxes in exclusion_boxes.items() if not boxes
    )
    if empty_cleanup_exclusions:
        raise ValueError(
            "cleanup exclusions must name at least one box per region: "
            f"{empty_cleanup_exclusions}"
        )
    marker_window_boxes = {
        region_id: tuple(boxes)
        for region_id, boxes in (marker_cleanup_overrides or {}).items()
    }
    unexpected_marker_cleanup = sorted(set(marker_window_boxes) - requested_ids)
    if unexpected_marker_cleanup:
        raise ValueError(
            "marker cleanup overrides reference unknown regions: "
            f"{unexpected_marker_cleanup}"
        )
    empty_marker_cleanup = sorted(
        region_id for region_id, boxes in marker_window_boxes.items() if not boxes
    )
    if empty_marker_cleanup:
        raise ValueError(
            "marker cleanup overrides must name at least one box per region: "
            f"{empty_marker_cleanup}"
        )
    supplemental_cleanup_boxes = {
        region_id: tuple(boxes)
        for region_id, boxes in (supplemental_cleanup_overrides or {}).items()
    }
    unexpected_supplemental_cleanup = sorted(
        set(supplemental_cleanup_boxes) - requested_ids
    )
    if unexpected_supplemental_cleanup:
        raise ValueError(
            "supplemental cleanup overrides reference unknown owner regions: "
            f"{unexpected_supplemental_cleanup}"
        )
    empty_supplemental_cleanup = sorted(
        region_id
        for region_id, boxes in supplemental_cleanup_boxes.items()
        if not boxes
    )
    if empty_supplemental_cleanup:
        raise ValueError(
            "supplemental cleanup overrides must name at least one box per owner: "
            f"{empty_supplemental_cleanup}"
        )
    source_bounds_by_region = {
        region.region_id: region.polygon.bounds for region in source_regions
    }

    japanese_region_ids = {
        region.region_id
        for region in ocr_page.regions
        if _JAPANESE_PATTERN.search(region.text)
    }
    if not japanese_region_ids:
        raise ValueError("OCR page contains no Japanese regions to replace")

    placements_list: list[TextPlacement] = []
    translated_source_regions_list: list[SourcePolygon] = []
    cleanup_regions_list: list[CleanupRegion] = []
    dispositions_list: list[RegionDisposition] = []
    applied_cleanup_override_ids: set[str] = set()
    applied_cleanup_exclusion_ids: set[str] = set()
    applied_marker_cleanup_ids: set[str] = set()
    excluded_source_regions_list: list[SourcePolygon] = []
    for region in ocr_page.regions:
        result = result_by_region[region.region_id]
        review = getattr(result, "review", None)
        review_status = getattr(review, "status", None)
        if getattr(result, "needs_review", False) or review_status == "needs_review":
            raise ValueError(
                f"translation for region {region.region_id!r} needs review"
            )
        if review_status == "false_positive":
            evidence = "; ".join(
                str(finding.message) for finding in getattr(review, "findings", ())
            )
            dispositions_list.append(
                RegionDisposition(
                    region_id=region.region_id,
                    page_index=ocr_page.page_index,
                    disposition=Disposition.FALSE_POSITIVE,
                    evidence=evidence,
                )
            )
            continue
        if region.region_id in japanese_region_ids:
            placement = TextPlacement.from_models(region, result)
            source_region = SourcePolygon.from_region(region)
            replacement_box_override = overrides.get(region.region_id)
            marker = _detect_protected_marker(
                source_pixels,
                source_region,
                source_text=region.text,
                english=placement.english,
            )
            if marker is not None:
                if marker.evidence == "matched_token":
                    if marker.token is None:
                        raise ValueError("matched marker token evidence is missing")
                    if marker.edge == "leading":
                        english = placement.english.removeprefix(marker.token).strip()
                    else:
                        english = placement.english.removesuffix(marker.token).strip()
                    placement = placement.model_copy(update={"english": english})
                placement_update: dict[str, object] = {
                    "protected_marker": marker,
                }
                if replacement_box_override is None:
                    placement_update["alignment"] = (
                        "right" if marker.edge == "trailing" else "left"
                    )
                placement = placement.model_copy(update=placement_update)
            if replacement_box_override is not None:
                placement = placement.model_copy(
                    update={
                        "replacement_box_override": replacement_box_override,
                    }
                )
            orientation_override = orientation_overrides.get(region.region_id)
            if orientation_override is not None:
                placement = placement.model_copy(
                    update={"orientation": orientation_override}
                )
            placements_list.append(placement)
            translated_source_regions_list.append(source_region)
            cleanup_box = cleanup_boxes.get(region.region_id)
            cleanup_polygon = source_region.polygon
            if cleanup_box is not None:
                _validate_cleanup_override(
                    source_region,
                    cleanup_box,
                    other_bounds={
                        other_id: bounds
                        for other_id, bounds in source_bounds_by_region.items()
                        if other_id != source_region.region_id
                    },
                    marker=marker,
                )
                cleanup_polygon = normalized_box_polygon(cleanup_box)
                applied_cleanup_override_ids.add(source_region.region_id)
            reviewed_exclusions = exclusion_boxes.get(source_region.region_id, ())
            if reviewed_exclusions:
                _validate_cleanup_exclusions(
                    source_region,
                    reviewed_exclusions,
                    cleanup_polygon=cleanup_polygon,
                    other_bounds={
                        other_id: bounds
                        for other_id, bounds in source_bounds_by_region.items()
                        if other_id != source_region.region_id
                    },
                )
                applied_cleanup_exclusion_ids.add(source_region.region_id)
                excluded_source_regions_list.extend(
                    SourcePolygon(
                        region_id=(
                            f"{source_region.region_id}#cleanup-exclusion-{index}"
                        ),
                        page_index=source_region.page_index,
                        polygon=normalized_box_polygon(box),
                    )
                    for index, box in enumerate(reviewed_exclusions, start=1)
                )
            reviewed_marker_windows = marker_window_boxes.get(
                source_region.region_id, ()
            )
            if reviewed_marker_windows:
                _validate_marker_cleanup_windows(
                    source_region,
                    reviewed_marker_windows,
                    cleanup_polygon=cleanup_polygon,
                    marker=marker,
                    reviewed_exclusions=reviewed_exclusions,
                    image_size=source_image_size,
                )
                applied_marker_cleanup_ids.add(source_region.region_id)
            cleanup_regions_list.append(
                CleanupRegion(
                    region_id=source_region.region_id,
                    page_index=source_region.page_index,
                    polygon=cleanup_polygon,
                    excluded_boxes=(
                        ((marker.box,) if marker is not None else ())
                        + reviewed_exclusions
                    ),
                    reinclude_boxes=reviewed_marker_windows,
                )
            )
            dispositions_list.append(
                RegionDisposition.from_placement(
                    placement,
                    page_index=ocr_page.page_index,
                )
            )
            continue
        dispositions_list.append(
            RegionDisposition(
                region_id=region.region_id,
                page_index=ocr_page.page_index,
                disposition=Disposition.PRESERVED,
            )
        )
    applied_override_ids = {
        placement.region_id
        for placement in placements_list
        if placement.replacement_box_override is not None
    }
    unapplied_overrides = sorted(set(overrides) - applied_override_ids)
    if unapplied_overrides:
        raise ValueError(
            "placement overrides require translated Japanese regions: "
            f"{unapplied_overrides}"
        )
    applied_orientation_override_ids = {
        placement.region_id
        for placement in placements_list
        if placement.region_id in orientation_overrides
    }
    unapplied_orientation_overrides = sorted(
        set(orientation_overrides) - applied_orientation_override_ids
    )
    if unapplied_orientation_overrides:
        raise ValueError(
            "placement orientation overrides require translated Japanese regions: "
            f"{unapplied_orientation_overrides}"
        )
    unapplied_cleanup_overrides = sorted(
        set(cleanup_boxes) - applied_cleanup_override_ids
    )
    if unapplied_cleanup_overrides:
        raise ValueError(
            "cleanup overrides require translated Japanese regions: "
            f"{unapplied_cleanup_overrides}"
        )
    unapplied_cleanup_exclusions = sorted(
        set(exclusion_boxes) - applied_cleanup_exclusion_ids
    )
    if unapplied_cleanup_exclusions:
        raise ValueError(
            "cleanup exclusions require translated Japanese regions: "
            f"{unapplied_cleanup_exclusions}"
        )
    unapplied_marker_cleanup = sorted(
        set(marker_window_boxes) - applied_marker_cleanup_ids
    )
    if unapplied_marker_cleanup:
        raise ValueError(
            "marker cleanup overrides require translated Japanese regions: "
            f"{unapplied_marker_cleanup}"
        )
    translated_region_ids = {
        region.region_id for region in translated_source_regions_list
    }
    for owner_region_id, boxes in supplemental_cleanup_boxes.items():
        if owner_region_id not in translated_region_ids:
            raise ValueError(
                "supplemental cleanup overrides require translated Japanese owner "
                f"regions: {owner_region_id!r}"
            )
        owner_bounds = source_bounds_by_region[owner_region_id]
        for index, box in enumerate(boxes, start=1):
            if (box.right - box.left) * (
                box.bottom - box.top
            ) > _MAX_SUPPLEMENTAL_CLEANUP_AREA:
                raise ValueError(
                    f"supplemental cleanup for region {owner_region_id!r} #{index} "
                    f"exceeds maximum normalized area "
                    f"{_MAX_SUPPLEMENTAL_CLEANUP_AREA}"
                )
            horizontal_gap = max(
                owner_bounds[0] - box.right,
                box.left - owner_bounds[2],
                0.0,
            )
            vertical_gap = max(
                owner_bounds[1] - box.bottom,
                box.top - owner_bounds[3],
                0.0,
            )
            if (
                horizontal_gap > _MAX_SUPPLEMENTAL_CLEANUP_DISTANCE
                or vertical_gap > _MAX_SUPPLEMENTAL_CLEANUP_DISTANCE
            ):
                raise ValueError(
                    f"supplemental cleanup for region {owner_region_id!r} #{index} "
                    "is too far from its translated owner"
                )
            unsafe_overlaps = sorted(
                region_id
                for region_id, bounds in source_bounds_by_region.items()
                if region_id != owner_region_id
                and _box_overlaps_bounds(box, bounds)
                and getattr(
                    getattr(result_by_region[region_id], "review", None),
                    "status",
                    None,
                )
                != "false_positive"
            )
            if unsafe_overlaps:
                raise ValueError(
                    f"supplemental cleanup for region {owner_region_id!r} #{index} "
                    f"overlaps non-false-positive OCR regions: {unsafe_overlaps}"
                )
            cleanup_regions_list.append(
                CleanupRegion(
                    region_id=(f"{owner_region_id}#supplemental-cleanup-{index}"),
                    page_index=ocr_page.page_index,
                    polygon=normalized_box_polygon(box),
                )
            )
    placements = tuple(placements_list)
    translated_source_regions = tuple(translated_source_regions_list)
    dispositions = tuple(dispositions_list)
    cleanup_regions = tuple(cleanup_regions_list)
    translated_region_ids = {region.region_id for region in translated_source_regions}
    protected_source_regions = tuple(
        region
        for region in source_regions
        if region.region_id not in translated_region_ids
    ) + tuple(excluded_source_regions_list)

    destination = Path(output_pdf)
    if destination.suffix.lower() != ".pdf":
        raise ValueError("page proof output must be a PDF")
    proof_bundle = Path(bundle_dir) if bundle_dir is not None else destination.parent
    cleaned_image = proof_bundle / f"{destination.stem}.cleaned.png"
    reference_pdf = proof_bundle / f"{destination.stem}.source.pdf"
    artifact_destination = (
        Path(artifact_json)
        if artifact_json is not None
        else proof_bundle / f"{destination.stem}.json"
    )
    input_paths = {
        Path(path).resolve()
        for path in (
            source_pdf,
            source_image,
            ocr_json,
            translation_json,
            post_clean_ocr_json,
        )
        if path is not None
    }
    generated_paths = {
        path.resolve()
        for path in (destination, cleaned_image, reference_pdf, artifact_destination)
    }
    if len(generated_paths) != 4:
        raise ValueError("page proof output paths must be distinct")
    collisions = sorted(str(path) for path in input_paths & generated_paths)
    if collisions:
        raise ValueError(f"page proof outputs would overwrite inputs: {collisions}")
    proof_bundle.mkdir(parents=True, exist_ok=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    artifact_destination.parent.mkdir(parents=True, exist_ok=True)

    preflight = preflight_pdf(Path(source_pdf))
    if ocr_page.page_index >= preflight.page_count:
        raise ValueError("OCR page index is outside the source PDF")
    page_box = preflight.pages[ocr_page.page_index]
    geometry_errors: list[str] = []
    if page_box.rotation != 0:
        geometry_errors.append(f"rotation {page_box.rotation} is unsupported")
    if page_box.user_unit != 1.0:
        geometry_errors.append(f"UserUnit {page_box.user_unit:g} is unsupported")
    if page_box.media_box != page_box.crop_box:
        geometry_errors.append("differing media and crop boxes are unsupported")
    if any(value != 0.0 for value in (*page_box.media_box[:2], *page_box.crop_box[:2])):
        geometry_errors.append("nonzero media/crop box origins are unsupported")
    if geometry_errors:
        raise ValueError(
            f"unsupported proof geometry on page {ocr_page.page_index + 1}: "
            + "; ".join(geometry_errors)
        )
    clean_page(
        source_image,
        cleanup_regions,
        cleaned_image,
        config=cleanup_config,
    )
    _write_single_page_reference(Path(source_pdf), ocr_page.page_index, reference_pdf)
    resolved_typeset_config = typeset_config or TypesetConfig()
    typeset_result = typeset_page(
        source_image,
        cleaned_image,
        placements,
        destination,
        page_box.width_pt,
        page_box.height_pt,
        source_reference_pdf=reference_pdf,
        cleanup_regions=cleanup_regions,
        protected_regions=protected_source_regions,
        config=resolved_typeset_config,
    )
    if (
        sha256_file(Path(source_pdf)) != source_document_id
        or sha256_file(Path(source_image)) != source_image_sha256
    ):
        raise ValueError("source PDF or source image changed during proof rendering")
    audited_output_sha256 = sha256_file(destination)
    resolved_tolerances = _resolved_audit_tolerances(audit_tolerances)
    audit = audit_pdf(
        reference_pdf,
        destination,
        dispositions,
        typeset_result.placements,
        source_regions=source_regions,
        source_image=source_image,
        cleanup_regions=cleanup_regions,
        replacement_boxes=tuple(
            placement.replacement_box for placement in typeset_result.placements
        ),
        protected_regions=protected_source_regions,
        raster_ocr_json=post_clean_ocr_json,
        raster_document_id=audited_output_sha256,
        raster_page_index=0,
        raster_width_px=ocr_page.width_px,
        raster_height_px=ocr_page.height_px,
        minimum_font_size_pt=max(
            6.0,
            resolved_typeset_config.minimum_font_size_pt,
            resolved_tolerances.get("minimum_font_size_pt", 6.0),
        ),
        minimum_text_contrast_ratio=resolved_tolerances.get(
            "minimum_text_contrast_ratio", 4.5
        ),
        box_tolerance_pt=resolved_tolerances.get("box_tolerance_pt", 0.01),
    )
    if (
        sha256_file(Path(source_pdf)) != source_document_id
        or sha256_file(Path(source_image)) != source_image_sha256
    ):
        raise ValueError("source PDF or source image changed during proof audit")
    if sha256_file(destination) != audited_output_sha256:
        raise ValueError("output PDF changed during proof audit")
    artifact = PageProofArtifact(
        document_id=source_document_id,
        source_image_sha256=source_image_sha256,
        page_index=ocr_page.page_index,
        output_pdf_sha256=audited_output_sha256,
        cleaned_image=str(cleaned_image),
        output_pdf=str(destination),
        source_reference_pdf=str(reference_pdf),
        placements=typeset_result.placements,
        dispositions=dispositions,
        audit=audit,
    )
    atomic_write_json(artifact_destination, artifact)
    if audit.status is not AuditStatus.PASS:
        raise ProofAuditError(artifact, artifact_destination)
    return artifact


def _validate_cleanup_override(
    region: SourcePolygon,
    box: NormalizedBox,
    *,
    other_bounds: Mapping[str, tuple[float, float, float, float]],
    marker: ProtectedMarker | None,
) -> None:
    """Reject a reviewed cleanup mask that could erase pixels it does not own."""

    label = f"cleanup override for region {region.region_id!r}"
    outside = [
        (point.x, point.y)
        for point in region.polygon.points
        if not (
            box.left - _CLEANUP_OVERRIDE_TOLERANCE
            <= point.x
            <= box.right + _CLEANUP_OVERRIDE_TOLERANCE
            and box.top - _CLEANUP_OVERRIDE_TOLERANCE
            <= point.y
            <= box.bottom + _CLEANUP_OVERRIDE_TOLERANCE
        )
    ]
    if outside:
        raise ValueError(
            f"{label} does not contain its original OCR polygon points: {outside}"
        )
    left, top, right, bottom = region.polygon.bounds
    excessive = sorted(
        f"{edge} by {amount:.4f}"
        for edge, amount in (
            ("left", left - box.left),
            ("top", top - box.top),
            ("right", box.right - right),
            ("bottom", box.bottom - bottom),
        )
        if amount > _MAX_CLEANUP_OVERRIDE_EXPANSION + _CLEANUP_OVERRIDE_TOLERANCE
    )
    if excessive:
        raise ValueError(
            f"{label} expands the original OCR polygon by more than "
            f"{_MAX_CLEANUP_OVERRIDE_EXPANSION:g} normalized: " + ", ".join(excessive)
        )
    overlapped = sorted(
        other_id
        for other_id, bounds in other_bounds.items()
        if _box_overlaps_bounds(box, bounds)
    )
    if overlapped:
        raise ValueError(f"{label} overlaps other OCR regions: {overlapped}")
    if marker is not None and _box_overlaps_bounds(
        box,
        (marker.box.left, marker.box.top, marker.box.right, marker.box.bottom),
    ):
        raise ValueError(f"{label} overlaps its region's detected protected marker")


def _validate_cleanup_exclusions(
    region: SourcePolygon,
    boxes: Sequence[NormalizedBox],
    *,
    cleanup_polygon: NormalizedPolygon,
    other_bounds: Mapping[str, tuple[float, float, float, float]],
) -> None:
    """Reject a reviewed exclusion that protects pixels its region does not own.

    An exclusion only preserves source pixels. It must therefore intersect the
    exact mask that would otherwise erase them, and may reach past that mask by
    at most one antialiasing margin so the cleanup feather cannot nibble the
    protected ink. It must never reach another region.
    """

    label = f"cleanup exclusion for region {region.region_id!r}"
    left, top, right, bottom = cleanup_polygon.bounds
    for index, box in enumerate(boxes, start=1):
        if not _box_overlaps_bounds(box, (left, top, right, bottom)):
            raise ValueError(
                f"{label} #{index} does not intersect its effective cleanup polygon"
            )
        excessive = sorted(
            f"{edge} by {amount:.4f}"
            for edge, amount in (
                ("left", left - box.left),
                ("top", top - box.top),
                ("right", box.right - right),
                ("bottom", box.bottom - bottom),
            )
            if amount > _MAX_CLEANUP_EXCLUSION_MARGIN + _CLEANUP_OVERRIDE_TOLERANCE
        )
        if excessive:
            raise ValueError(
                f"{label} #{index} extends more than "
                f"{_MAX_CLEANUP_EXCLUSION_MARGIN:g} normalized beyond its effective "
                "cleanup polygon: " + ", ".join(excessive)
            )
        overlapped = sorted(
            other_id
            for other_id, bounds in other_bounds.items()
            if _box_overlaps_bounds(box, bounds)
        )
        if overlapped:
            raise ValueError(
                f"{label} #{index} overlaps other OCR regions: {overlapped}"
            )
    for first_index, first in enumerate(boxes, start=1):
        for second_index, second in enumerate(
            boxes[first_index:], start=first_index + 1
        ):
            if _box_overlaps_bounds(
                first, (second.left, second.top, second.right, second.bottom)
            ):
                raise ValueError(
                    f"{label} #{first_index} overlaps exclusion #{second_index}"
                )


def _validate_marker_cleanup_windows(
    region: SourcePolygon,
    boxes: Sequence[NormalizedBox],
    *,
    cleanup_polygon: NormalizedPolygon,
    marker: ProtectedMarker | None,
    reviewed_exclusions: Sequence[NormalizedBox],
    image_size: tuple[int, int],
) -> None:
    """Reject a reviewed marker cleanup window that could erase protected ink.

    A window re-enables the base cleanup mask inside the padding that protects one
    marker this stage inferred from the source pixels. It is therefore checked in
    exact image geometry: every restored pixel must be one the padding removed from
    a mask this region already owned, never a marker component pixel, and never a
    pixel some other reviewed decision ordered preserved.
    """

    label = f"marker cleanup window for region {region.region_id!r}"
    if marker is None or marker.evidence != "image_inferred":
        raise ValueError(
            f"{label} requires a protected marker this page inferred from its own "
            "source pixels"
        )
    base = (
        np.asarray(cleanup_polygon_mask(image_size, cleanup_polygon), dtype=np.uint8)
        > 0
    )
    component = marker.component_bbox_px
    padding = normalized_box_pixel_bounds(image_size, marker.box)
    protected = np.zeros(base.shape, dtype=bool)
    protected[padding[1] : padding[3], padding[0] : padding[2]] = True
    exclusion_bounds = [
        normalized_box_pixel_bounds(image_size, box) for box in reviewed_exclusions
    ]
    window_bounds: list[tuple[int, int, int, int]] = []
    for index, box in enumerate(boxes, start=1):
        bounds = normalized_box_pixel_bounds(image_size, box)
        if _pixel_boxes_intersect(bounds, component):
            raise ValueError(
                f"{label} #{index} at {bounds} overlaps the exact marker component "
                f"pixels {component}"
            )
        if not _pixel_boxes_intersect(bounds, padding):
            raise ValueError(
                f"{label} #{index} at {bounds} does not reach its region's detected "
                f"protected marker box {padding}"
            )
        for exclusion_index, exclusion in enumerate(exclusion_bounds, start=1):
            if _pixel_boxes_intersect(bounds, exclusion):
                raise ValueError(
                    f"{label} #{index} overlaps reviewed cleanup exclusion "
                    f"#{exclusion_index} at {exclusion}"
                )
        for other_index, other in enumerate(window_bounds, start=1):
            if _pixel_boxes_intersect(bounds, other):
                raise ValueError(f"{label} #{index} overlaps window #{other_index}")
        window = np.zeros(base.shape, dtype=bool)
        window[bounds[1] : bounds[3], bounds[0] : bounds[2]] = True
        outside = window & ~base
        if outside.any():
            raise ValueError(
                f"{label} #{index} reaches outside its effective cleanup polygon at "
                f"{_mask_pixel_bounds(outside)}"
            )
        restored = window & base
        if not restored.any():
            raise ValueError(f"{label} #{index} restores no cleanup pixels")
        beyond = restored & ~protected
        if beyond.any():
            raise ValueError(
                f"{label} #{index} restores pixels the protected marker never "
                f"removed at {_mask_pixel_bounds(beyond)}"
            )
        window_bounds.append(bounds)


def _pixel_boxes_intersect(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> bool:
    """Compare two half-open pixel boxes, so touching edges never intersect."""

    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _mask_pixel_bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _box_overlaps_bounds(
    box: NormalizedBox, bounds: tuple[float, float, float, float]
) -> bool:
    left, top, right, bottom = bounds
    return (
        box.left < right - _CLEANUP_OVERRIDE_TOLERANCE
        and left < box.right - _CLEANUP_OVERRIDE_TOLERANCE
        and box.top < bottom - _CLEANUP_OVERRIDE_TOLERANCE
        and top < box.bottom - _CLEANUP_OVERRIDE_TOLERANCE
    )


def _detect_protected_marker(
    source_pixels: np.ndarray,
    region: SourcePolygon,
    *,
    source_text: str,
    english: str,
) -> ProtectedMarker | None:
    source_stripped = source_text.strip()
    english_stripped = english.strip()
    matched_token: Literal["◀", "▶"] | None = None
    matched_edge: Literal["leading", "trailing"] | None = None
    for edge in ("leading", "trailing"):
        source_token = source_stripped[0] if edge == "leading" else source_stripped[-1]
        english_token = (
            english_stripped[0] if edge == "leading" else english_stripped[-1]
        )
        if source_token == "◀" and english_token == "◀":
            matched_token = "◀"
            matched_edge = edge
            break
        if source_token == "▶" and english_token == "▶":
            matched_token = "▶"
            matched_edge = edge
            break

    height, width = source_pixels.shape[:2]
    bounds = region.polygon.bounds
    region_left = round(bounds[0] * (width - 1))
    region_top = round(bounds[1] * (height - 1))
    region_right = round(bounds[2] * (width - 1)) + 1
    region_bottom = round(bounds[3] * (height - 1)) + 1
    search_padding = _MARKER_SEARCH_PADDING_PX
    left = max(0, region_left - search_padding)
    top = max(0, region_top - search_padding)
    right = min(width, region_right + search_padding)
    bottom = min(height, region_bottom + search_padding)
    crop = source_pixels[top:bottom, left:right]
    saturation = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(np.int16)
    saturated = saturation >= 40
    components = _connected_components(saturated)
    candidates: list[
        tuple[
            Literal["leading", "trailing"],
            tuple[int, int, int, int],
            list[tuple[int, int]],
        ]
    ] = []
    edge_span = max(4, round((region_right - region_left) * 0.2))
    for component in components:
        if not 8 <= len(component) <= 500:
            continue
        xs = [point[0] + left for point in component]
        ys = [point[1] + top for point in component]
        component_box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
        component_width = component_box[2] - component_box[0]
        component_height = component_box[3] - component_box[1]
        if (
            component_width < 4
            or component_height < 4
            or component_width > _MAX_MARKER_DIMENSION_PX
            or component_height > _MAX_MARKER_DIMENSION_PX
        ):
            continue
        edge: Literal["leading", "trailing"] | None = None
        if component_box[2] <= region_left + edge_span:
            edge = "leading"
        elif component_box[0] >= region_right - edge_span:
            edge = "trailing"
        if edge is not None:
            candidates.append((edge, component_box, component))

    evidence: Literal["matched_token", "image_inferred"]
    if matched_edge is not None:
        candidates = [
            candidate
            for candidate in candidates
            if candidate[0] == matched_edge
            and candidate[1][3] > region_top
            and candidate[1][1] < region_bottom
        ]
        evidence = "matched_token"
    else:
        candidates = [
            candidate
            for candidate in candidates
            if candidate[1][3] > region_top
            and candidate[1][1] < region_bottom
            and (
                (candidate[0] == "leading" and candidate[1][0] <= region_left)
                or (candidate[0] == "trailing" and candidate[1][2] >= region_right)
            )
        ]
        evidence = "image_inferred"

    classified_candidates: list[
        tuple[
            Literal["leading", "trailing"],
            list[tuple[int, int]],
            list[tuple[int, int]],
            Literal["left_triangle", "right_triangle"],
            tuple[int, int, int, int],
        ]
    ] = []
    expected_shape = (
        "left_triangle"
        if matched_token == "◀"
        else "right_triangle"
        if matched_token == "▶"
        else None
    )
    bounded_growth = False
    for edge, _, saturated_core in candidates:
        try:
            component = _grow_marker_component(crop, saturated_core)
        except ValueError:
            if matched_edge is not None:
                bounded_growth = True
            continue
        shape = _classify_marker_shape(component)
        if shape == "unclassified" or (
            expected_shape is not None and shape != expected_shape
        ):
            continue
        grown_xs = [point[0] + left for point in component]
        grown_ys = [point[1] + top for point in component]
        component_box = (
            min(grown_xs),
            min(grown_ys),
            max(grown_xs) + 1,
            max(grown_ys) + 1,
        )
        if (
            component_box[2] - component_box[0] > 48
            or component_box[3] - component_box[1] > 48
        ):
            continue
        classified_candidates.append(
            (edge, saturated_core, component, shape, component_box)
        )

    if matched_edge is not None and (bounded_growth or len(classified_candidates) != 1):
        assert expected_shape is not None
        classified_candidates = _detect_matched_marker_fallback(
            crop,
            crop_left=left,
            crop_top=top,
            region_left=region_left,
            region_top=region_top,
            region_right=region_right,
            region_bottom=region_bottom,
            edge=matched_edge,
            expected_shape=expected_shape,
            edge_span=edge_span,
        )
        if len(classified_candidates) != 1:
            raise ValueError(
                f"region {region.region_id!r} has ambiguous or missing saturated "
                f"component and no unique dark/local-contrast fallback for matched "
                f"marker {matched_token!r}"
            )
    if not classified_candidates:
        return None
    if len(classified_candidates) != 1:
        return None

    edge, seed_core, component, shape, component_box = classified_candidates[0]
    core_pixels = np.asarray([crop[y, x] for x, y in seed_core], dtype=np.uint8)
    component_rgb = tuple(
        round(value) for value in np.median(core_pixels.astype(np.int16), axis=0)
    )
    core_saturation = core_pixels.max(axis=1).astype(np.int16) - core_pixels.min(
        axis=1
    ).astype(np.int16)
    safe_padding = 2
    box = NormalizedBox(
        left=max(0, component_box[0] - safe_padding) / width,
        top=max(0, component_box[1] - safe_padding) / height,
        right=min(width, component_box[2] + safe_padding) / width,
        bottom=min(height, component_box[3] + safe_padding) / height,
    )
    return ProtectedMarker(
        token=matched_token,
        edge=edge,
        box=box,
        component_bbox_px=component_box,
        component_rgb=component_rgb,
        saturated_pixel_count=int(np.count_nonzero(core_saturation >= 40)),
        component_pixel_count=len(component),
        shape=shape,
        evidence=evidence,
    )


def _detect_matched_marker_fallback(
    crop: np.ndarray,
    *,
    crop_left: int,
    crop_top: int,
    region_left: int,
    region_top: int,
    region_right: int,
    region_bottom: int,
    edge: Literal["leading", "trailing"],
    expected_shape: Literal["left_triangle", "right_triangle"],
    edge_span: int,
) -> list[
    tuple[
        Literal["leading", "trailing"],
        list[tuple[int, int]],
        list[tuple[int, int]],
        Literal["left_triangle", "right_triangle"],
        tuple[int, int, int, int],
    ]
]:
    """Find a matched low-chroma marker only within its OCR token-edge strip."""

    strip_left = (
        region_left if edge == "leading" else max(region_left, region_right - edge_span)
    )
    strip_right = (
        min(region_right, region_left + edge_span)
        if edge == "leading"
        else region_right
    )
    strip = crop[
        region_top - crop_top : region_bottom - crop_top,
        strip_left - crop_left : strip_right - crop_left,
    ]
    if strip.size == 0:
        return []

    rgb = strip.astype(np.int32)
    luminance = (77 * rgb[:, :, 0] + 150 * rgb[:, :, 1] + 29 * rgb[:, :, 2]) // 256
    flat_luminance = luminance.reshape(-1)
    reference_index = round((flat_luminance.size - 1) * 0.85)
    strip_reference = int(
        np.partition(flat_luminance, reference_index)[reference_index]
    )

    radius = 4
    padded = np.pad(luminance, radius, mode="edge")
    local_maximum = np.zeros_like(luminance)
    for offset_y in range(radius * 2 + 1):
        for offset_x in range(radius * 2 + 1):
            np.maximum(
                local_maximum,
                padded[
                    offset_y : offset_y + luminance.shape[0],
                    offset_x : offset_x + luminance.shape[1],
                ],
                out=local_maximum,
            )
    seeds = (luminance <= 224) & (
        (strip_reference - luminance >= 18) | (local_maximum - luminance >= 18)
    )

    candidates: list[
        tuple[
            Literal["leading", "trailing"],
            list[tuple[int, int]],
            list[tuple[int, int]],
            Literal["left_triangle", "right_triangle"],
            tuple[int, int, int, int],
        ]
    ] = []
    for strip_component in _connected_components(seeds):
        if not 8 <= len(strip_component) <= 500:
            continue
        xs = [point[0] + strip_left for point in strip_component]
        ys = [point[1] + region_top for point in strip_component]
        component_box = (min(xs), min(ys), max(xs) + 1, max(ys) + 1)
        component_width = component_box[2] - component_box[0]
        component_height = component_box[3] - component_box[1]
        if (
            component_width < 4
            or component_height < 4
            or component_width > 48
            or component_height > 48
        ):
            continue
        component = [
            (x + strip_left - crop_left, y + region_top - crop_top)
            for x, y in strip_component
        ]
        shape = _classify_marker_shape(component)
        if shape != expected_shape:
            continue
        candidates.append((edge, component, component, expected_shape, component_box))
    return candidates


def _grow_marker_component(
    crop: np.ndarray, saturated_core: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    core_pixels = np.asarray([crop[y, x] for x, y in saturated_core], dtype=np.int16)
    seed_color = np.median(core_pixels, axis=0)
    core_xs = [point[0] for point in saturated_core]
    core_ys = [point[1] for point in saturated_core]
    margin = _MARKER_GROWTH_MARGIN_PX
    left = max(0, min(core_xs) - margin)
    top = max(0, min(core_ys) - margin)
    right = min(crop.shape[1], max(core_xs) + margin + 1)
    bottom = min(crop.shape[0], max(core_ys) + margin + 1)
    window = crop[top:bottom, left:right].astype(np.int16)
    background = np.median(window.reshape(-1, 3), axis=0)
    seed_chroma = seed_color[:, None] - seed_color[None, :]
    pair = np.unravel_index(np.argmax(np.abs(seed_chroma)), seed_chroma.shape)
    chroma_sign = 1 if seed_chroma[pair] > 0 else -1

    def compatible(x: int, y: int) -> bool:
        pixel = crop[y, x].astype(np.int16)
        if np.max(np.abs(pixel - background)) < 12:
            return False
        chroma = int(pixel[pair[0]]) - int(pixel[pair[1]])
        background_chroma = round(background[pair[0]]) - round(background[pair[1]])
        return (chroma - background_chroma) * chroma_sign >= 2

    grown = set(saturated_core)
    stack = list(saturated_core)
    while stack:
        current_x, current_y = stack.pop()
        for neighbor_y in range(max(top, current_y - 1), min(bottom, current_y + 2)):
            for neighbor_x in range(
                max(left, current_x - 1), min(right, current_x + 2)
            ):
                point = (neighbor_x, neighbor_y)
                if point in grown or not compatible(neighbor_x, neighbor_y):
                    continue
                grown.add(point)
                stack.append(point)
    if any(x in {left, right - 1} or y in {top, bottom - 1} for x, y in grown):
        raise ValueError("marker growth reached its bounded scan margin")
    return sorted(grown)


def _connected_components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[list[tuple[int, int]]] = []
    for y in range(height):
        for x in range(width):
            if not mask[y, x] or visited[y, x]:
                continue
            stack = [(x, y)]
            visited[y, x] = True
            component: list[tuple[int, int]] = []
            while stack:
                current_x, current_y = stack.pop()
                component.append((current_x, current_y))
                for neighbor_y in range(
                    max(0, current_y - 1), min(height, current_y + 2)
                ):
                    for neighbor_x in range(
                        max(0, current_x - 1), min(width, current_x + 2)
                    ):
                        if (
                            mask[neighbor_y, neighbor_x]
                            and not visited[neighbor_y, neighbor_x]
                        ):
                            visited[neighbor_y, neighbor_x] = True
                            stack.append((neighbor_x, neighbor_y))
            components.append(component)
    return components


def _classify_marker_shape(
    component: list[tuple[int, int]],
) -> Literal["left_triangle", "right_triangle", "unclassified"]:
    xs = [point[0] for point in component]
    left = min(xs)
    right = max(xs)
    if right == left:
        return "unclassified"
    third = max(1, (right - left + 1) // 3)
    left_count = sum(x < left + third for x in xs)
    right_count = sum(x > right - third for x in xs)
    if left_count * 4 <= right_count * 3:
        return "left_triangle"
    if right_count * 4 <= left_count * 3:
        return "right_triangle"
    return "unclassified"


def _write_single_page_reference(
    source_pdf: Path, page_index: int, output: Path
) -> None:
    source = PdfReader(source_pdf, strict=True)
    if page_index >= len(source.pages):
        raise ValueError("page index is outside the source PDF")
    writer = PdfWriter()
    writer.add_page(source.pages[page_index])
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.name}.",
            suffix=".pdf",
            dir=output.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer.write(temporary)
        PdfReader(temporary_path, strict=True)
        os.replace(temporary_path, output)
    finally:
        writer.close()
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
