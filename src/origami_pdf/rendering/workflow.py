from __future__ import annotations

import os
import re
import tempfile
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
from .cleanup import clean_page
from .models import (
    CleanupRegion,
    Disposition,
    NormalizedBox,
    ProtectedMarker,
    RegionDisposition,
    ResolvedTextPlacement,
    SourcePolygon,
    TextPlacement,
)
from .typeset import TypesetConfig, typeset_page

_JAPANESE_PATTERN = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
)


class PageProofArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[4] = 4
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
    for region in ocr_page.regions:
        result = result_by_region[region.region_id]
        review = getattr(result, "review", None)
        review_status = getattr(review, "status", None)
        if (
            getattr(result, "needs_review", False)
            or review_status == "needs_review"
        ):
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
            marker = _detect_protected_marker(
                source_pixels,
                SourcePolygon.from_region(region),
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
                placement = placement.model_copy(
                    update={
                        "protected_marker": marker,
                        "alignment": (
                            "right" if marker.edge == "trailing" else "left"
                        ),
                    }
                )
            placements_list.append(placement)
            source_region = SourcePolygon.from_region(region)
            translated_source_regions_list.append(source_region)
            cleanup_regions_list.append(
                CleanupRegion.from_source(
                    source_region,
                    excluded_boxes=(
                        (marker.box,) if marker is not None else ()
                    ),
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
    placements = tuple(placements_list)
    translated_source_regions = tuple(translated_source_regions_list)
    dispositions = tuple(dispositions_list)
    cleanup_regions = tuple(cleanup_regions_list)
    translated_region_ids = {region.region_id for region in translated_source_regions}
    protected_source_regions = tuple(
        region for region in source_regions if region.region_id not in translated_region_ids
    )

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
    )
    resolved_typeset_config = typeset_config or TypesetConfig()
    typeset_result = typeset_page(
        source_image,
        cleaned_image,
        placements,
        destination,
        page_box.width_pt,
        page_box.height_pt,
        protected_regions=protected_source_regions,
        config=resolved_typeset_config,
    )
    _write_single_page_reference(Path(source_pdf), ocr_page.page_index, reference_pdf)
    if (
        sha256_file(Path(source_pdf)) != source_document_id
        or sha256_file(Path(source_image)) != source_image_sha256
    ):
        raise ValueError("source PDF or source image changed during proof rendering")
    audited_output_sha256 = sha256_file(destination)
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
            6.0, resolved_typeset_config.minimum_font_size_pt
        ),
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
        source_token = (
            source_stripped[0] if edge == "leading" else source_stripped[-1]
        )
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
    search_padding = 18
    left = max(0, region_left - search_padding)
    top = max(0, region_top - search_padding)
    right = min(width, region_right + search_padding)
    bottom = min(height, region_bottom + search_padding)
    crop = source_pixels[top:bottom, left:right]
    saturation = crop.max(axis=2).astype(np.int16) - crop.min(axis=2).astype(
        np.int16
    )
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
            or component_width > 48
            or component_height > 48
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
        candidates = [candidate for candidate in candidates if candidate[0] == matched_edge]
        if len(candidates) != 1:
            raise ValueError(
                f"region {region.region_id!r} has ambiguous or missing saturated "
                f"component for matched marker {matched_token!r}"
            )
        evidence = "matched_token"
    else:
        candidates = [
            candidate
            for candidate in candidates
            if (
                candidate[0] == "leading"
                and candidate[1][0] <= region_left
            )
            or (
                candidate[0] == "trailing"
                and candidate[1][2] >= region_right
            )
        ]
        if not candidates:
            return None
        if len(candidates) != 1:
            raise ValueError(
                f"region {region.region_id!r} has ambiguous saturated edge components"
            )
        evidence = "image_inferred"

    edge, component_box, saturated_core = candidates[0]
    core_pixels = np.asarray(
        [crop[y, x] for x, y in saturated_core], dtype=np.uint8
    )
    component_rgb = tuple(
        round(value)
        for value in np.median(core_pixels.astype(np.int16), axis=0)
    )
    component = _grow_marker_component(crop, saturated_core)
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
        raise ValueError(
            f"region {region.region_id!r} marker growth reached adjacent content"
        )
    shape = _classify_marker_shape(component)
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
        saturated_pixel_count=len(saturated_core),
        component_pixel_count=len(component),
        shape=shape,
        evidence=evidence,
    )


def _grow_marker_component(
    crop: np.ndarray, saturated_core: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    core_pixels = np.asarray(
        [crop[y, x] for x, y in saturated_core], dtype=np.int16
    )
    seed_color = np.median(core_pixels, axis=0)
    core_xs = [point[0] for point in saturated_core]
    core_ys = [point[1] for point in saturated_core]
    margin = 16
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
        background_chroma = (
            round(background[pair[0]])
            - round(background[pair[1]])
        )
        return (chroma - background_chroma) * chroma_sign >= 2

    grown = set(saturated_core)
    stack = list(saturated_core)
    while stack:
        current_x, current_y = stack.pop()
        for neighbor_y in range(
            max(top, current_y - 1), min(bottom, current_y + 2)
        ):
            for neighbor_x in range(
                max(left, current_x - 1), min(right, current_x + 2)
            ):
                point = (neighbor_x, neighbor_y)
                if point in grown or not compatible(neighbor_x, neighbor_y):
                    continue
                grown.add(point)
                stack.append(point)
    if any(
        x in {left, right - 1} or y in {top, bottom - 1}
        for x, y in grown
    ):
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
                for neighbor_y in range(max(0, current_y - 1), min(height, current_y + 2)):
                    for neighbor_x in range(max(0, current_x - 1), min(width, current_x + 2)):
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
