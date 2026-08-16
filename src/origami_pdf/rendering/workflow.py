from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Annotated, Literal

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
from .models import Disposition, RegionDisposition, SourcePolygon, TextPlacement
from .typeset import TypesetConfig, typeset_page

_JAPANESE_PATTERN = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002fa1f]"
)


class PageProofArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_version: Literal[2] = 2
    document_id: Sha256
    source_image_sha256: Sha256
    output_pdf_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    cleaned_image: str
    output_pdf: str
    source_reference_pdf: str
    placements: tuple[TextPlacement, ...]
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
        source_image_size = source_opened.size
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

    translated_regions = tuple(
        region for region in ocr_page.regions if _JAPANESE_PATTERN.search(region.text)
    )
    if not translated_regions:
        raise ValueError("OCR page contains no Japanese regions to replace")
    translated_source_regions = tuple(
        SourcePolygon.from_region(region) for region in translated_regions
    )
    placements = tuple(
        TextPlacement.from_models(region, result_by_region[region.region_id])
        for region in translated_regions
    )
    placement_by_id = {placement.region_id: placement for placement in placements}
    dispositions = tuple(
        RegionDisposition.from_placement(
            placement_by_id[region.region_id],
            page_index=ocr_page.page_index,
        )
        if region.region_id in placement_by_id
        else RegionDisposition(
            region_id=region.region_id,
            page_index=ocr_page.page_index,
            disposition=Disposition.PRESERVED,
        )
        for region in ocr_page.regions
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
        translated_source_regions,
        cleaned_image,
    )
    typeset_page(
        cleaned_image,
        placements,
        destination,
        page_box.width_pt,
        page_box.height_pt,
        config=typeset_config,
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
        source_regions=source_regions,
        source_image=source_image,
        approved_regions=translated_source_regions,
        raster_ocr_json=post_clean_ocr_json,
        raster_document_id=audited_output_sha256,
        raster_page_index=0,
        raster_width_px=ocr_page.width_px,
        raster_height_px=ocr_page.height_px,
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
        placements=placements,
        dispositions=dispositions,
        audit=audit,
    )
    atomic_write_json(artifact_destination, artifact)
    if audit.status is not AuditStatus.PASS:
        raise ProofAuditError(artifact, artifact_destination)
    return artifact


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
