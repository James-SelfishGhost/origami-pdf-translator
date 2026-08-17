"""Explicitly non-accepted whole-book PDF for human semantic review."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from PIL import Image
from pydantic import Field, field_validator, model_validator
from pypdf import PageObject, PdfReader, PdfWriter, Transformation
from pypdf.generic import FloatObject, NameObject, NumberObject, RectangleObject
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from origami_pdf.manifest import (
    DocumentManifest,
    NonEmptyString,
    PageArtifact,
    PageBox,
    RenderManifest,
    Sha256,
    StrictModel,
    atomic_write_json,
)
from origami_pdf.run import sha256_file

from .assembly import AssemblyError, assemble_pdf
from .audit import AuditStatus
from .book import BOOK_PAGE_EVIDENCE_NAME, book_page_dir, read_book_page_evidence

REVIEW_DRAFT_ROOT_DIR = "review-draft"
REVIEW_DRAFT_PDF_NAME = "book.REVIEW-DRAFT.NOT-ACCEPTED.pdf"
REVIEW_DRAFT_MANIFEST_NAME = "book.REVIEW-DRAFT.NOT-ACCEPTED.manifest.json"
REVIEW_DRAFT_LABEL = "REVIEW DRAFT / NOT ACCEPTED"
_MAX_MANIFEST_BYTES = 64 * 1024 * 1024
_BLOCKING_PRIORITIES = frozenset({"P0", "P1"})


class ReviewDraftError(RuntimeError):
    """Raised when review-draft inputs cannot be proved safe to assemble."""


class ReviewDraftDisposition(StrEnum):
    TRANSLATED_PROOF = "translated_proof"
    SOURCE_REVIEW_BLOCKED = "source_review_blocked"


class ReviewDraftPage(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    disposition: ReviewDraftDisposition
    selected_artifact: NonEmptyString
    selected_sha256: Sha256
    blocked_region_ids: tuple[NonEmptyString, ...] = ()
    blocked_categories: tuple[NonEmptyString, ...] = ()
    geometry: PageBox

    @field_validator("selected_artifact")
    @classmethod
    def selected_artifact_is_relative(cls, value: str) -> str:
        return _relative_path(value)

    @model_validator(mode="after")
    def disposition_matches_blockers(self) -> ReviewDraftPage:
        if self.geometry.page_index != self.page_index:
            raise ValueError("review-draft page geometry must belong to its page")
        if tuple(sorted(set(self.blocked_region_ids))) != self.blocked_region_ids:
            raise ValueError("blocked_region_ids must be unique and sorted")
        if tuple(sorted(set(self.blocked_categories))) != self.blocked_categories:
            raise ValueError("blocked_categories must be unique and sorted")
        blocked = self.disposition is ReviewDraftDisposition.SOURCE_REVIEW_BLOCKED
        if blocked != bool(self.blocked_categories):
            raise ValueError("exactly a source-review-blocked page records categories")
        if not blocked and self.blocked_region_ids:
            raise ValueError("a translated proof cannot record blocked regions")
        return self


class ReviewDraftManifest(StrictModel):
    """Strict evidence for one deliberately non-production whole-book artifact."""

    schema_version: Literal[1] = 1
    artifact_label: Literal["REVIEW DRAFT / NOT ACCEPTED"] = REVIEW_DRAFT_LABEL
    accepted: Literal[False] = False
    document_id: Sha256
    source_artifact: NonEmptyString
    source_sha256: Sha256
    document_manifest: NonEmptyString
    document_manifest_sha256: Sha256
    render_manifest: NonEmptyString
    render_manifest_sha256: Sha256
    review_queue: NonEmptyString
    review_queue_sha256: Sha256
    page_count: Annotated[int, Field(ge=1)]
    pages: tuple[ReviewDraftPage, ...]
    review_draft_pdf: NonEmptyString
    review_draft_pdf_sha256: Sha256

    @field_validator(
        "source_artifact",
        "document_manifest",
        "render_manifest",
        "review_queue",
        "review_draft_pdf",
    )
    @classmethod
    def artifacts_are_relative(cls, value: str) -> str:
        return _relative_path(value)

    @model_validator(mode="after")
    def pages_are_exactly_the_document(self) -> ReviewDraftManifest:
        if self.document_id != self.source_sha256:
            raise ValueError("document_id must equal the immutable source hash")
        if len(self.pages) != self.page_count:
            raise ValueError("review draft must record exactly page_count pages")
        if [page.page_index for page in self.pages] != list(range(self.page_count)):
            raise ValueError(
                "review-draft pages must be contiguous and in source order"
            )
        return self


def read_review_draft_manifest(path: str | Path) -> ReviewDraftManifest:
    manifest_path = Path(path)
    with manifest_path.open("rb") as stream:
        payload = stream.read(_MAX_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_MANIFEST_BYTES:
        raise ValueError(
            "review-draft manifest exceeds "
            f"{_MAX_MANIFEST_BYTES} bytes: {manifest_path}"
        )
    return ReviewDraftManifest.model_validate_json(payload)


def build_review_draft(
    source_pdf: str | Path,
    run_root: str | Path,
    *,
    review_queue_json: str | Path | None = None,
    document_manifest_json: str | Path | None = None,
    render_manifest_json: str | Path | None = None,
    output_pdf: str | Path | None = None,
    manifest_json: str | Path | None = None,
    accepted: Literal[False] = False,
) -> ReviewDraftManifest:
    """Assemble a full review draft without changing any production acceptance gate."""

    if accepted is not False:
        raise ReviewDraftError("a review draft can never be marked accepted")

    # Imported lazily: the queue derives from rendering evidence and must not make
    # the rendering package depend on the queue during module initialization.
    from origami_pdf.review_queue import read_review_queue, review_queue_path

    root = Path(run_root).expanduser().resolve(strict=True)
    source = _run_artifact(root, source_pdf, label="source PDF")
    source_sha256 = sha256_file(source)
    if source_sha256 != root.name:
        raise ReviewDraftError("immutable source PDF hash does not match the run ID")

    document_path = _run_artifact(
        root,
        (
            root / "manifest.json"
            if document_manifest_json is None
            else document_manifest_json
        ),
        label="document manifest",
    )
    render_path = _run_artifact(
        root,
        (
            root / "render-300dpi.json"
            if render_manifest_json is None
            else render_manifest_json
        ),
        label="render manifest",
    )
    queue_path = _run_artifact(
        root,
        review_queue_path(root) if review_queue_json is None else review_queue_json,
        label="review queue",
    )
    document_sha256 = sha256_file(document_path)
    render_sha256 = sha256_file(render_path)
    queue_sha256 = sha256_file(queue_path)
    document = DocumentManifest.model_validate_json(document_path.read_bytes())
    rendered = RenderManifest.model_validate_json(render_path.read_bytes())
    queue = read_review_queue(queue_path)
    _validate_run_inputs(
        root,
        source_sha256=source_sha256,
        document=document,
        rendered=rendered,
        queue=queue,
    )

    destination = _run_output(
        root,
        root / "full-book" / REVIEW_DRAFT_ROOT_DIR / REVIEW_DRAFT_PDF_NAME
        if output_pdf is None
        else output_pdf,
        label="review-draft PDF",
    )
    manifest_path = _run_output(
        root,
        root / "full-book" / REVIEW_DRAFT_ROOT_DIR / REVIEW_DRAFT_MANIFEST_NAME
        if manifest_json is None
        else manifest_json,
        label="review-draft manifest",
    )
    if destination == manifest_path:
        raise ReviewDraftError("review-draft PDF and manifest paths must be distinct")

    render_pages = {page.page_index: page for page in rendered.pages}
    blocking = {
        page_index: tuple(
            item
            for item in queue.items
            if item.page_index == page_index
            and item.priority.value in _BLOCKING_PRIORITIES
        )
        for page_index in range(document.page_count)
    }
    selected_pdfs: list[Path] = []
    manifest_pages: list[ReviewDraftPage] = []
    fallback_root = destination.parent / "source-review-blocked-pages"

    for geometry in document.pages:
        page_index = geometry.page_index
        items = blocking[page_index]
        try:
            selected, selected_sha256 = _validated_translated_proof(
                root, source_sha256, page_index, geometry
            )
        except ReviewDraftError:
            if not items:
                raise
            source_page = render_pages.get(page_index)
            if source_page is None:
                raise ReviewDraftError(
                    f"source page {page_index + 1} is review-blocked but has no "
                    "source render"
                )
            selected = _validated_source_render(root, source_page, geometry)
            selected_pdf = fallback_root / f"page-{page_index + 1:04d}.pdf"
            _write_source_render_page(selected, geometry, selected_pdf)
            disposition = ReviewDraftDisposition.SOURCE_REVIEW_BLOCKED
            region_ids = tuple(
                sorted({item.region_id for item in items if item.region_id is not None})
            )
            categories = tuple(sorted({item.category.value for item in items}))
            selected_sha256 = source_page.sha256
        else:
            disposition = ReviewDraftDisposition.TRANSLATED_PROOF
            region_ids = ()
            categories = ()
            selected_pdf = selected
        selected_pdfs.append(selected_pdf)
        manifest_pages.append(
            ReviewDraftPage(
                page_index=page_index,
                disposition=disposition,
                selected_artifact=_relative(root, selected),
                selected_sha256=selected_sha256,
                blocked_region_ids=region_ids,
                blocked_categories=categories,
                geometry=geometry,
            )
        )
    guarded_inputs = {
        source,
        document_path,
        render_path,
        queue_path,
        *(
            _run_artifact(root, page.selected_artifact, label="selected page")
            for page in manifest_pages
        ),
    }
    collisions = sorted(
        str(path) for path in (destination, manifest_path) if path in guarded_inputs
    )
    if collisions:
        raise ReviewDraftError(
            "review-draft outputs would overwrite immutable inputs: "
            + ", ".join(collisions)
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staged: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".pdf",
            dir=destination.parent,
            delete=False,
        ) as stream:
            staged = Path(stream.name)
        staged.unlink()
        assemble_pdf(
            selected_pdfs,
            staged,
            metadata={
                "Title": REVIEW_DRAFT_LABEL,
                "Subject": "Human review draft; blocked pages retain source Japanese",
                "Creator": "origami-pdf",
                "Producer": "origami-pdf",
                "OrigamiPDFArtifact": REVIEW_DRAFT_LABEL,
                "OrigamiPDFAccepted": "false",
                "OrigamiPDFSourceSHA256": source_sha256,
            },
        )
        _validate_assembled(staged, selected_pdfs, document.pages, manifest_pages)
        for record in manifest_pages:
            selected = _run_artifact(
                root, record.selected_artifact, label="selected review-draft page"
            )
            if sha256_file(selected) != record.selected_sha256:
                raise ReviewDraftError(
                    f"selected page {record.page_index + 1} changed during assembly"
                )
        for path, digest, label in (
            (document_path, document_sha256, "document manifest"),
            (render_path, render_sha256, "render manifest"),
            (queue_path, queue_sha256, "review queue"),
        ):
            if sha256_file(path) != digest:
                raise ReviewDraftError(f"{label} changed during review-draft assembly")
        if sha256_file(source) != source_sha256:
            raise ReviewDraftError(
                "immutable source PDF changed during review-draft assembly"
            )
        os.replace(staged, destination)
        staged = None
    except (AssemblyError, OSError, ValueError) as error:
        raise ReviewDraftError(str(error)) from error
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)

    artifact = ReviewDraftManifest(
        document_id=source_sha256,
        source_artifact=_relative(root, source),
        source_sha256=source_sha256,
        document_manifest=_relative(root, document_path),
        document_manifest_sha256=document_sha256,
        render_manifest=_relative(root, render_path),
        render_manifest_sha256=render_sha256,
        review_queue=_relative(root, queue_path),
        review_queue_sha256=queue_sha256,
        page_count=document.page_count,
        pages=tuple(manifest_pages),
        review_draft_pdf=_relative(root, destination),
        review_draft_pdf_sha256=sha256_file(destination),
    )
    atomic_write_json(manifest_path, artifact)
    return artifact


def _validate_run_inputs(
    root: Path,
    *,
    source_sha256: str,
    document: DocumentManifest,
    rendered: RenderManifest,
    queue: Any,
) -> None:
    if document.document_id != source_sha256 or document.source_sha256 != source_sha256:
        raise ReviewDraftError(
            "document manifest does not match the immutable source PDF"
        )
    if rendered.document_id != source_sha256 or rendered.source_sha256 != source_sha256:
        raise ReviewDraftError(
            "render manifest does not match the immutable source PDF"
        )
    if queue.document_id != source_sha256 or queue.page_count != document.page_count:
        raise ReviewDraftError(
            "review queue does not match the immutable source document"
        )
    if tuple(queue.reviewed_pages) != tuple(range(document.page_count)):
        raise ReviewDraftError("review queue must cover every source page")
    for source in (queue.ledger, queue.report):
        if source is None:
            continue
        path = _run_artifact(root, source.artifact, label="review-queue source")
        if sha256_file(path) != source.sha256:
            raise ReviewDraftError(
                f"review-queue source changed after derivation: {path}"
            )
    indexes = [page.page_index for page in rendered.pages]
    if indexes != list(range(document.page_count)):
        raise ReviewDraftError(
            "render manifest must contain every source page in order"
        )


def _validated_source_render(root: Path, page: PageArtifact, geometry: PageBox) -> Path:
    selected = _run_artifact(root, page.source_image, label="source-render page")
    if sha256_file(selected) != page.sha256:
        raise ReviewDraftError(f"source-render page {page.page_index + 1} was tampered")
    with Image.open(selected) as image:
        if image.width != page.width_px or image.height != page.height_px:
            raise ReviewDraftError(
                f"source-render page {page.page_index + 1} pixel geometry changed"
            )
        image.verify()
    source_width = geometry.width_pt
    source_height = geometry.height_pt
    if geometry.rotation in (90, 270):
        source_width, source_height = source_height, source_width
    source_aspect = source_width / source_height
    image_aspect = page.width_px / page.height_px
    if abs(source_aspect - image_aspect) > max(source_aspect, image_aspect) * 0.01:
        raise ReviewDraftError(
            f"source-render page {page.page_index + 1} aspect does not match "
            "source geometry"
        )
    return selected


def _validated_translated_proof(
    root: Path, document_id: str, page_index: int, geometry: PageBox
) -> tuple[Path, str]:
    evidence_path = book_page_dir(root, page_index) / BOOK_PAGE_EVIDENCE_NAME
    try:
        evidence = read_book_page_evidence(evidence_path)
    except (OSError, ValueError) as error:
        raise ReviewDraftError(
            f"clear page {page_index + 1} has no usable completed proof "
            f"evidence: {error}"
        ) from error
    if evidence.document_id != document_id or evidence.page_index != page_index:
        raise ReviewDraftError(
            f"clear page {page_index + 1} proof evidence has wrong identity"
        )
    if evidence.status is not AuditStatus.PASS or not evidence.reviewed_translation:
        raise ReviewDraftError(
            f"clear page {page_index + 1} is not a validated reviewed translation proof"
        )
    result = evidence.result
    if result.output_pdf is None or result.output_pdf_sha256 is None:
        raise ReviewDraftError(f"clear page {page_index + 1} has no proof PDF")
    if evidence.proof_pdf_sha256 != result.output_pdf_sha256:
        raise ReviewDraftError(f"clear page {page_index + 1} proof hashes disagree")
    selected = _run_artifact(root, result.output_pdf, label="translated proof")
    if sha256_file(selected) != result.output_pdf_sha256:
        raise ReviewDraftError(f"translated proof page {page_index + 1} was tampered")
    _validate_single_page_geometry(selected, geometry, label="translated proof")
    return selected, result.output_pdf_sha256


def _write_source_render_page(
    source_image: Path, geometry: PageBox, output: Path
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    media_left, media_bottom, media_right, media_top = geometry.media_box
    crop_left, crop_bottom, crop_right, crop_top = geometry.crop_box
    width = media_right - media_left
    height = media_top - media_bottom
    temporary: Path | None = None
    raw: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.name}.-",
            suffix=".raw.pdf",
            dir=output.parent,
            delete=False,
        ) as stream:
            raw = Path(stream.name)
        with Image.open(source_image) as opened:
            source_render = opened.convert("RGB")
        transpose = {
            90: Image.Transpose.ROTATE_90,
            180: Image.Transpose.ROTATE_180,
            270: Image.Transpose.ROTATE_270,
        }.get(geometry.rotation)
        if transpose is not None:
            source_render = source_render.transpose(transpose)
        document = canvas.Canvas(str(raw), pagesize=(width, height), invariant=1)
        document.drawImage(
            ImageReader(source_render),
            crop_left - media_left,
            crop_bottom - media_bottom,
            width=crop_right - crop_left,
            height=crop_top - crop_bottom,
            preserveAspectRatio=False,
            mask="auto",
        )
        document.showPage()
        document.save()
        reader = PdfReader(raw, strict=True)
        writer = PdfWriter()
        page = reader.pages[0]
        if media_left or media_bottom:
            page.add_transformation(
                Transformation().translate(media_left, media_bottom)
            )
        page.mediabox = RectangleObject(geometry.media_box)
        page.cropbox = RectangleObject(geometry.crop_box)
        if geometry.user_unit != 1.0:
            page[NameObject("/UserUnit")] = FloatObject(geometry.user_unit)
        if geometry.rotation:
            page[NameObject("/Rotate")] = NumberObject(geometry.rotation)
        writer.add_page(page)
        with tempfile.NamedTemporaryFile(
            prefix=f".{output.name}.", suffix=".pdf", dir=output.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            writer.write(stream)
        writer.close()
        _validate_single_page_geometry(temporary, geometry, label="source fallback")
        os.replace(temporary, output)
        temporary = None
    finally:
        if raw is not None:
            raw.unlink(missing_ok=True)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _validate_assembled(
    output: Path,
    selected_pdfs: Sequence[Path],
    geometries: Sequence[PageBox],
    pages: Sequence[ReviewDraftPage],
) -> None:
    assembled = PdfReader(output, strict=True)
    if len(assembled.pages) != len(geometries):
        raise ReviewDraftError("assembled review draft changed the source page count")
    for index, (page, selected_path, geometry, record) in enumerate(
        zip(assembled.pages, selected_pdfs, geometries, pages, strict=True)
    ):
        _validate_page_geometry(page, geometry, label=f"assembled page {index + 1}")
        if record.disposition is ReviewDraftDisposition.TRANSLATED_PROOF:
            selected = PdfReader(selected_path, strict=True).pages[0]
            if (page.extract_text() or "") != (selected.extract_text() or ""):
                raise ReviewDraftError(
                    f"assembled translated page {index + 1} lost searchable text"
                )
    metadata = assembled.metadata or {}
    if metadata.get("/OrigamiPDFAccepted") != "false":
        raise ReviewDraftError("review-draft PDF metadata does not say accepted=false")
    if metadata.get("/OrigamiPDFArtifact") != REVIEW_DRAFT_LABEL:
        raise ReviewDraftError("review-draft PDF metadata lacks its not-accepted label")


def _validate_single_page_geometry(
    path: Path, geometry: PageBox, *, label: str
) -> None:
    reader = PdfReader(path, strict=True)
    if len(reader.pages) != 1:
        raise ReviewDraftError(f"{label} must contain exactly one page: {path}")
    _validate_page_geometry(reader.pages[0], geometry, label=label)


def _validate_page_geometry(page: PageObject, geometry: PageBox, *, label: str) -> None:
    observed_media = tuple(float(value) for value in page.mediabox)
    observed_crop = tuple(float(value) for value in page.cropbox)
    observed_user_unit = float(page.get("/UserUnit", 1.0))
    observed_rotation = int(page.get("/Rotate", 0)) % 360
    if observed_media != geometry.media_box:
        raise ReviewDraftError(f"{label} media box does not match the source page")
    if observed_crop != geometry.crop_box:
        raise ReviewDraftError(f"{label} crop box does not match the source page")
    if observed_user_unit != geometry.user_unit:
        raise ReviewDraftError(f"{label} UserUnit does not match the source page")
    if observed_rotation != geometry.rotation:
        raise ReviewDraftError(f"{label} rotation does not match the source page")


def _run_artifact(root: Path, value: str | Path, *, label: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as error:
        raise ReviewDraftError(
            f"{label} must be an existing run artifact: {value}"
        ) from error
    if not resolved.is_file():
        raise ReviewDraftError(f"{label} is not a regular file: {resolved}")
    return resolved


def _run_output(root: Path, value: str | Path, *, label: str) -> Path:
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise ReviewDraftError(f"{label} must stay inside the run directory") from error
    return resolved


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError as error:
        raise ReviewDraftError(f"artifact escaped the run directory: {path}") from error


def _relative_path(value: str) -> str:
    path = Path(value)
    if (
        path.is_absolute()
        or not value
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError("artifact paths must be normalized run-relative POSIX paths")
    return value
