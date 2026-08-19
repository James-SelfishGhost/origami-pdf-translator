"""Whole-book page proofs and one separately resumable book finalization.

A book is every source page of one document, proved one page at a time and
assembled exactly once. Two boundaries keep a 114-page run recoverable:

``render_book_page_proof`` proves exactly one page. It renders that page's
evidence first, snapshots the resulting one-page proof into a nested
content-addressed run, renders and OCRs that PDF with a local CPU backend, then
rerenders the page with its own post-clean OCR and requires the proof PDF to be
byte-identical. Every outcome, passing or not, is persisted as one page evidence
artifact before the call returns.

``finalize_book`` is document-scoped and reads only those persisted page evidence
artifacts, so it can be re-run without re-proving a single page. It requires
every declared source page's evidence, assembles the translated and
source-reference PDFs, applies the same fifteen blocking audit families the
representative packet applies, and always writes ``book.audit.json`` and the HTML
report before raising :class:`BookError`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    MAX_BOOK_PAGES,
    BookStage,
    ConsumedArtifactDependency,
    FullBookLedger,
    read_ledger,
)
from origami_pdf.manifest import (
    DocumentManifest,
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_bytes,
    atomic_write_json,
)
from origami_pdf.ocr import OCRBackend, write_ocr_page
from origami_pdf.pdf import MAX_DPI, preflight_pdf, render_pdf_pages
from origami_pdf.run import create_run, sha256_file

from .assembly import AssemblyError, AssemblyWriteError, assemble_pdf
from .audit import (
    AuditCheck,
    AuditStatus,
    audit_japanese_residue,
    audit_page_boxes,
    audit_readability,
)
from .cleanup import CleanupConfig
from .models import Disposition
from .packet import (
    PacketLayoutRevision,
    PacketPageInput,
    PacketPageResult,
    PacketPageText,
    PacketResidueEvidence,
    PacketResidueWaiver,
)
from .proof_aggregate import (
    PageResolution,
    ResolvedPage,
    aggregate_page_check,
    box_text,
    boxes_text,
    candidate,
    check_passed,
    correction_provenance_check,
    effective_pages,
    inputs_check,
    link,
    load_page,
    page_correction_problems,
    page_order_check,
    page_proof_check,
    proof_status,
    raster_residue_check,
    read_bounded,
    region_coverage_check,
    reject_output_collisions,
    reproducibility_check,
    residue_region_ids,
    residue_waiver_check,
    resolve_page_inputs,
    searchability_check,
    text,
)
from .typeset import TypesetConfig
from .workflow import PageProofArtifact, ProofAuditError, render_page_proof

BOOK_ROOT_DIR = "full-book"
BOOK_PAGES_DIR = "pages"
BOOK_POST_CLEAN_DIR = "post-clean"
BOOK_PAGE_EVIDENCE_NAME = "page.evidence.json"
BOOK_PAGE_AUDIT_NAME = "audit.json"
BOOK_PROOF_PDF_NAME = "proof.pdf"
BOOK_ARTIFACT_NAME = "book.audit.json"
BOOK_REPORT_NAME = "book.report.html"
BOOK_PDF_NAME = "book.translated.pdf"
BOOK_SOURCE_PDF_NAME = "book.source-reference.pdf"
SUBSET_ROOT_DIR = "subsets"
SUBSET_PDF_NAME = "subset.translated.pdf"
SUBSET_SOURCE_PDF_NAME = "subset.source-reference.pdf"
SUBSET_MANIFEST_NAME = "subset.manifest.json"
SUBSET_AUDIT_NAME = "subset.audit.json"
SUBSET_REPORT_NAME = "subset.report.json"
BOOK_POST_CLEAN_OCR_BACKEND = "yomitoku"

# One page's evidence stays small; the whole-book audit carries every page's
# audit report and dispositions, so it is bounded like the full-book ledger.
_MAX_PAGE_EVIDENCE_BYTES = 4 * 1024 * 1024
_MAX_BOOK_JSON_BYTES = 64 * 1024 * 1024

_PROOF_SCHEMA_VERSION = 12

# The production post-clean pass reads a rendered proof, never the scan, and runs
# on CPU. These are the same YomiToku lite settings the CLI's default OCR profile
# selects, pinned here so a book run's post-clean identity never depends on CLI
# option parsing.
_YOMITOKU_LITE_RECOGNIZER = "parseq-tiny-dynw-v4"


class BookDecisionFile(StrictModel):
    """Timezone-aware human decisions applied to one identified book."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    reviewer: NonEmptyString
    reviewed_at: datetime
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=1, max_length=MAX_BOOK_PAGES),
    ]
    layout_revisions: tuple[PacketLayoutRevision, ...] = ()
    residue_waivers: tuple[PacketResidueWaiver, ...] = ()
    notes: NonEmptyString | None = None

    @field_validator("reviewed_at")
    @classmethod
    def review_timestamp_has_timezone(cls, reviewed_at: datetime) -> datetime:
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("reviewed_at must be timezone-aware")
        return reviewed_at

    @model_validator(mode="after")
    def decisions_are_unique_and_in_book(self) -> BookDecisionFile:
        if not self.reviewer.strip():
            raise ValueError("reviewer must not be blank")
        indexes = list(self.page_indexes)
        if len(indexes) != len(set(indexes)):
            raise ValueError("decision page indexes must be unique")
        if indexes != sorted(indexes):
            raise ValueError(
                "decision page indexes must be in ascending source document order"
            )
        pages = set(indexes)
        revision_keys = [
            (revision.page_index, revision.region_id)
            for revision in self.layout_revisions
        ]
        if len(revision_keys) != len(set(revision_keys)):
            raise ValueError("layout revisions must be unique per page and region")
        waiver_keys = [
            (waiver.page_index, waiver.region_id) for waiver in self.residue_waivers
        ]
        if len(waiver_keys) != len(set(waiver_keys)):
            raise ValueError("residue waivers must be unique per page and region")
        outside = sorted({index for index, _ in revision_keys + waiver_keys} - pages)
        if outside:
            raise ValueError(f"decisions reference pages outside the book: {outside}")
        return self

    def revisions_for(self, page_index: int) -> tuple[PacketLayoutRevision, ...]:
        """Every reviewed layout revision bound to exactly one source page."""

        return tuple(
            revision
            for revision in self.layout_revisions
            if revision.page_index == page_index
        )


class BookPageInputArtifact(StrictModel):
    """One hashed page input, described exactly as a drift report names it."""

    label: NonEmptyString
    path: NonEmptyString
    sha256: Sha256


class BookPageEvidence(StrictModel):
    """One book page's persisted proof evidence and its aggregation inputs.

    ``result`` is the same page result a packet records, so one page reads the
    same way in either run. The remaining fields are what a document-scoped
    finalization cannot recompute without re-proving the page: the regions its
    OCR detected, the residue its own post-clean OCR showed, and the exact input
    and provenance problems observed while the page was proved.
    """

    schema_version: Literal[1] = 1
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    status: AuditStatus
    result: PacketPageResult
    detected_region_ids: tuple[NonEmptyString, ...] = ()
    residue_evidence: PacketResidueEvidence | None = None
    input_artifacts: tuple[BookPageInputArtifact, ...] = ()
    input_problems: tuple[NonEmptyString, ...] = ()
    provenance_problems: tuple[NonEmptyString, ...] = ()
    corrections: Annotated[int, Field(ge=0)] = 0
    reviewed_translation: bool = False
    proof_pdf_sha256: Sha256 | None = None
    post_clean_ocr_json: NonEmptyString | None = None
    detail: NonEmptyString | None = None

    @model_validator(mode="after")
    def evidence_matches_its_page(self) -> BookPageEvidence:
        if self.result.page_index != self.page_index:
            raise ValueError("page evidence must record its own page result")
        if self.status is not self.result.status:
            raise ValueError("page evidence status must be its page result status")
        if (self.status is AuditStatus.PASS) != (self.detail is None):
            raise ValueError("exactly a non-passing page records a failure detail")
        if self.residue_evidence is not None and (
            self.residue_evidence.page_index != self.page_index
        ):
            raise ValueError("residue evidence must belong to this page")
        return self


class BookAuditArtifact(StrictModel):
    """The inspectable record of one finalized book, persisted before failure."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    decision_sha256: Sha256
    reviewer: NonEmptyString
    reviewed_at: datetime
    status: AuditStatus
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=1, max_length=MAX_BOOK_PAGES),
    ]
    pages: Annotated[
        tuple[PacketPageResult, ...], Field(max_length=MAX_BOOK_PAGES)
    ] = ()
    missing_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    residue_waivers: tuple[PacketResidueWaiver, ...] = ()
    layout_revisions: tuple[PacketLayoutRevision, ...] = ()
    book_pdf: NonEmptyString | None = None
    book_pdf_sha256: Sha256 | None = None
    source_reference_pdf: NonEmptyString | None = None
    source_reference_pdf_sha256: Sha256 | None = None
    report_html: NonEmptyString | None = None
    checks: Annotated[tuple[AuditCheck, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def status_matches_checks(self) -> BookAuditArtifact:
        declared = list(self.page_indexes)
        indexes = [page.page_index for page in self.pages]
        if indexes != sorted(set(indexes)):
            raise ValueError("book page results must be unique and in source order")
        unknown = sorted(set(indexes) - set(declared))
        if unknown:
            raise ValueError(f"book page results outside the book: {unknown}")
        missing = tuple(index for index in declared if index not in set(indexes))
        if self.missing_pages != missing:
            raise ValueError(
                "missing_pages must name exactly the declared pages with no result"
            )
        if self.status is not proof_status(self.checks):
            raise ValueError("book status must be derived from its blocking checks")
        if self.status is AuditStatus.PASS:
            if self.missing_pages:
                raise ValueError("a passing book requires every source page's proof")
            effective = effective_pages(
                self.pages,
                self.residue_waivers,
                waivers_validated=check_passed(self.checks, "book_residue_waivers"),
            )
            unproven = [
                page.page_index + 1
                for page in self.pages
                if effective.statuses[page.page_index] is not AuditStatus.PASS
            ]
            if unproven:
                raise ValueError(
                    "a passing book requires every page proof audit to pass or to "
                    f"carry exact residue waivers: source pages {unproven} do not"
                )
        return self

    def check(self, name: str) -> AuditCheck:
        """Return exactly one named blocking check, or raise ``KeyError``."""

        for item in self.checks:
            if item.name == name:
                return item
        raise KeyError(name)


class SubsetProofArtifact(StrictModel):
    """Every page artifact consumed by subset assembly and audit."""

    page_index: Annotated[int, Field(ge=0)]
    artifact_path: NonEmptyString
    artifact_sha256: Sha256
    page_evidence_path: NonEmptyString
    page_evidence_sha256: Sha256
    source_reference_pdf_path: NonEmptyString
    source_reference_pdf_sha256: Sha256

    @field_validator("artifact_path", "page_evidence_path", "source_reference_pdf_path")
    @classmethod
    def path_is_relative(cls, value: str) -> str:
        relative = PurePosixPath(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("subset proof paths must be run-relative")
        return relative.as_posix()


class ScopedArtifactDependency(StrictModel):
    """One consumer-bound prerequisite digest entering subset identity."""

    consumer_page_index: Annotated[int, Field(ge=0)]
    consumer_stage: BookStage
    dependency: ConsumedArtifactDependency


class SubsetScope(StrictModel):
    """Strict identity inputs for one ordered selected-page deliverable."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=1, max_length=MAX_BOOK_PAGES),
    ]
    finalizer_config_sha256: Sha256
    proofs: Annotated[
        tuple[SubsetProofArtifact, ...],
        Field(min_length=1, max_length=MAX_BOOK_PAGES),
    ]
    consumed_dependencies: tuple[ScopedArtifactDependency, ...] = ()

    @model_validator(mode="after")
    def scope_is_exact(self) -> SubsetScope:
        indexes = list(self.page_indexes)
        if indexes != sorted(set(indexes)):
            raise ValueError(
                "subset page_indexes must be unique and in source document order"
            )
        proof_indexes = [proof.page_index for proof in self.proofs]
        if proof_indexes != indexes:
            raise ValueError(
                "subset proofs must cover ordered selected pages exactly once"
            )
        dependency_keys = [
            (
                dependency.consumer_page_index,
                dependency.consumer_stage.value,
                dependency.dependency.prerequisite_page_index,
                dependency.dependency.required_stage.value,
                dependency.dependency.artifact_path,
            )
            for dependency in self.consumed_dependencies
        ]
        if dependency_keys != sorted(set(dependency_keys)):
            raise ValueError(
                "subset dependencies must be unique and in consumer/source order"
            )
        if any(
            dependency.consumer_page_index not in set(indexes)
            for dependency in self.consumed_dependencies
        ):
            raise ValueError("subset dependencies must belong to selected consumers")
        return self


class SubsetManifest(StrictModel):
    """Digest-bound paths for one assembled subset."""

    schema_version: Literal[1] = 1
    scope_id: Sha256
    scope: SubsetScope
    translated_pdf: NonEmptyString | None = None
    translated_pdf_sha256: Sha256 | None = None
    source_reference_pdf: NonEmptyString | None = None
    source_reference_pdf_sha256: Sha256 | None = None
    audit_json: NonEmptyString
    audit_sha256: Sha256
    report_json: NonEmptyString

    @model_validator(mode="after")
    def output_pairs_are_complete(self) -> SubsetManifest:
        if (self.translated_pdf is None) != (self.translated_pdf_sha256 is None):
            raise ValueError("subset translated PDF path and digest must be paired")
        if (self.source_reference_pdf is None) != (
            self.source_reference_pdf_sha256 is None
        ):
            raise ValueError(
                "subset source-reference PDF path and digest must be paired"
            )
        return self


class SubsetReport(StrictModel):
    """Machine-readable projection of one strict subset audit."""

    schema_version: Literal[1] = 1
    scope_id: Sha256
    document_id: Sha256
    status: AuditStatus
    page_indexes: tuple[Annotated[int, Field(ge=0)], ...]
    manifest_sha256: Sha256
    audit_sha256: Sha256
    blocking_checks: tuple[NonEmptyString, ...] = ()


class BookError(RuntimeError):
    """Raised after an incomplete or non-passing book's evidence is persisted."""

    def __init__(self, artifact: BookAuditArtifact, artifact_path: Path) -> None:
        self.artifact = artifact
        self.artifact_path = artifact_path
        blocking = [
            check.name
            for check in artifact.checks
            if check.blocking and check.status is not AuditStatus.PASS
        ]
        super().__init__(
            f"book audit status is {artifact.status}; "
            f"blocking checks {blocking}; evidence persisted at {artifact_path}"
        )


@dataclass(frozen=True, slots=True)
class BookPageProof:
    """One proved book page, addressed relative to its own run root."""

    page_index: int
    status: AuditStatus
    evidence: BookPageEvidence
    evidence_json: str
    proof_artifact_json: str | None
    output_pdf: str | None
    post_clean_ocr_json: str | None
    detail: str | None


@dataclass(frozen=True, slots=True)
class SubsetArtifactPaths:
    root: Path
    translated_pdf: Path
    source_reference_pdf: Path
    manifest_json: Path
    audit_json: Path
    report_json: Path


def subset_scope_id(scope: SubsetScope) -> str:
    """Return the deterministic content identity for one exact subset."""

    canonical = json.dumps(
        scope.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def subset_artifact_paths(
    run_root: str | Path, scope: SubsetScope
) -> SubsetArtifactPaths:
    """Return the confined canonical paths for one subset identity."""

    scope_id = subset_scope_id(scope)
    root = (
        Path(run_root).expanduser().resolve()
        / BOOK_ROOT_DIR
        / SUBSET_ROOT_DIR
        / scope_id
    )
    return SubsetArtifactPaths(
        root=root,
        translated_pdf=root / SUBSET_PDF_NAME,
        source_reference_pdf=root / SUBSET_SOURCE_PDF_NAME,
        manifest_json=root / SUBSET_MANIFEST_NAME,
        audit_json=root / SUBSET_AUDIT_NAME,
        report_json=root / SUBSET_REPORT_NAME,
    )


def build_subset_proof_artifact(
    run_root: str | Path, page_index: int
) -> SubsetProofArtifact:
    """Derive one scope input from the exact persisted page evidence it binds."""

    root = Path(run_root).expanduser().resolve()
    evidence_path = book_page_dir(root, page_index) / BOOK_PAGE_EVIDENCE_NAME
    evidence = read_book_page_evidence(evidence_path)
    translated = evidence.result.output_pdf
    reference = evidence.result.source_reference_pdf
    if translated is None or evidence.result.output_pdf_sha256 is None:
        raise ValueError(f"page {page_index + 1} has no assembled proof PDF")
    if reference is None:
        raise ValueError(f"page {page_index + 1} has no source-reference proof PDF")
    translated_path = candidate(root, Path(translated)).resolve()
    reference_path = candidate(root, Path(reference)).resolve()
    translated_sha256 = sha256_file(translated_path)
    if (
        translated_sha256 != evidence.result.output_pdf_sha256
        or translated_sha256 != evidence.proof_pdf_sha256
    ):
        raise ValueError(
            f"page {page_index + 1} translated proof does not match page evidence"
        )
    return SubsetProofArtifact(
        page_index=page_index,
        artifact_path=_required_relative(root, translated_path),
        artifact_sha256=translated_sha256,
        page_evidence_path=_required_relative(root, evidence_path),
        page_evidence_sha256=sha256_file(evidence_path),
        source_reference_pdf_path=_required_relative(root, reference_path),
        source_reference_pdf_sha256=sha256_file(reference_path),
    )


def subset_dependencies_from_ledger(
    ledger: FullBookLedger, page_indexes: Sequence[int]
) -> tuple[ScopedArtifactDependency, ...]:
    """Return every exact dependency persisted by the selected consumers."""

    selected = tuple(page_indexes)
    if list(selected) != sorted(set(selected)):
        raise ValueError("subset dependency consumers must be unique and ordered")
    pages = {page.page_index: page for page in ledger.pages}
    if not set(selected).issubset(ledger.spec.deliverable_pages):
        raise ValueError("subset pages must be deliverables in the persisted ledger")
    dependencies: list[ScopedArtifactDependency] = []
    for page_index in selected:
        page = pages.get(page_index)
        if page is None:
            raise ValueError(f"ledger has no selected consumer page {page_index}")
        for entry in page.stages:
            dependencies.extend(
                ScopedArtifactDependency(
                    consumer_page_index=page_index,
                    consumer_stage=entry.stage,
                    dependency=dependency,
                )
                for dependency in entry.consumed_dependencies
            )
    return tuple(dependencies)


def build_subset_scope(
    *,
    document_id: str,
    page_indexes: Sequence[int],
    finalizer_config_sha256: str,
    proofs: Sequence[SubsetProofArtifact],
    consumed_dependencies: Sequence[ScopedArtifactDependency] = (),
) -> SubsetScope:
    """Build one strict subset scope without reading or writing ambient state."""

    return SubsetScope(
        document_id=document_id,
        page_indexes=tuple(page_indexes),
        finalizer_config_sha256=finalizer_config_sha256,
        proofs=tuple(proofs),
        consumed_dependencies=tuple(consumed_dependencies),
    )


def read_subset_manifest(path: str | Path) -> SubsetManifest:
    return SubsetManifest.model_validate_json(
        read_bounded(Path(path), limit=_MAX_BOOK_JSON_BYTES, label="subset manifest")
    )


def read_subset_report(path: str | Path) -> SubsetReport:
    return SubsetReport.model_validate_json(
        read_bounded(Path(path), limit=_MAX_BOOK_JSON_BYTES, label="subset report")
    )


def read_book_decision_file(path: str | Path) -> BookDecisionFile:
    """Read one bounded, strictly validated book decision artifact."""

    return BookDecisionFile.model_validate_json(
        read_bounded(Path(path), limit=_MAX_BOOK_JSON_BYTES, label="book")
    )


def read_book_page_evidence(path: str | Path) -> BookPageEvidence:
    """Read one bounded, strictly validated persisted page evidence artifact."""

    return BookPageEvidence.model_validate_json(
        read_bounded(Path(path), limit=_MAX_PAGE_EVIDENCE_BYTES, label="book page")
    )


def read_book_audit_artifact(path: str | Path) -> BookAuditArtifact:
    """Read one bounded, strictly validated persisted book audit artifact."""

    return BookAuditArtifact.model_validate_json(
        read_bounded(Path(path), limit=_MAX_BOOK_JSON_BYTES, label="book")
    )


def book_page_dir(run_root: str | Path, page_index: int) -> Path:
    """Return the canonical proof bundle directory for exactly one page."""

    if page_index < 0:
        raise ValueError(f"page index must not be negative: {page_index}")
    return (
        Path(run_root) / BOOK_ROOT_DIR / BOOK_PAGES_DIR / f"page-{page_index + 1:04d}"
    )


def book_proof_config_sha256(
    decision: BookDecisionFile | None = None,
    *,
    typeset_config: TypesetConfig | None = None,
    cleanup_config: CleanupConfig | None = None,
) -> str:
    """Return the identity of everything reviewed that shapes any page proof.

    A scheduler folds this into its proof stage configuration digest, so changing
    one reviewed decision or one typesetting setting invalidates exactly the
    persisted proofs and nothing else. Reviewer identity and review timestamps
    never shape a rendered page, so they never feed this digest.
    """

    payload: dict[str, object] = {
        "schema_version": _PROOF_SCHEMA_VERSION,
        "post_clean_ocr_backend": BOOK_POST_CLEAN_OCR_BACKEND,
        "typeset_config": _typeset_identity(typeset_config or TypesetConfig()),
        "layout_revisions": (
            []
            if decision is None
            else [
                revision.model_dump(mode="json")
                for revision in sorted(
                    decision.layout_revisions,
                    key=lambda item: (item.page_index, item.region_id),
                )
            ]
        ),
        "residue_waivers": (
            []
            if decision is None
            else [
                waiver.model_dump(mode="json")
                for waiver in sorted(
                    decision.residue_waivers,
                    key=lambda item: (item.page_index, item.region_id),
                )
            ]
        ),
    }
    resolved_cleanup = cleanup_config or CleanupConfig()
    if resolved_cleanup != CleanupConfig():
        # Cleanup margins entered proof identity after the first accepted book was
        # produced. Only a non-default choice is folded in, so a default proof
        # keeps the digest its persisted evidence already records.
        payload["cleanup_config"] = {
            field.name: getattr(resolved_cleanup, field.name)
            for field in fields(resolved_cleanup)
        }
    canonical = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _typeset_identity(config: TypesetConfig) -> dict[str, object]:
    """Describe every typesetting setting that shapes a rendered page."""

    return {
        field.name: (
            [str(path) for path in getattr(config, field.name)]
            if field.name == "font_candidates"
            else getattr(config, field.name)
        )
        for field in fields(config)
    }


def render_book_page_proof(
    source_pdf: str | Path,
    page: PacketPageInput,
    run_root: str | Path,
    *,
    decision: BookDecisionFile | None = None,
    typeset_config: TypesetConfig | None = None,
    cleanup_config: CleanupConfig | None = None,
    audit_tolerances: Mapping[str, float] | None = None,
    ocr_backend: OCRBackend | None = None,
    input_root: str | Path | None = None,
) -> BookPageProof:
    """Prove exactly one book page in two deterministic passes.

    The first pass renders the page and persists its audit evidence. That proof
    PDF is then snapshotted into a nested content-addressed run, rendered, and
    OCRed on CPU. The second pass rerenders the same page with that post-clean
    OCR and requires a byte-identical proof PDF, so the residue evidence always
    belongs to the exact bytes the book will carry.
    """

    source = Path(source_pdf).expanduser().resolve(strict=True)
    root = Path(run_root).expanduser().resolve()
    document_id = sha256_file(source)
    if decision is not None:
        if decision.document_id != document_id:
            raise ValueError("book decision document_id does not match the source PDF")
        if page.page_index not in decision.page_indexes:
            raise ValueError(
                f"source page {page.page_index + 1} is outside the decided book"
            )
    if page.post_clean_ocr_json is not None:
        raise ValueError(
            "a book page proof produces its own post-clean OCR; it must not be declared"
        )

    inputs_root = (
        root if input_root is None else Path(input_root).expanduser().resolve()
    )
    resolution = resolve_page_inputs(inputs_root, page, hasher=sha256_file)
    bundle = book_page_dir(root, page.page_index)
    proof_pdf = bundle / BOOK_PROOF_PDF_NAME
    artifact_path = bundle / BOOK_PAGE_AUDIT_NAME
    evidence_path = bundle / BOOK_PAGE_EVIDENCE_NAME
    reject_output_collisions(
        (source, *resolution.declared),
        (
            proof_pdf,
            artifact_path,
            evidence_path,
            bundle / f"{proof_pdf.stem}.cleaned.png",
            bundle / f"{proof_pdf.stem}.source.pdf",
        ),
        label="book page proof",
    )

    revisions = () if decision is None else decision.revisions_for(page.page_index)
    resolved = resolution.resolved
    loaded = None
    input_problems: list[str] = []
    if resolved is None:
        input_problems.append(resolution.failure())
    else:
        try:
            loaded = load_page(resolved, document_id)
        except (OSError, ValueError) as error:
            input_problems.append(str(error))
    if loaded is not None:
        detected = {region.region_id for region in loaded.ocr_page.regions}
        input_problems.extend(
            f"layout revision names unknown region {revision.region_id!r}"
            for revision in revisions
            if revision.region_id not in detected
        )

    common = _page_evidence_fields(resolution, revisions)
    if resolved is None or loaded is None:
        return _persist_page_evidence(
            root,
            evidence_path,
            document_id=document_id,
            result=PacketPageResult.model_validate(
                {
                    "status": AuditStatus.FAIL,
                    "error": "; ".join(input_problems) or resolution.failure(),
                    **common,
                }
            ),
            detected_region_ids=(),
            residue=None,
            input_artifacts=_input_artifacts(resolved),
            input_problems=input_problems,
            provenance_problems=(),
            corrections=0,
            reviewed_translation=False,
            proof_pdf_sha256=None,
            post_clean_ocr_json=None,
            proof_artifact_json=None,
        )

    provenance_problems, corrections = page_correction_problems(
        page.page_index, loaded.translation, loaded.revision
    )
    detected_region_ids = tuple(region.region_id for region in loaded.ocr_page.regions)
    blocked = tuple(
        result.region_id
        for result in loaded.translation.result.results
        if result.review is not None and result.review.status == "needs_review"
    )
    if blocked:
        # An unreviewed region can only produce evidence a reviewer must discard,
        # so the page is recorded as blocked instead of proved.
        return _persist_page_evidence(
            root,
            evidence_path,
            document_id=document_id,
            result=PacketPageResult.model_validate(
                {
                    "status": AuditStatus.FAIL,
                    "error": (
                        "the reviewed translation still blocks regions "
                        f"{sorted(blocked)} as needs_review, so no proof was rendered"
                    ),
                    **common,
                }
            ),
            detected_region_ids=detected_region_ids,
            residue=None,
            input_artifacts=_input_artifacts(resolved),
            input_problems=input_problems,
            provenance_problems=provenance_problems,
            corrections=corrections,
            reviewed_translation=True,
            proof_pdf_sha256=None,
            post_clean_ocr_json=None,
            proof_artifact_json=None,
        )

    first, first_error = _render_pass(
        source,
        resolved,
        bundle,
        proof_pdf,
        artifact_path,
        revisions,
        typeset_config,
        cleanup_config,
        audit_tolerances,
        post_clean_ocr_json=None,
    )
    if first is None:
        return _persist_page_evidence(
            root,
            evidence_path,
            document_id=document_id,
            result=PacketPageResult.model_validate(
                {"status": AuditStatus.FAIL, "error": first_error, **common}
            ),
            detected_region_ids=detected_region_ids,
            residue=None,
            input_artifacts=_input_artifacts(resolved),
            input_problems=input_problems,
            provenance_problems=provenance_problems,
            corrections=corrections,
            reviewed_translation=True,
            proof_pdf_sha256=None,
            post_clean_ocr_json=None,
            proof_artifact_json=None,
        )

    post_clean, post_clean_problems = _post_clean_ocr(
        root,
        page.page_index,
        proof_pdf,
        first.output_pdf_sha256,
        ocr_backend,
        expected_width_px=loaded.ocr_page.width_px,
        expected_height_px=loaded.ocr_page.height_px,
    )
    second, second_error = _render_pass(
        source,
        resolved,
        bundle,
        proof_pdf,
        artifact_path,
        revisions,
        typeset_config,
        cleanup_config,
        audit_tolerances,
        post_clean_ocr_json=post_clean,
    )
    proof = second if second is not None else first
    problems = [*post_clean_problems]
    if second is None:
        problems.append(second_error or "the post-clean proof pass did not complete")
    elif second.output_pdf_sha256 != first.output_pdf_sha256:
        problems.append(
            "the proof PDF was not byte-identical when it was rerendered with its "
            "own post-clean OCR"
        )
    post_clean_sha256 = None if post_clean is None else sha256_file(post_clean)
    observed_residue: tuple[str, ...] = ()
    residue: PacketResidueEvidence | None = None
    declared_post_clean = None if post_clean is None else _relative(root, post_clean)
    if post_clean is not None and post_clean_sha256 is not None:
        found = residue_region_ids(post_clean)
        if found is None:
            problems.append("the post-clean OCR evidence could not be read back")
        else:
            observed_residue = found
            residue = PacketResidueEvidence(
                page_index=page.page_index,
                evidence_path=declared_post_clean or post_clean.name,
                evidence_sha256=post_clean_sha256,
                residue_region_ids=found,
            )
    status = (
        proof.audit.status
        if not problems and proof.audit.status is AuditStatus.PASS
        else AuditStatus.FAIL
        if problems
        else proof.audit.status
    )
    result = PacketPageResult.model_validate(
        {
            "status": status,
            "post_clean_ocr_sha256": post_clean_sha256,
            "residue_region_ids": observed_residue,
            "proof_artifact_json": str(artifact_path),
            "output_pdf": proof.output_pdf,
            "output_pdf_sha256": proof.output_pdf_sha256,
            "source_reference_pdf": proof.source_reference_pdf,
            "cleaned_image": proof.cleaned_image,
            "dispositions": proof.dispositions,
            "audit": proof.audit,
            "error": "; ".join(problems) or None,
            **common,
        }
    )
    return _persist_page_evidence(
        root,
        evidence_path,
        document_id=document_id,
        result=result,
        detected_region_ids=detected_region_ids,
        residue=residue,
        input_artifacts=_input_artifacts(resolved),
        input_problems=input_problems,
        provenance_problems=provenance_problems,
        corrections=corrections,
        reviewed_translation=True,
        proof_pdf_sha256=first.output_pdf_sha256,
        post_clean_ocr_json=declared_post_clean,
        proof_artifact_json=str(artifact_path),
    )


def finalize_book(
    source_pdf: str | Path,
    run_root: str | Path,
    *,
    decision_json: str | Path | None = None,
    decision: BookDecisionFile | None = None,
    artifact_json: str | Path | None = None,
    report_html: str | Path | None = None,
) -> BookAuditArtifact:
    """Assemble, audit, and report one whole book from persisted page evidence."""

    source = Path(source_pdf).expanduser().resolve(strict=True)
    root = Path(run_root).expanduser().resolve(strict=True)
    document_id = sha256_file(source)
    if (decision_json is None) == (decision is None):
        raise ValueError("supply exactly one of decision_json or decision")
    if decision_json is not None:
        decision_path = Path(decision_json).expanduser().resolve(strict=True)
        resolved_decision = read_book_decision_file(decision_path)
        decision_sha256 = sha256_file(decision_path)
    else:
        assert decision is not None
        resolved_decision = decision
        decision_sha256 = hashlib.sha256(
            decision.model_dump_json().encode("utf-8")
        ).hexdigest()
    if resolved_decision.document_id != document_id:
        raise ValueError("book decision document_id does not match the source PDF")
    source_page_count = preflight_pdf(source).page_count
    declared = tuple(resolved_decision.page_indexes)
    expected = tuple(range(source_page_count))
    if declared != expected:
        raise ValueError(
            "whole-book finalization requires page indexes exactly "
            f"0..{source_page_count - 1} in source order"
        )

    book_root = root / BOOK_ROOT_DIR
    artifact_path = (
        book_root / BOOK_ARTIFACT_NAME
        if artifact_json is None
        else Path(artifact_json).expanduser()
    )
    report_path = (
        book_root / BOOK_REPORT_NAME
        if report_html is None
        else Path(report_html).expanduser()
    )
    return _finalize_scoped(
        source=source,
        run_root=root,
        document_id=document_id,
        declared=declared,
        decision=resolved_decision,
        decision_sha256=decision_sha256,
        artifact_path=artifact_path,
        report_path=report_path,
        translated_pdf_path=book_root / BOOK_PDF_NAME,
        source_reference_pdf_path=book_root / BOOK_SOURCE_PDF_NAME,
        write_html_report=True,
        raise_on_failure=True,
        label="book",
    )


def finalize_subset(
    source_pdf: str | Path,
    run_root: str | Path,
    *,
    scope: SubsetScope,
    decision_json: str | Path | None = None,
    decision: BookDecisionFile | None = None,
) -> BookAuditArtifact:
    """Finalize one strict selected-page scope under its content identity."""

    source = Path(source_pdf).expanduser().resolve(strict=True)
    root = Path(run_root).expanduser().resolve(strict=True)
    document_id = sha256_file(source)
    if scope.document_id != document_id:
        raise ValueError("subset scope document_id does not match the source PDF")
    page_count = preflight_pdf(source).page_count
    if any(page_index >= page_count for page_index in scope.page_indexes):
        raise ValueError("subset scope references a page outside the source PDF")
    try:
        ledger = read_ledger(root / LEDGER_ARTIFACT_NAME)
    except (OSError, ValueError) as error:
        raise ValueError(
            "subset finalization requires a valid full-book ledger"
        ) from error
    if ledger.spec.document_id != document_id:
        raise ValueError("subset ledger belongs to another document")
    expected_dependencies = subset_dependencies_from_ledger(ledger, scope.page_indexes)
    if scope.consumed_dependencies != expected_dependencies:
        raise ValueError(
            "subset scope must include every exact persisted consumer dependency"
        )
    if (decision_json is None) == (decision is None):
        raise ValueError("supply exactly one of decision_json or decision")
    if decision_json is not None:
        decision_path = Path(decision_json).expanduser().resolve(strict=True)
        resolved_decision = read_book_decision_file(decision_path)
        decision_sha256 = sha256_file(decision_path)
    else:
        assert decision is not None
        resolved_decision = decision
        decision_sha256 = hashlib.sha256(
            decision.model_dump_json().encode("utf-8")
        ).hexdigest()
    if resolved_decision.document_id != document_id:
        raise ValueError("subset decision document_id does not match the source PDF")
    if tuple(resolved_decision.page_indexes) != scope.page_indexes:
        raise ValueError("subset decision must cover the exact ordered subset scope")
    _validate_subset_scope_inputs(root, scope)
    paths = subset_artifact_paths(root, scope)
    artifact = _finalize_scoped(
        source=source,
        run_root=root,
        document_id=document_id,
        declared=scope.page_indexes,
        decision=resolved_decision,
        decision_sha256=decision_sha256,
        artifact_path=paths.audit_json,
        report_path=paths.report_json,
        translated_pdf_path=paths.translated_pdf,
        source_reference_pdf_path=paths.source_reference_pdf,
        write_html_report=False,
        raise_on_failure=False,
        label="subset",
    )
    manifest = SubsetManifest(
        scope_id=subset_scope_id(scope),
        scope=scope,
        translated_pdf=(
            None
            if artifact.book_pdf is None
            else _required_relative(root, Path(artifact.book_pdf))
        ),
        translated_pdf_sha256=artifact.book_pdf_sha256,
        source_reference_pdf=(
            None
            if artifact.source_reference_pdf is None
            else _required_relative(root, Path(artifact.source_reference_pdf))
        ),
        source_reference_pdf_sha256=artifact.source_reference_pdf_sha256,
        audit_json=_required_relative(root, paths.audit_json),
        audit_sha256=sha256_file(paths.audit_json),
        report_json=_required_relative(root, paths.report_json),
    )
    atomic_write_json(paths.manifest_json, manifest)
    report = SubsetReport(
        scope_id=subset_scope_id(scope),
        document_id=document_id,
        status=artifact.status,
        page_indexes=scope.page_indexes,
        manifest_sha256=sha256_file(paths.manifest_json),
        audit_sha256=sha256_file(paths.audit_json),
        blocking_checks=tuple(
            check.name
            for check in artifact.checks
            if check.blocking and check.status is not AuditStatus.PASS
        ),
    )
    atomic_write_json(paths.report_json, report)
    if artifact.status is not AuditStatus.PASS:
        raise BookError(artifact, paths.audit_json)
    return artifact


def _validate_subset_scope_inputs(root: Path, scope: SubsetScope) -> None:
    for proof in scope.proofs:
        translated_path = (root / proof.artifact_path).resolve()
        evidence_path = (root / proof.page_evidence_path).resolve()
        reference_path = (root / proof.source_reference_pdf_path).resolve()
        for label, path, digest in (
            ("translated proof", translated_path, proof.artifact_sha256),
            ("page evidence", evidence_path, proof.page_evidence_sha256),
            (
                "source-reference proof",
                reference_path,
                proof.source_reference_pdf_sha256,
            ),
        ):
            if (
                not path.is_relative_to(root)
                or not path.is_file()
                or sha256_file(path) != digest
            ):
                raise ValueError(
                    f"subset {label} for page {proof.page_index + 1} "
                    "is missing or changed"
                )
        canonical_evidence = (
            book_page_dir(root, proof.page_index) / BOOK_PAGE_EVIDENCE_NAME
        ).resolve()
        if evidence_path != canonical_evidence:
            raise ValueError("subset page evidence path is not canonical")
        evidence = read_book_page_evidence(evidence_path)
        if (
            evidence.document_id != scope.document_id
            or evidence.page_index != proof.page_index
            or evidence.result.output_pdf is None
            or candidate(root, Path(evidence.result.output_pdf)).resolve()
            != translated_path
            or evidence.result.output_pdf_sha256 != proof.artifact_sha256
            or evidence.proof_pdf_sha256 != proof.artifact_sha256
            or evidence.result.source_reference_pdf is None
            or candidate(root, Path(evidence.result.source_reference_pdf)).resolve()
            != reference_path
        ):
            raise ValueError(
                f"subset artifacts for page {proof.page_index + 1} do not match "
                "the persisted audited page evidence"
            )
    for scoped in scope.consumed_dependencies:
        dependency = scoped.dependency
        path = (root / dependency.artifact_path).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or sha256_file(path) != dependency.artifact_sha256
        ):
            raise ValueError(
                "subset prerequisite artifact for consumer page "
                f"{scoped.consumer_page_index + 1} is missing or changed"
            )


def _finalize_scoped(
    *,
    source: Path,
    run_root: Path,
    document_id: str,
    declared: Sequence[int],
    decision: BookDecisionFile,
    decision_sha256: str,
    artifact_path: Path,
    report_path: Path,
    translated_pdf_path: Path,
    source_reference_pdf_path: Path,
    write_html_report: bool,
    raise_on_failure: bool,
    label: str,
) -> BookAuditArtifact:
    """Private shared assembly/audit implementation for strict public boundaries."""

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    evidence: dict[int, BookPageEvidence] = {}
    input_problems: list[str] = []
    guarded_inputs: list[Path] = [source]
    for page_index in declared:
        path = book_page_dir(run_root, page_index) / BOOK_PAGE_EVIDENCE_NAME
        try:
            evidence[page_index] = read_book_page_evidence(path)
        except (OSError, ValueError) as error:
            input_problems.append(
                f"page {page_index + 1}: page evidence is unusable: {error}"
            )
            continue
        item = evidence[page_index]
        if item.document_id != document_id or item.page_index != page_index:
            del evidence[page_index]
            input_problems.append(
                f"page {page_index + 1}: page evidence belongs to another page or "
                "document"
            )
            continue
        guarded_inputs.append(path)
        guarded_inputs.extend(
            candidate(run_root, Path(artifact.path))
            for artifact in item.input_artifacts
        )
        input_problems.extend(
            f"page {page_index + 1}: {problem}" for problem in item.input_problems
        )
        input_problems.extend(_confinement_problems(run_root, page_index, item))
    reject_output_collisions(
        guarded_inputs,
        (
            artifact_path,
            report_path,
            translated_pdf_path,
            source_reference_pdf_path,
        ),
        label=label,
    )
    results = tuple(
        evidence[page_index].result for page_index in declared if page_index in evidence
    )
    missing = tuple(index for index in declared if index not in evidence)
    translated_pdf: Path | None = None
    reference_pdf: Path | None = None
    assembly_error: str | None = None
    incomplete = [
        result.page_index + 1
        for result in results
        if result.output_pdf is None or result.source_reference_pdf is None
    ]
    if missing:
        assembly_error = (
            "assembly was skipped because source pages "
            f"{[index + 1 for index in missing]} have no persisted page evidence"
        )
    elif incomplete:
        assembly_error = (
            f"assembly was skipped because source pages {incomplete} produced no "
            "page PDF"
        )
    else:
        try:
            translated_pdf = assemble_pdf(
                [str(result.output_pdf) for result in results],
                translated_pdf_path,
                metadata={
                    "Title": "Private Machine-Assisted English Translation",
                    "Subject": "Private machine-assisted English translation",
                    "Creator": "origami-pdf",
                    "Producer": "origami-pdf",
                    "OrigamiPDFSourceSHA256": document_id,
                },
            )
            reference_pdf = assemble_pdf(
                [str(result.source_reference_pdf) for result in results],
                source_reference_pdf_path,
            )
        except AssemblyWriteError:
            raise
        except AssemblyError as error:
            translated_pdf = None
            reference_pdf = None
            assembly_error = str(error)
    checks = _book_checks(
        declared=declared,
        evidence=evidence,
        results=results,
        missing=missing,
        decision=decision,
        input_problems=tuple(input_problems),
        book_pdf=translated_pdf,
        reference_pdf=reference_pdf,
        assembly_error=assembly_error,
        source=source,
        document_id=document_id,
        run_root=run_root,
    )
    artifact = BookAuditArtifact(
        document_id=document_id,
        decision_sha256=decision_sha256,
        reviewer=decision.reviewer,
        reviewed_at=decision.reviewed_at,
        status=proof_status(checks),
        page_indexes=tuple(declared),
        pages=results,
        missing_pages=missing,
        residue_waivers=decision.residue_waivers,
        layout_revisions=decision.layout_revisions,
        book_pdf=None if translated_pdf is None else str(translated_pdf),
        book_pdf_sha256=(
            None if translated_pdf is None else sha256_file(translated_pdf)
        ),
        source_reference_pdf=(None if reference_pdf is None else str(reference_pdf)),
        source_reference_pdf_sha256=(
            None if reference_pdf is None else sha256_file(reference_pdf)
        ),
        report_html=str(report_path),
        checks=checks,
    )
    atomic_write_json(artifact_path, artifact)
    if write_html_report:
        atomic_write_bytes(
            report_path, render_book_report(artifact, report_path).encode("utf-8")
        )
    if raise_on_failure and artifact.status is not AuditStatus.PASS:
        raise BookError(artifact, artifact_path)
    return artifact


def _required_relative(root: Path, path: Path) -> str:
    relative = _relative(root, path)
    if relative is None:
        raise ValueError(f"subset artifact escapes the run root: {path}")
    return relative


def render_book_report(artifact: BookAuditArtifact, report_path: str | Path) -> str:
    """Build one static, fully escaped HTML book report with relative links."""

    report_dir = Path(report_path).expanduser().resolve().parent
    effective = effective_pages(
        artifact.pages,
        artifact.residue_waivers,
        waivers_validated=check_passed(artifact.checks, "book_residue_waivers"),
    )
    lines: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Book review {text(artifact.document_id[:12])}</title>",
        "<style>",
        "body{font-family:system-ui,sans-serif;margin:2rem;color:#1a1a1a;}",
        "table{border-collapse:collapse;margin:0.5rem 0 1.5rem;}",
        (
            "th,td{border:1px solid #bbb;padding:0.25rem 0.6rem;text-align:left;"
            "vertical-align:top;}"
        ),
        "section{border-top:2px solid #ddd;padding-top:1rem;margin-top:1.5rem;}",
        (
            ".pass{color:#14532d;}.fail{color:#7f1d1d;}"
            ".blocked{color:#78350f;}.not_run{color:#374151;}"
        ),
        "code{word-break:break-all;}",
        "</style>",
        "</head>",
        "<body>",
        "<h1>Full-book review</h1>",
        "<dl>",
        f"<dt>Document</dt><dd><code>{text(artifact.document_id)}</code></dd>",
        f"<dt>Reviewer</dt><dd>{text(artifact.reviewer)}</dd>",
        f"<dt>Reviewed at</dt><dd>{text(artifact.reviewed_at.isoformat())}</dd>",
        (
            f'<dt>Book status</dt><dd class="{text(artifact.status.value)}">'
            f"{text(artifact.status.value)}</dd>"
        ),
        f"<dt>Declared pages</dt><dd>{len(artifact.page_indexes)}</dd>",
        f"<dt>Proved pages</dt><dd>{len(artifact.pages)}</dd>",
        "</dl>",
        "<h2>Book artifacts</h2>",
        "<ul>",
    ]
    for label, target in (
        ("Translated book PDF", artifact.book_pdf),
        ("Source-reference book PDF", artifact.source_reference_pdf),
    ):
        lines.append(f"<li>{text(label)}: {link(target, report_dir)}</li>")
    lines.append("</ul>")
    if artifact.missing_pages:
        lines.append(
            '<p class="fail">Source pages with no persisted proof evidence: '
            + text(", ".join(str(index + 1) for index in artifact.missing_pages))
            + "</p>"
        )

    lines.append("<h2>Book checks</h2>")
    lines.append(
        "<table><tr><th>Check</th><th>Status</th><th>Blocking</th><th>Message</th></tr>"
    )
    for check in artifact.checks:
        lines.append(
            f"<tr><td>{text(check.name)}</td>"
            f'<td class="{text(check.status.value)}">{text(check.status.value)}</td>'
            f"<td>{'yes' if check.blocking else 'no'}</td>"
            f"<td>{text(check.message)}</td></tr>"
        )
    lines.append("</table>")

    lines.append("<h2>Reviewed layout revisions</h2>")
    if artifact.layout_revisions:
        lines.append(
            "<table><tr><th>Page</th><th>Region</th><th>Replacement box</th>"
            "<th>Cleanup mask box</th><th>Protected exclusions</th>"
            "<th>Marker cleanup windows</th><th>Supplemental cleanup boxes</th>"
            "<th>Orientation</th><th>Reason</th></tr>"
        )
        for revision in artifact.layout_revisions:
            lines.append(
                f"<tr><td>{revision.page_index + 1}</td>"
                f"<td>{text(revision.region_id)}</td>"
                f"<td>{box_text(revision.replacement_box)}</td>"
                f"<td>{box_text(revision.cleanup_box)}</td>"
                f"<td>{boxes_text(revision.cleanup_excluded_boxes)}</td>"
                f"<td>{boxes_text(revision.marker_cleanup_boxes)}</td>"
                f"<td>{boxes_text(revision.supplemental_cleanup_boxes)}</td>"
                f"<td>{text(revision.orientation or 'unchanged')}</td>"
                f"<td>{text(revision.reason)}</td></tr>"
            )
        lines.append("</table>")
    else:
        lines.append("<p>No reviewed layout revision was applied.</p>")

    lines.append("<h2>Residue waivers</h2>")
    if artifact.residue_waivers:
        lines.append(
            "<table><tr><th>Page</th><th>Region</th><th>Evidence</th>"
            "<th>Evidence SHA-256</th><th>Reason</th></tr>"
        )
        for waiver in artifact.residue_waivers:
            lines.append(
                f"<tr><td>{waiver.page_index + 1}</td>"
                f"<td>{text(waiver.region_id)}</td>"
                f"<td><code>{text(waiver.evidence_path)}</code></td>"
                f"<td><code>{text(waiver.evidence_sha256)}</code></td>"
                f"<td>{text(waiver.reason)}</td></tr>"
            )
        lines.append("</table>")
        if effective.waived:
            lines.append(
                "<p>Pages that pass only through exact residue waivers: "
                + text(
                    "; ".join(
                        f"page {index + 1} regions "
                        + ", ".join(effective.waived[index])
                        for index in sorted(effective.waived)
                    )
                )
                + "</p>"
            )
        else:
            lines.append("<p>No page passes through a residue waiver.</p>")
    else:
        lines.append("<p>No Japanese residue was waived.</p>")

    lines.append("<h2>Pages</h2>")
    for page in artifact.pages:
        lines.append("<section>")
        lines.append(
            f"<h3>Source page {page.page_index + 1} "
            f'<span class="{text(page.status.value)}">'
            f"({text(page.status.value)})</span></h3>"
        )
        lines.append("<ul>")
        for label, target in (
            ("Source scan", page.source_image),
            ("Cleaned page", page.cleaned_image),
            ("Translated page PDF", page.output_pdf),
            ("Page proof audit", page.proof_artifact_json),
        ):
            lines.append(f"<li>{text(label)}: {link(target, report_dir)}</li>")
        lines.append("</ul>")
        if page.error is not None:
            lines.append(f'<p class="fail">{text(page.error)}</p>')
        if page.residue_region_ids:
            lines.append(
                "<p>Observed raster Japanese residue: "
                + text(", ".join(page.residue_region_ids))
                + "</p>"
            )
        if page.page_index in effective.waived:
            lines.append(
                "<p>This page fails its own raster residue audit and reaches the "
                "book only through exact residue waivers for "
                + text(", ".join(effective.waived[page.page_index]))
                + ".</p>"
            )
        if page.audit is not None:
            lines.append(
                "<table><tr><th>Check</th><th>Status</th><th>Message</th></tr>"
            )
            for check in page.audit.checks:
                lines.append(
                    f"<tr><td>{text(check.name)}</td>"
                    f'<td class="{text(check.status.value)}">'
                    f"{text(check.status.value)}</td>"
                    f"<td>{text(check.message)}</td></tr>"
                )
            lines.append("</table>")
        lines.append("</section>")
    lines.append("</body>")
    lines.append("</html>")
    return "\n".join(lines) + "\n"


def _book_checks(
    *,
    declared: Sequence[int],
    evidence: Mapping[int, BookPageEvidence],
    results: Sequence[PacketPageResult],
    missing: Sequence[int],
    decision: BookDecisionFile,
    input_problems: Sequence[str],
    book_pdf: Path | None,
    reference_pdf: Path | None,
    assembly_error: str | None,
    source: Path,
    document_id: str,
    run_root: Path,
) -> tuple[AuditCheck, ...]:
    expected_text = tuple(
        PacketPageText(
            page_index=result.page_index,
            english=tuple(
                disposition.english
                for disposition in result.dispositions
                if disposition.disposition is Disposition.TRANSLATED
                and disposition.english is not None
            ),
        )
        for result in results
    )
    residue_evidence = tuple(
        evidence[page_index].residue_evidence
        for page_index in declared
        if page_index in evidence and evidence[page_index].residue_evidence is not None
    )
    waiver_check = residue_waiver_check(
        decision.residue_waivers,
        [item for item in residue_evidence if item is not None],
        declared,
        name="book_residue_waivers",
        label="book",
    )
    effective = effective_pages(
        results,
        decision.residue_waivers,
        waivers_validated=waiver_check.status is AuditStatus.PASS,
    )
    provenance_problems: list[str] = []
    corrections = 0
    reviewed_pages = 0
    for page_index in declared:
        item = evidence.get(page_index)
        if item is None:
            continue
        if not item.reviewed_translation:
            continue
        reviewed_pages += 1
        corrections += item.corrections
        provenance_problems.extend(item.provenance_problems)
    checks: list[AuditCheck] = [
        _page_set_check(declared, results, missing),
        inputs_check(input_problems, len(results), name="book_inputs", label="book"),
        correction_provenance_check(
            name="book_correction_provenance",
            reviewed_pages=reviewed_pages,
            problems=provenance_problems,
            corrections=corrections,
            cleanup_overrides=tuple(
                revision
                for revision in decision.layout_revisions
                if revision.cleanup_box is not None
            ),
            cleanup_exclusions=tuple(
                revision
                for revision in decision.layout_revisions
                if revision.cleanup_excluded_boxes
            ),
            marker_cleanup_windows=tuple(
                revision
                for revision in decision.layout_revisions
                if revision.marker_cleanup_boxes
            ),
            supplemental_cleanup_boxes=tuple(
                revision
                for revision in decision.layout_revisions
                if revision.supplemental_cleanup_boxes
            ),
        ),
        waiver_check,
        page_proof_check(results, effective, name="book_page_proofs"),
        region_coverage_check(
            {
                page_index: list(evidence[page_index].detected_region_ids)
                for page_index in declared
                if page_index in evidence
            },
            [disposition for result in results for disposition in result.dispositions],
            name="book_region_coverage",
        ),
        aggregate_page_check(results, "page_boxes", "book_page_geometry"),
        aggregate_page_check(
            results, "visual_integrity_outside_masks", "book_visual_integrity"
        ),
        raster_residue_check(results, effective, name="book_raster_residue"),
    ]
    if book_pdf is None or reference_pdf is None:
        blocked = assembly_error or "the book PDFs were not assembled"
        checks.extend(
            AuditCheck(
                name=name,
                status=AuditStatus.NOT_RUN,
                blocking=True,
                message=blocked,
            )
            for name in (
                "book_readability",
                "book_page_boxes",
                "book_page_order",
                "book_searchability",
                "book_unicode_residue",
            )
        )
    else:
        checks.extend(
            (
                _renamed_check(audit_readability(book_pdf), "book_readability"),
                _renamed_check(
                    audit_page_boxes(reference_pdf, book_pdf), "book_page_boxes"
                ),
                page_order_check(
                    book_pdf, expected_text, name="book_page_order", label="book"
                ),
                searchability_check(
                    book_pdf, expected_text, name="book_searchability", label="book"
                ),
                _renamed_check(
                    audit_japanese_residue(book_pdf), "book_unicode_residue"
                ),
            )
        )
    checks.append(
        reproducibility_check(
            name="book_reproducibility",
            label="book",
            source=source,
            document_id=document_id,
            inputs=tuple(
                (
                    f"page {page_index + 1} {artifact.label}",
                    candidate(run_root, Path(artifact.path)),
                    artifact.sha256,
                )
                for page_index in declared
                if page_index in evidence
                for artifact in evidence[page_index].input_artifacts
            ),
            outputs=tuple(
                (
                    f"page {result.page_index + 1} proof PDF",
                    None if result.output_pdf is None else Path(result.output_pdf),
                    result.output_pdf_sha256,
                )
                for result in results
            ),
            hasher=sha256_file,
        )
    )
    return tuple(checks)


def _page_set_check(
    declared: Sequence[int],
    results: Sequence[PacketPageResult],
    missing: Sequence[int],
) -> AuditCheck:
    if missing:
        return AuditCheck(
            name="book_page_set",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"the book declares {len(declared)} source pages but source pages "
                f"{[index + 1 for index in missing]} have no proof result"
            ),
        )
    return AuditCheck(
        name="book_page_set",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(declared)} declared source pages are proved in ascending "
            f"document order, from page {declared[0] + 1} to page {declared[-1] + 1}"
        ),
    )


def _renamed_check(check: AuditCheck, name: str) -> AuditCheck:
    return AuditCheck(
        name=name,
        status=check.status,
        blocking=check.blocking,
        message=check.message,
    )


def _render_pass(
    source: Path,
    page: ResolvedPage,
    bundle: Path,
    proof_pdf: Path,
    artifact_path: Path,
    revisions: Sequence[PacketLayoutRevision],
    typeset_config: TypesetConfig | None,
    cleanup_config: CleanupConfig | None,
    audit_tolerances: Mapping[str, float] | None,
    *,
    post_clean_ocr_json: Path | None,
) -> tuple[PageProofArtifact | None, str | None]:
    """Render one page proof pass, returning its artifact or exactly why not."""

    boxes = {
        str(revision.region_id): revision.replacement_box
        for revision in revisions
        if revision.replacement_box is not None
    }
    cleanup_boxes = {
        str(revision.region_id): revision.cleanup_box
        for revision in revisions
        if revision.cleanup_box is not None
    }
    cleanup_exclusion_boxes = {
        str(revision.region_id): revision.cleanup_excluded_boxes
        for revision in revisions
        if revision.cleanup_excluded_boxes
    }
    marker_cleanup_windows = {
        str(revision.region_id): revision.marker_cleanup_boxes
        for revision in revisions
        if revision.marker_cleanup_boxes
    }
    supplemental_cleanup_boxes = {
        str(revision.region_id): revision.supplemental_cleanup_boxes
        for revision in revisions
        if revision.supplemental_cleanup_boxes
    }
    orientations: dict[str, Literal["horizontal", "vertical"]] = {}
    for revision in revisions:
        if revision.orientation is not None:
            orientations[str(revision.region_id)] = revision.orientation
    try:
        return (
            render_page_proof(
                source,
                page.source_image,
                page.ocr_json,
                page.translation_json,
                proof_pdf,
                artifact_json=artifact_path,
                bundle_dir=bundle,
                post_clean_ocr_json=post_clean_ocr_json,
                typeset_config=typeset_config,
                cleanup_config=cleanup_config,
                audit_tolerances=audit_tolerances,
                placement_overrides=boxes or None,
                placement_orientation_overrides=orientations or None,
                cleanup_overrides=cleanup_boxes or None,
                cleanup_exclusions=cleanup_exclusion_boxes or None,
                marker_cleanup_overrides=marker_cleanup_windows or None,
                supplemental_cleanup_overrides=supplemental_cleanup_boxes or None,
            ),
            None,
        )
    except ProofAuditError as failure:
        return failure.artifact, str(failure)
    except (OSError, ValueError, RuntimeError) as failure:
        return None, f"page proof did not complete: {failure}"


def _post_clean_ocr(
    run_root: Path,
    page_index: int,
    proof_pdf: Path,
    proof_pdf_sha256: str,
    ocr_backend: OCRBackend | None,
    *,
    expected_width_px: int,
    expected_height_px: int,
) -> tuple[Path | None, tuple[str, ...]]:
    """Snapshot, render, and OCR one proof PDF in its own addressed run."""

    problems: list[str] = []
    post_clean_root = (
        run_root / BOOK_ROOT_DIR / BOOK_POST_CLEAN_DIR / f"page-{page_index + 1:04d}"
    )
    try:
        context = create_run(proof_pdf, post_clean_root)
        if context.document_id != proof_pdf_sha256:
            mismatch = (
                "the snapshotted proof PDF does not hash as the proof that was rendered"
            )
            return None, (mismatch,)
        preflight = preflight_pdf(context.source_copy)
        if preflight.page_count != 1:
            page_count = (
                f"the rendered proof has {preflight.page_count} pages; a page "
                "proof must have exactly one"
            )
            return None, (page_count,)
        atomic_write_json(
            context.run_dir / "manifest.json",
            DocumentManifest(
                document_id=context.document_id,
                source_label=proof_pdf.name,
                source_sha256=context.source_sha256,
                page_count=preflight.page_count,
                pages=preflight.pages,
            ),
        )
        page_box = preflight.pages[0]
        dpi = round(expected_width_px * 72.0 / page_box.width_pt)
        if not 1 <= dpi <= MAX_DPI:
            unsupported = (
                f"the post-clean raster would need {dpi} dpi to match the source "
                "page's own pixels"
            )
            return None, (unsupported,)
        artifacts = render_pdf_pages(context.source_copy, context.run_dir, [0], dpi)
        artifact = artifacts[0]
        if (artifact.width_px, artifact.height_px) != (
            expected_width_px,
            expected_height_px,
        ):
            problems.append(
                f"the post-clean raster is {artifact.width_px}x{artifact.height_px} "
                f"pixels but the source page is {expected_width_px}x"
                f"{expected_height_px}"
            )
        image = context.run_dir / artifact.source_image
        backend = ocr_backend if ocr_backend is not None else _cpu_ocr_backend()
        ocr_page = backend.recognize(image, 0, document_id=context.document_id)
        if ocr_page.source_image_sha256 != artifact.sha256:
            problems.append(
                "post-clean OCR does not name the rendered proof image it read"
            )
        output = (
            context.run_dir
            / "pages"
            / "p0001"
            / "ocr"
            / f"{BOOK_POST_CLEAN_OCR_BACKEND}.json"
        )
        write_ocr_page(output, ocr_page)
    except (OSError, ValueError, RuntimeError) as error:
        return None, (f"post-clean OCR did not complete: {error}",)
    return output, tuple(problems)


def _cpu_ocr_backend() -> OCRBackend:
    """Build the default local CPU post-clean OCR backend, imported lazily."""

    from origami_pdf.ocr import YomiTokuBackend

    return YomiTokuBackend(
        device="cpu",
        configs={
            "ocr": {
                "text_recognizer": {
                    "model_name": _YOMITOKU_LITE_RECOGNIZER,
                    "dynamic_width": True,
                    "batch_bucketing": True,
                    "device": "cpu",
                },
                "text_detector": {"device": "cpu", "infer_onnx": True},
            }
        },
    )


def _page_evidence_fields(
    resolution: PageResolution, revisions: Sequence[PacketLayoutRevision]
) -> dict[str, object]:
    page = resolution.resolved
    return {
        "page_index": resolution.page_index,
        "source_image": str(resolution.source_image),
        "source_image_sha256": None if page is None else page.source_image_sha256,
        "ocr_sha256": None if page is None else page.ocr_sha256,
        "translation_sha256": None if page is None else page.translation_sha256,
        "revision_sha256": None if page is None else page.revision_sha256,
        "scorecard_sha256": None if page is None else page.scorecard_sha256,
        "layout_revision_region_ids": tuple(
            sorted(
                revision.region_id
                for revision in revisions
                if revision.replacement_box is not None
            )
        ),
        "cleanup_override_region_ids": tuple(
            sorted(
                revision.region_id
                for revision in revisions
                if revision.cleanup_box is not None
            )
        ),
        "cleanup_exclusion_region_ids": tuple(
            sorted(
                revision.region_id
                for revision in revisions
                if revision.cleanup_excluded_boxes
            )
        ),
        "marker_cleanup_region_ids": tuple(
            sorted(
                revision.region_id
                for revision in revisions
                if revision.marker_cleanup_boxes
            )
        ),
    }


def _input_artifacts(page: ResolvedPage | None) -> tuple[BookPageInputArtifact, ...]:
    if page is None:
        return ()
    described = (
        ("source image", page.source_image, page.source_image_sha256),
        ("OCR", page.ocr_json, page.ocr_sha256),
        ("translation", page.translation_json, page.translation_sha256),
        ("revision", page.revision_json, page.revision_sha256),
        ("scorecard", page.scorecard_json, page.scorecard_sha256),
    )
    return tuple(
        BookPageInputArtifact(label=label, path=str(path), sha256=digest)
        for label, path, digest in described
    )


def _persist_page_evidence(
    run_root: Path,
    evidence_path: Path,
    *,
    document_id: str,
    result: PacketPageResult,
    detected_region_ids: Sequence[str],
    residue: PacketResidueEvidence | None,
    input_artifacts: Sequence[BookPageInputArtifact],
    input_problems: Sequence[str],
    provenance_problems: Sequence[str],
    corrections: int,
    reviewed_translation: bool,
    proof_pdf_sha256: str | None,
    post_clean_ocr_json: str | None,
    proof_artifact_json: str | None,
) -> BookPageProof:
    """Persist one page's evidence before any caller can act on its status."""

    detail: str | None = None
    if result.status is not AuditStatus.PASS:
        detail = (
            result.error
            or (result.audit.status.value if result.audit is not None else None)
            or "page proof did not complete"
        )
        if result.audit is not None and result.error is None:
            failing = [
                check.name
                for check in result.audit.checks
                if check.blocking and check.status is not AuditStatus.PASS
            ]
            detail = f"page proof audit is {result.audit.status.value}: {failing}"
    evidence = BookPageEvidence(
        document_id=document_id,
        page_index=result.page_index,
        status=result.status,
        result=result,
        detected_region_ids=tuple(detected_region_ids),
        residue_evidence=residue,
        input_artifacts=tuple(input_artifacts),
        input_problems=tuple(input_problems),
        provenance_problems=tuple(provenance_problems),
        corrections=corrections,
        reviewed_translation=reviewed_translation,
        proof_pdf_sha256=proof_pdf_sha256,
        post_clean_ocr_json=post_clean_ocr_json,
        detail=detail,
    )
    atomic_write_json(evidence_path, evidence)
    return BookPageProof(
        page_index=result.page_index,
        status=result.status,
        evidence=evidence,
        evidence_json=_relative(run_root, evidence_path) or evidence_path.name,
        proof_artifact_json=(
            None
            if proof_artifact_json is None
            else _relative(run_root, Path(proof_artifact_json))
        ),
        output_pdf=(
            None
            if result.output_pdf is None
            else _relative(run_root, Path(result.output_pdf))
        ),
        post_clean_ocr_json=post_clean_ocr_json,
        detail=detail,
    )


def _confinement_problems(
    run_root: Path, page_index: int, evidence: BookPageEvidence
) -> tuple[str, ...]:
    """Every persisted page artifact that escaped its own run root."""

    problems: list[str] = []
    for label, value in (
        ("proof PDF", evidence.result.output_pdf),
        ("source-reference PDF", evidence.result.source_reference_pdf),
        ("proof audit", evidence.result.proof_artifact_json),
    ):
        if value is None:
            continue
        if _relative(run_root, Path(value)) is None:
            problems.append(
                f"page {page_index + 1}: {label} {value!r} is outside the run root"
            )
    return tuple(problems)


def _relative(run_root: Path, path: Path) -> str | None:
    """Return one run-root-relative POSIX path, or None when it escapes."""

    try:
        resolved = candidate(run_root, path).resolve()
        relative = resolved.relative_to(run_root)
    except (OSError, ValueError):
        return None
    posix = PurePosixPath(relative).as_posix()
    return posix or None
