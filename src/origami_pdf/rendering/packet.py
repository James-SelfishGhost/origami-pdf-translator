"""Ordered representative-packet orchestration, auditing, and static reporting.

One packet is 6 to 10 ordered source pages, one strict decision artifact, and
the page proofs produced from them. Every page is accounted for even when an
earlier page fails or its declared inputs cannot be read, so one inspectable
packet artifact always records the complete ordered evidence before a typed
failure is raised.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from pydantic import Field, field_validator, model_validator

from origami_pdf.manifest import (
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_bytes,
    atomic_write_json,
)
from origami_pdf.progress import (
    PROGRESS_ARTIFACT_NAME,
    Clock,
    PageProgressState,
    RunProgressState,
    create_progress,
    finalize_progress,
    update_page_progress,
    utc_now,
    write_progress,
)
from origami_pdf.run import sha256_file
from origami_pdf.translation import (
    TranslationArtifact,
    TranslationRevisionFile,
)

from .assembly import AssemblyError, assemble_pdf
from .audit import (
    AuditCheck,
    AuditReport,
    AuditStatus,
    audit_japanese_residue,
    audit_page_boxes,
    audit_readability,
)
from .models import Disposition, NormalizedBox, RegionDisposition, boxes_overlap
from .proof_aggregate import (
    LoadedPage,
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
    page_input_drift,
    page_input_paths,
    page_order_check,
    page_proof_check,
    proof_output_drift,
    proof_status,
    raster_residue_check,
    read_bounded,
    region_coverage_check,
    reject_output_collisions,
    relative_progress_artifact,
    renamed,
    reproducibility_check,
    residue_region_ids,
    residue_waiver_check,
    resolve_page_inputs,
    searchability_check,
    text,
)
from .typeset import TypesetConfig
from .workflow import PageProofArtifact, ProofAuditError, render_page_proof

MIN_PACKET_PAGES = 6
MAX_PACKET_PAGES = 10
PACKET_ARTIFACT_NAME = "packet.audit.json"
PACKET_REPORT_NAME = "packet.report.html"
PACKET_PDF_NAME = "packet.translated.pdf"
PACKET_SOURCE_PDF_NAME = "packet.source-reference.pdf"

_MAX_PACKET_JSON_BYTES = 4 * 1024 * 1024


class PacketPageInput(StrictModel):
    """One ordered packet page and every artifact required to prove it."""

    page_index: Annotated[int, Field(ge=0)]
    source_image: Path
    ocr_json: Path
    translation_json: Path
    revision_json: Path
    scorecard_json: Path
    post_clean_ocr_json: Path | None = None

    @model_validator(mode="after")
    def inputs_are_distinct(self) -> PacketPageInput:
        paths = [
            self.source_image,
            self.ocr_json,
            self.translation_json,
            self.revision_json,
            self.scorecard_json,
        ]
        if self.post_clean_ocr_json is not None:
            paths.append(self.post_clean_ocr_json)
        if len({str(path) for path in paths}) != len(paths):
            raise ValueError("packet page inputs must reference distinct paths")
        return self


class PacketBuildSpec(StrictModel):
    """The exact ordered packet a reviewer asked to be rendered."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    decision_json: Path
    pages: Annotated[
        tuple[PacketPageInput, ...],
        Field(min_length=MIN_PACKET_PAGES, max_length=MAX_PACKET_PAGES),
    ]

    @model_validator(mode="after")
    def pages_are_unique_and_ordered(self) -> PacketBuildSpec:
        indexes = [page.page_index for page in self.pages]
        if len(indexes) != len(set(indexes)):
            raise ValueError("packet page indexes must be unique")
        if indexes != sorted(indexes):
            raise ValueError(
                "packet pages must be listed in ascending source document order"
            )
        return self


class PacketLayoutRevision(StrictModel):
    """One reviewed geometry decision: where English lands, what may be erased.

    ``replacement_box`` moves translated English only; ``cleanup_box`` widens the
    erased source mask only; ``cleanup_excluded_boxes`` preserves exact source
    pixels inside that erased mask and authorizes no text and no erasure;
    ``marker_cleanup_boxes`` re-enables the base cleanup mask inside one exact
    window of the padding that protects a detected marker, and authorizes no text,
    no wider mask, and no marker pixel. No one of the four authorizes another, and
    a revision that decides nothing is rejected.
    """

    page_index: Annotated[int, Field(ge=0)]
    region_id: NonEmptyString
    replacement_box: NormalizedBox | None = None
    cleanup_box: NormalizedBox | None = None
    cleanup_excluded_boxes: tuple[NormalizedBox, ...] = ()
    marker_cleanup_boxes: tuple[NormalizedBox, ...] = ()
    supplemental_cleanup_boxes: tuple[NormalizedBox, ...] = ()
    orientation: Literal["horizontal", "vertical"] | None = None
    reason: NonEmptyString

    @model_validator(mode="after")
    def revision_decides_something(self) -> PacketLayoutRevision:
        if not self.reason.strip():
            raise ValueError("layout revision reason must not be blank")
        if (
            self.replacement_box is None
            and self.cleanup_box is None
            and not self.cleanup_excluded_boxes
            and not self.marker_cleanup_boxes
            and not self.supplemental_cleanup_boxes
            and self.orientation is None
        ):
            raise ValueError(
                "a layout revision must set a replacement box, a cleanup box, a "
                "cleanup exclusion, a marker cleanup window, a supplemental "
                "cleanup box, or an orientation"
            )
        duplicates = len(self.cleanup_excluded_boxes) - len(
            {
                (box.left, box.top, box.right, box.bottom)
                for box in self.cleanup_excluded_boxes
            }
        )
        if duplicates:
            raise ValueError("cleanup exclusion boxes must be distinct")
        window_duplicates = len(self.marker_cleanup_boxes) - len(
            {
                (box.left, box.top, box.right, box.bottom)
                for box in self.marker_cleanup_boxes
            }
        )
        if window_duplicates:
            raise ValueError("marker cleanup windows must be distinct")
        supplemental_duplicates = len(self.supplemental_cleanup_boxes) - len(
            {
                (box.left, box.top, box.right, box.bottom)
                for box in self.supplemental_cleanup_boxes
            }
        )
        if supplemental_duplicates:
            raise ValueError("supplemental cleanup boxes must be distinct")
        for index, window in enumerate(self.marker_cleanup_boxes, start=1):
            contradicted = sorted(
                exclusion_index
                for exclusion_index, exclusion in enumerate(
                    self.cleanup_excluded_boxes, start=1
                )
                if boxes_overlap(window, exclusion)
            )
            if contradicted:
                raise ValueError(
                    f"marker cleanup window #{index} overlaps cleanup exclusions "
                    f"{contradicted} the same revision ordered preserved"
                )
        return self


class PacketResidueWaiver(StrictModel):
    """One reviewed residue exception bound to exact page, region, and evidence."""

    page_index: Annotated[int, Field(ge=0)]
    region_id: NonEmptyString
    evidence_path: NonEmptyString
    evidence_sha256: Sha256
    reason: NonEmptyString

    @model_validator(mode="after")
    def waiver_is_exact(self) -> PacketResidueWaiver:
        if not self.reason.strip():
            raise ValueError("residue waiver reason must not be blank")
        relative = PurePosixPath(self.evidence_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(
                "residue waiver evidence_path must be a relative path without '..'"
            )
        return self


class PacketDecisionFile(StrictModel):
    """Timezone-aware human decisions applied to one identified packet."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    reviewer: NonEmptyString
    reviewed_at: datetime
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=MIN_PACKET_PAGES, max_length=MAX_PACKET_PAGES),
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
    def decisions_are_unique_and_in_packet(self) -> PacketDecisionFile:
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
            raise ValueError(f"decisions reference pages outside the packet: {outside}")
        return self


class PacketPageText(StrictModel):
    """The English one assembled packet position must carry, in packet order."""

    page_index: Annotated[int, Field(ge=0)]
    english: tuple[NonEmptyString, ...] = ()


class PacketResidueEvidence(StrictModel):
    """Post-clean OCR evidence that a residue waiver may be bound to."""

    page_index: Annotated[int, Field(ge=0)]
    evidence_path: NonEmptyString
    evidence_sha256: Sha256
    residue_region_ids: tuple[NonEmptyString, ...] = ()


class PacketPageResult(StrictModel):
    """One page's rendered evidence, whether it passed or failed.

    Every hash is recorded exactly as the packet observed it. A page whose input
    paths could not be resolved, read, or hashed has no hashes to record, so the
    digests are optional and a passing page must supply all of them.
    """

    page_index: Annotated[int, Field(ge=0)]
    status: AuditStatus
    source_image: NonEmptyString
    source_image_sha256: Sha256 | None = None
    ocr_sha256: Sha256 | None = None
    translation_sha256: Sha256 | None = None
    revision_sha256: Sha256 | None = None
    scorecard_sha256: Sha256 | None = None
    post_clean_ocr_sha256: Sha256 | None = None
    layout_revision_region_ids: tuple[NonEmptyString, ...] = ()
    cleanup_override_region_ids: tuple[NonEmptyString, ...] = ()
    cleanup_exclusion_region_ids: tuple[NonEmptyString, ...] = ()
    marker_cleanup_region_ids: tuple[NonEmptyString, ...] = ()
    residue_region_ids: tuple[NonEmptyString, ...] = ()
    proof_artifact_json: NonEmptyString | None = None
    output_pdf: NonEmptyString | None = None
    output_pdf_sha256: Sha256 | None = None
    source_reference_pdf: NonEmptyString | None = None
    cleaned_image: NonEmptyString | None = None
    dispositions: tuple[RegionDisposition, ...] = ()
    audit: AuditReport | None = None
    error: NonEmptyString | None = None

    @model_validator(mode="after")
    def evidence_matches_status(self) -> PacketPageResult:
        if self.status is AuditStatus.PASS:
            if self.audit is None or self.audit.status is not AuditStatus.PASS:
                raise ValueError("a passing packet page requires a passing page audit")
            missing = [
                name
                for name, value in (
                    ("source_image_sha256", self.source_image_sha256),
                    ("ocr_sha256", self.ocr_sha256),
                    ("translation_sha256", self.translation_sha256),
                    ("revision_sha256", self.revision_sha256),
                    ("scorecard_sha256", self.scorecard_sha256),
                    ("output_pdf", self.output_pdf),
                    ("output_pdf_sha256", self.output_pdf_sha256),
                    ("source_reference_pdf", self.source_reference_pdf),
                    ("proof_artifact_json", self.proof_artifact_json),
                )
                if value is None
            ]
            if missing:
                raise ValueError("a passing packet page requires " + ", ".join(missing))
            if self.error is not None:
                raise ValueError("a passing packet page cannot record an error")
            return self
        if self.audit is None and self.error is None:
            raise ValueError(
                "a non-passing packet page requires an audit report or an error"
            )
        return self


class PacketArtifact(StrictModel):
    """The inspectable record of one packet run, persisted before any failure."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    spec_sha256: Sha256
    decision_sha256: Sha256
    reviewer: NonEmptyString
    reviewed_at: datetime
    status: AuditStatus
    pages: Annotated[
        tuple[PacketPageResult, ...], Field(min_length=1, max_length=MAX_PACKET_PAGES)
    ]
    residue_waivers: tuple[PacketResidueWaiver, ...] = ()
    layout_revisions: tuple[PacketLayoutRevision, ...] = ()
    packet_pdf: NonEmptyString | None = None
    packet_pdf_sha256: Sha256 | None = None
    source_reference_pdf: NonEmptyString | None = None
    source_reference_pdf_sha256: Sha256 | None = None
    report_html: NonEmptyString | None = None
    checks: Annotated[tuple[AuditCheck, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def status_matches_checks(self) -> PacketArtifact:
        indexes = [page.page_index for page in self.pages]
        if indexes != sorted(set(indexes)):
            raise ValueError("packet page results must be unique and in packet order")
        if self.status is not packet_status(self.checks):
            raise ValueError("packet status must be derived from its blocking checks")
        if self.status is AuditStatus.PASS:
            effective = effective_pages(
                self.pages,
                self.residue_waivers,
                waivers_validated=check_passed(self.checks, "packet_residue_waivers"),
            )
            unproven = [
                page.page_index + 1
                for page in self.pages
                if effective.statuses[page.page_index] is not AuditStatus.PASS
            ]
            if unproven:
                raise ValueError(
                    "a passing packet requires every page proof audit to pass or to "
                    f"carry exact residue waivers: source pages {unproven} do not"
                )
        return self

    def check(self, name: str) -> AuditCheck:
        for item in self.checks:
            if item.name == name:
                return item
        raise KeyError(name)


class PacketError(RuntimeError):
    """Raised after an incomplete or non-passing packet's evidence is persisted."""

    def __init__(
        self,
        artifact: PacketArtifact,
        artifact_path: Path,
        *,
        progress_error: Exception | None = None,
    ) -> None:
        self.artifact = artifact
        self.artifact_path = artifact_path
        self.progress_error = progress_error
        blocking = [
            check.name
            for check in artifact.checks
            if check.blocking and check.status is not AuditStatus.PASS
        ]
        detail = (
            ""
            if progress_error is None
            else f"; final progress update failed: {progress_error}"
        )
        super().__init__(
            f"packet audit status is {artifact.status}; "
            f"blocking checks {blocking}; evidence persisted at {artifact_path}{detail}"
        )


def read_packet_build_spec(path: Path) -> PacketBuildSpec:
    """Read one bounded, strictly validated packet specification."""

    return PacketBuildSpec.model_validate_json(_read_bounded(Path(path)))


def read_packet_decision_file(path: Path) -> PacketDecisionFile:
    """Read one bounded, strictly validated packet decision artifact."""

    return PacketDecisionFile.model_validate_json(_read_bounded(Path(path)))


def read_packet_artifact(path: Path) -> PacketArtifact:
    """Read one bounded, strictly validated persisted packet artifact."""

    return PacketArtifact.model_validate_json(_read_bounded(Path(path)))


def packet_status(checks: Sequence[AuditCheck]) -> AuditStatus:
    """Fail on any blocking failure, block on any unproven blocking check."""

    return proof_status(checks)


def audit_packet_page_order(
    packet_pdf: str | Path, expected: Sequence[PacketPageText]
) -> AuditCheck:
    """Verify each assembled position carries exactly its own source page English."""

    return page_order_check(
        packet_pdf, expected, name="packet_page_order", label="packet"
    )


def audit_packet_searchability(
    packet_pdf: str | Path, expected: Sequence[PacketPageText]
) -> AuditCheck:
    """Verify every assembled page that replaced text yields selectable English."""

    return searchability_check(
        packet_pdf, expected, name="packet_searchability", label="packet"
    )


def audit_packet_residue_waivers(
    waivers: Sequence[PacketResidueWaiver],
    evidence: Sequence[PacketResidueEvidence],
    packet_page_indexes: Sequence[int],
) -> AuditCheck:
    """Verify every residue waiver names real, exactly hashed, observed residue."""

    return residue_waiver_check(
        waivers,
        evidence,
        packet_page_indexes,
        name="packet_residue_waivers",
        label="packet",
    )


def audit_packet_correction_provenance(
    reviewed: Mapping[int, tuple[TranslationArtifact, TranslationRevisionFile]],
    *,
    cleanup_overrides: Sequence[PacketLayoutRevision] = (),
    cleanup_exclusions: Sequence[PacketLayoutRevision] = (),
    marker_cleanup_windows: Sequence[PacketLayoutRevision] = (),
    supplemental_cleanup_boxes: Sequence[PacketLayoutRevision] = (),
) -> AuditCheck:
    """Verify every reviewed correction is covered by its revision provenance.

    Reviewed cleanup masks, exclusions, marker cleanup windows, and supplemental
    cleanup boxes change no translation, so they cannot be covered by a revision
    file. They are named here instead, so the blocking provenance record always
    discloses the exact source geometry a human authorized erasing, the exact
    source geometry a human ordered preserved, and the exact window of protected
    marker padding a human reopened.
    """

    problems: list[str] = []
    corrections = 0
    for page_index in sorted(reviewed):
        translation, revision = reviewed[page_index]
        page_problems, page_corrections = page_correction_problems(
            page_index, translation, revision
        )
        problems.extend(page_problems)
        corrections += page_corrections
    return correction_provenance_check(
        name="packet_correction_provenance",
        reviewed_pages=len(reviewed),
        problems=problems,
        corrections=corrections,
        cleanup_overrides=cleanup_overrides,
        cleanup_exclusions=cleanup_exclusions,
        marker_cleanup_windows=marker_cleanup_windows,
        supplemental_cleanup_boxes=supplemental_cleanup_boxes,
    )


def audit_packet_region_coverage(
    expected: Mapping[int, Sequence[str]],
    dispositions: Sequence[RegionDisposition],
) -> AuditCheck:
    """Verify every detected source region has exactly one packet disposition."""

    return region_coverage_check(expected, dispositions, name="packet_region_coverage")


def render_packet(
    source_pdf: Path,
    spec_json: Path,
    output_dir: Path,
    *,
    artifact_json: Path | None = None,
    report_html: Path | None = None,
    typeset_config: TypesetConfig | None = None,
    clock: Clock = utc_now,
) -> PacketArtifact:
    """Render, assemble, audit, and report one ordered representative packet."""

    spec_path = Path(spec_json).expanduser().resolve(strict=True)
    spec = read_packet_build_spec(spec_path)
    spec_sha256 = sha256_file(spec_path)
    spec_root = spec_path.parent

    decision_path = _resolve(spec_root, spec.decision_json)
    decision = read_packet_decision_file(decision_path)
    decision_sha256 = sha256_file(decision_path)

    source = Path(source_pdf).expanduser().resolve(strict=True)
    document_id = sha256_file(source)
    if spec.document_id != document_id:
        raise ValueError("packet spec document_id does not match the source PDF")
    if decision.document_id != document_id:
        raise ValueError("packet decision document_id does not match the source PDF")
    page_indexes = tuple(page.page_index for page in spec.pages)
    if decision.page_indexes != page_indexes:
        raise ValueError(
            "packet decision page order does not match the packet spec order"
        )

    resolutions = tuple(
        resolve_page_inputs(spec_root, page, hasher=sha256_file) for page in spec.pages
    )
    resolved = tuple(item.resolved for item in resolutions if item.resolved is not None)
    destination_root = Path(output_dir).expanduser().resolve()
    artifact_path = (
        Path(artifact_json).expanduser()
        if artifact_json is not None
        else destination_root / PACKET_ARTIFACT_NAME
    )
    report_path = (
        Path(report_html).expanduser()
        if report_html is not None
        else destination_root / PACKET_REPORT_NAME
    )
    packet_pdf_path = destination_root / PACKET_PDF_NAME
    reference_pdf_path = destination_root / PACKET_SOURCE_PDF_NAME
    progress_path = destination_root / PROGRESS_ARTIFACT_NAME
    reject_output_collisions(
        (spec_path, decision_path, source, *page_input_paths(resolutions)),
        (
            artifact_path,
            report_path,
            packet_pdf_path,
            reference_pdf_path,
            progress_path,
        ),
        label="packet",
    )
    destination_root.mkdir(parents=True, exist_ok=True)
    progress = create_progress(
        document_id, page_indexes, clock=clock, stage="preparing packet"
    )
    write_progress(progress_path, progress)

    loaded: dict[int, LoadedPage] = {}
    input_problems: list[str] = []
    for item in resolutions:
        if item.resolved is None:
            input_problems.append(f"page {item.page_index + 1}: {item.failure()}")
            continue
        try:
            loaded[item.page_index] = load_page(item.resolved, document_id)
        except (OSError, ValueError) as error:
            input_problems.append(f"page {item.page_index + 1}: {error}")
    for revision in decision.layout_revisions:
        reviewed_page = loaded.get(revision.page_index)
        if reviewed_page is None:
            continue
        if all(
            region.region_id != revision.region_id
            for region in reviewed_page.ocr_page.regions
        ):
            input_problems.append(
                f"page {revision.page_index + 1}: layout revision names unknown "
                f"region {revision.region_id!r}"
            )

    residue_evidence = _residue_evidence(resolved)
    observed_residue = {
        item.page_index: item.residue_region_ids for item in residue_evidence
    }

    results: list[PacketPageResult] = []
    for item in resolutions:
        progress = update_page_progress(
            progress,
            item.page_index,
            PageProgressState.RUNNING,
            stage=f"rendering page {item.page_index + 1}",
            clock=clock,
        )
        write_progress(progress_path, progress)
        revisions = tuple(
            revision
            for revision in decision.layout_revisions
            if revision.page_index == item.page_index
        )
        result = _render_page(
            source,
            item,
            loaded.get(item.page_index),
            destination_root,
            revisions,
            typeset_config,
            observed_residue.get(item.page_index, ()),
        )
        results.append(result)
        if result.status is AuditStatus.PASS:
            page_state = PageProgressState.COMPLETE
        elif result.audit is not None:
            page_state = PageProgressState.NEEDS_REVIEW
        else:
            page_state = PageProgressState.FAILED
        progress = update_page_progress(
            progress,
            item.page_index,
            page_state,
            stage=f"page {item.page_index + 1} {page_state.value}",
            clock=clock,
            source_artifact=relative_progress_artifact(
                result.source_reference_pdf, destination_root
            ),
            output_artifact=relative_progress_artifact(
                result.output_pdf, destination_root
            ),
            audit_artifact=relative_progress_artifact(
                result.proof_artifact_json, destination_root
            ),
            error=(
                result.error or "page proof did not complete"
                if page_state is PageProgressState.FAILED
                else None
            ),
        )
        write_progress(progress_path, progress)

    packet_pdf: Path | None = None
    reference_pdf: Path | None = None
    assembly_error: str | None = None
    incomplete = [
        result.page_index + 1
        for result in results
        if result.output_pdf is None or result.source_reference_pdf is None
    ]
    if incomplete:
        assembly_error = (
            f"assembly was skipped because source pages {incomplete} produced no "
            "page PDF"
        )
    else:
        try:
            packet_pdf = assemble_pdf(
                [str(result.output_pdf) for result in results],
                packet_pdf_path,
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
                reference_pdf_path,
            )
        except AssemblyError as error:
            packet_pdf = None
            reference_pdf = None
            assembly_error = str(error)

    checks = _packet_checks(
        page_indexes=page_indexes,
        resolved=resolved,
        loaded=loaded,
        decision=decision,
        residue_evidence=residue_evidence,
        results=tuple(results),
        input_problems=tuple(input_problems),
        packet_pdf=packet_pdf,
        reference_pdf=reference_pdf,
        assembly_error=assembly_error,
        source=source,
        document_id=document_id,
    )
    artifact = PacketArtifact(
        document_id=document_id,
        spec_sha256=spec_sha256,
        decision_sha256=decision_sha256,
        reviewer=decision.reviewer,
        reviewed_at=decision.reviewed_at,
        status=packet_status(checks),
        pages=tuple(results),
        residue_waivers=decision.residue_waivers,
        layout_revisions=decision.layout_revisions,
        packet_pdf=None if packet_pdf is None else str(packet_pdf),
        packet_pdf_sha256=None if packet_pdf is None else sha256_file(packet_pdf),
        source_reference_pdf=None if reference_pdf is None else str(reference_pdf),
        source_reference_pdf_sha256=(
            None if reference_pdf is None else sha256_file(reference_pdf)
        ),
        report_html=str(report_path),
        checks=checks,
    )
    atomic_write_json(artifact_path, artifact)
    atomic_write_bytes(
        report_path, render_packet_report(artifact, report_path).encode("utf-8")
    )
    if artifact.status is AuditStatus.PASS:
        final_status = RunProgressState.COMPLETE
    elif any(page.state is PageProgressState.FAILED for page in progress.pages):
        final_status = RunProgressState.FAILED
    else:
        final_status = RunProgressState.NEEDS_REVIEW
    final_stage = {
        RunProgressState.COMPLETE: "packet complete",
        RunProgressState.NEEDS_REVIEW: "review required",
        RunProgressState.FAILED: "packet failed",
    }[final_status]
    try:
        progress = finalize_progress(
            progress,
            result_artifact=relative_progress_artifact(artifact_path, destination_root),
            report_artifact=relative_progress_artifact(report_path, destination_root),
            stage=final_stage,
            final_status=final_status,
            clock=clock,
        )
        write_progress(progress_path, progress)
    except (OSError, ValueError) as progress_error:
        if artifact.status is not AuditStatus.PASS:
            raise PacketError(
                artifact, artifact_path, progress_error=progress_error
            ) from progress_error
        raise
    if artifact.status is not AuditStatus.PASS:
        raise PacketError(artifact, artifact_path)
    return artifact


def render_packet_report(artifact: PacketArtifact, report_path: Path) -> str:
    """Build one static, fully escaped HTML review report with relative links."""

    report_dir = Path(report_path).expanduser().resolve().parent
    effective = effective_pages(
        artifact.pages,
        artifact.residue_waivers,
        waivers_validated=check_passed(artifact.checks, "packet_residue_waivers"),
    )
    lines: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Packet review {text(artifact.document_id[:12])}</title>",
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
        "<h1>Representative packet review</h1>",
        "<dl>",
        f"<dt>Document</dt><dd><code>{text(artifact.document_id)}</code></dd>",
        f"<dt>Reviewer</dt><dd>{text(artifact.reviewer)}</dd>",
        f"<dt>Reviewed at</dt><dd>{text(artifact.reviewed_at.isoformat())}</dd>",
        (
            f'<dt>Packet status</dt><dd class="{text(artifact.status.value)}">'
            f"{text(artifact.status.value)}</dd>"
        ),
        f"<dt>Pages</dt><dd>{len(artifact.pages)}</dd>",
        "</dl>",
        "<h2>Packet artifacts</h2>",
        "<ul>",
    ]
    for label, target in (
        ("Translated packet PDF", artifact.packet_pdf),
        ("Source-reference packet PDF", artifact.source_reference_pdf),
    ):
        lines.append(f"<li>{text(label)}: {link(target, report_dir)}</li>")
    lines.append("</ul>")

    lines.append("<h2>Packet checks</h2>")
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
        if page.layout_revision_region_ids:
            lines.append(
                "<p>Reviewed placement overrides: "
                + text(", ".join(page.layout_revision_region_ids))
                + "</p>"
            )
        if page.cleanup_override_region_ids:
            lines.append(
                "<p>Reviewed cleanup mask overrides: "
                + text(", ".join(page.cleanup_override_region_ids))
                + "</p>"
            )
        if page.cleanup_exclusion_region_ids:
            lines.append(
                "<p>Reviewed protected cleanup exclusions: "
                + text(", ".join(page.cleanup_exclusion_region_ids))
                + "</p>"
            )
        if page.marker_cleanup_region_ids:
            lines.append(
                "<p>Reviewed marker cleanup windows: "
                + text(", ".join(page.marker_cleanup_region_ids))
                + "</p>"
            )
        if page.residue_region_ids:
            lines.append(
                "<p>Observed raster Japanese residue: "
                + text(", ".join(page.residue_region_ids))
                + "</p>"
            )
        if page.page_index in effective.waived:
            lines.append(
                "<p>This page fails its own raster residue audit and reaches the "
                "packet only through exact residue waivers for "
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
        if page.dispositions:
            lines.append(
                "<table><tr><th>Region</th><th>Disposition</th><th>English</th>"
                "<th>Evidence</th></tr>"
            )
            for disposition in page.dispositions:
                lines.append(
                    f"<tr><td>{text(disposition.region_id)}</td>"
                    f"<td>{text(disposition.disposition.value)}</td>"
                    f"<td>{text(disposition.english or '')}</td>"
                    f"<td>{text(disposition.evidence or '')}</td></tr>"
                )
            lines.append("</table>")
        lines.append("</section>")
    lines.append("</body>")
    lines.append("</html>")
    return "\n".join(lines) + "\n"


def _packet_checks(
    *,
    page_indexes: Sequence[int],
    resolved: Sequence[ResolvedPage],
    loaded: Mapping[int, LoadedPage],
    decision: PacketDecisionFile,
    residue_evidence: Sequence[PacketResidueEvidence],
    results: Sequence[PacketPageResult],
    input_problems: Sequence[str],
    packet_pdf: Path | None,
    reference_pdf: Path | None,
    assembly_error: str | None,
    source: Path,
    document_id: str,
) -> tuple[AuditCheck, ...]:
    page_order = list(page_indexes)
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
    waiver_check = audit_packet_residue_waivers(
        decision.residue_waivers, residue_evidence, page_order
    )
    effective = effective_pages(
        results,
        decision.residue_waivers,
        waivers_validated=waiver_check.status is AuditStatus.PASS,
    )
    checks: list[AuditCheck] = [
        AuditCheck(
            name="packet_page_set",
            status=AuditStatus.PASS,
            blocking=True,
            message=(
                f"{len(page_order)} unique source pages "
                f"{[index + 1 for index in page_order]} are rendered in ascending "
                "document order"
            ),
        ),
        inputs_check(
            input_problems, len(page_order), name="packet_inputs", label="packet"
        ),
        audit_packet_correction_provenance(
            {
                page_index: (page.translation, page.revision)
                for page_index, page in loaded.items()
            },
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
        page_proof_check(results, effective, name="packet_page_proofs"),
        audit_packet_region_coverage(
            {
                page_index: [region.region_id for region in page.ocr_page.regions]
                for page_index, page in loaded.items()
            },
            [disposition for result in results for disposition in result.dispositions],
        ),
        aggregate_page_check(results, "page_boxes", "packet_page_geometry"),
        aggregate_page_check(
            results, "visual_integrity_outside_masks", "packet_visual_integrity"
        ),
        raster_residue_check(results, effective, name="packet_raster_residue"),
    ]
    if packet_pdf is None or reference_pdf is None:
        blocked = assembly_error or "the packet PDFs were not assembled"
        checks.extend(
            AuditCheck(
                name=name,
                status=AuditStatus.NOT_RUN,
                blocking=True,
                message=blocked,
            )
            for name in (
                "packet_readability",
                "packet_page_boxes",
                "packet_page_order",
                "packet_searchability",
                "packet_unicode_residue",
            )
        )
    else:
        checks.extend(
            (
                renamed(audit_readability(packet_pdf), "packet_readability"),
                renamed(
                    audit_page_boxes(reference_pdf, packet_pdf), "packet_page_boxes"
                ),
                audit_packet_page_order(packet_pdf, expected_text),
                audit_packet_searchability(packet_pdf, expected_text),
                renamed(audit_japanese_residue(packet_pdf), "packet_unicode_residue"),
            )
        )
    checks.append(
        reproducibility_check(
            name="packet_reproducibility",
            label="packet",
            source=source,
            document_id=document_id,
            inputs=page_input_drift(resolved),
            outputs=proof_output_drift(results),
            hasher=sha256_file,
        )
    )
    return tuple(checks)


def _residue_evidence(
    resolved: Sequence[ResolvedPage],
) -> tuple[PacketResidueEvidence, ...]:
    evidence: list[PacketResidueEvidence] = []
    for page in resolved:
        if (
            page.post_clean_ocr_json is None
            or page.post_clean_ocr_sha256 is None
            or page.declared_post_clean_ocr is None
        ):
            continue
        observed = residue_region_ids(page.post_clean_ocr_json)
        if observed is None:
            continue
        evidence.append(
            PacketResidueEvidence(
                page_index=page.page_index,
                evidence_path=page.declared_post_clean_ocr,
                evidence_sha256=page.post_clean_ocr_sha256,
                residue_region_ids=observed,
            )
        )
    return tuple(evidence)


def _render_page(
    source: Path,
    resolution: PageResolution,
    loaded: LoadedPage | None,
    destination_root: Path,
    revisions: Sequence[PacketLayoutRevision],
    typeset_config: TypesetConfig | None,
    residue_region_ids: Sequence[str],
) -> PacketPageResult:
    page = resolution.resolved
    common = {
        "page_index": resolution.page_index,
        "source_image": str(resolution.source_image),
        "source_image_sha256": None if page is None else page.source_image_sha256,
        "ocr_sha256": None if page is None else page.ocr_sha256,
        "translation_sha256": None if page is None else page.translation_sha256,
        "revision_sha256": None if page is None else page.revision_sha256,
        "scorecard_sha256": None if page is None else page.scorecard_sha256,
        "post_clean_ocr_sha256": None if page is None else page.post_clean_ocr_sha256,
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
        "residue_region_ids": tuple(residue_region_ids),
    }
    if page is None:
        return PacketPageResult(
            status=AuditStatus.FAIL,
            error=resolution.failure(),
            **common,
        )
    if loaded is None:
        return PacketPageResult(
            status=AuditStatus.FAIL,
            error="page inputs failed identity or schema validation",
            **common,
        )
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
    bundle = destination_root / "pages" / f"page-{page.page_index + 1:04d}"
    artifact_path = bundle / "audit.json"
    proof: PageProofArtifact | None = None
    error: str | None = None
    try:
        proof = render_page_proof(
            source,
            page.source_image,
            page.ocr_json,
            page.translation_json,
            bundle / "proof.pdf",
            artifact_json=artifact_path,
            bundle_dir=bundle,
            post_clean_ocr_json=page.post_clean_ocr_json,
            typeset_config=typeset_config,
            placement_overrides=boxes or None,
            placement_orientation_overrides=orientations or None,
            cleanup_overrides=cleanup_boxes or None,
            cleanup_exclusions=cleanup_exclusion_boxes or None,
            marker_cleanup_overrides=marker_cleanup_windows or None,
            supplemental_cleanup_overrides=supplemental_cleanup_boxes or None,
        )
    except ProofAuditError as failure:
        proof = failure.artifact
        error = str(failure)
    except (OSError, ValueError, RuntimeError) as failure:
        error = f"page proof did not complete: {failure}"
    if proof is None:
        return PacketPageResult(status=AuditStatus.FAIL, error=error, **common)
    return PacketPageResult(
        status=proof.audit.status,
        proof_artifact_json=str(artifact_path),
        output_pdf=proof.output_pdf,
        output_pdf_sha256=proof.output_pdf_sha256,
        source_reference_pdf=proof.source_reference_pdf,
        cleaned_image=proof.cleaned_image,
        dispositions=proof.dispositions,
        audit=proof.audit,
        error=error,
        **common,
    )


def _resolve(spec_root: Path, path: Path) -> Path:
    return candidate(spec_root, path).resolve(strict=True)


def _read_bounded(path: Path) -> bytes:
    return read_bounded(path, limit=_MAX_PACKET_JSON_BYTES, label="packet")
