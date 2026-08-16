"""Ordered representative-packet orchestration, auditing, and static reporting.

One packet is 6 to 10 ordered source pages, one strict decision artifact, and
the page proofs produced from them. Every page is accounted for even when an
earlier page fails or its declared inputs cannot be read, so one inspectable
packet artifact always records the complete ordered evidence before a typed
failure is raised.
"""

from __future__ import annotations

import html
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, field_validator, model_validator
from pypdf import PdfReader

from origami_pdf.manifest import (
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_bytes,
    atomic_write_json,
)
from origami_pdf.ocr import OCRPage, read_ocr_page
from origami_pdf.progress import (
    PROGRESS_ARTIFACT_NAME,
    Clock,
    PageProgressState,
    RunProgressState,
    create_progress,
    finalize_progress,
    relative_artifact_path,
    update_page_progress,
    utc_now,
    write_progress,
)
from origami_pdf.run import sha256_file
from origami_pdf.translation import (
    TranslationArtifact,
    TranslationRevisionFile,
    TranslationScorecard,
    audit_translation_scorecard,
    read_translation_scorecard,
)

from .assembly import AssemblyError, assemble_pdf
from .audit import (
    _JAPANESE_PATTERN,
    AuditCheck,
    AuditReport,
    AuditStatus,
    _normalize_whitespace,
    audit_japanese_residue,
    audit_page_boxes,
    audit_readability,
)
from .models import Disposition, NormalizedBox, RegionDisposition, boxes_overlap
from .typeset import TypesetConfig
from .workflow import PageProofArtifact, ProofAuditError, render_page_proof

MIN_PACKET_PAGES = 6
MAX_PACKET_PAGES = 10
PACKET_ARTIFACT_NAME = "packet.audit.json"
PACKET_REPORT_NAME = "packet.report.html"
PACKET_PDF_NAME = "packet.translated.pdf"
PACKET_SOURCE_PDF_NAME = "packet.source-reference.pdf"

_MAX_PACKET_JSON_BYTES = 4 * 1024 * 1024

_RASTER_RESIDUE_CHECK = "raster_japanese_residue"
# Only a raster residue *finding* is ever waivable. Every other way that page
# check can fail -- post-clean OCR that cannot be read, or post-clean OCR that
# does not belong to the rendered page -- must keep failing, so a waiver is bound
# to this exact finding message produced by audit_raster_japanese_residue.
_RASTER_RESIDUE_FINDING = "raster OCR found Japanese residue:"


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
            and self.orientation is None
        ):
            raise ValueError(
                "a layout revision must set a replacement box, a cleanup box, a "
                "cleanup exclusion, a marker cleanup window, or an orientation"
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
            effective = _effective_pages(
                self.pages,
                self.residue_waivers,
                waivers_validated=_check_passed(
                    self.checks, "packet_residue_waivers"
                ),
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


@dataclass(frozen=True, slots=True)
class _ResolvedPage:
    """Existing, hashed input paths for one packet page."""

    page_index: int
    source_image: Path
    ocr_json: Path
    translation_json: Path
    revision_json: Path
    scorecard_json: Path
    post_clean_ocr_json: Path | None
    declared_post_clean_ocr: str | None
    source_image_sha256: str
    ocr_sha256: str
    translation_sha256: str
    revision_sha256: str
    scorecard_sha256: str
    post_clean_ocr_sha256: str | None


@dataclass(frozen=True, slots=True)
class _PageResolution:
    """One packet page's hashed inputs, or exactly why they are unusable.

    ``declared`` holds every input path the spec named for this page, made
    absolute without requiring it to exist, so a page that cannot be read still
    guards its own paths against being written by a packet output.
    """

    page_index: int
    source_image: Path
    declared: tuple[Path, ...]
    resolved: _ResolvedPage | None
    error: str | None

    def failure(self) -> str:
        """The exact reason these inputs are unusable, never blank."""

        return self.error or "page inputs could not be resolved"


@dataclass(frozen=True, slots=True)
class _LoadedPage:
    """Strictly validated, identity-checked models for one packet page."""

    ocr_page: OCRPage
    translation: TranslationArtifact
    revision: TranslationRevisionFile
    scorecard: TranslationScorecard


@dataclass(frozen=True, slots=True)
class _EffectivePages:
    """Every page's status once validated exact residue waivers are applied."""

    statuses: Mapping[int, AuditStatus]
    waived: Mapping[int, tuple[str, ...]]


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

    if any(check.blocking and check.status is AuditStatus.FAIL for check in checks):
        return AuditStatus.FAIL
    if any(check.blocking and check.status is not AuditStatus.PASS for check in checks):
        return AuditStatus.BLOCKED
    return AuditStatus.PASS


def audit_packet_page_order(
    packet_pdf: str | Path, expected: Sequence[PacketPageText]
) -> AuditCheck:
    """Verify each assembled position carries exactly its own source page English."""

    try:
        texts = _packet_page_texts(Path(packet_pdf))
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name="packet_page_order",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot extract assembled packet text: {error}",
        )
    if len(texts) != len(expected):
        return AuditCheck(
            name="packet_page_order",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"assembled packet has {len(texts)} pages; "
                f"the packet declares {len(expected)}"
            ),
        )
    problems: list[str] = []
    for position, (text, page) in enumerate(zip(texts, expected, strict=True)):
        normalized = _normalize_whitespace(text)
        missing = [
            english
            for english in page.english
            if _normalize_whitespace(english) not in normalized
        ]
        if missing:
            problems.append(
                f"position {position + 1} does not carry source page "
                f"{page.page_index + 1} English: {sorted(missing)}"
            )
    if problems:
        return AuditCheck(
            name="packet_page_order",
            status=AuditStatus.FAIL,
            blocking=True,
            message="assembled packet order is wrong: " + "; ".join(problems),
        )
    return AuditCheck(
        name="packet_page_order",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(expected)} assembled positions carry their own source page "
            "English in packet order"
        ),
    )


def audit_packet_searchability(
    packet_pdf: str | Path, expected: Sequence[PacketPageText]
) -> AuditCheck:
    """Verify every assembled page that replaced text yields selectable English."""

    try:
        texts = _packet_page_texts(Path(packet_pdf))
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name="packet_searchability",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot extract assembled packet text: {error}",
        )
    if len(texts) != len(expected):
        return AuditCheck(
            name="packet_searchability",
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"assembled packet has {len(texts)} pages; "
                f"the packet declares {len(expected)}"
            ),
        )
    silent = [
        page.page_index + 1
        for text, page in zip(texts, expected, strict=True)
        if page.english and not _normalize_whitespace(text)
    ]
    if silent:
        return AuditCheck(
            name="packet_searchability",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"no English is selectable on source pages: {silent}",
        )
    return AuditCheck(
        name="packet_searchability",
        status=AuditStatus.PASS,
        blocking=True,
        message=f"English is selectable on all {len(expected)} assembled pages",
    )


def audit_packet_residue_waivers(
    waivers: Sequence[PacketResidueWaiver],
    evidence: Sequence[PacketResidueEvidence],
    packet_page_indexes: Sequence[int],
) -> AuditCheck:
    """Verify every residue waiver names real, exactly hashed, observed residue."""

    if not waivers:
        return AuditCheck(
            name="packet_residue_waivers",
            status=AuditStatus.PASS,
            blocking=True,
            message="no residue waivers were declared",
        )
    pages = set(packet_page_indexes)
    by_page = {item.page_index: item for item in evidence}
    problems: list[str] = []
    for waiver in waivers:
        label = f"page {waiver.page_index + 1} region {waiver.region_id!r}"
        if waiver.page_index not in pages:
            problems.append(f"{label} is outside the packet")
            continue
        proof = by_page.get(waiver.page_index)
        if proof is None:
            problems.append(f"{label} has no post-clean OCR evidence")
            continue
        if waiver.evidence_path != proof.evidence_path:
            problems.append(
                f"{label} names evidence {waiver.evidence_path!r} but the packet "
                f"supplies {proof.evidence_path!r}"
            )
            continue
        if waiver.evidence_sha256 != proof.evidence_sha256:
            problems.append(f"{label} carries a stale evidence hash")
            continue
        if waiver.region_id not in proof.residue_region_ids:
            problems.append(f"{label} waives residue that the evidence does not show")
    if problems:
        return AuditCheck(
            name="packet_residue_waivers",
            status=AuditStatus.FAIL,
            blocking=True,
            message="residue waivers are not exact: " + "; ".join(problems),
        )
    return AuditCheck(
        name="packet_residue_waivers",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{len(waivers)} residue waivers are bound to an exact page, region, and "
            "evidence hash and are reported page by page"
        ),
    )


def audit_packet_correction_provenance(
    reviewed: Mapping[int, tuple[TranslationArtifact, TranslationRevisionFile]],
    *,
    cleanup_overrides: Sequence[PacketLayoutRevision] = (),
    cleanup_exclusions: Sequence[PacketLayoutRevision] = (),
    marker_cleanup_windows: Sequence[PacketLayoutRevision] = (),
) -> AuditCheck:
    """Verify every reviewed correction is covered by its revision provenance.

    Reviewed cleanup masks, reviewed cleanup exclusions, and reviewed marker cleanup
    windows change no translation, so they cannot be covered by a revision file.
    They are named here instead, so the blocking provenance record always discloses
    the exact source geometry a human authorized erasing, the exact source geometry a
    human ordered preserved, and the exact window of protected marker padding a
    human reopened.
    """

    if not reviewed:
        return AuditCheck(
            name="packet_correction_provenance",
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="no page supplied both a reviewed translation and a revision file",
        )
    problems: list[str] = []
    corrections = 0
    for page_index in sorted(reviewed):
        translation, revision = reviewed[page_index]
        page_label = f"page {page_index + 1}"
        if revision.source_request_sha256 != translation.request_sha256:
            problems.append(
                f"{page_label} revision provenance is stale for this translation"
            )
            continue
        accepted = set(revision.accepted_region_ids)
        entries = {entry.region_id: entry for entry in revision.revisions}
        region_ids = {result.region_id for result in translation.result.results}
        unknown = sorted((accepted | set(entries)) - region_ids)
        if unknown:
            problems.append(
                f"{page_label} revision references unknown regions: {unknown}"
            )
        for result in translation.result.results:
            label = f"{page_label} region {result.region_id!r}"
            review = result.review
            if review is None:
                problems.append(f"{label} carries no review provenance")
                continue
            if review.model != revision.reviewer_model:
                problems.append(
                    f"{label} was reviewed by {review.model!r} but the revision file "
                    f"records {revision.reviewer_model!r}"
                )
            entry = entries.get(result.region_id)
            if review.status == "accepted":
                if entry is not None or result.region_id not in accepted:
                    problems.append(
                        f"{label} is accepted but is not recorded as accepted"
                    )
                continue
            corrections += 1
            if entry is None:
                problems.append(f"{label} is {review.status} with no revision entry")
                continue
            if entry.disposition != review.status:
                problems.append(
                    f"{label} is {review.status} but its revision entry records "
                    f"{entry.disposition}"
                )
                continue
            if review.status == "revised" and entry.english != result.english:
                problems.append(f"{label} English does not match its revision entry")
            if review.status == "needs_review":
                problems.append(f"{label} is still blocked as needs_review")
    if problems:
        return AuditCheck(
            name="packet_correction_provenance",
            status=AuditStatus.FAIL,
            blocking=True,
            message="correction provenance is incomplete: " + "; ".join(problems),
        )
    named_cleanup = ", ".join(
        f"page {revision.page_index + 1} region {revision.region_id}"
        for revision in sorted(
            cleanup_overrides, key=lambda item: (item.page_index, item.region_id)
        )
    )
    named_exclusions = ", ".join(
        f"page {revision.page_index + 1} region {revision.region_id} "
        + " ".join(
            f"[{box.left:.6f} {box.top:.6f} {box.right:.6f} {box.bottom:.6f}]"
            for box in revision.cleanup_excluded_boxes
        )
        for revision in sorted(
            cleanup_exclusions, key=lambda item: (item.page_index, item.region_id)
        )
    )
    named_windows = ", ".join(
        f"page {revision.page_index + 1} region {revision.region_id} "
        + " ".join(
            f"[{box.left:.6f} {box.top:.6f} {box.right:.6f} {box.bottom:.6f}]"
            for box in revision.marker_cleanup_boxes
        )
        for revision in sorted(
            marker_cleanup_windows, key=lambda item: (item.page_index, item.region_id)
        )
    )
    return AuditCheck(
        name="packet_correction_provenance",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{corrections} manual corrections across {len(reviewed)} pages are "
            "covered by matching revision provenance; reviewed cleanup mask "
            f"overrides: {named_cleanup or 'none'}; reviewed protected cleanup "
            f"exclusions: {named_exclusions or 'none'}; reviewed marker cleanup "
            f"windows: {named_windows or 'none'}"
        ),
    )


def audit_packet_region_coverage(
    expected: Mapping[int, Sequence[str]],
    dispositions: Sequence[RegionDisposition],
) -> AuditCheck:
    """Verify every detected source region has exactly one packet disposition."""

    observed: dict[tuple[int, str], int] = {}
    for disposition in dispositions:
        key = (disposition.page_index, disposition.region_id)
        observed[key] = observed.get(key, 0) + 1
    duplicates = sorted(key for key, count in observed.items() if count > 1)
    wanted = {
        (page_index, region_id)
        for page_index, region_ids in expected.items()
        for region_id in region_ids
    }
    missing = sorted(wanted - set(observed))
    extra = sorted(set(observed) - wanted)
    problems: list[str] = []
    if missing:
        problems.append(f"missing dispositions for {missing}")
    if extra:
        problems.append(f"dispositions for unknown regions {extra}")
    if duplicates:
        problems.append(f"duplicate dispositions for {duplicates}")
    if problems:
        return AuditCheck(
            name="packet_region_coverage",
            status=AuditStatus.FAIL,
            blocking=True,
            message="region coverage is incomplete: " + "; ".join(problems),
        )
    return AuditCheck(
        name="packet_region_coverage",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(wanted)} detected regions across {len(expected)} pages have "
            "exactly one disposition"
        ),
    )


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

    resolutions = tuple(_resolve_page(spec_root, page) for page in spec.pages)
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
    _reject_output_collisions(
        (spec_path, decision_path, source, *_page_input_paths(resolutions)),
        (
            artifact_path,
            report_path,
            packet_pdf_path,
            reference_pdf_path,
            progress_path,
        ),
    )
    destination_root.mkdir(parents=True, exist_ok=True)
    progress = create_progress(
        document_id, page_indexes, clock=clock, stage="preparing packet"
    )
    write_progress(progress_path, progress)

    loaded: dict[int, _LoadedPage] = {}
    input_problems: list[str] = []
    for item in resolutions:
        if item.resolved is None:
            input_problems.append(f"page {item.page_index + 1}: {item.failure()}")
            continue
        try:
            loaded[item.page_index] = _load_page(item.resolved, document_id)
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
            source_artifact=_relative_progress_artifact(
                result.source_reference_pdf, destination_root
            ),
            output_artifact=_relative_progress_artifact(
                result.output_pdf, destination_root
            ),
            audit_artifact=_relative_progress_artifact(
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
            result_artifact=_relative_progress_artifact(
                artifact_path, destination_root
            ),
            report_artifact=_relative_progress_artifact(report_path, destination_root),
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
    effective = _effective_pages(
        artifact.pages,
        artifact.residue_waivers,
        waivers_validated=_check_passed(artifact.checks, "packet_residue_waivers"),
    )
    lines: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>Packet review {_text(artifact.document_id[:12])}</title>",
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
        f"<dt>Document</dt><dd><code>{_text(artifact.document_id)}</code></dd>",
        f"<dt>Reviewer</dt><dd>{_text(artifact.reviewer)}</dd>",
        f"<dt>Reviewed at</dt><dd>{_text(artifact.reviewed_at.isoformat())}</dd>",
        (
            f'<dt>Packet status</dt><dd class="{_text(artifact.status.value)}">'
            f"{_text(artifact.status.value)}</dd>"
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
        lines.append(f"<li>{_text(label)}: {_link(target, report_dir)}</li>")
    lines.append("</ul>")

    lines.append("<h2>Packet checks</h2>")
    lines.append(
        "<table><tr><th>Check</th><th>Status</th><th>Blocking</th>"
        "<th>Message</th></tr>"
    )
    for check in artifact.checks:
        lines.append(
            f"<tr><td>{_text(check.name)}</td>"
            f'<td class="{_text(check.status.value)}">{_text(check.status.value)}</td>'
            f"<td>{'yes' if check.blocking else 'no'}</td>"
            f"<td>{_text(check.message)}</td></tr>"
        )
    lines.append("</table>")

    lines.append("<h2>Reviewed layout revisions</h2>")
    if artifact.layout_revisions:
        lines.append(
            "<table><tr><th>Page</th><th>Region</th><th>Replacement box</th>"
            "<th>Cleanup mask box</th><th>Protected exclusions</th>"
            "<th>Marker cleanup windows</th>"
            "<th>Orientation</th><th>Reason</th></tr>"
        )
        for revision in artifact.layout_revisions:
            lines.append(
                f"<tr><td>{revision.page_index + 1}</td>"
                f"<td>{_text(revision.region_id)}</td>"
                f"<td>{_box_text(revision.replacement_box)}</td>"
                f"<td>{_box_text(revision.cleanup_box)}</td>"
                f"<td>{_boxes_text(revision.cleanup_excluded_boxes)}</td>"
                f"<td>{_boxes_text(revision.marker_cleanup_boxes)}</td>"
                f"<td>{_text(revision.orientation or 'unchanged')}</td>"
                f"<td>{_text(revision.reason)}</td></tr>"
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
                f"<td>{_text(waiver.region_id)}</td>"
                f"<td><code>{_text(waiver.evidence_path)}</code></td>"
                f"<td><code>{_text(waiver.evidence_sha256)}</code></td>"
                f"<td>{_text(waiver.reason)}</td></tr>"
            )
        lines.append("</table>")
        if effective.waived:
            lines.append(
                "<p>Pages that pass only through exact residue waivers: "
                + _text(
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
            f'<span class="{_text(page.status.value)}">'
            f"({_text(page.status.value)})</span></h3>"
        )
        lines.append("<ul>")
        for label, target in (
            ("Source scan", page.source_image),
            ("Cleaned page", page.cleaned_image),
            ("Translated page PDF", page.output_pdf),
            ("Page proof audit", page.proof_artifact_json),
        ):
            lines.append(f"<li>{_text(label)}: {_link(target, report_dir)}</li>")
        lines.append("</ul>")
        if page.error is not None:
            lines.append(f'<p class="fail">{_text(page.error)}</p>')
        if page.layout_revision_region_ids:
            lines.append(
                "<p>Reviewed placement overrides: "
                + _text(", ".join(page.layout_revision_region_ids))
                + "</p>"
            )
        if page.cleanup_override_region_ids:
            lines.append(
                "<p>Reviewed cleanup mask overrides: "
                + _text(", ".join(page.cleanup_override_region_ids))
                + "</p>"
            )
        if page.cleanup_exclusion_region_ids:
            lines.append(
                "<p>Reviewed protected cleanup exclusions: "
                + _text(", ".join(page.cleanup_exclusion_region_ids))
                + "</p>"
            )
        if page.marker_cleanup_region_ids:
            lines.append(
                "<p>Reviewed marker cleanup windows: "
                + _text(", ".join(page.marker_cleanup_region_ids))
                + "</p>"
            )
        if page.residue_region_ids:
            lines.append(
                "<p>Observed raster Japanese residue: "
                + _text(", ".join(page.residue_region_ids))
                + "</p>"
            )
        if page.page_index in effective.waived:
            lines.append(
                "<p>This page fails its own raster residue audit and reaches the "
                "packet only through exact residue waivers for "
                + _text(", ".join(effective.waived[page.page_index]))
                + ".</p>"
            )
        if page.audit is not None:
            lines.append(
                "<table><tr><th>Check</th><th>Status</th><th>Message</th></tr>"
            )
            for check in page.audit.checks:
                lines.append(
                    f"<tr><td>{_text(check.name)}</td>"
                    f'<td class="{_text(check.status.value)}">'
                    f"{_text(check.status.value)}</td>"
                    f"<td>{_text(check.message)}</td></tr>"
                )
            lines.append("</table>")
        if page.dispositions:
            lines.append(
                "<table><tr><th>Region</th><th>Disposition</th><th>English</th>"
                "<th>Evidence</th></tr>"
            )
            for disposition in page.dispositions:
                lines.append(
                    f"<tr><td>{_text(disposition.region_id)}</td>"
                    f"<td>{_text(disposition.disposition.value)}</td>"
                    f"<td>{_text(disposition.english or '')}</td>"
                    f"<td>{_text(disposition.evidence or '')}</td></tr>"
                )
            lines.append("</table>")
        lines.append("</section>")
    lines.append("</body>")
    lines.append("</html>")
    return "\n".join(lines) + "\n"


def _packet_checks(
    *,
    page_indexes: Sequence[int],
    resolved: Sequence[_ResolvedPage],
    loaded: Mapping[int, _LoadedPage],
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
    effective = _effective_pages(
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
        _inputs_check(input_problems, len(page_order)),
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
        ),
        waiver_check,
        _page_proof_check(results, effective),
        audit_packet_region_coverage(
            {
                page_index: [region.region_id for region in page.ocr_page.regions]
                for page_index, page in loaded.items()
            },
            [disposition for result in results for disposition in result.dispositions],
        ),
        _aggregate_page_check(results, "page_boxes", "packet_page_geometry"),
        _aggregate_page_check(
            results, "visual_integrity_outside_masks", "packet_visual_integrity"
        ),
        _raster_residue_check(results, effective),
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
                _renamed(audit_readability(packet_pdf), "packet_readability"),
                _renamed(
                    audit_page_boxes(reference_pdf, packet_pdf), "packet_page_boxes"
                ),
                audit_packet_page_order(packet_pdf, expected_text),
                audit_packet_searchability(packet_pdf, expected_text),
                _renamed(audit_japanese_residue(packet_pdf), "packet_unicode_residue"),
            )
        )
    checks.append(_reproducibility_check(resolved, results, source, document_id))
    return tuple(checks)


def _inputs_check(problems: Sequence[str], page_count: int) -> AuditCheck:
    if problems:
        return AuditCheck(
            name="packet_inputs",
            status=AuditStatus.FAIL,
            blocking=True,
            message="packet inputs are not usable: " + "; ".join(problems),
        )
    return AuditCheck(
        name="packet_inputs",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {page_count} pages supply identity-checked OCR, reviewed "
            "translation, revision, and scorecard artifacts"
        ),
    )


def _page_proof_check(
    results: Sequence[PacketPageResult], effective: _EffectivePages
) -> AuditCheck:
    failed = [
        result.page_index + 1
        for result in results
        if effective.statuses[result.page_index] is AuditStatus.FAIL
    ]
    unproven = [
        result.page_index + 1
        for result in results
        if effective.statuses[result.page_index]
        not in {AuditStatus.PASS, AuditStatus.FAIL}
    ]
    if failed:
        return AuditCheck(
            name="packet_page_proofs",
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"page proofs failed on source pages {failed}",
        )
    if unproven:
        return AuditCheck(
            name="packet_page_proofs",
            status=AuditStatus.BLOCKED,
            blocking=True,
            message=f"page proofs are unproven on source pages {unproven}",
        )
    if effective.waived:
        waived = sorted(index + 1 for index in effective.waived)
        return AuditCheck(
            name="packet_page_proofs",
            status=AuditStatus.PASS,
            blocking=True,
            message=(
                f"all {len(results)} page proofs are proven; source pages {waived} "
                "pass only through exact raster residue waivers"
            ),
        )
    return AuditCheck(
        name="packet_page_proofs",
        status=AuditStatus.PASS,
        blocking=True,
        message=f"all {len(results)} page proofs passed their own audits",
    )


def _aggregate_page_check(
    results: Sequence[PacketPageResult], check_name: str, packet_name: str
) -> AuditCheck:
    failures: list[str] = []
    unproven: list[str] = []
    for result in results:
        label = f"page {result.page_index + 1}"
        if result.audit is None:
            unproven.append(f"{label} produced no audit")
            continue
        try:
            check = result.audit.check(check_name)
        except KeyError:
            unproven.append(f"{label} has no {check_name} check")
            continue
        if check.status is AuditStatus.FAIL:
            failures.append(f"{label}: {check.message}")
        elif check.status is not AuditStatus.PASS:
            unproven.append(f"{label}: {check.message}")
    if failures:
        return AuditCheck(
            name=packet_name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="; ".join(failures),
        )
    if unproven:
        return AuditCheck(
            name=packet_name,
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="; ".join(unproven),
        )
    return AuditCheck(
        name=packet_name,
        status=AuditStatus.PASS,
        blocking=True,
        message=f"{check_name} passed on all {len(results)} pages",
    )


def _raster_residue_check(
    results: Sequence[PacketPageResult], effective: _EffectivePages
) -> AuditCheck:
    failures: list[str] = []
    unproven: list[str] = []
    for result in results:
        label = f"page {result.page_index + 1}"
        if result.audit is None:
            unproven.append(f"{label} produced no audit")
            continue
        try:
            check = result.audit.check(_RASTER_RESIDUE_CHECK)
        except KeyError:
            unproven.append(f"{label} has no {_RASTER_RESIDUE_CHECK} check")
            continue
        if result.page_index in effective.waived:
            continue
        if check.status is AuditStatus.FAIL:
            failures.append(f"{label}: {check.message}")
        elif check.status is not AuditStatus.PASS:
            unproven.append(f"{label}: {check.message}")
    if failures:
        return AuditCheck(
            name="packet_raster_residue",
            status=AuditStatus.FAIL,
            blocking=True,
            message="; ".join(failures),
        )
    if unproven:
        return AuditCheck(
            name="packet_raster_residue",
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="; ".join(unproven),
        )
    waived = effective.waived
    if not waived:
        return AuditCheck(
            name="packet_raster_residue",
            status=AuditStatus.PASS,
            blocking=True,
            message=f"{_RASTER_RESIDUE_CHECK} passed on all {len(results)} pages",
        )
    detail = "; ".join(
        f"page {index + 1} regions {list(waived[index])}" for index in sorted(waived)
    )
    return AuditCheck(
        name="packet_raster_residue",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{_RASTER_RESIDUE_CHECK} passed on {len(results) - len(waived)} of "
            f"{len(results)} pages; {sum(len(waived[index]) for index in waived)} "
            "exact residue waivers cover every observed residue region on "
            f"{len(waived)} waived pages: {detail}"
        ),
    )


def _effective_pages(
    pages: Sequence[PacketPageResult],
    waivers: Sequence[PacketResidueWaiver],
    *,
    waivers_validated: bool,
) -> _EffectivePages:
    """Apply exact, already validated residue waivers to every page status."""

    covered = _waived_region_ids(pages, waivers) if waivers_validated else {}
    statuses: dict[int, AuditStatus] = {}
    waived: dict[int, tuple[str, ...]] = {}
    for page in pages:
        regions = covered.get(page.page_index, frozenset())
        status = _effective_page_status(page, regions)
        statuses[page.page_index] = status
        if status is not page.status:
            waived[page.page_index] = tuple(sorted(regions))
    return _EffectivePages(statuses=statuses, waived=waived)


def _effective_page_status(
    page: PacketPageResult, waived_region_ids: frozenset[str]
) -> AuditStatus:
    """Pass one page whose only blocking failure is fully waived raster residue.

    A page keeps the status its own proof audit recorded unless it failed exactly
    one blocking check, that check reports a raster Japanese residue finding, its
    rendered evidence is complete, and every residue region the packet observed
    in that page's own post-clean OCR carries one validated exact waiver.
    """

    if page.status is not AuditStatus.FAIL:
        return page.status
    if page.audit is None or any(
        value is None
        for value in (
            page.output_pdf,
            page.output_pdf_sha256,
            page.source_reference_pdf,
            page.proof_artifact_json,
        )
    ):
        return page.status
    residue: AuditCheck | None = None
    for check in page.audit.checks:
        if not check.blocking or check.status is AuditStatus.PASS:
            continue
        if check.name != _RASTER_RESIDUE_CHECK or residue is not None:
            return page.status
        residue = check
    if (
        residue is None
        or residue.status is not AuditStatus.FAIL
        or not residue.message.startswith(_RASTER_RESIDUE_FINDING)
    ):
        return page.status
    observed = frozenset(str(region_id) for region_id in page.residue_region_ids)
    if not observed or observed - waived_region_ids:
        return page.status
    return AuditStatus.PASS


def _waived_region_ids(
    pages: Sequence[PacketPageResult], waivers: Sequence[PacketResidueWaiver]
) -> dict[int, frozenset[str]]:
    """Keep only waivers still bound to their page's own hashed residue evidence."""

    by_page = {page.page_index: page for page in pages}
    grouped: dict[int, set[str]] = {}
    for waiver in waivers:
        page = by_page.get(waiver.page_index)
        if page is None or waiver.evidence_sha256 != page.post_clean_ocr_sha256:
            continue
        if waiver.region_id not in page.residue_region_ids:
            continue
        grouped.setdefault(waiver.page_index, set()).add(str(waiver.region_id))
    return {index: frozenset(regions) for index, regions in grouped.items()}


def _check_passed(checks: Sequence[AuditCheck], name: str) -> bool:
    return any(
        check.name == name and check.status is AuditStatus.PASS for check in checks
    )


def _reproducibility_check(
    resolved: Sequence[_ResolvedPage],
    results: Sequence[PacketPageResult],
    source: Path,
    document_id: str,
) -> AuditCheck:
    drift: list[str] = []
    if sha256_file(source) != document_id:
        drift.append("the source PDF changed during the packet run")
    for page in resolved:
        for label, path, expected in (
            ("source image", page.source_image, page.source_image_sha256),
            ("OCR", page.ocr_json, page.ocr_sha256),
            ("translation", page.translation_json, page.translation_sha256),
            ("revision", page.revision_json, page.revision_sha256),
            ("scorecard", page.scorecard_json, page.scorecard_sha256),
            ("post-clean OCR", page.post_clean_ocr_json, page.post_clean_ocr_sha256),
        ):
            if path is None or expected is None:
                continue
            if sha256_file(path) != expected:
                drift.append(f"page {page.page_index + 1} {label} changed")
    for result in results:
        if result.output_pdf is None or result.output_pdf_sha256 is None:
            continue
        if sha256_file(Path(result.output_pdf)) != result.output_pdf_sha256:
            drift.append(f"page {result.page_index + 1} proof PDF changed")
    if drift:
        return AuditCheck(
            name="packet_reproducibility",
            status=AuditStatus.FAIL,
            blocking=True,
            message="inputs or outputs changed during the run: " + "; ".join(drift),
        )
    return AuditCheck(
        name="packet_reproducibility",
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            "the source PDF, every page input, and every proof PDF hash exactly as "
            "they did when the packet started"
        ),
    )


def _residue_evidence(
    resolved: Sequence[_ResolvedPage],
) -> tuple[PacketResidueEvidence, ...]:
    evidence: list[PacketResidueEvidence] = []
    for page in resolved:
        if (
            page.post_clean_ocr_json is None
            or page.post_clean_ocr_sha256 is None
            or page.declared_post_clean_ocr is None
        ):
            continue
        try:
            post_clean = read_ocr_page(page.post_clean_ocr_json)
        except (OSError, ValueError):
            continue
        evidence.append(
            PacketResidueEvidence(
                page_index=page.page_index,
                evidence_path=page.declared_post_clean_ocr,
                evidence_sha256=page.post_clean_ocr_sha256,
                residue_region_ids=tuple(
                    region.region_id
                    for region in post_clean.regions
                    if _JAPANESE_PATTERN.search(region.text)
                ),
            )
        )
    return tuple(evidence)


def _render_page(
    source: Path,
    resolution: _PageResolution,
    loaded: _LoadedPage | None,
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


def _load_page(page: _ResolvedPage, document_id: str) -> _LoadedPage:
    ocr_page = read_ocr_page(page.ocr_json)
    translation = TranslationArtifact.model_validate_json(
        page.translation_json.read_text(encoding="utf-8")
    )
    revision = TranslationRevisionFile.model_validate_json(
        page.revision_json.read_text(encoding="utf-8")
    )
    scorecard = read_translation_scorecard(page.scorecard_json)

    mismatches: list[str] = []
    if ocr_page.document_id != document_id:
        mismatches.append("OCR document_id does not match the source PDF")
    if translation.document_id != document_id:
        mismatches.append("translation document_id does not match the source PDF")
    if ocr_page.source_image_sha256 != page.source_image_sha256:
        mismatches.append("OCR source_image_sha256 does not match the source image")
    if translation.source_image_sha256 != page.source_image_sha256:
        mismatches.append(
            "translation source_image_sha256 does not match the source image"
        )
    if ocr_page.page_index != page.page_index:
        mismatches.append("OCR page_index does not match the packet page")
    if translation.page_index != page.page_index:
        mismatches.append("translation page_index does not match the packet page")
    if mismatches:
        raise ValueError("; ".join(mismatches))
    audit_translation_scorecard(translation, scorecard)
    return _LoadedPage(
        ocr_page=ocr_page,
        translation=translation,
        revision=revision,
        scorecard=scorecard,
    )


def _resolve_page(spec_root: Path, page: PacketPageInput) -> _PageResolution:
    """Hash every declared page input, or record exactly why one is unusable.

    A stale, missing, unreadable, or non-file input makes the page unusable, and
    that page still reports its own declared paths so the packet can guard them
    and still render, audit, and report every other page.
    """

    problems: list[str] = []

    def hashed(label: str, declared: Path) -> tuple[Path, str] | None:
        candidate = _candidate(spec_root, declared)
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as error:
            problems.append(
                f"{label} {declared.as_posix()!r} cannot be resolved: {error}"
            )
            return None
        if not resolved.is_file():
            problems.append(
                f"{label} {declared.as_posix()!r} is not a regular file: {resolved}"
            )
            return None
        try:
            return resolved, sha256_file(resolved)
        except OSError as error:
            problems.append(
                f"{label} {declared.as_posix()!r} cannot be hashed: {error}"
            )
            return None

    source_image = hashed("source image", page.source_image)
    ocr = hashed("OCR", page.ocr_json)
    translation = hashed("translation", page.translation_json)
    revision = hashed("revision", page.revision_json)
    scorecard = hashed("scorecard", page.scorecard_json)
    post_clean = (
        None
        if page.post_clean_ocr_json is None
        else hashed("post-clean OCR", page.post_clean_ocr_json)
    )
    declared = _declared_page_paths(spec_root, page)
    if (
        problems
        or source_image is None
        or ocr is None
        or translation is None
        or revision is None
        or scorecard is None
    ):
        return _PageResolution(
            page_index=page.page_index,
            source_image=_candidate(spec_root, page.source_image),
            declared=declared,
            resolved=None,
            error="; ".join(problems),
        )
    return _PageResolution(
        page_index=page.page_index,
        source_image=source_image[0],
        declared=declared,
        resolved=_ResolvedPage(
            page_index=page.page_index,
            source_image=source_image[0],
            ocr_json=ocr[0],
            translation_json=translation[0],
            revision_json=revision[0],
            scorecard_json=scorecard[0],
            post_clean_ocr_json=None if post_clean is None else post_clean[0],
            declared_post_clean_ocr=(
                None
                if page.post_clean_ocr_json is None
                else page.post_clean_ocr_json.as_posix()
            ),
            source_image_sha256=source_image[1],
            ocr_sha256=ocr[1],
            translation_sha256=translation[1],
            revision_sha256=revision[1],
            scorecard_sha256=scorecard[1],
            post_clean_ocr_sha256=None if post_clean is None else post_clean[1],
        ),
        error=None,
    )


def _declared_page_paths(spec_root: Path, page: PacketPageInput) -> tuple[Path, ...]:
    declared = [
        page.source_image,
        page.ocr_json,
        page.translation_json,
        page.revision_json,
        page.scorecard_json,
    ]
    if page.post_clean_ocr_json is not None:
        declared.append(page.post_clean_ocr_json)
    return tuple(_candidate(spec_root, path) for path in declared)


def _page_input_paths(resolutions: Sequence[_PageResolution]) -> tuple[Path, ...]:
    """Every page input a packet output must never overwrite.

    Both the declared path and the path it resolved to are guarded: a page whose
    inputs could not be resolved still owns the paths the spec named.
    """

    paths: list[Path] = []
    for item in resolutions:
        paths.extend(item.declared)
        page = item.resolved
        if page is None:
            continue
        paths.extend(
            (
                page.source_image,
                page.ocr_json,
                page.translation_json,
                page.revision_json,
                page.scorecard_json,
            )
        )
        if page.post_clean_ocr_json is not None:
            paths.append(page.post_clean_ocr_json)
    return tuple(paths)


def _reject_output_collisions(inputs: Sequence[Path], outputs: Sequence[Path]) -> None:
    generated = [path.expanduser().resolve() for path in outputs]
    if len(set(generated)) != len(generated):
        raise ValueError("packet output paths must be distinct")
    collisions = sorted(
        str(path) for path in {path.resolve() for path in inputs} & set(generated)
    )
    if collisions:
        raise ValueError(f"packet outputs would overwrite inputs: {collisions}")


def _relative_progress_artifact(
    path: str | Path | None, destination_root: Path
) -> str | None:
    if path is None:
        return None
    try:
        return relative_artifact_path(path, destination_root)
    except ValueError:
        return None


def _candidate(spec_root: Path, path: Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = spec_root / candidate
    return candidate


def _resolve(spec_root: Path, path: Path) -> Path:
    return _candidate(spec_root, path).resolve(strict=True)


def _read_bounded(path: Path) -> bytes:
    with Path(path).open("rb") as stream:
        payload = stream.read(_MAX_PACKET_JSON_BYTES + 1)
    if len(payload) > _MAX_PACKET_JSON_BYTES:
        raise ValueError(
            f"packet artifact exceeds {_MAX_PACKET_JSON_BYTES} byte input limit: {path}"
        )
    return payload


def _packet_page_texts(packet_pdf: Path) -> tuple[str, ...]:
    reader = PdfReader(packet_pdf, strict=True)
    return tuple(page.extract_text() or "" for page in reader.pages)


def _renamed(check: AuditCheck, name: str) -> AuditCheck:
    return AuditCheck(
        name=name,
        status=check.status,
        blocking=check.blocking,
        message=check.message,
    )


def _text(value: str) -> str:
    return html.escape(value, quote=True)


def _box_text(box: NormalizedBox | None) -> str:
    if box is None:
        return "<em>unchanged</em>"
    return _text(
        f"{box.left:.4f}, {box.top:.4f}, {box.right:.4f}, {box.bottom:.4f}"
    )


def _boxes_text(boxes: Sequence[NormalizedBox]) -> str:
    if not boxes:
        return "<em>none</em>"
    return "<br>".join(_box_text(box) for box in boxes)


def _link(target: str | None, report_dir: Path) -> str:
    if target is None:
        return "<em>not produced</em>"
    relative = Path(os.path.relpath(Path(target), report_dir))
    if relative.is_absolute():
        return f"<code>{_text(str(target))}</code>"
    href = quote(relative.as_posix())
    return f'<a href="{href}">{_text(relative.as_posix())}</a>'
