"""Shared page-proof resolution, aggregation, and report primitives.

A 6-to-10 page representative packet and a complete 114-page book prove pages
identically: every declared page input is hashed and identity-checked, every page
is rendered and audited on its own, and the ordered page results are then
aggregated into one blocking check per audit family. Only the check names and the
noun each message uses differ, so both callers bind those and share exactly one
implementation of the resolution and aggregation itself.

Nothing here constructs a caller's persisted models, so this module never imports
``packet`` or ``book`` at runtime; it reads their page models and returns audit
checks, dataclasses, and primitives.
"""

from __future__ import annotations

import html
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from pypdf import PdfReader

from origami_pdf.ocr import OCRPage, read_ocr_page
from origami_pdf.progress import relative_artifact_path
from origami_pdf.run import sha256_file
from origami_pdf.translation import (
    TranslationArtifact,
    TranslationRevisionFile,
    TranslationScorecard,
    audit_translation_scorecard,
    read_translation_scorecard,
)

from .audit import (
    _JAPANESE_PATTERN,
    AuditCheck,
    AuditStatus,
    _normalize_whitespace,
)
from .models import NormalizedBox, RegionDisposition

if TYPE_CHECKING:  # imported for typing only, so no caller module is a dependency
    from .packet import (
        PacketLayoutRevision,
        PacketPageInput,
        PacketPageResult,
        PacketPageText,
        PacketResidueEvidence,
        PacketResidueWaiver,
    )

RASTER_RESIDUE_CHECK = "raster_japanese_residue"
# Only a raster residue *finding* is ever waivable. Every other way that page
# check can fail -- post-clean OCR that cannot be read, or post-clean OCR that
# does not belong to the rendered page -- must keep failing, so a waiver is bound
# to this exact finding message produced by audit_raster_japanese_residue.
RASTER_RESIDUE_FINDING = "raster OCR found Japanese residue:"

Hasher = Callable[[Path], str]


@dataclass(frozen=True, slots=True)
class ResolvedPage:
    """Existing, hashed input paths for one proved page."""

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
class PageResolution:
    """One page's hashed inputs, or exactly why they are unusable.

    ``declared`` holds every input path the caller named for this page, made
    absolute without requiring it to exist, so a page that cannot be read still
    guards its own paths against being written by a generated output.
    """

    page_index: int
    source_image: Path
    declared: tuple[Path, ...]
    resolved: ResolvedPage | None
    error: str | None

    def failure(self) -> str:
        """The exact reason these inputs are unusable, never blank."""

        return self.error or "page inputs could not be resolved"


@dataclass(frozen=True, slots=True)
class LoadedPage:
    """Strictly validated, identity-checked models for one proved page."""

    ocr_page: OCRPage
    translation: TranslationArtifact
    revision: TranslationRevisionFile
    scorecard: TranslationScorecard


@dataclass(frozen=True, slots=True)
class EffectivePages:
    """Every page's status once validated exact residue waivers are applied."""

    statuses: Mapping[int, AuditStatus]
    waived: Mapping[int, tuple[str, ...]]


def proof_status(checks: Sequence[AuditCheck]) -> AuditStatus:
    """Fail on any blocking failure, block on any unproven blocking check."""

    if any(check.blocking and check.status is AuditStatus.FAIL for check in checks):
        return AuditStatus.FAIL
    if any(check.blocking and check.status is not AuditStatus.PASS for check in checks):
        return AuditStatus.BLOCKED
    return AuditStatus.PASS


def resolve_page_inputs(
    root: Path, page: PacketPageInput, *, hasher: Hasher = sha256_file
) -> PageResolution:
    """Hash every declared page input, or record exactly why one is unusable.

    A stale, missing, unreadable, or non-file input makes the page unusable, and
    that page still reports its own declared paths so the caller can guard them
    and still render, audit, and report every other page.
    """

    problems: list[str] = []

    def hashed(label: str, declared: Path) -> tuple[Path, str] | None:
        candidate_path = candidate(root, declared)
        try:
            resolved = candidate_path.resolve(strict=True)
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
            return resolved, hasher(resolved)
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
    declared = declared_page_paths(root, page)
    if (
        problems
        or source_image is None
        or ocr is None
        or translation is None
        or revision is None
        or scorecard is None
    ):
        return PageResolution(
            page_index=page.page_index,
            source_image=candidate(root, page.source_image),
            declared=declared,
            resolved=None,
            error="; ".join(problems),
        )
    return PageResolution(
        page_index=page.page_index,
        source_image=source_image[0],
        declared=declared,
        resolved=ResolvedPage(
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


def declared_page_paths(root: Path, page: PacketPageInput) -> tuple[Path, ...]:
    """Every input path one page declared, made absolute without resolving it."""

    declared = [
        page.source_image,
        page.ocr_json,
        page.translation_json,
        page.revision_json,
        page.scorecard_json,
    ]
    if page.post_clean_ocr_json is not None:
        declared.append(page.post_clean_ocr_json)
    return tuple(candidate(root, path) for path in declared)


def page_input_paths(resolutions: Sequence[PageResolution]) -> tuple[Path, ...]:
    """Every page input a generated output must never overwrite.

    Both the declared path and the path it resolved to are guarded: a page whose
    inputs could not be resolved still owns the paths its caller named.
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


def load_page(page: ResolvedPage, document_id: str) -> LoadedPage:
    """Load and identity-check one page's OCR, translation, revision, scorecard."""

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
        mismatches.append("OCR page_index does not match the proved page")
    if translation.page_index != page.page_index:
        mismatches.append("translation page_index does not match the proved page")
    if mismatches:
        raise ValueError("; ".join(mismatches))
    audit_translation_scorecard(translation, scorecard)
    return LoadedPage(
        ocr_page=ocr_page,
        translation=translation,
        revision=revision,
        scorecard=scorecard,
    )


def residue_region_ids(post_clean_ocr_json: Path) -> tuple[str, ...] | None:
    """Every region one post-clean OCR artifact still shows Japanese in.

    ``None`` means the evidence itself could not be read, which is never residue
    a waiver may be bound to.
    """

    try:
        page = read_ocr_page(Path(post_clean_ocr_json))
    except (OSError, ValueError):
        return None
    return tuple(
        region.region_id
        for region in page.regions
        if _JAPANESE_PATTERN.search(region.text)
    )


def inputs_check(
    problems: Sequence[str], page_count: int, *, name: str, label: str
) -> AuditCheck:
    """One blocking check over every page whose declared inputs were unusable."""

    if problems:
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"{label} inputs are not usable: " + "; ".join(problems),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {page_count} pages supply identity-checked OCR, reviewed "
            "translation, revision, and scorecard artifacts"
        ),
    )


def page_proof_check(
    results: Sequence[PacketPageResult], effective: EffectivePages, *, name: str
) -> AuditCheck:
    """One blocking check over every page proof's own effective audit status."""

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
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"page proofs failed on source pages {failed}",
        )
    if unproven:
        return AuditCheck(
            name=name,
            status=AuditStatus.BLOCKED,
            blocking=True,
            message=f"page proofs are unproven on source pages {unproven}",
        )
    if effective.waived:
        waived = sorted(index + 1 for index in effective.waived)
        return AuditCheck(
            name=name,
            status=AuditStatus.PASS,
            blocking=True,
            message=(
                f"all {len(results)} page proofs are proven; source pages {waived} "
                "pass only through exact raster residue waivers"
            ),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=f"all {len(results)} page proofs passed their own audits",
    )


def aggregate_page_check(
    results: Sequence[PacketPageResult], check_name: str, name: str
) -> AuditCheck:
    """Aggregate exactly one per-page audit check across every proved page."""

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
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="; ".join(failures),
        )
    if unproven:
        return AuditCheck(
            name=name,
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="; ".join(unproven),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=f"{check_name} passed on all {len(results)} pages",
    )


def raster_residue_check(
    results: Sequence[PacketPageResult], effective: EffectivePages, *, name: str
) -> AuditCheck:
    """Aggregate raster residue, excusing only exactly waived pages."""

    failures: list[str] = []
    unproven: list[str] = []
    for result in results:
        label = f"page {result.page_index + 1}"
        if result.audit is None:
            unproven.append(f"{label} produced no audit")
            continue
        try:
            check = result.audit.check(RASTER_RESIDUE_CHECK)
        except KeyError:
            unproven.append(f"{label} has no {RASTER_RESIDUE_CHECK} check")
            continue
        if result.page_index in effective.waived:
            continue
        if check.status is AuditStatus.FAIL:
            failures.append(f"{label}: {check.message}")
        elif check.status is not AuditStatus.PASS:
            unproven.append(f"{label}: {check.message}")
    if failures:
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="; ".join(failures),
        )
    if unproven:
        return AuditCheck(
            name=name,
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="; ".join(unproven),
        )
    waived = effective.waived
    if not waived:
        return AuditCheck(
            name=name,
            status=AuditStatus.PASS,
            blocking=True,
            message=f"{RASTER_RESIDUE_CHECK} passed on all {len(results)} pages",
        )
    detail = "; ".join(
        f"page {index + 1} regions {list(waived[index])}" for index in sorted(waived)
    )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{RASTER_RESIDUE_CHECK} passed on {len(results) - len(waived)} of "
            f"{len(results)} pages; {sum(len(waived[index]) for index in waived)} "
            "exact residue waivers cover every observed residue region on "
            f"{len(waived)} waived pages: {detail}"
        ),
    )


def residue_waiver_check(
    waivers: Sequence[PacketResidueWaiver],
    evidence: Sequence[PacketResidueEvidence],
    page_indexes: Sequence[int],
    *,
    name: str,
    label: str,
) -> AuditCheck:
    """Verify every residue waiver names real, exactly hashed, observed residue."""

    if not waivers:
        return AuditCheck(
            name=name,
            status=AuditStatus.PASS,
            blocking=True,
            message="no residue waivers were declared",
        )
    pages = set(page_indexes)
    by_page = {item.page_index: item for item in evidence}
    problems: list[str] = []
    for waiver in waivers:
        waiver_label = f"page {waiver.page_index + 1} region {waiver.region_id!r}"
        if waiver.page_index not in pages:
            problems.append(f"{waiver_label} is outside the {label}")
            continue
        proof = by_page.get(waiver.page_index)
        if proof is None:
            problems.append(f"{waiver_label} has no post-clean OCR evidence")
            continue
        if waiver.evidence_path != proof.evidence_path:
            problems.append(
                f"{waiver_label} names evidence {waiver.evidence_path!r} but the "
                f"{label} supplies {proof.evidence_path!r}"
            )
            continue
        if waiver.evidence_sha256 != proof.evidence_sha256:
            problems.append(f"{waiver_label} carries a stale evidence hash")
            continue
        if waiver.region_id not in proof.residue_region_ids:
            problems.append(
                f"{waiver_label} waives residue that the evidence does not show"
            )
    if problems:
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="residue waivers are not exact: " + "; ".join(problems),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{len(waivers)} residue waivers are bound to an exact page, region, and "
            "evidence hash and are reported page by page"
        ),
    )


def page_correction_problems(
    page_index: int, translation: TranslationArtifact, revision: TranslationRevisionFile
) -> tuple[tuple[str, ...], int]:
    """Every provenance problem on one page, with its manual correction count."""

    problems: list[str] = []
    page_label = f"page {page_index + 1}"
    if revision.source_request_sha256 != translation.request_sha256:
        problems.append(
            f"{page_label} revision provenance is stale for this translation"
        )
        return tuple(problems), 0
    accepted = set(revision.accepted_region_ids)
    entries = {entry.region_id: entry for entry in revision.revisions}
    review_models = {
        result.review.model
        for result in translation.result.results
        if result.review is not None
    }
    mixed_reviewers = len(review_models) > 1
    expected_mixed_label = f"mixed[{','.join(sorted(review_models))}]"
    mixed_revision_label = revision.reviewer_model.startswith("mixed[")
    if mixed_reviewers and revision.reviewer_model != expected_mixed_label:
        problems.append(
            f"{page_label} has mixed per-region reviewers {sorted(review_models)} "
            f"but the revision file records {revision.reviewer_model!r}"
        )
    elif not mixed_reviewers and mixed_revision_label:
        problems.append(
            f"{page_label} records mixed revision provenance for one reviewer"
        )
    region_ids = {result.region_id for result in translation.result.results}
    unknown = sorted((accepted | set(entries)) - region_ids)
    if unknown:
        problems.append(f"{page_label} revision references unknown regions: {unknown}")
    corrections = 0
    for result in translation.result.results:
        label = f"{page_label} region {result.region_id!r}"
        review = result.review
        if review is None:
            problems.append(f"{label} carries no review provenance")
            continue
        if not mixed_reviewers and review.model != revision.reviewer_model:
            problems.append(
                f"{label} was reviewed by {review.model!r} but the revision file "
                f"records {revision.reviewer_model!r}"
            )
        entry = entries.get(result.region_id)
        if review.status == "accepted":
            if entry is not None or result.region_id not in accepted:
                problems.append(f"{label} is accepted but is not recorded as accepted")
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
    return tuple(problems), corrections


def correction_provenance_check(
    *,
    name: str,
    reviewed_pages: int,
    problems: Sequence[str],
    corrections: int,
    cleanup_overrides: Sequence[PacketLayoutRevision] = (),
    cleanup_exclusions: Sequence[PacketLayoutRevision] = (),
    marker_cleanup_windows: Sequence[PacketLayoutRevision] = (),
    supplemental_cleanup_boxes: Sequence[PacketLayoutRevision] = (),
) -> AuditCheck:
    """Report whether every reviewed correction carries matching provenance.

    Reviewed cleanup masks, exclusions, marker cleanup windows, and supplemental
    cleanup boxes change no translation, so they cannot be covered by a revision
    file. They are named here instead, so the blocking provenance record always
    discloses the exact source geometry a human authorized erasing, the exact
    source geometry a human ordered preserved, and the exact window of protected
    marker padding a human reopened.
    """

    if reviewed_pages == 0:
        return AuditCheck(
            name=name,
            status=AuditStatus.BLOCKED,
            blocking=True,
            message="no page supplied both a reviewed translation and a revision file",
        )
    if problems:
        return AuditCheck(
            name=name,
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
    named_supplemental_cleanup = ", ".join(
        f"page {revision.page_index + 1} region {revision.region_id} "
        + " ".join(
            f"[{box.left:.6f} {box.top:.6f} {box.right:.6f} {box.bottom:.6f}]"
            for box in revision.supplemental_cleanup_boxes
        )
        for revision in sorted(
            supplemental_cleanup_boxes,
            key=lambda item: (item.page_index, item.region_id),
        )
    )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"{corrections} manual corrections across {reviewed_pages} pages are "
            "covered by matching revision provenance; reviewed cleanup mask "
            f"overrides: {named_cleanup or 'none'}; reviewed protected cleanup "
            f"exclusions: {named_exclusions or 'none'}; reviewed marker cleanup "
            f"windows: {named_windows or 'none'}; reviewed supplemental cleanup "
            f"boxes: {named_supplemental_cleanup or 'none'}"
        ),
    )


def region_coverage_check(
    expected: Mapping[int, Sequence[str]],
    dispositions: Sequence[RegionDisposition],
    *,
    name: str,
) -> AuditCheck:
    """Verify every detected source region has exactly one disposition."""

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
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="region coverage is incomplete: " + "; ".join(problems),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(wanted)} detected regions across {len(expected)} pages have "
            "exactly one disposition"
        ),
    )


def page_order_check(
    assembled_pdf: str | Path,
    expected: Sequence[PacketPageText],
    *,
    name: str,
    label: str,
) -> AuditCheck:
    """Verify each assembled position carries exactly its own source page English."""

    try:
        texts = pdf_page_texts(Path(assembled_pdf))
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot extract assembled {label} text: {error}",
        )
    if len(texts) != len(expected):
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"assembled {label} has {len(texts)} pages; "
                f"the {label} declares {len(expected)}"
            ),
        )
    problems: list[str] = []
    for position, (text_value, page) in enumerate(zip(texts, expected, strict=True)):
        normalized = _normalize_whitespace(text_value)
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
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"assembled {label} order is wrong: " + "; ".join(problems),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            f"all {len(expected)} assembled positions carry their own source page "
            f"English in {label} order"
        ),
    )


def searchability_check(
    assembled_pdf: str | Path,
    expected: Sequence[PacketPageText],
    *,
    name: str,
    label: str,
) -> AuditCheck:
    """Verify every assembled page that replaced text yields selectable English."""

    try:
        texts = pdf_page_texts(Path(assembled_pdf))
    except Exception as error:  # noqa: BLE001 -- parser failures are audit results
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"cannot extract assembled {label} text: {error}",
        )
    if len(texts) != len(expected):
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=(
                f"assembled {label} has {len(texts)} pages; "
                f"the {label} declares {len(expected)}"
            ),
        )
    silent = [
        page.page_index + 1
        for text_value, page in zip(texts, expected, strict=True)
        if page.english and not _normalize_whitespace(text_value)
    ]
    if silent:
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message=f"no English is selectable on source pages: {silent}",
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=f"English is selectable on all {len(expected)} assembled pages",
    )


def reproducibility_check(
    *,
    name: str,
    label: str,
    source: Path,
    document_id: str,
    inputs: Sequence[tuple[str, Path | None, str | None]],
    outputs: Sequence[tuple[str, Path | None, str | None]],
    hasher: Hasher = sha256_file,
) -> AuditCheck:
    """Verify the source, every page input, and every proof PDF never changed."""

    drift: list[str] = []
    if hasher(source) != document_id:
        drift.append(f"the source PDF changed during the {label} run")
    for description, path, expected in (*inputs, *outputs):
        if path is None or expected is None:
            continue
        if hasher(path) != expected:
            drift.append(f"{description} changed")
    if drift:
        return AuditCheck(
            name=name,
            status=AuditStatus.FAIL,
            blocking=True,
            message="inputs or outputs changed during the run: " + "; ".join(drift),
        )
    return AuditCheck(
        name=name,
        status=AuditStatus.PASS,
        blocking=True,
        message=(
            "the source PDF, every page input, and every proof PDF hash exactly as "
            f"they did when the {label} started"
        ),
    )


def page_input_drift(
    resolved: Sequence[ResolvedPage],
) -> tuple[tuple[str, Path | None, str | None], ...]:
    """Every hashed page input, described exactly as a drift report names it."""

    described: list[tuple[str, Path | None, str | None]] = []
    for page in resolved:
        prefix = f"page {page.page_index + 1}"
        described.extend(
            (
                (f"{prefix} source image", page.source_image, page.source_image_sha256),
                (f"{prefix} OCR", page.ocr_json, page.ocr_sha256),
                (
                    f"{prefix} translation",
                    page.translation_json,
                    page.translation_sha256,
                ),
                (f"{prefix} revision", page.revision_json, page.revision_sha256),
                (f"{prefix} scorecard", page.scorecard_json, page.scorecard_sha256),
                (
                    f"{prefix} post-clean OCR",
                    page.post_clean_ocr_json,
                    page.post_clean_ocr_sha256,
                ),
            )
        )
    return tuple(described)


def proof_output_drift(
    results: Sequence[PacketPageResult],
) -> tuple[tuple[str, Path | None, str | None], ...]:
    """Every rendered proof PDF, described exactly as a drift report names it."""

    return tuple(
        (
            f"page {result.page_index + 1} proof PDF",
            None if result.output_pdf is None else Path(result.output_pdf),
            result.output_pdf_sha256,
        )
        for result in results
    )


def effective_pages(
    pages: Sequence[PacketPageResult],
    waivers: Sequence[PacketResidueWaiver],
    *,
    waivers_validated: bool,
) -> EffectivePages:
    """Apply exact, already validated residue waivers to every page status."""

    covered = waived_region_ids(pages, waivers) if waivers_validated else {}
    statuses: dict[int, AuditStatus] = {}
    waived: dict[int, tuple[str, ...]] = {}
    for page in pages:
        regions = covered.get(page.page_index, frozenset())
        status = effective_page_status(page, regions)
        statuses[page.page_index] = status
        if status is not page.status:
            waived[page.page_index] = tuple(sorted(regions))
    return EffectivePages(statuses=statuses, waived=waived)


def effective_page_status(
    page: PacketPageResult, waived: frozenset[str]
) -> AuditStatus:
    """Pass one page whose only blocking failure is fully waived raster residue.

    A page keeps the status its own proof audit recorded unless it failed exactly
    one blocking check, that check reports a raster Japanese residue finding, its
    rendered evidence is complete, and every residue region observed in that
    page's own post-clean OCR carries one validated exact waiver.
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
        if check.name != RASTER_RESIDUE_CHECK or residue is not None:
            return page.status
        residue = check
    if (
        residue is None
        or residue.status is not AuditStatus.FAIL
        or not residue.message.startswith(RASTER_RESIDUE_FINDING)
    ):
        return page.status
    observed = frozenset(str(region_id) for region_id in page.residue_region_ids)
    if not observed or observed - waived:
        return page.status
    return AuditStatus.PASS


def waived_region_ids(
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


def check_passed(checks: Sequence[AuditCheck], name: str) -> bool:
    """Report whether exactly one named check is present and passing."""

    return any(
        check.name == name and check.status is AuditStatus.PASS for check in checks
    )


def reject_output_collisions(
    inputs: Sequence[Path], outputs: Sequence[Path], *, label: str
) -> None:
    """Refuse to generate one output that is not distinct from every input."""

    generated = [path.expanduser().resolve() for path in outputs]
    if len(set(generated)) != len(generated):
        raise ValueError(f"{label} output paths must be distinct")
    collisions = sorted(
        str(path) for path in {path.resolve() for path in inputs} & set(generated)
    )
    if collisions:
        raise ValueError(f"{label} outputs would overwrite inputs: {collisions}")


def relative_progress_artifact(
    path: str | Path | None, destination_root: Path
) -> str | None:
    """Confine one artifact to the run root, or record no progress artifact."""

    if path is None:
        return None
    try:
        return relative_artifact_path(path, destination_root)
    except ValueError:
        return None


def candidate(root: Path, path: Path) -> Path:
    """Resolve one declared path against its root without requiring it to exist."""

    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = root / resolved
    return resolved


def read_bounded(path: Path, *, limit: int, label: str) -> bytes:
    """Read one artifact, refusing anything past its documented input limit."""

    with Path(path).open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError(f"{label} artifact exceeds {limit} byte input limit: {path}")
    return payload


def pdf_page_texts(assembled_pdf: Path) -> tuple[str, ...]:
    """Extract selectable text from every assembled page, in assembled order."""

    reader = PdfReader(assembled_pdf, strict=True)
    return tuple(page.extract_text() or "" for page in reader.pages)


def renamed(check: AuditCheck, name: str) -> AuditCheck:
    """Republish one page-level check under its aggregate name."""

    return AuditCheck(
        name=name,
        status=check.status,
        blocking=check.blocking,
        message=check.message,
    )


def text(value: str) -> str:
    """Escape one value for both element text and quoted attribute contexts."""

    return html.escape(value, quote=True)


def box_text(box: NormalizedBox | None) -> str:
    """Render one reviewed normalized box, or say it was left unchanged."""

    if box is None:
        return "<em>unchanged</em>"
    return text(f"{box.left:.4f}, {box.top:.4f}, {box.right:.4f}, {box.bottom:.4f}")


def boxes_text(boxes: Sequence[NormalizedBox]) -> str:
    """Render every reviewed normalized box, or say there was none."""

    if not boxes:
        return "<em>none</em>"
    return "<br>".join(box_text(box) for box in boxes)


def link(target: str | None, report_dir: Path) -> str:
    """Link one artifact relative to the report, or say it was never produced."""

    if target is None:
        return "<em>not produced</em>"
    relative = Path(os.path.relpath(Path(target), report_dir))
    if relative.is_absolute():
        return f"<code>{text(str(target))}</code>"
    href = quote(relative.as_posix())
    return f'<a href="{href}">{text(relative.as_posix())}</a>'
