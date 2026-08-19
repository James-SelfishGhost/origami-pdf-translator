"""Strict read/write projection for the persisted full-book review surface."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypedDict, cast
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

from . import book_repair, review_rerun
from .book_workflow import BookVisionCorrectiveStageArtifact, book_page_paths
from .full_book import LEDGER_ARTIFACT_NAME
from .manifest import atomic_write_json
from .mutation_lock import RunMutationBusy, run_mutation_lock
from .ocr.models import OCRPage, OCRRegion
from .rendering.book import BookDecisionFile, BookPageEvidence
from .rendering.review_draft import (
    REVIEW_DRAFT_MANIFEST_NAME,
    REVIEW_DRAFT_ROOT_DIR,
    ReviewDraftDisposition,
    ReviewDraftManifest,
)
from .rendering.workflow import PageProofArtifact
from .review_queue import (
    DEFAULT_PRIMARY_OCR_BACKEND,
    DEFAULT_SECONDARY_OCR_BACKEND,
    ReviewCategory,
    ReviewEvidence,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueError,
    ReviewQueueItem,
    build_review_queue,
    read_review_queue,
    review_queue_path,
    write_review_queue,
)
from .run import sha256_file
from .run_request import read_run_request, run_request_path
from .translation.corrective_vision import (
    VisionCorrectiveQueue,
    VisionCorrectiveReport,
)
from .translation.glossary import GlossaryArtifact
from .translation.page_vision import read_vision_page_gate_decision
from .translation.review import TranslationReviewArtifact
from .translation.revisions import TranslationRevisionFile
from .translation.scorecard import TranslationScorecard, audit_translation_scorecard
from .translation.workflow import TranslationArtifact

if TYPE_CHECKING:
    from .review_decisions import ReviewDecisionEvidence

try:
    from .review_decisions import (
        REVIEW_DECISIONS_RELATIVE_PATH,
        ReviewDecisionFile,
        read_review_decisions,
        review_finding_evidence,
        review_finding_id,
    )
except ImportError:  # pragma: no cover - only supports an older installed package
    REVIEW_DECISIONS_RELATIVE_PATH = "full-book/review-decisions.json"
    ReviewDecisionFile = None  # type: ignore[assignment,misc]
    read_review_decisions = None  # type: ignore[assignment]
    review_finding_evidence = None  # type: ignore[assignment]
    review_finding_id = None  # type: ignore[assignment]


_SCHEMA_VERSION = 1
_MAX_EDITABLE_BYTES = 4 * 1024 * 1024
_MAX_EVIDENCE_BYTES = 16 * 1024 * 1024
_SHA256_LENGTH = 64
_BOOK_DECISION_RELATIVE_PATH = "full-book/book.decision.json"
_GLOSSARY_RELATIVE_PATH = "glossary/accepted.json"
_REVIEW_DRAFT_RELATIVE_PATH = (
    f"full-book/{REVIEW_DRAFT_ROOT_DIR}/{REVIEW_DRAFT_MANIFEST_NAME}"
)
# A queue item that cites two OCR backends names them in its evidence details,
# so the exact disputed readings are recoverable from the finding itself.
_PRIMARY_OCR_EVIDENCE_PREFIX = "primary "
_SECONDARY_OCR_EVIDENCE_PREFIX = "secondary "
_OCR_EVIDENCE_SUFFIX = " OCR"
# A revision a human authors from scratch has no model provenance to record.
_HUMAN_REVIEWER_MODEL = "human-review"
_MIME_TYPES = {
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class ReviewEditorError(RuntimeError):
    """Base error for the persisted review editor boundary."""


class ReviewEditorBusy(ReviewEditorError):
    """Another canonical mutation already owns this run."""

    def __init__(self, lock_path: str) -> None:
        self.lock_path = lock_path
        super().__init__("another rerun or review edit already owns this run")


class ReviewEditorConflict(ReviewEditorError):
    """An optimistic write precondition no longer matches the destination."""

    def __init__(self, current_sha256: str | None) -> None:
        self.current_sha256 = current_sha256
        super().__init__(
            "stale artifact precondition; reload the canonical artifact before saving"
        )


class ReviewEditorValidationError(ReviewEditorError):
    """A request or persisted decision violates the strict editor contract."""


@contextmanager
def _editor_mutation(root: Path, *, operation: str) -> Iterator[None]:
    try:
        with run_mutation_lock(root, operation=operation):
            yield
    except RunMutationBusy as error:
        raise ReviewEditorBusy(error.lock_path) from error


def _run_root(run_dir: str | Path) -> Path:
    try:
        root = Path(run_dir).expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ReviewEditorValidationError("run directory is unavailable") from error
    if not root.is_dir():
        raise ReviewEditorValidationError("run directory is unavailable")
    return root


def _relative(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as error:  # defensive: all callers pass fixed paths below root
        raise ReviewEditorValidationError(
            "canonical artifact escaped the run"
        ) from error


def _confined_existing_file(root: Path, path: Path) -> Path | None:
    try:
        resolved = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not resolved.is_file() or not resolved.is_relative_to(root):
        return None
    return resolved


def _artifact_descriptor(root: Path, path: Path) -> dict[str, object]:
    relative = _relative(root, path)
    descriptor: dict[str, object] = {
        "path": relative,
        "url": None,
        "preview_url": None,
        "mime": _MIME_TYPES.get(path.suffix.lower()),
        "label": path.name,
        "exists": False,
        "sha256": None,
    }
    resolved = _confined_existing_file(root, path)
    if resolved is None:
        return descriptor
    digest = sha256_file(resolved)
    encoded = quote(relative, safe="/")
    descriptor.update(
        {
            "url": "/artifact/" + encoded,
            "exists": True,
            "sha256": digest,
        }
    )
    if path.suffix.lower() == ".pdf":
        metadata = resolved.stat()
        token = f"{metadata.st_mtime_ns:x}-{metadata.st_size:x}"
        descriptor["preview_url"] = f"/preview/{encoded}?v={token}"
    return descriptor


def _artifact_from_relative(root: Path, value: str | None) -> dict[str, object] | None:
    if value is None:
        return None
    relative = PurePosixPath(value)
    if relative.is_absolute() or ".." in relative.parts or str(relative) != value:
        return None
    return _artifact_descriptor(root, root.joinpath(*relative.parts))


def _read_bounded_model[Model: BaseModel](
    path: Path, model_type: type[Model], *, limit: int = _MAX_EVIDENCE_BYTES
) -> Model:
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("artifact exceeds the editor input limit")
    return model_type.model_validate_json(payload)


def _project_model(artifact: BaseModel) -> dict[str, object]:
    """Return JSON evidence without leaking producer-local absolute paths."""

    payload = artifact.model_dump(mode="json")
    if isinstance(artifact, PageProofArtifact):
        payload.pop("cleaned_image", None)
        payload.pop("output_pdf", None)
        payload.pop("source_reference_pdf", None)
    elif isinstance(artifact, BookPageEvidence):
        payload.pop("post_clean_ocr_json", None)
        for item in payload.get("input_artifacts", []):
            item.pop("path", None)
        result = payload.get("result")
        if isinstance(result, dict):
            result.pop("proof_artifact_json", None)
            result.pop("output_pdf", None)
            result.pop("source_reference_pdf", None)
    return payload


def _load_queue(root: Path) -> tuple[ReviewQueue, str, Path]:
    path = review_queue_path(root)
    if _confined_existing_file(root, path) is None:
        raise ReviewEditorValidationError("canonical review queue is missing")
    try:
        queue = read_review_queue(path)
        digest = sha256_file(path)
    except (OSError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "canonical review queue is malformed"
        ) from error
    return queue, digest, path


def _require_page(queue: ReviewQueue, page_index: int) -> None:
    if (
        isinstance(page_index, bool)
        or not isinstance(page_index, int)
        or page_index < 0
        or page_index >= queue.page_count
    ):
        raise IndexError("review page is outside the source document")


def _identity(
    artifact: object,
    *,
    document_id: str,
    page_index: int,
    label: str,
) -> None:
    if getattr(artifact, "document_id", None) != document_id:
        raise ValueError(f"{label} document identity does not match the review queue")
    if getattr(artifact, "page_index", None) != page_index:
        raise ValueError(f"{label} page identity does not match its canonical page")


def _optional_model[Model: BaseModel](
    root: Path,
    path: Path,
    model_type: type[Model],
    *,
    validate: Callable[[Model], None] | None = None,
) -> tuple[dict[str, object], Model | None]:
    descriptor = _artifact_descriptor(root, path)
    if not descriptor["exists"]:
        return {
            "status": "missing",
            "artifact": descriptor,
            "data": None,
            "error": None,
        }, None
    try:
        artifact = _read_bounded_model(path, model_type)
        if validate is not None:
            validate(artifact)
    except (OSError, UnicodeError, ValueError, ValidationError):
        return {
            "status": "invalid",
            "artifact": descriptor,
            "data": None,
            "error": "artifact failed strict schema or identity validation",
        }, None
    return {
        "status": "available",
        "artifact": descriptor,
        "data": _project_model(artifact),
        "error": None,
    }, artifact


def _source_image_path(root: Path, page_index: int) -> Path:
    paths = book_page_paths(root, page_index)
    source = paths.source_image()
    return source if source is not None else paths.page_dir / "source-300dpi.png"


def _read_translation_for_decision(
    root: Path, queue: ReviewQueue, page_index: int
) -> TranslationArtifact:
    path = book_page_paths(root, page_index).translation_json
    if _confined_existing_file(root, path) is None:
        raise ReviewEditorValidationError(
            "translation revision requires its canonical translation evidence"
        )
    try:
        translation = _read_bounded_model(path, TranslationArtifact)
        _identity(
            translation,
            document_id=queue.document_id,
            page_index=page_index,
            label="translation",
        )
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "canonical translation evidence is malformed or has the wrong identity"
        ) from error
    return translation


def _validate_translation_revision(
    root: Path,
    queue: ReviewQueue,
    page_index: int,
    revision: TranslationRevisionFile,
    *,
    prior: TranslationRevisionFile | None = None,
    human: bool = False,
) -> None:
    """Check one revision against the page it claims to review.

    ``human`` marks a write a reviewer authored in the editor: it must name the
    person who decided and when, and it may never restate the reviewer model a
    persisted revision already recorded, so model provenance cannot be rewritten
    by a human edit. A revision the pipeline wrote is read under the same
    coverage rules without those human requirements.
    """

    _require_page(queue, page_index)
    translation = _read_translation_for_decision(root, queue, page_index)
    if revision.source_request_sha256 != translation.request_sha256:
        raise ReviewEditorValidationError(
            "translation revision source request does not match canonical evidence"
        )
    requested = set(translation.source_region_ids)
    reviewed = set(revision.accepted_region_ids) | {
        entry.region_id for entry in revision.revisions
    }
    if reviewed != requested:
        missing = sorted(requested - reviewed)
        extra = sorted(reviewed - requested)
        raise ReviewEditorValidationError(
            f"translation revision region coverage mismatch: missing={missing}, extra={extra}"
        )
    if not human:
        return
    if revision.reviewer is None or revision.reviewed_at is None:
        raise ReviewEditorValidationError(
            "a human translation revision must record its reviewer and a "
            "timezone-aware reviewed_at"
        )
    if prior is not None and (
        revision.reviewer_model != prior.reviewer_model
        or revision.reviewer_provider != prior.reviewer_provider
    ):
        raise ReviewEditorValidationError(
            "a human translation revision must preserve the persisted reviewer "
            "model provenance"
        )


def _read_ocr_for_binding(root: Path, queue: ReviewQueue, page_index: int) -> OCRPage:
    path = book_page_paths(root, page_index).ocr_json
    if _confined_existing_file(root, path) is None:
        raise ReviewEditorValidationError(
            "region decision requires canonical OCR evidence"
        )
    try:
        page = _read_bounded_model(path, OCRPage)
        _identity(
            page,
            document_id=queue.document_id,
            page_index=page_index,
            label="OCR",
        )
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "canonical OCR evidence is malformed or has the wrong identity"
        ) from error
    return page


def _validate_book_decision(
    root: Path, queue: ReviewQueue, decision: BookDecisionFile
) -> None:
    if decision.document_id != queue.document_id:
        raise ReviewEditorValidationError(
            "book decision document identity does not match the review queue"
        )
    expected_pages = tuple(range(queue.page_count))
    if decision.page_indexes != expected_pages:
        raise ReviewEditorValidationError(
            "book decision must cover every source page exactly once in order"
        )
    ocr_by_page: dict[int, OCRPage] = {}
    for revision in decision.layout_revisions:
        if revision.page_index not in ocr_by_page:
            ocr_by_page[revision.page_index] = _read_ocr_for_binding(
                root, queue, revision.page_index
            )
        page = ocr_by_page[revision.page_index]
        if revision.region_id not in {region.region_id for region in page.regions}:
            raise ReviewEditorValidationError(
                "book layout revision references an unknown OCR region"
            )
    for waiver in decision.residue_waivers:
        _require_page(queue, waiver.page_index)
        evidence_path = book_page_paths(root, waiver.page_index).proof_evidence_json
        if _confined_existing_file(root, evidence_path) is None:
            raise ReviewEditorValidationError(
                "residue waiver requires canonical page evidence"
            )
        try:
            evidence = _read_bounded_model(evidence_path, BookPageEvidence)
            _identity(
                evidence,
                document_id=queue.document_id,
                page_index=waiver.page_index,
                label="page evidence",
            )
        except (OSError, UnicodeError, ValueError, ValidationError) as error:
            raise ReviewEditorValidationError(
                "canonical page evidence is malformed or has the wrong identity"
            ) from error
        residue = evidence.residue_evidence
        if residue is None:
            raise ReviewEditorValidationError(
                "residue waiver has no canonical post-clean OCR evidence"
            )
        if (
            waiver.evidence_path != residue.evidence_path
            or waiver.evidence_sha256 != residue.evidence_sha256
            or waiver.region_id not in residue.residue_region_ids
        ):
            raise ReviewEditorValidationError(
                "residue waiver does not match exact canonical evidence"
            )
        observed = _artifact_from_relative(root, waiver.evidence_path)
        if (
            observed is None
            or not observed["exists"]
            or observed["sha256"] != waiver.evidence_sha256
        ):
            raise ReviewEditorValidationError(
                "residue waiver evidence is missing or stale"
            )


def _ocr_region(page: OCRPage, region_id: str | None) -> OCRRegion | None:
    """Return exactly the normalized OCR region one decision names."""

    return next(
        (region for region in page.regions if region.region_id == region_id), None
    )


def _validate_glossary_sources(
    root: Path,
    queue: ReviewQueue,
    glossary: GlossaryArtifact,
    prior: GlossaryArtifact | None,
) -> None:
    """Require every entry this write changes to cite a real source occurrence.

    Only changed entries are checked, so one edit never has to re-prove entries
    a reviewer left alone, and an entry a reviewer proposes or edits can never
    claim evidence its canonical OCR region does not contain.
    """

    previous = (
        {} if prior is None else {entry.source_term: entry for entry in prior.entries}
    )
    ocr_by_page: dict[int, OCRPage] = {}
    for entry in glossary.entries:
        if previous.get(entry.source_term) == entry:
            continue
        for source in entry.sources:
            if source.page_index >= queue.page_count:
                raise ReviewEditorValidationError(
                    "glossary entry source references a page outside the book"
                )
            if source.page_index not in ocr_by_page:
                ocr_by_page[source.page_index] = _read_ocr_for_binding(
                    root, queue, source.page_index
                )
            region = _ocr_region(ocr_by_page[source.page_index], source.region_id)
            if region is None:
                raise ReviewEditorValidationError(
                    "glossary entry source references an unknown OCR region"
                )
            text = region.text.strip()
            if source.evidence_text.strip() not in text:
                raise ReviewEditorValidationError(
                    "glossary entry source evidence does not occur in its canonical "
                    f"OCR region {source.region_id}"
                )
            if not any(
                term in text for term in (entry.source_term, *entry.normalized_variants)
            ):
                raise ReviewEditorValidationError(
                    f"glossary term {entry.source_term} does not occur in its cited "
                    f"OCR region {source.region_id}"
                )


def _validate_glossary(
    root: Path,
    queue: ReviewQueue,
    glossary: GlossaryArtifact,
    *,
    prior: GlossaryArtifact | None = None,
    human: bool = False,
) -> None:
    """Check one glossary against the book and the OCR its decisions cite.

    ``human`` marks an editor write. It additionally proves the Japanese source
    occurrence every applicability override and every changed entry depends on,
    so a write can never persist a glossary whose overrides would fail the
    translation binding that consumes them.
    """

    if glossary.document_id != queue.document_id:
        raise ReviewEditorValidationError(
            "glossary document identity does not match the review queue"
        )
    entries = {
        term: entry
        for entry in glossary.entries
        for term in (entry.source_term, *entry.normalized_variants)
    }
    if human:
        _validate_glossary_sources(root, queue, glossary, prior)
    ocr_by_page: dict[int, OCRPage] = {}
    for override in getattr(glossary, "applicability_overrides", ()):
        page_index = override.page_index
        if page_index < 0 or page_index >= queue.page_count:
            raise ReviewEditorValidationError(
                "glossary applicability decision references a page outside the book"
            )
        entry = entries.get(override.source_term)
        if entry is None:
            raise ReviewEditorValidationError(
                "glossary applicability decision references an unknown source term"
            )
        if page_index not in ocr_by_page:
            ocr_by_page[page_index] = _read_ocr_for_binding(root, queue, page_index)
        region = _ocr_region(ocr_by_page[page_index], override.region_id)
        if region is None:
            raise ReviewEditorValidationError(
                "glossary applicability decision references an unknown OCR region"
            )
        if human and not any(
            term in region.text.strip()
            for term in (entry.source_term, *entry.normalized_variants)
        ):
            raise ReviewEditorValidationError(
                "glossary applicability decision has no Japanese source occurrence "
                f"in page {page_index + 1} region {override.region_id}"
            )


def _backend_from_evidence(detail: str, prefix: str) -> str | None:
    """Return the OCR backend one queue evidence detail names, if it names one."""

    if not detail.startswith(prefix) or not detail.endswith(_OCR_EVIDENCE_SUFFIX):
        return None
    return detail[len(prefix) : -len(_OCR_EVIDENCE_SUFFIX)].strip() or None


def _queue_ocr_backends(queue: ReviewQueue) -> tuple[str, str]:
    """Return the OCR backend pair the persisted queue was derived with.

    The queue does not record its build options, but every OCR item names both
    backends in its evidence details, so a rebuild can reuse exactly the pair
    that produced the findings a reviewer just decided about.
    """

    primary: str | None = None
    secondary: str | None = None
    for item in queue.items:
        for evidence in item.evidence:
            primary = primary or _backend_from_evidence(
                evidence.detail, _PRIMARY_OCR_EVIDENCE_PREFIX
            )
            secondary = secondary or _backend_from_evidence(
                evidence.detail, _SECONDARY_OCR_EVIDENCE_PREFIX
            )
    return (
        primary or DEFAULT_PRIMARY_OCR_BACKEND,
        secondary or DEFAULT_SECONDARY_OCR_BACKEND,
    )


def _ocr_adjudication_binding(
    root: Path, queue: ReviewQueue, item: ReviewQueueItem
) -> dict[str, object] | None:
    """Return the two exact backend readings one OCR disagreement disputes.

    Both readings are read from the artifacts the finding itself cites, at the
    digests the finding recorded, so an adjudication can only adopt text a
    backend really produced. Nothing here rewrites OCR.
    """

    if item.category is not ReviewCategory.OCR_DISAGREEMENT or item.region_id is None:
        return None
    binding: dict[str, object] = {
        "supported": False,
        "region_id": item.region_id,
        "primary_backend": None,
        "secondary_backend": None,
        "primary_text": None,
        "secondary_text": None,
        "error": None,
    }
    sides: dict[str, tuple[str, ReviewEvidence]] = {}
    for evidence in item.evidence:
        for role, prefix in (
            ("primary", _PRIMARY_OCR_EVIDENCE_PREFIX),
            ("secondary", _SECONDARY_OCR_EVIDENCE_PREFIX),
        ):
            backend = _backend_from_evidence(evidence.detail, prefix)
            if backend is not None and role not in sides:
                sides[role] = (backend, evidence)
    if set(sides) != {"primary", "secondary"}:
        binding["error"] = "the finding does not cite two named OCR backends"
        return binding
    for role, (backend, evidence) in sides.items():
        binding[f"{role}_backend"] = backend
        descriptor = _artifact_from_relative(root, evidence.artifact)
        if descriptor is None or not descriptor["exists"]:
            binding["error"] = f"{role} {backend} OCR evidence is missing"
            return binding
        if descriptor["sha256"] != evidence.sha256:
            binding["error"] = f"{role} {backend} OCR evidence is stale"
            return binding
        try:
            page = _read_bounded_model(
                root.joinpath(*PurePosixPath(evidence.artifact).parts), OCRPage
            )
            _identity(
                page,
                document_id=queue.document_id,
                page_index=item.page_index,
                label=f"{role} OCR",
            )
        except (OSError, UnicodeError, ValueError, ValidationError):
            binding["error"] = f"{role} {backend} OCR evidence is malformed"
            return binding
        region = _ocr_region(page, item.region_id)
        binding[f"{role}_text"] = None if region is None else region.text
    if binding["primary_backend"] == binding["secondary_backend"]:
        binding["error"] = "the finding cites one OCR backend twice"
        return binding
    if binding["primary_text"] is None and binding["secondary_text"] is None:
        binding["error"] = "neither backend read the disputed region"
        return binding
    binding["supported"] = True
    return binding


def _residue_binding(
    root: Path, page_index: int, evidence: BookPageEvidence | None
) -> dict[str, object]:
    """Return the exact residue evidence a waiver for this page may cite."""

    binding: dict[str, object] = {
        "supported": False,
        "page_index": page_index,
        "evidence_path": None,
        "evidence_sha256": None,
        "region_ids": [],
        "error": None,
    }
    if evidence is None:
        binding["error"] = "canonical page evidence is unavailable"
        return binding
    residue = evidence.residue_evidence
    if residue is None:
        binding["error"] = "the page records no post-clean residue evidence"
        return binding
    binding.update(
        {
            "evidence_path": residue.evidence_path,
            "evidence_sha256": residue.evidence_sha256,
            "region_ids": list(residue.residue_region_ids),
        }
    )
    descriptor = _artifact_from_relative(root, residue.evidence_path)
    if descriptor is None or not descriptor["exists"]:
        binding["error"] = "residue evidence is missing"
        return binding
    if descriptor["sha256"] != residue.evidence_sha256:
        binding["error"] = "residue evidence is stale"
        return binding
    if not residue.residue_region_ids:
        binding["error"] = "the page records no residue region"
        return binding
    binding["supported"] = True
    return binding


def _validate_ocr_adjudication(
    binding: dict[str, object] | None, decision: object
) -> None:
    """Require one adjudication to snapshot exactly the disputed readings."""

    adjudication = getattr(decision, "ocr_adjudication", None)
    if adjudication is None:
        return
    if binding is None:
        raise ReviewEditorValidationError(
            "only an OCR disagreement finding may carry an OCR adjudication"
        )
    if not binding["supported"]:
        raise ReviewEditorValidationError(
            f"OCR adjudication has no exact backend readings: {binding['error']}"
        )
    if (
        adjudication.primary_backend != binding["primary_backend"]
        or adjudication.secondary_backend != binding["secondary_backend"]
        or adjudication.primary_text != binding["primary_text"]
        or adjudication.secondary_text != binding["secondary_text"]
    ):
        raise ReviewEditorValidationError(
            "OCR adjudication does not snapshot the exact disputed backend readings"
        )


def _decision_binding(
    item: ReviewQueueItem,
) -> tuple[str, tuple[ReviewDecisionEvidence, ...] | None]:
    if review_finding_id is None or review_finding_evidence is None:
        raise ReviewEditorValidationError("exact review decisions are unavailable")
    return review_finding_id(item), review_finding_evidence(item)


def _validate_review_decisions(
    root: Path,
    queue: ReviewQueue,
    decisions: BaseModel,
    *,
    prior: BaseModel | None,
) -> None:
    """Check one decision artifact a reviewer is about to persist.

    Every decision must bind to a finding this queue reports right now, with the
    exact evidence digests that finding was derived from, so a write can never
    close something against artifacts that already moved. A decision whose
    finding the queue no longer reports may only be kept exactly as persisted.

    Reading is deliberately more forgiving: a persisted decision whose evidence
    has since changed is stale, not malformed, and the derived queue keeps its
    finding open, so it must never make the review surface unreadable.
    """

    if getattr(decisions, "document_id", None) != queue.document_id:
        raise ReviewEditorValidationError(
            "review decisions document identity does not match the review queue"
        )
    current = {_decision_binding(item)[0]: item for item in queue.items}
    previous = {
        decision.finding_id: decision
        for decision in (() if prior is None else getattr(prior, "decisions", ()))
    }
    for decision in getattr(decisions, "decisions", ()):
        item = current.get(decision.finding_id)
        if item is not None:
            finding_id, expected_evidence = _decision_binding(item)
            if finding_id != decision.finding_id or expected_evidence is None:
                raise ReviewEditorValidationError(
                    "review decision finding cannot be bound to hashed queue evidence"
                )
            expected = tuple(
                (entry.artifact, entry.sha256) for entry in expected_evidence
            )
            observed = tuple(
                (entry.artifact, entry.sha256) for entry in decision.evidence
            )
            if observed != expected:
                raise ReviewEditorValidationError(
                    "review decision evidence does not match the queue finding"
                )
            _validate_ocr_adjudication(
                _ocr_adjudication_binding(root, queue, item), decision
            )
        else:
            # A finding this queue no longer reports cannot be judged again: its
            # evidence is no longer derived, so a decision about it may only be
            # kept exactly as persisted, or removed.
            if previous.get(decision.finding_id) != decision:
                raise ReviewEditorValidationError(
                    "review decision does not identify a current queue finding and "
                    "is not the persisted decision for a prior finding"
                )
            # Historical evidence may have moved or disappeared. Equality with the
            # persisted decision above is the only admissible operation; it is not
            # current evidence and must not be revalidated against disk.
            continue
        for entry in decision.evidence:
            descriptor = _artifact_from_relative(root, entry.artifact)
            if (
                descriptor is None
                or not descriptor["exists"]
                or descriptor["sha256"] != entry.sha256
            ):
                raise ReviewEditorValidationError(
                    "review decision evidence is missing or stale"
                )


def _existing_revision_files(
    root: Path, queue: ReviewQueue
) -> dict[int, TranslationRevisionFile]:
    revisions: dict[int, TranslationRevisionFile] = {}
    for page_index in range(queue.page_count):
        path = book_page_paths(root, page_index).revision_json
        descriptor = _artifact_descriptor(root, path)
        if not descriptor["exists"]:
            continue
        try:
            revision = _read_bounded_model(path, TranslationRevisionFile)
            _validate_translation_revision(root, queue, page_index, revision)
        except ReviewEditorValidationError:
            raise
        except (OSError, UnicodeError, ValueError, ValidationError) as error:
            raise ReviewEditorValidationError(
                "canonical translation revision is malformed"
            ) from error
        revisions[page_index] = revision
    return revisions


def _read_existing_book_decision(
    root: Path, queue: ReviewQueue
) -> BookDecisionFile | None:
    path = root / _BOOK_DECISION_RELATIVE_PATH
    if not _artifact_descriptor(root, path)["exists"]:
        return None
    try:
        decision = _read_bounded_model(path, BookDecisionFile)
        _validate_book_decision(root, queue, decision)
    except ReviewEditorValidationError:
        raise
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "canonical book decision is malformed"
        ) from error
    return decision


def _read_existing_glossary(root: Path, queue: ReviewQueue) -> GlossaryArtifact | None:
    path = root / _GLOSSARY_RELATIVE_PATH
    if not _artifact_descriptor(root, path)["exists"]:
        return None
    try:
        glossary = _read_bounded_model(path, GlossaryArtifact)
        _validate_glossary(root, queue, glossary)
    except ReviewEditorValidationError:
        raise
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError("canonical glossary is malformed") from error
    return glossary


def _read_existing_review_decisions(root: Path, queue: ReviewQueue) -> BaseModel | None:
    if ReviewDecisionFile is None or read_review_decisions is None:
        return None
    path = root / REVIEW_DECISIONS_RELATIVE_PATH
    if not _artifact_descriptor(root, path)["exists"]:
        return None
    try:
        decisions = read_review_decisions(path)
        if decisions.document_id != queue.document_id:
            raise ReviewEditorValidationError(
                "review decisions document identity does not match the review queue"
            )
    except ReviewEditorValidationError:
        raise
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "canonical review decisions are malformed"
        ) from error
    return decisions


def _editable_descriptor(
    root: Path,
    path: Path,
    artifact: BaseModel | None,
    *,
    template: dict[str, object] | None = None,
    supported: bool = True,
) -> dict[str, object]:
    """Describe one canonical decision destination the editor may write.

    ``template`` is what a form must start from when the destination is absent:
    the identity and coverage the server derived, with every human field left
    for the reviewer. It is never authority; only the persisted artifact is.
    """

    descriptor = _artifact_descriptor(root, path)
    return {
        "supported": supported,
        "path": descriptor["path"],
        "url": descriptor["url"],
        "sha256": descriptor["sha256"],
        "artifact": None if artifact is None else artifact.model_dump(mode="json"),
        "template": template,
    }


def _review_decisions_template(queue: ReviewQueue) -> dict[str, object] | None:
    """Return one complete, valid, empty decision artifact for this book."""

    if ReviewDecisionFile is None:
        return None
    return ReviewDecisionFile(
        document_id=queue.document_id,
        updated_at=queue.generated_at,
        decisions=(),
    ).model_dump(mode="json")


def _book_decision_template(queue: ReviewQueue) -> dict[str, object]:
    return {
        "schema_version": 1,
        "document_id": queue.document_id,
        "reviewer": None,
        "reviewed_at": None,
        "page_indexes": list(range(queue.page_count)),
        "layout_revisions": [],
        "residue_waivers": [],
        "notes": None,
    }


def _glossary_template(queue: ReviewQueue) -> dict[str, object]:
    return {
        "schema_version": 1,
        "document_id": queue.document_id,
        "glossary_version": None,
        "reviewer": None,
        "reviewed_at": None,
        "entries": [],
        "applicability_overrides": [],
    }


def _translation_revision_template(
    root: Path,
    queue: ReviewQueue,
    page_index: int,
    review: TranslationReviewArtifact | None,
) -> dict[str, object] | None:
    """Return the revision a reviewer would start from for one page.

    Coverage comes from the canonical translation request, and the reviewer model
    provenance from the persisted model review when there is one, so a human edit
    records who reviewed without inventing a model that never ran.
    """

    try:
        translation = _read_translation_for_decision(root, queue, page_index)
    except ReviewEditorValidationError:
        return None
    provenance = None if review is None else review.result.provenance
    return {
        "schema_version": 1,
        "source_request_sha256": translation.request_sha256,
        "reviewer_model": (
            _HUMAN_REVIEWER_MODEL if provenance is None else provenance.resolved_model
        ),
        "reviewer_provider": None if provenance is None else provenance.provider,
        "accepted_region_ids": list(translation.source_region_ids),
        "revisions": [],
        "reviewer": None,
        "reviewed_at": None,
    }


def _review_draft(
    root: Path, queue: ReviewQueue, queue_sha256: str
) -> tuple[dict[str, object], ReviewDraftManifest | None]:
    path = root / _REVIEW_DRAFT_RELATIVE_PATH
    descriptor = _artifact_descriptor(root, path)
    if not descriptor["exists"]:
        return {
            "status": "manifest_missing",
            "artifact": descriptor,
            "error": None,
        }, None
    try:
        manifest = _read_bounded_model(path, ReviewDraftManifest)
    except (OSError, UnicodeError, ValueError, ValidationError):
        return {
            "status": "manifest_invalid",
            "artifact": descriptor,
            "error": "review-draft manifest failed strict validation",
        }, None
    if (
        manifest.document_id != queue.document_id
        or manifest.page_count != queue.page_count
        or manifest.review_queue != _relative(root, review_queue_path(root))
        or manifest.review_queue_sha256 != queue_sha256
    ):
        return {
            "status": "manifest_stale",
            "artifact": descriptor,
            "error": "review-draft manifest does not match the current queue",
        }, None
    return {"status": "available", "artifact": descriptor, "error": None}, manifest


def _source_fallback(
    root: Path,
    page_index: int,
    draft_state: Mapping[str, object],
    manifest: ReviewDraftManifest | None,
) -> dict[str, object]:
    if manifest is None:
        return {
            "status": draft_state["status"],
            "active": None,
            "explicit": False,
            "disposition": None,
            "selected_artifact": None,
            "selected_sha256": None,
            "blocked_region_ids": [],
            "blocked_categories": [],
        }
    page = manifest.pages[page_index]
    active = page.disposition is ReviewDraftDisposition.SOURCE_REVIEW_BLOCKED
    selected = _artifact_from_relative(root, page.selected_artifact)
    status = "source_fallback" if active else "translated_proof"
    if selected is None or not selected["exists"]:
        status = "selected_artifact_missing"
    elif selected["sha256"] != page.selected_sha256:
        status = "selected_artifact_stale"
    return {
        "status": status,
        "active": active,
        "explicit": True,
        "disposition": page.disposition.value,
        "selected_artifact": selected,
        "selected_sha256": page.selected_sha256,
        "blocked_region_ids": list(page.blocked_region_ids),
        "blocked_categories": list(page.blocked_categories),
    }


def _queue_item_payload(
    item: ReviewQueueItem,
    adjudications: Mapping[str, dict[str, object] | None] | None = None,
) -> dict[str, object]:
    """Project one queue finding with the identity a decision must reuse.

    ``adjudications`` supplies the disputed OCR readings for the selected page
    only: deriving them for a whole book's queue would read two OCR artifacts per
    finding, and only the selected finding can actually be decided.
    """

    payload = item.model_dump(mode="json")
    payload["ocr_adjudication"] = None
    if review_finding_id is None or review_finding_evidence is None:
        payload["finding_id"] = None
        payload["decision_evidence"] = None
        payload["decision_supported"] = False
        return payload
    payload["finding_id"] = review_finding_id(item)
    evidence = review_finding_evidence(item)
    payload["decision_evidence"] = (
        None
        if evidence is None
        else [entry.model_dump(mode="json") for entry in evidence]
    )
    payload["decision_supported"] = evidence is not None
    if adjudications is not None:
        payload["ocr_adjudication"] = adjudications.get(payload["finding_id"])
    return payload


def _page_status(items: Sequence[ReviewQueueItem]) -> str:
    priorities = {item.priority for item in items}
    if priorities & {ReviewPriority.P0, ReviewPriority.P1}:
        return "blocked"
    if ReviewPriority.P2 in priorities:
        return "open"
    return "clear"


def _page_summary(
    root: Path,
    page_index: int,
    items: Sequence[ReviewQueueItem],
    revisions: Mapping[int, TranslationRevisionFile],
    fallback: Mapping[str, object],
) -> dict[str, object]:
    paths = book_page_paths(root, page_index)
    source_path = _source_image_path(root, page_index)
    return {
        "page_index": page_index,
        "page_number": page_index + 1,
        "status": _page_status(items),
        "queue_count": len(items),
        "priorities": sorted({item.priority.value for item in items}),
        "categories": sorted({item.category.value for item in items}),
        "source_fallback": dict(fallback),
        "editable": {
            "translation_revision": _editable_descriptor(
                root,
                paths.revision_json,
                revisions.get(page_index),
            )
        },
        "artifacts": {
            "source_image": _artifact_descriptor(root, source_path),
            "ocr": _artifact_descriptor(root, paths.ocr_json),
            "translation": _artifact_descriptor(root, paths.translation_json),
            "review": _artifact_descriptor(root, paths.review_json),
            "reviewed_translation": _artifact_descriptor(
                root, paths.reviewed_translation_json
            ),
            "scorecard": _artifact_descriptor(root, paths.scorecard_json),
            "proof": _artifact_descriptor(root, paths.proof_pdf),
            "proof_audit": _artifact_descriptor(root, paths.proof_artifact_json),
            "page_evidence": _artifact_descriptor(root, paths.proof_evidence_json),
        },
    }


def _selected_evidence(
    root: Path,
    queue: ReviewQueue,
    page_index: int,
    revision: TranslationRevisionFile | None,
) -> tuple[dict[str, object], dict[str, BaseModel | None]]:
    paths = book_page_paths(root, page_index)
    source_path = _source_image_path(root, page_index)
    source_descriptor = _artifact_descriptor(root, source_path)
    source_sha256 = source_descriptor["sha256"]

    def page_identity(artifact: BaseModel, label: str) -> None:
        _identity(
            artifact,
            document_id=queue.document_id,
            page_index=page_index,
            label=label,
        )

    def ocr_identity(artifact: OCRPage) -> None:
        page_identity(artifact, "OCR")
        if source_sha256 is not None and artifact.source_image_sha256 != source_sha256:
            raise ValueError("OCR source image digest is stale")

    ocr_entry, ocr = _optional_model(
        root, paths.ocr_json, OCRPage, validate=ocr_identity
    )

    def translation_identity(artifact: TranslationArtifact) -> None:
        page_identity(artifact, "translation")
        if source_sha256 is not None and artifact.source_image_sha256 != source_sha256:
            raise ValueError("translation source image digest is stale")

    translation_entry, translation = _optional_model(
        root,
        paths.translation_json,
        TranslationArtifact,
        validate=translation_identity,
    )

    def review_identity(artifact: TranslationReviewArtifact) -> None:
        page_identity(artifact, "translation review")
        if translation is not None and (
            artifact.source_request_sha256 != translation.request_sha256
        ):
            raise ValueError("translation review request identity is stale")

    review_entry, review = _optional_model(
        root, paths.review_json, TranslationReviewArtifact, validate=review_identity
    )
    reviewed_entry, reviewed = _optional_model(
        root,
        paths.reviewed_translation_json,
        TranslationArtifact,
        validate=translation_identity,
    )

    def scorecard_identity(artifact: TranslationScorecard) -> None:
        page_identity(artifact, "translation scorecard")
        semantic = reviewed if reviewed is not None else translation
        if semantic is not None:
            audit_translation_scorecard(semantic, artifact)

    scorecard_entry, scorecard = _optional_model(
        root,
        paths.scorecard_json,
        TranslationScorecard,
        validate=scorecard_identity,
    )

    def vision_queue_identity(artifact: VisionCorrectiveQueue) -> None:
        page_identity(artifact, "vision corrective queue")

    vision_queue_entry, vision_queue = _optional_model(
        root,
        paths.vision_corrective_dir / "vision-corrective.queue.json",
        VisionCorrectiveQueue,
        validate=vision_queue_identity,
    )

    def vision_report_identity(artifact: VisionCorrectiveReport) -> None:
        if vision_queue is not None:
            queue_descriptor = cast(
                Mapping[str, object], vision_queue_entry["artifact"]
            )
            if (
                artifact.request_sha256 != vision_queue.request_sha256
                or artifact.queue_sha256 != queue_descriptor["sha256"]
            ):
                raise ValueError("vision corrective report is stale")

    vision_report_entry, vision_report = _optional_model(
        root,
        paths.vision_corrective_report_json,
        VisionCorrectiveReport,
        validate=vision_report_identity,
    )
    vision_stage_entry, vision_stage = _optional_model(
        root,
        paths.vision_corrective_stage_json,
        BookVisionCorrectiveStageArtifact,
        validate=lambda artifact: page_identity(artifact, "vision corrective stage"),
    )
    vision_review_path = (
        paths.vision_review_json
        if vision_stage is None
        else root / vision_stage.semantic_review
    )
    vision_revision_path = (
        paths.vision_revision_json
        if vision_stage is None
        else root / vision_stage.revision
    )
    vision_reviewed_path = (
        paths.vision_reviewed_translation_json
        if vision_stage is None
        else root / vision_stage.reviewed_translation
    )
    vision_scorecard_path = (
        paths.vision_scorecard_json
        if vision_stage is None
        else root / vision_stage.scorecard
    )

    def stage_digest_matches(path: Path, expected: str, label: str) -> None:
        if _artifact_descriptor(root, path)["sha256"] != expected:
            raise ValueError(f"{label} digest does not match the corrective stage")

    def vision_review_identity(artifact: TranslationReviewArtifact) -> None:
        review_identity(artifact)
        if vision_stage is not None:
            stage_digest_matches(
                vision_review_path,
                vision_stage.semantic_review_sha256,
                "vision semantic review",
            )

    vision_review_entry, vision_review = _optional_model(
        root,
        vision_review_path,
        TranslationReviewArtifact,
        validate=vision_review_identity,
    )

    def vision_revision_identity(artifact: TranslationRevisionFile) -> None:
        if vision_stage is not None:
            stage_digest_matches(
                vision_revision_path,
                vision_stage.revision_sha256,
                "vision revision",
            )

    vision_revision_entry, vision_revision = _optional_model(
        root,
        vision_revision_path,
        TranslationRevisionFile,
        validate=vision_revision_identity,
    )

    def vision_reviewed_identity(artifact: TranslationArtifact) -> None:
        translation_identity(artifact)
        if vision_stage is not None:
            stage_digest_matches(
                vision_reviewed_path,
                vision_stage.reviewed_translation_sha256,
                "vision reviewed translation",
            )

    vision_reviewed_entry, vision_reviewed = _optional_model(
        root,
        vision_reviewed_path,
        TranslationArtifact,
        validate=vision_reviewed_identity,
    )

    def vision_scorecard_identity(artifact: TranslationScorecard) -> None:
        page_identity(artifact, "vision translation scorecard")
        semantic = vision_reviewed or reviewed or translation
        if semantic is not None:
            audit_translation_scorecard(semantic, artifact)
        if vision_stage is not None:
            stage_digest_matches(
                vision_scorecard_path,
                vision_stage.scorecard_sha256,
                "vision scorecard",
            )

    vision_scorecard_entry, vision_scorecard = _optional_model(
        root,
        vision_scorecard_path,
        TranslationScorecard,
        validate=vision_scorecard_identity,
    )

    def proof_identity(artifact: PageProofArtifact) -> None:
        page_identity(artifact, "page proof")
        if source_sha256 is not None and artifact.source_image_sha256 != source_sha256:
            raise ValueError("page proof source image digest is stale")

    proof_entry, proof = _optional_model(
        root,
        paths.proof_artifact_json,
        PageProofArtifact,
        validate=proof_identity,
    )
    page_evidence_entry, page_evidence = _optional_model(
        root,
        paths.proof_evidence_json,
        BookPageEvidence,
        validate=lambda artifact: page_identity(artifact, "page evidence"),
    )
    revision_descriptor = _artifact_descriptor(root, paths.revision_json)
    revision_entry = {
        "status": "available" if revision is not None else "missing",
        "artifact": revision_descriptor,
        "data": None if revision is None else revision.model_dump(mode="json"),
        "error": None,
    }
    evidence = {
        "ocr": ocr_entry,
        "translation": translation_entry,
        "review": review_entry,
        "revision": revision_entry,
        "reviewed_translation": reviewed_entry,
        "scorecard": scorecard_entry,
        "vision_corrective_queue": vision_queue_entry,
        "vision_corrective_report": vision_report_entry,
        "vision_corrective_stage": vision_stage_entry,
        "vision_review": vision_review_entry,
        "vision_revision": vision_revision_entry,
        "vision_reviewed_translation": vision_reviewed_entry,
        "vision_scorecard": vision_scorecard_entry,
        "proof_audit": proof_entry,
        "page_evidence": page_evidence_entry,
    }
    models: dict[str, BaseModel | None] = {
        "ocr": ocr,
        "translation": translation,
        "review": review,
        "revision": revision,
        "reviewed_translation": reviewed,
        "scorecard": scorecard,
        "vision_corrective_queue": vision_queue,
        "vision_corrective_report": vision_report,
        "vision_corrective_stage": vision_stage,
        "vision_review": vision_review,
        "vision_revision": vision_revision,
        "vision_reviewed_translation": vision_reviewed,
        "vision_scorecard": vision_scorecard,
        "proof": proof,
        "page_evidence": page_evidence,
    }
    return evidence, models


class _NeighborOCR(TypedDict):
    page_index: int
    page_number: int
    status: object
    artifact: object
    text: str | None


def _neighboring_ocr(
    root: Path, queue: ReviewQueue, page_index: int
) -> list[_NeighborOCR]:
    neighbors: list[_NeighborOCR] = []
    for neighbor_index in (page_index - 1, page_index + 1):
        if neighbor_index < 0 or neighbor_index >= queue.page_count:
            continue
        path = book_page_paths(root, neighbor_index).ocr_json
        entry, page = _optional_model(
            root,
            path,
            OCRPage,
            validate=lambda artifact, index=neighbor_index: _identity(
                artifact,
                document_id=queue.document_id,
                page_index=index,
                label="neighbor OCR",
            ),
        )
        neighbors.append(
            {
                "page_index": neighbor_index,
                "page_number": neighbor_index + 1,
                "status": entry["status"],
                "artifact": entry["artifact"],
                "text": (
                    None
                    if page is None
                    else "\n".join(region.text for region in page.regions)
                ),
            }
        )
    return neighbors


def _regions(
    models: Mapping[str, BaseModel | None],
    page_items: Sequence[ReviewQueueItem],
    neighbors: Sequence[_NeighborOCR],
    adjudications: Mapping[str, dict[str, object] | None],
) -> list[dict[str, object]]:
    ocr = models["ocr"]
    if not isinstance(ocr, OCRPage):
        return []
    translations = next(
        (
            candidate
            for candidate in (
                models["vision_reviewed_translation"],
                models["reviewed_translation"],
                models["translation"],
            )
            if isinstance(candidate, TranslationArtifact)
        ),
        None,
    )
    review = next(
        (
            candidate
            for candidate in (models["vision_review"], models["review"])
            if isinstance(candidate, TranslationReviewArtifact)
        ),
        None,
    )
    scorecard = next(
        (
            candidate
            for candidate in (models["vision_scorecard"], models["scorecard"])
            if isinstance(candidate, TranslationScorecard)
        ),
        None,
    )
    revision = models["revision"]
    proof = models["proof"]
    translation_by_id = (
        {}
        if translations is None
        else {item.region_id: item for item in translations.result.results}
    )
    review_by_id = (
        {}
        if review is None
        else {item.region_id: item for item in review.result.outcomes}
    )
    score_by_id = (
        {}
        if scorecard is None
        else {item.region_id: item for item in scorecard.regions}
    )
    revision_by_id = (
        {}
        if not isinstance(revision, TranslationRevisionFile)
        else {item.region_id: item for item in revision.revisions}
    )
    accepted_ids = (
        set()
        if not isinstance(revision, TranslationRevisionFile)
        else set(revision.accepted_region_ids)
    )
    placements = (
        {}
        if not isinstance(proof, PageProofArtifact)
        else {item.region_id: item for item in proof.placements}
    )
    dispositions = (
        {}
        if not isinstance(proof, PageProofArtifact)
        else {item.region_id: item for item in proof.dispositions}
    )
    neighbor_text = {
        "previous_page": next(
            (item["text"] for item in neighbors if item["page_index"] < ocr.page_index),
            None,
        ),
        "next_page": next(
            (item["text"] for item in neighbors if item["page_index"] > ocr.page_index),
            None,
        ),
    }
    projected: list[dict[str, object]] = []
    for position, region in enumerate(ocr.regions):
        translated = translation_by_id.get(region.region_id)
        polygon = [list(point) for point in region.polygon]
        left = min(point[0] for point in region.polygon)
        top = min(point[1] for point in region.polygon)
        right = max(point[0] for point in region.polygon)
        bottom = max(point[1] for point in region.polygon)
        region_items = [
            item for item in page_items if item.region_id == region.region_id
        ]
        projected.append(
            {
                "region_id": region.region_id,
                "reading_order": region.reading_order,
                "polygon": polygon,
                "box": {"left": left, "top": top, "right": right, "bottom": bottom},
                "source": None if translated is None else translated.source_text,
                "source_text": None if translated is None else translated.source_text,
                "ocr": region.text,
                "ocr_text": region.text,
                "english": None if translated is None else translated.english,
                "glossary_terms": (
                    [] if translated is None else list(translated.glossary_terms)
                ),
                "confidence": region.confidence,
                "orientation": region.orientation,
                "kind": region.kind,
                "context": {
                    "previous_region": (
                        None if position == 0 else ocr.regions[position - 1].text
                    ),
                    "next_region": (
                        None
                        if position + 1 == len(ocr.regions)
                        else ocr.regions[position + 1].text
                    ),
                    **neighbor_text,
                },
                "review": (
                    None
                    if region.region_id not in review_by_id
                    else review_by_id[region.region_id].model_dump(mode="json")
                ),
                "scorecard": (
                    None
                    if region.region_id not in score_by_id
                    else score_by_id[region.region_id].model_dump(mode="json")
                ),
                "revision": (
                    {"accepted": True}
                    if region.region_id in accepted_ids
                    else None
                    if region.region_id not in revision_by_id
                    else revision_by_id[region.region_id].model_dump(mode="json")
                ),
                "proof": {
                    "placement": (
                        None
                        if region.region_id not in placements
                        else placements[region.region_id].model_dump(mode="json")
                    ),
                    "disposition": (
                        None
                        if region.region_id not in dispositions
                        else dispositions[region.region_id].model_dump(mode="json")
                    ),
                },
                "queue_items": [
                    _queue_item_payload(item, adjudications) for item in region_items
                ],
                "crop_artifact": None,
                "context_artifacts": [item["artifact"] for item in neighbors],
            }
        )
    return projected


_RERUN_ACTION_COMBINATIONS: tuple[
    tuple[str, tuple[review_rerun.ReviewRerunAction, ...], str], ...
] = (
    (
        "apply_revision",
        (review_rerun.ReviewRerunAction.APPLY_REVISION,),
        "Apply saved revision",
    ),
    (
        "review",
        (review_rerun.ReviewRerunAction.REVIEW,),
        "Semantic review (network)",
    ),
    (
        "proof",
        (review_rerun.ReviewRerunAction.PROOF,),
        "Proof: cleanup, typeset & audit",
    ),
    (
        "apply_revision+proof",
        (
            review_rerun.ReviewRerunAction.APPLY_REVISION,
            review_rerun.ReviewRerunAction.PROOF,
        ),
        "Apply saved revision + proof",
    ),
    (
        "review+proof",
        (
            review_rerun.ReviewRerunAction.REVIEW,
            review_rerun.ReviewRerunAction.PROOF,
        ),
        "Semantic review (network) + proof",
    ),
)


def _text_review_config_projection(root: Path, document_id: str) -> dict[str, object]:
    """Describe the only persisted configuration a network review may use."""

    path = root / PurePosixPath(review_rerun.TEXT_REVIEW_CONFIG_RELATIVE_PATH)
    descriptor = _artifact_descriptor(root, path)
    resolved = _confined_existing_file(root, path)
    if resolved is None:
        return {
            "status": "unavailable",
            "configured": False,
            "artifact": descriptor,
            "config": None,
            "error": (
                "No strict text-review configuration is persisted. "
                "No model, provider, prompt version, or price policy will be inferred."
            ),
        }
    try:
        with resolved.open("rb") as stream:
            payload = stream.read(review_rerun.MAX_TEXT_REVIEW_CONFIG_BYTES + 1)
    except OSError:
        return {
            "status": "unavailable",
            "configured": False,
            "artifact": descriptor,
            "config": None,
            "error": (
                "The persisted text-review configuration could not be read safely."
            ),
        }
    if len(payload) > review_rerun.MAX_TEXT_REVIEW_CONFIG_BYTES:
        return {
            "status": "unavailable",
            "configured": False,
            "artifact": descriptor,
            "config": None,
            "error": (
                "The persisted text-review configuration exceeds "
                f"{review_rerun.MAX_TEXT_REVIEW_CONFIG_BYTES} bytes."
            ),
        }
    try:
        config = review_rerun.TextReviewConfig.model_validate_json(payload)
    except ValidationError as error:
        return {
            "status": "unavailable",
            "configured": False,
            "artifact": descriptor,
            "config": None,
            "error": f"The persisted text-review configuration is invalid: {error}",
        }
    if config.document_id != document_id:
        return {
            "status": "unavailable",
            "configured": False,
            "artifact": descriptor,
            "config": None,
            "error": (
                "The persisted text-review configuration belongs to another document."
            ),
        }
    return {
        "status": "configured",
        "configured": True,
        "artifact": descriptor,
        "config": config.model_dump(mode="json"),
        "error": None,
    }


def _last_rerun_projection(
    root: Path, document_id: str, page_index: int
) -> dict[str, object]:
    """Read the one canonical persisted rerun record for this page, if present."""

    path = review_rerun.review_rerun_record_path(root, page_index)
    descriptor = _artifact_descriptor(root, path)
    if not descriptor["exists"]:
        return {
            "status": "absent",
            "state": None,
            "artifact": descriptor,
            "record": None,
        }
    try:
        record = review_rerun.read_review_rerun_record(path)
    except (OSError, ValueError) as error:
        raise ReviewEditorValidationError(
            f"persisted page rerun record failed strict validation: {error}"
        ) from error
    if record.document_id != document_id or record.page_index != page_index:
        raise ReviewEditorValidationError(
            "persisted page rerun record identity does not match its canonical page"
        )
    return {
        "status": "persisted",
        "state": record.state.value,
        "artifact": descriptor,
        "record": record.model_dump(mode="json"),
    }


def _page_rerun_projection(
    root: Path, queue: ReviewQueue, queue_sha256: str, page_index: int
) -> dict[str, object]:
    """Project strict request pins for every supported one-page action sequence."""

    ledger = _artifact_descriptor(root, root / LEDGER_ARTIFACT_NAME)
    review_config = _text_review_config_projection(root, queue.document_id)
    plans: list[dict[str, object]] = []
    for plan_id, actions, label in _RERUN_ACTION_COMBINATIONS:
        pin_error: str | None = None
        try:
            expected_inputs = [
                entry.model_dump(mode="json")
                for entry in review_rerun.page_rerun_inputs(root, page_index, actions)
            ]
        except (OSError, ValueError, review_rerun.ReviewRerunError) as error:
            expected_inputs = []
            pin_error = str(error)
        contains_review = review_rerun.ReviewRerunAction.REVIEW in actions
        if pin_error is not None:
            unavailable_reason = pin_error
        elif contains_review and review_config["configured"] is not True:
            config_error = review_config["error"]
            unavailable_reason = (
                config_error
                if isinstance(config_error, str)
                else "The strict text-review configuration is unavailable."
            )
        else:
            unavailable_reason = None
        plans.append(
            {
                "id": plan_id,
                "label": label,
                "actions": [action.value for action in actions],
                "network_review": contains_review,
                "available": unavailable_reason is None,
                "unavailable_reason": unavailable_reason,
                "expected_queue_sha256": queue_sha256,
                "expected_ledger_sha256": ledger["sha256"],
                "expected_inputs": expected_inputs,
                "configured_inputs": [
                    entry for entry in expected_inputs if entry["sha256"] is not None
                ],
                "unavailable_inputs": [
                    entry for entry in expected_inputs if entry["sha256"] is None
                ],
            }
        )
    return {
        "plans": plans,
        "review_config": review_config,
        "last_record": _last_rerun_projection(root, queue.document_id, page_index),
    }


def build_review_state(
    run_dir: str | Path, page_index: int | None = None
) -> dict[str, object]:
    """Return one strict live projection without mutating any persisted artifact."""

    root = _run_root(run_dir)
    queue, queue_sha256, queue_path = _load_queue(root)
    selected_index = (
        queue.items[0].page_index
        if page_index is None and queue.items
        else queue.reviewed_pages[0]
        if page_index is None
        else page_index
    )
    _require_page(queue, selected_index)

    revisions = _existing_revision_files(root, queue)
    book_decision = _read_existing_book_decision(root, queue)
    glossary = _read_existing_glossary(root, queue)
    review_decisions = _read_existing_review_decisions(root, queue)
    draft_state, draft_manifest = _review_draft(root, queue, queue_sha256)
    items_by_page: dict[int, list[ReviewQueueItem]] = {
        index: [] for index in range(queue.page_count)
    }
    for item in queue.items:
        items_by_page[item.page_index].append(item)
    fallbacks = {
        index: _source_fallback(root, index, draft_state, draft_manifest)
        for index in range(queue.page_count)
    }
    pages = [
        _page_summary(
            root,
            index,
            items_by_page[index],
            revisions,
            fallbacks[index],
        )
        for index in range(queue.page_count)
    ]
    evidence, models = _selected_evidence(
        root, queue, selected_index, revisions.get(selected_index)
    )

    def selected_artifact(name: str) -> object:
        return cast(Mapping[str, object], evidence[name])["artifact"]

    neighbors = _neighboring_ocr(root, queue, selected_index)
    selected_paths = book_page_paths(root, selected_index)
    selected_items = items_by_page[selected_index]
    adjudications = {
        _decision_binding(item)[0]: _ocr_adjudication_binding(root, queue, item)
        for item in selected_items
        if review_finding_id is not None
    }
    page_evidence = models["page_evidence"]
    residue = _residue_binding(
        root,
        selected_index,
        page_evidence if isinstance(page_evidence, BookPageEvidence) else None,
    )
    model_review = models["review"]
    source_path = _source_image_path(root, selected_index)
    queue_payload = queue.model_dump(mode="json")
    queue_payload["items"] = [_queue_item_payload(item) for item in queue.items]
    decision_descriptor = _artifact_descriptor(
        root, root / REVIEW_DECISIONS_RELATIVE_PATH
    )
    recorded_decision_sha256 = (
        None if queue.decisions is None else queue.decisions.sha256
    )
    return {
        "schema_version": _SCHEMA_VERSION,
        "document_id": queue.document_id,
        "page_count": queue.page_count,
        "queue": queue_payload,
        "queue_sha256": queue_sha256,
        "queue_status": queue.status.value,
        "queue_counts": queue.counts.model_dump(mode="json"),
        "queue_decisions_fresh": recorded_decision_sha256
        == decision_descriptor["sha256"],
        "editable": {
            "translation_revision": _editable_descriptor(
                root,
                selected_paths.revision_json,
                revisions.get(selected_index),
                template=_translation_revision_template(
                    root,
                    queue,
                    selected_index,
                    (
                        model_review
                        if isinstance(model_review, TranslationReviewArtifact)
                        else None
                    ),
                ),
            ),
            "book_decision": _editable_descriptor(
                root,
                root / _BOOK_DECISION_RELATIVE_PATH,
                book_decision,
                template=_book_decision_template(queue),
            ),
            "glossary": _editable_descriptor(
                root,
                root / _GLOSSARY_RELATIVE_PATH,
                glossary,
                template=_glossary_template(queue),
            ),
            "review_decisions": _editable_descriptor(
                root,
                root / REVIEW_DECISIONS_RELATIVE_PATH,
                review_decisions,
                template=_review_decisions_template(queue),
                supported=ReviewDecisionFile is not None,
            ),
        },
        "artifacts": {
            "queue": _artifact_descriptor(root, queue_path),
            "source_pdf": _artifact_descriptor(root, root / "source.pdf"),
            "review_draft": dict(draft_state),
            "review_decisions": decision_descriptor,
        },
        "pages": pages,
        "selected_page": {
            "page_index": selected_index,
            "page_number": selected_index + 1,
            "status": _page_status(selected_items),
            "queue_items": [
                _queue_item_payload(item, adjudications) for item in selected_items
            ],
            "source_fallback": fallbacks[selected_index],
            "residue_waiver": residue,
            "regions": _regions(models, selected_items, neighbors, adjudications),
            "neighboring_ocr": neighbors,
            "evidence": evidence,
            "rerun": _page_rerun_projection(root, queue, queue_sha256, selected_index),
            "artifacts": {
                "source_image": _artifact_descriptor(root, source_path),
                "ocr": _artifact_descriptor(root, selected_paths.ocr_json),
                "translation": _artifact_descriptor(
                    root, selected_paths.translation_json
                ),
                "review": _artifact_descriptor(root, selected_paths.review_json),
                "revision": _artifact_descriptor(root, selected_paths.revision_json),
                "reviewed_translation": _artifact_descriptor(
                    root, selected_paths.reviewed_translation_json
                ),
                "scorecard": _artifact_descriptor(root, selected_paths.scorecard_json),
                "vision_corrective_queue": _artifact_descriptor(
                    root,
                    selected_paths.vision_corrective_dir
                    / "vision-corrective.queue.json",
                ),
                "vision_corrective_report": _artifact_descriptor(
                    root, selected_paths.vision_corrective_report_json
                ),
                "vision_corrective_stage": _artifact_descriptor(
                    root, selected_paths.vision_corrective_stage_json
                ),
                "vision_review": selected_artifact("vision_review"),
                "vision_revision": selected_artifact("vision_revision"),
                "vision_reviewed_translation": selected_artifact(
                    "vision_reviewed_translation"
                ),
                "vision_scorecard": selected_artifact("vision_scorecard"),
                "proof": _artifact_descriptor(root, selected_paths.proof_pdf),
                "proof_audit": _artifact_descriptor(
                    root, selected_paths.proof_artifact_json
                ),
                "page_evidence": _artifact_descriptor(
                    root, selected_paths.proof_evidence_json
                ),
            },
        },
    }


def build_repair_review_state(
    run_dir: str | Path, page_index: int | None = None
) -> dict[str, object]:
    """Project persisted repair history without granting browser state authority."""

    root = _run_root(run_dir)
    current_request = read_run_request(run_request_path(root))
    repair_config = current_request.workflow.repair
    vision_gate: dict[str, object] = {
        "status": "unavailable",
        "reason": "No full-page gate is configured for current repair.",
        "artifact": None,
        "results": [],
    }
    if repair_config is not None and repair_config.full_page_gate_relative_path:
        gate_path = root / PurePosixPath(repair_config.full_page_gate_relative_path)
        descriptor = _artifact_descriptor(root, gate_path)
        try:
            gate = read_vision_page_gate_decision(gate_path)
        except (OSError, ValueError, ValidationError) as error:
            vision_gate = {
                "status": "unavailable",
                "reason": f"Configured full-page gate is unavailable or stale: {error}",
                "artifact": descriptor,
                "results": [],
            }
        else:
            vision_gate = {
                "status": "available",
                "reason": None,
                "artifact": descriptor,
                "results": [result.model_dump(mode="json") for result in gate.results],
            }
    session_path = book_repair.repair_session_path(root)
    if not session_path.is_file():
        return {
            "schema_version": 1,
            "configured": bool(repair_config is not None and repair_config.enabled),
            "session": None,
            "vision_gate": vision_gate,
            "pages": [],
            "selected_page": None,
        }
    session = book_repair.read_repair_session(root)
    session_descriptor = _artifact_descriptor(root, session_path)

    def allowed_actions(
        page: book_repair.RepairPageRecord,
        proposal: book_repair.RepairProposal | None,
        decision: book_repair.RepairProposalDecision | None,
        *,
        validated: bool,
    ) -> tuple[list[str], str | None]:
        if (
            proposal is None
            or decision is not None
            or page.terminal_reason != "awaiting_human_approval"
        ):
            return [], None
        actions = ["reject", "escalate"]
        piece = next(
            (
                name
                for name in (
                    "translation_revision",
                    "layout_revision",
                    "false_positive",
                )
                if getattr(proposal, name) is not None
            ),
            None,
        )
        if validated and piece is not None:
            actions.extend(["approve_proposal", "approve_piece"])
        return actions, piece

    pages: list[dict[str, object]] = []
    for binding in session.pages:
        page = book_repair.read_repair_page(root, binding.page_index)
        record_path = book_repair.repair_page_path(root, binding.page_index)
        if (
            binding.record.artifact != record_path.relative_to(root).as_posix()
            or binding.record.sha256 != sha256_file(record_path)
            or page.identity.document_id != session.document_id
            or page.identity.run_request_sha256 != session.run_request_sha256
            or page.identity.repair_config_sha256 != session.repair_config_sha256
            or page.identity.page_index != binding.page_index
        ):
            raise ReviewEditorValidationError(
                "repair page record is stale or does not match its session binding"
            )
        attempts: list[dict[str, object]] = []
        for cycle in page.cycles:
            for attempt in cycle.attempts:
                proposal = None
                decision = None
                proposal_descriptor = None
                receipt: object
                if attempt.proposal is not None:
                    proposal_path = root / PurePosixPath(attempt.proposal.artifact)
                    proposal_descriptor = _artifact_descriptor(root, proposal_path)
                    proposal = book_repair.read_repair_proposal(
                        root,
                        binding.page_index,
                        attempt.cycle_number,
                        attempt.attempt_number,
                    )
                    decision = book_repair.read_latest_repair_proposal_decision(
                        root, attempt.proposal.sha256
                    )
                    receipt = book_repair.read_repair_success_receipt(
                        root, attempt.request_sha256
                    )
                else:
                    receipt = book_repair.read_repair_failure_receipt(
                        root, attempt.request_sha256
                    )
                attempts.append(
                    {
                        "finding_id": attempt.finding_id,
                        "cycle_number": attempt.cycle_number,
                        "attempt_number": attempt.attempt_number,
                        "role": attempt.role,
                        "request_sha256": attempt.request_sha256,
                        "cache_hit": attempt.cache_hit,
                        "reconciled_reuse": attempt.reconciled_reuse,
                        "persisted_reusable": True,
                        "validation": attempt.validation.model_dump(mode="json"),
                        "started_at": attempt.started_at.isoformat(),
                        "settled_at": attempt.settled_at.isoformat(),
                        "call": attempt.call.model_dump(mode="json"),
                        "proposal_artifact": proposal_descriptor,
                        "proposal": (
                            None
                            if proposal is None
                            else proposal.model_dump(mode="json")
                        ),
                        "decision": (
                            None
                            if decision is None
                            else decision.model_dump(mode="json")
                        ),
                        "allowed_actions": allowed_actions(
                            page,
                            proposal,
                            decision,
                            validated=attempt.validation.outcome == "passed",
                        )[0],
                        "allowed_piece": allowed_actions(
                            page,
                            proposal,
                            decision,
                            validated=attempt.validation.outcome == "passed",
                        )[1],
                        "receipt": receipt.model_dump(mode="json"),
                    }
                )
        recorded_requests = {attempt["request_sha256"] for attempt in attempts}
        calls_dir = book_repair.repair_call_path(root, "0" * 64).parent
        if calls_dir.is_dir():
            for call_path in sorted(calls_dir.iterdir()):
                if call_path.is_symlink() or not call_path.name.endswith(
                    ".response.json"
                ):
                    continue
                request_sha256 = call_path.name.removesuffix(".response.json")
                if request_sha256 in recorded_requests:
                    continue
                receipt = book_repair.read_repair_success_receipt(root, request_sha256)
                request = receipt.provenance.request
                if (
                    request.page_index != binding.page_index
                    or request.run_request_sha256 != session.run_request_sha256
                    or receipt.proposal is None
                ):
                    continue
                proposal_path = root / PurePosixPath(receipt.proposal.artifact)
                proposal = book_repair.read_repair_proposal(
                    root,
                    binding.page_index,
                    request.cycle_number,
                    request.attempt_number,
                )
                decision = book_repair.read_latest_repair_proposal_decision(
                    root, receipt.proposal.sha256
                )
                attempts.append(
                    {
                        "finding_id": request.finding_id,
                        "cycle_number": request.cycle_number,
                        "attempt_number": request.attempt_number,
                        "role": request.role,
                        "validation": {
                            "outcome": "passed",
                            "policy_version": proposal.validation.policy_version,
                            "errors": [],
                        },
                        "request_sha256": request.request_sha256,
                        "cache_hit": None,
                        "reconciled_reuse": False,
                        "persisted_reusable": True,
                        "started_at": receipt.provenance.started_at.isoformat(),
                        "settled_at": receipt.provenance.settled_at.isoformat(),
                        "call": _artifact_descriptor(root, call_path),
                        "proposal_artifact": _artifact_descriptor(root, proposal_path),
                        "proposal": proposal.model_dump(mode="json"),
                        "decision": (
                            None
                            if decision is None
                            else decision.model_dump(mode="json")
                        ),
                        "allowed_actions": allowed_actions(
                            page, proposal, decision, validated=True
                        )[0],
                        "allowed_piece": allowed_actions(
                            page, proposal, decision, validated=True
                        )[1],
                        "receipt": receipt.model_dump(mode="json"),
                    }
                )
        pages.append(
            {
                "page_index": binding.page_index,
                "page_number": binding.page_index + 1,
                "page_role": page.identity.page_role,
                "state": page.state,
                "terminal_reason": page.terminal_reason,
                "findings": [
                    finding.model_dump(mode="json") for finding in page.findings
                ],
                "cycles": [cycle.model_dump(mode="json") for cycle in page.cycles],
                "attempts": attempts,
                "canonical_artifacts_changed": list(page.canonical_artifacts_changed),
                "record": _artifact_descriptor(
                    root, book_repair.repair_page_path(root, binding.page_index)
                ),
            }
        )
    selected = (
        next((page for page in pages if page["page_index"] == page_index), None)
        if page_index is not None
        else next(
            (
                page
                for page in pages
                if page["state"] in {"pending", "running", "needs_review", "failed"}
            ),
            pages[0] if pages else None,
        )
    )
    if page_index is not None and selected is None:
        raise IndexError("repair page is outside the persisted repair session")
    return {
        "schema_version": 1,
        "configured": True,
        "session": session.model_dump(mode="json"),
        "session_artifact": session_descriptor,
        "vision_gate": vision_gate,
        "pages": pages,
        "selected_page": selected,
    }


def decide_repair_proposal(
    run_dir: str | Path, envelope: Mapping[str, object]
) -> dict[str, object]:
    """Validate one strict human proposal decision and project its persisted proof."""

    root = _run_root(run_dir)
    request = book_repair.RepairProposalDecisionRequest.model_validate(envelope)
    decision, execution = book_repair.decide_repair_proposal(root, request)
    decision_path = book_repair.repair_proposal_decision_path(
        root, request.proposal.sha256, decision.decision_sha256
    )
    return {
        "ok": True,
        "decision": decision.model_dump(mode="json"),
        "decision_artifact": _artifact_descriptor(root, decision_path),
        "rerun": (None if execution is None else execution.model_dump(mode="json")),
    }


def _parse_envelope[Model: BaseModel](
    envelope: Mapping[str, object], model_type: type[Model]
) -> tuple[str | None, Model]:
    if not isinstance(envelope, Mapping):
        raise ReviewEditorValidationError("write envelope must be a JSON object")
    if set(envelope) != {"expected_sha256", "artifact"}:
        raise ReviewEditorValidationError(
            "write envelope must contain exactly expected_sha256 and artifact"
        )
    expected = envelope["expected_sha256"]
    if expected is not None and (
        not isinstance(expected, str)
        or len(expected) != _SHA256_LENGTH
        or expected != expected.lower()
        or any(character not in "0123456789abcdef" for character in expected)
    ):
        raise ReviewEditorValidationError(
            "expected_sha256 must be a lowercase SHA-256 digest or null"
        )
    artifact = envelope["artifact"]
    if not isinstance(artifact, Mapping):
        raise ReviewEditorValidationError("envelope artifact must be a JSON object")
    try:
        encoded = json.dumps(artifact, ensure_ascii=False, separators=(",", ":"))
        parsed = model_type.model_validate_json(encoded)
    except (TypeError, ValueError, ValidationError) as error:
        raise ReviewEditorValidationError(
            "artifact failed strict schema validation"
        ) from error
    canonical = (
        json.dumps(
            parsed.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    if len(canonical) > _MAX_EDITABLE_BYTES:
        raise ReviewEditorValidationError("editable artifact exceeds the 4 MiB limit")
    return expected, parsed


def _fixed_destination(root: Path, relative: str) -> Path:
    path = root.joinpath(*PurePosixPath(relative).parts)
    try:
        parent = path.parent.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise ReviewEditorValidationError(
            "canonical decision destination is unavailable"
        ) from error
    if not parent.is_relative_to(root) or path.is_symlink():
        raise ReviewEditorValidationError(
            "canonical decision destination is not confined to the run"
        )
    return path


def _current_digest(root: Path, path: Path) -> str | None:
    if not path.exists():
        return None
    resolved = _confined_existing_file(root, path)
    if resolved is None:
        raise ReviewEditorValidationError(
            "canonical decision destination is not a confined regular file"
        )
    return sha256_file(resolved)


def _rebuild_review_queue(root: Path, previous: ReviewQueue) -> dict[str, object]:
    """Re-derive and atomically persist the queue the new decisions imply.

    The queue is derived evidence, not a decision, so a reviewer's counts must
    follow the artifact they just wrote without waiting for a CLI rebuild. The
    rebuild reuses exactly the informational setting and OCR backend pair the
    persisted queue was built with, and a run that cannot be re-derived at all
    reports why instead of losing the decision that was already persisted.
    """

    path = review_queue_path(root)
    primary, secondary = _queue_ocr_backends(previous)
    try:
        queue = build_review_queue(
            root,
            include_informational=previous.include_informational,
            primary_ocr_backend=primary,
            secondary_ocr_backend=secondary,
        )
        write_review_queue(path, queue)
        digest = sha256_file(path)
    except (
        ReviewQueueError,
        OSError,
        UnicodeError,
        ValueError,
        ValidationError,
    ) as error:
        return {
            "rebuilt": False,
            "path": _relative(root, path),
            "sha256": _artifact_descriptor(root, path)["sha256"],
            "status": previous.status.value,
            "counts": previous.counts.model_dump(mode="json"),
            "error": f"review queue could not be rebuilt: {error}",
        }
    return {
        "rebuilt": True,
        "path": _relative(root, path),
        "sha256": digest,
        "status": queue.status.value,
        "counts": queue.counts.model_dump(mode="json"),
        "error": None,
    }


def _persist[Model: BaseModel](
    root: Path,
    path: Path,
    expected_sha256: str | None,
    artifact: Model,
    *,
    validate: Callable[[Model], None],
    read_back: Callable[[Path], Model] | None = None,
    derive: Callable[[], dict[str, object]] | None = None,
) -> dict[str, object]:
    """Write one canonical decision under the caller's mutation boundary.

    ``derive`` re-derives artifacts that follow from the decision before the
    shared run lock is released, so the projection always describes the decision
    that was persisted last.
    """

    current = _current_digest(root, path)
    if current != expected_sha256:
        raise ReviewEditorConflict(current)
    validate(artifact)
    atomic_write_json(path, artifact)
    try:
        persisted = (
            _read_bounded_model(path, type(artifact))
            if read_back is None
            else read_back(path)
        )
        validate(persisted)
        digest = sha256_file(path)
    except (OSError, UnicodeError, ValueError, ValidationError) as error:
        raise ReviewEditorError(
            "canonical decision could not be read back after persistence"
        ) from error
    derived = None if derive is None else derive()
    result: dict[str, object] = {
        "artifact": persisted.model_dump(mode="json"),
        "artifact_sha256": digest,
        "path": _relative(root, path),
    }
    if derived is not None:
        result["queue"] = derived
    return result


def put_translation_revision(
    run_dir: str | Path,
    page_index: int,
    envelope: Mapping[str, object],
) -> dict[str, object]:
    """Persist one complete, request-bound page revision optimistically.

    The write is a human decision, so it must name its reviewer and keep the
    reviewer model provenance a persisted revision already recorded.
    """

    root = _run_root(run_dir)
    expected, artifact = _parse_envelope(envelope, TranslationRevisionFile)
    with _editor_mutation(root, operation="review-editor:translation-revision"):
        queue, _, _ = _load_queue(root)
        _require_page(queue, page_index)
        path = _fixed_destination(
            root, f"full-book/review/p{page_index + 1:04d}.revisions.json"
        )
        try:
            prior = (
                _read_bounded_model(path, TranslationRevisionFile)
                if _confined_existing_file(root, path) is not None
                else None
            )
        except (OSError, UnicodeError, ValueError, ValidationError) as error:
            raise ReviewEditorValidationError(
                "canonical translation revision is malformed"
            ) from error
        return _persist(
            root,
            path,
            expected,
            artifact,
            validate=lambda value: _validate_translation_revision(
                root, queue, page_index, value, prior=prior, human=True
            ),
        )


def put_book_decision(
    run_dir: str | Path, envelope: Mapping[str, object]
) -> dict[str, object]:
    """Persist the complete document-scoped book decision optimistically."""

    root = _run_root(run_dir)
    expected, artifact = _parse_envelope(envelope, BookDecisionFile)
    with _editor_mutation(root, operation="review-editor:book-decision"):
        queue, _, _ = _load_queue(root)
        path = _fixed_destination(root, _BOOK_DECISION_RELATIVE_PATH)
        return _persist(
            root,
            path,
            expected,
            artifact,
            validate=lambda value: _validate_book_decision(root, queue, value),
        )


def put_glossary(
    run_dir: str | Path, envelope: Mapping[str, object]
) -> dict[str, object]:
    """Persist the complete accepted glossary optimistically.

    Every applicability override must have a Japanese source occurrence in its
    canonical OCR region, and every entry this write changes must cite evidence
    that region really contains, so a saved glossary can never break the
    translation binding that consumes it.
    """

    root = _run_root(run_dir)
    expected, artifact = _parse_envelope(envelope, GlossaryArtifact)
    with _editor_mutation(root, operation="review-editor:glossary"):
        queue, _, _ = _load_queue(root)
        path = _fixed_destination(root, _GLOSSARY_RELATIVE_PATH)
        prior = _read_existing_glossary(root, queue)
        return _persist(
            root,
            path,
            expected,
            artifact,
            validate=lambda value: _validate_glossary(
                root, queue, value, prior=prior, human=True
            ),
        )


def put_review_decisions(
    run_dir: str | Path, envelope: Mapping[str, object]
) -> dict[str, object]:
    """Persist complete exact finding decisions with current evidence binding.

    The derived queue is rebuilt and atomically republished under the same
    mutation boundary, so the counts a reviewer sees next already reflect
    exactly the findings this decision closed.
    """

    if ReviewDecisionFile is None or read_review_decisions is None:
        raise ReviewEditorValidationError("exact review decisions are unavailable")
    root = _run_root(run_dir)
    expected, artifact = _parse_envelope(envelope, ReviewDecisionFile)
    with _editor_mutation(root, operation="review-editor:review-decisions"):
        queue, _, _ = _load_queue(root)
        path = _fixed_destination(root, REVIEW_DECISIONS_RELATIVE_PATH)
        prior = _read_existing_review_decisions(root, queue)
        return _persist(
            root,
            path,
            expected,
            artifact,
            validate=lambda value: _validate_review_decisions(
                root, queue, value, prior=prior
            ),
            read_back=read_review_decisions,
            derive=lambda: _rebuild_review_queue(root, queue),
        )
