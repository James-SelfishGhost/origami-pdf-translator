"""The one whole-book execution path shared by the CLI and the local web app.

Everything a whole-book invocation needs is read from the persisted, strict
:class:`~origami_pdf.run_request.RunRequest` and from the content-addressed run
directory itself. Nothing here reads a command-line parser, an HTTP request, or
browser state, so the CLI and the local server produce byte-identical stage
identities, artifacts, and provenance from the same request.

Three rules shape this module:

* **Persisted artifacts are authoritative.** The submitted request is written to
  ``full-book/run.request.json`` before any stage is dispatched, and every
  reported number is derived from a persisted ledger, manifest, or audit rather
  than from anything this process happens to remember.
* **An absent prerequisite is not a page failure.** A run whose reviewed
  glossary or API credential is missing still executes every local stage it can
  honestly execute, leaves the network stages `pending` in the ledger, and
  reports one actionable blocked state. Nothing is fabricated to make a network
  stage runnable.
* **Finalization is a saved service boundary.** Whole-book and requested-page
  scopes have separate strict entry points. Each rebuilds the canonical queue,
  verifies ledger and dependency evidence, and commits a typed result only
  after the exact final artifacts are on disk. Acceptance remains a later,
  separate transaction.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from .book_repair import RepairDispatchAdapter, RepairDispatchError
from .book_repair_coordinator import (
    RepairLayoutPacketBuilder,
    RepairVisionHandler,
    coordinate_book_repair,
    coordinator_record_for_session,
    write_repair_coordinator_record,
)
from .book_workflow import (
    BOOK_REVIEW_MANIFEST_NAME,
    BOOK_TRANSLATION_MANIFEST_NAME,
    BookBatchManifest,
    BookStageWorker,
    book_page_paths,
    book_review_dir,
    book_translation_dir,
    build_full_book_spec,
)
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
    Cancellation,
    FullBookLedger,
    FullBookRunReport,
    FullBookRunSpec,
    PageRole,
    StageEntry,
    StageState,
    _build_report,
    read_ledger,
    run_full_book,
)
from .manifest import (
    DocumentManifest,
    NonEmptyString,
    RenderManifest,
    Sha256,
    StrictModel,
    atomic_write_json,
)
from .mutation_lock import run_mutation_lock
from .progress import PROGRESS_ARTIFACT_NAME, RunProgressState
from .rendering import (
    BOOK_ARTIFACT_NAME,
    BOOK_PAGE_EVIDENCE_NAME,
    BOOK_REPORT_NAME,
    BOOK_ROOT_DIR,
    AuditStatus,
    BookAuditArtifact,
    BookDecisionFile,
    BookError,
    SubsetScope,
    book_page_dir,
    build_review_draft,
    build_subset_proof_artifact,
    build_subset_scope,
    finalize_book,
    finalize_subset,
    read_book_audit_artifact,
    read_book_decision_file,
    read_book_page_evidence,
    read_subset_manifest,
    read_subset_report,
    subset_artifact_paths,
    subset_dependencies_from_ledger,
    subset_scope_id,
)
from .rendering.review_draft import (
    REVIEW_DRAFT_MANIFEST_NAME,
    REVIEW_DRAFT_PDF_NAME,
    REVIEW_DRAFT_ROOT_DIR,
    ReviewDraftError,
    ReviewDraftManifest,
)
from .review_queue import (
    REVIEW_QUEUE_RELATIVE_PATH,
    ReviewCategory,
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
from .run_request import (
    RUN_REQUEST_ARTIFACT_NAME,
    RunRequest,
    RunRequestError,
    read_run_request,
    run_request_path,
    write_run_request,
)
from .translation import GlossaryArtifact, read_glossary

SOURCE_PDF_NAME = "source.pdf"
DOCUMENT_MANIFEST_NAME = "manifest.json"

#: The stages a run can execute from local bytes alone. Everything after these
#: needs the reviewed glossary and a live API credential.
LOCAL_STAGES: tuple[BookStage, ...] = (BookStage.RENDER, BookStage.OCR)

#: The environment variable that carries the only supported API credential. It
#: is probed for presence and is never read into a request, artifact, or log.
API_CREDENTIAL_ENV_VAR = "OPENROUTER_API_KEY"

_BLOCKING_REVIEW_PRIORITIES = (ReviewPriority.P0, ReviewPriority.P1)
_CONSUMED_PREREQUISITE_BLOCKING_CATEGORIES = frozenset(
    {
        ReviewCategory.MISSING_ARTIFACT,
        ReviewCategory.ARTIFACT_INTEGRITY,
        ReviewCategory.ARTIFACT_IDENTITY,
        ReviewCategory.REGION_COVERAGE,
    }
)
_MAX_BOOK_BATCH_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_DOCUMENT_MANIFEST_BYTES = 64 * 1024 * 1024
_MAX_FINALIZATION_RESULT_BYTES = 16 * 1024 * 1024

BOOK_FINALIZATION_MANIFEST_NAME = "book.manifest.json"
FINALIZATION_RESULT_NAME = "finalization.result.json"
FINALIZATION_FAILURE_NAME = "finalization.failed.json"

FinalizationScopeKind = Literal["whole_book", "subset"]
FinalizationStatus = Literal["pass", "blocked", "failed"]

ReadinessState = Literal[
    "ready", "blocked_glossary", "blocked_credentials", "blocked_route"
]


class BookServiceError(RuntimeError):
    """Raised when a whole-book run cannot be bound to its own run directory."""


class FinalizationArtifact(StrictModel):
    """One run-confined artifact and the exact bytes the service observed."""

    artifact: NonEmptyString
    sha256: Sha256

    @field_validator("artifact")
    @classmethod
    def artifact_is_relative(cls, value: str) -> str:
        relative = PurePosixPath(value)
        if relative.is_absolute() or any(
            part in ("", ".", "..") for part in relative.parts
        ):
            raise ValueError(
                "finalization artifacts must be normalized run-relative paths"
            )
        return relative.as_posix()


class ResidueWaiverEligibility(StrictModel):
    """Exact existing residue evidence that could form PacketResidueWaivers.

    This is classification only.  The finalization service never creates or
    applies a waiver.
    """

    page_index: Annotated[int, Field(ge=0)]
    region_ids: Annotated[tuple[NonEmptyString, ...], Field(min_length=1)]
    evidence: FinalizationArtifact

    @model_validator(mode="after")
    def regions_are_exact(self) -> ResidueWaiverEligibility:
        if list(self.region_ids) != sorted(set(self.region_ids)):
            raise ValueError("eligible residue region_ids must be unique and sorted")
        return self


class BookFinalizationManifest(StrictModel):
    """Whole-book equivalent of the strict subset output manifest."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    request_sha256: Sha256
    input_sha256: Sha256
    finalizer_config_sha256: Sha256
    status: AuditStatus
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=1)
    ]
    translated_pdf: FinalizationArtifact | None = None
    source_reference_pdf: FinalizationArtifact | None = None
    audit: FinalizationArtifact
    report: FinalizationArtifact

    @model_validator(mode="after")
    def passing_manifest_has_both_pdfs(self) -> BookFinalizationManifest:
        if self.status is AuditStatus.PASS and (
            self.translated_pdf is None or self.source_reference_pdf is None
        ):
            raise ValueError("a passing whole-book manifest requires both PDFs")
        return self


class FinalizationResult(StrictModel):
    """One stable, versioned service disposition committed after its artifacts."""

    schema_version: Literal[1] = 1
    status: FinalizationStatus
    scope: FinalizationScopeKind
    document_id: Sha256
    request_sha256: Sha256
    input_sha256: Sha256
    finalizer_config_sha256: Sha256
    page_indexes: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...], Field(min_length=1)
    ]
    scope_id: Sha256 | None = None
    ledger: FinalizationArtifact | None = None
    queue: FinalizationArtifact | None = None
    pdf: FinalizationArtifact | None = None
    source_reference_pdf: FinalizationArtifact | None = None
    manifest: FinalizationArtifact | None = None
    audit: FinalizationArtifact | None = None
    report: FinalizationArtifact | None = None
    stage_blockers: tuple[NonEmptyString, ...] = ()
    blocking_findings: tuple[ReviewQueueItem, ...] = ()
    blocking_checks: tuple[NonEmptyString, ...] = ()
    residue_eligible: tuple[ResidueWaiverEligibility, ...] = ()
    residue_eligible_only: bool = False
    error_type: NonEmptyString | None = None
    error: NonEmptyString | None = None

    @model_validator(mode="after")
    def disposition_is_unambiguous(self) -> FinalizationResult:
        if self.scope == "whole_book" and self.scope_id is not None:
            raise ValueError("whole-book finalization has no subset scope_id")
        if self.scope == "subset" and self.status == "pass" and self.scope_id is None:
            raise ValueError("a passing subset result requires its exact scope_id")
        if (self.error_type is None) != (self.error is None):
            raise ValueError("finalization error type and detail must be paired")
        outputs = (self.pdf, self.manifest, self.audit, self.report)
        has_blocker = bool(
            self.stage_blockers or self.blocking_findings or self.blocking_checks
        )
        if self.status == "pass":
            if any(output is None for output in outputs):
                raise ValueError(
                    "a passing finalization requires PDF, manifest, audit, and report"
                )
            if has_blocker or self.error is not None or self.residue_eligible:
                raise ValueError("a passing finalization cannot carry blockers")
        elif self.status == "blocked":
            if not has_blocker or self.error is not None:
                raise ValueError(
                    "a blocked finalization requires blockers and no service error"
                )
        else:
            if self.error is None:
                raise ValueError("a failed finalization requires a service error")
            if (
                has_blocker
                or self.residue_eligible
                or self.residue_eligible_only
                or any(output is not None for output in outputs)
            ):
                raise ValueError(
                    "a service failure cannot look like a review or passing output"
                )
        if self.residue_eligible_only and (
            self.status != "blocked" or not self.residue_eligible
        ):
            raise ValueError(
                "residue_eligible_only requires an eligible blocked result"
            )
        return self


# --------------------------------------------------------------------------- #
# Run binding
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class RunBinding:
    """Every persisted input one whole-book invocation reads from its run."""

    run_dir: Path
    source_pdf: Path
    document: DocumentManifest
    decision: BookDecisionFile
    decision_path: Path
    glossary: GlossaryArtifact | None
    glossary_path: Path
    #: Why the accepted glossary is unbound, or None while one is bound.
    glossary_detail: str | None


@dataclass(frozen=True, slots=True)
class RunReadiness:
    """Whether a run may dispatch its network stages, and what it may run now."""

    state: ReadinessState
    message: str | None
    #: The leading prefix of the configured stages this invocation may dispatch.
    dispatch_stages: tuple[BookStage, ...]
    #: Configured stages deliberately left pending in the ledger.
    pending_stages: tuple[BookStage, ...]
    glossary: GlossaryArtifact | None
    decision: BookDecisionFile
    #: One actionable next step, or None when the run is ready.
    remedy: str | None

    @property
    def blocked(self) -> bool:
        return self.state != "ready"


@dataclass(frozen=True, slots=True)
class ReviewDraftAvailability:
    """Whether a warning-labeled whole-book review draft may be offered."""

    available: bool
    scope: Literal["full_book", "page_subset"]
    reason: str | None
    #: Zero-based source pages with no canonical, hash-verified source render.
    missing_source_render_pages: tuple[int, ...]
    #: Run-relative page proof PDFs that already exist for the requested pages.
    page_proofs: tuple[str, ...]
    #: The already-built review draft, when one is on disk.
    existing_draft_pdf: str | None


def resolve_run_dir(run_dir: str | Path) -> Path:
    """Return one existing, content-addressed run root."""

    root = Path(run_dir).expanduser()
    try:
        resolved = root.resolve(strict=True)
    except OSError as error:
        raise BookServiceError(f"run directory is unavailable: {root}") from error
    if not resolved.is_dir():
        raise BookServiceError(f"run directory is not a directory: {resolved}")
    return resolved


def _confined(run_dir: Path, relative: str, *, label: str) -> Path:
    """Resolve one run-relative artifact path without leaving the run."""

    candidate = PurePosixPath(relative)
    if candidate.is_absolute() or any(
        part in ("", ".", "..") for part in candidate.parts
    ):
        raise BookServiceError(f"{label} must be a normalized run-relative path")
    resolved = run_dir.joinpath(*candidate.parts)
    if not resolved.resolve().is_relative_to(run_dir):
        raise BookServiceError(f"{label} resolves outside the run directory")
    return resolved


def _read_document_manifest(path: Path) -> DocumentManifest:
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_DOCUMENT_MANIFEST_BYTES + 1)
    except OSError as error:
        raise BookServiceError(
            f"the run has no document manifest; run preflight first: {path}"
        ) from error
    if len(payload) > _MAX_DOCUMENT_MANIFEST_BYTES:
        raise BookServiceError(f"document manifest exceeds its input limit: {path}")
    return DocumentManifest.model_validate_json(payload)


def resolve_run_binding(run_dir: str | Path, request: RunRequest) -> RunBinding:
    """Bind one request to the exact persisted inputs of its own run.

    The immutable source snapshot, the document manifest, and the reviewed book
    decision must all describe the same document as the request. A missing or
    unsettled accepted glossary is reported rather than raised: it is a
    prerequisite the run can still make progress towards.
    """

    root = resolve_run_dir(run_dir)
    source_pdf = root / SOURCE_PDF_NAME
    if not source_pdf.is_file():
        raise BookServiceError(f"the run has no immutable source PDF: {source_pdf}")
    document_id = sha256_file(source_pdf)
    if document_id != root.name:
        raise BookServiceError(
            "the immutable source PDF no longer hashes to its run directory name"
        )

    document = _read_document_manifest(root / DOCUMENT_MANIFEST_NAME)
    if document.document_id != document_id or document.source_sha256 != document_id:
        raise BookServiceError("the document manifest belongs to another document")
    try:
        request.validate_against_source(
            document_id=document_id,
            source_sha256=document_id,
            page_count=document.page_count,
        )
    except RunRequestError as error:
        raise BookServiceError(str(error)) from error

    decision_path = _confined(
        root, request.decision_relative_path, label="the book decision"
    )
    if not decision_path.is_file():
        raise BookServiceError(
            f"the run has no book decision at {request.decision_relative_path}; "
            "create one with init-book-decision"
        )
    decision = read_book_decision_file(decision_path)
    if decision.document_id != document_id:
        raise BookServiceError(
            f"the book decision belongs to another document: {decision.document_id}"
        )
    if tuple(decision.page_indexes) != tuple(range(document.page_count)):
        raise BookServiceError(
            "the book decision must declare exactly source pages 1 through "
            f"{document.page_count}; create one with init-book-decision"
        )

    glossary_path = _confined(
        root, request.glossary_relative_path, label="the accepted glossary"
    )
    glossary, glossary_detail = _bind_glossary(glossary_path, document_id=document_id)
    return RunBinding(
        run_dir=root,
        source_pdf=source_pdf,
        document=document,
        decision=decision,
        decision_path=decision_path,
        glossary=glossary,
        glossary_path=glossary_path,
        glossary_detail=glossary_detail,
    )


def _bind_glossary(
    path: Path, *, document_id: str
) -> tuple[GlossaryArtifact | None, str | None]:
    """Bind this run's own accepted glossary, or report why it is unusable.

    A glossary belonging to another document is a hard configuration error: no
    run may borrow another book's reviewed terminology. An absent or unsettled
    glossary is an unmet prerequisite, so it is reported instead.
    """

    if not path.is_file():
        return None, "no accepted glossary has been reviewed for this run yet"
    glossary = read_glossary(path)
    if glossary.document_id != document_id:
        raise BookServiceError(
            f"the accepted glossary belongs to another document: {glossary.document_id}"
        )
    if not glossary.accepted_entries:
        return None, "the accepted glossary contains no accepted entry yet"
    return glossary, None


# --------------------------------------------------------------------------- #
# Planning
# --------------------------------------------------------------------------- #


def build_run_spec(request: RunRequest, binding: RunBinding) -> FullBookRunSpec:
    """Bind one request and its run inputs to an exact, resumable run spec.

    The proof identity stays decision-free. Reviewed layout revisions and
    residue waivers reach the render itself through the worker's decision,
    exactly as the production path already binds them; folding them into the
    stage digest here would invalidate every proof an accepted run already owns.
    The proof and finalizer configurations do enter it, so changing a
    typesetting control or an audit tolerance invalidates exactly the page
    proofs that were rendered and audited under the previous values.
    """

    return build_full_book_spec(
        request.workflow,
        document_id=binding.document.document_id,
        page_count=binding.document.page_count,
        glossary=binding.glossary,
        execute_pages=request.execute_pages,
        deliverable_pages=(
            tuple(range(binding.document.page_count))
            if request.requested_pages is None
            else request.requested_pages
        ),
        prerequisite_pages=request.prerequisite_pages,
        proof=request.proof,
        finalizer=request.finalizer,
    )


def build_stage_worker(
    request: RunRequest,
    binding: RunBinding,
    spec: FullBookRunSpec,
    *,
    cancellation: Cancellation | None = None,
) -> BookStageWorker:
    """Build the one production stage worker this request configures.

    Every user-facing proof and audit control the request carries is handed to
    the production adapters here, so no persisted setting can be recorded as
    configuration that the render or its audit never received.
    """

    return BookStageWorker(
        request.workflow,
        spec=spec,
        run_root=binding.run_dir,
        source_pdf=binding.source_pdf,
        glossary=binding.glossary,
        decision=binding.decision,
        typeset_config=request.proof.typeset_config(),
        cleanup_config=request.proof.cleanup_config(),
        audit_tolerances=request.finalizer.audit_tolerances(),
        cancellation=cancellation,
    )


def _readiness(
    request: RunRequest, binding: RunBinding, spec: FullBookRunSpec
) -> RunReadiness:
    local = tuple(stage for stage in spec.stages if stage in LOCAL_STAGES)
    pending = tuple(stage for stage in spec.stages if stage not in LOCAL_STAGES)
    if binding.glossary is None:
        return RunReadiness(
            state="blocked_glossary",
            message=(
                "translation is blocked: "
                f"{binding.glossary_detail or 'the accepted glossary is unusable'}"
            ),
            dispatch_stages=local,
            pending_stages=pending,
            glossary=None,
            decision=binding.decision,
            remedy=(
                "Review the terminology pages and accept a glossary at "
                f"{request.glossary_relative_path}, then resume this run."
            ),
        )
    unavailable = request.unavailable_routes()
    if pending and unavailable:
        described = ", ".join(f"{stage} via {model}" for stage, model in unavailable)
        return RunReadiness(
            state="blocked_route",
            message=(
                "network stages are blocked: the selected model route is recorded "
                "as "
                f"unavailable for this privacy mode: {described}"
            ),
            dispatch_stages=local,
            pending_stages=pending,
            glossary=binding.glossary,
            decision=binding.decision,
            remedy=(
                "Choose another model or privacy mode in the run request, then "
                "resume this run."
            ),
        )
    if pending and not _api_credential_available():
        return RunReadiness(
            state="blocked_credentials",
            message=(
                "translation is blocked: no API credential is available in "
                f"{API_CREDENTIAL_ENV_VAR}"
            ),
            dispatch_stages=local,
            pending_stages=pending,
            glossary=binding.glossary,
            decision=binding.decision,
            remedy=(
                f"Export {API_CREDENTIAL_ENV_VAR} in the server environment, then "
                "resume this run. Resuming repeats this probe and reuses every "
                "settled stage."
            ),
        )
    return RunReadiness(
        state="ready",
        message=None,
        dispatch_stages=spec.stages,
        pending_stages=(),
        glossary=binding.glossary,
        decision=binding.decision,
        remedy=None,
    )


def _api_credential_available() -> bool:
    """Report whether a credential exists without reading its value anywhere."""

    return bool((os.environ.get(API_CREDENTIAL_ENV_VAR) or "").strip())


def probe_run_readiness(run_dir: str | Path, request: RunRequest) -> RunReadiness:
    """Report what a run may dispatch right now, without writing anything.

    This is the single pre-dispatch probe. A blocked result never invokes the
    worker for a network stage and never turns an absent prerequisite into a
    page failure, so the affected ledger entries stay `pending` and resume.
    """

    binding = resolve_run_binding(run_dir, request)
    return _readiness(request, binding, build_run_spec(request, binding))


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #


def execute_book_run(
    run_dir: Path,
    request: RunRequest,
    *,
    cancellation: Cancellation | None = None,
    repair_adapter: RepairDispatchAdapter | None = None,
    repair_layout_packet_builder: RepairLayoutPacketBuilder | None = None,
    repair_vision_handler: RepairVisionHandler | None = None,
    phase_observer: Callable[[Literal["repairing"]], None] | None = None,
) -> dict[str, Any]:
    """Execute initial stages, optional bounded repair, and strict finalization.

    The historical no-repair path deliberately retains its single mutation lock
    and exact implementation.  Enabled repair uses phase-scoped locks because
    the strict one-page rerun and repair-session APIs own the same non-reentrant
    canonical mutation boundary for each atomic transition.
    """

    root = resolve_run_dir(run_dir)
    repair = request.workflow.repair
    if repair is None or not repair.enabled:
        with run_mutation_lock(root, operation="run-book"):
            return _execute(root, request, cancellation=cancellation)
    return _execute_with_repair(
        root,
        request,
        cancellation=cancellation,
        repair_adapter=repair_adapter,
        repair_layout_packet_builder=repair_layout_packet_builder,
        repair_vision_handler=repair_vision_handler,
        phase_observer=phase_observer,
    )


def _execute_with_repair(
    root: Path,
    request: RunRequest,
    *,
    cancellation: Cancellation | None,
    repair_adapter: RepairDispatchAdapter | None,
    repair_layout_packet_builder: RepairLayoutPacketBuilder | None,
    repair_vision_handler: RepairVisionHandler | None,
    phase_observer: Callable[[Literal["repairing"]], None] | None,
) -> dict[str, Any]:
    """Run the enabled-repair path without nesting the mutation lock."""

    with run_mutation_lock(root, operation="run-book-initial"):
        binding = resolve_run_binding(root, request)
        spec = build_run_spec(request, binding)
        readiness = _readiness(request, binding, spec)
        if request.request_sha256() == request.latest_request_sha256():
            write_run_request(run_request_path(root), request)
        worker = build_stage_worker(request, binding, spec, cancellation=cancellation)
        report = run_full_book(
            spec,
            root,
            worker=worker,
            cancellation=cancellation,
            stages=(
                None
                if readiness.state == "ready" or _ledger_has_settled_scope(root, spec)
                else readiness.dispatch_stages
            ),
        )
        settled = report.status is not RunProgressState.INCOMPLETE
        queue = (
            _rebuild_canonical_queue(root, request)
            if settled or not readiness.blocked
            else None
        )

    queue_path = review_queue_path(root)
    if not settled or queue is None:
        summary = book_run_summary(
            run_dir=root,
            request=request,
            spec=spec,
            report=report,
            readiness=readiness,
            queue=queue,
            queue_path=queue_path,
        )
        summary["review_draft"] = _availability_payload(
            review_draft_availability(root, request, binding=binding)
        )
        summary["repair"] = None
        summary["finalization_result"] = None
        if readiness.blocked:
            summary["blockers"] = [readiness.message or f"run is {readiness.state}"]
        else:
            summary["blockers"] = finalization_blockers(report, queue)
        return summary

    if phase_observer is not None:
        phase_observer("repairing")
    report_sha = sha256_file(root / REPORT_ARTIFACT_NAME)
    try:
        repair_result = coordinate_book_repair(
            root,
            request,
            spec,
            queue,
            report_sha256=report_sha,
            cancellation=cancellation,
            dispatch_adapter=repair_adapter,
            layout_packet_builder=repair_layout_packet_builder,
            vision_handler=repair_vision_handler,
        )
    except RepairDispatchError:
        if not readiness.blocked:
            raise
        summary = book_run_summary(
            run_dir=root,
            request=request,
            spec=spec,
            report=report,
            readiness=readiness,
            queue=queue,
            queue_path=queue_path,
        )
        summary["review_draft"] = _availability_payload(
            review_draft_availability(root, request, binding=binding)
        )
        summary["repair"] = {
            "configured": True,
            "state": "running",
            "blocked": readiness.state,
        }
        summary["finalization_result"] = None
        summary["blockers"] = [readiness.message or f"run is {readiness.state}"]
        return summary

    if not repair_result.stopped:
        # Page reruns update the authoritative ledger.  Refresh the official
        # report from that ledger before the strict finalizer and job cutoff
        # consume it; the repair coordinator separately retains the initial
        # report digest and repair totals.
        with run_mutation_lock(root, operation="run-book-report-refresh"):
            repaired_ledger = read_ledger(root / LEDGER_ARTIFACT_NAME)
            report = _build_report(
                repaired_ledger,
                reused_stages=report.reused_stages,
                executed_attempts=report.executed_attempts,
                dispatched_stages=report.dispatched_stages,
                cancelled=False,
            )
            atomic_write_json(root / REPORT_ARTIFACT_NAME, report)

    finalization: FinalizationResult | None = None
    if not repair_result.stopped:
        finalizing = coordinator_record_for_session(
            root=root,
            request=request,
            report_sha256=report_sha,
            phase="finalizing",
            session=repair_result.session,
            queue_sha256=repair_result.queue_sha256,
        )
        write_repair_coordinator_record(root, finalizing)
        with run_mutation_lock(root, operation="run-book-finalization-reconcile"):
            try:
                prepared = _prepare_finalization(
                    root,
                    request,
                    scope=("whole_book" if request.is_whole_book else "subset"),
                )
                finalization = _reusable_result(
                    prepared.result_path, prepared
                ) or _read_matching_result(prepared.failure_path, prepared.input_sha256)
            except (BookServiceError, OSError, ValueError):
                finalization = None
        if finalization is None:
            finalization = (
                finalize_whole_book_run(root, request)
                if request.is_whole_book
                else finalize_subset_run(root, request)
            )
        detail = (
            finalization.error
            if finalization.status == "failed"
            else (
                "; ".join(finalization.stage_blockers)
                if finalization.stage_blockers
                else None
            )
        )
        finalized_record = finalizing.model_copy(
            update={
                "phase": "finalized",
                "queue_sha256": (
                    finalization.queue.sha256
                    if finalization.queue is not None
                    else repair_result.queue_sha256
                ),
                "finalization_status": finalization.status,
                "finalization_input_sha256": finalization.input_sha256,
                "finalization_detail": detail,
            }
        )
        write_repair_coordinator_record(root, finalized_record)

    projection_readiness = (
        readiness
        if finalization is None
        else RunReadiness(
            state="ready",
            message=None,
            dispatch_stages=spec.stages,
            pending_stages=(),
            glossary=binding.glossary,
            decision=binding.decision,
            remedy=None,
        )
    )
    queue = repair_result.queue
    summary = book_run_summary(
        run_dir=root,
        request=request,
        spec=spec,
        report=report,
        readiness=projection_readiness,
        queue=queue,
        queue_path=queue_path,
    )
    summary["review_draft"] = _availability_payload(
        review_draft_availability(root, request, binding=binding)
    )
    summary["repair"] = repair_result.summary()
    summary["finalization_result"] = (
        None if finalization is None else finalization.model_dump(mode="json")
    )
    if repair_result.stopped:
        summary["blockers"] = [
            "repair stopped after the last submitted work settled and persisted"
        ]
        return summary
    assert finalization is not None
    if finalization.status == "failed":
        summary["finalization_error"] = {
            "type": finalization.error_type,
            "detail": finalization.error,
        }
        return summary
    if finalization.status == "blocked":
        summary["blockers"] = [
            *finalization.stage_blockers,
            *(item.rationale for item in finalization.blocking_findings),
            *(
                f"final audit check {name} did not pass"
                for name in finalization.blocking_checks
            ),
        ]
        if finalization.audit is not None:
            audit_path = root / PurePosixPath(finalization.audit.artifact)
            audit = read_book_audit_artifact(audit_path)
            summary["final"] = book_final_summary(audit, audit_path)
        return summary
    assert finalization.audit is not None
    audit_path = root / PurePosixPath(finalization.audit.artifact)
    audit = read_book_audit_artifact(audit_path)
    summary["finalized"] = True
    summary["final"] = book_final_summary(audit, audit_path)
    return summary


def _ledger_has_settled_scope(root: Path, spec: FullBookRunSpec) -> bool:
    ledger_path = root / LEDGER_ARTIFACT_NAME
    if not ledger_path.is_file():
        return False
    ledger = read_ledger(ledger_path)
    if ledger.spec != spec:
        return False
    pages = {page.page_index: page for page in ledger.pages}
    for requirement in spec.page_requirements:
        page = pages.get(requirement.page_index)
        if page is None:
            return False
        if (
            _stage_entry(page.stages, requirement.terminal_stage).state
            is not StageState.COMPLETE
        ):
            return False
    return True


def _execute(
    root: Path, request: RunRequest, *, cancellation: Cancellation | None
) -> dict[str, Any]:
    binding = resolve_run_binding(root, request)
    spec = build_run_spec(request, binding)
    readiness = _readiness(request, binding, spec)

    # A persisted v1 request may be resuming a coordinator job pinned to its v1
    # identity. Keep that byte-level request in place until an explicit Save
    # transition atomically writes v2 and a v2-pinned ready job.
    if request.request_sha256() == request.latest_request_sha256():
        write_run_request(run_request_path(root), request)

    worker = build_stage_worker(request, binding, spec, cancellation=cancellation)
    report = run_full_book(
        spec,
        root,
        worker=worker,
        cancellation=cancellation,
        stages=(
            None
            if readiness.state == "ready" or _ledger_has_settled_scope(root, spec)
            else readiness.dispatch_stages
        ),
    )

    queue: ReviewQueue | None = None
    queue_path = review_queue_path(root)
    finalization: FinalizationResult | None = None
    settled = report.status is not RunProgressState.INCOMPLETE
    if settled:
        # Credentials and route observations gate new provider dispatch, not
        # local finalization of an already-settled, identity-checked ledger.
        finalization = _finalize_run(
            root,
            request,
            scope="whole_book" if request.is_whole_book else "subset",
        )
        if queue_path.is_file():
            try:
                queue = read_review_queue(queue_path)
            except (OSError, ValueError):
                queue = None
    elif not readiness.blocked:
        # A cooperative cutoff is not settled enough to invoke either strict
        # finalizer, but its diagnostic queue remains useful.
        queue = _rebuild_canonical_queue(root, request)

    projection_readiness = (
        readiness
        if finalization is None
        else RunReadiness(
            state="ready",
            message=None,
            dispatch_stages=spec.stages,
            pending_stages=(),
            glossary=binding.glossary,
            decision=binding.decision,
            remedy=None,
        )
    )

    summary = book_run_summary(
        run_dir=root,
        request=request,
        spec=spec,
        report=report,
        readiness=projection_readiness,
        queue=queue,
        queue_path=queue_path,
    )
    summary["review_draft"] = _availability_payload(
        review_draft_availability(root, request, binding=binding)
    )
    summary["finalization_result"] = (
        None if finalization is None else finalization.model_dump(mode="json")
    )

    if readiness.blocked and finalization is None:
        summary["blockers"] = [readiness.message or f"run is {readiness.state}"]
        return summary
    if finalization is None:
        summary["blockers"] = finalization_blockers(report, queue)
        return summary
    if finalization.status == "failed":
        summary["finalization_error"] = {
            "type": finalization.error_type,
            "detail": finalization.error,
        }
        return summary
    if finalization.status == "blocked":
        summary["blockers"] = [
            *finalization.stage_blockers,
            *(item.rationale for item in finalization.blocking_findings),
            *(
                f"final audit check {name} did not pass"
                for name in finalization.blocking_checks
            ),
        ]
        if finalization.audit is not None:
            audit_path = root / PurePosixPath(finalization.audit.artifact)
            audit = read_book_audit_artifact(audit_path)
            summary["final"] = book_final_summary(audit, audit_path)
        return summary

    assert finalization.audit is not None
    audit_path = root / PurePosixPath(finalization.audit.artifact)
    audit = read_book_audit_artifact(audit_path)
    summary["finalized"] = True
    summary["final"] = book_final_summary(audit, audit_path)
    return summary


# --------------------------------------------------------------------------- #
# Finalization gating
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class _StageBlocker:
    page_index: int
    stage: BookStage
    state: StageState
    message: str


@dataclass(frozen=True, slots=True)
class _PreparedFinalization:
    root: Path
    request: RunRequest
    binding: RunBinding
    spec: FullBookRunSpec
    ledger: FullBookLedger
    queue: ReviewQueue
    scope: FinalizationScopeKind
    page_indexes: tuple[int, ...]
    subset_scope: SubsetScope | None
    scope_id: str | None
    input_sha256: str
    result_path: Path
    failure_path: Path
    ledger_artifact: FinalizationArtifact
    queue_artifact: FinalizationArtifact
    stage_blockers: tuple[_StageBlocker, ...]
    blocking_findings: tuple[ReviewQueueItem, ...]
    residue_eligible: tuple[ResidueWaiverEligibility, ...]


@dataclass(frozen=True, slots=True)
class _PassingTransactionBackup:
    """Hard-linked snapshots restored if a new service transaction errors."""

    pairs: tuple[tuple[Path, Path], ...]

    def restore(self) -> None:
        parents: set[Path] = set()
        try:
            for destination, backup in self.pairs:
                os.replace(backup, destination)
                parents.add(destination.parent)
            for parent in parents:
                descriptor = os.open(parent, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        except OSError as error:
            raise BookServiceError(
                "the prior passing finalization transaction could not be restored"
            ) from error
        self.discard()

    def discard(self) -> None:
        for _, backup in self.pairs:
            backup.unlink(missing_ok=True)


def read_book_finalization_manifest(
    path: str | Path,
) -> BookFinalizationManifest:
    """Read one bounded, strict whole-book output manifest."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_FINALIZATION_RESULT_BYTES + 1)
    if len(payload) > _MAX_FINALIZATION_RESULT_BYTES:
        raise BookServiceError(
            "book finalization manifest exceeds its "
            f"{_MAX_FINALIZATION_RESULT_BYTES}-byte input limit: {artifact}"
        )
    return BookFinalizationManifest.model_validate_json(payload)


def read_finalization_result(path: str | Path) -> FinalizationResult:
    """Read one bounded, strict saved finalization service result."""

    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_FINALIZATION_RESULT_BYTES + 1)
    if len(payload) > _MAX_FINALIZATION_RESULT_BYTES:
        raise BookServiceError(
            "finalization result exceeds its "
            f"{_MAX_FINALIZATION_RESULT_BYTES}-byte input limit: {artifact}"
        )
    return FinalizationResult.model_validate_json(payload)


def finalize_whole_book_run(
    run_dir: str | Path, request: RunRequest
) -> FinalizationResult:
    """Finalize only an exact all-source-pages request under the run lock."""

    root = resolve_run_dir(run_dir)
    with run_mutation_lock(root, operation="finalize-whole-book"):
        return _finalize_run(root, request, scope="whole_book")


def finalize_subset_run(run_dir: str | Path, request: RunRequest) -> FinalizationResult:
    """Finalize only the request's exact deliverable subset, never prerequisites."""

    root = resolve_run_dir(run_dir)
    with run_mutation_lock(root, operation="finalize-subset"):
        return _finalize_run(root, request, scope="subset")


def _finalize_run(
    root: Path, request: RunRequest, *, scope: FinalizationScopeKind
) -> FinalizationResult:
    """Run one strict boundary and turn every service error into a saved failure."""

    prepared: _PreparedFinalization | None = None
    try:
        prepared = _prepare_finalization(root, request, scope=scope)
        existing = _reusable_result(prepared.result_path, prepared)
        if existing is not None:
            return existing

        stage_messages = tuple(item.message for item in prepared.stage_blockers)
        if stage_messages or prepared.blocking_findings:
            eligible_pages = {item.page_index for item in prepared.residue_eligible}
            only_residue_findings = bool(prepared.residue_eligible) and all(
                finding.category is ReviewCategory.JAPANESE_RESIDUE
                for finding in prepared.blocking_findings
            )
            only_residue_stages = all(
                blocker.page_index in eligible_pages
                and blocker.stage is BookStage.PROOF
                and blocker.state is StageState.NEEDS_REVIEW
                for blocker in prepared.stage_blockers
            )
            result = _result_from_prepared(
                prepared,
                status="blocked",
                stage_blockers=stage_messages,
                blocking_findings=prepared.blocking_findings,
                residue_eligible=prepared.residue_eligible,
                residue_eligible_only=(only_residue_findings and only_residue_stages),
            )
            backup = _backup_passing_transaction(prepared.result_path, prepared.root)
            try:
                persisted = _persist_result(prepared.result_path, result)
            except Exception:
                if backup is not None:
                    backup.restore()
                raise
            else:
                if backup is not None:
                    backup.discard()
                return persisted

        backup = _backup_passing_transaction(prepared.result_path, prepared.root)
        try:
            audit, audit_path = _invoke_strict_finalizer(prepared)
            result = _result_from_audit(prepared, audit, audit_path)
            persisted = _persist_result(prepared.result_path, result)
        except Exception:
            if backup is not None:
                backup.restore()
            raise
        else:
            if backup is not None:
                backup.discard()
            return persisted
    except Exception as error:  # noqa: BLE001 -- finalization persists every terminal fault
        failed = _failure_result(root, request, scope, error, prepared=prepared)
        failure_path = (
            prepared.failure_path
            if prepared is not None
            else _provisional_result_paths(root, request, scope)[1]
        )
        reusable = _read_matching_result(failure_path, failed.input_sha256)
        if reusable is not None:
            return reusable
        return _persist_result(failure_path, failed)


def _prepare_finalization(
    root: Path, request: RunRequest, *, scope: FinalizationScopeKind
) -> _PreparedFinalization:
    persisted = read_run_request(run_request_path(root))
    if persisted != request:
        raise BookServiceError(
            "the supplied RunRequest does not exactly match full-book/run.request.json"
        )
    binding = resolve_run_binding(root, request)
    spec = build_run_spec(request, binding)
    ledger_path = root / LEDGER_ARTIFACT_NAME
    ledger = read_ledger(ledger_path)
    if ledger.spec != spec:
        raise BookServiceError(
            "the full-book ledger spec does not match the exact persisted RunRequest"
        )

    if scope == "whole_book":
        if not request.is_whole_book:
            raise BookServiceError(
                "whole-book finalization refuses a requested-page subset"
            )
        page_indexes = tuple(range(binding.document.page_count))
        if (
            spec.deliverable_pages != page_indexes
            or spec.prerequisite_pages
            or spec.selected_pages != page_indexes
        ):
            raise BookServiceError(
                "whole-book finalization requires every source page and no "
                "context-only page role"
            )
    else:
        if request.requested_pages is None:
            raise BookServiceError(
                "subset finalization refuses a whole-book RunRequest"
            )
        page_indexes = request.requested_pages
        if (
            spec.deliverable_pages != page_indexes
            or spec.prerequisite_pages != request.prerequisite_pages
        ):
            raise BookServiceError(
                "subset deliverable and prerequisite roles do not match the request"
            )

    stage_blockers = _validate_stage_and_dependency_inputs(root, ledger, page_indexes)
    queue = _rebuild_canonical_queue(root, request)
    if (
        queue.document_id != binding.document.document_id
        or queue.page_count != binding.document.page_count
    ):
        raise BookServiceError("the canonical review queue belongs to another run")
    queue_path = review_queue_path(root)
    ledger_artifact = _artifact(root, ledger_path)
    queue_artifact = _artifact(root, queue_path)
    blocking_findings = _scope_blocking_findings(queue, ledger, page_indexes)
    residue_eligible = _classify_residue_eligibility(
        root,
        tuple(
            item
            for item in blocking_findings
            if item.category is ReviewCategory.JAPANESE_RESIDUE
        ),
    )

    subset_scope: SubsetScope | None = None
    exact_scope_id: str | None = None
    evidence_identity: object = {
        "stage_blockers": [item.message for item in stage_blockers],
        "blocking_findings": [
            item.model_dump(mode="json") for item in blocking_findings
        ],
    }
    if not stage_blockers:
        try:
            proofs = tuple(
                build_subset_proof_artifact(root, page_index)
                for page_index in page_indexes
            )
        except (OSError, ValueError):
            if not blocking_findings:
                raise
        else:
            if scope == "subset":
                dependencies = subset_dependencies_from_ledger(ledger, page_indexes)
                subset_scope = build_subset_scope(
                    document_id=binding.document.document_id,
                    page_indexes=page_indexes,
                    finalizer_config_sha256=request.finalizer.config_sha256(),
                    proofs=proofs,
                    consumed_dependencies=dependencies,
                )
                exact_scope_id = subset_scope_id(subset_scope)
                evidence_identity = subset_scope.model_dump(mode="json")
            else:
                evidence_identity = [proof.model_dump(mode="json") for proof in proofs]

    input_sha256 = _canonical_sha256(
        {
            "service_schema_version": 1,
            "scope": scope,
            "document_id": binding.document.document_id,
            "request_sha256": request.request_sha256(),
            "request_artifact_sha256": sha256_file(run_request_path(root)),
            "document_manifest_sha256": sha256_file(root / DOCUMENT_MANIFEST_NAME),
            "decision_sha256": sha256_file(binding.decision_path),
            "ledger_sha256": ledger_artifact.sha256,
            "queue_sha256": queue_artifact.sha256,
            "finalizer_config_sha256": request.finalizer.config_sha256(),
            "page_indexes": page_indexes,
            "evidence": evidence_identity,
            "residue_eligible": [
                item.model_dump(mode="json") for item in residue_eligible
            ],
        }
    )
    if subset_scope is None and scope == "subset":
        result_path, failure_path = _provisional_result_paths(root, request, scope)
    else:
        result_path, failure_path = _final_result_paths(root, subset_scope=subset_scope)
    return _PreparedFinalization(
        root=root,
        request=request,
        binding=binding,
        spec=spec,
        ledger=ledger,
        queue=queue,
        scope=scope,
        page_indexes=page_indexes,
        subset_scope=subset_scope,
        scope_id=exact_scope_id,
        input_sha256=input_sha256,
        result_path=result_path,
        failure_path=failure_path,
        ledger_artifact=ledger_artifact,
        queue_artifact=queue_artifact,
        stage_blockers=stage_blockers,
        blocking_findings=blocking_findings,
        residue_eligible=residue_eligible,
    )


def _consumed_prerequisite_stages(
    ledger: FullBookLedger, deliverable_pages: tuple[int, ...]
) -> frozenset[tuple[int, BookStage]]:
    """Return only prerequisite producer stages consumed by this deliverable."""

    deliverables = set(deliverable_pages)
    return frozenset(
        (dependency.prerequisite_page_index, dependency.required_stage)
        for page in ledger.pages
        if page.page_index in deliverables
        for entry in page.stages
        for dependency in entry.consumed_dependencies
    )


def _scope_blocking_findings(
    queue: ReviewQueue,
    ledger: FullBookLedger,
    deliverable_pages: tuple[int, ...],
) -> tuple[ReviewQueueItem, ...]:
    """Keep deliverable blockers plus integrity of context actually consumed."""

    deliverables = set(deliverable_pages)
    consumed_prerequisites = _consumed_prerequisite_stages(ledger, deliverable_pages)
    return tuple(
        item
        for item in queue.items
        if item.priority in _BLOCKING_REVIEW_PRIORITIES
        and (
            item.page_index in deliverables
            or (
                item.category in _CONSUMED_PREREQUISITE_BLOCKING_CATEGORIES
                and item.stage is not None
                and (item.page_index, item.stage) in consumed_prerequisites
            )
        )
    )


def _validate_stage_and_dependency_inputs(
    root: Path, ledger: FullBookLedger, deliverable_pages: tuple[int, ...]
) -> tuple[_StageBlocker, ...]:
    by_page = {page.page_index: page for page in ledger.pages}
    blockers: list[_StageBlocker] = []
    scheduled = {
        requirement.page_index: requirement
        for requirement in ledger.spec.page_requirements
    }
    for requirement in scheduled.values():
        page = by_page[requirement.page_index]
        terminal = _stage_entry(page.stages, requirement.terminal_stage)
        if terminal.state is not StageState.COMPLETE:
            role = (
                "deliverable"
                if requirement.role is PageRole.DELIVERABLE
                else "prerequisite"
            )
            blockers.append(
                _StageBlocker(
                    page_index=requirement.page_index,
                    stage=requirement.terminal_stage,
                    state=terminal.state,
                    message=(
                        f"{role} page {requirement.page_index + 1} terminal stage "
                        f"{requirement.terminal_stage.value} is "
                        f"{terminal.state.value}"
                    ),
                )
            )
        required_stages = ledger.spec.required_stages(requirement.page_index)
        for entry in page.stages:
            if entry.stage not in required_stages:
                continue
            if entry.state in (StageState.COMPLETE, StageState.NEEDS_REVIEW):
                _verify_stage_output(root, requirement.page_index, entry)
        if (
            requirement.role is PageRole.DELIVERABLE
            and requirement.page_index not in set(deliverable_pages)
        ):
            raise BookServiceError(
                "the ledger declares an unexpected deliverable page "
                f"{requirement.page_index + 1}"
            )

    for page_index in deliverable_pages:
        requirement = scheduled.get(page_index)
        if requirement is None or requirement.role is not PageRole.DELIVERABLE:
            raise BookServiceError(
                f"source page {page_index + 1} is not a ledger deliverable"
            )
        page = by_page[page_index]
        for stage in ledger.spec.required_stages(page_index):
            expected = ledger.spec.dependencies_for(page_index, stage)
            entry = _stage_entry(page.stages, stage)
            if entry.state is not StageState.COMPLETE:
                continue
            actual = entry.consumed_dependencies
            if len(actual) != len(expected):
                raise BookServiceError(
                    f"page {page_index + 1} stage {stage.value} does not record "
                    "every exact planned prerequisite dependency"
                )
            for requirement_dependency, consumed in zip(expected, actual, strict=True):
                if (
                    consumed.prerequisite_page_index
                    != requirement_dependency.prerequisite_page_index
                    or consumed.required_stage
                    is not requirement_dependency.required_stage
                ):
                    raise BookServiceError(
                        f"page {page_index + 1} stage {stage.value} records the "
                        "wrong prerequisite identity"
                    )
                prerequisite = by_page[consumed.prerequisite_page_index]
                producer = _stage_entry(prerequisite.stages, consumed.required_stage)
                if producer.state is not StageState.COMPLETE:
                    raise BookServiceError(
                        "a consumed prerequisite is not complete: page "
                        f"{consumed.prerequisite_page_index + 1} "
                        f"{consumed.required_stage.value}"
                    )
                producer_path, producer_sha256 = producer.verified_output
                if (
                    consumed.artifact_path != producer_path
                    or consumed.artifact_sha256 != producer_sha256
                ):
                    raise BookServiceError(
                        f"page {page_index + 1} stage {stage.value} consumed "
                        "different prerequisite evidence than the ledger producer"
                    )
                _verify_digest(
                    root,
                    consumed.artifact_path,
                    consumed.artifact_sha256,
                    label=(f"prerequisite artifact for consumer page {page_index + 1}"),
                )
    return tuple(blockers)


def _stage_entry(entries: tuple[StageEntry, ...], stage: BookStage) -> StageEntry:
    for entry in entries:
        if entry.stage is stage:
            return entry
    raise BookServiceError(f"ledger page does not contain stage {stage.value}")


def _verify_stage_output(root: Path, page_index: int, entry: StageEntry) -> None:
    artifact, digest = entry.verified_output
    _verify_digest(
        root,
        artifact,
        digest,
        label=f"page {page_index + 1} {entry.stage.value} output",
    )


def _verify_digest(root: Path, relative: str, digest: str, *, label: str) -> None:
    path = (root / PurePosixPath(relative)).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise BookServiceError(f"{label} is missing or outside the run")
    if sha256_file(path) != digest:
        raise BookServiceError(f"{label} no longer matches its recorded SHA-256")


def _rebuild_canonical_queue(root: Path, request: RunRequest) -> ReviewQueue:
    try:
        rebuilt = build_review_queue(
            root, include_informational=request.include_informational_queue_items
        )
        path = review_queue_path(root)
        if path.is_file():
            existing = read_review_queue(path)
            if _queue_without_time(existing) == _queue_without_time(rebuilt):
                return existing
        write_review_queue(path, rebuilt)
        persisted = read_review_queue(path)
    except (OSError, ValueError, ReviewQueueError) as error:
        raise BookServiceError(
            f"canonical review queue cannot be rebuilt and read: {error}"
        ) from error
    if persisted != rebuilt:
        raise BookServiceError("canonical review queue changed while it was written")
    return persisted


def _queue_without_time(queue: ReviewQueue) -> dict[str, object]:
    return queue.model_dump(mode="json", exclude={"generated_at"})


def _classify_residue_eligibility(
    root: Path, findings: tuple[ReviewQueueItem, ...]
) -> tuple[ResidueWaiverEligibility, ...]:
    eligible: list[ResidueWaiverEligibility] = []
    for page_index in sorted({item.page_index for item in findings}):
        try:
            evidence = read_book_page_evidence(
                book_page_dir(root, page_index) / BOOK_PAGE_EVIDENCE_NAME
            )
            residue = evidence.residue_evidence
            if (
                evidence.page_index != page_index
                or residue is None
                or residue.page_index != page_index
                or not residue.residue_region_ids
            ):
                continue
            residue_path = (root / PurePosixPath(residue.evidence_path)).resolve()
            if (
                not residue_path.is_relative_to(root)
                or not residue_path.is_file()
                or sha256_file(residue_path) != residue.evidence_sha256
            ):
                continue
            eligible.append(
                ResidueWaiverEligibility(
                    page_index=page_index,
                    region_ids=tuple(sorted(set(residue.residue_region_ids))),
                    evidence=_artifact(root, residue_path),
                )
            )
        except (OSError, ValueError):
            continue
    return tuple(eligible)


def _invoke_strict_finalizer(
    prepared: _PreparedFinalization,
) -> tuple[BookAuditArtifact, Path]:
    try:
        if prepared.scope == "whole_book":
            audit_path = prepared.root / BOOK_ROOT_DIR / BOOK_ARTIFACT_NAME
            audit = finalize_book(
                prepared.binding.source_pdf,
                prepared.root,
                decision_json=prepared.binding.decision_path,
            )
        else:
            if prepared.subset_scope is None:
                raise BookServiceError("a settled subset has no exact scope identity")
            paths = subset_artifact_paths(prepared.root, prepared.subset_scope)
            audit_path = paths.audit_json
            audit = finalize_subset(
                prepared.binding.source_pdf,
                prepared.root,
                scope=prepared.subset_scope,
                decision=_subset_decision(prepared),
            )
    except BookError as error:
        return error.artifact, error.artifact_path
    if audit.status is not AuditStatus.PASS:
        raise BookServiceError(
            "strict finalizer returned a non-passing audit without BookError"
        )
    return audit, audit_path


def _subset_decision(prepared: _PreparedFinalization) -> BookDecisionFile:
    selected = set(prepared.page_indexes)
    decision = prepared.binding.decision
    return BookDecisionFile(
        document_id=decision.document_id,
        reviewer=decision.reviewer,
        reviewed_at=decision.reviewed_at,
        page_indexes=prepared.page_indexes,
        layout_revisions=tuple(
            item for item in decision.layout_revisions if item.page_index in selected
        ),
        residue_waivers=tuple(
            item for item in decision.residue_waivers if item.page_index in selected
        ),
        notes=decision.notes,
    )


def _result_from_audit(
    prepared: _PreparedFinalization,
    audit: BookAuditArtifact,
    audit_path: Path,
) -> FinalizationResult:
    if audit.document_id != prepared.binding.document.document_id:
        raise BookServiceError("strict finalizer returned another document identity")
    if audit.page_indexes != prepared.page_indexes:
        raise BookServiceError("strict finalizer returned another ordered page scope")
    blocking_checks = tuple(
        check.name
        for check in audit.checks
        if check.blocking and check.status is not AuditStatus.PASS
    )
    if prepared.scope == "whole_book":
        report_path = prepared.root / BOOK_ROOT_DIR / BOOK_REPORT_NAME
        manifest_path = prepared.root / BOOK_ROOT_DIR / BOOK_FINALIZATION_MANIFEST_NAME
        manifest = BookFinalizationManifest(
            document_id=audit.document_id,
            request_sha256=prepared.request.request_sha256(),
            input_sha256=prepared.input_sha256,
            finalizer_config_sha256=prepared.request.finalizer.config_sha256(),
            status=audit.status,
            page_indexes=audit.page_indexes,
            translated_pdf=(
                None
                if audit.book_pdf is None
                else _artifact(prepared.root, Path(audit.book_pdf))
            ),
            source_reference_pdf=(
                None
                if audit.source_reference_pdf is None
                else _artifact(prepared.root, Path(audit.source_reference_pdf))
            ),
            audit=_artifact(prepared.root, audit_path),
            report=_artifact(prepared.root, report_path),
        )
        atomic_write_json(manifest_path, manifest)
        persisted_manifest = read_book_finalization_manifest(manifest_path)
        if persisted_manifest != manifest:
            raise BookServiceError(
                "whole-book finalization manifest changed while it was written"
            )
        manifest_artifact = _artifact(prepared.root, manifest_path)
    else:
        assert prepared.subset_scope is not None
        paths = subset_artifact_paths(prepared.root, prepared.subset_scope)
        subset_manifest = read_subset_manifest(paths.manifest_json)
        subset_report = read_subset_report(paths.report_json)
        if (
            subset_manifest.scope != prepared.subset_scope
            or subset_report.scope_id != prepared.scope_id
            or subset_report.status is not audit.status
        ):
            raise BookServiceError(
                "strict subset manifest/report do not match the requested scope"
            )
        report_path = paths.report_json
        manifest_artifact = _artifact(prepared.root, paths.manifest_json)

    residue_eligible = (
        _audit_residue_eligibility(prepared, audit) if blocking_checks else ()
    )
    non_residue_checks = {
        name
        for name in blocking_checks
        if name
        not in {
            "book_page_proofs",
            "book_raster_residue",
            "subset_page_proofs",
            "subset_raster_residue",
        }
    }
    status: FinalizationStatus = (
        "pass" if audit.status is AuditStatus.PASS else "blocked"
    )
    return _result_from_prepared(
        prepared,
        status=status,
        pdf=(
            None
            if audit.book_pdf is None
            else _artifact(prepared.root, Path(audit.book_pdf))
        ),
        source_reference_pdf=(
            None
            if audit.source_reference_pdf is None
            else _artifact(prepared.root, Path(audit.source_reference_pdf))
        ),
        manifest=manifest_artifact,
        audit=_artifact(prepared.root, audit_path),
        report=_artifact(prepared.root, report_path),
        blocking_checks=blocking_checks,
        residue_eligible=residue_eligible,
        residue_eligible_only=bool(residue_eligible) and not non_residue_checks,
    )


def _audit_residue_eligibility(
    prepared: _PreparedFinalization, audit: BookAuditArtifact
) -> tuple[ResidueWaiverEligibility, ...]:
    findings = tuple(
        item
        for item in prepared.queue.items
        if item.page_index in set(audit.page_indexes)
        and item.category is ReviewCategory.JAPANESE_RESIDUE
    )
    return _classify_residue_eligibility(prepared.root, findings)


def _result_from_prepared(
    prepared: _PreparedFinalization,
    *,
    status: FinalizationStatus,
    pdf: FinalizationArtifact | None = None,
    source_reference_pdf: FinalizationArtifact | None = None,
    manifest: FinalizationArtifact | None = None,
    audit: FinalizationArtifact | None = None,
    report: FinalizationArtifact | None = None,
    stage_blockers: tuple[str, ...] = (),
    blocking_findings: tuple[ReviewQueueItem, ...] = (),
    blocking_checks: tuple[str, ...] = (),
    residue_eligible: tuple[ResidueWaiverEligibility, ...] = (),
    residue_eligible_only: bool = False,
) -> FinalizationResult:
    return FinalizationResult(
        status=status,
        scope=prepared.scope,
        document_id=prepared.binding.document.document_id,
        request_sha256=prepared.request.request_sha256(),
        input_sha256=prepared.input_sha256,
        finalizer_config_sha256=prepared.request.finalizer.config_sha256(),
        page_indexes=prepared.page_indexes,
        scope_id=prepared.scope_id,
        ledger=prepared.ledger_artifact,
        queue=prepared.queue_artifact,
        pdf=pdf,
        source_reference_pdf=source_reference_pdf,
        manifest=manifest,
        audit=audit,
        report=report,
        stage_blockers=stage_blockers,
        blocking_findings=blocking_findings,
        blocking_checks=blocking_checks,
        residue_eligible=residue_eligible,
        residue_eligible_only=residue_eligible_only,
    )


def _failure_result(
    root: Path,
    request: RunRequest,
    scope: FinalizationScopeKind,
    error: Exception,
    *,
    prepared: _PreparedFinalization | None,
) -> FinalizationResult:
    page_indexes = (
        prepared.page_indexes
        if prepared is not None
        else _request_page_indexes(request)
    )
    detail = " ".join(str(error).split()) or type(error).__name__
    return FinalizationResult(
        status="failed",
        scope=scope,
        document_id=request.document_id,
        request_sha256=request.request_sha256(),
        input_sha256=(
            prepared.input_sha256
            if prepared is not None
            else _failure_input_sha256(root, request, scope, detail)
        ),
        finalizer_config_sha256=request.finalizer.config_sha256(),
        page_indexes=page_indexes,
        scope_id=None if prepared is None else prepared.scope_id,
        error_type=type(error).__name__,
        error=detail,
    )


def _failure_input_sha256(
    root: Path, request: RunRequest, scope: FinalizationScopeKind, detail: str
) -> str:
    observed: dict[str, str | None] = {}
    for relative in (
        RUN_REQUEST_ARTIFACT_NAME,
        DOCUMENT_MANIFEST_NAME,
        SOURCE_PDF_NAME,
        LEDGER_ARTIFACT_NAME,
        REVIEW_QUEUE_RELATIVE_PATH,
        request.decision_relative_path,
    ):
        path = root / PurePosixPath(relative)
        try:
            observed[relative] = sha256_file(path) if path.is_file() else None
        except OSError:
            observed[relative] = None
    return _canonical_sha256(
        {
            "service_schema_version": 1,
            "scope": scope,
            "request_sha256": request.request_sha256(),
            "observed": observed,
            "error": detail,
        }
    )


def _request_page_indexes(request: RunRequest) -> tuple[int, ...]:
    return (
        tuple(range(request.page_count))
        if request.requested_pages is None
        else request.requested_pages
    )


def _final_result_paths(
    root: Path, *, subset_scope: SubsetScope | None
) -> tuple[Path, Path]:
    directory = (
        root / BOOK_ROOT_DIR
        if subset_scope is None
        else subset_artifact_paths(root, subset_scope).root
    )
    return (
        directory / FINALIZATION_RESULT_NAME,
        directory / FINALIZATION_FAILURE_NAME,
    )


def _provisional_result_paths(
    root: Path, request: RunRequest, scope: FinalizationScopeKind
) -> tuple[Path, Path]:
    if scope == "whole_book":
        return _final_result_paths(root, subset_scope=None)
    directory = (
        root / BOOK_ROOT_DIR / "subsets" / "by-request" / request.request_sha256()
    )
    return (
        directory / FINALIZATION_RESULT_NAME,
        directory / FINALIZATION_FAILURE_NAME,
    )


def _backup_passing_transaction(
    result_path: Path, root: Path
) -> _PassingTransactionBackup | None:
    """Snapshot a valid prior pass before a changed-input finalizer can write."""

    if not result_path.is_file():
        return None
    try:
        result = read_finalization_result(result_path)
    except (OSError, ValueError):
        return None
    if result.status != "pass":
        return None
    references = (
        result.pdf,
        result.source_reference_pdf,
        result.manifest,
        result.audit,
        result.report,
    )
    destinations: list[Path] = []
    for reference in references:
        if reference is None:
            continue
        _verify_digest(
            root,
            reference.artifact,
            reference.sha256,
            label="prior passing finalization output",
        )
        destination = (root / PurePosixPath(reference.artifact)).resolve()
        if destination not in destinations:
            destinations.append(destination)
    destinations.append(result_path)

    pairs: list[tuple[Path, Path]] = []
    try:
        for destination in destinations:
            descriptor, backup_name = tempfile.mkstemp(
                dir=destination.parent,
                prefix=f".{destination.name}.prior-pass.",
                suffix=".bak",
            )
            os.close(descriptor)
            backup = Path(backup_name)
            backup.unlink()
            try:
                os.link(destination, backup)
            except OSError:
                try:
                    shutil.copy2(destination, backup)
                except OSError:
                    backup.unlink(missing_ok=True)
                    raise
            pairs.append((destination, backup))
    except OSError as error:
        for _, backup in pairs:
            backup.unlink(missing_ok=True)
        raise BookServiceError(
            "the prior passing finalization transaction could not be protected"
        ) from error
    return _PassingTransactionBackup(tuple(pairs))


def _persist_result(path: Path, result: FinalizationResult) -> FinalizationResult:
    atomic_write_json(path, result)
    persisted = read_finalization_result(path)
    if persisted != result:
        raise BookServiceError("finalization result changed while it was written")
    return persisted


def _reusable_result(
    path: Path, prepared: _PreparedFinalization
) -> FinalizationResult | None:
    result = _read_matching_result(path, prepared.input_sha256)
    if result is None:
        return None
    if (
        result.scope != prepared.scope
        or result.page_indexes != prepared.page_indexes
        or result.scope_id != prepared.scope_id
    ):
        return None
    for artifact in (
        result.pdf,
        result.source_reference_pdf,
        result.manifest,
        result.audit,
        result.report,
    ):
        if artifact is None:
            continue
        try:
            _verify_digest(
                prepared.root,
                artifact.artifact,
                artifact.sha256,
                label="saved finalization output",
            )
        except BookServiceError:
            return None
    for eligibility in result.residue_eligible:
        try:
            _verify_digest(
                prepared.root,
                eligibility.evidence.artifact,
                eligibility.evidence.sha256,
                label="saved residue-waiver eligibility evidence",
            )
        except BookServiceError:
            return None
    return result


def _read_matching_result(path: Path, input_sha256: str) -> FinalizationResult | None:
    if not path.is_file():
        return None
    try:
        result = read_finalization_result(path)
    except (OSError, ValueError):
        return None
    return result if result.input_sha256 == input_sha256 else None


def _artifact(root: Path, path: str | Path) -> FinalizationArtifact:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise BookServiceError(f"finalization artifact escapes the run: {resolved}")
    return FinalizationArtifact(
        artifact=resolved.relative_to(root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def finalization_blockers(
    report: FullBookRunReport, queue: ReviewQueue | None
) -> list[str]:
    """Return unsettled pipeline and canonical P0/P1 queue blockers."""

    blockers: list[str] = []
    if report.status is not RunProgressState.COMPLETE:
        blockers.append(f"full-book run status is {report.status.value}")
    if report.failures:
        blockers.append(f"{len(report.failures)} failed stage outcome(s) remain")
    if report.reviews:
        blockers.append(f"{len(report.reviews)} review-blocked stage outcome(s) remain")
    if queue is not None:
        blocking = [
            item for item in queue.items if item.priority in _BLOCKING_REVIEW_PRIORITIES
        ]
        if blocking:
            blockers.append(f"{len(blocking)} blocking P0/P1 review finding(s) remain")
    return blockers


# --------------------------------------------------------------------------- #
# Review draft coverage
# --------------------------------------------------------------------------- #


def review_draft_availability(
    run_dir: str | Path,
    request: RunRequest,
    *,
    binding: RunBinding | None = None,
) -> ReviewDraftAvailability:
    """Report whether a warning-labeled whole-book review draft may be offered.

    A complete review draft substitutes the immutable source render for every
    page whose translated proof is blocked, so it may only be offered once every
    source page owns a canonical, hash-verified source render. A page subset
    never offers a whole-book draft: it exposes the page artifacts it actually
    produced instead of a document that silently omits the rest of the book.
    """

    resolved = binding if binding is not None else resolve_run_binding(run_dir, request)
    root = resolved.run_dir
    missing = _missing_source_renders(root, resolved.document, request.workflow.dpi)
    proofs = _page_proofs(root, request, resolved.document.page_count)
    draft_pdf = root / BOOK_ROOT_DIR / REVIEW_DRAFT_ROOT_DIR / REVIEW_DRAFT_PDF_NAME
    existing = (
        f"{BOOK_ROOT_DIR}/{REVIEW_DRAFT_ROOT_DIR}/{REVIEW_DRAFT_PDF_NAME}"
        if draft_pdf.is_file()
        else None
    )
    if request.execute_pages is not None:
        return ReviewDraftAvailability(
            available=False,
            scope="page_subset",
            reason=(
                "this run executed a page subset, so no complete-book draft "
                "exists; the pages it produced are available individually"
            ),
            missing_source_render_pages=missing,
            page_proofs=proofs,
            existing_draft_pdf=existing,
        )
    if missing:
        return ReviewDraftAvailability(
            available=False,
            scope="full_book",
            reason=(
                f"{len(missing)} source page(s) have no canonical source render, "
                "so a complete review draft cannot fall back to the source"
            ),
            missing_source_render_pages=missing,
            page_proofs=proofs,
            existing_draft_pdf=existing,
        )
    return ReviewDraftAvailability(
        available=True,
        scope="full_book",
        reason=None,
        missing_source_render_pages=(),
        page_proofs=proofs,
        existing_draft_pdf=existing,
    )


def build_full_book_review_draft(
    run_dir: str | Path, request: RunRequest
) -> ReviewDraftManifest:
    """Assemble the warning-labeled whole-book draft once coverage allows it.

    This never marks anything accepted and never touches a production audit; it
    refuses outright when a complete draft would misrepresent a page subset or a
    page with no source fallback.
    """

    binding = resolve_run_binding(run_dir, request)
    availability = review_draft_availability(binding.run_dir, request, binding=binding)
    if not availability.available:
        raise ReviewDraftError(
            availability.reason or "a complete review draft is not available"
        )
    root = binding.run_dir
    draft_dir = root / BOOK_ROOT_DIR / REVIEW_DRAFT_ROOT_DIR
    return build_review_draft(
        binding.source_pdf,
        root,
        document_manifest_json=root / DOCUMENT_MANIFEST_NAME,
        render_manifest_json=root / f"render-{request.workflow.dpi}dpi.json",
        output_pdf=draft_dir / REVIEW_DRAFT_PDF_NAME,
        manifest_json=draft_dir / REVIEW_DRAFT_MANIFEST_NAME,
    )


def _missing_source_renders(
    root: Path, document: DocumentManifest, dpi: int
) -> tuple[int, ...]:
    """Return every source page with no canonical, hash-verified page render."""

    manifest_path = root / f"render-{dpi}dpi.json"
    if not manifest_path.is_file():
        return tuple(page.page_index for page in document.pages)
    rendered = RenderManifest.model_validate_json(manifest_path.read_bytes())
    by_index = {page.page_index: page for page in rendered.pages}
    missing: list[int] = []
    for page in document.pages:
        artifact = by_index.get(page.page_index)
        if artifact is None:
            missing.append(page.page_index)
            continue
        image = root / PurePosixPath(artifact.source_image)
        if not image.is_file() or sha256_file(image) != artifact.sha256:
            missing.append(page.page_index)
    return tuple(missing)


def _page_proofs(root: Path, request: RunRequest, page_count: int) -> tuple[str, ...]:
    """Return the run-relative proof PDFs that exist for the requested pages."""

    selected = (
        range(page_count) if request.execute_pages is None else request.execute_pages
    )
    proofs: list[str] = []
    for page_index in selected:
        proof = book_page_paths(
            root,
            page_index,
            dpi=request.workflow.dpi,
            ocr_backend=request.workflow.ocr_backend,
        ).proof_pdf
        if proof.is_file():
            proofs.append(proof.relative_to(root).as_posix())
    return tuple(proofs)


def _availability_payload(
    availability: ReviewDraftAvailability,
) -> dict[str, Any]:
    return {
        "available": availability.available,
        "scope": availability.scope,
        "reason": availability.reason,
        "missing_source_render_pages": [
            index + 1 for index in availability.missing_source_render_pages
        ],
        "page_proofs": list(availability.page_proofs),
        "existing_draft_pdf": availability.existing_draft_pdf,
    }


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #


def book_run_summary(
    *,
    run_dir: Path,
    request: RunRequest,
    spec: FullBookRunSpec,
    report: FullBookRunReport,
    readiness: RunReadiness,
    queue: ReviewQueue | None,
    queue_path: Path,
) -> dict[str, Any]:
    """Build the one JSON-ready summary a whole-book invocation reports."""

    return {
        "document_id": report.document_id,
        "run_directory": str(run_dir),
        "status": readiness.state if readiness.blocked else report.status.value,
        "blocked": _blocked_payload(readiness),
        "request": {
            "artifact": RUN_REQUEST_ARTIFACT_NAME,
            "sha256": request.request_sha256(),
            "finalizer_config_sha256": request.finalizer.config_sha256(),
            "whole_book": request.is_whole_book,
            "requested": [
                index + 1
                for index in (
                    range(request.page_count)
                    if request.requested_pages is None
                    else request.requested_pages
                )
            ],
            "prerequisites": [index + 1 for index in request.prerequisite_pages],
            "unverified_models": list(request.unverified_models()),
        },
        "pages": {
            "count": report.page_count,
            "selected": [index + 1 for index in report.selected_pages],
            "completed": [index + 1 for index in report.completed_pages],
            "incomplete": [index + 1 for index in report.incomplete_pages],
            "reference": [index + 1 for index in spec.reference_pages],
            "subset": spec.execute_pages is not None,
        },
        "run": {
            "status": report.status,
            "cancelled": report.cancelled,
            "dispatched_stages": (
                [stage.value for stage in spec.stages]
                if report.dispatched_stages is None
                else [stage.value for stage in report.dispatched_stages]
            ),
            "started_at": report.started_at.isoformat(),
            "updated_at": report.updated_at.isoformat(),
            "reused_stages": report.reused_stages,
            "executed_attempts": report.executed_attempts,
            "failures": [
                {
                    "page": failure.page_index + 1,
                    "stage": failure.stage,
                    "attempts": failure.attempts,
                    "detail": failure.detail,
                }
                for failure in report.failures
            ],
            "reviews": [
                {
                    "page": review.page_index + 1,
                    "stage": review.stage,
                    "artifact": review.output_artifact,
                    "detail": review.detail,
                }
                for review in report.reviews
            ],
        },
        "artifacts": {
            "ledger": str(run_dir / LEDGER_ARTIFACT_NAME),
            "report": str(run_dir / REPORT_ARTIFACT_NAME),
            "progress": str(run_dir / PROGRESS_ARTIFACT_NAME),
            "queue": str(queue_path),
        },
        "costs": book_batch_costs(run_dir),
        "queue": None if queue is None else review_queue_summary(queue, queue_path),
        "blockers": [],
        "finalized": False,
        "final": None,
    }


def _blocked_payload(readiness: RunReadiness) -> dict[str, Any] | None:
    if not readiness.blocked:
        return None
    return {
        "kind": readiness.state,
        "message": readiness.message,
        "remedy": readiness.remedy,
        "pending_stages": [stage.value for stage in readiness.pending_stages],
    }


def read_book_batch_manifest(path: Path) -> BookBatchManifest | None:
    """Read one persisted whole-book batch manifest, or None when absent."""

    if not path.is_file():
        return None
    with path.open("rb") as stream:
        payload = stream.read(_MAX_BOOK_BATCH_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_BOOK_BATCH_MANIFEST_BYTES:
        raise BookServiceError(
            f"book batch manifest exceeds its {_MAX_BOOK_BATCH_MANIFEST_BYTES} "
            f"byte input limit: {path}"
        )
    return BookBatchManifest.model_validate_json(payload)


def book_batch_costs(run_dir: Path) -> dict[str, Any]:
    """Report both persisted whole-book batch manifests as recorded cost."""

    sources = (
        ("translate", book_translation_dir(run_dir) / BOOK_TRANSLATION_MANIFEST_NAME),
        ("revise", book_review_dir(run_dir) / BOOK_REVIEW_MANIFEST_NAME),
    )
    costs: dict[str, Any] = {}
    for label, path in sources:
        manifest = read_book_batch_manifest(path)
        if manifest is None:
            costs[label] = None
            continue
        costs[label] = {
            "status": manifest.status,
            "model": manifest.model,
            "prompt_version": manifest.prompt_version,
            "zdr": manifest.zdr,
            "pages": len(manifest.pages),
            "cache_hits": manifest.cache_hits,
            "needs_review": manifest.needs_review,
            "estimated_cost": manifest.estimated_cost,
            "actual_cost": manifest.actual_cost,
            "failures": [
                {
                    "page": (
                        None if failure.page_index is None else failure.page_index + 1
                    ),
                    "error_type": failure.error_type,
                    "detail": failure.detail,
                    "retryable": failure.retryable,
                }
                for failure in manifest.failures
            ],
            "manifest": str(path),
        }
    return costs


def review_queue_summary(queue: ReviewQueue, queue_path: Path) -> dict[str, Any]:
    """Summarize a queue with run-relative artifact paths for every projection."""

    return {
        "status": queue.status,
        "include_informational": queue.include_informational,
        "page_count": queue.page_count,
        "reviewed_pages": [index + 1 for index in queue.reviewed_pages],
        "items": len(queue.items),
        "unresolved_by_priority": {
            priority.value: queue.counts.by_priority[priority]
            for priority in ReviewPriority
        },
        "unresolved_by_category": {
            category.value: count
            for category, count in sorted(
                queue.counts.by_category.items(), key=lambda entry: entry[0].value
            )
        },
        "blocking_items": [
            {
                "priority": item.priority,
                "category": item.category,
                "action": item.action,
                "page": item.page_index + 1,
                "region_id": item.region_id,
                "rationale": item.rationale,
            }
            for item in queue.items
            if item.priority in _BLOCKING_REVIEW_PRIORITIES
        ],
        "ledger": queue.ledger.artifact,
        "report": None if queue.report is None else queue.report.artifact,
        "queue": REVIEW_QUEUE_RELATIVE_PATH,
    }


def book_final_summary(audit: BookAuditArtifact, artifact_path: Path) -> dict[str, Any]:
    """Report one finalized book's audited outputs and blocking checks."""

    return {
        "status": audit.status,
        "pages": len(audit.pages),
        "missing_pages": [index + 1 for index in audit.missing_pages],
        "book_pdf": audit.book_pdf,
        "book_pdf_sha256": audit.book_pdf_sha256,
        "source_reference_pdf": audit.source_reference_pdf,
        "report_html": audit.report_html,
        "audit": str(artifact_path),
        "checks": [
            {
                "name": check.name,
                "status": check.status,
                "blocking": check.blocking,
                "message": check.message,
            }
            for check in audit.checks
        ],
    }


__all__ = [
    "API_CREDENTIAL_ENV_VAR",
    "BOOK_FINALIZATION_MANIFEST_NAME",
    "FINALIZATION_FAILURE_NAME",
    "FINALIZATION_RESULT_NAME",
    "LOCAL_STAGES",
    "BookFinalizationManifest",
    "BookServiceError",
    "FinalizationArtifact",
    "FinalizationResult",
    "FinalizationScopeKind",
    "FinalizationStatus",
    "ResidueWaiverEligibility",
    "ReviewDraftAvailability",
    "RunBinding",
    "RunReadiness",
    "book_batch_costs",
    "book_final_summary",
    "book_run_summary",
    "build_full_book_review_draft",
    "build_run_spec",
    "build_stage_worker",
    "execute_book_run",
    "finalization_blockers",
    "finalize_subset_run",
    "finalize_whole_book_run",
    "probe_run_readiness",
    "read_book_finalization_manifest",
    "read_finalization_result",
    "resolve_run_binding",
    "resolve_run_dir",
    "review_draft_availability",
    "review_queue_summary",
]
