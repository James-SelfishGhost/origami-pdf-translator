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
* **Acceptance stays where it already lives.** The strict production finalizer
  and its audits are unchanged; this module only decides whether they may be
  invoked and reports exactly what they returned.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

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
    FullBookRunReport,
    FullBookRunSpec,
    run_full_book,
)
from .manifest import DocumentManifest, RenderManifest
from .mutation_lock import run_mutation_lock
from .progress import PROGRESS_ARTIFACT_NAME, RunProgressState
from .rendering import (
    BOOK_ARTIFACT_NAME,
    BOOK_ROOT_DIR,
    BookAuditArtifact,
    BookDecisionFile,
    BookError,
    build_review_draft,
    finalize_book,
    read_book_decision_file,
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
    ReviewPriority,
    ReviewQueue,
    build_review_queue,
    review_queue_path,
    write_review_queue,
)
from .run import sha256_file
from .run_request import (
    RUN_REQUEST_ARTIFACT_NAME,
    RunRequest,
    RunRequestError,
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
_MAX_BOOK_BATCH_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_DOCUMENT_MANIFEST_BYTES = 64 * 1024 * 1024

ReadinessState = Literal[
    "ready", "blocked_glossary", "blocked_credentials", "blocked_route"
]


class BookServiceError(RuntimeError):
    """Raised when a whole-book run cannot be bound to its own run directory."""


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
) -> dict[str, Any]:
    """Execute one whole-book run exactly as its persisted request describes.

    The request is persisted before the first stage is dispatched, the run's
    canonical mutation boundary is held for the whole invocation so review edits
    and page reruns cannot race it, and every reported number comes from a
    persisted artifact. The return value is a JSON-ready projection for the CLI
    console, the background coordinator, and the browser.
    """

    root = resolve_run_dir(run_dir)
    with run_mutation_lock(root, operation="run-book"):
        return _execute(root, request, cancellation=cancellation)


def _execute(
    root: Path, request: RunRequest, *, cancellation: Cancellation | None
) -> dict[str, Any]:
    binding = resolve_run_binding(root, request)
    spec = build_run_spec(request, binding)
    readiness = _readiness(request, binding, spec)

    # The submitted configuration is authoritative and is on disk before the
    # first stage is dispatched, so a restart recovers what was actually run.
    write_run_request(run_request_path(root), request)

    worker = build_stage_worker(request, binding, spec, cancellation=cancellation)
    report = run_full_book(
        spec,
        root,
        worker=worker,
        cancellation=cancellation,
        stages=None if readiness.state == "ready" else readiness.dispatch_stages,
    )

    queue: ReviewQueue | None = None
    queue_path = review_queue_path(root)
    if not readiness.blocked:
        # The queue is diagnostic. It is only rebuilt for an invocation that
        # dispatched every configured stage, so a deliberately blocked run never
        # publishes a queue that omits work it never attempted.
        queue = build_review_queue(
            root, include_informational=request.include_informational_queue_items
        )
        write_review_queue(queue_path, queue)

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

    blockers = finalization_blockers(report, queue)
    if readiness.blocked:
        blockers.insert(0, readiness.message or f"run is {readiness.state}")
    if blockers:
        summary["blockers"] = blockers
        return summary

    if request.execute_pages is not None or tuple(report.completed_pages) != tuple(
        range(binding.document.page_count)
    ):
        summary["finalization_skipped"] = (
            "whole-book finalization requires every source page; this invocation "
            f"settled {len(report.completed_pages)} of {binding.document.page_count}"
        )
        return summary

    audit_path = root / BOOK_ROOT_DIR / BOOK_ARTIFACT_NAME
    try:
        audit = finalize_book(
            binding.source_pdf, root, decision_json=binding.decision_path
        )
    except BookError as error:
        summary["blockers"] = [str(error)]
        summary["final"] = book_final_summary(error.artifact, error.artifact_path)
        return summary

    summary["finalized"] = True
    summary["final"] = book_final_summary(audit, audit_path)
    return summary


# --------------------------------------------------------------------------- #
# Finalization gating
# --------------------------------------------------------------------------- #


def finalization_blockers(
    report: FullBookRunReport, queue: ReviewQueue | None
) -> list[str]:
    """Return canonical pipeline blockers; the derived queue is advisory."""

    if queue is not None:
        _ = queue.status
    blockers: list[str] = []
    if report.status is not RunProgressState.COMPLETE:
        blockers.append(f"full-book run status is {report.status.value}")
    if report.failures:
        blockers.append(f"{len(report.failures)} failed stage outcome(s) remain")
    if report.reviews:
        blockers.append(f"{len(report.reviews)} review-blocked stage outcome(s) remain")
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
    "LOCAL_STAGES",
    "BookServiceError",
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
    "probe_run_readiness",
    "resolve_run_binding",
    "resolve_run_dir",
    "review_draft_availability",
    "review_queue_summary",
]
