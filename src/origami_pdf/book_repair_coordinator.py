"""Bounded orchestration around the strict :mod:`origami_pdf.book_repair` APIs.

This module owns scheduling and restart reconciliation only.  Proposal creation,
validation, canonical mutation, rerun, convergence, receipts, and accounting stay
inside ``book_repair``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Protocol

from pydantic import Field, field_validator, model_validator

from .book_repair import (
    BookRepairError,
    LayoutAuditPolicyEvidence,
    OpenRouterRepairClient,
    RepairAccountingTotals,
    RepairAttemptOutcome,
    RepairAttemptRecord,
    RepairCallSuccessReceipt,
    RepairConvergenceDecision,
    RepairCycleRecord,
    RepairDispatchAdapter,
    RepairDispatchError,
    RepairFinding,
    RepairLayoutEvidencePacket,
    RepairPageBinding,
    RepairPageIdentity,
    RepairPageRecord,
    RepairProposalDispatchResult,
    RepairProposalValidation,
    RepairProviderRequest,
    RepairProviderResponse,
    RepairRerunExecution,
    RepairSession,
    RepairUsage,
    RepairVisionAdapterExecution,
    RepairVisionPreparation,
    RepairVisionRerunResult,
    account_repair_receipt,
    build_repair_request_identity,
    build_text_repair_packet,
    execute_layout_repair_attempt,
    execute_prepared_vision_rerun,
    execute_text_repair_attempt,
    persist_repair_attempt,
    prepare_repair_vision_evidence,
    read_latest_repair_proposal_decision,
    read_repair_failure_receipt,
    read_repair_page,
    read_repair_proposal,
    read_repair_session,
    read_repair_success_receipt,
    read_repair_vision_observation,
    repair_call_path,
    repair_config_sha256,
    repair_finding_from_queue,
    repair_page_path,
    repair_queue_finding_id,
    repair_session_id,
    repair_session_path,
    select_layout_repair_findings,
    select_text_repair_findings,
    write_repair_page,
    write_repair_session,
)
from .book_workflow import RepairConfig, book_page_paths
from .full_book import (
    LEDGER_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    FullBookRunSpec,
    PageRole,
    StageOutcomeStatus,
    StageState,
    read_ledger,
)
from .manifest import (
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_bytes,
    atomic_write_json,
)
from .mutation_lock import run_mutation_lock
from .ocr.artifacts import read_ocr_page
from .progress import Clock, aware_timestamp, utc_now
from .rendering.models import SourcePolygon
from .rendering.workflow import PageProofArtifact
from .review_queue import (
    ReviewCategory,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueItem,
    review_queue_path,
)
from .review_rerun import (
    ReviewRerunArtifact,
    ReviewRerunPinnedArtifact,
    ReviewRerunState,
    ReviewRerunVisionObservation,
    read_review_rerun_record,
    review_rerun_record_path,
)
from .run import sha256_file
from .run_request import RUN_REQUEST_ARTIFACT_NAME, RunRequest
from .translation.corrective_vision import (
    DEFAULT_CORRECTIVE_VISION_PRIMARY,
    VISION_CORRECTIVE_QUEUE_NAME,
    VISION_CORRECTIVE_REPORT_NAME,
    VisionCorrectiveConfig,
    VisionCorrectiveReport,
    VisionEligibilityEvidence,
)
from .translation.corrective_vision import (
    _build_queue as build_vision_corrective_queue,
)
from .translation.corrective_vision import (
    _decisions as build_vision_corrective_decisions,
)
from .translation.corrective_vision import (
    _eligible_regions as eligible_vision_regions,
)
from .translation.openrouter import resolve_model_price_policy
from .translation.scorecard import read_translation_scorecard
from .translation.vision import (
    VISION_BENCHMARK_REPORT_NAME,
    VISION_CROP_MANIFEST_NAME,
    VisionCandidate,
    benchmark_vision_crops,
    read_vision_crop_manifest,
)
from .translation.workflow import read_translation_artifact

REPAIR_COORDINATOR_RELATIVE_PATH = "full-book/repair/coordinator.json"
_MAX_COORDINATOR_BYTES = 16 * 1024 * 1024
_PREREQUISITE_BLOCKING_CATEGORIES = frozenset(
    {
        ReviewCategory.MISSING_ARTIFACT,
        ReviewCategory.ARTIFACT_INTEGRITY,
        ReviewCategory.ARTIFACT_IDENTITY,
        ReviewCategory.REGION_COVERAGE,
    }
)

RepairCoordinatorPhase = Literal[
    "initial_settled",
    "repairing",
    "repair_stopped",
    "repair_settled",
    "finalizing",
    "finalized",
]


class RepairCancellation(Protocol):
    def is_cancelled(self) -> bool: ...


RepairVisionHandler = Callable[..., RepairVisionRerunResult]
RepairLayoutPacketBuilder = Callable[
    [Path, RunRequest, RepairFinding, ReviewQueueItem], RepairLayoutEvidencePacket
]


class _UnavailableRepairAdapter:
    def dispatch(self, request: RepairProviderRequest) -> RepairProviderResponse:
        del request
        raise BookRepairError("no repairable provider request was scheduled")


class RepairCoordinatorRecord(StrictModel):
    """Crash-safe phase marker for automatic stage/repair/finalizer chaining."""

    schema_version: Literal[1] = 1
    document_id: Sha256
    run_request_sha256: Sha256
    phase: RepairCoordinatorPhase
    initial_report_sha256: Sha256
    queue_sha256: Sha256
    repair_session: ReviewRerunPinnedArtifact | None = None
    repair_state: (
        Literal["pending", "running", "complete", "needs_review", "failed"] | None
    ) = None
    pending_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    settled_pages: tuple[Annotated[int, Field(ge=0)], ...] = ()
    totals: RepairAccountingTotals = RepairAccountingTotals()
    finalization_status: Literal["pass", "blocked", "failed"] | None = None
    finalization_input_sha256: Sha256 | None = None
    finalization_detail: NonEmptyString | None = None
    updated_at: datetime

    @field_validator("updated_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return aware_timestamp(value)

    @model_validator(mode="after")
    def state_is_coherent(self) -> RepairCoordinatorRecord:
        if list(self.pending_pages) != sorted(set(self.pending_pages)):
            raise ValueError("pending repair pages must be unique and ascending")
        if list(self.settled_pages) != sorted(set(self.settled_pages)):
            raise ValueError("settled repair pages must be unique and ascending")
        if set(self.pending_pages) & set(self.settled_pages):
            raise ValueError("a repair page cannot be both pending and settled")
        final = self.phase == "finalized"
        if final != (self.finalization_status is not None):
            raise ValueError("only a finalized coordinator records finalization status")
        if final != (self.finalization_input_sha256 is not None):
            raise ValueError(
                "only a finalized coordinator records finalization identity"
            )
        return self


@dataclass(frozen=True, slots=True)
class RepairCoordinationResult:
    run_root: Path
    session: RepairSession
    session_artifact: ReviewRerunPinnedArtifact
    queue: ReviewQueue
    queue_sha256: str
    stopped: bool = False

    def summary(self) -> dict[str, object]:
        pages = tuple(
            read_repair_page(self.run_root, binding.page_index)
            for binding in self.session.pages
        )
        return {
            "configured": True,
            "session_id": self.session.session_id,
            "state": self.session.state,
            "terminal_reason": self.session.terminal_reason,
            "artifact": self.session_artifact.artifact,
            "sha256": self.session_artifact.sha256,
            "queue_sha256": self.queue_sha256,
            "pending_pages": [
                page.identity.page_index + 1
                for page in pages
                if page.state in {"pending", "running"}
            ],
            "settled_pages": [
                page.identity.page_index + 1
                for page in pages
                if page.state in {"complete", "needs_review", "failed"}
            ],
            "totals": self.session.totals.model_dump(mode="json"),
            "stopped": self.stopped,
        }


def repair_coordinator_path(run_root: str | Path) -> Path:
    return Path(run_root).joinpath(
        *PurePosixPath(REPAIR_COORDINATOR_RELATIVE_PATH).parts
    )


def read_repair_coordinator_record(path: str | Path) -> RepairCoordinatorRecord:
    artifact = Path(path)
    with artifact.open("rb") as stream:
        payload = stream.read(_MAX_COORDINATOR_BYTES + 1)
    if len(payload) > _MAX_COORDINATOR_BYTES:
        raise ValueError("repair coordinator artifact exceeds its input bound")
    return RepairCoordinatorRecord.model_validate_json(payload)


def write_repair_coordinator_record(
    run_root: str | Path, record: RepairCoordinatorRecord
) -> bool:
    return atomic_write_json(repair_coordinator_path(run_root), record)


def coordinator_record_for_session(
    *,
    root: Path,
    request: RunRequest,
    report_sha256: str,
    phase: RepairCoordinatorPhase,
    session: RepairSession | None,
    queue_sha256: str,
    clock: Clock = utc_now,
) -> RepairCoordinatorRecord:
    pages = (
        ()
        if session is None
        else tuple(
            read_repair_page(root, binding.page_index) for binding in session.pages
        )
    )
    return RepairCoordinatorRecord(
        document_id=request.document_id,
        run_request_sha256=request.request_sha256(),
        phase=phase,
        initial_report_sha256=report_sha256,
        queue_sha256=queue_sha256,
        repair_session=None
        if session is None
        else _binding(root, repair_session_path(root)),
        repair_state=None if session is None else session.state,
        pending_pages=tuple(
            page.identity.page_index
            for page in pages
            if page.state in {"pending", "running"}
        ),
        settled_pages=tuple(
            page.identity.page_index
            for page in pages
            if page.state in {"complete", "needs_review", "failed"}
        ),
        totals=RepairAccountingTotals() if session is None else session.totals,
        updated_at=aware_timestamp(clock()),
    )


def coordinate_book_repair(
    root: str | Path,
    request: RunRequest,
    spec: FullBookRunSpec,
    initial_queue: ReviewQueue,
    *,
    report_sha256: str,
    cancellation: RepairCancellation | None = None,
    dispatch_adapter: RepairDispatchAdapter | None = None,
    layout_packet_builder: RepairLayoutPacketBuilder | None = None,
    vision_handler: RepairVisionHandler | None = None,
    clock: Clock = utc_now,
) -> RepairCoordinationResult:
    """Create/resume one exact repair session and settle bounded page work.

    Scheduling is deliberately serial in source-page and repair-role order.  It
    therefore never exceeds ``max_api_concurrency`` and, more importantly, never
    lets two workers mutate one page or race the session index.  Provider/cache
    identity remains in ``book_repair``.
    """

    run_root = Path(root).expanduser().resolve(strict=True)
    config = request.workflow.repair
    if config is None or not config.enabled:
        raise BookRepairError("automatic repair is not enabled")
    if spec.document_id != request.document_id:
        raise BookRepairError("repair run spec belongs to another request")
    ledger = read_ledger(run_root / LEDGER_ARTIFACT_NAME)
    if ledger.spec != spec:
        raise BookRepairError("repair requires the exact settled run ledger")
    queue_path = review_queue_path(run_root)
    queue_sha = sha256_file(queue_path)
    if _current_queue(run_root) != initial_queue:
        raise BookRepairError(
            "initial repair queue differs from the canonical persisted queue"
        )
    session = _create_or_resume_session(
        run_root,
        request=request,
        spec=spec,
        queue=initial_queue,
        queue_sha256=queue_sha,
        clock=clock,
    )
    resolved_vision_handler = vision_handler or default_repair_vision_handler
    session = _reconcile_orphan_attempts(
        run_root,
        session=read_repair_session(run_root),
        queue=_current_queue(run_root),
        clock=clock,
    )
    initial_queue = _current_queue(run_root)
    queue_sha = sha256_file(queue_path)
    _persist_coordinator(
        run_root, request, report_sha256, "repairing", session, queue_sha, clock
    )
    if not _blocking_items(initial_queue, spec, ledger):
        session = _settle_session(
            run_root, session, state="complete", reason="resolved", clock=clock
        )
        _persist_coordinator(
            run_root,
            request,
            report_sha256,
            "repair_settled",
            session,
            queue_sha,
            clock,
        )
        return RepairCoordinationResult(
            run_root=run_root,
            session=session,
            session_artifact=_binding(run_root, repair_session_path(run_root)),
            queue=initial_queue,
            queue_sha256=queue_sha,
        )

    repairable = any(
        select_text_repair_findings(
            initial_queue,
            page_index=requirement.page_index,
            page_role=requirement.role,
            prerequisite_required=(requirement.role is PageRole.CONTEXT_PREREQUISITE),
        )
        or select_layout_repair_findings(
            initial_queue,
            page_index=requirement.page_index,
            page_role=requirement.role,
            prerequisite_required=(requirement.role is PageRole.CONTEXT_PREREQUISITE),
        )
        for requirement in spec.page_requirements
    )
    owns_adapter = dispatch_adapter is None and repairable
    adapter: RepairDispatchAdapter
    if dispatch_adapter is not None:
        adapter = dispatch_adapter
    elif repairable:
        adapter = OpenRouterRepairClient(clock=clock)
    else:
        adapter = _UnavailableRepairAdapter()
    manager: AbstractContextManager[RepairDispatchAdapter]
    if owns_adapter:
        assert isinstance(adapter, OpenRouterRepairClient)
        manager = adapter
    else:
        manager = nullcontext(adapter)
    ordered_requirements = tuple(
        sorted(
            spec.page_requirements,
            key=lambda requirement: (
                requirement.role is PageRole.DELIVERABLE,
                requirement.page_index,
            ),
        )
    )
    stopped = False
    try:
        with manager as active_adapter:
            assert active_adapter is not None
            for requirement in ordered_requirements:
                ledger = read_ledger(run_root / LEDGER_ARTIFACT_NAME)
                if _cancelled(cancellation):
                    stopped = True
                    break
                if (
                    requirement.role is PageRole.DELIVERABLE
                    and not _deliverable_dependencies_valid(
                        run_root, spec, ledger, requirement.page_index
                    )
                ):
                    continue
                queue = _current_queue(run_root)
                current_items = _page_blockers(
                    queue, requirement.page_index, spec, ledger
                )
                if (
                    config.proposal_mode == "require_human_approval"
                    and repair_page_path(run_root, requirement.page_index).is_file()
                ):
                    interactive = _consume_interactive_decision(
                        run_root,
                        page=read_repair_page(run_root, requirement.page_index),
                        session=read_repair_session(run_root),
                        clock=clock,
                    )
                    if interactive in {"awaiting", "escalated"}:
                        continue
                if not current_items:
                    continue
                page, session = _sync_page(
                    run_root,
                    request=request,
                    requirement_role=requirement.role,
                    page_index=requirement.page_index,
                    items=current_items,
                    session=read_repair_session(run_root),
                    clock=clock,
                )
                while page.state in {"pending", "running"}:
                    if _cancelled(cancellation):
                        stopped = True
                        break
                    queue = _current_queue(run_root)
                    items = _page_blockers(
                        queue, page.identity.page_index, spec, ledger
                    )
                    if not items:
                        page = _settle_page(
                            run_root,
                            page,
                            state="complete",
                            reason="resolved",
                            clock=clock,
                        )
                        session = _index_page(
                            run_root, read_repair_session(run_root), page, clock=clock
                        )
                        _persist_coordinator(
                            run_root,
                            request,
                            report_sha256,
                            "repairing",
                            session,
                            sha256_file(queue_path),
                            clock,
                        )
                        break
                    page, session = _sync_page(
                        run_root,
                        request=request,
                        requirement_role=requirement.role,
                        page_index=page.identity.page_index,
                        items=items,
                        session=read_repair_session(run_root),
                        clock=clock,
                    )
                    diagnosis_queue = queue.model_copy(update={"items": tuple(items)})
                    text = select_text_repair_findings(
                        diagnosis_queue,
                        page_index=page.identity.page_index,
                        page_role=requirement.role,
                        prerequisite_required=requirement.role
                        is PageRole.CONTEXT_PREREQUISITE,
                    )
                    layout = select_layout_repair_findings(
                        diagnosis_queue,
                        page_index=page.identity.page_index,
                        page_role=requirement.role,
                        prerequisite_required=requirement.role
                        is PageRole.CONTEXT_PREREQUISITE,
                    )
                    attempt_counts = {
                        selected.finding_id: sum(
                            attempt.finding_id == selected.finding_id
                            for cycle in page.cycles
                            for attempt in cycle.attempts
                        )
                        for selected in (*text, *layout)
                    }
                    candidate_kind: Literal["text", "layout"] | None = None
                    finding: RepairFinding | None = None
                    for selected in text:
                        if (
                            attempt_counts[selected.finding_id]
                            < config.max_attempts_per_finding
                        ):
                            candidate_kind = "text"
                            finding = selected
                            break
                    if finding is None:
                        for selected in layout:
                            if (
                                attempt_counts[selected.finding_id]
                                < config.max_attempts_per_finding
                            ):
                                candidate_kind = "layout"
                                finding = selected
                                break
                    if finding is None or candidate_kind is None:
                        reason = (
                            "not_model_repairable"
                            if not text and not layout
                            else "attempts_exhausted"
                        )
                        page = _settle_page(
                            run_root,
                            page,
                            state="needs_review",
                            reason=reason,
                            clock=clock,
                        )
                        session = _index_page(
                            run_root,
                            read_repair_session(run_root),
                            page,
                            clock=clock,
                        )
                        _persist_coordinator(
                            run_root,
                            request,
                            report_sha256,
                            "repairing",
                            session,
                            sha256_file(queue_path),
                            clock,
                        )
                        break
                    attempts_for_finding = sum(
                        attempt.finding_id == finding.finding_id
                        for cycle in page.cycles
                        for attempt in cycle.attempts
                    )
                    if attempts_for_finding >= config.max_attempts_per_finding:
                        page = _settle_page(
                            run_root,
                            page,
                            state="needs_review",
                            reason="attempts_exhausted",
                            clock=clock,
                        )
                        session = _index_page(
                            run_root, read_repair_session(run_root), page, clock=clock
                        )
                        _persist_coordinator(
                            run_root,
                            request,
                            report_sha256,
                            "repairing",
                            session,
                            sha256_file(queue_path),
                            clock,
                        )
                        break
                    cycle_number = len(page.cycles) + 1
                    if cycle_number > config.max_page_repair_cycles:
                        page = _settle_page(
                            run_root,
                            page,
                            state="needs_review",
                            reason="cycles_exhausted",
                            clock=clock,
                        )
                        session = _index_page(
                            run_root, read_repair_session(run_root), page, clock=clock
                        )
                        _persist_coordinator(
                            run_root,
                            request,
                            report_sha256,
                            "repairing",
                            session,
                            sha256_file(queue_path),
                            clock,
                        )
                        break
                    attempt_number = attempts_for_finding + 1
                    validation_feedback = _validation_feedback(page, finding.finding_id)
                    requested_at = aware_timestamp(clock())
                    session = read_repair_session(run_root)
                    session_binding = _binding(run_root, repair_session_path(run_root))
                    outcome: RepairAttemptOutcome | None = None
                    try:
                        if candidate_kind == "text":
                            packet = build_text_repair_packet(
                                run_root,
                                finding=finding,
                                page_index=page.identity.page_index,
                                glossary=_binding(
                                    run_root,
                                    run_root / request.glossary_relative_path,
                                ),
                                neighbors=_dependency_neighbors(
                                    run_root,
                                    ledger,
                                    page.identity.page_index,
                                ),
                            )
                            outcome = execute_text_repair_attempt(
                                run_root,
                                page=page,
                                session=session,
                                session_binding=session_binding,
                                packet=packet,
                                config=config,
                                cycle_number=cycle_number,
                                attempt_number=attempt_number,
                                adapter=active_adapter,
                                requested_at=requested_at,
                                clock=clock,
                                validation_feedback=validation_feedback,
                                require_human_approval=(
                                    config.proposal_mode == "require_human_approval"
                                ),
                            )
                        else:
                            item = next(
                                item
                                for item in items
                                if repair_queue_finding_id(item) == finding.finding_id
                            )
                            builder = (
                                layout_packet_builder or build_layout_repair_packet
                            )
                            packet = builder(run_root, request, finding, item)
                            outcome = execute_layout_repair_attempt(
                                run_root,
                                page=page,
                                session=session,
                                session_binding=session_binding,
                                packet=packet,
                                config=config,
                                page_count=request.page_count,
                                cycle_number=cycle_number,
                                attempt_number=attempt_number,
                                adapter=active_adapter,
                                requested_at=requested_at,
                                clock=clock,
                                validation_feedback=validation_feedback,
                                require_human_approval=(
                                    config.proposal_mode == "require_human_approval"
                                ),
                            )
                        page, session = outcome.page, outcome.session
                        if (
                            isinstance(outcome, RepairAttemptOutcome)
                            and isinstance(
                                outcome.dispatch,
                                RepairProposalDispatchResult,
                            )
                            and outcome.dispatch.proposal.request_vision_review
                            is not None
                        ):
                            try:
                                vision = resolved_vision_handler(
                                    run_root=run_root,
                                    request=request,
                                    spec=spec,
                                    page=page,
                                    session=session,
                                    session_binding=_binding(
                                        run_root,
                                        repair_session_path(run_root),
                                    ),
                                    outcome=outcome,
                                    requested_at=requested_at,
                                    clock=clock,
                                )
                            except RepairDispatchError as error:
                                lowered = str(error).lower()
                                reason = (
                                    "privacy_blocked"
                                    if "privacy" in lowered
                                    else (
                                        "not_model_repairable"
                                        if "semantic consumer" in lowered
                                        else "gate_unavailable"
                                    )
                                )
                                page = _settle_page(
                                    run_root,
                                    page,
                                    state="needs_review",
                                    reason=reason,
                                    clock=clock,
                                )
                                session = _index_page(
                                    run_root,
                                    read_repair_session(run_root),
                                    page,
                                    clock=clock,
                                )
                            else:
                                page, session = vision.page, vision.session
                    except RepairDispatchError as error:
                        reason = (
                            "repeated_cycle_input"
                            if error.failure_type == "validation"
                            else "failed"
                        )
                        state = (
                            "needs_review"
                            if reason == "repeated_cycle_input"
                            else "failed"
                        )
                        page = _settle_page(
                            run_root,
                            read_repair_page(run_root, page.identity.page_index),
                            state=state,
                            reason=reason,
                            clock=clock,
                        )
                        session = _index_page(
                            run_root, read_repair_session(run_root), page, clock=clock
                        )
                    except (BookRepairError, OSError, ValueError, RuntimeError):
                        page = _settle_page(
                            run_root,
                            read_repair_page(run_root, page.identity.page_index),
                            state="failed",
                            reason="failed",
                            clock=clock,
                        )
                        session = _index_page(
                            run_root, read_repair_session(run_root), page, clock=clock
                        )
                    if (
                        outcome is not None
                        and outcome.convergence.terminal_reason
                        == "awaiting_human_approval"
                    ):
                        page = _settle_page(
                            run_root,
                            read_repair_page(run_root, page.identity.page_index),
                            state="needs_review",
                            reason="awaiting_human_approval",
                            clock=clock,
                        )
                        session = _index_page(
                            run_root,
                            read_repair_session(run_root),
                            page,
                            clock=clock,
                        )
                    _persist_coordinator(
                        run_root,
                        request,
                        report_sha256,
                        "repairing",
                        session,
                        sha256_file(queue_path),
                        clock,
                    )
                    if _cancelled(cancellation):
                        stopped = True
                        break
                if stopped:
                    break
    finally:
        if (
            owns_adapter
            and not hasattr(adapter, "__enter__")
            and hasattr(adapter, "close")
        ):
            adapter.close()  # type: ignore[attr-defined]

    queue = _current_queue(run_root)
    queue_sha = sha256_file(queue_path)
    session = read_repair_session(run_root)
    if stopped:
        session = session.model_copy(
            update={
                "state": "running",
                "terminal_reason": None,
                "completed_at": None,
                "cooperative_stop": {
                    "requested": True,
                    "requested_at": aware_timestamp(clock()),
                    "reason": "coordinator stop requested at a settled repair boundary",
                    "last_settled_request_sha256": _last_settled_request(
                        run_root, session
                    ),
                },
                "latest_queue_sha256": queue_sha,
                "updated_at": aware_timestamp(clock()),
            }
        )
        write_repair_session(run_root, session)
        _persist_coordinator(
            run_root,
            request,
            report_sha256,
            "repair_stopped",
            session,
            queue_sha,
            clock,
        )
    else:
        pages = tuple(
            read_repair_page(run_root, binding.page_index) for binding in session.pages
        )
        state: Literal["complete", "needs_review", "failed"]
        reason: str
        if any(page.state == "failed" for page in pages):
            state, reason = "failed", "failed"
        elif any(page.state == "needs_review" for page in pages) or _blocking_items(
            queue, spec, ledger
        ):
            terminal_reasons = {
                page.terminal_reason
                for page in pages
                if page.terminal_reason is not None
            }
            reason = (
                "awaiting_human_approval"
                if "awaiting_human_approval" in terminal_reasons
                else "escalated"
                if "escalated" in terminal_reasons
                else "not_model_repairable"
            )
            state = "needs_review"

        else:
            state, reason = "complete", "resolved"
        session = _settle_session(
            run_root, session, state=state, reason=reason, clock=clock
        )
        _persist_coordinator(
            run_root,
            request,
            report_sha256,
            "repair_settled",
            session,
            queue_sha,
            clock,
        )
    return RepairCoordinationResult(
        run_root=run_root,
        session=session,
        session_artifact=_binding(run_root, repair_session_path(run_root)),
        queue=queue,
        queue_sha256=queue_sha,
        stopped=stopped,
    )


def _require_single_vision_region(region_ids: Sequence[str]) -> None:
    if len(tuple(region_ids)) != 1:
        raise RepairDispatchError(
            "repair crop requests require exactly one region",
            failure_type="validation",
            fallback_allowed=False,
        )


def default_repair_vision_handler(
    *,
    run_root: Path,
    request: RunRequest,
    spec: FullBookRunSpec,
    page: RepairPageRecord,
    session: RepairSession,
    session_binding: ReviewRerunPinnedArtifact,
    outcome: RepairAttemptOutcome,
    requested_at: datetime,
    clock: Clock,
) -> RepairVisionRerunResult:
    """Run the configured real crop route with receipt-backed generic evidence."""

    del spec
    config = request.workflow.repair
    if config is None or not config.enabled:
        raise BookRepairError("repair vision is not enabled")
    if not isinstance(outcome.dispatch, RepairProposalDispatchResult):
        raise BookRepairError("repair vision requires a settled proposal")
    action = outcome.dispatch.proposal.request_vision_review
    proposal_binding = outcome.dispatch.receipt.proposal
    if action is None or proposal_binding is None:
        raise BookRepairError("repair proposal did not request vision")
    _require_single_vision_region(action.region_ids)
    if not request.privacy.allows_crops:
        raise RepairDispatchError(
            "document privacy does not permit repair crops",
            failure_type="validation",
            fallback_allowed=False,
        )
    candidate = _repair_vision_candidate(config)
    gate = _configured_gate_binding(run_root, config)
    preparation = prepare_repair_vision_evidence(
        run_root,
        page_index=page.identity.page_index,
        document_id=request.document_id,
        region_ids=action.region_ids,
        config=config,
        candidate=candidate,
        gate=gate,
    )
    attempts_for_finding = sum(
        attempt.finding_id == outcome.dispatch.request.finding_id
        for cycle in page.cycles
        for attempt in cycle.attempts
    )
    cycle_number = len(page.cycles) + 1
    attempt_number = attempts_for_finding + 1
    if (
        cycle_number > config.max_page_repair_cycles
        or attempt_number > config.max_attempts_per_finding
    ):
        raise RepairDispatchError(
            "repair vision exceeds configured attempt bounds",
            failure_type="validation",
            fallback_allowed=False,
        )
    vision_request = build_repair_request_identity(
        document_id=request.document_id,
        run_request_sha256=session.run_request_sha256,
        config=config,
        page_index=page.identity.page_index,
        finding_id=outcome.dispatch.request.finding_id,
        cycle_number=cycle_number,
        attempt_number=attempt_number,
        role="repair_vision",
        prompt_version=config.vision_prompt_version,
        input_artifacts=preparation.bindings,
        evidence_packet_sha256=preparation.identity_sha256(),
        zdr=request.workflow.zdr,
        allow_unpriced_model=request.workflow.allow_unpriced_model,
    )

    def correct_vision(*_: object, **__: object) -> RepairVisionAdapterExecution:
        return _execute_crop_vision_adapter(
            run_root,
            request=request,
            preparation=preparation,
            candidate=candidate,
            requested_at=requested_at,
            clock=clock,
        )

    return execute_prepared_vision_rerun(
        run_root,
        request=vision_request,
        preparation=preparation,
        candidate=candidate,
        session=session_binding,
        proposal=proposal_binding,
        correct_vision=correct_vision,
        requested_at=requested_at,
        reviewer=f"repair-vision:{candidate.model}",
        reason=outcome.dispatch.proposal.finding_id,
        clock=clock,
    )


def _repair_vision_candidate(config: RepairConfig) -> VisionCandidate:
    repair = config
    model = repair.vision_model
    if model != DEFAULT_CORRECTIVE_VISION_PRIMARY.model:
        raise RepairDispatchError(
            "configured repair vision model has no exact production route",
            failure_type="validation",
            fallback_allowed=False,
        )
    policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=repair.vision_price_policy is not None,
        price_policy=repair.vision_price_policy,
    )
    return DEFAULT_CORRECTIVE_VISION_PRIMARY.model_copy(
        update={
            "pricing_snapshot_utc": policy.as_of,
            "input_usd_per_million_tokens": (policy.input_usd_per_million_tokens),
            "output_usd_per_million_tokens": (policy.output_usd_per_million_tokens),
            "internal_reasoning_usd_per_million_tokens": (
                policy.output_usd_per_million_tokens
            ),
        }
    )


def _configured_gate_binding(
    root: Path, config: RepairConfig
) -> ReviewRerunPinnedArtifact | None:
    relative = config.full_page_gate_relative_path
    if relative is None:
        return None
    path = root / PurePosixPath(relative)
    if not path.is_file():
        raise RepairDispatchError(
            "configured full-page gate is missing",
            failure_type="validation",
            fallback_allowed=False,
        )
    return _binding(root, path)


def _execute_crop_vision_adapter(
    root: Path,
    *,
    request: RunRequest,
    preparation: RepairVisionPreparation,
    candidate: VisionCandidate,
    requested_at: datetime,
    clock: Clock,
) -> RepairVisionAdapterExecution:
    if preparation.mode != "crops":
        raise RepairDispatchError(
            "full-page repair has no strict semantic consumer for page observations",
            failure_type="validation",
            fallback_allowed=False,
        )
    manifest_path = root / PurePosixPath(preparation.crop_manifest.artifact)
    prepared_dir = manifest_path.parent
    manifest = read_vision_crop_manifest(manifest_path)
    region_ids = tuple(region.region_id for region in manifest.regions)
    repair = request.workflow.repair
    assert repair is not None
    benchmark = benchmark_vision_crops(
        root / PurePosixPath(preparation.ocr_artifact.artifact),
        root / PurePosixPath(preparation.source_image.artifact),
        region_ids,
        (candidate,),
        prepared_dir,
        page_index=preparation.page_index,
        zdr=request.workflow.zdr,
        max_output_tokens=repair.vision_max_output_tokens,
        timeout=repair.vision_timeout_seconds,
        prompt_version=repair.vision_prompt_version,
        stop_after_success=True,
    )
    paths = book_page_paths(root, preparation.page_index)
    destination = paths.vision_corrective_dir
    destination.mkdir(parents=True, exist_ok=True)
    persisted_manifest = read_vision_crop_manifest(
        prepared_dir / VISION_CROP_MANIFEST_NAME
    )
    atomic_write_json(destination / VISION_CROP_MANIFEST_NAME, persisted_manifest)
    for region in persisted_manifest.regions:
        for crop in (region.tight, region.context):
            atomic_write_bytes(
                destination / PurePosixPath(crop.relative_path),
                (prepared_dir / PurePosixPath(crop.relative_path)).read_bytes(),
            )
    atomic_write_json(destination / VISION_BENCHMARK_REPORT_NAME, benchmark)
    ocr = read_ocr_page(paths.ocr_json)
    translation_path = (
        paths.reviewed_translation_json
        if paths.reviewed_translation_json.is_file()
        else paths.translation_json
    )
    translation = read_translation_artifact(translation_path)
    scorecard = read_translation_scorecard(paths.scorecard_json)
    eligible_by_id = {
        region_id: evidence
        for region_id, evidence in eligible_vision_regions(ocr, translation, scorecard)
    }
    eligible = [
        (
            region_id,
            eligible_by_id.get(region_id)
            or [
                VisionEligibilityEvidence(
                    kind="meaning_ambiguity",
                    source="review_finding",
                    rationale="repair proposal requested fresh vision evidence",
                )
            ],
        )
        for region_id in region_ids
    ]
    vision_config = VisionCorrectiveConfig(
        candidate=candidate,
        zdr=request.workflow.zdr,
        max_output_tokens=repair.vision_max_output_tokens,
        timeout_seconds=repair.vision_timeout_seconds,
        prompt_version=repair.vision_prompt_version,
    )
    queue = build_vision_corrective_queue(
        ocr,
        translation,
        eligible,
        persisted_manifest,
        destination,
        ocr_path=paths.ocr_json,
        image_path=root / PurePosixPath(preparation.source_image.artifact),
        translation_path=translation_path,
        scorecard_path=paths.scorecard_json,
        config=vision_config,
    )
    queue_path = destination / VISION_CORRECTIVE_QUEUE_NAME
    atomic_write_json(queue_path, queue)
    decisions = build_vision_corrective_decisions(queue, benchmark)
    report = VisionCorrectiveReport(
        queue_path=VISION_CORRECTIVE_QUEUE_NAME,
        queue_sha256=sha256_file(queue_path),
        request_sha256=queue.request_sha256,
        crop_manifest_path=VISION_CROP_MANIFEST_NAME,
        crop_manifest_sha256=sha256_file(destination / VISION_CROP_MANIFEST_NAME),
        benchmark_report_path=VISION_BENCHMARK_REPORT_NAME,
        benchmark_report_sha256=sha256_file(destination / VISION_BENCHMARK_REPORT_NAME),
        requested_region_ids=list(region_ids),
        decisions=decisions,
        network_requests=benchmark.network_requests,
        cache_hits=benchmark.cache_hits,
        estimated_network_cost=benchmark.estimated_network_cost,
        actual_network_cost=benchmark.actual_network_cost,
        needs_review=sum(
            decision.disposition == "needs_review" for decision in decisions
        ),
    )
    report_path = destination / VISION_CORRECTIVE_REPORT_NAME
    atomic_write_json(report_path, report)
    successes = [
        decision.attempt.success
        for decision in decisions
        if decision.attempt.success is not None
    ]
    if len(successes) != 1:
        raise BookRepairError(
            "one repair vision request requires one strict successful finding"
        )
    success = successes[0]
    assert success is not None
    settled_at = aware_timestamp(clock())
    started_at = settled_at - timedelta(seconds=success.provenance.latency_seconds)
    usage = success.provenance.usage
    response = RepairProviderResponse(
        structured_output_text=success.finding.model_dump_json(),
        resolved_model=success.provenance.resolved_model,
        provider=success.provenance.provider,
        usage=RepairUsage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            total_tokens=usage.total_tokens,
        ),
        actual_cost_usd=success.provenance.actual_cost,
        predicted_cost_usd=success.provenance.predicted_cost,
        started_at=started_at,
        settled_at=settled_at,
    )
    output = _binding(root, report_path)
    return RepairVisionAdapterExecution(
        status=StageOutcomeStatus.COMPLETE,
        output_artifact=output,
        observations=tuple(
            ReviewRerunVisionObservation(
                kind=image.kind,
                input=image.image,
                output=output,
            )
            for image in preparation.images
        ),
        call=response,
    )


def build_layout_repair_packet(
    root: Path,
    request: RunRequest,
    finding: RepairFinding,
    item: ReviewQueueItem,
) -> RepairLayoutEvidencePacket:
    """Build current layout evidence without parsing human-facing rationale."""

    if item.region_id is None:
        raise BookRepairError("page-level layout evidence has no safe source anchor")
    paths = book_page_paths(root, item.page_index)
    ocr = read_ocr_page(paths.ocr_json)
    translation_path = (
        paths.reviewed_translation_json
        if paths.reviewed_translation_json.is_file()
        else paths.translation_json
    )
    translation = read_translation_artifact(translation_path)
    proof = PageProofArtifact.model_validate_json(
        paths.proof_artifact_json.read_bytes()
    )
    by_region = {region.region_id: region for region in ocr.regions}
    source = by_region.get(item.region_id)
    if source is None:
        raise BookRepairError("layout finding source anchor is absent from current OCR")
    translated = {result.region_id: result for result in translation.result.results}
    current = translated.get(item.region_id)
    placement = next(
        (value for value in proof.placements if value.region_id == item.region_id),
        None,
    )
    kind: Literal[
        "japanese_residue",
        "text_clipping",
        "placement_overlap",
        "protected_overlap",
        "marker_cleanup",
        "text_box",
        "unsupported",
    ]
    if item.category is ReviewCategory.JAPANESE_RESIDUE:
        kind = "japanese_residue"
    elif (
        placement is not None
        and placement.font_size_pt < request.finalizer.minimum_font_size_pt
    ):
        kind = "text_box"
    else:
        kind = "placement_overlap"
    source_pdf = root / "source.pdf"
    if not source_pdf.is_file():
        raise BookRepairError("canonical source PDF is unavailable")
    marker = None if placement is None else placement.protected_marker
    return RepairLayoutEvidencePacket(
        document_id=request.document_id,
        page_index=item.page_index,
        finding=finding,
        finding_kind=kind,
        region=SourcePolygon.from_region(source),
        source_artifact=_binding(root, source_pdf),
        ocr_artifact=_binding(root, paths.ocr_json),
        current_proof=_binding(root, paths.proof_artifact_json),
        translation_artifact=_binding(root, translation_path),
        translation_source_request_sha256=translation.request_sha256,
        all_ocr_geometry=tuple(
            SourcePolygon.from_region(region) for region in ocr.regions
        ),
        protected_geometry=tuple(
            SourcePolygon.from_region(region)
            for region in ocr.regions
            if region.region_id != item.region_id
        ),
        false_positive_region_ids=tuple(
            sorted(
                disposition.region_id
                for disposition in proof.dispositions
                if disposition.disposition.value == "false_positive"
            )
        ),
        marker_box=None if marker is None else marker.box,
        marker_component_box=(None if marker is None else marker.component_bbox_px),
        image_width_px=ocr.width_px,
        image_height_px=ocr.height_px,
        audit_policy=LayoutAuditPolicyEvidence(
            minimum_font_size_pt=request.finalizer.minimum_font_size_pt,
            minimum_text_contrast_ratio=(request.finalizer.minimum_text_contrast_ratio),
            minimum_background_sample_pixels=(
                request.proof.typeset.minimum_background_sample_pixels
            ),
            maximum_background_outlier_fraction=(
                request.proof.typeset.maximum_reviewed_background_outlier_fraction
            ),
            audit_config=_binding(root, root / RUN_REQUEST_ARTIFACT_NAME),
        ),
        current_english=None if current is None else current.english,
        preserve_tokens=(() if current is None else tuple(current.preserve_tokens)),
    )


def _create_or_resume_session(
    root: Path,
    *,
    request: RunRequest,
    spec: FullBookRunSpec,
    queue: ReviewQueue,
    queue_sha256: str,
    clock: Clock,
) -> RepairSession:
    config = request.workflow.repair
    assert config is not None
    config_sha = repair_config_sha256(config)
    path = repair_session_path(root)
    now = aware_timestamp(clock())
    with run_mutation_lock(root, operation="book-repair-session-start"):
        if path.is_file():
            session = read_repair_session(root)
            immutable = (
                session.document_id == request.document_id,
                session.run_request_sha256 == request.request_sha256(),
                session.repair_config_sha256 == config_sha,
                session.deliverable_pages == spec.deliverable_pages,
                session.prerequisite_pages == spec.prerequisite_pages,
            )
            if not all(immutable):
                raise BookRepairError(
                    "persisted repair session has another exact identity"
                )
            session = _reconcile_session(
                root, session, queue_sha256=queue_sha256, now=now
            )
            write_repair_session(root, session)
            return session
        session = RepairSession(
            session_id=repair_session_id(
                document_id=request.document_id,
                run_request_sha256=request.request_sha256(),
                repair_config_sha256=config_sha,
                initial_queue_sha256=queue_sha256,
                deliverable_pages=spec.deliverable_pages,
                prerequisite_pages=spec.prerequisite_pages,
            ),
            document_id=request.document_id,
            run_request_sha256=request.request_sha256(),
            repair_config_sha256=config_sha,
            initial_queue_sha256=queue_sha256,
            latest_queue_sha256=queue_sha256,
            deliverable_pages=spec.deliverable_pages,
            prerequisite_pages=spec.prerequisite_pages,
            state="running",
            created_at=now,
            updated_at=now,
        )
        write_repair_session(root, session)
        return session


def _reconcile_session(
    root: Path,
    session: RepairSession,
    *,
    queue_sha256: str,
    now: datetime,
) -> RepairSession:
    pages: list[RepairPageBinding] = []
    for page_index in (*session.deliverable_pages, *session.prerequisite_pages):
        path = repair_page_path(root, page_index)
        if path.is_file():
            page = read_repair_page(root, page_index)
            if (
                page.identity.document_id != session.document_id
                or page.identity.run_request_sha256 != session.run_request_sha256
                or page.identity.repair_config_sha256 != session.repair_config_sha256
            ):
                raise BookRepairError(
                    "persisted repair page has another exact identity"
                )
            pages.append(
                RepairPageBinding(page_index=page_index, record=_binding(root, path))
            )
    return session.model_copy(
        update={
            "pages": tuple(pages),
            "totals": _totals(root, pages),
            "latest_queue_sha256": queue_sha256,
            "cooperative_stop": {},
            "state": "running",
            "terminal_reason": None,
            "completed_at": None,
            "updated_at": max(session.updated_at, now),
        }
    )


def _reconcile_orphan_attempts(
    root: Path,
    *,
    session: RepairSession,
    queue: ReviewQueue,
    clock: Clock,
) -> RepairSession:
    """Adopt a receipt+proposal+rerun committed before page/session indexing."""

    calls_dir = repair_call_path(root, "0" * 64).parent
    if not calls_dir.is_dir():
        return session
    for receipt_path in sorted(calls_dir.glob("*.response.json")):
        request_sha = receipt_path.name.removesuffix(".response.json")
        try:
            receipt = read_repair_success_receipt(root, request_sha)
        except (BookRepairError, OSError, ValueError):
            continue
        request = receipt.provenance.request
        if receipt.observation is not None:
            session = _adopt_orphan_vision_attempt(
                root,
                session=session,
                queue=queue,
                receipt=receipt,
                clock=clock,
            )
            continue
        if receipt.proposal is None:
            continue
        page_path = repair_page_path(root, request.page_index)
        rerun_path = review_rerun_record_path(root, request.page_index)
        if not page_path.is_file() or not rerun_path.is_file():
            continue
        page = read_repair_page(root, request.page_index)
        if any(
            attempt.request_sha256 == request.request_sha256
            for cycle in page.cycles
            for attempt in cycle.attempts
        ):
            continue
        if request.finding_id not in {finding.finding_id for finding in page.findings}:
            continue
        record = read_review_rerun_record(rerun_path)
        if (
            record.initiator != "repair_session"
            or record.proposal != receipt.proposal
            or record.page_index != request.page_index
        ):
            continue
        proposal = read_repair_proposal(
            root,
            request.page_index,
            request.cycle_number,
            request.attempt_number,
        )
        changed = tuple(
            sorted(
                {
                    after.artifact
                    for action in record.actions
                    for before, after in zip(action.before, action.after, strict=True)
                    if before.sha256 != after.sha256 and after.sha256 is not None
                }
            )
        )
        prior_failures = []
        for failure_path in sorted(calls_dir.glob("*.failed.json")):
            failure_sha = failure_path.name.removesuffix(".failed.json")
            try:
                failure = read_repair_failure_receipt(root, failure_sha)
            except (BookRepairError, OSError, ValueError):
                continue
            failed_request = failure.provenance.request
            if (
                failed_request.page_index == request.page_index
                and failed_request.finding_id == request.finding_id
                and failed_request.cycle_number == request.cycle_number
                and failed_request.attempt_number == request.attempt_number
            ):
                prior_failures.append(failure)
        queue_binding = _binding(root, review_queue_path(root))
        proof_path = book_page_paths(root, request.page_index).proof_artifact_json
        rerun = RepairRerunExecution(
            actions=record.requested_actions,
            record=record,
            record_artifact=_binding(root, rerun_path),
            queue_artifact=queue_binding,
            audit_artifact=ReviewRerunArtifact(
                artifact=proof_path.relative_to(root).as_posix(),
                sha256=(sha256_file(proof_path) if proof_path.is_file() else None),
            ),
            changed_artifacts=changed,
        )
        current_ids = {
            repair_queue_finding_id(item)
            for item in queue.items
            if item.page_index == request.page_index
            and item.priority in {ReviewPriority.P0, ReviewPriority.P1}
        }
        convergence = (
            RepairConvergenceDecision(
                state="complete",
                terminal_reason="resolved",
                detail="persisted rerun already cleared the page queue",
            )
            if not current_ids
            else RepairConvergenceDecision(
                state="needs_review",
                terminal_reason="unchanged_finding_set",
                detail="persisted rerun retained current page blockers",
            )
        )
        updated = persist_repair_attempt(
            root,
            page=page,
            session=read_repair_session(root),
            dispatch=RepairProposalDispatchResult(
                request=request,
                receipt=receipt,
                proposal=proposal,
                cache_hit=True,
                prior_failures=tuple(prior_failures),
            ),
            convergence=convergence,
            rerun=rerun,
            now=aware_timestamp(clock()),
        )
        session = updated[2]
    return session


def _adopt_orphan_vision_attempt(
    root: Path,
    *,
    session: RepairSession,
    queue: ReviewQueue,
    receipt: RepairCallSuccessReceipt,
    clock: Clock,
) -> RepairSession:
    """Index one completed vision call/rerun after a crash before page write."""

    request = receipt.provenance.request
    observation = read_repair_vision_observation(
        root, request.page_index, request.request_sha256
    )
    if receipt.observation != observation.observation:
        raise BookRepairError("orphan vision receipt and observation binding disagree")
    page_path = repair_page_path(root, request.page_index)
    rerun_path = review_rerun_record_path(root, request.page_index)
    if not page_path.is_file() or not rerun_path.is_file():
        return session
    page = read_repair_page(root, request.page_index)
    if any(
        attempt.request_sha256 == request.request_sha256
        for cycle in page.cycles
        for attempt in cycle.attempts
    ):
        return session
    if request.finding_id not in {finding.finding_id for finding in page.findings}:
        return session
    record = read_review_rerun_record(rerun_path)
    if (
        record.initiator != "repair_session"
        or record.page_index != request.page_index
        or record.proposal is None
    ):
        return session
    if request.cycle_number != len(page.cycles) + 1:
        raise BookRepairError(
            "orphan vision cycle is not the next contiguous page cycle"
        )
    settled_at = max(aware_timestamp(clock()), receipt.provenance.settled_at)
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=request.cycle_number,
        attempt_number=request.attempt_number,
        role=request.role,
        request_sha256=request.request_sha256,
        reconciled_reuse=True,
        call=_binding(
            root,
            repair_call_path(root, request.request_sha256),
        ),
        proposal=record.proposal,
        validation=RepairProposalValidation(outcome="passed"),
        started_at=receipt.provenance.started_at,
        settled_at=receipt.provenance.settled_at,
    )
    current_ids = tuple(
        repair_queue_finding_id(item)
        for item in queue.items
        if item.page_index == request.page_index
        and item.priority in {ReviewPriority.P0, ReviewPriority.P1}
    )
    proof_path = book_page_paths(root, request.page_index).proof_artifact_json
    audit = (
        PageProofArtifact.model_validate_json(proof_path.read_bytes())
        if proof_path.is_file()
        else None
    )
    audit_status = (
        None
        if audit is None
        else (
            "pass"
            if audit.audit.status.value == "pass"
            else ("fail" if audit.audit.status.value == "fail" else "needs_review")
        )
    )
    state: Literal["complete", "needs_review"] = (
        "complete" if not current_ids else "needs_review"
    )
    reason = "resolved" if not current_ids else "unchanged_finding_set"
    changed = tuple(
        sorted(
            {
                after.artifact
                for action in record.actions
                for before, after in zip(action.before, action.after, strict=True)
                if before.sha256 != after.sha256 and after.sha256 is not None
            }
        )
    )
    cycle = RepairCycleRecord(
        cycle_number=request.cycle_number,
        finding_ids=(request.finding_id,),
        attempts=(attempt,),
        rerun=_binding(root, rerun_path),
        resulting_audit=(
            None
            if audit is None
            else ReviewRerunArtifact(
                artifact=proof_path.relative_to(root).as_posix(),
                sha256=sha256_file(proof_path),
            )
        ),
        rerun_state=(
            "needs_review"
            if record.state is ReviewRerunState.RUNNING
            else record.state.value
        ),
        resulting_queue=ReviewRerunArtifact(
            artifact=review_queue_path(root).relative_to(root).as_posix(),
            sha256=sha256_file(review_queue_path(root)),
        ),
        resulting_audit_status=audit_status,
        state=state,
        resulting_queue_finding_ids=current_ids,
        terminal_reason=reason,
        started_at=attempt.started_at,
        updated_at=settled_at,
    )
    updated_page = page.model_copy(
        update={
            "cycles": (*page.cycles, cycle),
            "canonical_artifacts_changed": tuple(
                sorted(
                    {
                        *page.canonical_artifacts_changed,
                        *changed,
                    }
                )
            ),
            "state": state,
            "terminal_reason": reason,
            "updated_at": max(page.updated_at, settled_at),
        }
    )
    with run_mutation_lock(
        root,
        operation=(f"book-repair-page-{request.page_index + 1}-vision-reconcile"),
    ):
        write_repair_page(root, updated_page)
    return _index_page(
        root,
        read_repair_session(root),
        updated_page,
        clock=clock,
    )


def _blocking_items(
    queue: ReviewQueue, spec: FullBookRunSpec, ledger: FullBookLedger
) -> tuple[ReviewQueueItem, ...]:
    deliverables = set(spec.deliverable_pages)
    consumed = _consumed_prerequisite_stages(ledger, spec.deliverable_pages)
    return tuple(
        item
        for item in queue.items
        if item.priority in {ReviewPriority.P0, ReviewPriority.P1}
        and (
            item.page_index in deliverables
            or (
                item.category in _PREREQUISITE_BLOCKING_CATEGORIES
                and item.stage is not None
                and (item.page_index, item.stage) in consumed
            )
        )
    )


def _page_blockers(
    queue: ReviewQueue,
    page_index: int,
    spec: FullBookRunSpec,
    ledger: FullBookLedger,
) -> tuple[ReviewQueueItem, ...]:
    return tuple(
        item
        for item in _blocking_items(queue, spec, ledger)
        if item.page_index == page_index
    )


def _consumed_prerequisite_stages(
    ledger: FullBookLedger, deliverable_pages: Sequence[int]
) -> frozenset[tuple[int, BookStage]]:
    deliverables = set(deliverable_pages)
    return frozenset(
        (dependency.prerequisite_page_index, dependency.required_stage)
        for page in ledger.pages
        if page.page_index in deliverables
        for entry in page.stages
        for dependency in entry.consumed_dependencies
    )


def _prerequisite_required(
    spec: FullBookRunSpec, ledger: FullBookLedger, page_index: int
) -> bool:
    del spec
    return any(
        prerequisite == page_index
        for prerequisite, _ in _consumed_prerequisite_stages(
            ledger, ledger.spec.deliverable_pages
        )
    )


def _deliverable_dependencies_valid(
    root: Path,
    spec: FullBookRunSpec,
    ledger: FullBookLedger,
    page_index: int,
) -> bool:
    requirement = spec.requirement_for(page_index)
    pages = {page.page_index: page for page in ledger.pages}
    blockers = _blocking_items(_current_queue(root), spec, ledger)
    blocked_stages = {
        (item.page_index, item.stage) for item in blockers if item.stage is not None
    }
    for dependency in requirement.dependencies:
        prerequisite = pages[dependency.prerequisite_page_index]
        entry = next(
            value
            for value in prerequisite.stages
            if value.stage is dependency.required_stage
        )
        if (
            entry.state is not StageState.COMPLETE
            or (dependency.prerequisite_page_index, dependency.required_stage)
            in blocked_stages
        ):
            return False
        artifact, digest = entry.verified_output
        path = root / PurePosixPath(artifact)
        if not path.is_file() or sha256_file(path) != digest:
            return False
    return True


def _sync_page(
    root: Path,
    *,
    request: RunRequest,
    requirement_role: PageRole,
    page_index: int,
    items: Sequence[ReviewQueueItem],
    session: RepairSession,
    clock: Clock,
) -> tuple[RepairPageRecord, RepairSession]:
    now = aware_timestamp(clock())
    queue_binding = _binding(root, review_queue_path(root))
    findings: list[RepairFinding] = []
    for item in items:
        try:
            findings.append(repair_finding_from_queue(item))
        except BookRepairError:
            findings.append(
                RepairFinding(
                    finding_id=repair_queue_finding_id(item),
                    priority=item.priority.value,
                    category=item.category.value,
                    source_stage="review_queue"
                    if item.stage is None
                    else item.stage.value,
                    region_ids=() if item.region_id is None else (item.region_id,),
                    evidence=(queue_binding,),
                    rationale=item.rationale,
                )
            )
    path = repair_page_path(root, page_index)
    with run_mutation_lock(root, operation=f"book-repair-page-{page_index + 1}-sync"):
        if path.is_file():
            page = read_repair_page(root, page_index)
            known = {finding.finding_id: finding for finding in page.findings}
            for finding in findings:
                known.setdefault(finding.finding_id, finding)
            page = page.model_copy(
                update={
                    "findings": tuple(known.values()),
                    "state": "running"
                    if page.state in {"pending", "running"}
                    else page.state,
                    "updated_at": max(page.updated_at, now),
                }
            )
        else:
            page = RepairPageRecord(
                identity=RepairPageIdentity(
                    document_id=request.document_id,
                    run_request_sha256=request.request_sha256(),
                    repair_config_sha256=session.repair_config_sha256,
                    page_index=page_index,
                    page_role=requirement_role,
                ),
                findings=tuple(findings),
                state="running",
                created_at=now,
                updated_at=now,
            )
        write_repair_page(root, page)
        session = _index_page_unlocked(root, read_repair_session(root), page, now=now)
        write_repair_session(root, session)
    return page, session


def _settle_page(
    root: Path,
    page: RepairPageRecord,
    *,
    state: Literal["complete", "needs_review", "failed"],
    reason: str,
    clock: Clock,
) -> RepairPageRecord:
    now = aware_timestamp(clock())
    with run_mutation_lock(
        root, operation=f"book-repair-page-{page.identity.page_index + 1}-settle"
    ):
        latest = read_repair_page(root, page.identity.page_index)
        settled = latest.model_copy(
            update={
                "state": state,
                "terminal_reason": reason,
                "updated_at": max(latest.updated_at, now),
            }
        )
        write_repair_page(root, settled)
    return settled


def _index_page(
    root: Path, session: RepairSession, page: RepairPageRecord, *, clock: Clock
) -> RepairSession:
    now = aware_timestamp(clock())
    with run_mutation_lock(root, operation="book-repair-session-reconcile"):
        updated = _index_page_unlocked(root, read_repair_session(root), page, now=now)
        write_repair_session(root, updated)
    return updated


def _index_page_unlocked(
    root: Path, session: RepairSession, page: RepairPageRecord, *, now: datetime
) -> RepairSession:
    pages = {binding.page_index: binding for binding in session.pages}
    pages[page.identity.page_index] = RepairPageBinding(
        page_index=page.identity.page_index,
        record=_binding(root, repair_page_path(root, page.identity.page_index)),
    )
    ordered = [pages[index] for index in sorted(pages)]
    return session.model_copy(
        update={
            "pages": tuple(ordered),
            "totals": _totals(root, ordered),
            "latest_queue_sha256": sha256_file(review_queue_path(root)),
            "updated_at": max(session.updated_at, now),
        }
    )


def _settle_session(
    root: Path,
    session: RepairSession,
    *,
    state: Literal["complete", "needs_review", "failed"],
    reason: str,
    clock: Clock,
) -> RepairSession:
    now = aware_timestamp(clock())
    with run_mutation_lock(root, operation="book-repair-session-settle"):
        latest = read_repair_session(root)
        settled = latest.model_copy(
            update={
                "state": state,
                "terminal_reason": reason,
                "latest_queue_sha256": sha256_file(review_queue_path(root)),
                "updated_at": max(latest.updated_at, now),
                "completed_at": max(latest.updated_at, now),
            }
        )
        write_repair_session(root, settled)
    return settled


def _totals(root: Path, pages: Sequence[RepairPageBinding]) -> RepairAccountingTotals:
    receipts = {}
    for binding in pages:
        page = read_repair_page(root, binding.page_index)
        for cycle in page.cycles:
            for attempt in cycle.attempts:
                for call in (*attempt.prior_calls, attempt.call):
                    success_path = repair_call_path(root, attempt.request_sha256)
                    if call.artifact.endswith(".failed.json"):
                        receipt = read_repair_failure_receipt(
                            root, Path(call.artifact).name.removesuffix(".failed.json")
                        )
                    elif (
                        success_path.is_file()
                        and sha256_file(success_path) == call.sha256
                    ):
                        receipt = read_repair_success_receipt(
                            root, attempt.request_sha256
                        )
                    else:
                        request_sha = Path(call.artifact).name.removesuffix(
                            ".response.json"
                        )
                        receipt = read_repair_success_receipt(root, request_sha)
                    receipts.setdefault(receipt.request_sha256, receipt)
    totals = RepairAccountingTotals()
    for request_sha in sorted(receipts):
        totals = account_repair_receipt(totals, receipts[request_sha])
    return totals


def _dependency_neighbors(root: Path, ledger: FullBookLedger, page_index: int):
    from .book_repair import RepairNeighborEvidence

    page = next(page for page in ledger.pages if page.page_index == page_index)
    dependencies = {
        (
            dependency.prerequisite_page_index,
            dependency.artifact_path,
            dependency.artifact_sha256,
        )
        for entry in page.stages
        for dependency in entry.consumed_dependencies
    }
    neighbors = []
    for prerequisite, artifact, digest in sorted(dependencies):
        paths = book_page_paths(root, prerequisite)
        ocr = read_ocr_page(paths.ocr_json)
        translation_path = (
            paths.reviewed_translation_json
            if paths.reviewed_translation_json.is_file()
            else paths.translation_json
        )
        translated = (
            read_translation_artifact(translation_path)
            if translation_path.is_file()
            else None
        )
        bindings = [_binding(root, root / artifact)]
        if translation_path.is_file() and translation_path != root / artifact:
            bindings.append(_binding(root, translation_path))
        neighbors.append(
            RepairNeighborEvidence(
                page_index=prerequisite,
                source_text=tuple(region.text for region in ocr.regions),
                current_english=()
                if translated is None
                else tuple(
                    result.english
                    for result in translated.result.results
                    if result.english
                ),
                artifacts=tuple(bindings),
            )
        )
    return tuple(neighbors)


def _consume_interactive_decision(
    root: Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    clock: Clock,
) -> Literal["none", "awaiting", "rejected", "escalated"]:
    """Consume one latest human rejection/escalation once; approval reconciles rerun."""

    recorded = {
        attempt.request_sha256 for cycle in page.cycles for attempt in cycle.attempts
    }
    calls_dir = repair_call_path(root, "0" * 64).parent
    candidates: list[RepairCallSuccessReceipt] = []
    if calls_dir.is_dir():
        for path in calls_dir.iterdir():
            if path.is_symlink() or not path.name.endswith(".response.json"):
                continue
            request_sha256 = path.name.removesuffix(".response.json")
            if request_sha256 in recorded:
                continue
            try:
                receipt = read_repair_success_receipt(root, request_sha256)
            except (BookRepairError, OSError, ValueError):
                continue
            request = receipt.provenance.request
            if (
                request.page_index == page.identity.page_index
                and request.run_request_sha256 == session.run_request_sha256
                and receipt.proposal is not None
            ):
                candidates.append(receipt)
    if not candidates:
        return "none"
    receipt = max(
        candidates,
        key=lambda value: (
            value.provenance.request.cycle_number,
            value.provenance.request.attempt_number,
            value.provenance.settled_at,
        ),
    )
    assert receipt.proposal is not None
    decision = read_latest_repair_proposal_decision(root, receipt.proposal.sha256)
    if decision is None:
        return "awaiting"
    if decision.disposition == "approve":
        return "none"
    request = receipt.provenance.request
    settled_at = aware_timestamp(clock())
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=request.cycle_number,
        attempt_number=request.attempt_number,
        role=request.role,
        request_sha256=request.request_sha256,
        reconciled_reuse=True,
        call=_binding(root, repair_call_path(root, request.request_sha256)),
        proposal=receipt.proposal,
        validation=RepairProposalValidation(
            outcome="failed", errors=(decision.feedback,)
        ),
        started_at=receipt.provenance.started_at,
        settled_at=max(receipt.provenance.settled_at, settled_at),
    )
    state = "needs_review" if decision.disposition == "escalate" else "running"
    cycle = RepairCycleRecord(
        cycle_number=request.cycle_number,
        finding_ids=(request.finding_id,),
        attempts=(attempt,),
        state=state,
        terminal_reason=("escalated" if decision.disposition == "escalate" else None),
        started_at=attempt.started_at,
        updated_at=attempt.settled_at,
    )
    updated = page.model_copy(
        update={
            "cycles": (*page.cycles, cycle),
            "state": state,
            "terminal_reason": (
                "escalated" if decision.disposition == "escalate" else None
            ),
            "updated_at": max(page.updated_at, settled_at),
        }
    )
    write_repair_page(root, updated)
    _index_page(
        root,
        read_repair_session(root),
        updated,
        clock=clock,
    )
    return "escalated" if decision.disposition == "escalate" else "rejected"


def _validation_feedback(page: RepairPageRecord, finding_id: str) -> tuple[str, ...]:
    attempts = [
        attempt
        for cycle in page.cycles
        for attempt in cycle.attempts
        if attempt.finding_id == finding_id
    ]
    if not attempts:
        return ()
    latest = max(attempts, key=lambda attempt: attempt.settled_at)
    return latest.validation.errors


def _last_settled_request(root: Path, session: RepairSession) -> str | None:
    attempts = [
        attempt
        for binding in session.pages
        for cycle in read_repair_page(root, binding.page_index).cycles
        for attempt in cycle.attempts
    ]
    if not attempts:
        return None
    return max(attempts, key=lambda attempt: attempt.settled_at).request_sha256


def _current_queue(root: Path) -> ReviewQueue:
    from .review_queue import read_review_queue

    return read_review_queue(review_queue_path(root))


def _binding(root: Path, path: Path) -> ReviewRerunPinnedArtifact:
    resolved_root = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root):
        raise BookRepairError("repair artifact escapes the run root")
    return ReviewRerunPinnedArtifact(
        artifact=resolved.relative_to(resolved_root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _persist_coordinator(
    root: Path,
    request: RunRequest,
    report_sha: str,
    phase: RepairCoordinatorPhase,
    session: RepairSession,
    queue_sha: str,
    clock: Clock,
) -> None:
    write_repair_coordinator_record(
        root,
        coordinator_record_for_session(
            root=root,
            request=request,
            report_sha256=report_sha,
            phase=phase,
            session=session,
            queue_sha256=queue_sha,
            clock=clock,
        ),
    )


def _cancelled(cancellation: RepairCancellation | None) -> bool:
    return cancellation is not None and cancellation.is_cancelled()


__all__ = [
    "REPAIR_COORDINATOR_RELATIVE_PATH",
    "RepairCoordinationResult",
    "RepairCoordinatorRecord",
    "RepairLayoutPacketBuilder",
    "RepairVisionHandler",
    "build_layout_repair_packet",
    "coordinate_book_repair",
    "coordinator_record_for_session",
    "default_repair_vision_handler",
    "read_repair_coordinator_record",
    "repair_coordinator_path",
    "write_repair_coordinator_record",
]
