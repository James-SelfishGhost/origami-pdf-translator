"""Persisted contract tests for the local run coordinator."""

from __future__ import annotations

import hashlib
import os
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from origami_pdf import run_coordinator
from origami_pdf.book_service import build_run_spec
from origami_pdf.book_workflow import (
    BOOK_TRANSLATION_MANIFEST_NAME,
    BookBatchFailure,
    BookBatchManifest,
    BookBatchPage,
    BookCallReceipt,
    BookWorkflowConfig,
    ReceiptTotals,
    book_review_dir,
    book_translation_dir,
)
from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
    FullBookLedger,
    FullBookRunReport,
    FullBookRunSpec,
    PageLedger,
    StageConfiguration,
    StageEntry,
    StageState,
    create_ledger,
    page_input_identity,
    read_ledger,
    stage_config_identity,
    write_ledger,
)
from origami_pdf.manifest import atomic_write_json
from origami_pdf.progress import (
    RunProgressState,
    create_progress,
    write_progress,
)
from origami_pdf.rendering import BOOK_ARTIFACT_NAME, BOOK_ROOT_DIR
from origami_pdf.rendering.audit import AuditCheck, AuditReport, AuditStatus
from origami_pdf.rendering.book import BookAuditArtifact
from origami_pdf.rendering.packet import PacketPageResult
from origami_pdf.run_coordinator import (
    CancellationToken,
    JobAlreadyRunning,
    JobState,
    JobStateConflict,
    RunCoordinator,
    RunJob,
    apply_retry_decision,
    classify_retry,
    initial_run_job,
    project_progress,
    read_retry_decision,
    read_run_job,
    run_job_path,
    run_retry_path,
    write_retry_decision,
    write_run_job,
)
from origami_pdf.run_request import (
    ModelSnapshot,
    RunRequest,
    default_run_request,
    read_run_request,
    run_request_path,
    write_run_request,
)
from origami_pdf.translation.models import (
    BilledResponse,
    FailedModelResponse,
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
    UsageMetadata,
)
from origami_pdf.translation.openrouter import (
    RegionReviewOutcome,
    TranslationReviewBatchResult,
)
from origami_pdf.translation.receipts import persist_failed_calls
from origami_pdf.translation.review import (
    TranslationReviewArtifact,
    TranslationReviewChunkArtifact,
    TranslationReviewChunkEvidence,
)
from origami_pdf.translation.scorecard import TranslationCriterion
from origami_pdf.translation.workflow import (
    TranslationArtifact,
    TranslationChunkEvidence,
)

DOCUMENT_ID = "a" * 64
REQUEST_ID = "b" * 64
NOW = datetime(2026, 8, 17, 12, 0, tzinfo=UTC)
LATER = NOW + timedelta(minutes=1)
PIPELINE_STAGES = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.PROOF,
)
NETWORK_STAGES = (
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.PROOF,
)


def _clock() -> datetime:
    return NOW


def _request(
    *,
    page_count: int = 1,
    requested_pages: tuple[int, ...] | None = None,
    dpi: int = 300,
) -> RunRequest:
    return default_run_request(
        document_id=DOCUMENT_ID,
        page_count=page_count,
        requested_pages=requested_pages,
        workflow=BookWorkflowConfig(
            dpi=dpi,
            reference_pages=(0,),
            allow_unpriced_model=True,
        ),
    )


def _spec(
    *,
    page_count: int = 1,
    stages: tuple[BookStage, ...] = (BookStage.RENDER,),
    config_nonce: str = "current",
    max_attempts: int = 3,
) -> FullBookRunSpec:
    return FullBookRunSpec(
        document_id=DOCUMENT_ID,
        source_sha256=DOCUMENT_ID,
        page_count=page_count,
        stages=stages,
        stage_configs=tuple(
            StageConfiguration(
                stage=stage,
                adapter_id=f"fixture-{stage.value}",
                config_sha256=hashlib.sha256(
                    f"{stage.value}:{config_nonce}".encode()
                ).hexdigest(),
            )
            for stage in stages
        ),
        reference_pages=(0,),
        max_attempts=max_attempts,
    )


def _complete_report(spec: FullBookRunSpec) -> FullBookRunReport:
    selected = spec.selected_pages
    return FullBookRunReport(
        document_id=spec.document_id,
        status=RunProgressState.COMPLETE,
        started_at=NOW,
        updated_at=LATER,
        page_count=spec.page_count,
        selected_pages=selected,
        completed_pages=selected,
        dispatched_stages=spec.stages,
    )


def _track_persisted_state(
    monkeypatch: pytest.MonkeyPatch, *states: JobState
) -> threading.Event:
    persisted = threading.Event()
    real_write = run_coordinator.write_run_job

    def tracked_write(path: str | Path, job: RunJob) -> bool:
        changed = real_write(path, job)
        if job.state in states:
            persisted.set()
        return changed

    monkeypatch.setattr(run_coordinator, "write_run_job", tracked_write)
    return persisted


def _ready_probe(*, blocked: bool = False, kind: str = "ready") -> SimpleNamespace:
    return SimpleNamespace(
        blocked=blocked,
        state=kind,
        message=None if not blocked else f"fixture {kind}",
        remedy=None if not blocked else "resolve the fixture prerequisite",
        dispatch_stages=PIPELINE_STAGES,
        pending_stages=NETWORK_STAGES if blocked else (),
    )


def test_initial_job_is_ready_and_persists_the_exact_page_selection(
    tmp_path: Path,
) -> None:
    request = _request(page_count=3, requested_pages=(2,))

    job = initial_run_job(request, clock=_clock)
    write_run_job(run_job_path(tmp_path), job)
    persisted = read_run_job(run_job_path(tmp_path))

    assert persisted.state is JobState.READY
    assert persisted.generation == 0
    assert persisted.request_sha256 == request.request_sha256()
    assert persisted.requested_pages == (2,)
    assert persisted.prerequisite_pages == (0,)
    assert persisted.selected_pages == (0, 2)
    assert persisted.labels_page(0) == "prerequisite"
    assert persisted.labels_page(2) == "requested"
    assert persisted.started_at is None
    assert persisted.finished_at is None
    assert persisted.stop_requested is False


def test_request_save_persists_hash_parity_and_rejects_an_active_job(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    request = _request()

    ready = coordinator.save_request(root, request)
    persisted_request = read_run_request(run_request_path(root))
    persisted_job = read_run_job(run_job_path(root))

    assert ready == persisted_job
    assert persisted_job.state is JobState.READY
    assert persisted_job.request_sha256 == persisted_request.request_sha256()

    replacement = _request(dpi=450)
    with pytest.raises(JobStateConflict, match="request changed"):
        coordinator.start(root, replacement)

    running = RunJob.model_validate(
        {
            **persisted_job.model_dump(),
            "state": JobState.RUNNING,
            "generation": 1,
            "updated_at": LATER,
            "started_at": NOW,
            "owner_pid": os.getpid(),
            "message": "fixture worker is active",
        }
    )
    write_run_job(run_job_path(root), running)

    with pytest.raises(JobAlreadyRunning, match="cannot be saved"):
        coordinator.save_request(root, replacement)

    assert read_run_request(run_request_path(root)) == persisted_request
    assert read_run_job(run_job_path(root)) == running


def test_start_rejects_a_stale_snapshot_saved_with_the_same_request_hash(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    request = _request()
    saved = request.model_copy(
        update={
            "model_snapshots": (
                ModelSnapshot(
                    model=request.workflow.translation_model,
                    route_available=False,
                    capability_verified=True,
                    source="https://openrouter.ai/api/v1/models",
                ),
            )
        }
    )
    assert saved.request_sha256() == request.request_sha256()

    coordinator = RunCoordinator(tmp_path, clock=_clock)
    ready = coordinator.save_request(root, saved)

    with pytest.raises(JobStateConflict, match="request changed"):
        coordinator.start(root, request)

    assert read_run_job(run_job_path(root)) == ready
    assert read_run_request(run_request_path(root)) == saved


def test_settlement_stays_live_and_progress_resume_serialize_behind_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    request = _request()
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    monkeypatch.setattr(
        run_coordinator, "probe_run_readiness", lambda root, request: _ready_probe()
    )
    monkeypatch.setattr(
        run_coordinator,
        "execute_book_run",
        lambda root, request, *, cancellation: {"status": "incomplete"},
    )

    settlement_entered = threading.Event()
    release_settlement = threading.Event()
    real_settle = coordinator._settle
    settlement_calls = 0

    def delayed_settle(*args: object, **kwargs: object) -> RunJob:
        nonlocal settlement_calls
        settlement_calls += 1
        if settlement_calls == 1:
            settlement_entered.set()
            assert release_settlement.wait(timeout=5)
        return real_settle(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(coordinator, "_settle", delayed_settle)
    first = coordinator.start(root, request)
    assert settlement_entered.wait(timeout=5)
    assert coordinator._live_run(root) is not None

    progress_started = threading.Event()
    resume_started = threading.Event()
    projected: list[run_coordinator.RunProgressProjection] = []
    resumed: list[RunJob] = []
    failures: list[BaseException] = []

    def read_progress() -> None:
        progress_started.set()
        try:
            projected.append(coordinator.progress(root))
        except BaseException as error:  # noqa: BLE001 - surface thread failures
            failures.append(error)

    def resume() -> None:
        resume_started.set()
        try:
            resumed.append(coordinator.resume(root, request))
        except BaseException as error:  # noqa: BLE001 - surface thread failures
            failures.append(error)

    progress_thread = threading.Thread(target=read_progress)
    resume_thread = threading.Thread(target=resume)
    progress_thread.start()
    resume_thread.start()
    assert progress_started.wait(timeout=5)
    assert resume_started.wait(timeout=5)
    release_settlement.set()
    progress_thread.join(timeout=5)
    resume_thread.join(timeout=5)
    coordinator.shutdown(timeout=5)

    assert failures == []
    assert len(projected) == 1
    assert len(resumed) == 1
    assert resumed[0].generation == first.generation + 1
    assert projected[0].job.generation in {first.generation, resumed[0].generation}
    assert projected[0].job.state is not JobState.COMPLETE
    assert read_run_job(run_job_path(root)).state is not JobState.COMPLETE


def test_late_settlement_never_overwrites_a_newer_generation_or_request(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    original_request = _request()
    original_ready = initial_run_job(original_request, clock=_clock)
    original_running = RunJob.model_validate(
        {
            **original_ready.model_dump(),
            "state": JobState.RUNNING,
            "generation": 1,
            "updated_at": LATER,
            "started_at": NOW,
            "owner_pid": os.getpid(),
            "message": "old generation",
        }
    )
    coordinator = RunCoordinator(tmp_path, clock=lambda: LATER)

    newer_generation = RunJob.model_validate(
        {
            **original_running.model_dump(),
            "generation": 2,
            "message": "newer generation",
        }
    )
    write_run_request(run_request_path(root), original_request)
    write_run_job(run_job_path(root), newer_generation)
    returned_generation = coordinator._settle(
        root,
        original_running,
        summary={"status": "complete"},
        failure=None,
        cancelled=False,
    )
    assert returned_generation == newer_generation
    assert read_run_job(run_job_path(root)) == newer_generation

    newer_request = _request(dpi=450)
    newer_ready = initial_run_job(newer_request, clock=lambda: LATER)
    newer_request_job = RunJob.model_validate(
        {
            **newer_ready.model_dump(),
            "state": JobState.RUNNING,
            "generation": original_running.generation,
            "started_at": LATER,
            "owner_pid": os.getpid(),
            "message": "newer request",
        }
    )
    write_run_request(run_request_path(root), newer_request)
    write_run_job(run_job_path(root), newer_request_job)
    returned_request = coordinator._settle(
        root,
        original_running,
        summary={"status": "complete"},
        failure=None,
        cancelled=False,
    )

    assert returned_request == newer_request_job
    assert read_run_job(run_job_path(root)) == newer_request_job
    assert read_run_request(run_request_path(root)) == newer_request


@pytest.mark.parametrize(
    ("status", "expected"),
    (
        ("pass", JobState.COMPLETE),
        ("blocked", JobState.NEEDS_REVIEW),
        ("failed", JobState.FAILED),
    ),
)
def test_finalization_result_controls_coordinator_settlement(
    status: str, expected: JobState
) -> None:
    payload: dict[str, object] = {
        "status": status,
        "stage_blockers": ["proof"] if status == "blocked" else [],
        "blocking_findings": [],
        "blocking_checks": [],
        "error": "output write failed" if status == "failed" else None,
    }

    projected = run_coordinator._finalization_state_from_summary(
        {"finalization_result": payload}
    )

    assert projected is not None
    assert projected[0] is expected


def test_cooperative_stop_settles_as_stopped_without_false_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    request = _request()
    entered = threading.Event()
    release = threading.Event()
    stopped = _track_persisted_state(monkeypatch, JobState.STOPPED)
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    monkeypatch.setattr(
        run_coordinator, "probe_run_readiness", lambda root, request: _ready_probe()
    )

    def execute(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, object]:
        entered.set()
        release.wait(timeout=5)
        return {"status": "complete", "finalized": True}

    monkeypatch.setattr(run_coordinator, "execute_book_run", execute)

    started = coordinator.start(root, request)
    assert entered.wait(timeout=5)
    stopping = coordinator.stop(root)
    release.set()
    assert stopped.wait(timeout=5)
    coordinator.shutdown(timeout=5)
    settled = read_run_job(run_job_path(root))

    assert started.state is JobState.RUNNING
    assert stopping.state is JobState.STOPPING
    assert stopping.stop_requested is True
    assert settled.state is JobState.STOPPED
    assert settled.stop_requested is True
    assert settled.finished_at is not None
    assert settled.state is not JobState.COMPLETE
    assert "resume continues" in (settled.message or "")


def test_restart_reconciles_orphaned_running_job_to_stopped_even_with_complete_report(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    request = _request()
    initial = initial_run_job(request, clock=_clock)
    running = RunJob.model_validate(
        {
            **initial.model_dump(),
            "state": JobState.RUNNING,
            "generation": 1,
            "updated_at": LATER,
            "started_at": NOW,
            "owner_pid": os.getpid(),
            "message": "worker was running before restart",
        }
    )
    spec = _spec()
    write_run_job(run_job_path(root), running)
    atomic_write_json(root / REPORT_ARTIFACT_NAME, _complete_report(spec))

    reconciled = RunCoordinator(tmp_path, clock=lambda: LATER).job(root)
    persisted = read_run_job(run_job_path(root))

    assert reconciled == persisted
    assert persisted.state is JobState.STOPPED
    assert persisted.state is not JobState.COMPLETE
    assert persisted.finished_at == LATER
    assert persisted.cutoff is not None
    assert persisted.cutoff.report_status is RunProgressState.COMPLETE
    assert persisted.cutoff.cancelled is False
    assert "interrupted before completion" in (persisted.message or "")


@pytest.mark.parametrize(
    ("readiness_state", "job_state"),
    [
        ("blocked_credentials", JobState.BLOCKED_CREDENTIALS),
        ("blocked_glossary", JobState.BLOCKED_GLOSSARY),
        ("blocked_route", JobState.BLOCKED_ROUTE),
    ],
)
def test_prerequisite_blocks_preserve_pending_network_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readiness_state: str,
    job_state: JobState,
) -> None:
    root = tmp_path / readiness_state
    root.mkdir()
    request = _request()
    spec = _spec(stages=PIPELINE_STAGES)
    settled = _track_persisted_state(monkeypatch, job_state)
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    probe = _ready_probe(blocked=True, kind=readiness_state)
    monkeypatch.setattr(
        run_coordinator, "probe_run_readiness", lambda root, request: probe
    )

    def execute(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, object]:
        write_ledger(root / LEDGER_ARTIFACT_NAME, create_ledger(spec, clock=_clock))
        return {
            "status": readiness_state,
            "blocked": {
                "kind": readiness_state,
                "message": probe.message,
                "remedy": probe.remedy,
                "pending_stages": [stage.value for stage in NETWORK_STAGES],
            },
        }

    monkeypatch.setattr(run_coordinator, "execute_book_run", execute)

    dispatched = coordinator.start(root, request)
    assert settled.wait(timeout=5)
    coordinator.shutdown(timeout=5)
    job = read_run_job(run_job_path(root))
    ledger = read_ledger(root / LEDGER_ARTIFACT_NAME)
    network_entries = [
        entry
        for page in ledger.pages
        for entry in page.stages
        if entry.stage in NETWORK_STAGES
    ]

    assert dispatched.state is JobState.RUNNING
    assert dispatched.blocked is not None
    assert dispatched.blocked.kind is job_state
    assert job.state is job_state
    assert job.blocked is not None
    assert job.blocked.pending_stages == NETWORK_STAGES
    assert network_entries
    assert all(entry.state is StageState.PENDING for entry in network_entries)
    assert all(entry.attempts == 0 for entry in network_entries)


def test_retry_decision_is_explicit_bounded_and_refuses_final_invariants(
    tmp_path: Path,
) -> None:
    spec = _spec(page_count=2, max_attempts=3)
    config_identity = stage_config_identity(spec, BookStage.RENDER)
    retryable = StageEntry(
        stage=BookStage.RENDER,
        state=StageState.FAILED,
        attempts=2,
        updated_at=NOW,
        input_identity=page_input_identity(spec, 0),
        config_identity=config_identity,
        detail="provider response could not be decoded",
        retryable=True,
    )
    final_invariant = StageEntry(
        stage=BookStage.RENDER,
        state=StageState.FAILED,
        attempts=3,
        updated_at=NOW,
        input_identity=page_input_identity(spec, 1),
        config_identity=config_identity,
        detail="persisted output hash does not match",
        retryable=False,
    )
    ledger = FullBookLedger(
        spec=spec,
        started_at=NOW,
        updated_at=NOW,
        pages=(
            PageLedger(page_index=0, stages=(retryable,)),
            PageLedger(page_index=1, stages=(final_invariant,)),
        ),
    )

    decision = classify_retry(
        ledger,
        spec,
        reviewer_reason="retry only transient provider work",
        request_sha256=REQUEST_ID,
        decision_index=1,
        clock=_clock,
    )
    write_retry_decision(run_retry_path(tmp_path), decision)
    persisted = read_retry_decision(run_retry_path(tmp_path))
    reset = apply_retry_decision(ledger, persisted, clock=lambda: LATER)

    assert persisted.attempt_allowance == spec.max_attempts
    assert persisted.reviewer_reason == "retry only transient provider work"
    assert [entry.classification for entry in persisted.entries] == [
        "retryable",
        "final_invariant",
    ]
    assert [entry.prior_attempts for entry in persisted.entries] == [2, 3]
    assert [entry.reset for entry in persisted.entries] == [True, False]
    assert reset.pages[0].stages[0].state is StageState.PENDING
    assert reset.pages[0].stages[0].attempts == 0
    assert reset.pages[1].stages[0] == final_invariant


@pytest.mark.parametrize("operation", ["start", "resume"])
def test_start_and_resume_reset_changed_config_failures_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    root = tmp_path / operation
    root.mkdir()
    old_spec = _spec(config_nonce="old")
    current_spec = _spec(config_nonce="current")
    failed = StageEntry(
        stage=BookStage.RENDER,
        state=StageState.FAILED,
        attempts=3,
        updated_at=NOW,
        input_identity=page_input_identity(old_spec, 0),
        config_identity=stage_config_identity(old_spec, BookStage.RENDER),
        detail="old settings exhausted this stage",
        retryable=False,
    )
    write_ledger(
        root / LEDGER_ARTIFACT_NAME,
        FullBookLedger(
            spec=old_spec,
            started_at=NOW,
            updated_at=NOW,
            pages=(PageLedger(page_index=0, stages=(failed,)),),
        ),
    )
    request = _request(dpi=450)
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    coordinator.save_request(root, request)
    monkeypatch.setattr(
        run_coordinator, "resolve_run_binding", lambda root, request: object()
    )
    monkeypatch.setattr(
        run_coordinator,
        "build_run_spec",
        lambda request, binding: current_spec,
    )
    monkeypatch.setattr(
        run_coordinator, "probe_run_readiness", lambda root, request: _ready_probe()
    )
    entered = threading.Event()
    release = threading.Event()

    def execute(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, str]:
        entered.set()
        assert release.wait(timeout=5)
        return {"status": "incomplete"}

    monkeypatch.setattr(run_coordinator, "execute_book_run", execute)
    dispatched = getattr(coordinator, operation)(root, request)
    assert entered.wait(timeout=5)

    try:
        projection = coordinator.progress(root)
        render = next(
            stage for stage in projection.stages if stage.stage is BookStage.RENDER
        )
        reset = read_ledger(root / LEDGER_ARTIFACT_NAME).pages[0].stages[0]
        decision = read_retry_decision(run_retry_path(root))

        assert dispatched.state is JobState.RUNNING
        assert render.counts.pending == 1
        assert render.counts.failed == 0
        assert reset.state is StageState.PENDING
        assert reset.attempts == 0
        assert decision.entries[0].classification == "invalidated_config"
        assert decision.entries[0].reset is True
        assert dispatched.retry_artifact == run_coordinator.RETRY_ARTIFACT_NAME
    finally:
        release.set()
        coordinator.shutdown(timeout=5)


def test_start_preserves_same_config_nonretryable_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    spec = _spec()
    failed = StageEntry(
        stage=BookStage.RENDER,
        state=StageState.FAILED,
        attempts=3,
        updated_at=NOW,
        input_identity=page_input_identity(spec, 0),
        config_identity=stage_config_identity(spec, BookStage.RENDER),
        detail="final output invariant failed",
        retryable=False,
    )
    ledger = FullBookLedger(
        spec=spec,
        started_at=NOW,
        updated_at=NOW,
        pages=(PageLedger(page_index=0, stages=(failed,)),),
    )
    write_ledger(root / LEDGER_ARTIFACT_NAME, ledger)
    request = _request()
    coordinator = RunCoordinator(tmp_path, clock=_clock)
    coordinator.save_request(root, request)
    monkeypatch.setattr(
        run_coordinator, "resolve_run_binding", lambda root, request: object()
    )
    monkeypatch.setattr(
        run_coordinator, "build_run_spec", lambda request, binding: spec
    )
    monkeypatch.setattr(
        run_coordinator, "probe_run_readiness", lambda root, request: _ready_probe()
    )
    entered = threading.Event()
    release = threading.Event()

    def execute(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, str]:
        entered.set()
        assert release.wait(timeout=5)
        return {"status": "incomplete"}

    monkeypatch.setattr(run_coordinator, "execute_book_run", execute)
    coordinator.start(root, request)
    assert entered.wait(timeout=5)

    try:
        projection = coordinator.progress(root)
        render = next(
            stage for stage in projection.stages if stage.stage is BookStage.RENDER
        )
        persisted = read_ledger(root / LEDGER_ARTIFACT_NAME).pages[0].stages[0]
        decision = read_retry_decision(run_retry_path(root))

        assert render.counts.failed == 1
        assert render.counts.pending == 0
        assert persisted == failed
        assert decision.entries[0].classification == "final_invariant"
        assert decision.entries[0].reset is False
    finally:
        release.set()
        coordinator.shutdown(timeout=5)


def test_active_progress_elapsed_time_advances_from_the_injected_clock(
    tmp_path: Path,
) -> None:
    persisted = create_progress(DOCUMENT_ID, (0,), clock=_clock)
    persisted = persisted.model_copy(update={"updated_at": NOW + timedelta(seconds=5)})
    write_progress(tmp_path / "progress.json", persisted)
    ready = initial_run_job(_request(), clock=_clock)
    running = RunJob.model_validate(
        {
            **ready.model_dump(),
            "state": JobState.RUNNING,
            "generation": 1,
            "started_at": NOW + timedelta(seconds=7),
            "updated_at": NOW + timedelta(seconds=7),
            "owner_pid": os.getpid(),
        }
    )

    first = project_progress(
        tmp_path, running, clock=lambda: NOW + timedelta(seconds=10)
    )
    second = project_progress(
        tmp_path, running, clock=lambda: NOW + timedelta(seconds=25)
    )
    settled = RunJob.model_validate(
        {
            **running.model_dump(),
            "state": JobState.FAILED,
            "updated_at": LATER,
            "finished_at": LATER,
            "message": "fixture failure",
        }
    )
    final = project_progress(
        tmp_path, settled, clock=lambda: NOW + timedelta(minutes=10)
    )

    assert first.usage.elapsed_seconds == pytest.approx(3.0)
    assert second.usage.elapsed_seconds == pytest.approx(18.0)
    assert second.usage.updated_at == NOW + timedelta(seconds=25)
    assert final.usage.elapsed_seconds == pytest.approx(5.0)
    assert final.usage.updated_at == NOW + timedelta(seconds=5)


def test_active_provider_call_explains_why_a_stop_is_still_waiting(
    tmp_path: Path,
) -> None:
    token = CancellationToken(clock=lambda: NOW)
    ready = initial_run_job(_request(), clock=_clock)
    stopping = RunJob.model_validate(
        {
            **ready.model_dump(),
            "state": JobState.STOPPING,
            "generation": 1,
            "started_at": NOW,
            "updated_at": NOW,
            "stop_requested": True,
            "owner_pid": os.getpid(),
        }
    )

    with token.provider_call(
        stage=BookStage.TRANSLATE,
        page_index=12,
        chunk_index=1,
        chunk_count=2,
        model="fixture/slow-model",
        region_count=7,
    ):
        token.cancel()
        projection = project_progress(
            tmp_path,
            stopping,
            clock=lambda: LATER,
            active_provider_calls=token.active_provider_calls(),
        )

        assert projection.active_provider_calls == (
            run_coordinator.ActiveProviderCall(
                stage=BookStage.TRANSLATE,
                page_index=12,
                chunk_index=1,
                chunk_count=2,
                model="fixture/slow-model",
                region_count=7,
                started_at=NOW,
            ),
        )
        assert token.cancelled is True

    assert token.active_provider_calls() == ()


CORRECTIVE_STAGES = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.VISION_CORRECT,
    BookStage.PROOF,
)
CORRECTIVE_DETAIL = (
    "corrective semantic re-review exhausted 4 bounded attempt(s) without a "
    "valid model response; 1 region(s) remain unresolved in the retained "
    "semantic review: TranslationSchemaError: Structured review omitted "
    "preserve tokens for region p0001-r0001: ['IN']"
)
REVISE_DETAIL = "4 region(s) remain unresolved after revise"


def _projected_entry(
    spec: FullBookRunSpec,
    page_index: int,
    stage: BookStage,
    state: StageState,
    *,
    detail: str | None = None,
) -> StageEntry:
    attempted = state is not StageState.PENDING
    settled = state in {StageState.COMPLETE, StageState.NEEDS_REVIEW}
    artifact = f"fixture/{stage.value}/p{page_index + 1:04d}.json" if settled else None
    return StageEntry(
        stage=stage,
        state=state,
        attempts=1 if attempted else 0,
        updated_at=NOW,
        input_identity=page_input_identity(spec, page_index) if attempted else None,
        config_identity=stage_config_identity(spec, stage) if attempted else None,
        output_artifact=artifact,
        output_sha256=(
            None if artifact is None else hashlib.sha256(artifact.encode()).hexdigest()
        ),
        detail=detail,
    )


def test_page_projection_reports_the_corrective_outcome_over_its_revise_review(
    tmp_path: Path,
) -> None:
    """A corrective failure is the page's reason, not the review that caused it.

    Corrective vision is dispatched precisely because the revise stage could not
    settle a page, so the revise review is always present beside the corrective
    outcome. Projecting the earliest unsettled stage therefore reported the
    milder review and hid the exact corrective failure from the workbench, even
    though the job itself had failed. The page must report the most severe
    outcome it still owes, exactly once.
    """

    spec = _spec(page_count=3, stages=CORRECTIVE_STAGES)
    settled = (BookStage.RENDER, BookStage.OCR, BookStage.TRANSLATE)
    exhausted = PageLedger(
        page_index=0,
        stages=(
            *(
                _projected_entry(spec, 0, stage, StageState.COMPLETE)
                for stage in settled
            ),
            _projected_entry(
                spec, 0, BookStage.REVISE, StageState.NEEDS_REVIEW, detail=REVISE_DETAIL
            ),
            _projected_entry(
                spec,
                0,
                BookStage.VISION_CORRECT,
                StageState.FAILED,
                detail=CORRECTIVE_DETAIL,
            ),
            _projected_entry(spec, 0, BookStage.PROOF, StageState.PENDING),
        ),
    )
    awaiting_correction = PageLedger(
        page_index=1,
        stages=(
            *(
                _projected_entry(spec, 1, stage, StageState.COMPLETE)
                for stage in settled
            ),
            _projected_entry(
                spec, 1, BookStage.REVISE, StageState.NEEDS_REVIEW, detail=REVISE_DETAIL
            ),
            _projected_entry(spec, 1, BookStage.VISION_CORRECT, StageState.PENDING),
            _projected_entry(spec, 1, BookStage.PROOF, StageState.PENDING),
        ),
    )
    accepted = PageLedger(
        page_index=2,
        stages=tuple(
            _projected_entry(spec, 2, stage, StageState.COMPLETE)
            for stage in CORRECTIVE_STAGES
        ),
    )
    write_ledger(
        tmp_path / LEDGER_ARTIFACT_NAME,
        FullBookLedger(
            spec=spec,
            started_at=NOW,
            updated_at=NOW,
            pages=(exhausted, awaiting_correction, accepted),
        ),
    )
    job = initial_run_job(_request(page_count=3), clock=_clock)

    pages = project_progress(tmp_path, job).pages

    # One projected state per selected page: the corrective failure supersedes
    # the revise review instead of being reported beside it.
    assert [page.page_index for page in pages] == [0, 1, 2]
    assert [page.state for page in pages] == ["failed", "needs_review", "complete"]
    assert [page.detail for page in pages].count(REVISE_DETAIL) == 1
    assert pages[0].stage is BookStage.VISION_CORRECT
    assert pages[0].detail == CORRECTIVE_DETAIL
    assert pages[0].output_artifact is None
    # A page whose corrective stage has not run still owes its revise review.
    assert pages[1].stage is BookStage.REVISE
    assert pages[1].detail == REVISE_DETAIL
    assert pages[2].stage is None
    assert pages[2].detail is None


def _retry_entry(
    spec: FullBookRunSpec,
    page_index: int,
    stage: BookStage,
    attempts: int,
    *,
    failed: bool = False,
) -> StageEntry:
    common = {
        "stage": stage,
        "attempts": attempts,
        "updated_at": LATER,
        "input_identity": page_input_identity(spec, page_index),
        "config_identity": stage_config_identity(spec, stage),
    }
    if failed:
        return StageEntry(
            **common,
            state=StageState.FAILED,
            detail="fixture batch failure",
            retryable=True,
        )
    return StageEntry(
        **common,
        state=StageState.COMPLETE,
        output_artifact=f"fixture/{stage.value}/p{page_index + 1:04d}.json",
        output_sha256=hashlib.sha256(
            f"{stage.value}:{page_index}:{attempts}".encode()
        ).hexdigest(),
    )


def _retry_ledger(
    translation_attempts: tuple[int, ...],
    *,
    ocr_attempts: tuple[int, ...] | None = None,
    failed_translation_pages: frozenset[int] = frozenset(),
) -> FullBookLedger:
    stages = (
        (BookStage.OCR, BookStage.TRANSLATE)
        if ocr_attempts is not None
        else (BookStage.TRANSLATE,)
    )
    spec = _spec(page_count=len(translation_attempts), stages=stages)
    if ocr_attempts is not None:
        assert len(ocr_attempts) == spec.page_count
    pages = []
    for page_index, attempts in enumerate(translation_attempts):
        entries = []
        if ocr_attempts is not None:
            entries.append(
                _retry_entry(
                    spec,
                    page_index,
                    BookStage.OCR,
                    ocr_attempts[page_index],
                )
            )
        entries.append(
            _retry_entry(
                spec,
                page_index,
                BookStage.TRANSLATE,
                attempts,
                failed=page_index in failed_translation_pages,
            )
        )
        pages.append(PageLedger(page_index=page_index, stages=tuple(entries)))
    return FullBookLedger(
        spec=spec,
        started_at=NOW,
        updated_at=LATER,
        pages=tuple(pages),
    )


def _retry_manifest(
    ledger: FullBookLedger,
    *,
    document_id: str | None = None,
    config_sha256: str | None = None,
    stage: BookStage = BookStage.TRANSLATE,
) -> BookBatchManifest:
    return BookBatchManifest(
        stage=stage,
        status="failed",
        document_id=document_id or ledger.spec.document_id,
        config_sha256=(
            config_sha256
            or ledger.spec.stage_configuration(BookStage.TRANSLATE).config_sha256
        ),
        model="fixture/model",
        prompt_version="fixture-prompt-v1",
        zdr=True,
        glossary_version="fixture-glossary-v1",
        glossary_identity="e" * 64,
        requested_pages=tuple(range(ledger.spec.page_count)),
        failures=(
            BookBatchFailure(
                page_index=None,
                error_type="FixtureBatchError",
                detail="fixture batch stopped",
                retryable=True,
            ),
        ),
    )


def _project_retry_usage(
    root: Path,
    ledger: FullBookLedger,
    manifest: BookBatchManifest | None,
) -> run_coordinator.RunUsage:
    write_ledger(root / LEDGER_ARTIFACT_NAME, ledger)
    if manifest is not None:
        atomic_write_json(
            book_translation_dir(root) / BOOK_TRANSLATION_MANIFEST_NAME,
            manifest,
        )
    job = initial_run_job(_request(page_count=ledger.spec.page_count), clock=_clock)
    return project_progress(root, job).usage


def test_manifest_backed_thirteen_page_batch_projects_two_retries(
    tmp_path: Path,
) -> None:
    ledger = _retry_ledger((3,) * 13)

    usage = _project_retry_usage(tmp_path, ledger, _retry_manifest(ledger))

    assert usage.retries == 2
    assert (
        sum(
            entry.attempts
            for page in ledger.pages
            for entry in page.stages
            if entry.stage is BookStage.TRANSLATE
        )
        == 39
    )


def test_independent_ocr_retries_add_to_shared_batch_epoch(
    tmp_path: Path,
) -> None:
    ledger = _retry_ledger((3,) * 13, ocr_attempts=(3,) + (1,) * 12)

    usage = _project_retry_usage(tmp_path, ledger, _retry_manifest(ledger))

    assert usage.retries == 4


def test_manifest_backed_batch_uses_maximum_mixed_page_retry(
    tmp_path: Path,
) -> None:
    ledger = _retry_ledger(
        (2, 4, 3),
        failed_translation_pages=frozenset({1}),
    )

    usage = _project_retry_usage(tmp_path, ledger, _retry_manifest(ledger))

    assert usage.retries == 3


@pytest.mark.parametrize(
    "manifest_kind",
    (
        "none",
        "stale_config",
        "stale_entry_identity",
        "wrong_document",
        "wrong_stage",
    ),
)
def test_unmatched_batch_manifest_retains_per_page_retry_sum(
    tmp_path: Path,
    manifest_kind: str,
) -> None:
    ledger = _retry_ledger((3, 3, 3))
    if manifest_kind == "none":
        manifest = None
    elif manifest_kind == "stale_config":
        manifest = _retry_manifest(ledger, config_sha256="f" * 64)
    elif manifest_kind == "stale_entry_identity":
        first_page = ledger.pages[0]
        stale_entry = first_page.stages[0].model_copy(
            update={"config_identity": "f" * 64}
        )
        ledger = ledger.model_copy(
            update={
                "pages": (
                    first_page.model_copy(update={"stages": (stale_entry,)}),
                    *ledger.pages[1:],
                )
            }
        )
        manifest = _retry_manifest(ledger)
    elif manifest_kind == "wrong_document":
        manifest = _retry_manifest(ledger, document_id="b" * 64)
    else:
        manifest = _retry_manifest(ledger, stage=BookStage.REVISE)

    usage = _project_retry_usage(tmp_path, ledger, manifest)

    assert usage.retries == 6


def test_progress_projects_complete_persisted_translation_usage(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    translation_dir = book_translation_dir(root)
    translation_dir.mkdir(parents=True)
    provenance = TranslatorProvenance(
        requested_model="fixture/model",
        resolved_model="fixture/model",
        provider="fixture-provider",
        prompt_version="fixture-prompt-v1",
    )
    region_id = "p0001-r0001"
    artifact = TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256="c" * 64,
        request_sha256=REQUEST_ID,
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-prompt-v1",
        page_index=0,
        source_region_ids=[region_id],
        result=TranslationBatchResult(
            requested_region_ids=[region_id],
            results=[
                TranslationResult(
                    region_id=region_id,
                    source_text="折る",
                    english="Fold.",
                    glossary_terms=[],
                    preserve_tokens=[],
                    confidence="high",
                    ambiguities=[],
                    needs_review=False,
                    review_reason=None,
                    translator=provenance,
                )
            ],
            provenance=provenance,
            usage=UsageMetadata(
                requests=2,
                prompt_tokens=101,
                completion_tokens=37,
                reasoning_tokens=11,
                total_tokens=138,
            ),
            cost=0.01,
        ),
    )
    artifact_path = translation_dir / "p0001.translation.json"
    atomic_write_json(artifact_path, artifact)
    artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    manifest = BookBatchManifest(
        stage=BookStage.TRANSLATE,
        status="complete",
        document_id=DOCUMENT_ID,
        config_sha256="d" * 64,
        model="fixture/model",
        prompt_version="fixture-prompt-v1",
        zdr=True,
        glossary_version="fixture-glossary-v1",
        glossary_identity="e" * 64,
        requested_pages=(0,),
        pages=(
            BookBatchPage(
                page_index=0,
                artifact=artifact_path.relative_to(root).as_posix(),
                artifact_sha256=artifact_sha256,
                request_sha256=REQUEST_ID,
                cache_hit=False,
                estimated_cost=0.02,
                actual_cost=0.01,
                needs_review=0,
            ),
        ),
        cache_hits=0,
        estimated_cost=0.02,
        actual_cost=0.01,
    )
    atomic_write_json(
        translation_dir / BOOK_TRANSLATION_MANIFEST_NAME,
        manifest,
    )

    usage = project_progress(root, initial_run_job(_request(), clock=_clock)).usage

    # A page artifact written before per-chunk evidence existed still proves one
    # paid page request, and it is counted exactly once.
    assert usage.totals.receipts == 1
    assert usage.totals.requests == 2
    assert usage.totals.prompt_tokens == 101
    assert usage.totals.completion_tokens == 37
    assert usage.totals.reasoning_tokens == 11
    assert usage.totals.total_tokens == 138
    assert usage.cache_hits == 0
    assert usage.estimated_cost == pytest.approx(0.02)
    assert usage.totals.measured_cost == pytest.approx(0.01)
    assert usage.totals.unestimated_receipts == 1
    assert usage.totals.estimated_cost == 0.0
    assert [receipt.source for receipt in usage.receipts] == ["page_evidence"]


#: The seven clean-room translation responses that were paid for before the
#: route disappeared: (prompt, completion, reasoning, total, measured cost).
CLEAN_ROOM_TRANSLATIONS: tuple[tuple[int, int, int, int, float], ...] = (
    (1765, 1385, 1143, 3150, 0.0012698),
    (2416, 917, 780, 3333, 0.000508984),
    (2880, 8610, 7586, 11490, 0.0126324),
    (2380, 1144, 561, 3524, 0.00130704),
    (2691, 1517, 1213, 4208, 0.000715484),
    (2121, 1434, 978, 3555, 0.00069846),
    (2193, 2995, 2745, 5188, 0.004809264),
)
#: The one review response the same run paid for before the stop was observed.
CLEAN_ROOM_REVIEW = (6708, 4019, 3326, 10727, 0.00163436, 0.01256164)
PROVENANCE = TranslatorProvenance(
    requested_model="fixture/model",
    resolved_model="fixture/model",
    provider="fixture-provider",
    prompt_version="fixture-prompt-v1",
)
REVIEW_PROVENANCE = TranslatorProvenance(
    requested_model="fixture/model",
    resolved_model="fixture/model",
    provider="fixture-provider",
    prompt_version="fixture-review-v1",
)
REVIEW_CRITERIA = (
    "source_meaning_preserved",
    "fold_type_and_direction",
    "reference_point_or_edge",
    "layer_repetition_and_symmetry",
    "measurements_and_labels_preserved",
    "terminology_consistency",
    "natural_concise_english",
    "safe_region_length",
)


def _chunk_sha(page_index: int, chunk_index: int) -> str:
    return hashlib.sha256(f"chunk-{page_index}-{chunk_index}".encode()).hexdigest()


def _translation_usage(record: tuple[int, int, int, int, float]) -> UsageMetadata:
    prompt, completion, reasoning, total, _ = record
    return UsageMetadata(
        requests=1,
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        total_tokens=total,
    )


def _translation_result(page_index: int, cost: float) -> TranslationBatchResult:
    region_id = f"p{page_index + 1:04d}-r0001"
    return TranslationBatchResult(
        requested_region_ids=[region_id],
        results=[
            TranslationResult(
                region_id=region_id,
                source_text="折る",
                english="Fold.",
                glossary_terms=[],
                preserve_tokens=[],
                confidence="high",
                ambiguities=[],
                needs_review=False,
                review_reason=None,
                translator=PROVENANCE,
            )
        ],
        provenance=PROVENANCE,
        usage=_translation_usage(CLEAN_ROOM_TRANSLATIONS[page_index]),
        cost=cost,
    )


def _write_clean_room_translations(
    root: Path, *, estimated_cost: float | None = None
) -> BookBatchManifest:
    """Persist seven settled translations plus the failed page's batch manifest."""

    directory = book_translation_dir(root)
    directory.mkdir(parents=True, exist_ok=True)
    pages: list[BookBatchPage] = []
    for page_index, record in enumerate(CLEAN_ROOM_TRANSLATIONS):
        cost = record[4]
        result = _translation_result(page_index, cost)
        artifact = TranslationArtifact(
            document_id=DOCUMENT_ID,
            source_image_sha256=f"{page_index + 1:064x}",
            request_sha256=f"{page_index + 1:064d}",
            zdr=True,
            model="fixture/model",
            prompt_version="fixture-prompt-v1",
            page_index=page_index,
            source_region_ids=list(result.requested_region_ids),
            chunk_evidence=[
                TranslationChunkEvidence(
                    chunk_index=0,
                    chunk_count=1,
                    request_sha256=_chunk_sha(page_index, 0),
                    source_region_ids=list(result.requested_region_ids),
                    provenance=PROVENANCE,
                    usage=result.usage,
                    estimated_cost=estimated_cost,
                    cost=cost,
                )
            ],
            result=result,
        )
        path = directory / f"p{page_index + 1:04d}.translation.json"
        atomic_write_json(path, artifact)
        pages.append(
            BookBatchPage(
                page_index=page_index,
                artifact=path.relative_to(root).as_posix(),
                artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                request_sha256=artifact.request_sha256,
                needs_review=0,
                recovered=True,
            )
        )
    manifest = BookBatchManifest(
        stage=BookStage.TRANSLATE,
        status="partial",
        document_id=DOCUMENT_ID,
        config_sha256="d" * 64,
        model="fixture/model",
        prompt_version="fixture-prompt-v1",
        zdr=True,
        glossary_version="fixture-glossary-v1",
        glossary_identity="e" * 64,
        requested_pages=tuple(range(len(CLEAN_ROOM_TRANSLATIONS) + 1)),
        pages=tuple(pages),
        failures=(
            BookBatchFailure(
                error_type="TranslationRouteUnavailableError",
                detail="No endpoints found that can handle the requested parameters",
                retryable=True,
            ),
        ),
    )
    atomic_write_json(directory / BOOK_TRANSLATION_MANIFEST_NAME, manifest)
    return manifest


def _review_chunk_artifact(
    page_index: int, *, chunk_index: int = 0
) -> TranslationReviewChunkArtifact:
    prompt, completion, reasoning, total, cost, estimate = CLEAN_ROOM_REVIEW
    region_id = f"p{page_index + 1:04d}-r0001"
    criteria = {name: TranslationCriterion(status="pass") for name in REVIEW_CRITERIA}
    return TranslationReviewChunkArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=f"{page_index + 1:064x}",
        source_request_sha256=f"{page_index + 1:064d}",
        chunk_request_sha256=_chunk_sha(1000 + page_index, chunk_index),
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-review-v1",
        page_index=page_index,
        chunk_index=chunk_index,
        chunk_count=1,
        max_regions_per_review_request=8,
        source_region_ids=[region_id],
        estimated_cost=estimate,
        reviewed_at=NOW,
        result=TranslationReviewBatchResult(
            requested_region_ids=[region_id],
            outcomes=[
                RegionReviewOutcome(
                    region_id=region_id,
                    critical_errors=[],
                    disposition="accepted",
                    corrected_english=None,
                    severity="info",
                    category="semantic",
                    rationale=None,
                    notes=None,
                    **criteria,
                )
            ],
            provenance=REVIEW_PROVENANCE,
            usage=UsageMetadata(
                requests=3,
                prompt_tokens=prompt,
                completion_tokens=completion,
                reasoning_tokens=reasoning,
                total_tokens=total,
            ),
            cost=cost,
        ),
    )


def _write_review_chunk(root: Path, page_index: int) -> TranslationReviewChunkArtifact:
    """Persist one paid review chunk whose page never merged into an artifact."""

    chunk = _review_chunk_artifact(page_index)
    path = (
        book_review_dir(root)
        / ".chunks"
        / f"p{page_index + 1:04d}"
        / "c0001.review.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, chunk)
    return chunk


def _clean_room_usage(root: Path, *, page_count: int = 8) -> run_coordinator.RunUsage:
    job = initial_run_job(_request(page_count=page_count), clock=_clock)
    return project_progress(root, job).usage


def test_failed_batch_still_projects_every_paid_sibling_translation(
    tmp_path: Path,
) -> None:
    """The retained clean-room evidence must project exactly what it paid for.

    Seven pages settled and the eighth failed on a route that disappeared, so
    the batch recorded no aggregate cost. The receipts reconstructed from the
    settled pages' own chunk evidence are the only accounting, and they must be
    counted exactly once.
    """

    root = tmp_path / "clean-room"
    _write_clean_room_translations(root)

    usage = _clean_room_usage(root)
    translate = {entry.stage: entry.totals for entry in usage.stage_totals}

    assert usage.totals.receipts == 7
    assert usage.totals.requests == 7
    assert usage.totals.prompt_tokens == 16446
    assert usage.totals.completion_tokens == 18002
    assert usage.totals.reasoning_tokens == 15006
    assert usage.totals.total_tokens == 34448
    assert usage.totals.measured_cost == pytest.approx(0.021941432, abs=1e-12)
    assert usage.totals.max_receipt_cost == pytest.approx(0.0126324, abs=1e-12)
    assert usage.totals.rejected_receipts == 0
    assert translate[BookStage.TRANSLATE].measured_cost == pytest.approx(
        0.021941432, abs=1e-12
    )
    assert {receipt.page_index for receipt in usage.receipts} == set(range(7))
    assert [receipt.measured_cost for receipt in usage.receipts] == sorted(
        (record[4] for record in CLEAN_ROOM_TRANSLATIONS), reverse=True
    )


def test_partial_page_review_chunk_is_projected_as_its_own_paid_call(
    tmp_path: Path,
) -> None:
    """A stopped page's standalone chunk is still a paid response."""

    root = tmp_path / "partial"
    _write_clean_room_translations(root)
    _write_review_chunk(root, 0)

    usage = _clean_room_usage(root)
    subtotals = {entry.stage: entry.totals for entry in usage.stage_totals}

    # One receipt artifact, three billed responses: a bisected chunk is never
    # relabelled as a single provider call.
    assert subtotals[BookStage.REVISE].receipts == 1
    assert subtotals[BookStage.REVISE].requests == 3
    assert subtotals[BookStage.REVISE].measured_cost == pytest.approx(
        0.00163436, abs=1e-12
    )
    assert subtotals[BookStage.REVISE].estimated_cost == pytest.approx(
        0.01256164, abs=1e-12
    )
    assert usage.totals.receipts == 8
    assert usage.totals.requests == 10
    assert usage.totals.measured_cost == pytest.approx(0.023575792, abs=1e-12)
    assert usage.totals.total_tokens == 45175
    partial = next(
        receipt for receipt in usage.receipts if receipt.stage is BookStage.REVISE
    )
    assert partial.source == "chunk_artifact"
    assert partial.page_index == 0


def test_resume_counts_each_request_digest_exactly_once(tmp_path: Path) -> None:
    """Merging a page never bills its own chunk copy twice, and new work adds."""

    root = tmp_path / "resume"
    _write_clean_room_translations(root)
    chunk = _write_review_chunk(root, 0)
    before = _clean_room_usage(root)

    # The resumed run merges the same paid chunk into its page artifact. Both
    # copies now exist on disk; only one may be counted.
    merged = TranslationReviewArtifact(
        document_id=chunk.document_id,
        source_image_sha256=chunk.source_image_sha256,
        source_request_sha256=chunk.source_request_sha256,
        review_request_sha256=_chunk_sha(2000, 0),
        zdr=chunk.zdr,
        model=chunk.model,
        prompt_version=chunk.prompt_version,
        page_index=chunk.page_index,
        max_regions_per_review_request=chunk.max_regions_per_review_request,
        source_region_ids=list(chunk.source_region_ids),
        estimated_cost=chunk.estimated_cost,
        reviewed_at=chunk.reviewed_at,
        chunks=[
            TranslationReviewChunkEvidence(
                page_index=chunk.page_index,
                chunk_index=chunk.chunk_index,
                chunk_count=chunk.chunk_count,
                chunk_request_sha256=chunk.chunk_request_sha256,
                artifact_path=".chunks/p0001/c0001.review.json",
                artifact_sha256=_chunk_sha(3000, 0),
                source_region_ids=list(chunk.source_region_ids),
                estimated_cost=chunk.estimated_cost,
                response_id=chunk.result.response_id,
                created=chunk.result.created,
                provenance=chunk.result.provenance,
                usage=chunk.result.usage,
                cost=chunk.result.cost,
                latency_seconds=chunk.result.latency_seconds,
                cache_hit=False,
            )
        ],
        result=chunk.result,
    )
    atomic_write_json(book_review_dir(root) / "p0001.review.json", merged)
    after = _clean_room_usage(root)

    assert before.totals.receipts == after.totals.receipts == 8
    assert before.totals.requests == after.totals.requests == 10
    assert after.totals.measured_cost == pytest.approx(0.023575792, abs=1e-12)
    assert [
        receipt.source
        for receipt in after.receipts
        if receipt.stage is BookStage.REVISE
    ] == ["page_evidence"]

    # A second page reviewed after the resume is new spend, not a duplicate.
    _write_review_chunk(root, 1)
    resumed = _clean_room_usage(root)

    assert resumed.totals.receipts == 9
    assert resumed.totals.requests == 13
    assert resumed.totals.measured_cost == pytest.approx(0.025210152, abs=1e-12)


def test_legacy_chunk_without_an_estimate_stays_unknown(tmp_path: Path) -> None:
    """A missing pre-dispatch estimate is reported as missing, never as zero."""

    legacy = tmp_path / "legacy"
    _write_clean_room_translations(legacy)
    recorded = tmp_path / "recorded"
    _write_clean_room_translations(recorded, estimated_cost=0.002)

    without = _clean_room_usage(legacy).totals
    with_estimate = _clean_room_usage(recorded).totals

    assert without.unestimated_receipts == 7
    assert without.estimated_cost == 0.0
    assert all(
        receipt.estimated_cost is None for receipt in _clean_room_usage(legacy).receipts
    )
    assert with_estimate.unestimated_receipts == 0
    assert with_estimate.estimated_cost == pytest.approx(0.014, abs=1e-12)


#: One billed response the provider metered and strict validation rejected.
FAILED_CALL_USAGE = UsageMetadata(
    requests=1,
    prompt_tokens=2100,
    completion_tokens=640,
    reasoning_tokens=180,
    total_tokens=2740,
)


def _failed_response(
    *,
    response_id: str | None,
    cost: float,
    reason: str,
) -> FailedModelResponse:
    return FailedModelResponse(
        billed=BilledResponse(
            response_id=response_id,
            created=1786838400,
            provenance=PROVENANCE,
            usage=FAILED_CALL_USAGE,
            cost=cost,
            estimated_cost=0.0031,
            latency_seconds=9.5,
        ),
        reason=reason,
    )


def _file_failed_calls(
    root: Path,
    *,
    kind: str,
    page_index: int,
    request_sha256: str,
    failures: tuple[FailedModelResponse, ...],
    chunk_index: int = 0,
    chunk_count: int = 1,
) -> tuple[Path, ...]:
    directory = (
        book_review_dir(root) if kind == "review" else book_translation_dir(root)
    )
    chunk_name = (
        f"c{chunk_index + 1:04d}.review.json"
        if kind == "review"
        else f"c{chunk_index + 1:04d}.translation-chunk.json"
    )
    return persist_failed_calls(
        directory / ".chunks" / f"p{page_index + 1:04d}" / chunk_name,
        kind=kind,  # type: ignore[arg-type]
        document_id=DOCUMENT_ID,
        page_index=page_index,
        chunk_index=chunk_index,
        chunk_count=chunk_count,
        request_sha256=request_sha256,
        failures=failures,
    )


def test_billed_invalid_translation_is_visible_without_storing_content(
    tmp_path: Path,
) -> None:
    """The clean-room page that paid for an invalid response must be visible.

    The eighth page's primary response was billed and rejected, and its
    fallback never routed, so no chunk artifact exists. Only the failed-call
    keeps that spend on the books, and it holds no model content.
    """

    root = tmp_path / "clean-room"
    _write_clean_room_translations(root)
    written = _file_failed_calls(
        root,
        kind="translation",
        page_index=7,
        request_sha256=_chunk_sha(7, 0),
        failures=(
            _failed_response(
                response_id="gen-invalid-3",
                cost=0.000712,
                reason="Structured translation contains duplicate region IDs",
            ),
        ),
    )

    usage = _clean_room_usage(root)
    failed = [receipt for receipt in usage.receipts if receipt.outcome == "failed"]

    assert usage.totals.receipts == 8
    assert usage.totals.failed_receipts == 1
    assert usage.totals.failed_cost == pytest.approx(0.000712, abs=1e-12)
    assert usage.totals.measured_cost == pytest.approx(0.022653432, abs=1e-12)
    assert usage.totals.requests == 8
    assert len(failed) == 1
    assert failed[0].page_index == 7
    assert failed[0].source == "failed_call"
    assert failed[0].response_id == "gen-invalid-3"
    assert failed[0].estimated_cost == pytest.approx(0.0031)

    stored = written[0].read_text(encoding="utf-8")
    assert "duplicate region IDs" in stored
    assert "english" not in stored
    assert "source_text" not in stored


def test_billed_invalid_review_is_visible_beside_its_settled_page(
    tmp_path: Path,
) -> None:
    """A settled review page never hides a sibling chunk's rejected response."""

    root = tmp_path / "clean-room"
    _write_clean_room_translations(root)
    _write_review_chunk(root, 0)
    _file_failed_calls(
        root,
        kind="review",
        page_index=0,
        chunk_index=1,
        chunk_count=2,
        request_sha256=_chunk_sha(1000, 1),
        failures=(
            _failed_response(
                response_id="gen-invalid-review",
                cost=0.00041,
                reason="Structured review failed schema validation: regions.1.id",
            ),
        ),
    )

    usage = _clean_room_usage(root)
    subtotals = {entry.stage: entry.totals for entry in usage.stage_totals}

    assert subtotals[BookStage.REVISE].receipts == 2
    assert subtotals[BookStage.REVISE].failed_receipts == 1
    assert subtotals[BookStage.REVISE].failed_cost == pytest.approx(0.00041, abs=1e-12)
    assert usage.totals.receipts == 9
    assert usage.totals.rejected_receipts == 0


def test_a_successful_retry_never_erases_the_response_it_already_paid_for(
    tmp_path: Path,
) -> None:
    """One request digest, two billed responses, both counted exactly once."""

    root = tmp_path / "clean-room"
    _write_clean_room_translations(root)
    digest = _chunk_sha(1000, 0)
    _file_failed_calls(
        root,
        kind="review",
        page_index=0,
        request_sha256=digest,
        failures=(
            _failed_response(
                response_id="gen-invalid-review",
                cost=0.00041,
                reason="Structured review failed schema validation",
            ),
        ),
    )
    retried = _write_review_chunk(root, 0)

    assert retried.chunk_request_sha256 == digest

    usage = _clean_room_usage(root)
    review = [
        receipt for receipt in usage.receipts if receipt.stage is BookStage.REVISE
    ]

    assert [receipt.outcome for receipt in review] == ["settled", "failed"]
    assert usage.totals.rejected_receipts == 0
    assert usage.totals.measured_cost == pytest.approx(
        0.021941432 + 0.00163436 + 0.00041, abs=1e-12
    )

    # A resume re-reads the same evidence and must not double count either one.
    assert _clean_room_usage(root).totals == usage.totals


def test_billed_responses_without_a_response_id_stay_distinct_by_attempt(
    tmp_path: Path,
) -> None:
    """Two anonymous responses to one digest are two receipts, not one."""

    root = tmp_path / "clean-room"
    _write_clean_room_translations(root)
    written = _file_failed_calls(
        root,
        kind="translation",
        page_index=2,
        request_sha256=_chunk_sha(2, 0),
        failures=(
            _failed_response(
                response_id=None, cost=0.0004, reason="duplicate region IDs"
            ),
            _failed_response(
                response_id=None, cost=0.0005, reason="omitted preserve tokens"
            ),
        ),
    )

    assert [path.name for path in written] == [
        "c0001.a0001.failed-call.json",
        "c0001.a0002.failed-call.json",
    ]

    usage = _clean_room_usage(root)
    failed = [receipt for receipt in usage.receipts if receipt.outcome == "failed"]

    assert [receipt.attempt for receipt in failed] == [2, 1]  # dearest first
    assert usage.totals.failed_receipts == 2
    assert usage.totals.failed_cost == pytest.approx(0.0009, abs=1e-12)


def test_one_response_seen_as_page_and_chunk_evidence_counts_once(
    tmp_path: Path,
) -> None:
    """Copies of one response dedupe; a conflicting copy is rejected, not summed."""

    chunk = _review_chunk_artifact(0)
    page_copy = BookCallReceipt(
        stage=BookStage.REVISE,
        page_index=0,
        chunk_index=0,
        chunk_count=1,
        request_sha256=chunk.chunk_request_sha256,
        source="page_evidence",
        response_id="gen-review-1",
        usage=chunk.result.usage,
        measured_cost=chunk.result.cost,
        estimated_cost=chunk.estimated_cost,
    )
    chunk_copy = page_copy.model_copy(update={"source": "chunk_artifact"})
    conflicting = page_copy.model_copy(update={"measured_cost": 9.99})
    failed_retry = page_copy.model_copy(
        update={
            "source": "failed_call",
            "outcome": "failed",
            "response_id": None,
            "attempt": 1,
        }
    )

    assert page_copy.identity == chunk_copy.identity
    assert not page_copy.contradicts(chunk_copy)
    assert conflicting.identity == page_copy.identity
    assert page_copy.contradicts(conflicting)
    assert failed_retry.identity != page_copy.identity
    assert ReceiptTotals.of((page_copy, failed_retry)).receipts == 2


def _install_reconstruction_binding(
    monkeypatch: pytest.MonkeyPatch, request: RunRequest
) -> SimpleNamespace:
    binding = SimpleNamespace(
        document=SimpleNamespace(
            document_id=request.document_id,
            page_count=request.page_count,
        ),
        glossary=None,
    )
    monkeypatch.setattr(
        run_coordinator,
        "resolve_run_binding",
        lambda root, persisted_request: binding,
    )
    return binding


def test_pre_coordinator_complete_report_reconstructs_only_for_exact_ledger_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "exact"
    root.mkdir()
    request = _request()
    binding = _install_reconstruction_binding(monkeypatch, request)
    spec = build_run_spec(request, binding)
    write_run_request(run_request_path(root), request)
    write_ledger(root / LEDGER_ARTIFACT_NAME, create_ledger(spec, clock=_clock))
    atomic_write_json(root / REPORT_ARTIFACT_NAME, _complete_report(spec))

    reconstructed = RunCoordinator(tmp_path, clock=lambda: LATER).job(root)
    persisted = read_run_job(run_job_path(root))

    assert reconstructed == persisted
    assert persisted.state is JobState.COMPLETE
    assert persisted.generation == 1
    assert persisted.request_sha256 == request.request_sha256()
    assert persisted.report_artifact == REPORT_ARTIFACT_NAME
    assert persisted.cutoff is not None
    assert persisted.cutoff.unsettled_pages == ()


def test_changed_request_spec_does_not_reconstruct_a_legacy_complete_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "changed"
    root.mkdir()
    old_request = _request(dpi=300)
    current_request = _request(dpi=200)
    binding = _install_reconstruction_binding(monkeypatch, current_request)
    old_spec = build_run_spec(old_request, binding)
    current_spec = build_run_spec(current_request, binding)
    assert old_spec != current_spec
    write_run_request(run_request_path(root), current_request)
    write_ledger(root / LEDGER_ARTIFACT_NAME, create_ledger(old_spec, clock=_clock))
    atomic_write_json(root / REPORT_ARTIFACT_NAME, _complete_report(old_spec))

    reconstructed = RunCoordinator(tmp_path, clock=lambda: LATER).job(root)
    persisted = read_run_job(run_job_path(root))

    assert reconstructed == persisted
    assert persisted.state is JobState.READY
    assert persisted.generation == 0
    assert persisted.started_at is None
    assert persisted.finished_at is None
    assert persisted.report_artifact is None
    assert persisted.request_sha256 == current_request.request_sha256()


def _passing_book_audit(book_pdf: Path) -> BookAuditArtifact:
    digest = "d" * 64
    check = AuditCheck(
        name="fixture_acceptance",
        status=AuditStatus.PASS,
        blocking=True,
        message="the fixture passed",
    )
    page_audit = AuditReport(status=AuditStatus.PASS, checks=(check,))
    page = PacketPageResult(
        page_index=0,
        status=AuditStatus.PASS,
        source_image="pages/p0001/source.png",
        source_image_sha256=digest,
        ocr_sha256=digest,
        translation_sha256=digest,
        revision_sha256=digest,
        scorecard_sha256=digest,
        proof_artifact_json="full-book/pages/page-0001/audit.json",
        output_pdf="full-book/pages/page-0001/proof.pdf",
        output_pdf_sha256=digest,
        source_reference_pdf="full-book/pages/page-0001/source.pdf",
        audit=page_audit,
    )
    return BookAuditArtifact(
        document_id=DOCUMENT_ID,
        decision_sha256=digest,
        reviewer="reviewer@example.test",
        reviewed_at=NOW,
        status=AuditStatus.PASS,
        page_indexes=(0,),
        pages=(page,),
        book_pdf=str(book_pdf),
        book_pdf_sha256=digest,
        checks=(check,),
    )


def test_legacy_absolute_accepted_pdf_is_confined_and_projected_run_relative(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run"
    root.mkdir()
    accepted = root / BOOK_ROOT_DIR / "accepted.pdf"
    accepted.parent.mkdir(parents=True)
    accepted.write_bytes(b"accepted fixture")
    audit_path = root / BOOK_ROOT_DIR / BOOK_ARTIFACT_NAME
    atomic_write_json(audit_path, _passing_book_audit(accepted.resolve()))
    job = initial_run_job(_request(), clock=_clock)

    inside = project_progress(root, job)
    inside_finish = next(stage for stage in inside.document if stage.name == "finish")

    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"outside fixture")
    atomic_write_json(audit_path, _passing_book_audit(outside.resolve()))
    escaped = project_progress(root, job)
    escaped_finish = next(stage for stage in escaped.document if stage.name == "finish")

    assert inside_finish.state == "complete"
    assert inside_finish.artifact == f"{BOOK_ROOT_DIR}/accepted.pdf"
    assert not Path(inside_finish.artifact).is_absolute()
    assert escaped_finish.state == "pending"
    assert escaped_finish.artifact is None
