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
    BookBatchManifest,
    BookBatchPage,
    BookWorkflowConfig,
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
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
    UsageMetadata,
)
from origami_pdf.translation.workflow import TranslationArtifact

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

    assert usage.requests == 2
    assert usage.prompt_tokens == 101
    assert usage.completion_tokens == 37
    assert usage.reasoning_tokens == 11
    assert usage.total_tokens == 138
    assert usage.cache_hits == 0
    assert usage.estimated_cost == pytest.approx(0.02)
    assert usage.actual_cost == pytest.approx(0.01)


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
