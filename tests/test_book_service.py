"""Contract tests for the one whole-book execution path.

These defend the properties the CLI and the local web app must share: one
persisted request, one stage identity, one pre-dispatch probe that never turns
an absent prerequisite into a page failure, cooperative stop, and a review draft
that is only offered when it can honestly cover every source page.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError
from pypdf import PdfWriter

from origami_pdf import book_service
from origami_pdf.book_service import (
    API_CREDENTIAL_ENV_VAR,
    LOCAL_STAGES,
    BookServiceError,
    FinalizationArtifact,
    FinalizationResult,
    build_run_spec,
    execute_book_run,
    finalization_blockers,
    finalize_subset_run,
    finalize_whole_book_run,
    probe_run_readiness,
    resolve_run_binding,
    review_draft_availability,
)
from origami_pdf.book_workflow import BookWorkflowConfig, build_full_book_spec
from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
    ConsumedArtifactDependency,
    FullBookLedger,
    FullBookRunSpec,
    PageDependencyRequirement,
    PageLedger,
    PageRequirement,
    PageRole,
    StageConfiguration,
    StageEntry,
    StageOutcome,
    StageOutcomeStatus,
    StageState,
    StageTask,
    StageWorker,
    read_ledger,
)
from origami_pdf.manifest import PageArtifact, RenderManifest, atomic_write_json
from origami_pdf.mutation_lock import RunMutationBusy, run_mutation_lock
from origami_pdf.progress import RunProgressState
from origami_pdf.rendering import AssemblyWriteError
from origami_pdf.rendering.book import BookDecisionFile
from origami_pdf.review_queue import ReviewCategory, ReviewPriority
from origami_pdf.run import import_source_pdf
from origami_pdf.run_request import (
    RUN_REQUEST_ARTIFACT_NAME,
    FinalizerConfig,
    ModelSnapshot,
    ProofRunConfig,
    RunRequest,
    TypesetSettings,
    default_run_request,
    read_run_request,
)
from origami_pdf.translation.glossary import GlossaryArtifact, read_glossary
from origami_pdf.translation.models import GlossaryEntry, GlossarySource

PAGE_COUNT = 6
#: Reference pages inside the tiny fixture document. The production default set
#: reaches page 112, which no six-page fixture can carry.
REFERENCE_PAGES = (0, 4)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


class Token:
    """The cooperative stop signal, exactly as the scheduler protocol sees it."""

    def __init__(self, *, cancel_after: int = 0) -> None:
        self._lock = threading.Lock()
        self._remaining = cancel_after
        self._cancelled = cancel_after == 0

    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def observe_dispatch(self) -> None:
        """Count one dispatched stage and stop once the allowance is spent."""

        with self._lock:
            if self._remaining > 0:
                self._remaining -= 1
            if self._remaining == 0:
                self._cancelled = True


def make_source_pdf(path: Path, pages: int = PAGE_COUNT) -> Path:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=300)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


def accepted_glossary(document_id: str) -> GlossaryArtifact:
    return GlossaryArtifact(
        document_id=document_id,
        glossary_version="fixture-v1",
        reviewer="reviewer@example.test",
        reviewed_at=datetime(2026, 8, 1, tzinfo=UTC),
        entries=[
            GlossaryEntry(
                source_term="山折り",
                english="mountain fold",
                status="accepted",
                sources=[
                    GlossarySource(
                        page_index=0,
                        region_id="p0001-r0001",
                        evidence_text="山折り",
                    )
                ],
            )
        ],
    )


def workflow_config(**overrides: object) -> BookWorkflowConfig:
    fields: dict[str, object] = {
        "reference_pages": REFERENCE_PAGES,
        "allow_unpriced_model": True,
    }
    fields.update(overrides)
    return BookWorkflowConfig(**fields)  # type: ignore[arg-type]


class Fixture:
    """One prepared content-addressed run with its persisted book inputs."""

    def __init__(self, tmp_path: Path, *, with_glossary: bool = True) -> None:
        source = make_source_pdf(tmp_path / "source-input.pdf")
        context, preflight, _ = import_source_pdf(source, tmp_path / "runs")
        self.run_dir = context.run_dir
        self.document_id = context.document_id
        self.page_count = preflight.page_count
        atomic_write_json(
            self.run_dir / "full-book" / "book.decision.json",
            BookDecisionFile(
                document_id=self.document_id,
                reviewer="reviewer@example.test",
                reviewed_at=datetime(2026, 8, 1, tzinfo=UTC),
                page_indexes=tuple(range(self.page_count)),
            ),
        )
        if with_glossary:
            self.write_glossary(accepted_glossary(self.document_id))
        else:
            (self.run_dir / "glossary" / "accepted.json").unlink()

    def write_glossary(self, glossary: GlossaryArtifact) -> None:
        atomic_write_json(self.run_dir / "glossary" / "accepted.json", glossary)

    def request(self, **overrides: object) -> RunRequest:
        return default_run_request(
            document_id=self.document_id,
            page_count=self.page_count,
            workflow=workflow_config(),
            **overrides,  # type: ignore[arg-type]
        )

    def write_render_manifest(self, page_indexes: list[int], *, dpi: int = 300) -> None:
        pages: list[PageArtifact] = []
        for page_index in page_indexes:
            image = self.run_dir / "pages" / f"p{page_index + 1:04d}" / "source.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(f"page-{page_index}".encode())
            pages.append(
                PageArtifact(
                    page_index=page_index,
                    width_px=100,
                    height_px=150,
                    source_image=image.relative_to(self.run_dir).as_posix(),
                    sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                )
            )
        atomic_write_json(
            self.run_dir / f"render-{dpi}dpi.json",
            RenderManifest(
                document_id=self.document_id,
                source_sha256=self.document_id,
                dpi=dpi,
                pages=pages,
            ),
        )


def scripted_worker(
    log: list[tuple[int, BookStage]], *, token: Token | None = None
) -> StageWorker:
    """Build one worker that persists a deterministic output for every stage."""

    def worker(task: StageTask) -> StageOutcome:
        log.append((task.page_index, task.stage))
        relative = f"pages/p{task.page_index + 1:04d}/service-{task.stage.value}.json"
        path = task.run_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"page": task.page_index, "stage": task.stage.value}),
            encoding="utf-8",
        )
        if token is not None:
            token.observe_dispatch()
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE, output_artifact=relative
        )

    return worker


def install_worker(
    monkeypatch: pytest.MonkeyPatch,
    log: list[tuple[int, BookStage]],
    *,
    token: Token | None = None,
) -> None:
    """Replace only the production adapter construction, never the service."""

    worker = scripted_worker(log, token=token)
    monkeypatch.setattr(
        book_service,
        "build_stage_worker",
        lambda request, binding, spec, *, cancellation=None: worker,
    )


def entry_states(run_dir: Path, stage: BookStage) -> set[StageState]:
    ledger = read_ledger(run_dir / LEDGER_ARTIFACT_NAME)
    return {
        entry.state
        for page in ledger.pages
        for entry in page.stages
        if entry.stage is stage
    }


# --------------------------------------------------------------------------- #
# Configuration identity
# --------------------------------------------------------------------------- #


def test_import_seeds_the_bundled_default_glossary(tmp_path: Path) -> None:
    source = make_source_pdf(tmp_path / "source-input.pdf")

    context, _, _ = import_source_pdf(source, tmp_path / "runs")
    glossary = read_glossary(context.run_dir / "glossary" / "accepted.json")

    assert glossary.document_id == context.document_id
    assert glossary.glossary_version == "origami-fukui-v1"
    assert len(glossary.accepted_entries) == 38
    assert all(
        entry.provenance == "bundled_default" for entry in glossary.accepted_entries
    )


def test_request_reproduces_the_library_stage_identities(tmp_path: Path) -> None:
    """A persisted request must not change any stage's configuration digest."""

    fixture = Fixture(tmp_path)
    request = fixture.request()
    binding = resolve_run_binding(fixture.run_dir, request)

    legacy = build_full_book_spec(
        request.workflow,
        document_id=fixture.document_id,
        page_count=fixture.page_count,
        glossary=binding.glossary,
        execute_pages=None,
    )

    assert build_run_spec(request, binding).stage_configs == legacy.stage_configs


def test_proof_settings_enter_the_proof_stage_identity(tmp_path: Path) -> None:
    """A changed typesetting control must invalidate exactly the page proofs."""

    fixture = Fixture(tmp_path)
    default = fixture.request()
    binding = resolve_run_binding(fixture.run_dir, default)
    tuned = fixture.request(
        proof=ProofRunConfig(
            typeset=TypesetSettings(minimum_font_size_pt=7.0),
        )
    )

    baseline = {
        config.stage: config.config_sha256
        for config in build_run_spec(default, binding).stage_configs
    }
    changed = {
        config.stage: config.config_sha256
        for config in build_run_spec(tuned, binding).stage_configs
    }

    assert baseline[BookStage.PROOF] != changed[BookStage.PROOF]
    assert all(
        baseline[stage] == changed[stage]
        for stage in baseline
        if stage is not BookStage.PROOF
    )


def test_the_worker_receives_every_configured_proof_and_audit_control(
    tmp_path: Path,
) -> None:
    """No persisted control may be recorded without reaching the adapters."""

    fixture = Fixture(tmp_path)
    request = fixture.request(
        proof=ProofRunConfig(typeset=TypesetSettings(minimum_font_size_pt=7.0)),
        finalizer=FinalizerConfig(
            minimum_font_size_pt=8.0,
            minimum_text_contrast_ratio=7.0,
        ),
    )
    binding = resolve_run_binding(fixture.run_dir, request)
    worker = book_service.build_stage_worker(
        request, binding, build_run_spec(request, binding)
    )

    assert worker._typeset_config == request.proof.typeset_config()
    assert worker._cleanup_config == request.proof.cleanup_config()
    assert worker._audit_tolerances == request.finalizer.audit_tolerances()
    assert worker._audit_tolerances["minimum_font_size_pt"] == 8.0
    assert worker._audit_tolerances["minimum_text_contrast_ratio"] == 7.0


def test_a_changed_audit_tolerance_invalidates_only_the_page_proofs(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    default = fixture.request()
    binding = resolve_run_binding(fixture.run_dir, default)
    tuned = fixture.request(finalizer=FinalizerConfig(page_box_tolerance_pt=0.05))

    baseline = {
        config.stage: config.config_sha256
        for config in build_run_spec(default, binding).stage_configs
    }
    changed = {
        config.stage: config.config_sha256
        for config in build_run_spec(tuned, binding).stage_configs
    }

    assert baseline[BookStage.PROOF] != changed[BookStage.PROOF]
    assert all(
        baseline[stage] == changed[stage]
        for stage in baseline
        if stage is not BookStage.PROOF
    )


def test_partial_selection_schedules_its_reference_prerequisites(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    request = fixture.request(requested_pages=(3,))
    binding = resolve_run_binding(fixture.run_dir, request)

    assert request.prerequisite_pages == REFERENCE_PAGES
    assert build_run_spec(request, binding).execute_pages == (0, 3, 4)
    assert request.labels_page(3) == "requested"
    assert request.labels_page(4) == "prerequisite"


def test_a_glossary_from_another_document_is_refused_outright(
    tmp_path: Path,
) -> None:
    """Borrowing another book's reviewed terminology is never a soft block."""

    fixture = Fixture(tmp_path, with_glossary=False)
    fixture.write_glossary(accepted_glossary("b" * 64))

    with pytest.raises(BookServiceError, match="belongs to another document"):
        resolve_run_binding(fixture.run_dir, fixture.request())


def test_a_request_for_another_document_is_refused(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    other = "c" * 64
    request = RunRequest(
        document_id=other,
        source_sha256=other,
        page_count=fixture.page_count,
        workflow=workflow_config(),
    )

    with pytest.raises(BookServiceError, match="belongs to another document"):
        resolve_run_binding(fixture.run_dir, request)


# --------------------------------------------------------------------------- #
# Pre-dispatch probes
# --------------------------------------------------------------------------- #


def test_missing_glossary_blocks_translation_and_still_runs_local_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsettled prerequisite leaves ledger entries pending, never failed."""

    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path, with_glossary=False)
    request = fixture.request()

    readiness = probe_run_readiness(fixture.run_dir, request)
    assert readiness.state == "blocked_glossary"
    assert readiness.dispatch_stages == LOCAL_STAGES
    assert BookStage.TRANSLATE in readiness.pending_stages
    assert readiness.remedy is not None and "glossary/accepted.json" in readiness.remedy

    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log)
    summary = execute_book_run(fixture.run_dir, request)

    assert {stage for _, stage in log} == set(LOCAL_STAGES)
    assert entry_states(fixture.run_dir, BookStage.OCR) == {StageState.COMPLETE}
    assert entry_states(fixture.run_dir, BookStage.TRANSLATE) == {StageState.PENDING}
    assert summary["status"] == "blocked_glossary"
    assert summary["blocked"]["kind"] == "blocked_glossary"
    assert summary["blocked"]["pending_stages"][0] == BookStage.TRANSLATE.value
    assert summary["blockers"]
    assert summary["finalized"] is False
    assert summary["queue"] is None


def test_zdr_route_unavailability_runs_only_the_local_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Observed route evidence blocks network dispatch without failing its ledger."""

    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    baseline = fixture.request()
    request = fixture.request(
        model_snapshots=(
            ModelSnapshot(
                model=baseline.workflow.translation_model,
                route_available=True,
                zdr_route_available=False,
                capability_verified=True,
                source="https://openrouter.ai/api/v1/models",
            ),
        )
    )

    readiness = probe_run_readiness(fixture.run_dir, request)
    assert readiness.state == "blocked_route"
    assert readiness.dispatch_stages == LOCAL_STAGES
    assert BookStage.TRANSLATE in readiness.pending_stages

    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log)
    summary = execute_book_run(fixture.run_dir, request)
    ledger = read_ledger(fixture.run_dir / LEDGER_ARTIFACT_NAME)

    assert {stage for _, stage in log} == set(LOCAL_STAGES)
    assert {
        entry.state
        for page in ledger.pages
        for entry in page.stages
        if entry.stage in readiness.pending_stages
    } == {StageState.PENDING}
    assert summary["status"] == "blocked_route"
    assert summary["blocked"]["kind"] == "blocked_route"
    assert summary["blocked"]["pending_stages"] == [
        stage.value for stage in readiness.pending_stages
    ]
    assert summary["finalized"] is False
    assert summary["queue"] is None


def test_missing_credentials_block_translation_without_a_retry_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(API_CREDENTIAL_ENV_VAR, raising=False)
    fixture = Fixture(tmp_path)
    request = fixture.request()

    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log)
    summary = execute_book_run(fixture.run_dir, request)

    assert summary["status"] == "blocked_credentials"
    assert entry_states(fixture.run_dir, BookStage.TRANSLATE) == {StageState.PENDING}
    ocr_attempts = {
        entry.attempts
        for page in read_ledger(fixture.run_dir / LEDGER_ARTIFACT_NAME).pages
        for entry in page.stages
        if entry.stage is BookStage.OCR
    }
    assert ocr_attempts == {1}

    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    assert probe_run_readiness(fixture.run_dir, request).state == "ready"

    # Resuming reuses every settled local stage instead of replaying it.
    log.clear()
    execute_book_run(fixture.run_dir, request)
    assert all(stage not in LOCAL_STAGES for _, stage in log)


def test_settled_ledger_finalizes_locally_without_current_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    request = fixture.request()
    install_worker(monkeypatch, [])
    calls: list[str] = []

    def finalize_run(root, request_arg, *, scope):  # type: ignore[no-untyped-def]
        calls.append(scope)
        return FinalizationResult(
            status="failed",
            scope="whole_book",
            document_id=request_arg.document_id,
            request_sha256=request_arg.request_sha256(),
            input_sha256="d" * 64,
            finalizer_config_sha256=request_arg.finalizer.config_sha256(),
            page_indexes=tuple(range(request_arg.page_count)),
            error_type="BookServiceError",
            error="fixture finalizer failure",
        )

    monkeypatch.setattr(book_service, "_finalize_run", finalize_run)
    execute_book_run(fixture.run_dir, request)
    calls.clear()
    monkeypatch.delenv(API_CREDENTIAL_ENV_VAR)

    summary = execute_book_run(fixture.run_dir, request)

    assert calls == ["whole_book"]
    assert summary["blocked"] is None
    assert summary["finalization_result"]["status"] == "failed"


def test_a_blank_credential_is_treated_as_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "   ")
    fixture = Fixture(tmp_path)

    assert (
        probe_run_readiness(fixture.run_dir, fixture.request()).state
        == "blocked_credentials"
    )


# --------------------------------------------------------------------------- #
# Execution
# --------------------------------------------------------------------------- #


def test_a_ready_run_persists_its_request_before_dispatching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    request = fixture.request(requested_pages=(1,))

    observed: list[bool] = []
    log: list[tuple[int, BookStage]] = []
    worker = scripted_worker(log)

    def build(request_arg, binding, spec, *, cancellation=None):  # type: ignore[no-untyped-def]
        observed.append((fixture.run_dir / RUN_REQUEST_ARTIFACT_NAME).is_file())
        return worker

    monkeypatch.setattr(book_service, "build_stage_worker", build)
    execute_book_run(fixture.run_dir, request)

    assert observed == [True]
    persisted = read_run_request(fixture.run_dir / RUN_REQUEST_ARTIFACT_NAME)
    assert persisted == request
    assert persisted.execute_pages == (0, 1, 4)


def test_a_page_subset_calls_and_reuses_only_the_strict_subset_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log)
    request = fixture.request(requested_pages=(3,))

    summary = execute_book_run(fixture.run_dir, request)
    result_path = (
        fixture.run_dir
        / "full-book"
        / "subsets"
        / "by-request"
        / request.request_sha256()
        / "finalization.result.json"
    )
    first_bytes = result_path.read_bytes()
    repeated = finalize_subset_run(fixture.run_dir, request)

    assert sorted({page for page, _ in log}) == [0, 3, 4]
    assert summary["finalized"] is False
    assert summary["finalization_result"]["scope"] == "subset"
    assert summary["finalization_result"]["status"] == "blocked"
    assert repeated.model_dump(mode="json") == summary["finalization_result"]
    assert result_path.read_bytes() == first_bytes
    assert summary["pages"]["subset"] is True
    assert summary["review_draft"]["scope"] == "page_subset"
    assert summary["review_draft"]["available"] is False

    wrong_boundary = finalize_whole_book_run(fixture.run_dir, request)
    assert wrong_boundary.status == "failed"
    assert not wrong_boundary.blocking_findings
    assert result_path.read_bytes() == first_bytes


def test_a_service_failure_never_replaces_a_prior_passing_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = Fixture(tmp_path)
    request = fixture.request(requested_pages=(3,))
    atomic_write_json(fixture.run_dir / RUN_REQUEST_ARTIFACT_NAME, request)
    output_dir = fixture.run_dir / "full-book" / "prior-pass"
    artifacts: list[FinalizationArtifact] = []
    for name in (
        "book.pdf",
        "book.manifest.json",
        "book.audit.json",
        "book.report.html",
    ):
        path = output_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode("utf-8"))
        artifacts.append(
            FinalizationArtifact(
                artifact=path.relative_to(fixture.run_dir).as_posix(),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    prior = FinalizationResult(
        status="pass",
        scope="whole_book",
        document_id=request.document_id,
        request_sha256=request.request_sha256(),
        input_sha256="c" * 64,
        finalizer_config_sha256=request.finalizer.config_sha256(),
        page_indexes=tuple(range(request.page_count)),
        pdf=artifacts[0],
        manifest=artifacts[1],
        audit=artifacts[2],
        report=artifacts[3],
    )
    result_path = fixture.run_dir / "full-book" / "finalization.result.json"
    atomic_write_json(result_path, prior)
    before = result_path.read_bytes()

    prepared = SimpleNamespace(
        result_path=result_path,
        failure_path=fixture.run_dir / "full-book" / "finalization.failed.json",
        root=fixture.run_dir,
        input_sha256="e" * 64,
        scope="whole_book",
        page_indexes=tuple(range(request.page_count)),
        scope_id=None,
        stage_blockers=(),
        blocking_findings=(),
        residue_eligible=(),
    )

    def fail_after_replacing_outputs(prepared_arg):  # type: ignore[no-untyped-def]
        for artifact in artifacts:
            destination = fixture.run_dir / artifact.artifact
            replacement = destination.with_name(f".{destination.name}.replacement")
            replacement.write_bytes(b"changed")
            os.replace(replacement, destination)
        raise AssemblyWriteError("source-reference output is unwritable")

    monkeypatch.setattr(
        book_service, "_prepare_finalization", lambda *args, **kwargs: prepared
    )
    monkeypatch.setattr(
        book_service, "_invoke_strict_finalizer", fail_after_replacing_outputs
    )

    failed = book_service._finalize_run(fixture.run_dir, request, scope="whole_book")
    assert failed.status == "failed"
    assert not failed.blocking_findings
    assert result_path.read_bytes() == before
    assert (fixture.run_dir / "full-book" / "finalization.failed.json").is_file()

    assert [
        (fixture.run_dir / artifact.artifact).read_bytes() for artifact in artifacts
    ] == [
        b"book.pdf",
        b"book.manifest.json",
        b"book.audit.json",
        b"book.report.html",
    ]


def test_a_settled_run_calls_the_finalization_service_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    install_worker(monkeypatch, [])
    request = fixture.request()
    observed: list[tuple[Path, str, bool]] = []

    def finalize_run(root, request_arg, *, scope):  # type: ignore[no-untyped-def]
        observed.append(
            (
                Path(root),
                scope,
                (Path(root) / RUN_REQUEST_ARTIFACT_NAME).is_file(),
            )
        )
        return FinalizationResult(
            status="failed",
            scope="whole_book",
            document_id=request_arg.document_id,
            request_sha256=request_arg.request_sha256(),
            input_sha256="d" * 64,
            finalizer_config_sha256=request_arg.finalizer.config_sha256(),
            page_indexes=tuple(range(request_arg.page_count)),
            error_type="BookServiceError",
            error="fixture finalizer failure",
        )

    monkeypatch.setattr(book_service, "_finalize_run", finalize_run)
    summary = execute_book_run(fixture.run_dir, request)

    assert observed == [(fixture.run_dir, "whole_book", True)]
    assert summary["finalized"] is False
    assert summary["finalization_result"]["status"] == "failed"
    assert summary["finalization_error"]["type"] == "BookServiceError"


def test_cooperative_stop_leaves_a_resumable_incomplete_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both a stop and its report must be honest: nothing looks complete."""

    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    token = Token(cancel_after=2)
    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log, token=token)

    summary = execute_book_run(fixture.run_dir, fixture.request(), cancellation=token)

    assert len(log) == 2
    assert summary["run"]["cancelled"] is True
    assert summary["run"]["status"] is not RunProgressState.COMPLETE
    assert summary["finalized"] is False
    assert summary["blockers"]
    assert (fixture.run_dir / REPORT_ARTIFACT_NAME).is_file()

    # The stop is a cutoff, not a failure: nothing was recorded as failed.
    ledger = read_ledger(fixture.run_dir / LEDGER_ARTIFACT_NAME)
    assert not any(
        entry.state is StageState.FAILED
        for page in ledger.pages
        for entry in page.stages
    )


def test_a_concurrent_canonical_mutation_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    install_worker(monkeypatch, [])

    with (
        run_mutation_lock(fixture.run_dir, operation="test"),
        pytest.raises(RunMutationBusy),
    ):
        execute_book_run(fixture.run_dir, fixture.request())


# --------------------------------------------------------------------------- #
# Review draft coverage
# --------------------------------------------------------------------------- #


def test_a_full_draft_requires_a_source_fallback_for_every_page(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    request = fixture.request()

    blocked = review_draft_availability(fixture.run_dir, request)
    assert blocked.available is False
    assert blocked.missing_source_render_pages == tuple(range(PAGE_COUNT))

    fixture.write_render_manifest(list(range(PAGE_COUNT - 1)))
    partial = review_draft_availability(fixture.run_dir, request)
    assert partial.available is False
    assert partial.missing_source_render_pages == (PAGE_COUNT - 1,)

    fixture.write_render_manifest(list(range(PAGE_COUNT)))
    complete = review_draft_availability(fixture.run_dir, request)
    assert complete.available is True
    assert complete.scope == "full_book"
    assert complete.missing_source_render_pages == ()


def test_a_corrupted_source_render_is_not_a_usable_fallback(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    fixture.write_render_manifest(list(range(PAGE_COUNT)))
    image = fixture.run_dir / "pages" / "p0002" / "source.png"
    image.write_bytes(b"changed after the manifest was written")

    availability = review_draft_availability(fixture.run_dir, fixture.request())

    assert availability.available is False
    assert availability.missing_source_render_pages == (1,)


def test_a_page_subset_offers_page_artifacts_and_no_whole_book_draft(
    tmp_path: Path,
) -> None:
    fixture = Fixture(tmp_path)
    fixture.write_render_manifest(list(range(PAGE_COUNT)))
    proof = fixture.run_dir / "full-book" / "pages" / "page-0004" / "proof.pdf"
    proof.parent.mkdir(parents=True, exist_ok=True)
    proof.write_bytes(b"%PDF-1.7\n")

    availability = review_draft_availability(
        fixture.run_dir, fixture.request(requested_pages=(3,))
    )

    assert availability.available is False
    assert availability.scope == "page_subset"
    assert availability.reason is not None
    assert availability.page_proofs == ("full-book/pages/page-0004/proof.pdf",)


def test_build_full_book_review_draft_refuses_an_uncovered_book(
    tmp_path: Path,
) -> None:
    from origami_pdf.rendering.review_draft import ReviewDraftError

    fixture = Fixture(tmp_path)

    with pytest.raises(ReviewDraftError, match="source render"):
        book_service.build_full_book_review_draft(fixture.run_dir, fixture.request())


# --------------------------------------------------------------------------- #
# Finalization gating
# --------------------------------------------------------------------------- #


def test_finalization_verifies_exact_dependency_bytes_and_terminal_stage(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)

    def output(relative: str, payload: bytes) -> tuple[str, str]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return relative, hashlib.sha256(payload).hexdigest()

    prerequisite_path, prerequisite_sha256 = output(
        "pages/p0001/ocr.json", b"prerequisite-v1"
    )
    deliverable_ocr = output("pages/p0002/ocr.json", b"deliverable-ocr")
    deliverable_translation = output(
        "pages/p0002/translation.json", b"deliverable-translation"
    )
    deliverable_proof = output("pages/p0002/proof.json", b"deliverable-proof")
    dependency = ConsumedArtifactDependency(
        prerequisite_page_index=0,
        required_stage=BookStage.OCR,
        artifact_path=prerequisite_path,
        artifact_sha256=prerequisite_sha256,
    )

    def complete(
        stage: BookStage,
        artifact: tuple[str, str],
        *,
        dependencies: tuple[ConsumedArtifactDependency, ...] = (),
    ) -> StageEntry:
        return StageEntry(
            stage=stage,
            state=StageState.COMPLETE,
            attempts=1,
            updated_at=now,
            input_identity="a" * 64,
            config_identity="b" * 64,
            output_artifact=artifact[0],
            output_sha256=artifact[1],
            consumed_dependencies=dependencies,
        )

    def pending(stage: BookStage) -> StageEntry:
        return StageEntry(
            stage=stage,
            state=StageState.PENDING,
            attempts=0,
            updated_at=now,
        )

    spec = FullBookRunSpec(
        document_id="d" * 64,
        source_sha256="d" * 64,
        page_count=2,
        stages=(BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF),
        stage_configs=tuple(
            StageConfiguration(
                stage=stage,
                adapter_id=f"fixture-{stage.value}",
                config_sha256="c" * 64,
            )
            for stage in (BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF)
        ),
        page_requirements=(
            PageRequirement(
                page_index=0,
                role=PageRole.CONTEXT_PREREQUISITE,
                terminal_stage=BookStage.OCR,
            ),
            PageRequirement(
                page_index=1,
                role=PageRole.DELIVERABLE,
                terminal_stage=BookStage.PROOF,
                dependencies=(
                    PageDependencyRequirement(
                        prerequisite_page_index=0,
                        consumer_stage=BookStage.TRANSLATE,
                        required_stage=BookStage.OCR,
                    ),
                ),
            ),
        ),
        reference_pages=(0,),
    )
    prerequisite_page = PageLedger(
        page_index=0,
        stages=(
            complete(
                BookStage.OCR,
                (prerequisite_path, prerequisite_sha256),
            ),
            pending(BookStage.TRANSLATE),
            pending(BookStage.PROOF),
        ),
    )
    proof_entry = complete(BookStage.PROOF, deliverable_proof)
    deliverable_page = PageLedger(
        page_index=1,
        stages=(
            complete(BookStage.OCR, deliverable_ocr),
            complete(
                BookStage.TRANSLATE,
                deliverable_translation,
                dependencies=(dependency,),
            ),
            proof_entry,
        ),
    )
    ledger = FullBookLedger(
        spec=spec,
        started_at=now,
        updated_at=now,
        pages=(prerequisite_page, deliverable_page),
    )

    assert (
        book_service._validate_stage_and_dependency_inputs(tmp_path, ledger, (1,)) == ()
    )

    consumed_identity = SimpleNamespace(
        page_index=0,
        stage=BookStage.OCR,
        priority=ReviewPriority.P0,
        category=ReviewCategory.ARTIFACT_IDENTITY,
    )
    prerequisite_proof = SimpleNamespace(
        page_index=0,
        stage=BookStage.PROOF,
        priority=ReviewPriority.P1,
        category=ReviewCategory.PROOF_AUDIT,
    )
    deliverable_blocker = SimpleNamespace(
        page_index=1,
        stage=BookStage.PROOF,
        priority=ReviewPriority.P1,
        category=ReviewCategory.PROOF_AUDIT,
    )
    scoped = book_service._scope_blocking_findings(
        SimpleNamespace(
            items=(
                consumed_identity,
                prerequisite_proof,
                deliverable_blocker,
            )
        ),
        ledger,
        (1,),
    )
    assert scoped == (consumed_identity, deliverable_blocker)
    (tmp_path / prerequisite_path).write_bytes(b"changed")
    with pytest.raises(BookServiceError, match="recorded SHA-256"):
        book_service._validate_stage_and_dependency_inputs(tmp_path, ledger, (1,))

    (tmp_path / prerequisite_path).write_bytes(b"prerequisite-v1")
    reviewed_proof = proof_entry.model_copy(
        update={
            "state": StageState.NEEDS_REVIEW,
            "detail": "residue requires review",
        }
    )
    reviewed_ledger = ledger.model_copy(
        update={
            "pages": (
                prerequisite_page,
                deliverable_page.model_copy(
                    update={
                        "stages": (
                            deliverable_page.stages[0],
                            deliverable_page.stages[1],
                            reviewed_proof,
                        )
                    }
                ),
            )
        }
    )
    blockers = book_service._validate_stage_and_dependency_inputs(
        tmp_path, reviewed_ledger, (1,)
    )
    assert len(blockers) == 1
    assert blockers[0].stage is BookStage.PROOF
    assert blockers[0].state is StageState.NEEDS_REVIEW


def test_residue_classification_requires_exact_existing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evidence_path = tmp_path / "full-book" / "post-clean" / "p0001.json"
    evidence_path.parent.mkdir(parents=True)
    evidence_path.write_bytes(b'{"residue":"fixture"}')
    evidence_sha256 = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    residue = SimpleNamespace(
        page_index=0,
        evidence_path=evidence_path.relative_to(tmp_path).as_posix(),
        evidence_sha256=evidence_sha256,
        residue_region_ids=("r2", "r1"),
    )
    monkeypatch.setattr(
        book_service,
        "read_book_page_evidence",
        lambda path: SimpleNamespace(page_index=0, residue_evidence=residue),
    )

    eligible = book_service._classify_residue_eligibility(
        tmp_path, (SimpleNamespace(page_index=0),)
    )

    assert len(eligible) == 1
    assert eligible[0].region_ids == ("r1", "r2")
    assert eligible[0].evidence.sha256 == evidence_sha256
    saved = FinalizationResult(
        status="blocked",
        scope="whole_book",
        document_id="d" * 64,
        request_sha256="a" * 64,
        input_sha256="b" * 64,
        finalizer_config_sha256="c" * 64,
        page_indexes=(0,),
        blocking_checks=("book_raster_residue",),
        residue_eligible=eligible,
        residue_eligible_only=True,
    )
    result_path = tmp_path / "full-book" / "finalization.result.json"
    atomic_write_json(result_path, saved)
    prepared = SimpleNamespace(
        input_sha256=saved.input_sha256,
        scope=saved.scope,
        page_indexes=saved.page_indexes,
        scope_id=None,
        root=tmp_path,
    )
    assert book_service._reusable_result(result_path, prepared) == saved

    evidence_path.write_bytes(b"changed")
    assert book_service._reusable_result(result_path, prepared) is None
    assert (
        book_service._classify_residue_eligibility(
            tmp_path, (SimpleNamespace(page_index=0),)
        )
        == ()
    )


def test_service_errors_cannot_be_saved_as_review_or_audit_blockers() -> None:
    common: dict[str, object] = {
        "scope": "whole_book",
        "document_id": "d" * 64,
        "request_sha256": "a" * 64,
        "input_sha256": "b" * 64,
        "finalizer_config_sha256": "c" * 64,
        "page_indexes": (0,),
    }
    blocked = FinalizationResult(
        status="blocked",
        blocking_checks=("book_page_geometry",),
        **common,  # type: ignore[arg-type]
    )
    failed = FinalizationResult(
        status="failed",
        error_type="OSError",
        error="disk unavailable",
        **common,  # type: ignore[arg-type]
    )

    assert blocked.status == "blocked"
    assert failed.status == "failed"
    assert not failed.blocking_findings
    with pytest.raises(ValidationError):
        FinalizationResult(
            status="failed",
            blocking_checks=("book_page_geometry",),
            error_type="OSError",
            error="disk unavailable",
            **common,  # type: ignore[arg-type]
        )


def test_finalization_refuses_canonical_p0_and_p1_queue_items() -> None:
    complete: Any = SimpleNamespace(
        status=RunProgressState.COMPLETE, failures=(), reviews=()
    )
    clear: Any = SimpleNamespace(items=())
    assert finalization_blockers(complete, clear) == []

    blocking: Any = SimpleNamespace(
        items=(
            SimpleNamespace(priority=ReviewPriority.P0),
            SimpleNamespace(priority=ReviewPriority.P1),
        )
    )
    assert finalization_blockers(complete, blocking) == [
        "2 blocking P0/P1 review finding(s) remain"
    ]

    incomplete: Any = SimpleNamespace(
        status=RunProgressState.NEEDS_REVIEW,
        failures=(object(),),
        reviews=(object(),),
    )
    assert finalization_blockers(incomplete, clear) == [
        "full-book run status is needs_review",
        "1 failed stage outcome(s) remain",
        "1 review-blocked stage outcome(s) remain",
    ]


def test_the_service_never_imports_a_command_line_parser() -> None:
    """No Typer object may reach a library call through the shared service."""

    source = Path(book_service.__file__).read_text(encoding="utf-8")
    assert "typer" not in source
