"""Contract tests for the one whole-book execution path.

These defend the properties the CLI and the local web app must share: one
persisted request, one stage identity, one pre-dispatch probe that never turns
an absent prerequisite into a page failure, cooperative stop, and a review draft
that is only offered when it can honestly cover every source page.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pypdf import PdfWriter

from origami_pdf import book_service
from origami_pdf.book_service import (
    API_CREDENTIAL_ENV_VAR,
    LOCAL_STAGES,
    BookServiceError,
    build_run_spec,
    execute_book_run,
    finalization_blockers,
    probe_run_readiness,
    resolve_run_binding,
    review_draft_availability,
)
from origami_pdf.book_workflow import BookWorkflowConfig, build_full_book_spec
from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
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
from origami_pdf.rendering.book import BookDecisionFile
from origami_pdf.review_queue import ReviewPriority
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


def test_a_page_subset_never_reports_a_finalized_book(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    log: list[tuple[int, BookStage]] = []
    install_worker(monkeypatch, log)

    summary = execute_book_run(fixture.run_dir, fixture.request(requested_pages=(3,)))

    assert sorted({page for page, _ in log}) == [0, 3, 4]
    assert summary["finalized"] is False
    assert "finalization_skipped" in summary
    assert summary["pages"]["subset"] is True
    assert summary["review_draft"]["scope"] == "page_subset"
    assert summary["review_draft"]["available"] is False


def test_a_settled_whole_book_run_finalizes_against_its_own_decision_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finalizer keeps reading the persisted decision path, not a rebuilt one.

    `finalize_book` hashes a named decision file, and that digest is recorded in
    the accepted book audit. Handing it a reconstructed object instead would
    change the recorded provenance of an already accepted run.
    """

    monkeypatch.setenv(API_CREDENTIAL_ENV_VAR, "test-key")
    fixture = Fixture(tmp_path)
    install_worker(monkeypatch, [])

    queue = SimpleNamespace(
        status="clear",
        include_informational=False,
        page_count=PAGE_COUNT,
        reviewed_pages=(),
        items=(),
        counts=SimpleNamespace(
            by_priority=dict.fromkeys(ReviewPriority, 0), by_category={}
        ),
        ledger=SimpleNamespace(artifact="full_book.ledger.json"),
        report=None,
    )
    monkeypatch.setattr(
        book_service, "build_review_queue", lambda root, **kwargs: queue
    )
    monkeypatch.setattr(book_service, "write_review_queue", lambda path, value: True)

    finalized: list[tuple[Path, Path]] = []
    audit = SimpleNamespace(
        status="pass",
        pages=tuple(range(PAGE_COUNT)),
        missing_pages=(),
        book_pdf="full-book/book.translated.pdf",
        book_pdf_sha256="d" * 64,
        source_reference_pdf="full-book/book.source-reference.pdf",
        report_html="full-book/book.report.html",
        checks=(),
    )

    def finalize(source_pdf, run_root, *, decision_json):  # type: ignore[no-untyped-def]
        finalized.append((Path(source_pdf), Path(decision_json)))
        return audit

    monkeypatch.setattr(book_service, "finalize_book", finalize)
    summary = execute_book_run(fixture.run_dir, fixture.request())

    assert summary["blockers"] == []
    assert summary["finalized"] is True
    assert summary["final"]["book_pdf_sha256"] == "d" * 64
    assert finalized == [
        (
            fixture.run_dir / "source.pdf",
            fixture.run_dir / "full-book" / "book.decision.json",
        )
    ]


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


def test_finalization_uses_the_canonical_report_not_the_advisory_queue() -> None:
    complete: Any = SimpleNamespace(
        status=RunProgressState.COMPLETE, failures=(), reviews=()
    )
    advisory: Any = SimpleNamespace(status="blocked")
    assert finalization_blockers(complete, advisory) == []

    incomplete: Any = SimpleNamespace(
        status=RunProgressState.NEEDS_REVIEW,
        failures=(object(),),
        reviews=(object(),),
    )
    assert finalization_blockers(incomplete, advisory) == [
        "full-book run status is needs_review",
        "1 failed stage outcome(s) remain",
        "1 review-blocked stage outcome(s) remain",
    ]


def test_the_service_never_imports_a_command_line_parser() -> None:
    """No Typer object may reach a library call through the shared service."""

    source = Path(book_service.__file__).read_text(encoding="utf-8")
    assert "typer" not in source
