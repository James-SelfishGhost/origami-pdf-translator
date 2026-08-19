from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.full_book import (
    LEDGER_ARTIFACT_NAME,
    REPORT_ARTIFACT_NAME,
    BookStage,
    ConsumedArtifactDependency,
    FullBookCancelled,
    FullBookError,
    FullBookLedger,
    FullBookRunReport,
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
    create_ledger,
    dispatch_order,
    load_ledger,
    page_input_identity,
    read_ledger,
    run_full_book,
    stage_config_identity,
    write_ledger,
)
from origami_pdf.manifest import atomic_write_json
from origami_pdf.progress import (
    PROGRESS_ARTIFACT_NAME,
    PageProgressState,
    RunProgressState,
    read_progress,
)
from origami_pdf.translation.corrective_vision import (
    VISION_CORRECTIVE_QUEUE_NAME,
    VISION_CORRECTIVE_REPORT_NAME,
    VisionCorrectiveQueue,
    VisionCorrectiveReport,
)
from origami_pdf.translation.models import (
    TranslationBatchResult,
    TranslationResult,
    TranslatorProvenance,
)
from origami_pdf.translation.scorecard import (
    RegionTranslationScore,
    TranslationCriterion,
    TranslationScorecard,
)
from origami_pdf.translation.vision import VisionCandidate
from origami_pdf.translation.workflow import TranslationArtifact

DOCUMENT_ID = "a" * 64
SOURCE_SHA256 = DOCUMENT_ID
OTHER_DIGEST = "b" * 64
NOW = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
TWO_STAGES = (BookStage.OCR, BookStage.TRANSLATE)
WITHOUT_VISION_STAGES = (
    BookStage.RENDER,
    BookStage.OCR,
    BookStage.TRANSLATE,
    BookStage.REVISE,
    BookStage.PROOF,
)
WITH_VISION_STAGES = tuple(BookStage)

StageKey = tuple[int, BookStage]


def stage_configs(
    stages: Iterable[BookStage], *, nonce: str = "v1"
) -> tuple[StageConfiguration, ...]:
    """Build one deterministic adapter and settings identity per stage."""

    configured: list[StageConfiguration] = []
    for stage in stages:
        seed = f"{stage.value}:{nonce}".encode()
        configured.append(
            StageConfiguration(
                stage=stage,
                adapter_id=f"{stage.value}-adapter",
                config_sha256=hashlib.sha256(seed).hexdigest(),
            )
        )
    return tuple(configured)


def make_spec(**overrides: object) -> FullBookRunSpec:
    stages: Iterable[BookStage] = overrides.get(  # type: ignore[assignment]
        "stages", TWO_STAGES
    )
    fields: dict[str, object] = {
        "document_id": DOCUMENT_ID,
        "source_sha256": SOURCE_SHA256,
        "page_count": 2,
        "stages": stages,
        "stage_configs": stage_configs(stages),
    }
    fields.update(overrides)
    return FullBookRunSpec(**fields)  # type: ignore[arg-type]


def write_output(task: StageTask, nonce: str = "v1") -> str:
    """Write one deterministic stage output inside the run and return its path."""

    relative = f"pages/page-{task.page_index + 1:04d}/{task.stage.value}.json"
    path = task.run_root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"nonce": nonce, "page": task.page_index, "stage": task.stage.value},
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return relative


def recording_worker(
    log: list[StageKey],
    *,
    nonce: str = "v1",
    fail: Mapping[StageKey, int] | None = None,
    review: Iterable[StageKey] = (),
    raise_on: Iterable[StageKey] = (),
    hook: Callable[[StageTask], None] | None = None,
) -> StageWorker:
    """Build one worker that logs invocations and follows scripted outcomes."""

    remaining = dict(fail or {})
    reviewed = frozenset(review)
    exploding = frozenset(raise_on)

    def worker(task: StageTask) -> StageOutcome:
        key = (task.page_index, task.stage)
        log.append(key)
        if hook is not None:
            hook(task)
        if remaining.get(key, 0) > 0:
            remaining[key] -= 1
            return StageOutcome(
                status=StageOutcomeStatus.FAILED,
                detail=f"{task.stage.value} failed",
                retryable=True,
            )
        if key in exploding:
            raise RuntimeError("worker exploded")
        if key in reviewed:
            return StageOutcome(
                status=StageOutcomeStatus.NEEDS_REVIEW,
                output_artifact=write_output(task, nonce),
                detail=f"{task.stage.value} needs review",
            )
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=write_output(task, nonce),
        )

    return worker


def ledger_entry(root: Path, page_index: int, stage: BookStage) -> StageEntry:
    page = read_ledger(root / LEDGER_ARTIFACT_NAME).pages[page_index]
    return next(entry for entry in page.stages if entry.stage is stage)


def replace_entry(
    ledger: FullBookLedger, page_index: int, replacement: StageEntry
) -> FullBookLedger:
    return FullBookLedger(
        spec=ledger.spec,
        started_at=ledger.started_at,
        updated_at=ledger.updated_at,
        pages=tuple(
            page
            if page.page_index != page_index
            else PageLedger(
                page_index=page.page_index,
                stages=tuple(
                    replacement if entry.stage is replacement.stage else entry
                    for entry in page.stages
                ),
            )
            for page in ledger.pages
        ),
    )


def test_spec_validates_a_whole_book_and_rejects_loose_configuration() -> None:
    book = make_spec(
        page_count=114,
        stages=(BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF),
        reference_pages=(0, 1, 113),
        execute_pages=(12, 13),
        max_workers=4,
        max_attempts=3,
    )

    assert book.selected_pages == (12, 13)
    assert dispatch_order(book) == (12, 13)
    assert dispatch_order(make_spec(page_count=114, reference_pages=(0, 113)))[:3] == (
        0,
        113,
        1,
    )
    assert make_spec(page_count=114).selected_pages == tuple(range(114))
    assert len(create_ledger(make_spec(page_count=114), clock=lambda: NOW).pages) == 114
    assert make_spec().max_workers == 1
    assert make_spec().max_attempts == 1

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        FullBookRunSpec.model_validate_json(
            json.dumps({**book.model_dump(mode="json"), "unexpected": True})
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"page_count": 0}, "greater than or equal to 1"),
        ({"stages": ()}, "at least 1 item"),
        ({"stages": (BookStage.TRANSLATE, BookStage.OCR)}, "canonical pipeline order"),
        ({"stages": (BookStage.OCR, BookStage.OCR)}, "canonical pipeline order"),
        ({"reference_pages": (1, 1)}, "unique and ascending"),
        ({"reference_pages": (1, 0)}, "unique and ascending"),
        ({"reference_pages": (2,)}, "inside the document"),
        ({"execute_pages": ()}, "at least one page"),
        ({"execute_pages": (0, 0)}, "unique and ascending"),
        ({"execute_pages": (5,)}, "inside the document"),
        ({"max_workers": 0}, "greater than or equal to 1"),
        ({"max_workers": 33}, "less than or equal to 32"),
        ({"max_attempts": 0}, "greater than or equal to 1"),
        ({"max_attempts": 9}, "less than or equal to 8"),
        ({"document_id": "not-a-digest"}, "should match pattern"),
        ({"document_id": OTHER_DIGEST}, "must be the source_sha256"),
        (
            {"stage_configs": stage_configs((BookStage.OCR,))},
            "every configured stage exactly once",
        ),
        (
            {"stage_configs": tuple(reversed(stage_configs(TWO_STAGES)))},
            "every configured stage exactly once",
        ),
        ({"source_sha256": "B" * 64}, "should match pattern"),
    ],
)
def test_spec_rejects_invalid_configuration(
    overrides: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        make_spec(**overrides)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda payload: payload["pages"].pop(1), "every zero-based document page"),
        (
            lambda payload: payload["pages"].insert(0, payload["pages"][1]),
            "every zero-based document page",
        ),
        (lambda payload: payload["pages"].reverse(), "every zero-based document page"),
        (
            lambda payload: payload["pages"][0]["stages"].pop(0),
            "does not cover the configured stages",
        ),
        (
            lambda payload: payload.__setitem__("updated_at", "2026-08-16T11:00:00Z"),
            "cannot precede started_at",
        ),
        (
            lambda payload: payload.__setitem__("started_at", "2026-08-16T12:00:00"),
            "timezone-aware",
        ),
        (
            lambda payload: payload.__setitem__("unexpected", True),
            "Extra inputs are not permitted",
        ),
    ],
)
def test_ledger_rejects_incomplete_or_loose_coverage(
    mutate: Callable[[dict], object], match: str
) -> None:
    payload = create_ledger(make_spec(page_count=3), clock=lambda: NOW).model_dump(
        mode="json"
    )
    mutate(payload)

    with pytest.raises(ValidationError, match=match):
        FullBookLedger.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"state": StageState.COMPLETE, "attempts": 0}, "may record attempts"),
        ({"state": StageState.PENDING, "attempts": 1}, "may record attempts"),
        (
            {"state": StageState.COMPLETE, "attempts": 1},
            "requires input and config identities",
        ),
        (
            {
                "state": StageState.COMPLETE,
                "attempts": 1,
                "input_identity": DOCUMENT_ID,
                "config_identity": DOCUMENT_ID,
            },
            "may record an output artifact",
        ),
        (
            {
                "state": StageState.FAILED,
                "attempts": 1,
                "input_identity": DOCUMENT_ID,
                "config_identity": DOCUMENT_ID,
            },
            "may record a detail",
        ),
        (
            {
                "state": StageState.COMPLETE,
                "attempts": 1,
                "input_identity": DOCUMENT_ID,
                "config_identity": DOCUMENT_ID,
                "output_artifact": "../escape.json",
                "output_sha256": SOURCE_SHA256,
            },
            "normalized relative",
        ),
        (
            {
                "state": StageState.PENDING,
                "attempts": 0,
                "input_identity": DOCUMENT_ID,
            },
            "pending stage cannot record identities",
        ),
    ],
)
def test_stage_entry_rejects_inconsistent_state(
    fields: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        StageEntry(stage=BookStage.OCR, updated_at=NOW, **fields)  # type: ignore[arg-type]


def test_reference_pages_dispatch_first_while_pages_persist_in_source_order(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=5, reference_pages=(1, 3))
    log: list[StageKey] = []

    report = run_full_book(
        spec, tmp_path, worker=recording_worker(log), clock=lambda: NOW
    )

    assert dispatch_order(spec) == (1, 3, 0, 2, 4)
    assert [page for page, stage in log if stage is BookStage.OCR] == [1, 3, 0, 2, 4]
    ledger = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)
    assert [page.page_index for page in ledger.pages] == [0, 1, 2, 3, 4]
    assert report.status is RunProgressState.COMPLETE
    assert report.completed_pages == (0, 1, 2, 3, 4)
    assert report.executed_attempts == 10
    assert report.reused_stages == 0
    persisted = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert [page.page_index for page in persisted.pages] == [0, 1, 2, 3, 4]
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize(("workers", "parties"), [(1, None), (3, 3)])
def test_worker_pool_bounds_observed_concurrency(
    tmp_path: Path, workers: int, parties: int | None
) -> None:
    spec = make_spec(page_count=6, stages=(BookStage.OCR,), max_workers=workers)
    lock = threading.Lock()
    barrier = threading.Barrier(parties) if parties is not None else None
    state = {"active": 0, "peak": 0}

    def worker(task: StageTask) -> StageOutcome:
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        if barrier is not None:
            barrier.wait(timeout=10)
        with lock:
            state["active"] -= 1
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE, output_artifact=write_output(task)
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert state["peak"] == workers
    assert report.status is RunProgressState.COMPLETE
    assert report.completed_pages == (0, 1, 2, 3, 4, 5)


def test_resume_reuses_accepted_stages_without_invoking_the_worker(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=2)
    first: list[StageKey] = []
    run_full_book(spec, tmp_path, worker=recording_worker(first), clock=lambda: NOW)
    assert len(first) == 4

    resumed: list[StageKey] = []
    report = run_full_book(
        spec, tmp_path, worker=recording_worker(resumed), clock=lambda: NOW
    )

    assert resumed == []
    assert report.reused_stages == 4
    assert report.executed_attempts == 0
    assert report.status is RunProgressState.COMPLETE
    assert ledger_entry(tmp_path, 0, BookStage.OCR).attempts == 1


def test_enabling_vision_correct_migrates_once_and_reuses_billable_stages(
    tmp_path: Path,
) -> None:
    original_spec = make_spec(page_count=2, stages=WITHOUT_VISION_STAGES)
    run_full_book(
        original_spec,
        tmp_path,
        worker=recording_worker([]),
        clock=lambda: NOW,
    )
    original = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)
    original_entries = {
        (page.page_index, entry.stage): entry
        for page in original.pages
        for entry in page.stages
    }

    resumed_spec = make_spec(
        page_count=2,
        stages=WITH_VISION_STAGES,
        execute_pages=(0,),
    )
    migrated = load_ledger(resumed_spec, tmp_path, clock=lambda: NOW)
    persisted = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)

    assert persisted == migrated
    assert persisted.spec == resumed_spec
    for page in persisted.pages:
        for stage in (
            BookStage.RENDER,
            BookStage.OCR,
            BookStage.TRANSLATE,
            BookStage.REVISE,
        ):
            assert (
                next(entry for entry in page.stages if entry.stage is stage)
                == (original_entries[(page.page_index, stage)])
            )
    assert persisted.pages[0].stages[4].stage is BookStage.VISION_CORRECT
    assert persisted.pages[0].stages[4].state is StageState.PENDING
    assert persisted.pages[0].stages[5].stage is BookStage.PROOF
    assert persisted.pages[0].stages[5].state is StageState.PENDING
    assert persisted.pages[1].stages[4].state is StageState.PENDING
    assert persisted.pages[1].stages[5] == original_entries[(1, BookStage.PROOF)]
    migrated_bytes = (tmp_path / LEDGER_ARTIFACT_NAME).read_bytes()

    loaded_again = load_ledger(resumed_spec, tmp_path, clock=lambda: NOW)
    assert loaded_again == persisted
    assert (tmp_path / LEDGER_ARTIFACT_NAME).read_bytes() == migrated_bytes

    dispatched: list[StageKey] = []
    report = run_full_book(
        resumed_spec,
        tmp_path,
        worker=recording_worker(dispatched),
        clock=lambda: NOW,
    )
    assert dispatched == [
        (0, BookStage.VISION_CORRECT),
        (0, BookStage.PROOF),
    ]
    assert report.reused_stages == 4
    assert report.executed_attempts == 2
    for stage in (
        BookStage.RENDER,
        BookStage.OCR,
        BookStage.TRANSLATE,
        BookStage.REVISE,
    ):
        assert ledger_entry(tmp_path, 0, stage) == original_entries[(0, stage)]

    repeated: list[StageKey] = []
    repeated_report = run_full_book(
        resumed_spec,
        tmp_path,
        worker=recording_worker(repeated),
        clock=lambda: NOW,
    )
    assert repeated == []
    assert repeated_report.reused_stages == 6
    assert repeated_report.executed_attempts == 0
    assert not list(tmp_path.glob(".*.tmp"))


def test_migrated_review_page_reenters_vision_and_resumes_idempotently(
    tmp_path: Path,
) -> None:
    original_spec = make_spec(page_count=1, stages=WITHOUT_VISION_STAGES)
    initial = run_full_book(
        original_spec,
        tmp_path,
        worker=recording_worker([], review={(0, BookStage.REVISE)}),
        clock=lambda: NOW,
    )
    assert initial.status is RunProgressState.NEEDS_REVIEW
    assert ledger_entry(tmp_path, 0, BookStage.PROOF).state is StageState.PENDING

    resumed_spec = make_spec(page_count=1, stages=WITH_VISION_STAGES)
    dispatched: list[StageKey] = []
    corrected = run_full_book(
        resumed_spec,
        tmp_path,
        worker=recording_worker(dispatched),
        clock=lambda: NOW,
    )

    assert dispatched == [
        (0, BookStage.VISION_CORRECT),
        (0, BookStage.PROOF),
    ]
    assert corrected.status is RunProgressState.COMPLETE
    assert corrected.reused_stages == 4
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert progress.status is RunProgressState.COMPLETE
    assert progress.pages[0].state is PageProgressState.COMPLETE

    repeated: list[StageKey] = []
    repeated_report = run_full_book(
        resumed_spec,
        tmp_path,
        worker=recording_worker(repeated),
        clock=lambda: NOW,
    )
    assert repeated == []
    assert repeated_report.status is RunProgressState.COMPLETE
    assert repeated_report.reused_stages == 6


@pytest.mark.parametrize(
    ("persisted_stages", "requested_stages"),
    [
        (WITH_VISION_STAGES, WITHOUT_VISION_STAGES),
        (WITHOUT_VISION_STAGES, WITHOUT_VISION_STAGES[:-1]),
        (
            (
                BookStage.RENDER,
                BookStage.OCR,
                BookStage.TRANSLATE,
                BookStage.PROOF,
            ),
            WITHOUT_VISION_STAGES,
        ),
        (WITHOUT_VISION_STAGES, WITH_VISION_STAGES[:-1]),
    ],
)
def test_stage_migration_rejects_removal_or_any_other_addition(
    tmp_path: Path,
    persisted_stages: tuple[BookStage, ...],
    requested_stages: tuple[BookStage, ...],
) -> None:
    write_ledger(
        tmp_path / LEDGER_ARTIFACT_NAME,
        create_ledger(
            make_spec(page_count=1, stages=persisted_stages),
            clock=lambda: NOW,
        ),
    )
    before = (tmp_path / LEDGER_ARTIFACT_NAME).read_bytes()

    with pytest.raises(FullBookError, match="different run: stages"):
        load_ledger(
            make_spec(page_count=1, stages=requested_stages),
            tmp_path,
            clock=lambda: NOW,
        )

    assert (tmp_path / LEDGER_ARTIFACT_NAME).read_bytes() == before


def test_stage_migration_rejects_noncanonical_vision_position() -> None:
    with pytest.raises(ValidationError, match="canonical pipeline order"):
        make_spec(
            page_count=1,
            stages=(
                BookStage.RENDER,
                BookStage.OCR,
                BookStage.TRANSLATE,
                BookStage.REVISE,
                BookStage.PROOF,
                BookStage.VISION_CORRECT,
            ),
        )


def test_stage_configuration_change_invalidates_reuse(tmp_path: Path) -> None:
    spec = make_spec(page_count=2)
    run_full_book(spec, tmp_path, worker=recording_worker([]), clock=lambda: NOW)

    changed = make_spec(
        page_count=2,
        stage_configs=stage_configs(TWO_STAGES, nonce="v2"),
    )
    log: list[StageKey] = []
    report = run_full_book(
        changed,
        tmp_path,
        worker=recording_worker(log, nonce="v2"),
        clock=lambda: NOW,
    )

    assert log == [
        (0, BookStage.OCR),
        (1, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (1, BookStage.TRANSLATE),
    ]
    assert report.reused_stages == 0
    assert report.status is RunProgressState.COMPLETE


def test_tampered_or_missing_output_invalidates_completed_stages(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=2)
    run_full_book(spec, tmp_path, worker=recording_worker([]), clock=lambda: NOW)
    accepted = ledger_entry(tmp_path, 0, BookStage.TRANSLATE)

    tampered = tmp_path / "pages/page-0001/ocr.json"
    tampered.write_text(tampered.read_text(encoding="utf-8") + " ", encoding="utf-8")
    (tmp_path / "pages/page-0002/translate.json").unlink()

    log: list[StageKey] = []
    report = run_full_book(
        spec, tmp_path, worker=recording_worker(log, nonce="v2"), clock=lambda: NOW
    )

    # Page 1's regenerated OCR output differs, so its translation must rerun too;
    # page 2's verified OCR output is still reused.
    assert log == [
        (0, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (1, BookStage.TRANSLATE),
    ]
    assert report.status is RunProgressState.COMPLETE
    assert report.reused_stages == 1
    assert (
        ledger_entry(tmp_path, 0, BookStage.TRANSLATE).output_sha256
        != accepted.output_sha256
    )


def test_interrupted_running_stage_becomes_retry_eligible(tmp_path: Path) -> None:
    spec = make_spec(page_count=2, max_attempts=1)
    interrupted = replace_entry(
        create_ledger(spec, clock=lambda: NOW),
        0,
        StageEntry(
            stage=BookStage.OCR,
            state=StageState.RUNNING,
            attempts=1,
            updated_at=NOW,
            input_identity=page_input_identity(spec, 0),
            config_identity=stage_config_identity(spec, BookStage.OCR),
        ),
    )
    write_ledger(tmp_path / LEDGER_ARTIFACT_NAME, interrupted)

    log: list[StageKey] = []
    report = run_full_book(
        spec, tmp_path, worker=recording_worker(log), clock=lambda: NOW
    )

    assert (0, BookStage.OCR) in log
    assert report.status is RunProgressState.COMPLETE
    assert ledger_entry(tmp_path, 0, BookStage.OCR).attempts == 1


def test_failed_page_keeps_sibling_evidence_and_retries_independently(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=3, stages=(BookStage.OCR,), max_attempts=1)
    first: list[StageKey] = []

    failed = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(first, fail={(1, BookStage.OCR): 1}),
        clock=lambda: NOW,
    )

    assert failed.status is RunProgressState.FAILED
    assert [
        (failure.page_index, failure.stage, failure.attempts, failure.detail)
        for failure in failed.failures
    ] == [(1, BookStage.OCR, 1, "ocr failed")]
    assert failed.completed_pages == (0, 2)
    assert ledger_entry(tmp_path, 2, BookStage.OCR).state is StageState.COMPLETE
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert progress.status is RunProgressState.FAILED
    assert [page.state for page in progress.pages] == [
        PageProgressState.COMPLETE,
        PageProgressState.FAILED,
        PageProgressState.COMPLETE,
    ]

    retried: list[StageKey] = []
    repaired = run_full_book(
        make_spec(page_count=3, stages=(BookStage.OCR,), max_attempts=2),
        tmp_path,
        worker=recording_worker(retried),
        clock=lambda: NOW,
    )

    assert retried == [(1, BookStage.OCR)]
    assert repaired.status is RunProgressState.COMPLETE
    assert repaired.reused_stages == 2
    assert repaired.executed_attempts == 1
    assert ledger_entry(tmp_path, 1, BookStage.OCR).attempts == 2


def test_resume_reclassifies_only_legacy_corrective_model_failures(
    tmp_path: Path,
) -> None:
    initial_spec = make_spec(
        page_count=114,
        stages=(BookStage.VISION_CORRECT,),
        max_attempts=1,
    )
    run_full_book(
        initial_spec,
        tmp_path,
        worker=recording_worker([]),
        clock=lambda: NOW,
    )
    persisted = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)

    legacy_failures = {
        31: (
            "TranslationSchemaError: review chunk does not match its exact request: "
            "extra=['p0031-r0038']"
        ),
        102: (
            "TranslationSchemaError: review chunk does not match its exact request: "
            "extra=['p0102-r0024']"
        ),
        3: "TranslationHTTPError: unauthorized",
        4: "TranslationHTTPError: bad request",
        5: "TranslationConfigurationError: unsupported model",
    }
    for page_index, detail in legacy_failures.items():
        accepted = persisted.pages[page_index].stages[0]
        persisted = replace_entry(
            persisted,
            page_index,
            StageEntry(
                stage=BookStage.VISION_CORRECT,
                state=StageState.FAILED,
                attempts=1,
                updated_at=NOW,
                input_identity=accepted.input_identity,
                config_identity=accepted.config_identity,
                detail=detail,
                retryable=False,
            ),
        )
    write_ledger(tmp_path / LEDGER_ARTIFACT_NAME, persisted)

    resumed: list[StageKey] = []
    report = run_full_book(
        make_spec(
            page_count=114,
            stages=(BookStage.VISION_CORRECT,),
            max_attempts=2,
        ),
        tmp_path,
        worker=recording_worker(resumed),
        clock=lambda: NOW,
    )

    assert resumed == [
        (31, BookStage.VISION_CORRECT),
        (102, BookStage.VISION_CORRECT),
    ]
    assert report.executed_attempts == 2
    assert report.reused_stages == 109
    assert [failure.page_index for failure in report.failures] == [3, 4, 5]
    assert ledger_entry(tmp_path, 31, BookStage.VISION_CORRECT).attempts == 2
    assert ledger_entry(tmp_path, 102, BookStage.VISION_CORRECT).attempts == 2


LEGACY_EMPTY_VISION_DETAIL = (
    "semantic review is blocked, but no eligible OCR, meaning, or diagram ambiguity "
    "has bounded vision evidence"
)


def write_legacy_empty_vision_evidence(
    root: Path,
    page_index: int,
    *,
    unresolved: bool,
    remove_queue: bool = False,
) -> tuple[str, str, str, str]:
    label = f"p{page_index + 1:04d}"
    review_dir = root / "full-book" / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = review_dir / f"{label}.reviewed.json"
    scorecard_path = review_dir / f"{label}.scorecard.json"
    region_id = f"{label}-r0001"
    source_image_sha256 = hashlib.sha256(f"image-{page_index}".encode()).hexdigest()
    request_sha256 = hashlib.sha256(f"review-{page_index}".encode()).hexdigest()
    provenance = TranslatorProvenance(
        requested_model="fixture/model",
        resolved_model="fixture/model",
        provider="fixture",
        prompt_version="fixture-v1",
    )
    reviewed = TranslationArtifact(
        document_id=DOCUMENT_ID,
        source_image_sha256=source_image_sha256,
        request_sha256=request_sha256,
        zdr=True,
        model="fixture/model",
        prompt_version="fixture-v1",
        page_index=page_index,
        source_region_ids=[region_id],
        result=TranslationBatchResult(
            requested_region_ids=[region_id],
            results=[
                TranslationResult(
                    region_id=region_id,
                    source_text="山折り",
                    english="Mountain fold.",
                    glossary_terms=[],
                    preserve_tokens=[],
                    confidence="high",
                    ambiguities=[],
                    needs_review=unresolved,
                    review_reason=(
                        "Editorial review is required." if unresolved else None
                    ),
                    translator=provenance,
                )
            ],
            provenance=provenance,
            cost=0.0,
        ),
    )
    atomic_write_json(reviewed_path, reviewed)
    passed = TranslationCriterion(status="pass")
    atomic_write_json(
        scorecard_path,
        TranslationScorecard(
            document_id=DOCUMENT_ID,
            source_image_sha256=source_image_sha256,
            source_request_sha256=request_sha256,
            page_index=page_index,
            requested_region_ids=[region_id],
            regions=[
                RegionTranslationScore(
                    region_id=region_id,
                    source_meaning_preserved=passed,
                    fold_type_and_direction=passed,
                    reference_point_or_edge=passed,
                    layer_repetition_and_symmetry=passed,
                    measurements_and_labels_preserved=passed,
                    terminology_consistency=passed,
                    natural_concise_english=passed,
                    safe_region_length=passed,
                    disposition="needs_review" if unresolved else "accepted",
                    notes=("Editorial review is required." if unresolved else None),
                )
            ],
            reviewer="fixture-reviewer",
            reviewed_at=NOW,
        ),
    )

    vision_dir = root / "full-book" / "vision-corrective" / f"page-{page_index + 1:04d}"
    vision_dir.mkdir(parents=True, exist_ok=True)
    queue_path = vision_dir / VISION_CORRECTIVE_QUEUE_NAME
    queue = VisionCorrectiveQueue(
        request_sha256=hashlib.sha256(f"vision-{page_index}".encode()).hexdigest(),
        document_id=DOCUMENT_ID,
        page_index=page_index,
        source_ocr_sha256="1" * 64,
        source_image_sha256=source_image_sha256,
        reviewed_translation_sha256=hashlib.sha256(
            reviewed_path.read_bytes()
        ).hexdigest(),
        scorecard_sha256=hashlib.sha256(scorecard_path.read_bytes()).hexdigest(),
        crop_manifest_path=None,
        crop_manifest_sha256=None,
        candidate=VisionCandidate(
            model="fixture/vision",
            provider="fixture",
            endpoint_tag="fixture:vision",
            pricing_snapshot_utc="2026-08-16T00:00:00Z",
            input_usd_per_million_tokens=0.1,
            output_usd_per_million_tokens=0.2,
            internal_reasoning_usd_per_million_tokens=0.2,
            image_token_model="gemini3_fixed",
        ),
        zdr=True,
        max_output_tokens=1000,
        prompt_version="fixture-vision-v1",
        requested_region_ids=[],
        entries=[],
    )
    atomic_write_json(queue_path, queue)
    report_path = vision_dir / VISION_CORRECTIVE_REPORT_NAME
    atomic_write_json(
        report_path,
        VisionCorrectiveReport(
            queue_path=VISION_CORRECTIVE_QUEUE_NAME,
            queue_sha256=hashlib.sha256(queue_path.read_bytes()).hexdigest(),
            request_sha256=queue.request_sha256,
            crop_manifest_path=None,
            crop_manifest_sha256=None,
            benchmark_report_path=None,
            benchmark_report_sha256=None,
            requested_region_ids=[],
            decisions=[],
            network_requests=0,
            cache_hits=0,
            estimated_network_cost=0.0,
            actual_network_cost=0.0,
            needs_review=0,
        ),
    )
    if remove_queue:
        queue_path.unlink()
    return (
        reviewed_path.relative_to(root).as_posix(),
        hashlib.sha256(reviewed_path.read_bytes()).hexdigest(),
        report_path.relative_to(root).as_posix(),
        hashlib.sha256(report_path.read_bytes()).hexdigest(),
    )


def test_resume_recomputes_only_clear_legacy_empty_vision_blockers(
    tmp_path: Path,
) -> None:
    spec = make_spec(
        page_count=4,
        stages=(BookStage.REVISE, BookStage.VISION_CORRECT),
    )
    pages: list[PageLedger] = []
    for page_index, (unresolved, vision_state, remove_queue) in enumerate(
        (
            (False, StageState.NEEDS_REVIEW, False),
            (True, StageState.NEEDS_REVIEW, False),
            (False, StageState.COMPLETE, False),
            (False, StageState.NEEDS_REVIEW, True),
        )
    ):
        reviewed_path, reviewed_sha, report_path, report_sha = (
            write_legacy_empty_vision_evidence(
                tmp_path,
                page_index,
                unresolved=unresolved,
                remove_queue=remove_queue,
            )
        )
        pages.append(
            PageLedger(
                page_index=page_index,
                stages=(
                    StageEntry(
                        stage=BookStage.REVISE,
                        state=(
                            StageState.NEEDS_REVIEW
                            if unresolved
                            else StageState.COMPLETE
                        ),
                        attempts=1,
                        updated_at=NOW,
                        input_identity=page_input_identity(spec, page_index),
                        config_identity=stage_config_identity(spec, BookStage.REVISE),
                        output_artifact=reviewed_path,
                        output_sha256=reviewed_sha,
                        detail=("semantic review needs review" if unresolved else None),
                    ),
                    StageEntry(
                        stage=BookStage.VISION_CORRECT,
                        state=vision_state,
                        attempts=1,
                        updated_at=NOW,
                        input_identity=reviewed_sha,
                        config_identity=stage_config_identity(
                            spec, BookStage.VISION_CORRECT
                        ),
                        output_artifact=report_path,
                        output_sha256=report_sha,
                        detail=(
                            LEGACY_EMPTY_VISION_DETAIL
                            if vision_state is StageState.NEEDS_REVIEW
                            else None
                        ),
                    ),
                ),
            )
        )
    write_ledger(
        tmp_path / LEDGER_ARTIFACT_NAME,
        FullBookLedger(
            spec=spec,
            started_at=NOW,
            updated_at=NOW,
            pages=tuple(pages),
        ),
    )

    dispatched: list[StageKey] = []
    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(dispatched),
        clock=lambda: NOW,
    )

    assert dispatched == [(0, BookStage.VISION_CORRECT)]
    assert (
        ledger_entry(tmp_path, 0, BookStage.VISION_CORRECT).state is StageState.COMPLETE
    )
    assert (
        ledger_entry(tmp_path, 1, BookStage.VISION_CORRECT).state
        is StageState.NEEDS_REVIEW
    )
    assert (
        ledger_entry(tmp_path, 2, BookStage.VISION_CORRECT).state is StageState.COMPLETE
    )
    assert (
        ledger_entry(tmp_path, 3, BookStage.VISION_CORRECT).state
        is StageState.NEEDS_REVIEW
    )
    assert report.executed_attempts == 1
    assert report.reused_stages == 7
    assert {(review.page_index, review.stage) for review in report.reviews} == {
        (1, BookStage.REVISE),
        (1, BookStage.VISION_CORRECT),
        (3, BookStage.VISION_CORRECT),
    }

    repeated: list[StageKey] = []
    repeated_report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(repeated),
        clock=lambda: NOW,
    )
    assert repeated == []
    assert repeated_report.executed_attempts == 0
    assert repeated_report.reused_stages == 8


def test_bounded_retry_stops_at_max_attempts(tmp_path: Path) -> None:
    spec = make_spec(page_count=1, stages=(BookStage.OCR,), max_attempts=2)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, fail={(0, BookStage.OCR): 2}),
        clock=lambda: NOW,
    )

    assert log == [(0, BookStage.OCR), (0, BookStage.OCR)]
    assert report.status is RunProgressState.FAILED
    assert report.executed_attempts == 2
    assert report.failures[0].attempts == 2
    assert report.failures[0].detail == "ocr failed"


def test_worker_exception_is_non_retryable(tmp_path: Path) -> None:
    spec = make_spec(page_count=1, stages=(BookStage.OCR,), max_attempts=2)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, raise_on={(0, BookStage.OCR)}),
        clock=lambda: NOW,
    )

    assert log == [(0, BookStage.OCR)]
    assert report.status is RunProgressState.FAILED
    assert report.executed_attempts == 1
    assert report.failures[0].attempts == 1
    assert report.failures[0].detail == "RuntimeError: worker exploded"


def test_review_outcome_blocks_later_stages_of_only_that_page(tmp_path: Path) -> None:
    spec = make_spec(page_count=2)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, review={(0, BookStage.OCR)}),
        clock=lambda: NOW,
    )

    assert (0, BookStage.TRANSLATE) not in log
    assert report.status is RunProgressState.NEEDS_REVIEW
    assert [
        (review.page_index, review.stage, review.output_artifact)
        for review in report.reviews
    ] == [(0, BookStage.OCR, "pages/page-0001/ocr.json")]
    assert report.completed_pages == (1,)
    assert ledger_entry(tmp_path, 0, BookStage.TRANSLATE).state is StageState.PENDING
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert progress.status is RunProgressState.NEEDS_REVIEW
    assert progress.pages[0].state is PageProgressState.NEEDS_REVIEW


def test_execute_pages_smokes_a_subset_and_leaves_the_rest_pending(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=4, execute_pages=(1, 2))
    log: list[StageKey] = []

    report = run_full_book(
        spec, tmp_path, worker=recording_worker(log), clock=lambda: NOW
    )

    assert sorted({page for page, _ in log}) == [1, 2]
    assert report.selected_pages == (1, 2)
    assert report.completed_pages == (1, 2)
    assert report.page_count == 4
    assert report.status is RunProgressState.COMPLETE
    ledger = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)
    assert [page.page_index for page in ledger.pages] == [0, 1, 2, 3]
    for untouched in (0, 3):
        assert all(
            entry.state is StageState.PENDING and entry.attempts == 0
            for entry in ledger.pages[untouched].stages
        )
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert [page.page_index for page in progress.pages] == [1, 2]


def test_progress_keeps_a_page_running_until_its_last_stage_is_accepted(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=1)
    observed: dict[StageKey, tuple[PageProgressState, str, StageState]] = {}

    def hook(task: StageTask) -> None:
        page = read_progress(task.run_root / PROGRESS_ARTIFACT_NAME).pages[0]
        ocr = ledger_entry(task.run_root, 0, BookStage.OCR)
        observed[(task.page_index, task.stage)] = (page.state, page.stage, ocr.state)

    report = run_full_book(
        spec, tmp_path, worker=recording_worker([], hook=hook), clock=lambda: NOW
    )

    assert observed[(0, BookStage.OCR)] == (
        PageProgressState.RUNNING,
        "page 1 ocr",
        StageState.RUNNING,
    )
    # Translation runs while OCR is already a complete ledger stage, yet the
    # operational page stays running instead of being reported complete.
    assert observed[(0, BookStage.TRANSLATE)] == (
        PageProgressState.RUNNING,
        "page 1 translate",
        StageState.COMPLETE,
    )
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert progress.status is RunProgressState.COMPLETE
    assert progress.pages[0].state is PageProgressState.COMPLETE
    assert progress.result_artifact == REPORT_ARTIFACT_NAME
    assert report.model_dump(mode="json") == json.loads(
        (tmp_path / REPORT_ARTIFACT_NAME).read_text(encoding="utf-8")
    )


def test_reference_pages_settle_before_remaining_pages_start(tmp_path: Path) -> None:
    spec = make_spec(
        page_count=4,
        stages=(BookStage.OCR,),
        reference_pages=(0, 2),
        max_workers=4,
    )
    reference_barrier = threading.Barrier(2)
    lock = threading.Lock()
    settled_references: set[int] = set()
    remaining_observations: list[set[int]] = []

    def worker(task: StageTask) -> StageOutcome:
        if task.page_index in spec.reference_pages:
            reference_barrier.wait(timeout=10)
            with lock:
                settled_references.add(task.page_index)
        else:
            with lock:
                remaining_observations.append(settled_references.copy())
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=write_output(task),
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert report.status is RunProgressState.COMPLETE
    assert remaining_observations == [{0, 2}, {0, 2}]


def test_every_page_finishes_ocr_before_any_translation_starts(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=4, max_workers=3)
    log: list[StageKey] = []
    lock = threading.Lock()
    observed_ocr: dict[StageKey, list[StageState]] = {}

    def hook(task: StageTask) -> None:
        if task.stage is not BookStage.TRANSLATE:
            return
        ledger = read_ledger(task.run_root / LEDGER_ARTIFACT_NAME)
        with lock:
            observed_ocr[(task.page_index, task.stage)] = [
                next(
                    entry for entry in page.stages if entry.stage is BookStage.OCR
                ).state
                for page in ledger.pages
            ]

    report = run_full_book(
        spec, tmp_path, worker=recording_worker(log, hook=hook), clock=lambda: NOW
    )

    # Stage-major scheduling: the whole book's OCR settles before contextual
    # translation reads it, even with several workers in flight.
    assert [stage for _, stage in log] == [BookStage.OCR] * 4 + [
        BookStage.TRANSLATE
    ] * 4
    assert sorted(page for page, stage in log if stage is BookStage.OCR) == [0, 1, 2, 3]
    assert sorted(observed_ocr) == [(page, BookStage.TRANSLATE) for page in range(4)]
    assert list(observed_ocr.values()) == [[StageState.COMPLETE] * 4] * 4
    assert report.status is RunProgressState.COMPLETE
    assert report.completed_pages == (0, 1, 2, 3)


def test_reference_pages_settle_each_stage_before_its_remaining_pages(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=4, reference_pages=(0, 2), max_workers=4)
    barriers = {stage: threading.Barrier(2) for stage in TWO_STAGES}
    lock = threading.Lock()
    settled: set[StageKey] = set()
    observations: dict[StageKey, set[StageKey]] = {}

    def worker(task: StageTask) -> StageOutcome:
        key = (task.page_index, task.stage)
        if task.page_index in spec.reference_pages:
            barriers[task.stage].wait(timeout=10)
            with lock:
                settled.add(key)
        else:
            with lock:
                observations[key] = settled.copy()
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=write_output(task),
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert report.status is RunProgressState.COMPLETE
    reference_ocr = {(0, BookStage.OCR), (2, BookStage.OCR)}
    reference_translate = {(0, BookStage.TRANSLATE), (2, BookStage.TRANSLATE)}
    # The barrier repeats per stage: a remaining page sees only the reference
    # work of the stages up to and including the one it is entering.
    assert observations[(1, BookStage.OCR)] == reference_ocr
    assert observations[(3, BookStage.OCR)] == reference_ocr
    assert observations[(1, BookStage.TRANSLATE)] == reference_ocr | reference_translate
    assert observations[(3, BookStage.TRANSLATE)] == reference_ocr | reference_translate


def test_upstream_failure_blocks_only_its_own_downstream_stage(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=3, max_attempts=1)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, fail={(1, BookStage.OCR): 1}),
        clock=lambda: NOW,
    )

    # One failed OCR withholds only its own translation; its siblings translate.
    assert log == [
        (0, BookStage.OCR),
        (1, BookStage.OCR),
        (2, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (2, BookStage.TRANSLATE),
    ]
    assert report.status is RunProgressState.FAILED
    assert report.completed_pages == (0, 2)
    assert [(failure.page_index, failure.stage) for failure in report.failures] == [
        (1, BookStage.OCR)
    ]
    assert ledger_entry(tmp_path, 1, BookStage.TRANSLATE).state is StageState.PENDING
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert [page.state for page in progress.pages] == [
        PageProgressState.COMPLETE,
        PageProgressState.FAILED,
        PageProgressState.COMPLETE,
    ]


def test_resume_continues_the_first_incomplete_stage(tmp_path: Path) -> None:
    run_full_book(
        make_spec(page_count=3, max_attempts=1),
        tmp_path,
        worker=recording_worker([], fail={(2, BookStage.OCR): 1}),
        clock=lambda: NOW,
    )
    (tmp_path / "pages/page-0001/translate.json").unlink()

    resumed: list[StageKey] = []
    report = run_full_book(
        make_spec(page_count=3, max_attempts=2),
        tmp_path,
        worker=recording_worker(resumed),
        clock=lambda: NOW,
    )

    # Resume settles the earliest unresolved stage across the whole book before
    # revisiting any later stage, and reuses every accepted stage untouched.
    assert resumed == [
        (2, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (2, BookStage.TRANSLATE),
    ]
    assert report.status is RunProgressState.COMPLETE
    assert report.completed_pages == (0, 1, 2)
    assert report.reused_stages == 3
    assert report.executed_attempts == 3
    assert ledger_entry(tmp_path, 2, BookStage.OCR).attempts == 2


def test_failed_upstream_blocks_a_stale_downstream_stage(tmp_path: Path) -> None:
    spec = make_spec(
        page_count=2,
        stages=(BookStage.OCR, BookStage.TRANSLATE, BookStage.REVISE),
        max_attempts=1,
    )
    run_full_book(spec, tmp_path, worker=recording_worker([]), clock=lambda: NOW)
    (tmp_path / "pages/page-0001/ocr.json").unlink()

    log: list[StageKey] = []
    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, fail={(0, BookStage.OCR): 1}),
        clock=lambda: NOW,
    )

    # Page 1's already accepted translation stays behind its now failed OCR
    # instead of being replayed on stale evidence; page 2 keeps every stage.
    assert log == [(0, BookStage.OCR)]
    assert report.status is RunProgressState.FAILED
    assert report.completed_pages == (1,)
    assert report.reused_stages == 3
    assert [(failure.page_index, failure.stage) for failure in report.failures] == [
        (0, BookStage.OCR)
    ]
    assert ledger_entry(tmp_path, 0, BookStage.REVISE).state is StageState.COMPLETE
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert [page.state for page in progress.pages] == [
        PageProgressState.FAILED,
        PageProgressState.COMPLETE,
    ]


def test_invalid_worker_result_fails_only_its_page(tmp_path: Path) -> None:
    spec = make_spec(page_count=3, stages=(BookStage.OCR,))

    def worker(task: StageTask) -> StageOutcome:
        if task.page_index == 1:
            return object()  # type: ignore[return-value]
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=write_output(task),
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert report.status is RunProgressState.FAILED
    assert report.completed_pages == (0, 2)
    assert [(failure.page_index, failure.attempts) for failure in report.failures] == [
        (1, 1)
    ]
    assert "expected StageOutcome" in report.failures[0].detail


def test_symlink_output_escape_is_a_page_failure(tmp_path: Path) -> None:
    spec = make_spec(page_count=1, stages=(BookStage.OCR,))
    outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
    outside.write_text("outside", encoding="utf-8")

    def worker(task: StageTask) -> StageOutcome:
        link = task.run_root / "pages/escaped.json"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(outside)
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact="pages/escaped.json",
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert report.status is RunProgressState.FAILED
    assert report.failures[0].page_index == 0
    assert "outside progress root" in report.failures[0].detail


def test_resume_refuses_a_ledger_from_another_document(tmp_path: Path) -> None:
    run_full_book(
        make_spec(page_count=2),
        tmp_path,
        worker=recording_worker([]),
        clock=lambda: NOW,
    )

    with pytest.raises(FullBookError, match="page_count"):
        run_full_book(
            make_spec(page_count=3),
            tmp_path,
            worker=recording_worker([]),
            clock=lambda: NOW,
        )


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        ({"status": StageOutcomeStatus.FAILED}, "requires a detail"),
        (
            {
                "status": StageOutcomeStatus.FAILED,
                "output_artifact": "out.json",
                "detail": "boom",
            },
            "cannot claim an output",
        ),
        ({"status": StageOutcomeStatus.COMPLETE}, "requires an output artifact"),
        (
            {"status": StageOutcomeStatus.COMPLETE, "output_artifact": "../out.json"},
            "normalized relative",
        ),
        (
            {
                "status": StageOutcomeStatus.COMPLETE,
                "output_artifact": "out.json",
                "detail": "note",
            },
            "may carry a detail",
        ),
        (
            {"status": StageOutcomeStatus.NEEDS_REVIEW, "output_artifact": "out.json"},
            "requires a detail",
        ),
    ],
)
def test_stage_outcome_rejects_incoherent_results(
    outcome: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        StageOutcome(**outcome)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Cooperative stop and restricted stage dispatch
# --------------------------------------------------------------------------- #


class FakeCancellation:
    """One cooperative stop signal that records every poll."""

    def __init__(self, *, cancelled: bool = False) -> None:
        self._cancelled = cancelled
        self.polls = 0

    def cancel(self) -> None:
        self._cancelled = True

    def is_cancelled(self) -> bool:
        self.polls += 1
        return self._cancelled


def test_an_already_cancelled_signal_submits_no_page_stage(tmp_path: Path) -> None:
    spec = make_spec(page_count=3)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log),
        clock=lambda: NOW,
        cancellation=FakeCancellation(cancelled=True),
    )

    assert log == []
    assert report.status is RunProgressState.INCOMPLETE
    assert report.cancelled is True
    assert report.incomplete_pages == (0, 1, 2)
    assert report.completed_pages == ()
    ledger = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)
    assert all(
        entry.state is StageState.PENDING and entry.attempts == 0
        for page in ledger.pages
        for entry in page.stages
    )
    # A stopped invocation never finalizes the aggregate progress artifact.
    progress = read_progress(tmp_path / PROGRESS_ARTIFACT_NAME)
    assert progress.status is RunProgressState.RUNNING
    assert progress.result_artifact is None


def test_the_outer_scheduler_stops_submitting_after_the_stop_signal(
    tmp_path: Path,
) -> None:
    spec = make_spec(page_count=4, stages=(BookStage.OCR,))
    log: list[StageKey] = []
    cancellation = FakeCancellation()

    def hook(task: StageTask) -> None:
        # The first page settles and persists; nothing after it is submitted.
        cancellation.cancel()

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log, hook=hook),
        clock=lambda: NOW,
        cancellation=cancellation,
    )

    assert log == [(0, BookStage.OCR)]
    assert report.status is RunProgressState.INCOMPLETE
    assert report.cancelled is True
    assert report.completed_pages == (0,)
    assert report.incomplete_pages == (1, 2, 3)
    assert ledger_entry(tmp_path, 0, BookStage.OCR).state is StageState.COMPLETE
    for pending in (1, 2, 3):
        entry = ledger_entry(tmp_path, pending, BookStage.OCR)
        assert entry.state is StageState.PENDING
        assert entry.attempts == 0


def test_inner_dispatch_cancellation_leaves_its_entry_pending(tmp_path: Path) -> None:
    spec = make_spec(page_count=1)
    log: list[StageKey] = []

    def worker(task: StageTask) -> StageOutcome:
        log.append((task.page_index, task.stage))
        if task.stage is BookStage.TRANSLATE:
            raise FullBookCancelled("stopped before dispatching the batch")
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE, output_artifact=write_output(task)
        )

    report = run_full_book(
        spec,
        tmp_path,
        worker=worker,
        clock=lambda: NOW,
        cancellation=FakeCancellation(),
    )

    assert log == [(0, BookStage.OCR), (0, BookStage.TRANSLATE)]
    # The stopped stage is not a failure and did not spend its bounded attempt.
    translate = ledger_entry(tmp_path, 0, BookStage.TRANSLATE)
    assert translate.state is StageState.PENDING
    assert translate.attempts == 0
    assert translate.detail is None
    assert report.status is RunProgressState.INCOMPLETE
    assert report.failures == ()
    assert report.incomplete_pages == (0,)


def test_inner_dispatch_cancellation_keeps_a_failure_from_the_same_invocation(
    tmp_path: Path,
) -> None:
    spec = make_spec(
        page_count=1,
        stages=(BookStage.TRANSLATE,),
        max_attempts=3,
    )
    dispatcher_attempts: list[int] = []
    provider_attempts: list[int] = []

    def provider_call(task: StageTask) -> StageOutcome:
        provider_attempts.append(task.attempt)
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="first billable provider attempt failed",
            retryable=True,
        )

    def dispatcher(task: StageTask) -> StageOutcome:
        dispatcher_attempts.append(task.attempt)
        if task.attempt == 2:
            raise FullBookCancelled("stopped before invoking the provider")
        return provider_call(task)

    report = run_full_book(
        spec,
        tmp_path,
        worker=dispatcher,
        clock=lambda: NOW,
        cancellation=FakeCancellation(),
    )

    entry = ledger_entry(tmp_path, 0, BookStage.TRANSLATE)
    assert dispatcher_attempts == [1, 2]
    assert provider_attempts == [1]
    assert report.executed_attempts == 1
    assert entry.state is StageState.FAILED
    assert entry.attempts == 1
    assert entry.input_identity == page_input_identity(spec, 0)
    assert entry.config_identity == stage_config_identity(spec, BookStage.TRANSLATE)
    assert entry.detail == "first billable provider attempt failed"
    assert entry.retryable is True


def test_inner_dispatch_cancellation_restores_prior_retry_evidence(
    tmp_path: Path,
) -> None:
    spec = make_spec(
        page_count=1,
        stages=(BookStage.TRANSLATE,),
        max_attempts=3,
    )
    prior_at = datetime(2026, 8, 16, 11, 0, tzinfo=UTC)
    prior = StageEntry(
        stage=BookStage.TRANSLATE,
        state=StageState.FAILED,
        attempts=2,
        updated_at=prior_at,
        input_identity=page_input_identity(spec, 0),
        config_identity=stage_config_identity(spec, BookStage.TRANSLATE),
        detail="second billable provider attempt failed",
        retryable=True,
    )
    write_ledger(
        tmp_path / LEDGER_ARTIFACT_NAME,
        replace_entry(create_ledger(spec, clock=lambda: prior_at), 0, prior),
    )
    dispatcher_attempts: list[int] = []
    provider_attempts: list[int] = []

    def provider_call(task: StageTask) -> StageOutcome:
        provider_attempts.append(task.attempt)
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="provider attempt failed",
            retryable=True,
        )

    def stopped_dispatcher(task: StageTask) -> StageOutcome:
        dispatcher_attempts.append(task.attempt)
        if task.attempt == 3:
            raise FullBookCancelled("stopped before invoking the provider")
        return provider_call(task)

    cancelled = run_full_book(
        spec,
        tmp_path,
        worker=stopped_dispatcher,
        clock=lambda: NOW,
        cancellation=FakeCancellation(),
    )

    assert dispatcher_attempts == [3]
    assert provider_attempts == []
    assert cancelled.executed_attempts == 0
    assert ledger_entry(tmp_path, 0, BookStage.TRANSLATE) == prior

    resumed_attempts: list[int] = []

    def exhaust_allowance(task: StageTask) -> StageOutcome:
        resumed_attempts.append(task.attempt)
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="final allowed provider attempt failed",
            retryable=True,
        )

    resumed = run_full_book(
        spec,
        tmp_path,
        worker=exhaust_allowance,
        clock=lambda: NOW,
    )

    exhausted = ledger_entry(tmp_path, 0, BookStage.TRANSLATE)
    assert resumed_attempts == [3]
    assert resumed.executed_attempts == 1
    assert exhausted.attempts == spec.max_attempts
    assert exhausted.detail == "final allowed provider attempt failed"
    assert exhausted.retryable is True

    overrun_attempts: list[int] = []

    def exceed_allowance(task: StageTask) -> StageOutcome:
        overrun_attempts.append(task.attempt)
        return StageOutcome(
            status=StageOutcomeStatus.FAILED,
            detail="attempt beyond configured allowance",
            retryable=True,
        )

    overrun = run_full_book(
        spec,
        tmp_path,
        worker=exceed_allowance,
        clock=lambda: NOW,
    )

    assert overrun_attempts == []
    assert overrun.executed_attempts == 0
    assert ledger_entry(tmp_path, 0, BookStage.TRANSLATE) == exhausted


def test_cancellation_never_spends_a_second_bounded_attempt(tmp_path: Path) -> None:
    spec = make_spec(page_count=1, stages=(BookStage.OCR,), max_attempts=3)
    log: list[StageKey] = []
    cancellation = FakeCancellation()

    def worker(task: StageTask) -> StageOutcome:
        log.append((task.page_index, task.stage))
        cancellation.cancel()
        return StageOutcome(
            status=StageOutcomeStatus.FAILED, detail="transport blip", retryable=True
        )

    report = run_full_book(
        spec,
        tmp_path,
        worker=worker,
        clock=lambda: NOW,
        cancellation=cancellation,
    )

    # The settled attempt is real evidence and is kept, but the stop signal
    # denies the retryable failure its next bounded attempt.
    assert log == [(0, BookStage.OCR)]
    entry = ledger_entry(tmp_path, 0, BookStage.OCR)
    assert entry.state is StageState.FAILED
    assert entry.attempts == 1
    assert entry.retryable is True
    assert report.status is RunProgressState.FAILED
    assert report.cancelled is True
    assert report.incomplete_pages == ()
    # A stopped invocation never finalizes the operational progress artifact.
    assert read_progress(tmp_path / PROGRESS_ARTIFACT_NAME).status is (
        RunProgressState.RUNNING
    )


def test_a_dispatched_stage_prefix_leaves_later_stages_pending(tmp_path: Path) -> None:
    spec = make_spec(page_count=2)
    log: list[StageKey] = []

    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(log),
        clock=lambda: NOW,
        stages=(BookStage.OCR,),
    )

    assert sorted(log) == [(0, BookStage.OCR), (1, BookStage.OCR)]
    assert report.status is RunProgressState.INCOMPLETE
    assert report.cancelled is False
    assert report.dispatched_stages == (BookStage.OCR,)
    assert report.incomplete_pages == (0, 1)
    assert report.completed_pages == ()
    for page_index in (0, 1):
        assert ledger_entry(tmp_path, page_index, BookStage.OCR).state is (
            StageState.COMPLETE
        )
        translate = ledger_entry(tmp_path, page_index, BookStage.TRANSLATE)
        assert translate.state is StageState.PENDING
        assert translate.attempts == 0
    assert read_progress(tmp_path / PROGRESS_ARTIFACT_NAME).status is (
        RunProgressState.RUNNING
    )


def test_resuming_a_prefix_dispatch_reuses_it_and_completes(tmp_path: Path) -> None:
    spec = make_spec(page_count=2)
    first: list[StageKey] = []
    run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(first),
        clock=lambda: NOW,
        stages=(BookStage.OCR,),
    )

    second: list[StageKey] = []
    report = run_full_book(
        spec, tmp_path, worker=recording_worker(second), clock=lambda: NOW
    )

    # The already-settled prefix is reused instead of replayed.
    assert sorted(second) == [(0, BookStage.TRANSLATE), (1, BookStage.TRANSLATE)]
    assert report.status is RunProgressState.COMPLETE
    assert report.completed_pages == (0, 1)
    assert report.incomplete_pages == ()
    assert report.reused_stages == 2


@pytest.mark.parametrize(
    ("stages", "match"),
    [
        ((), "at least one configured stage"),
        ((BookStage.TRANSLATE,), "leading prefix"),
        ((BookStage.TRANSLATE, BookStage.OCR), "leading prefix"),
    ],
)
def test_dispatch_rejects_a_stage_selection_that_is_not_a_prefix(
    tmp_path: Path, stages: tuple[BookStage, ...], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        run_full_book(
            make_spec(),
            tmp_path,
            worker=recording_worker([]),
            clock=lambda: NOW,
            stages=stages,
        )


def test_a_settled_failure_is_not_reported_as_unsettled_work(tmp_path: Path) -> None:
    spec = make_spec(page_count=2, max_attempts=1)
    report = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker([], fail={(1, BookStage.OCR): 1}),
        clock=lambda: NOW,
    )

    # Page 1's translate entry stays pending behind recorded evidence, which is
    # a settled failure rather than interrupted work.
    assert ledger_entry(tmp_path, 1, BookStage.TRANSLATE).state is StageState.PENDING
    assert report.status is RunProgressState.FAILED
    assert report.incomplete_pages == ()
    assert report.completed_pages == (0,)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {
                "status": RunProgressState.COMPLETE,
                "completed_pages": (0,),
                "incomplete_pages": (1,),
            },
            "unsettled selected pages must match an incomplete run",
        ),
        (
            {"status": RunProgressState.INCOMPLETE, "completed_pages": (0, 1)},
            "unsettled selected pages must match an incomplete run",
        ),
        (
            {
                "status": RunProgressState.INCOMPLETE,
                "completed_pages": (0,),
                "incomplete_pages": (0,),
            },
            "both completed and incomplete",
        ),
        (
            {
                "status": RunProgressState.FAILED,
                "completed_pages": (),
                "incomplete_pages": (1,),
            },
            "unsettled selected pages must match an incomplete run",
        ),
        (
            {"status": RunProgressState.FAILED, "completed_pages": ()},
            "a failed run requires at least one failed stage",
        ),
        (
            {
                "status": RunProgressState.INCOMPLETE,
                "completed_pages": (),
                "incomplete_pages": (1,),
                "dispatched_stages": (BookStage.TRANSLATE, BookStage.OCR),
            },
            "canonical pipeline order",
        ),
    ],
)
def test_report_refuses_to_describe_unsettled_work_as_settled(
    overrides: dict[str, object], match: str
) -> None:
    fields: dict[str, object] = {
        "document_id": DOCUMENT_ID,
        "started_at": NOW,
        "updated_at": NOW,
        "page_count": 2,
        "selected_pages": (0, 1),
    }
    fields.update(overrides)
    with pytest.raises(ValidationError, match=match):
        FullBookRunReport(**fields)  # type: ignore[arg-type]


def test_v1_run_spec_migrates_to_authoritative_v2_requirements() -> None:
    stages = (BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF)
    migrated = FullBookRunSpec.model_validate(
        {
            "schema_version": 1,
            "document_id": DOCUMENT_ID,
            "source_sha256": DOCUMENT_ID,
            "page_count": 3,
            "stages": stages,
            "stage_configs": stage_configs(stages),
            "reference_pages": (2,),
            "execute_pages": (0, 2),
        }
    )

    assert migrated.schema_version == 2
    assert migrated.deliverable_pages == (0,)
    assert migrated.prerequisite_pages == (2,)
    assert migrated.requirement_for(2).terminal_stage is BookStage.OCR
    assert migrated.requirement_for(0).dependencies == (
        PageDependencyRequirement(
            prerequisite_page_index=2,
            consumer_stage=BookStage.TRANSLATE,
            required_stage=BookStage.OCR,
        ),
    )
    persisted = migrated.model_dump(mode="json")
    assert persisted["schema_version"] == 2
    assert "execute_pages" not in persisted


def test_prerequisite_stops_at_last_context_stage_and_is_never_proofed(
    tmp_path: Path,
) -> None:
    stages = (BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF)
    spec = FullBookRunSpec(
        document_id=DOCUMENT_ID,
        source_sha256=DOCUMENT_ID,
        page_count=2,
        stages=stages,
        stage_configs=stage_configs(stages),
        page_requirements=(
            PageRequirement(
                page_index=0,
                role=PageRole.DELIVERABLE,
                terminal_stage=BookStage.PROOF,
                dependencies=(
                    PageDependencyRequirement(
                        prerequisite_page_index=1,
                        consumer_stage=BookStage.TRANSLATE,
                        required_stage=BookStage.OCR,
                    ),
                ),
            ),
            PageRequirement(
                page_index=1,
                role=PageRole.CONTEXT_PREREQUISITE,
                terminal_stage=BookStage.OCR,
            ),
        ),
        reference_pages=(1,),
    )
    tasks: list[StageTask] = []

    def worker(task: StageTask) -> StageOutcome:
        tasks.append(task)
        return StageOutcome(
            status=StageOutcomeStatus.COMPLETE,
            output_artifact=write_output(task),
        )

    report = run_full_book(spec, tmp_path, worker=worker, clock=lambda: NOW)

    assert report.completed_pages == (0, 1)
    assert [(task.page_index, task.stage) for task in tasks] == [
        (1, BookStage.OCR),
        (0, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (0, BookStage.PROOF),
    ]
    translation = next(task for task in tasks if task.stage is BookStage.TRANSLATE)
    assert translation.consumed_dependencies == (
        ConsumedArtifactDependency(
            prerequisite_page_index=1,
            required_stage=BookStage.OCR,
            artifact_path="pages/page-0002/ocr.json",
            artifact_sha256=translation.consumed_dependencies[0].artifact_sha256,
        ),
    )
    stale_path = tmp_path / "pages/page-0002/proof.json"
    stale_path.write_text('{"stale":"proof finding"}', encoding="utf-8")
    ledger = read_ledger(tmp_path / LEDGER_ARTIFACT_NAME)
    stale_proof = StageEntry(
        stage=BookStage.PROOF,
        state=StageState.NEEDS_REVIEW,
        attempts=1,
        updated_at=ledger.updated_at,
        input_identity=OTHER_DIGEST,
        config_identity=OTHER_DIGEST,
        output_artifact=stale_path.relative_to(tmp_path).as_posix(),
        output_sha256=hashlib.sha256(stale_path.read_bytes()).hexdigest(),
        detail="stale prerequisite-only proof finding",
    )
    pages = list(ledger.pages)
    prerequisite = pages[1]
    pages[1] = PageLedger(
        page_index=1,
        stages=tuple(
            stale_proof if entry.stage is BookStage.PROOF else entry
            for entry in prerequisite.stages
        ),
    )
    write_ledger(
        tmp_path / LEDGER_ARTIFACT_NAME,
        ledger.model_copy(update={"pages": tuple(pages)}),
    )
    unexpected: list[StageKey] = []
    resumed = run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(unexpected),
        clock=lambda: NOW,
    )
    assert unexpected == []
    assert resumed.status is RunProgressState.COMPLETE
    assert resumed.reviews == ()


def test_changed_context_hash_invalidates_only_its_consumer(tmp_path: Path) -> None:
    stages = (BookStage.OCR, BookStage.TRANSLATE, BookStage.PROOF)
    spec = FullBookRunSpec(
        document_id=DOCUMENT_ID,
        source_sha256=DOCUMENT_ID,
        page_count=3,
        stages=stages,
        stage_configs=stage_configs(stages),
        page_requirements=(
            PageRequirement(
                page_index=0,
                role=PageRole.DELIVERABLE,
                terminal_stage=BookStage.PROOF,
                dependencies=(
                    PageDependencyRequirement(
                        prerequisite_page_index=2,
                        consumer_stage=BookStage.TRANSLATE,
                        required_stage=BookStage.OCR,
                    ),
                ),
            ),
            PageRequirement(
                page_index=1,
                role=PageRole.DELIVERABLE,
                terminal_stage=BookStage.PROOF,
            ),
            PageRequirement(
                page_index=2,
                role=PageRole.CONTEXT_PREREQUISITE,
                terminal_stage=BookStage.OCR,
            ),
        ),
        reference_pages=(2,),
    )
    run_full_book(
        spec,
        tmp_path,
        worker=recording_worker([]),
        clock=lambda: NOW,
    )
    prerequisite = tmp_path / "pages/page-0003/ocr.json"
    prerequisite.write_text('{"changed":true}', encoding="utf-8")
    rerun: list[StageKey] = []

    run_full_book(
        spec,
        tmp_path,
        worker=recording_worker(rerun, nonce="v2"),
        clock=lambda: NOW,
    )

    assert rerun == [
        (2, BookStage.OCR),
        (0, BookStage.TRANSLATE),
        (0, BookStage.PROOF),
    ]
