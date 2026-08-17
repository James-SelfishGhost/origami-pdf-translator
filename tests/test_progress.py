from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.progress import (
    PageProgressState,
    RunProgress,
    RunProgressState,
    create_progress,
    finalize_progress,
    read_progress,
    update_page_progress,
    write_progress,
)

DOCUMENT_ID = "a" * 64


def test_progress_schema_is_strict_aware_and_supports_full_books() -> None:
    now = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    progress = create_progress(DOCUMENT_ID, tuple(range(120)), clock=lambda: now)

    assert len(progress.pages) == 120
    assert progress.pages[119].page_index == 119
    payload = progress.model_dump(mode="json")

    unknown = {**payload, "unexpected": True}
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RunProgress.model_validate_json(json.dumps(unknown))

    naive = {**payload, "updated_at": "2026-08-16T12:00:00"}
    with pytest.raises(ValidationError, match="timezone-aware"):
        RunProgress.model_validate_json(json.dumps(naive))

    escaped = json.loads(json.dumps(payload))
    escaped["pages"][0]["source_artifact"] = "../source.pdf"
    with pytest.raises(ValidationError, match="normalized relative"):
        RunProgress.model_validate_json(json.dumps(escaped))


@pytest.mark.parametrize(
    "path", ["/tmp/proof.pdf", "a//proof.pdf", "a/./proof.pdf", "a\\proof.pdf"]
)
def test_progress_rejects_non_normalized_artifact_paths(path: str) -> None:
    now = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    progress = create_progress(DOCUMENT_ID, (0,), clock=lambda: now)
    payload = progress.model_dump(mode="json")
    payload["pages"][0]["source_artifact"] = path

    with pytest.raises(ValidationError):
        RunProgress.model_validate_json(json.dumps(payload))


def test_progress_advances_atomically_and_round_trips(tmp_path: Path) -> None:
    start = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    running_at = start + timedelta(seconds=1)
    complete_at = start + timedelta(seconds=2)
    finalized_at = start + timedelta(seconds=3)
    path = tmp_path / "progress.json"

    progress = create_progress(DOCUMENT_ID, (0, 4), clock=lambda: start)
    assert write_progress(path, progress)
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="rendering page 1",
        clock=lambda: running_at,
    )
    write_progress(path, progress)
    assert read_progress(path).pages[0].state is PageProgressState.RUNNING

    progress = update_page_progress(
        progress,
        0,
        PageProgressState.COMPLETE,
        stage="page 1 complete",
        clock=lambda: complete_at,
        source_artifact="pages/page-0001/proof.source.pdf",
        output_artifact="pages/page-0001/proof.pdf",
        audit_artifact="pages/page-0001/audit.json",
    )
    with pytest.raises(ValueError, match="invalid page progress transition"):
        update_page_progress(
            progress,
            0,
            PageProgressState.RUNNING,
            stage="retry",
            clock=lambda: finalized_at,
        )

    progress = update_page_progress(
        progress,
        4,
        PageProgressState.RUNNING,
        stage="rendering page 5",
        clock=lambda: complete_at,
    )
    progress = update_page_progress(
        progress,
        4,
        PageProgressState.NEEDS_REVIEW,
        stage="page 5 needs review",
        clock=lambda: finalized_at,
    )
    progress = finalize_progress(
        progress,
        result_artifact="packet.audit.json",
        report_artifact="packet.report.html",
        clock=lambda: finalized_at,
    )
    write_progress(path, progress)

    persisted = read_progress(path)
    assert persisted.status is RunProgressState.NEEDS_REVIEW
    assert [page.page_index for page in persisted.pages] == [0, 4]
    assert not list(tmp_path.glob(".progress.json.*.tmp"))


def test_explicit_complete_finalization_records_effectively_accepted_page() -> None:
    start = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    finished = start + timedelta(seconds=1)
    progress = create_progress(DOCUMENT_ID, (0,), clock=lambda: start)
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="rendering page 1",
        clock=lambda: start,
    )
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.NEEDS_REVIEW,
        stage="page 1 residue requires waiver",
        clock=lambda: start,
    )

    progress = finalize_progress(
        progress,
        result_artifact="packet.audit.json",
        report_artifact="packet.report.html",
        final_status=RunProgressState.COMPLETE,
        clock=lambda: finished,
    )

    assert progress.status is RunProgressState.COMPLETE
    assert progress.pages[0].state is PageProgressState.COMPLETE
    assert progress.pages[0].stage == "accepted by final run audit"
    assert progress.pages[0].updated_at == finished


def test_running_page_refreshes_its_stage_without_finishing() -> None:
    start = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    later = start + timedelta(seconds=1)
    progress = create_progress(DOCUMENT_ID, (0,), clock=lambda: start)
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="page 1 ocr",
        clock=lambda: start,
    )

    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="page 1 translate",
        clock=lambda: later,
    )

    assert progress.pages[0].state is PageProgressState.RUNNING
    assert progress.pages[0].stage == "page 1 translate"
    assert progress.pages[0].updated_at == later
    assert progress.status is RunProgressState.RUNNING


def test_needs_review_page_can_reenter_running_for_a_corrective_stage() -> None:
    start = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    corrective_at = start + timedelta(seconds=1)
    progress = create_progress(DOCUMENT_ID, (0,), clock=lambda: start)
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="page 1 revise",
        clock=lambda: start,
    )
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.NEEDS_REVIEW,
        stage="page 1 revise awaiting review",
        clock=lambda: start,
        output_artifact="review/page-0001.json",
    )

    corrected = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="page 1 vision_correct",
        clock=lambda: corrective_at,
    )

    assert corrected.pages[0].state is PageProgressState.RUNNING
    assert corrected.pages[0].stage == "page 1 vision_correct"
    assert corrected.pages[0].output_artifact is None
    assert corrected.pages[0].updated_at == corrective_at


@pytest.mark.parametrize(
    "state",
    [
        PageProgressState.PENDING,
        PageProgressState.COMPLETE,
        PageProgressState.NEEDS_REVIEW,
        PageProgressState.FAILED,
    ],
)
def test_complete_page_remains_terminal(state: PageProgressState) -> None:
    start = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    progress = create_progress(DOCUMENT_ID, (0,), clock=lambda: start)
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.RUNNING,
        stage="page 1 proof",
        clock=lambda: start,
    )
    progress = update_page_progress(
        progress,
        0,
        PageProgressState.COMPLETE,
        stage="page 1 accepted",
        clock=lambda: start,
    )

    with pytest.raises(ValueError, match="invalid page progress transition"):
        update_page_progress(
            progress,
            0,
            state,
            stage="invalid reopening",
            clock=lambda: start,
        )
