from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from typer.main import get_command
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.progress import RunProgressState
from origami_pdf.review_queue import ReviewQueueStatus
from origami_pdf.translation import DEFAULT_CORRECTIVE_FALLBACK_MODEL

RUNNER = CliRunner()


def test_run_book_help_exposes_resumable_controls_without_cost_budgets() -> None:
    command = get_command(cli.app)
    run_book = command.get_command(None, "run-book")
    assert run_book is not None
    options = {
        option
        for parameter in run_book.params
        for option in getattr(parameter, "opts", ())
    }
    assert "--decision" in options
    assert "--pages" in options
    assert "--max-api-concurrency" in options
    assert "--max-page-workers" in options
    assert "--max-attempts" in options
    assert "--max-output-tokens" in options
    assert "--fallback-model" in options
    assert "--vision-corrective-config" in options
    fallback = next(
        parameter
        for parameter in run_book.params
        if "--fallback-model" in getattr(parameter, "opts", ())
    )
    assert fallback.default == DEFAULT_CORRECTIVE_FALLBACK_MODEL
    assert all("max-estimated" not in option for option in options)


def test_init_book_decision_help_distinguishes_configuration_from_acceptance() -> None:
    result = RUNNER.invoke(
        cli.app, ["init-book-decision", "--help"], terminal_width=200
    )

    assert result.exit_code == 0
    assert "accepts and waives nothing" in result.output
    assert "--reviewer" in result.output


def test_review_book_help_exposes_deterministic_queue_inputs() -> None:
    result = RUNNER.invoke(cli.app, ["review-book", "--help"], terminal_width=200)

    assert result.exit_code == 0
    assert "--include-informational" in result.output
    assert "--primary-ocr-backend" in result.output
    assert "--secondary-ocr-backend" in result.output


def test_finalization_uses_canonical_stage_report_not_advisory_queue() -> None:
    complete: Any = SimpleNamespace(
        status=RunProgressState.COMPLETE,
        failures=(),
        reviews=(),
    )
    advisory_queue: Any = SimpleNamespace(status=ReviewQueueStatus.BLOCKED)

    assert cli._book_run_finalization_blockers(complete, advisory_queue) == []

    incomplete: Any = SimpleNamespace(
        status=RunProgressState.NEEDS_REVIEW,
        failures=(object(),),
        reviews=(object(),),
    )
    assert cli._book_run_finalization_blockers(incomplete, advisory_queue) == [
        "full-book run status is needs_review",
        "1 failed stage outcome(s) remain",
        "1 review-blocked stage outcome(s) remain",
    ]
