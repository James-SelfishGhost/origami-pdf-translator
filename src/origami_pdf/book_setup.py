"""Baseline whole-book configuration a fresh run needs before it can execute.

A run must name every source page it covers before any stage can be scheduled.
That coverage declaration is configuration, never a reviewer's acceptance: it
carries no layout revision and no residue waiver, and an existing decision is
never rewritten by creating one.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from .manifest import atomic_write_json
from .progress import Clock, aware_timestamp, utc_now
from .rendering import BookDecisionFile

#: The default accountable name when a local operator imports through the app.
DEFAULT_BASELINE_REVIEWER = "local-user"

#: The exact note every baseline coverage decision records about itself.
BASELINE_BOOK_DECISION_NOTE = (
    "Baseline whole-book configuration written by init-book-decision. It declares "
    "exact source page coverage only, and records no review acceptance, no layout "
    "revision, and no residue waiver."
)


def baseline_book_decision(
    *,
    document_id: str,
    page_count: int,
    reviewer: str = DEFAULT_BASELINE_REVIEWER,
    clock: Clock = utc_now,
) -> BookDecisionFile:
    """Return the coverage-only decision one whole book needs to be runnable."""

    if page_count < 1:
        raise ValueError("a book decision must cover at least one source page")
    return BookDecisionFile(
        document_id=document_id,
        reviewer=reviewer,
        reviewed_at=aware_timestamp(clock()),
        page_indexes=tuple(range(page_count)),
        layout_revisions=(),
        residue_waivers=(),
        notes=BASELINE_BOOK_DECISION_NOTE,
    )


def book_decision_path(run_dir: str | Path, relative_path: str) -> Path:
    """Confine one run-relative decision reference to its own run directory."""

    relative = PurePosixPath(relative_path)
    if relative.is_absolute() or any(
        part in ("", ".", "..") for part in relative.parts
    ):
        raise ValueError("the decision path must be normalized and relative")
    root = Path(run_dir)
    destination = root.joinpath(*relative.parts)
    if not destination.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError("the decision path escapes its run directory")
    return destination


def ensure_book_decision(
    run_dir: str | Path,
    *,
    document_id: str,
    page_count: int,
    relative_path: str,
    reviewer: str = DEFAULT_BASELINE_REVIEWER,
    clock: Clock = utc_now,
) -> tuple[Path, bool]:
    """Create the baseline coverage decision once, never replacing an existing one.

    Returns the decision path and whether this call created it. Reopening a run
    leaves any persisted decision, including a reviewed one, exactly as it is.
    """

    destination = book_decision_path(run_dir, relative_path)
    if destination.exists():
        return destination, False
    decision = baseline_book_decision(
        document_id=document_id,
        page_count=page_count,
        reviewer=reviewer,
        clock=clock,
    )
    created = atomic_write_json(destination, decision)
    return destination, created


__all__ = [
    "BASELINE_BOOK_DECISION_NOTE",
    "DEFAULT_BASELINE_REVIEWER",
    "baseline_book_decision",
    "book_decision_path",
    "ensure_book_decision",
]
