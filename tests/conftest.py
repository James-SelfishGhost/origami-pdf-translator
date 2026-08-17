from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _remove_ci_terminal_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep Typer/Rich output inside Click's isolated test runner."""

    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
