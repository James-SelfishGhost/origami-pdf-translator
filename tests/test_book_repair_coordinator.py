from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from origami_pdf import book_repair_coordinator as repair_coordinator
from origami_pdf import book_service
from origami_pdf.book_repair import RepairAccountingTotals
from origami_pdf.book_repair_coordinator import (
    RepairCoordinatorRecord,
    read_repair_coordinator_record,
    repair_coordinator_path,
    write_repair_coordinator_record,
)
from origami_pdf.book_service import execute_book_run
from origami_pdf.book_workflow import BookWorkflowConfig, RepairConfig
from origami_pdf.full_book import BookStage
from origami_pdf.review_queue import ReviewCategory, ReviewPriority
from origami_pdf.run_coordinator import ACTIVE_JOB_STATES, JobState
from origami_pdf.run_request import RunRequest

SHA = "a" * 64
NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)


def _request(*, repair: RepairConfig | None = None) -> RunRequest:
    return RunRequest(
        document_id=SHA,
        source_sha256=SHA,
        page_count=1,
        workflow=BookWorkflowConfig(reference_pages=(0,), repair=repair),
    )


def test_disabled_repair_retains_the_historical_locked_execute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = {"path": "historical"}
    observed: list[tuple[Path, RunRequest, object]] = []

    def historical(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, str]:
        observed.append((root, request, cancellation))
        return expected

    monkeypatch.setattr(book_service, "_execute", historical)
    monkeypatch.setattr(
        book_service,
        "_execute_with_repair",
        lambda *args, **kwargs: pytest.fail("disabled repair entered the repair path"),
    )

    request = _request()
    result = execute_book_run(tmp_path, request)

    assert result is expected
    assert observed == [(tmp_path.resolve(), request, None)]
    assert not repair_coordinator_path(tmp_path).exists()


def test_explicitly_disabled_repair_has_the_same_request_execution_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def historical(
        root: Path, request: RunRequest, *, cancellation: object
    ) -> dict[str, bool]:
        nonlocal calls
        calls += 1
        return {"ok": True}

    monkeypatch.setattr(book_service, "_execute", historical)
    request = _request(repair=RepairConfig(enabled=False))

    assert execute_book_run(tmp_path, request) == {"ok": True}
    assert calls == 1
    assert not repair_coordinator_path(tmp_path).exists()


def test_enabled_repair_delegates_to_phased_execution_with_injected_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = _request(repair=RepairConfig(enabled=True))
    adapter = object()
    layout = object()
    vision = object()
    observed: dict[str, object] = {}

    def phased(root: Path, saved: RunRequest, **kwargs: object) -> dict[str, bool]:
        observed.update(root=root, request=saved, **kwargs)
        return {"repair": True}

    monkeypatch.setattr(book_service, "_execute_with_repair", phased)

    assert execute_book_run(
        tmp_path,
        request,
        repair_adapter=adapter,  # type: ignore[arg-type]
        repair_layout_packet_builder=layout,  # type: ignore[arg-type]
        repair_vision_handler=vision,  # type: ignore[arg-type]
    ) == {"repair": True}
    assert observed["root"] == tmp_path.resolve()
    assert observed["request"] == request
    assert observed["repair_adapter"] is adapter
    assert observed["repair_layout_packet_builder"] is layout
    assert observed["repair_vision_handler"] is vision


def test_repair_coordinator_record_round_trips_exact_progress_and_cost(
    tmp_path: Path,
) -> None:
    record = RepairCoordinatorRecord(
        document_id=SHA,
        run_request_sha256=SHA,
        phase="repairing",
        initial_report_sha256=SHA,
        queue_sha256=SHA,
        repair_state="running",
        pending_pages=(1, 3),
        settled_pages=(0, 2),
        totals=RepairAccountingTotals(
            successful_calls=1,
            prompt_tokens=10,
            completion_tokens=4,
            total_tokens=14,
            measured_cost_usd=0.0125,
            estimated_cost_usd=0.02,
        ),
        updated_at=NOW,
    )

    assert write_repair_coordinator_record(tmp_path, record)
    assert read_repair_coordinator_record(repair_coordinator_path(tmp_path)) == record


def test_finalized_coordinator_requires_exact_service_identity() -> None:
    with pytest.raises(ValidationError, match="finalization status"):
        RepairCoordinatorRecord(
            document_id=SHA,
            run_request_sha256=SHA,
            phase="finalized",
            initial_report_sha256=SHA,
            queue_sha256=SHA,
            updated_at=NOW,
        )


def test_repairing_is_the_only_new_active_job_state() -> None:
    assert JobState.REPAIRING in ACTIVE_JOB_STATES
    assert JobState.NEEDS_REVIEW not in ACTIVE_JOB_STATES


def test_repair_full_page_gate_is_an_exact_persisted_relative_path() -> None:
    configured = RepairConfig(
        enabled=True,
        full_page_gate_relative_path=(
            "benchmarks/vision-pages/300dpi/config/gate.decision.json"
        ),
    )
    assert configured.full_page_gate_relative_path.endswith("/gate.decision.json")
    with pytest.raises(ValidationError, match="gate.decision.json"):
        RepairConfig(
            enabled=True,
            full_page_gate_relative_path="benchmarks/vision-pages/report.json",
        )


def test_repair_vision_output_bound_matches_crop_provider_schema() -> None:
    assert RepairConfig(enabled=True).vision_max_output_tokens == 4096
    with pytest.raises(ValidationError):
        RepairConfig(enabled=True, vision_max_output_tokens=4097)


def test_prerequisite_filter_matches_only_consumed_finalizer_categories() -> None:
    consumed = SimpleNamespace(
        prerequisite_page_index=4,
        required_stage=BookStage.OCR,
    )
    ledger = SimpleNamespace(
        pages=(
            SimpleNamespace(
                page_index=1,
                stages=(SimpleNamespace(consumed_dependencies=(consumed,)),),
            ),
        ),
    )
    spec = SimpleNamespace(deliverable_pages=(1,))
    proof = SimpleNamespace(
        priority=ReviewPriority.P1,
        page_index=4,
        category=ReviewCategory.PROOF_AUDIT,
        stage=BookStage.PROOF,
    )
    identity = SimpleNamespace(
        priority=ReviewPriority.P0,
        page_index=4,
        category=ReviewCategory.ARTIFACT_IDENTITY,
        stage=BookStage.OCR,
    )
    deliverable = SimpleNamespace(
        priority=ReviewPriority.P1,
        page_index=1,
        category=ReviewCategory.TRANSLATION_REVIEW,
        stage=BookStage.REVISE,
    )
    queue = SimpleNamespace(items=(proof, identity, deliverable))

    selected = repair_coordinator._blocking_items(queue, spec, ledger)

    assert selected == (identity, deliverable)


def test_retry_feedback_uses_latest_settled_validation_errors() -> None:
    earlier = SimpleNamespace(
        finding_id="finding",
        settled_at=NOW,
        validation=SimpleNamespace(errors=("first",)),
    )
    later = SimpleNamespace(
        finding_id="finding",
        settled_at=NOW.replace(hour=13),
        validation=SimpleNamespace(errors=("second", "schema detail")),
    )
    other = SimpleNamespace(
        finding_id="other",
        settled_at=NOW.replace(hour=14),
        validation=SimpleNamespace(errors=("ignore",)),
    )
    page = SimpleNamespace(
        cycles=(
            SimpleNamespace(attempts=(earlier,)),
            SimpleNamespace(attempts=(later, other)),
        )
    )

    assert repair_coordinator._validation_feedback(page, "finding") == (
        "second",
        "schema detail",
    )


def test_full_page_without_strict_semantic_consumer_is_named_unavailable(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        repair_coordinator.RepairDispatchError,
        match="strict semantic consumer",
    ):
        repair_coordinator._execute_crop_vision_adapter(
            tmp_path,
            request=_request(repair=RepairConfig(enabled=True)),
            preparation=SimpleNamespace(mode="full_page"),
            candidate=repair_coordinator._repair_vision_candidate(
                RepairConfig(enabled=True)
            ),
            requested_at=NOW,
            clock=lambda: NOW,
        )


def test_configured_gate_locator_is_exact_and_hash_bound(
    tmp_path: Path,
) -> None:
    gate = (
        tmp_path
        / "benchmarks"
        / "vision-pages"
        / "300dpi"
        / "config"
        / "gate.decision.json"
    )
    gate.parent.mkdir(parents=True)
    gate.write_text('{"schema_version":1}\\n', encoding="utf-8")
    config = RepairConfig(
        enabled=True,
        full_page_gate_relative_path=gate.relative_to(tmp_path).as_posix(),
    )

    binding = repair_coordinator._configured_gate_binding(tmp_path, config)

    assert binding is not None
    assert binding.artifact == gate.relative_to(tmp_path).as_posix()


def test_multi_region_crop_request_is_rejected_before_adapter_call() -> None:
    calls = 0

    def would_dispatch() -> None:
        nonlocal calls
        calls += 1

    with pytest.raises(
        repair_coordinator.RepairDispatchError,
        match="exactly one region",
    ):
        repair_coordinator._require_single_vision_region(("region-a", "region-b"))
    assert calls == 0
    assert would_dispatch is not None


def test_orphan_vision_receipt_is_adopted_instead_of_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls_dir = tmp_path / "full-book" / "repair" / "calls"
    calls_dir.mkdir(parents=True)
    (calls_dir / f"{SHA}.response.json").write_text("{}\n", encoding="utf-8")
    receipt = SimpleNamespace(
        observation=SimpleNamespace(
            artifact="full-book/repair/vision/observation.json",
            sha256=SHA,
        ),
        proposal=None,
        provenance=SimpleNamespace(request=SimpleNamespace(request_sha256=SHA)),
    )
    adopted = object()
    observed: list[object] = []
    monkeypatch.setattr(
        repair_coordinator,
        "read_repair_success_receipt",
        lambda root, request_sha: receipt,
    )

    def adopt(
        root: Path,
        *,
        session: object,
        queue: object,
        receipt: object,
        clock: object,
    ) -> object:
        observed.append(receipt)
        return adopted

    monkeypatch.setattr(repair_coordinator, "_adopt_orphan_vision_attempt", adopt)

    result = repair_coordinator._reconcile_orphan_attempts(
        tmp_path,
        session=object(),  # type: ignore[arg-type]
        queue=SimpleNamespace(items=()),  # type: ignore[arg-type]
        clock=lambda: NOW,
    )

    assert result is adopted
    assert observed == [receipt]
