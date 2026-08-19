"""Focused contracts for immutable post-finalization acceptance."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from origami_pdf import book_acceptance, cli
from origami_pdf.book_acceptance import (
    AcceptanceArtifact,
    AcceptanceAuditEvidence,
    AcceptanceModelProvenance,
    AcceptanceOutputScopeEvidence,
    AcceptancePageAuditEvidence,
    AcceptancePageRole,
    AcceptanceRefusalCode,
    AcceptanceRefused,
    AcceptanceSnapshot,
    acceptance_applicability,
    acceptance_summary,
    approve_run,
    read_current_acceptance,
)
from origami_pdf.full_book import BookStage
from origami_pdf.mutation_lock import (
    RunAcceptedMutationError,
    run_mutation_lock,
)
from origami_pdf.review_queue import ReviewCategory, ReviewPriority

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64
SHA_E = "e" * 64
SHA_F = "f" * 64
NOW = datetime(2026, 8, 18, 12, 30, tzinfo=UTC)


def _artifact(path: str, digest: str) -> AcceptanceArtifact:
    return AcceptanceArtifact(artifact=path, sha256=digest)


def _snapshot(
    *,
    subset: bool = False,
    selected_output_roles: tuple[str, ...] = (
        "translated_pdf",
        "source_reference_pdf",
    ),
) -> tuple[AcceptanceSnapshot, Path]:
    scope_id = SHA_F if subset else None
    result_path = (
        f"full-book/subsets/{scope_id}/finalization.result.json"
        if subset
        else "full-book/finalization.result.json"
    )
    output_root = Path(result_path).parent
    document = _artifact("manifest.json", SHA_A)
    request = _artifact("full-book/run.request.json", SHA_B)
    ledger = _artifact("full_book.ledger.json", SHA_C)
    queue = _artifact("full-book/review-queue.json", SHA_D)
    result = _artifact(result_path, SHA_E)
    manifest = _artifact(f"{output_root}/manifest.json", SHA_A)
    translated = _artifact(f"{output_root}/translated.pdf", SHA_B)
    reference = _artifact(f"{output_root}/reference.pdf", SHA_C)
    report = _artifact(f"{output_root}/report.json", SHA_D)
    final_audit = _artifact(f"{output_root}/audit.json", SHA_E)
    page_evidence = _artifact("full-book/pages/p0001/page.evidence.json", SHA_F)
    proof = _artifact("full-book/pages/p0001/proof.artifact.json", SHA_A)
    roles = (
        AcceptancePageRole(
            page_index=0,
            role="deliverable",
            selected_for_delivery=True,
        ),
    )
    output_scope = AcceptanceOutputScopeEvidence(
        kind="subset" if subset else "whole_book",
        scope_id=scope_id,
        page_count=1,
        ordered_deliverable_pages=(0,),
        page_roles=roles,
        selected_output_roles=selected_output_roles,
        run_spec_sha256=SHA_A,
        stage_config_sha256=SHA_B,
        ledger_sha256=ledger.sha256,
        finalizer_config_sha256=SHA_C,
        dependency_ledger_sha256=SHA_D,
        proof_evidence_sha256=SHA_E,
    )
    audits = AcceptanceAuditEvidence(
        page_audits=(
            AcceptancePageAuditEvidence(
                page_index=0,
                page_evidence=page_evidence,
                proof_artifact=proof,
                page_audit_sha256=SHA_A,
                searchability_evidence_sha256=SHA_B,
                visual_evidence_sha256=SHA_C,
            ),
        ),
        final_audit=final_audit,
        final_audit_evidence_sha256=SHA_D,
        searchability_evidence_sha256=SHA_E,
        visual_evidence_sha256=SHA_F,
    )
    provenance = (
        AcceptanceModelProvenance(
            role="translation",
            requested_model="fixture/model",
            provider="openrouter",
            prompt_version="fixture-v1",
            zdr=True,
            input_mode="text",
            run_request=request,
        ),
    )
    consumed = tuple(
        sorted(
            {
                item.artifact: item
                for item in (
                    document,
                    request,
                    ledger,
                    queue,
                    result,
                    manifest,
                    translated,
                    reference,
                    report,
                    final_audit,
                    page_evidence,
                    proof,
                )
            }.values(),
            key=lambda item: item.artifact,
        )
    )
    fields = {
        "document_id": SHA_A,
        "source_sha256": SHA_A,
        "run_request_sha256": SHA_B,
        "document_manifest": document,
        "run_request": request,
        "ledger": ledger,
        "queue": queue,
        "finalization_result": result,
        "finalization_manifest": manifest,
        "translated_pdf": translated,
        "source_reference_pdf": reference,
        "final_report": report,
        "output_scope": output_scope,
        "audit_evidence": audits,
        "repair": None,
        "model_provenance": provenance,
        "blocking_p0_p1_findings": 0,
        "consumed_artifacts": consumed,
    }
    payload = {
        "schema_version": 1,
        **{
            key: (
                value.model_dump(mode="json")
                if hasattr(value, "model_dump")
                else [item.model_dump(mode="json") for item in value]
                if isinstance(value, tuple)
                else value
            )
            for key, value in fields.items()
        },
    }
    snapshot = AcceptanceSnapshot(
        **fields,
        snapshot_sha256=book_acceptance._canonical_sha256(payload),
    )
    return snapshot, output_root


def _run(tmp_path: Path) -> Path:
    root = tmp_path / SHA_A
    (root / "full-book").mkdir(parents=True)
    return root


def _install_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    *,
    subset: bool = False,
) -> AcceptanceSnapshot:
    snapshot, relative_output = _snapshot(subset=subset)
    monkeypatch.setattr(book_acceptance, "resolve_run_dir", lambda value: root)
    monkeypatch.setattr(
        book_acceptance,
        "_prepare_snapshot",
        lambda *args, **kwargs: (snapshot, root / relative_output),
    )
    return snapshot


@pytest.mark.parametrize("subset", [False, True])
def test_whole_and_subset_acceptance_are_scope_local_and_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    subset: bool,
) -> None:
    root = _run(tmp_path)
    snapshot = _install_snapshot(monkeypatch, root, subset=subset)

    transaction = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="I reviewed this exact passing output.",
        clock=lambda: NOW,
    )

    path = book_acceptance.acceptance_transaction_path(root, transaction)
    assert path.is_file()
    assert path.parent.parent.parent == (
        root / Path(snapshot.finalization_result.artifact).parent / "acceptance"
    )
    assert read_current_acceptance(root) == transaction
    assert acceptance_applicability(root).applicable is True
    summary = acceptance_summary(root, transaction)
    assert summary["scope"] == ("subset" if subset else "whole_book")
    assert summary["transaction_id"] == transaction.transaction_id


def test_exact_replay_is_idempotent_and_changed_comment_appends_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)
    _install_snapshot(monkeypatch, root)
    first = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="Reviewed exact output.",
        clock=lambda: NOW,
    )
    first_path = book_acceptance.acceptance_transaction_path(root, first)
    original = first_path.read_bytes()

    replay = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="Reviewed exact output.",
        clock=lambda: datetime(2026, 8, 19, tzinfo=UTC),
    )
    changed = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="A new explicit decision.",
        clock=lambda: datetime(2026, 8, 20, tzinfo=UTC),
    )

    assert replay == first
    assert first_path.read_bytes() == original
    assert changed.version == 2
    assert changed.transaction_id != first.transaction_id
    transactions = list((root / "full-book/acceptance/v1/transactions").glob("*.json"))
    assert len(transactions) == 2


def test_refusal_is_named_and_mutates_nothing_outside_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)
    monkeypatch.setattr(book_acceptance, "resolve_run_dir", lambda value: root)

    def blocked(*args: object, **kwargs: object) -> object:
        raise AcceptanceRefused(
            AcceptanceRefusalCode.FINALIZATION_NOT_PASSING,
            "finalization status is blocked",
        )

    monkeypatch.setattr(book_acceptance, "_prepare_snapshot", blocked)
    before = {path.relative_to(root) for path in root.rglob("*")}
    with pytest.raises(AcceptanceRefused) as caught:
        approve_run(
            root,
            reviewer="reviewer@example.test",
            comment="Should not be written.",
        )
    after = {path.relative_to(root) for path in root.rglob("*")}

    assert caught.value.code is AcceptanceRefusalCode.FINALIZATION_NOT_PASSING
    assert after == before


def test_external_destination_requires_explicit_acknowledgement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)
    monkeypatch.setattr(book_acceptance, "resolve_run_dir", lambda value: root)
    with pytest.raises(AcceptanceRefused) as caught:
        approve_run(
            root,
            reviewer="reviewer@example.test",
            comment="Reviewed.",
            delivery_destination=tmp_path / "outside.pdf",
        )
    assert (
        caught.value.code is AcceptanceRefusalCode.EXTERNAL_DESTINATION_UNACKNOWLEDGED
    )
    assert not (root / "full-book/acceptance").exists()


def test_naive_acceptance_time_is_a_named_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)
    _install_snapshot(monkeypatch, root)
    with pytest.raises(AcceptanceRefused) as caught:
        approve_run(
            root,
            reviewer="reviewer@example.test",
            comment="Reviewed.",
            clock=lambda: datetime(2026, 8, 18),  # noqa: DTZ001 -- invalid naive fixture
        )
    assert caught.value.code is AcceptanceRefusalCode.INVALID_DECISION
    assert not (root / "full-book/acceptance").exists()


def test_context_prerequisite_selection_is_invalid_in_schema() -> None:
    with pytest.raises(ValueError, match="context prerequisite"):
        AcceptancePageRole(
            page_index=4,
            role="context_prerequisite",
            selected_for_delivery=True,
        )


def test_artifact_collector_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    target = root / "target.json"
    target.write_text("{}", encoding="utf-8")
    link = root / "linked.json"
    link.symlink_to(target)
    collector = book_acceptance._ArtifactCollector(root)

    with pytest.raises(AcceptanceRefused) as traversal:
        collector.consume("../outside.json", label="traversal")
    with pytest.raises(AcceptanceRefused) as symlink:
        collector.consume("linked.json", label="symlink")

    assert traversal.value.code is AcceptanceRefusalCode.PATH_ESCAPE
    assert symlink.value.code is AcceptanceRefusalCode.SYMLINK_ARTIFACT


def test_approve_run_cli_prints_machine_readable_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)

    def refuse(*args: object, **kwargs: object) -> object:
        raise AcceptanceRefused(
            AcceptanceRefusalCode.FINALIZATION_NOT_PASSING,
            "finalization status is blocked",
        )

    monkeypatch.setattr(cli, "approve_run", refuse)
    result = CliRunner().invoke(
        cli.app,
        [
            "approve-run",
            str(root),
            "--reviewer",
            "reviewer@example.test",
            "--comment",
            "Reviewed.",
        ],
    )

    assert result.exit_code == 1
    assert json.loads(result.stdout) == {
        "code": "finalization_not_passing",
        "detail": "finalization status is blocked",
        "status": "refused",
    }


def test_subset_queue_blockers_match_finalizer_scope() -> None:
    consumed = SimpleNamespace(
        prerequisite_page_index=4,
        required_stage=BookStage.OCR,
    )
    ledger = SimpleNamespace(
        pages=(
            SimpleNamespace(
                page_index=0,
                stages=(SimpleNamespace(consumed_dependencies=(consumed,)),),
            ),
        ),
    )
    deliverable = SimpleNamespace(
        priority=ReviewPriority.P1,
        page_index=0,
        category=ReviewCategory.LAYOUT,
        stage=BookStage.PROOF,
    )
    consumed_integrity = SimpleNamespace(
        priority=ReviewPriority.P0,
        page_index=4,
        category=ReviewCategory.ARTIFACT_INTEGRITY,
        stage=BookStage.OCR,
    )
    prerequisite_layout_noise = SimpleNamespace(
        priority=ReviewPriority.P1,
        page_index=4,
        category=ReviewCategory.LAYOUT,
        stage=BookStage.PROOF,
    )
    unscheduled = SimpleNamespace(
        priority=ReviewPriority.P0,
        page_index=9,
        category=ReviewCategory.MISSING_ARTIFACT,
        stage=BookStage.OCR,
    )
    queue = SimpleNamespace(
        items=(
            deliverable,
            consumed_integrity,
            prerequisite_layout_noise,
            unscheduled,
        )
    )

    assert book_acceptance._scope_blocking_queue_items(queue, ledger, (0,)) == (
        deliverable,
        consumed_integrity,
    )


def test_every_canonical_lock_operation_refuses_after_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _run(tmp_path)
    _install_snapshot(monkeypatch, root)
    approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="Reviewed exact output.",
        clock=lambda: NOW,
    )

    for operation in (
        "finalize-whole-book",
        "review-editor-save",
        "review-rerun",
        "book-repair",
        "run-coordinator",
    ):
        with (
            pytest.raises(RunAcceptedMutationError),
            run_mutation_lock(root, operation=operation),
        ):
            pytest.fail("accepted mutation lock unexpectedly opened")

    with run_mutation_lock(root, operation="approve-run"):
        pass
    second = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="A new acceptance-history decision.",
        clock=lambda: datetime(2026, 8, 19, tzinfo=UTC),
    )
    assert second.version == 2


@pytest.mark.parametrize("pointer_kind", ["latest", "index", "history"])
def test_acceptance_readers_reject_symlink_pointer_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pointer_kind: str,
) -> None:
    root = _run(tmp_path)
    _install_snapshot(monkeypatch, root)
    transaction = approve_run(
        root,
        reviewer="reviewer@example.test",
        comment="Reviewed exact output.",
        clock=lambda: NOW,
    )
    acceptance_root = root / "full-book/acceptance/v1"
    if pointer_kind == "latest":
        pointer = acceptance_root / "latest.json"
    elif pointer_kind == "index":
        pointer = acceptance_root / "index.json"
    else:
        pointer = book_acceptance.acceptance_transaction_path(root, transaction)
    external = tmp_path / f"{pointer_kind}.json"
    external.write_bytes(pointer.read_bytes())
    pointer.unlink()
    pointer.symlink_to(external)

    with pytest.raises(AcceptanceRefused) as caught:
        read_current_acceptance(root)
    assert caught.value.code is AcceptanceRefusalCode.ACCEPTANCE_HISTORY_INVALID
