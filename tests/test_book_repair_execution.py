from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import origami_pdf.book_repair as repair_module
from origami_pdf.book_repair import (
    BookRepairError,
    LayoutAuditPolicyEvidence,
    RepairAccountingTotals,
    RepairAttemptRecord,
    RepairCallFailureReceipt,
    RepairCallProvenance,
    RepairCallSuccessReceipt,
    RepairConvergenceDecision,
    RepairCropEvidence,
    RepairCycleFingerprint,
    RepairCycleRecord,
    RepairFailedProposalDispatchResult,
    RepairFinding,
    RepairImageEvidence,
    RepairLayoutModelResponse,
    RepairPageBinding,
    RepairPageIdentity,
    RepairPageRecord,
    RepairProposalValidation,
    RepairProviderResponse,
    RepairRequestIdentity,
    RepairSession,
    RepairTextModelResponse,
    RepairUsage,
    RepairVisionAdapterExecution,
    RepairVisionPreparation,
    account_repair_receipt,
    build_repair_request_identity,
    evaluate_repair_convergence,
    prepare_repair_vision_evidence,
    read_repair_session,
    repair_call_path,
    repair_cycle_input_sha256,
    repair_page_path,
    repair_request_sha256,
    repair_session_id,
    write_repair_page,
    write_repair_session,
)
from origami_pdf.book_workflow import RepairConfig
from origami_pdf.full_book import PageRole, StageOutcomeStatus
from origami_pdf.manifest import atomic_write_json
from origami_pdf.review_rerun import (
    ReviewRerunPinnedArtifact,
    ReviewRerunVisionObservation,
)
from origami_pdf.run_request import (
    PrivacySettings,
    RunRequest,
    default_run_request,
    run_request_path,
    write_run_request,
)
from origami_pdf.translation.vision import VisionCandidate

NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)
DOCUMENT = hashlib.sha256(b"repair-execution-document").hexdigest()
RUN_REQUEST = hashlib.sha256(b"repair-execution-request").hexdigest()
ARTIFACT = hashlib.sha256(b"repair-execution-artifact").hexdigest()
RESPONSE = hashlib.sha256(b"repair-execution-response").hexdigest()


def _binding(path: str) -> ReviewRerunPinnedArtifact:
    return ReviewRerunPinnedArtifact(artifact=path, sha256=ARTIFACT)


def _request(*, attempt: int = 1) -> RepairRequestIdentity:
    return build_repair_request_identity(
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        config=RepairConfig(enabled=True),
        page_index=7,
        finding_id="finding-1",
        cycle_number=1,
        attempt_number=attempt,
        role="repair_text",
        prompt_version="origami-repair-text-v1",
        input_artifacts=(_binding("full-book/review-queue.json"),),
        evidence_packet_sha256=hashlib.sha256(b"packet").hexdigest(),
        zdr=True,
        allow_unpriced_model=False,
    )


def _provenance(
    request: RepairRequestIdentity, *, actual: float | None = 0.01
) -> RepairCallProvenance:
    return RepairCallProvenance(
        request=request,
        resolved_model=request.requested_model,
        provider="test-provider",
        usage=RepairUsage(
            prompt_tokens=10,
            completion_tokens=4,
            reasoning_tokens=1,
            total_tokens=15,
        ),
        actual_cost_usd=actual,
        predicted_cost_usd=0.02,
        started_at=NOW,
        settled_at=NOW,
    )


def test_cycle_identity_ignores_scheduler_position_but_not_meaning() -> None:
    first = _request(attempt=1)
    second = _request(attempt=2)
    assert first.request_sha256 != second.request_sha256
    assert repair_cycle_input_sha256(first) == repair_cycle_input_sha256(second)

    changed = second.model_copy(
        update={
            "validation_feedback_sha256": hashlib.sha256(
                b"narrower evidence"
            ).hexdigest(),
        }
    )
    payload = changed.model_dump(mode="json", exclude={"request_sha256"})
    changed = RepairRequestIdentity.model_validate_json(
        json.dumps({**payload, "request_sha256": repair_request_sha256(payload)})
    )
    assert repair_cycle_input_sha256(first) != repair_cycle_input_sha256(changed)


def test_strict_text_and_layout_responses_refuse_policy_authority() -> None:
    text = {
        "finding_id": "finding-1",
        "rationale": "Preserve IN.",
        "confidence": 0.9,
        "proposal": {
            "action": "translation_revision",
            "region_id": "r1",
            "english": "Fold IN.",
            "severity": "error",
            "category": "preserved_token",
            "rationale": "The source label is explicit.",
        },
    }
    assert (
        RepairTextModelResponse.model_validate(text).proposal.action
        == "translation_revision"
    )
    with pytest.raises(ValidationError):
        RepairTextModelResponse.model_validate({**text, "accepted": True})

    layout = {
        "finding_id": "finding-1",
        "rationale": "Move the text box only.",
        "confidence": 0.8,
        "proposal": {
            "action": "layout_revision",
            "region_id": "r1",
            "replacement_box": {"left": 0.1, "top": 0.1, "right": 0.3, "bottom": 0.2},
            "reason": "Avoid clipping.",
            "audit_threshold": 0.0,
        },
    }
    with pytest.raises(ValidationError):
        RepairLayoutModelResponse.model_validate(layout)


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        (
            {
                "canonical_before_sha256s": (ARTIFACT,),
                "canonical_after_sha256s": (ARTIFACT,),
            },
            "no_op",
        ),
        (
            {"proof_before_sha256": ARTIFACT, "proof_after_sha256": ARTIFACT},
            "proof_hash_stall",
        ),
        ({}, "unchanged_finding_set"),
    ],
)
def test_convergence_guards_are_terminal(
    updates: dict[str, object], reason: str
) -> None:
    fingerprint = RepairCycleFingerprint(
        request_sha256=_request().request_sha256,
        evidence_packet_sha256=hashlib.sha256(b"packet").hexdigest(),
        finding_ids=("finding-1",),
    )
    decision = evaluate_repair_convergence(
        current_finding_ids=("finding-1",),
        resulting_finding_ids=("finding-1",),
        cycle_fingerprint=fingerprint,
        attempts_for_finding=1,
        cycle_number=1,
        config=RepairConfig(enabled=True),
        **updates,
    )
    assert decision == RepairConvergenceDecision(
        state="needs_review",
        terminal_reason=reason,
        detail=decision.detail,
    )


def test_attempt_and_cycle_caps_set_named_review_blockers() -> None:
    fingerprint = RepairCycleFingerprint(
        request_sha256=_request().request_sha256,
        evidence_packet_sha256=hashlib.sha256(b"packet").hexdigest(),
        finding_ids=("finding-1",),
    )
    decision = evaluate_repair_convergence(
        current_finding_ids=("finding-1",),
        resulting_finding_ids=("finding-2",),
        cycle_fingerprint=fingerprint,
        attempts_for_finding=3,
        cycle_number=1,
        config=RepairConfig(enabled=True, max_attempts_per_finding=3),
    )
    assert decision.terminal_reason == "attempts_exhausted"


def test_privacy_none_refuses_before_any_image_preparation(tmp_path) -> None:
    base = default_run_request(document_id=DOCUMENT, page_count=114)
    payload = base.model_dump(mode="json")
    payload["workflow"]["repair"] = RepairConfig(enabled=True).model_dump(mode="json")
    payload["privacy"] = PrivacySettings(vision_upload_scope="none").model_dump(
        mode="json"
    )
    request = RunRequest.model_validate_json(json.dumps(payload))
    destination = run_request_path(tmp_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_run_request(destination, request)

    with pytest.raises(BookRepairError, match="scope is none"):
        prepare_repair_vision_evidence(
            tmp_path,
            page_index=7,
            document_id=DOCUMENT,
            region_ids=("r1",),
            config=RepairConfig(enabled=True),
            candidate=VisionCandidate(
                model="openai/gpt-5.6-terra",
                provider="test",
                endpoint_tag="test",
                pricing_snapshot_utc="2026-08-18",
                input_usd_per_million_tokens=1.0,
                output_usd_per_million_tokens=6.0,
                internal_reasoning_usd_per_million_tokens=0.0,
                image_token_model="openai56_32px_grid",
            ),
        )
    assert not (tmp_path / "full-book/repair").exists()


def test_vision_preparation_cannot_claim_full_page_without_gate() -> None:
    image = RepairImageEvidence(
        kind="full_page",
        image=_binding("full-book/repair/vision/input.png"),
        source_image_sha256=ARTIFACT,
        width_px=100,
        height_px=100,
    )
    with pytest.raises(ValidationError, match="exact passing gate"):
        RepairVisionPreparation(
            document_id=DOCUMENT,
            page_index=7,
            mode="full_page",
            crop_manifest=_binding("full-book/repair/vision/crop-manifest.json"),
            source_image=_binding("pages/p0008/source.png"),
            ocr_artifact=_binding("pages/p0008/ocr/yomitoku.json"),
            prior_crop_observation=_binding(
                "full-book/repair/vision/pages/p0008.crop.observation.json"
            ),
            images=(image,),
        )


def test_crop_and_layout_policy_bounds_are_fixed() -> None:
    with pytest.raises(ValidationError, match="whole page"):
        RepairCropEvidence(
            region_id="r1",
            image=_binding("crop.png"),
            pixel_box=(0, 0, 100, 100),
            source_width_px=100,
            source_height_px=100,
            output_width_px=100,
            output_height_px=100,
            image_bytes=10,
        )
    with pytest.raises(ValidationError):
        LayoutAuditPolicyEvidence(
            minimum_font_size_pt=5.9,
            minimum_text_contrast_ratio=4.5,
            minimum_background_sample_pixels=16,
            maximum_background_outlier_fraction=0.015,
            audit_config=_binding("full-book/pages/page-0008/audit.json"),
        )


def test_success_and_billed_invalid_calls_are_accounted_once_by_receipt() -> None:
    request = _request()
    success = RepairCallSuccessReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE,
        proposal=_binding("full-book/repair/proposals/p0008.c01.a01.proposal.json"),
        provenance=_provenance(request),
    )
    failure_request = _request(attempt=2)
    failure = RepairCallFailureReceipt(
        request_sha256=failure_request.request_sha256,
        response_sha256=RESPONSE,
        failure_type="schema",
        message="strict response was malformed",
        provenance=_provenance(failure_request, actual=0.02),
    )
    totals = account_repair_receipt(RepairAccountingTotals(), success)
    totals = account_repair_receipt(totals, failure)
    assert totals.successful_calls == 1
    assert totals.billed_failed_calls == 1
    assert totals.total_tokens == 30
    assert totals.measured_cost_usd == pytest.approx(0.03)


def test_canonical_change_claim_requires_a_rerun_record() -> None:
    finding = RepairFinding(
        finding_id="finding-1",
        priority="P1",
        category="translation_review",
        source_stage="revise",
        region_ids=("r1",),
        evidence=(_binding("full-book/review-queue.json"),),
        rationale="Review failed.",
    )
    base = {
        "identity": RepairPageIdentity(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=hashlib.sha256(b"config").hexdigest(),
            page_index=7,
            page_role=PageRole.DELIVERABLE,
        ),
        "findings": (finding,),
        "created_at": NOW,
        "updated_at": NOW,
    }
    with pytest.raises(ValidationError, match="persisted repair rerun"):
        RepairPageRecord(
            **base,
            canonical_artifacts_changed=("full-book/review/p0008.revisions.json",),
        )
    page = RepairPageRecord(
        **base,
        canonical_artifacts_changed=("full-book/review/p0008.revisions.json",),
        cycles=(
            RepairCycleRecord(
                cycle_number=1,
                finding_ids=("finding-1",),
                rerun=_binding("full-book/rerun/p0008.rerun.json"),
                rerun_state="complete",
                state="running",
                started_at=NOW,
                updated_at=NOW,
            ),
        ),
        state="running",
    )
    assert page.canonical_artifacts_changed


def test_vision_success_receipt_is_accounted_before_observation_wrapper() -> None:
    request = _request()
    receipt = RepairCallSuccessReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE,
        observation=_binding("full-book/repair/vision/observation.json"),
        provenance=_provenance(request),
    )
    assert receipt.proposal is None
    assert receipt.observation is not None
    totals = account_repair_receipt(RepairAccountingTotals(), receipt)
    assert totals.successful_calls == 1
    assert totals.measured_cost_usd == pytest.approx(0.01)


def test_terminal_billed_invalid_dispatch_advances_attempt_cap() -> None:
    request = _request()
    failure = RepairCallFailureReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE,
        failure_type="validation",
        message="preserve token omitted",
        provenance=_provenance(request),
    )
    dispatch = RepairFailedProposalDispatchResult(request=request, receipts=(failure,))
    finding = RepairFinding(
        finding_id=request.finding_id,
        priority="P1",
        category="translation_review",
        source_stage="revise",
        region_ids=("r1",),
        evidence=(_binding("full-book/review-queue.json"),),
        rationale="Review failed.",
    )
    page = RepairPageRecord(
        identity=RepairPageIdentity(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=request.repair_config_sha256,
            page_index=7,
            page_role=PageRole.DELIVERABLE,
        ),
        findings=(finding,),
        created_at=NOW,
        updated_at=NOW,
    )
    session_id = repair_session_id(
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        repair_config_sha256=request.repair_config_sha256,
        initial_queue_sha256=ARTIFACT,
        deliverable_pages=(7,),
    )
    session = RepairSession(
        session_id=session_id,
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        repair_config_sha256=request.repair_config_sha256,
        initial_queue_sha256=ARTIFACT,
        latest_queue_sha256=ARTIFACT,
        deliverable_pages=(7,),
        created_at=NOW,
        updated_at=NOW,
    )
    decision = repair_module._failed_dispatch_convergence(
        page=page,
        session=session,
        request=dispatch.request,
        config=RepairConfig(enabled=True, max_attempts_per_finding=1),
    )
    assert decision.terminal_reason == "attempts_exhausted"


def test_session_totals_deduplicate_receipt_request_identity() -> None:
    request = _request()
    receipt = RepairCallFailureReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE,
        failure_type="schema",
        message="malformed",
        provenance=_provenance(request),
    )
    totals = account_repair_receipt(RepairAccountingTotals(), receipt)
    deduplicated: dict[str, RepairCallFailureReceipt] = {}
    for value in (receipt, receipt):
        deduplicated.setdefault(value.request_sha256, value)
    rebuilt = RepairAccountingTotals()
    for key in sorted(deduplicated):
        rebuilt = account_repair_receipt(rebuilt, deduplicated[key])
    assert rebuilt == totals


@pytest.mark.parametrize("success", [True, False])
def test_replay_after_page_write_reconciles_terminal_session_once(
    tmp_path, success: bool
) -> None:
    request = _request()
    receipt: RepairCallSuccessReceipt | RepairCallFailureReceipt
    if success:
        receipt = RepairCallSuccessReceipt(
            request_sha256=request.request_sha256,
            response_sha256=RESPONSE,
            observation=_binding("full-book/repair/vision/output.json"),
            provenance=_provenance(request),
        )
    else:
        receipt = RepairCallFailureReceipt(
            request_sha256=request.request_sha256,
            response_sha256=RESPONSE,
            failure_type="schema",
            message="malformed billed response",
            provenance=_provenance(request),
        )
    call_path = repair_call_path(tmp_path, request.request_sha256, failed=not success)
    call_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(call_path, receipt)
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=1,
        attempt_number=1,
        role=request.role,
        request_sha256=request.request_sha256,
        call=repair_module._relative_binding(tmp_path, call_path),
        proposal=(
            _binding("full-book/repair/proposals/p0008.c01.a01.proposal.json")
            if success
            else None
        ),
        validation=RepairProposalValidation(
            outcome="passed" if success else "failed",
            errors=() if success else ("malformed billed response",),
        ),
        started_at=NOW,
        settled_at=NOW,
    )
    finding = RepairFinding(
        finding_id=request.finding_id,
        priority="P1",
        category="translation_review",
        source_stage="revise",
        region_ids=("r1",),
        evidence=(_binding("full-book/review-queue.json"),),
        rationale="Review failed.",
    )
    page = RepairPageRecord(
        identity=RepairPageIdentity(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=request.repair_config_sha256,
            page_index=7,
            page_role=PageRole.DELIVERABLE,
        ),
        findings=(finding,),
        cycles=(
            RepairCycleRecord(
                cycle_number=1,
                finding_ids=(request.finding_id,),
                attempts=(attempt,),
                state="needs_review",
                terminal_reason="attempts_exhausted",
                started_at=NOW,
                updated_at=NOW,
            ),
        ),
        state="needs_review",
        terminal_reason="attempts_exhausted",
        created_at=NOW,
        updated_at=NOW,
    )
    write_repair_page(tmp_path, page)
    queue_path = repair_module.review_queue_path(tmp_path)
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_bytes(b"settled queue")
    queue_sha = hashlib.sha256(b"settled queue").hexdigest()
    session = RepairSession(
        session_id=repair_session_id(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=request.repair_config_sha256,
            initial_queue_sha256=queue_sha,
            deliverable_pages=(7,),
        ),
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        repair_config_sha256=request.repair_config_sha256,
        initial_queue_sha256=queue_sha,
        latest_queue_sha256=queue_sha,
        deliverable_pages=(7,),
        state="needs_review",
        terminal_reason="attempts_exhausted",
        created_at=NOW,
        updated_at=NOW,
        completed_at=NOW,
    )
    write_repair_session(tmp_path, session)

    first, _ = repair_module._updated_session_for_page(
        tmp_path,
        session=session,
        page=page,
        receipts=(receipt,),
        already_accounted=True,
        queue_sha256=queue_sha,
        now=NOW,
    )
    second, _ = repair_module._updated_session_for_page(
        tmp_path,
        session=session,
        page=page,
        receipts=(receipt,),
        already_accounted=True,
        queue_sha256=queue_sha,
        now=NOW,
    )

    assert first == second == read_repair_session(tmp_path)
    assert first.state == "needs_review"
    assert first.completed_at == NOW
    assert first.pages == (
        RepairPageBinding(
            page_index=7,
            record=repair_module._relative_binding(
                tmp_path, repair_page_path(tmp_path, 7)
            ),
        ),
    )
    assert first.totals.billed_calls == 1
    assert first.totals.successful_calls == int(success)
    assert first.totals.billed_failed_calls == int(not success)


@pytest.mark.parametrize("mismatch", ["input", "kind", "cardinality", "output"])
def test_billable_vision_mismatch_settles_failure_before_raise(
    tmp_path, monkeypatch, mismatch: str
) -> None:
    config = RepairConfig(enabled=True, max_attempts_per_finding=1)
    candidate = VisionCandidate(
        model=config.vision_model,
        provider="test-provider",
        endpoint_tag="test",
        pricing_snapshot_utc="2026-08-18",
        input_usd_per_million_tokens=1.0,
        output_usd_per_million_tokens=6.0,
        internal_reasoning_usd_per_million_tokens=0.0,
        image_token_model="openai56_32px_grid",
    )
    image = _binding("full-book/repair/vision/crop.png")
    preparation = RepairVisionPreparation(
        document_id=DOCUMENT,
        page_index=7,
        mode="crops",
        crop_manifest=_binding("full-book/repair/vision/crop-manifest.json"),
        source_image=_binding("pages/p0008/source.png"),
        ocr_artifact=_binding("pages/p0008/ocr/yomitoku.json"),
        images=(
            RepairImageEvidence(
                kind="crop",
                image=image,
                source_image_sha256=ARTIFACT,
                width_px=100,
                height_px=100,
            ),
        ),
    )
    request = build_repair_request_identity(
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        config=config,
        page_index=7,
        finding_id="finding-1",
        cycle_number=1,
        attempt_number=1,
        role="repair_vision",
        prompt_version=config.vision_prompt_version,
        input_artifacts=preparation.bindings,
        evidence_packet_sha256=preparation.identity_sha256(),
        zdr=True,
        allow_unpriced_model=False,
    )
    finding = RepairFinding(
        finding_id=request.finding_id,
        priority="P1",
        category="translation_review",
        source_stage="revise",
        region_ids=("r1",),
        evidence=(_binding("full-book/review-queue.json"),),
        rationale="Need vision.",
    )
    page = RepairPageRecord(
        identity=RepairPageIdentity(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=request.repair_config_sha256,
            page_index=7,
            page_role=PageRole.DELIVERABLE,
        ),
        findings=(finding,),
        created_at=NOW,
        updated_at=NOW,
    )
    session = RepairSession(
        session_id=repair_session_id(
            document_id=DOCUMENT,
            run_request_sha256=RUN_REQUEST,
            repair_config_sha256=request.repair_config_sha256,
            initial_queue_sha256=ARTIFACT,
            deliverable_pages=(7,),
        ),
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        repair_config_sha256=request.repair_config_sha256,
        initial_queue_sha256=ARTIFACT,
        latest_queue_sha256=ARTIFACT,
        deliverable_pages=(7,),
        created_at=NOW,
        updated_at=NOW,
    )
    output = _binding("full-book/repair/vision/output.json")
    observed_input = image if mismatch != "input" else _binding("other.png")
    observations = [
        ReviewRerunVisionObservation(
            kind="full_page" if mismatch == "kind" else "crop",
            input=observed_input,
            output=output,
        )
    ]
    if mismatch == "cardinality":
        observations.append(
            ReviewRerunVisionObservation(
                kind="crop", input=_binding("second.png"), output=output
            )
        )
    execution_output = output if mismatch != "output" else _binding("different.json")
    adapter_result = RepairVisionAdapterExecution(
        status=StageOutcomeStatus.COMPLETE,
        output_artifact=execution_output,
        observations=tuple(observations),
        call=RepairProviderResponse(
            structured_output_text='{"observation":"billed"}',
            resolved_model=candidate.model,
            provider=candidate.provider,
            usage=RepairUsage(total_tokens=10),
            actual_cost_usd=0.01,
            predicted_cost_usd=0.02,
            started_at=NOW,
            settled_at=NOW,
        ),
    )
    proposal = SimpleNamespace(
        document_id=DOCUMENT,
        run_request_sha256=RUN_REQUEST,
        page_index=7,
        finding_id="finding-1",
        request_vision_review=object(),
    )
    pinned_request = SimpleNamespace(
        workflow=SimpleNamespace(repair=config, zdr=True),
    )
    persisted: list[RepairFailedProposalDispatchResult] = []
    written: dict[str, RepairCallFailureReceipt] = {}

    monkeypatch.setattr(repair_module, "_verify_binding", lambda *args: None)
    monkeypatch.setattr(repair_module, "read_repair_session", lambda root: session)
    monkeypatch.setattr(
        repair_module,
        "_pinned_repair_run_request",
        lambda *args, **kwargs: pinned_request,
    )
    monkeypatch.setattr(repair_module, "read_repair_page", lambda *args: page)
    monkeypatch.setattr(
        repair_module, "discover_settled_repair_receipt", lambda *args: None
    )
    monkeypatch.setattr(repair_module, "_bounded_json", lambda *args, **kwargs: b"{}")
    monkeypatch.setattr(
        repair_module.RepairProposal,
        "model_validate_json",
        classmethod(lambda cls, payload: proposal),
    )

    def write_failure(root, req, response, *, failure_type, message):
        receipt = RepairCallFailureReceipt(
            request_sha256=req.request_sha256,
            response_sha256=hashlib.sha256(
                response.structured_output_text.encode()
            ).hexdigest(),
            failure_type=failure_type,
            message=message,
            provenance=repair_module._call_provenance(req, response),
        )
        written.setdefault(receipt.request_sha256, receipt)
        return receipt

    monkeypatch.setattr(repair_module, "_write_billed_failure", write_failure)
    monkeypatch.setattr(
        repair_module,
        "persist_failed_repair_attempt",
        lambda root, **kwargs: persisted.append(kwargs["dispatch"]),
    )

    def fake_rerun(root, **kwargs):
        try:
            kwargs["rerun_kwargs"]["correct_vision"]()
        except repair_module.RepairVisionBilledFailure:
            pass
        return object()

    monkeypatch.setattr(repair_module, "run_repair_rerun", fake_rerun)

    with pytest.raises(repair_module.RepairDispatchError):
        repair_module.execute_prepared_vision_rerun(
            tmp_path,
            request=request,
            preparation=preparation,
            candidate=candidate,
            session=_binding("full-book/repair/session.json"),
            proposal=_binding("full-book/repair/proposals/p0008.c01.a01.proposal.json"),
            correct_vision=lambda *args, **kwargs: adapter_result,
            requested_at=NOW,
            reviewer="repair-test",
            reason="vision mismatch",
            clock=lambda: NOW,
        )

    assert len(written) == 1
    assert len(persisted) == 1
    assert persisted[0].receipts[0] == next(iter(written.values()))
    assert (
        repair_module._failed_dispatch_convergence(
            page=page,
            session=session,
            request=request,
            config=config,
        ).terminal_reason
        == "attempts_exhausted"
    )
