from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.book_repair import (
    BookRepairError,
    RepairCallFailureReceipt,
    RepairCallProvenance,
    RepairCallSuccessReceipt,
    RepairCooperativeStop,
    RepairEscalation,
    RepairModelProvenance,
    RepairPageIdentity,
    RepairPageRecord,
    RepairProposal,
    RepairRequestIdentity,
    RepairSession,
    RepairUsage,
    discover_settled_repair_receipt,
    read_repair_failure_receipt,
    read_repair_page,
    read_repair_proposal,
    read_repair_session,
    repair_call_path,
    repair_page_path,
    repair_proposal_path,
    repair_request_sha256,
    repair_session_id,
    write_repair_failure_receipt,
    write_repair_page,
    write_repair_proposal,
    write_repair_session,
    write_repair_success_receipt,
)
from origami_pdf.book_workflow import RepairConfig
from origami_pdf.full_book import PageRole
from origami_pdf.model_catalog import normalize_openrouter_model
from origami_pdf.review_rerun import ReviewRerunPinnedArtifact
from origami_pdf.run_request import (
    ModelSnapshot,
    PrivacySettings,
    RunRequest,
    default_run_request,
)
from origami_pdf.translation.openrouter import (
    ModelPricePolicy,
    ReasoningConfig,
    TranslationConfigurationError,
)

DOCUMENT_ID = hashlib.sha256(b"slice-3-repair-document").hexdigest()
RUN_REQUEST_SHA = hashlib.sha256(b"slice-3-run-request").hexdigest()
REPAIR_CONFIG_SHA = hashlib.sha256(b"slice-3-repair-config").hexdigest()
QUEUE_SHA = hashlib.sha256(b"slice-3-queue").hexdigest()
ARTIFACT_SHA = hashlib.sha256(b"slice-3-artifact").hexdigest()
RESPONSE_SHA = hashlib.sha256(b"slice-3-response").hexdigest()
NOW = datetime(2026, 8, 18, 12, 0, tzinfo=UTC)


def _binding(path: str) -> ReviewRerunPinnedArtifact:
    return ReviewRerunPinnedArtifact(artifact=path, sha256=ARTIFACT_SHA)


def _repair_request() -> RepairRequestIdentity:
    payload: dict[str, object] = {
        "schema_version": 1,
        "identity_version": "origami-repair-request-v1",
        "document_id": DOCUMENT_ID,
        "run_request_sha256": RUN_REQUEST_SHA,
        "repair_config_sha256": REPAIR_CONFIG_SHA,
        "page_index": 7,
        "finding_id": "proof:7:residue:region-1",
        "cycle_number": 1,
        "attempt_number": 1,
        "role": "repair_text",
        "requested_model": "z-ai/glm-5.2",
        "prompt_version": "origami-repair-text-v1",
        "reasoning": ReasoningConfig().model_dump(mode="json"),
        "input_token_estimator_version": "utf8-byte-envelope-v1",
        "vision_input_mode": None,
        "zdr": True,
        "request_context_limit_tokens": 32_768,
        "max_output_tokens": 2_048,
        "timeout_seconds": 60.0,
        "allow_unpriced_model": False,
        "price_policy": None,
        "input_artifacts": [
            _binding("full-book/pages/p0008/audit.json").model_dump(mode="json")
        ],
        "evidence_artifacts": [],
        "validation_feedback_sha256": None,
    }
    return RepairRequestIdentity.model_validate_json(
        json.dumps({"request_sha256": repair_request_sha256(payload), **payload})
    )


def _proposal_payload() -> dict[str, object]:
    request = _repair_request()
    return {
        "document_id": DOCUMENT_ID,
        "run_request_sha256": RUN_REQUEST_SHA,
        "repair_request_sha256": request.request_sha256,
        "page_index": 7,
        "cycle_number": 1,
        "attempt_number": 1,
        "finding_id": request.finding_id,
        "priority": "P1",
        "input_artifacts": (_binding("full-book/pages/p0008/audit.json"),),
        "rationale": "The finding needs evidence that is not present.",
        "confidence": 0.25,
        "model": RepairModelProvenance(
            role="repair_text",
            requested_model="z-ai/glm-5.2",
            resolved_model="z-ai/glm-5.2",
            provider="streamlake",
            prompt_version="origami-repair-text-v1",
            reasoning=ReasoningConfig(),
            zdr=True,
        ),
        "escalate": RepairEscalation(
            unresolved_issue="Residue location is ambiguous.",
            missing_evidence=("a bounded source crop",),
        ),
    }


def _repair_run_request(repair: RepairConfig, *snapshots: ModelSnapshot) -> RunRequest:
    base = default_run_request(document_id=DOCUMENT_ID, page_count=114)
    payload = base.model_dump(mode="json")
    payload["workflow"]["repair"] = repair.model_dump(mode="json")
    payload["privacy"] = PrivacySettings(vision_upload_scope="crops").model_dump(
        mode="json"
    )
    payload["model_snapshots"] = [
        snapshot.model_dump(mode="json") for snapshot in snapshots
    ]
    return RunRequest.model_validate_json(json.dumps(payload))


def test_absent_repair_keeps_old_request_shape_identity_and_models() -> None:
    request = default_run_request(document_id=DOCUMENT_ID, page_count=114)
    dumped = request.model_dump(mode="json")

    assert "repair" not in dumped["workflow"]
    assert not any(stage.startswith("repair_") for stage in request.stage_models())
    assert (
        RunRequest.model_validate_json(json.dumps(dumped)).request_sha256()
        == request.request_sha256()
    )


def test_enabled_repair_round_trips_and_enters_request_identity() -> None:
    disabled = default_run_request(document_id=DOCUMENT_ID, page_count=114)
    enabled = _repair_run_request(RepairConfig(enabled=True))

    assert RunRequest.model_validate_json(enabled.model_dump_json()) == enabled
    assert enabled.request_sha256() != disabled.request_sha256()
    assert enabled.workflow.repair is not None
    assert enabled.workflow.repair.max_attempts_per_finding == 3
    assert enabled.workflow.repair.max_page_repair_cycles == 2


def test_every_configured_repair_role_is_bound_to_a_stage_model() -> None:
    repair = RepairConfig(
        enabled=True,
        text_model="text/primary",
        text_fallback_model="text/fallback",
        vision_model="vision/primary",
        vision_fallback_model="vision/fallback",
    )
    request = _repair_run_request(repair)

    assert request.stage_models() | {} == {
        "translate": request.workflow.translation_model,
        "revise": request.workflow.review_model,
        "fallback": request.workflow.fallback_model,
        "repair_text": "text/primary",
        "repair_text_fallback": "text/fallback",
        "repair_vision": "vision/primary",
        "repair_vision_fallback": "vision/fallback",
    }


def test_selected_repair_vision_rejects_observed_false_image_capability() -> None:
    repair = RepairConfig(enabled=True, vision_model="vision/text-only")
    snapshot = ModelSnapshot(
        model="vision/text-only",
        input_modalities=("text",),
        output_modalities=("text",),
        image_input=False,
        capability_verified=True,
        observed_at=NOW,
        source="https://openrouter.ai/api/v1/models",
    )

    with pytest.raises(ValidationError, match="image_input capability is false"):
        _repair_run_request(repair, snapshot)


def test_unknown_repair_vision_capability_is_an_explicit_warning_not_a_block() -> None:
    request = _repair_run_request(
        RepairConfig(enabled=True, vision_model="vision/manual")
    )

    assert request.unavailable_routes() == ()
    assert request.unverified_image_models() == ("vision/manual",)
    assert "vision/manual" in request.unverified_models()


def test_catalog_normalizes_observed_modalities_without_route_claims() -> None:
    snapshot = normalize_openrouter_model(
        {
            "id": "vision/model",
            "architecture": {
                "input_modalities": [" IMAGE ", "text", "image"],
                "output_modalities": ["Text"],
            },
        },
        observed_at=NOW,
    )

    assert snapshot is not None
    assert snapshot.input_modalities == ("image", "text")
    assert snapshot.output_modalities == ("text",)
    assert snapshot.image_input is True
    assert snapshot.route_available is None
    assert snapshot.zdr_route_available is None


def test_repair_price_policy_is_per_role_and_enters_identity() -> None:
    reviewed = ModelPricePolicy(
        input_usd_per_million_tokens=1.25,
        output_usd_per_million_tokens=4.5,
        source="operator-review",
        as_of="2026-08-18",
    )
    default_request = _repair_run_request(RepairConfig(enabled=True))
    priced_request = _repair_run_request(
        RepairConfig(enabled=True, text_price_policy=reviewed)
    )

    assert (
        priced_request.workflow.resolve_repair_price_policy("repair_text") == reviewed
    )
    assert priced_request.workflow.repair is not None
    assert priced_request.workflow.repair.price_policy_for_role("repair_vision") is None
    assert default_request.request_sha256() != priced_request.request_sha256()
    unknown_request = _repair_run_request(
        RepairConfig(
            enabled=True,
            text_model="manual/unpriced",
            text_fallback_model=None,
        )
    )
    with pytest.raises(TranslationConfigurationError, match="no pinned price"):
        unknown_request.workflow.resolve_repair_price_policy("repair_text")


def test_repair_config_bounds_and_exact_prompt_versions_are_strict() -> None:
    with pytest.raises(ValidationError):
        RepairConfig(max_page_repair_cycles=5)
    with pytest.raises(ValidationError):
        RepairConfig(text_prompt_version="latest")
    with pytest.raises(ValidationError):
        RepairConfig(vision_input_mode="full_page_benchmark")
    with pytest.raises(ValidationError):
        RepairConfig(max_crop_bytes=0)


def test_strict_proposal_union_defaults_to_inert_proposed_status() -> None:
    payload = _proposal_payload()
    proposal = RepairProposal.model_validate(payload)

    assert proposal.status == "proposed"
    assert proposal.validation.outcome == "pending"
    with pytest.raises(ValidationError, match="exactly one action"):
        RepairProposal.model_validate(
            {
                **payload,
                "request_vision_review": {
                    "finding_ids": (proposal.finding_id,),
                    "region_ids": ("region-1",),
                    "evidence_kind": "crops",
                    "rationale": "Need a bounded crop.",
                },
            }
        )


@pytest.mark.parametrize(
    "forbidden",
    [
        {"residue_waiver": True},
        {"audit_threshold": 0.5},
        {"ocr_revision": {"text": "unsafe"}},
        {"accepted": True},
    ],
)
def test_invalid_proposal_cannot_create_or_mutate_any_file(
    tmp_path: Path, forbidden: dict[str, object]
) -> None:
    sentinel = tmp_path / "source.pdf"
    sentinel.write_bytes(b"immutable source")
    payload = {
        **RepairProposal.model_validate(_proposal_payload()).model_dump(mode="json"),
        **forbidden,
    }

    with pytest.raises(ValidationError):
        write_repair_proposal(tmp_path, payload)

    assert sentinel.read_bytes() == b"immutable source"
    assert not repair_proposal_path(tmp_path, 7, 1, 1).exists()


def test_page_and_session_artifacts_round_trip_with_aware_state(tmp_path: Path) -> None:
    page = RepairPageRecord(
        identity=RepairPageIdentity(
            document_id=DOCUMENT_ID,
            run_request_sha256=RUN_REQUEST_SHA,
            repair_config_sha256=REPAIR_CONFIG_SHA,
            page_index=7,
            page_role=PageRole.DELIVERABLE,
        ),
        created_at=NOW,
        updated_at=NOW,
    )
    session_identity = repair_session_id(
        document_id=DOCUMENT_ID,
        run_request_sha256=RUN_REQUEST_SHA,
        repair_config_sha256=REPAIR_CONFIG_SHA,
        initial_queue_sha256=QUEUE_SHA,
        deliverable_pages=(7,),
    )
    session = RepairSession(
        session_id=session_identity,
        document_id=DOCUMENT_ID,
        run_request_sha256=RUN_REQUEST_SHA,
        repair_config_sha256=REPAIR_CONFIG_SHA,
        initial_queue_sha256=QUEUE_SHA,
        latest_queue_sha256=QUEUE_SHA,
        deliverable_pages=(7,),
        created_at=NOW,
        updated_at=NOW,
    )

    assert write_repair_page(tmp_path, page) is True
    assert write_repair_session(tmp_path, session) is True
    assert read_repair_page(tmp_path, 7) == page
    assert read_repair_session(tmp_path) == session
    with pytest.raises(ValidationError, match="timezone-aware"):
        RepairPageRecord.model_validate_json(
            json.dumps(
                {
                    **page.model_dump(mode="json"),
                    "updated_at": "2026-08-18T12:00:00",
                }
            )
        )
    with pytest.raises(ValidationError, match="canonical mutations"):
        RepairPageRecord.model_validate_json(
            json.dumps(
                {
                    **page.model_dump(mode="json"),
                    "canonical_artifacts_changed": ["full-book/pages/p0008/proof.pdf"],
                }
            )
        )


def test_settled_identical_request_receipt_is_discovered_without_dispatch(
    tmp_path: Path,
) -> None:
    evidence_path = tmp_path / "full-book/pages/p0008/audit.json"
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_bytes(b"slice-3-artifact")
    request = _repair_request()
    proposal_path = repair_proposal_path(tmp_path, 7, 1, 1)
    proposal = RepairProposal.model_validate(_proposal_payload())
    assert write_repair_proposal(tmp_path, proposal) is True
    assert read_repair_proposal(tmp_path, 7, 1, 1) == proposal
    proposal_sha256 = hashlib.sha256(proposal_path.read_bytes()).hexdigest()
    receipt = RepairCallSuccessReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE_SHA,
        proposal=ReviewRerunPinnedArtifact(
            artifact=proposal_path.relative_to(tmp_path).as_posix(),
            sha256=proposal_sha256,
        ),
        provenance=RepairCallProvenance(
            request=request,
            resolved_model=request.requested_model,
            provider="streamlake",
            usage=RepairUsage(
                prompt_tokens=100,
                completion_tokens=20,
                reasoning_tokens=5,
                total_tokens=125,
            ),
            actual_cost_usd=0.001,
            predicted_cost_usd=0.002,
            started_at=NOW,
            settled_at=NOW,
        ),
    )

    assert discover_settled_repair_receipt(tmp_path, request.request_sha256) is None
    assert write_repair_success_receipt(tmp_path, receipt) is True
    assert discover_settled_repair_receipt(tmp_path, request.request_sha256) == receipt
    assert repair_call_path(tmp_path, request.request_sha256).is_file()


def test_billed_failure_receipt_persists_unknown_usage_and_cost(
    tmp_path: Path,
) -> None:
    request = _repair_request()
    receipt = RepairCallFailureReceipt(
        request_sha256=request.request_sha256,
        response_sha256=RESPONSE_SHA,
        failure_type="schema",
        message="strict proposal schema rejected the billed response",
        provenance=RepairCallProvenance(
            request=request,
            resolved_model=request.requested_model,
            provider="streamlake",
            usage=None,
            actual_cost_usd=None,
            predicted_cost_usd=0.002,
            started_at=NOW,
            settled_at=NOW,
        ),
    )

    assert write_repair_failure_receipt(tmp_path, receipt) is True
    assert read_repair_failure_receipt(tmp_path, request.request_sha256) == receipt
    assert discover_settled_repair_receipt(tmp_path, request.request_sha256) == receipt


def test_repair_paths_are_fixed_and_confined_even_through_symlinks(
    tmp_path: Path,
) -> None:
    assert repair_page_path(tmp_path, 7).relative_to(tmp_path).as_posix() == (
        "full-book/repair/pages/p0008.repair.json"
    )
    assert repair_proposal_path(tmp_path, 7, 2, 3).relative_to(tmp_path).as_posix() == (
        "full-book/repair/proposals/p0008.c02.a03.proposal.json"
    )

    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (tmp_path / "full-book").symlink_to(outside, target_is_directory=True)
    with pytest.raises(BookRepairError, match="escapes"):
        repair_page_path(tmp_path, 0)


def test_terminal_and_cooperative_stop_invariants_are_exact() -> None:
    page = {
        "identity": {
            "document_id": DOCUMENT_ID,
            "run_request_sha256": RUN_REQUEST_SHA,
            "repair_config_sha256": REPAIR_CONFIG_SHA,
            "page_index": 7,
            "page_role": "deliverable",
        },
        "created_at": NOW,
        "updated_at": NOW,
        "state": "complete",
    }
    with pytest.raises(ValidationError, match="terminal reason"):
        RepairPageRecord.model_validate_json(
            json.dumps(
                {
                    **page,
                    "created_at": NOW.isoformat(),
                    "updated_at": NOW.isoformat(),
                }
            )
        )
    with pytest.raises(ValidationError, match="timestamp and reason"):
        RepairCooperativeStop(requested=True, reason="operator stop")
