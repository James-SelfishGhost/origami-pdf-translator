"""Strict, restart-safe automatic repair for reviewed book pages.

Model proposals remain inert until this module verifies every current artifact,
scope, geometry, route, privacy, and policy binding. Canonical changes are then
serialized only through the existing revision/decision schemas and rerun v2.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Protocol, Self

import httpx
from pydantic import (
    Field,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from .book_workflow import (
    MAX_REPAIR_CROP_BYTES,
    MAX_REPAIR_CROP_PIXELS,
    MAX_REPAIR_PAGE_IMAGE_PIXELS,
    MAX_REPAIR_TIMEOUT_SECONDS,
    RepairConfig,
    book_page_paths,
)
from .full_book import LEDGER_ARTIFACT_NAME, MAX_BOOK_PAGES, PageRole
from .manifest import (
    NonEmptyString,
    Sha256,
    StrictModel,
    atomic_write_json,
)
from .mutation_lock import run_mutation_lock
from .ocr.artifacts import read_ocr_page
from .ocr.models import OCRPage
from .progress import normalize_relative_path
from .rendering.book import BookDecisionFile, read_book_decision_file
from .rendering.models import NormalizedBox, SourcePolygon
from .rendering.packet import PacketLayoutRevision
from .rendering.workflow import PageProofArtifact
from .review_queue import (
    ReviewCategory,
    ReviewPriority,
    ReviewQueue,
    ReviewQueueItem,
    read_review_queue,
    review_queue_path,
)
from .review_rerun import (
    BOOK_DECISION_RELATIVE_PATH,
    TEXT_REVIEW_CONFIG_RELATIVE_PATH,
    ReviewRerunAction,
    ReviewRerunArtifact,
    ReviewRerunPinnedArtifact,
    ReviewRerunRecord,
    ReviewRerunState,
    ReviewRerunVisionExecution,
    TextReviewConfig,
    page_rerun_inputs,
    run_page_rerun,
)
from .run import sha256_file
from .run_request import (
    RunRequest,
    read_run_request,
    run_request_path,
)
from .translation.glossary import GlossaryArtifact
from .translation.models import GlossaryEntry
from .translation.openrouter import (
    INPUT_TOKEN_ESTIMATOR_VERSION,
    MAX_MODEL_CONTEXT_TOKENS,
    MAX_OUTPUT_TOKENS,
    ModelPricePolicy,
    ReasoningConfig,
    envelope_input_tokens,
    resolve_model_price_policy,
)
from .translation.page_vision import (
    FullPageImageUnavailable,
    PageVisionPreparationPolicy,
    page_vision_candidate_identity,
    prepare_full_page_image,
    read_vision_page_gate_decision,
)
from .translation.revisions import (
    TranslationRevisionEntry,
    TranslationRevisionFile,
)
from .translation.vision import (
    VISION_CROP_MANIFEST_NAME,
    VisionCandidate,
    VisionCropManifest,
    create_vision_crop_manifest,
)
from .translation.workflow import TranslationArtifact, read_translation_artifact

REPAIR_ROOT_RELATIVE_PATH = "full-book/repair"
REPAIR_SESSION_RELATIVE_PATH = f"{REPAIR_ROOT_RELATIVE_PATH}/session.json"
REPAIR_ARTIFACT_SCHEMA_VERSION = "origami-repair-artifacts-v1"
REPAIR_REQUEST_ID_VERSION = "origami-repair-request-v1"
MAX_REPAIR_ARTIFACT_BYTES = 16 * 1024 * 1024
MAX_REPAIR_RESPONSE_TEXT_BYTES = 64 * 1024
MAX_REPAIR_FINDINGS_PER_PAGE = 1024
MAX_REPAIR_ARTIFACT_BINDINGS = 256
MAX_REPAIR_PROPOSAL_ALTERNATIVES = 32
MAX_REPAIR_SOURCE_GEOMETRIES = 128
REPAIR_SESSION_ID_VERSION = "origami-repair-session-v1"
MAX_REPAIR_CYCLES = 4
MAX_REPAIR_ATTEMPTS_PER_FINDING = 8
REPAIR_DECISION_SCHEMA_VERSION = "origami-repair-decision-v1"
REPAIR_DECISIONS_RELATIVE_PATH = f"{REPAIR_ROOT_RELATIVE_PATH}/decisions"


type RepairState = Literal["pending", "running", "complete", "needs_review", "failed"]
type RepairProposalStatus = Literal[
    "proposed",
    "applied",
    "rejected_by_validation",
    "superseded",
    "escalated",
]
type RepairModelRole = Literal[
    "repair_text",
    "repair_text_fallback",
    "repair_vision",
    "repair_vision_fallback",
]
type RepairTerminalReason = Literal[
    "resolved",
    "false_positive",
    "not_model_repairable",
    "attempts_exhausted",
    "cycles_exhausted",
    "validation_rejected",
    "escalated",
    "cooperative_stop",
    "no_op",
    "proof_hash_stall",
    "unchanged_finding_set",
    "repeated_cycle_input",
    "awaiting_human_approval",
    "privacy_blocked",
    "gate_unavailable",
    "failed",
]
type RepairPriority = Literal["P0", "P1", "P2", "P3"]


class BookRepairError(RuntimeError):
    """A repair artifact is missing, unsafe, stale, or internally inconsistent."""


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _content_sha256(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


REPAIR_PROVIDER_POLICY_SHA256 = _content_sha256(
    {
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "provider": {
            "allow_fallbacks": False,
            "require_parameters": True,
            "sort": "throughput",
        },
        "plugins": False,
        "tools": False,
    }
)


def _aware(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value


def _bounded_json(path: Path, *, maximum: int = MAX_REPAIR_ARTIFACT_BYTES) -> bytes:
    candidate = Path(path)
    try:
        with candidate.open("rb") as stream:
            payload = stream.read(maximum + 1)
    except OSError as error:
        raise BookRepairError(
            f"could not read repair artifact {candidate}: {error}"
        ) from error
    if len(payload) > maximum:
        raise BookRepairError(f"repair artifact exceeds {maximum} bytes: {candidate}")
    try:
        json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BookRepairError(
            f"repair artifact is not strict UTF-8 JSON: {candidate}"
        ) from error
    return payload


def _repair_root(run_root: str | Path) -> Path:
    root = Path(run_root).expanduser().resolve(strict=False)
    candidate = root / PurePosixPath(REPAIR_ROOT_RELATIVE_PATH)
    try:
        candidate.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise BookRepairError("repair artifact path escapes the run root") from error
    return candidate


def _repair_child(run_root: str | Path, *parts: str) -> Path:
    root = Path(run_root).expanduser().resolve(strict=False)
    candidate = _repair_root(root).joinpath(*parts)
    try:
        candidate.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise BookRepairError("repair artifact path escapes the run root") from error
    return candidate


def _confined_artifact_path(run_root: str | Path, relative: str) -> Path:
    root = Path(run_root).expanduser().resolve(strict=False)
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    try:
        candidate.resolve(strict=False).relative_to(root)
    except ValueError as error:
        raise BookRepairError("repair artifact binding escapes the run root") from error
    return candidate


def _verify_binding(run_root: str | Path, binding: ReviewRerunPinnedArtifact) -> None:
    path = _confined_artifact_path(run_root, binding.artifact)
    if not path.is_file() or sha256_file(path) != binding.sha256:
        raise BookRepairError(f"repair artifact binding is stale: {binding.artifact}")


def repair_session_path(run_root: str | Path) -> Path:
    return _repair_child(run_root, "session.json")


def repair_page_path(run_root: str | Path, page_index: int) -> Path:
    if not 0 <= page_index < MAX_BOOK_PAGES:
        raise ValueError("repair page index is outside the supported book bound")
    return _repair_child(run_root, "pages", f"p{page_index + 1:04d}.repair.json")


def repair_proposal_path(
    run_root: str | Path, page_index: int, cycle_number: int, attempt_number: int
) -> Path:
    if not 0 <= page_index < MAX_BOOK_PAGES:
        raise ValueError(
            "repair proposal page index is outside the supported book bound"
        )
    if not 1 <= cycle_number <= MAX_REPAIR_CYCLES:
        raise ValueError("repair proposal cycle is outside the supported bound")
    if not 1 <= attempt_number <= MAX_REPAIR_ATTEMPTS_PER_FINDING:
        raise ValueError("repair proposal attempt is outside the supported bound")
    return _repair_child(
        run_root,
        "proposals",
        f"p{page_index + 1:04d}.c{cycle_number:02d}.a{attempt_number:02d}.proposal.json",
    )


def repair_proposal_decision_directory(
    run_root: str | Path, proposal_sha256: str
) -> Path:
    proposal = TypeAdapter(Sha256).validate_python(proposal_sha256)
    return _repair_child(run_root, "decisions", proposal)


def repair_proposal_decision_path(
    run_root: str | Path, proposal_sha256: str, decision_sha256: str
) -> Path:
    decision = TypeAdapter(Sha256).validate_python(decision_sha256)
    return repair_proposal_decision_directory(run_root, proposal_sha256) / (
        f"{decision}.json"
    )


def repair_proposal_decision_pointer_path(
    run_root: str | Path, proposal_sha256: str
) -> Path:
    return repair_proposal_decision_directory(run_root, proposal_sha256) / "latest.json"


def repair_call_path(
    run_root: str | Path, request_sha256: str, *, failed: bool = False
) -> Path:
    request = TypeAdapter(Sha256).validate_python(request_sha256)
    suffix = "failed.json" if failed else "response.json"
    return _repair_child(run_root, "calls", f"{request}.{suffix}")


def repair_vision_observation_path(
    run_root: str | Path, page_index: int, request_sha256: str
) -> Path:
    if not 0 <= page_index < MAX_BOOK_PAGES:
        raise ValueError("repair vision page index is outside the supported book bound")
    request = TypeAdapter(Sha256).validate_python(request_sha256)
    return _repair_child(
        run_root,
        "vision",
        "pages",
        f"p{page_index + 1:04d}.{request}.observation.json",
    )


def repair_config_sha256(config: RepairConfig) -> str:
    return _content_sha256(config.model_dump(mode="json"))


class RepairConfigIdentity(StrictModel):
    schema_version: Literal[1] = 1
    repair_config_sha256: Sha256
    config: RepairConfig

    @model_validator(mode="after")
    def digest_is_exact(self) -> RepairConfigIdentity:
        expected = repair_config_sha256(self.config)
        if self.repair_config_sha256 != expected:
            raise ValueError("repair configuration SHA-256 is stale")
        return self


class RepairFinding(StrictModel):
    finding_id: Annotated[str, Field(min_length=1, max_length=255)]
    priority: RepairPriority
    category: Annotated[str, Field(min_length=1, max_length=128)]
    source_stage: Annotated[str, Field(min_length=1, max_length=128)]
    region_ids: Annotated[tuple[NonEmptyString, ...], Field(max_length=128)] = ()
    evidence: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(min_length=1, max_length=32)
    ]
    rationale: Annotated[str, Field(min_length=1, max_length=4000)]

    @model_validator(mode="after")
    def identity_is_ordered(self) -> RepairFinding:
        if len(self.region_ids) != len(set(self.region_ids)):
            raise ValueError("repair finding region IDs must be unique")
        paths = [item.artifact for item in self.evidence]
        if len(paths) != len(set(paths)):
            raise ValueError("repair finding evidence paths must be unique")
        return self


class RepairUsage(StrictModel):
    prompt_tokens: Annotated[int, Field(ge=0)] | None = None
    completion_tokens: Annotated[int, Field(ge=0)] | None = None
    reasoning_tokens: Annotated[int, Field(ge=0)] | None = None
    total_tokens: Annotated[int, Field(ge=0)] | None = None


class RepairAccountingTotals(StrictModel):
    successful_calls: Annotated[int, Field(ge=0)] = 0
    billed_failed_calls: Annotated[int, Field(ge=0)] = 0
    prompt_tokens: Annotated[int, Field(ge=0)] | None = None
    completion_tokens: Annotated[int, Field(ge=0)] | None = None
    reasoning_tokens: Annotated[int, Field(ge=0)] | None = None
    total_tokens: Annotated[int, Field(ge=0)] | None = None
    measured_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = (
        None
    )
    estimated_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0

    @property
    def billed_calls(self) -> int:
        return self.successful_calls + self.billed_failed_calls

    @property
    def accounted_cost_usd(self) -> float:
        """Prefer measured provider cost once any billed call has settled."""

        return (
            self.measured_cost_usd
            if self.measured_cost_usd is not None
            else self.estimated_cost_usd
        )


class RepairRequestIdentity(StrictModel):
    """Every routing- or meaning-relevant input to one repair provider call."""

    schema_version: Literal[1] = 1
    identity_version: Literal["origami-repair-request-v1"] = REPAIR_REQUEST_ID_VERSION
    request_sha256: Sha256
    document_id: Sha256
    run_request_sha256: Sha256
    repair_config_sha256: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    finding_id: Annotated[str, Field(min_length=1, max_length=255)]
    cycle_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_CYCLES)]
    attempt_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_ATTEMPTS_PER_FINDING)]
    role: RepairModelRole
    requested_model: NonEmptyString
    prompt_version: Literal[
        "origami-repair-text-v1",
        "origami-repair-vision-v1",
        "origami-repair-layout-v1",
    ]
    reasoning: ReasoningConfig
    input_token_estimator_version: Literal["utf8-byte-envelope-v1"] = (
        INPUT_TOKEN_ESTIMATOR_VERSION
    )
    vision_input_mode: Literal["crops", "adaptive"] | None = None
    zdr: bool
    request_context_limit_tokens: Annotated[
        int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)
    ]
    max_output_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)]
    timeout_seconds: Annotated[
        float, Field(gt=0.0, le=MAX_REPAIR_TIMEOUT_SECONDS, allow_inf_nan=False)
    ]
    allow_unpriced_model: bool
    price_policy: ModelPricePolicy | None = None
    input_artifacts: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...],
        Field(min_length=1, max_length=MAX_REPAIR_ARTIFACT_BINDINGS),
    ]
    evidence_artifacts: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...],
        Field(max_length=MAX_REPAIR_ARTIFACT_BINDINGS),
    ] = ()
    validation_feedback_sha256: Sha256 | None = None
    evidence_packet_sha256: Sha256 | None = None
    provider_policy_sha256: Sha256 | None = None

    @model_validator(mode="after")
    def exact_identity(self) -> RepairRequestIdentity:
        is_vision = self.role in {"repair_vision", "repair_vision_fallback"}
        if is_vision != (self.vision_input_mode is not None):
            raise ValueError(
                "only repair-vision request identity records a vision input mode"
            )
        if self.max_output_tokens >= self.request_context_limit_tokens:
            raise ValueError(
                "repair request output tokens must leave positive input context"
            )
        text_role = self.role in {"repair_text", "repair_text_fallback"}
        if text_role != (
            self.prompt_version
            in {"origami-repair-text-v1", "origami-repair-layout-v1"}
        ):
            raise ValueError("repair request role and prompt version disagree")
        all_paths = [
            item.artifact for item in (*self.input_artifacts, *self.evidence_artifacts)
        ]
        if len(all_paths) != len(set(all_paths)):
            raise ValueError("repair request artifacts must be unique")
        expected = repair_request_sha256(self)
        if self.request_sha256 != expected:
            raise ValueError("repair request SHA-256 is stale")
        return self


def repair_request_sha256(value: RepairRequestIdentity | Mapping[str, object]) -> str:
    if isinstance(value, RepairRequestIdentity):
        payload = value.model_dump(mode="json", exclude={"request_sha256"})
    else:
        payload = dict(value)
        payload.pop("request_sha256", None)
    if payload.get("evidence_packet_sha256") is None:
        payload.pop("evidence_packet_sha256", None)
    if payload.get("provider_policy_sha256") is None:
        payload.pop("provider_policy_sha256", None)
    return _content_sha256(payload)


def repair_cycle_input_sha256(request: RepairRequestIdentity) -> str:
    """Hash meaning/routing inputs while excluding scheduler position."""

    return _content_sha256(
        request.model_dump(
            mode="json",
            exclude={"request_sha256", "cycle_number", "attempt_number"},
        )
    )


class RepairCallProvenance(StrictModel):
    request: RepairRequestIdentity
    resolved_model: NonEmptyString
    provider: NonEmptyString
    provider_response_id: Annotated[str, Field(min_length=1, max_length=255)] | None = (
        None
    )
    usage: RepairUsage | None = None
    actual_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    predicted_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    started_at: datetime
    settled_at: datetime

    @field_validator("started_at", "settled_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair call timestamp")

    @model_validator(mode="after")
    def call_settles_after_start(self) -> RepairCallProvenance:
        if self.settled_at < self.started_at:
            raise ValueError("repair call cannot settle before it starts")
        return self


class RepairCallSuccessReceipt(StrictModel):
    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-artifacts-v1"] = (
        REPAIR_ARTIFACT_SCHEMA_VERSION
    )
    status: Literal["success"] = "success"
    request_sha256: Sha256
    response_sha256: Sha256
    proposal: ReviewRerunPinnedArtifact | None = None
    observation: ReviewRerunPinnedArtifact | None = None
    provenance: RepairCallProvenance

    @model_validator(mode="after")
    def receipt_matches_request(self) -> RepairCallSuccessReceipt:
        request = self.provenance.request
        if self.request_sha256 != request.request_sha256:
            raise ValueError(
                "repair success receipt request identity differs from provenance"
            )
        if (self.proposal is None) == (self.observation is None):
            raise ValueError(
                "repair success receipt requires exactly one proposal or observation"
            )
        if self.proposal is not None:
            expected_proposal = (
                f"{REPAIR_ROOT_RELATIVE_PATH}/proposals/"
                f"p{request.page_index + 1:04d}.c{request.cycle_number:02d}."
                f"a{request.attempt_number:02d}.proposal.json"
            )
            if self.proposal.artifact != expected_proposal:
                raise ValueError(
                    "repair success receipt proposal path is not canonical"
                )
        return self


class RepairCallFailureReceipt(StrictModel):
    """A provider response that was billed but rejected or could not be applied."""

    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-artifacts-v1"] = (
        REPAIR_ARTIFACT_SCHEMA_VERSION
    )
    status: Literal["billed_failure"] = "billed_failure"
    billed: Literal[True] = True
    request_sha256: Sha256
    response_sha256: Sha256
    failure_type: Literal["provider", "schema", "validation", "content"]
    message: Annotated[str, Field(min_length=1, max_length=2000)]
    structured_output_text: (
        Annotated[str, Field(max_length=MAX_REPAIR_RESPONSE_TEXT_BYTES)] | None
    ) = None
    provenance: RepairCallProvenance

    @model_validator(mode="after")
    def receipt_matches_request(self) -> RepairCallFailureReceipt:
        if self.request_sha256 != self.provenance.request.request_sha256:
            raise ValueError(
                "repair failure receipt request identity differs from provenance"
            )
        return self


type RepairCallReceipt = RepairCallSuccessReceipt | RepairCallFailureReceipt


class RepairModelProvenance(StrictModel):
    role: RepairModelRole
    requested_model: NonEmptyString
    resolved_model: NonEmptyString
    provider: NonEmptyString
    prompt_version: Literal[
        "origami-repair-text-v1",
        "origami-repair-vision-v1",
        "origami-repair-layout-v1",
    ]
    reasoning: ReasoningConfig
    zdr: bool
    vision_input_mode: Literal["crops", "adaptive"] | None = None

    @model_validator(mode="after")
    def modality_matches_role(self) -> RepairModelProvenance:
        is_vision = self.role in {"repair_vision", "repair_vision_fallback"}
        if is_vision != (self.vision_input_mode is not None):
            raise ValueError(
                "only repair-vision provenance records a vision input mode"
            )
        text_role = self.role in {"repair_text", "repair_text_fallback"}
        if text_role != (
            self.prompt_version
            in {"origami-repair-text-v1", "origami-repair-layout-v1"}
        ):
            raise ValueError("repair proposal role and prompt version disagree")
        return self


class RepairImageEvidence(StrictModel):
    kind: Literal["crop", "full_page"]
    image: ReviewRerunPinnedArtifact
    source_image_sha256: Sha256
    width_px: Annotated[int, Field(gt=0)]
    height_px: Annotated[int, Field(gt=0)]

    @model_validator(mode="after")
    def dimensions_are_bounded(self) -> RepairImageEvidence:
        limit = (
            MAX_REPAIR_CROP_PIXELS
            if self.kind == "crop"
            else MAX_REPAIR_PAGE_IMAGE_PIXELS
        )
        if self.width_px * self.height_px > limit:
            raise ValueError("repair image evidence exceeds its pixel bound")
        return self


class RepairProposalValidation(StrictModel):
    outcome: Literal["pending", "passed", "failed"] = "pending"
    policy_version: Literal["origami-repair-policy-v1"] = "origami-repair-policy-v1"
    errors: Annotated[tuple[NonEmptyString, ...], Field(max_length=64)] = ()

    @model_validator(mode="after")
    def errors_match_outcome(self) -> RepairProposalValidation:
        if (self.outcome == "failed") != bool(self.errors):
            raise ValueError("only failed proposal validation carries errors")
        return self


class RepairVisionReviewRequest(StrictModel):
    finding_ids: Annotated[
        tuple[NonEmptyString, ...], Field(min_length=1, max_length=128)
    ]
    region_ids: Annotated[tuple[NonEmptyString, ...], Field(max_length=128)] = ()
    evidence_kind: Literal["crops", "full_page"]
    full_page_gate: ReviewRerunPinnedArtifact | None = None
    rationale: Annotated[str, Field(min_length=1, max_length=4000)]

    @model_validator(mode="after")
    def evidence_is_permissioned(self) -> RepairVisionReviewRequest:
        if len(self.finding_ids) != len(set(self.finding_ids)):
            raise ValueError("vision-review finding IDs must be unique")
        if len(self.region_ids) != len(set(self.region_ids)):
            raise ValueError("vision-review region IDs must be unique")
        if self.evidence_kind == "crops":
            if not self.region_ids:
                raise ValueError("crop vision review requires named regions")
            if self.full_page_gate is not None:
                raise ValueError("crop vision review cannot claim a full-page gate")
        elif self.full_page_gate is None:
            raise ValueError("full-page vision review requires an exact reviewed gate")
        return self


class RepairEscalation(StrictModel):
    unresolved_issue: Annotated[str, Field(min_length=1, max_length=4000)]
    missing_evidence: Annotated[
        tuple[NonEmptyString, ...], Field(min_length=1, max_length=64)
    ]


class RepairProposal(StrictModel):
    """One inert model proposal.  Exactly one non-authoritative action is present."""

    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-artifacts-v1"] = (
        REPAIR_ARTIFACT_SCHEMA_VERSION
    )
    document_id: Sha256
    run_request_sha256: Sha256
    repair_request_sha256: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    cycle_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_CYCLES)]
    attempt_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_ATTEMPTS_PER_FINDING)]
    finding_id: Annotated[str, Field(min_length=1, max_length=255)]
    priority: RepairPriority
    input_artifacts: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(min_length=1, max_length=64)
    ]
    evidence_artifacts: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(max_length=64)
    ] = ()
    source_geometry: Annotated[
        tuple[SourcePolygon, ...], Field(max_length=MAX_REPAIR_SOURCE_GEOMETRIES)
    ] = ()
    image_evidence: Annotated[
        tuple[RepairImageEvidence, ...], Field(max_length=64)
    ] = ()
    alternatives: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_PROPOSAL_ALTERNATIVES)
    ] = ()
    rationale: Annotated[str, Field(min_length=1, max_length=4000)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    model: RepairModelProvenance
    status: RepairProposalStatus = "proposed"
    validation: RepairProposalValidation = RepairProposalValidation()

    translation_revision: TranslationRevisionEntry | None = None
    layout_revision: PacketLayoutRevision | None = None
    request_vision_review: RepairVisionReviewRequest | None = None
    false_positive: TranslationRevisionEntry | None = None
    escalate: RepairEscalation | None = None

    @model_validator(mode="after")
    def exactly_one_inert_action(self) -> RepairProposal:
        actions = (
            self.translation_revision,
            self.layout_revision,
            self.request_vision_review,
            self.false_positive,
            self.escalate,
        )
        if sum(action is not None for action in actions) != 1:
            raise ValueError("repair proposal must contain exactly one action")
        if self.translation_revision is not None:
            if self.translation_revision.disposition != "revised":
                raise ValueError("translation_revision must be a revised entry")
            if self.translation_revision.region_id not in {
                geometry.region_id for geometry in self.source_geometry
            }:
                raise ValueError(
                    "translation revision requires its exact source geometry"
                )
        if self.false_positive is not None:
            if self.false_positive.disposition != "false_positive":
                raise ValueError(
                    "false_positive must use existing false-positive semantics"
                )
            if self.false_positive.region_id not in {
                geometry.region_id for geometry in self.source_geometry
            }:
                raise ValueError("false positive requires its exact source geometry")
        if self.layout_revision is not None:
            if self.layout_revision.page_index != self.page_index:
                raise ValueError("layout revision belongs to another page")
            if self.layout_revision.region_id not in {
                geometry.region_id for geometry in self.source_geometry
            }:
                raise ValueError("layout revision requires its exact source geometry")
        if any(
            geometry.page_index != self.page_index for geometry in self.source_geometry
        ):
            raise ValueError("proposal source geometry belongs to another page")
        paths = [
            item.artifact for item in (*self.input_artifacts, *self.evidence_artifacts)
        ]
        if len(paths) != len(set(paths)):
            raise ValueError("proposal input and evidence artifacts must be unique")
        if len(self.alternatives) != len(set(self.alternatives)):
            raise ValueError("proposal alternatives must be unique")
        expected_validation = {
            "proposed": "pending",
            "applied": "passed",
            "rejected_by_validation": "failed",
        }.get(self.status)
        if (
            expected_validation is not None
            and self.validation.outcome != expected_validation
        ):
            raise ValueError("proposal status does not match deterministic validation")
        if self.status == "escalated" and self.escalate is None:
            raise ValueError("only an escalation action may have escalated status")
        return self


type RepairProposalPiece = Literal[
    "translation_revision",
    "layout_revision",
    "false_positive",
]
type RepairHumanDisposition = Literal["approve", "reject", "escalate"]
type RepairApprovalScope = Literal["proposal", "independent_piece"]


class RepairProposalDecisionRequest(StrictModel):
    """One exact human instruction about one still-inert repair proposal."""

    schema_version: Literal[1] = 1
    proposal: ReviewRerunPinnedArtifact
    session: ReviewRerunPinnedArtifact
    disposition: RepairHumanDisposition
    approval_scope: RepairApprovalScope = "proposal"
    approved_piece: RepairProposalPiece | None = None
    reviewer: NonEmptyString
    feedback: NonEmptyString
    requested_at: datetime

    @field_validator("reviewer", "feedback")
    @classmethod
    def human_text_is_nonblank(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError(
                "repair reviewer and feedback must be trimmed and nonblank"
            )
        return value

    @field_validator("requested_at")
    @classmethod
    def requested_at_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair proposal decision timestamp")

    @model_validator(mode="after")
    def scope_matches_disposition(self) -> RepairProposalDecisionRequest:
        if self.disposition != "approve" and (
            self.approval_scope != "proposal" or self.approved_piece is not None
        ):
            raise ValueError("only approval may name an independently valid piece")
        if self.approval_scope == "independent_piece" and self.approved_piece is None:
            raise ValueError("independent-piece approval must name the exact piece")
        if self.approval_scope == "proposal" and self.approved_piece is not None:
            raise ValueError("whole-proposal approval cannot also name a piece")
        return self


class RepairProposalDecision(StrictModel):
    """Content-addressed human disposition bound to proposal, session, and rerun."""

    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-decision-v1"] = (
        REPAIR_DECISION_SCHEMA_VERSION
    )
    document_id: Sha256
    run_request_sha256: Sha256
    proposal: ReviewRerunPinnedArtifact
    session: ReviewRerunPinnedArtifact
    repair_request_sha256: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    cycle_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_CYCLES)]
    attempt_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_ATTEMPTS_PER_FINDING)]
    finding_id: Annotated[str, Field(min_length=1, max_length=255)]
    disposition: RepairHumanDisposition
    approval_scope: RepairApprovalScope = "proposal"
    approved_piece: RepairProposalPiece | None = None
    reviewer: NonEmptyString
    feedback: NonEmptyString
    requested_at: datetime
    rerun: ReviewRerunPinnedArtifact | None = None
    decision_sha256: Sha256

    @field_validator("reviewer", "feedback")
    @classmethod
    def persisted_human_text_is_nonblank(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError(
                "repair reviewer and feedback must be trimmed and nonblank"
            )
        return value

    @field_validator("requested_at")
    @classmethod
    def decision_time_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair proposal decision timestamp")

    @model_validator(mode="after")
    def decision_is_consistent(self) -> RepairProposalDecision:
        if self.disposition == "approve":
            if self.rerun is None:
                raise ValueError("approved repair proposal must record its exact rerun")
        elif self.rerun is not None:
            raise ValueError("rejected or escalated proposal cannot claim a rerun")
        if self.approval_scope == "independent_piece" and self.approved_piece is None:
            raise ValueError("independent-piece approval must name the exact piece")
        if self.approval_scope == "proposal" and self.approved_piece is not None:
            raise ValueError("whole-proposal approval cannot also name a piece")
        payload = self.model_dump(mode="json", exclude={"decision_sha256"})
        if _content_sha256(payload) != self.decision_sha256:
            raise ValueError("repair proposal decision content hash is invalid")
        return self


class RepairProposalDecisionPointer(StrictModel):
    """Strict fixed-name pointer to one immutable content-addressed decision."""

    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-decision-v1"] = (
        REPAIR_DECISION_SCHEMA_VERSION
    )
    proposal: ReviewRerunPinnedArtifact
    decision: ReviewRerunPinnedArtifact


class RepairAttemptRecord(StrictModel):
    finding_id: Annotated[str, Field(min_length=1, max_length=255)]
    cycle_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_CYCLES)]
    attempt_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_ATTEMPTS_PER_FINDING)]
    role: RepairModelRole
    request_sha256: Sha256
    call: ReviewRerunPinnedArtifact
    cache_hit: bool = False
    reconciled_reuse: bool = False
    prior_calls: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(max_length=8)
    ] = ()
    proposal: ReviewRerunPinnedArtifact | None = None
    validation: RepairProposalValidation
    started_at: datetime
    settled_at: datetime

    @field_validator("started_at", "settled_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair attempt timestamp")

    @model_validator(mode="after")
    def settled_attempt_is_consistent(self) -> RepairAttemptRecord:
        if self.settled_at < self.started_at:
            raise ValueError("repair attempt cannot settle before it starts")
        if self.proposal is None and self.validation.outcome != "failed":
            raise ValueError(
                "an attempt without a proposal must record failed validation"
            )
        calls = [value.artifact for value in (*self.prior_calls, self.call)]
        if len(calls) != len(set(calls)):
            raise ValueError("repair attempt call receipts must be distinct")
        return self


class RepairCycleRecord(StrictModel):
    cycle_number: Annotated[int, Field(ge=1, le=MAX_REPAIR_CYCLES)]
    finding_ids: Annotated[
        tuple[NonEmptyString, ...],
        Field(min_length=1, max_length=MAX_REPAIR_FINDINGS_PER_PAGE),
    ]
    attempts: Annotated[
        tuple[RepairAttemptRecord, ...],
        Field(
            max_length=MAX_REPAIR_FINDINGS_PER_PAGE * MAX_REPAIR_ATTEMPTS_PER_FINDING
        ),
    ] = ()
    rerun: ReviewRerunPinnedArtifact | None = None
    resulting_audit: ReviewRerunArtifact | None = None
    rerun_state: Literal["complete", "needs_review", "failed"] | None = None
    resulting_queue: ReviewRerunArtifact | None = None
    resulting_audit_status: Literal["pass", "fail", "needs_review"] | None = None
    state: RepairState
    resulting_queue_finding_ids: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_FINDINGS_PER_PAGE)
    ] = ()
    terminal_reason: RepairTerminalReason | None = None
    started_at: datetime
    updated_at: datetime

    @field_validator("started_at", "updated_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair cycle timestamp")

    @model_validator(mode="after")
    def cycle_history_is_exact(self) -> RepairCycleRecord:
        if self.updated_at < self.started_at:
            raise ValueError("repair cycle cannot update before it starts")
        if len(self.finding_ids) != len(set(self.finding_ids)):
            raise ValueError("repair cycle finding IDs must be unique")
        if any(attempt.cycle_number != self.cycle_number for attempt in self.attempts):
            raise ValueError("repair attempt belongs to another cycle")
        if any(attempt.finding_id not in self.finding_ids for attempt in self.attempts):
            raise ValueError("repair attempt names an unbound finding")
        keys = [
            (attempt.finding_id, attempt.attempt_number) for attempt in self.attempts
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("repair cycle attempts must be unique per finding")
        if (self.rerun is None) != (self.rerun_state is None):
            raise ValueError(
                "repair rerun artifact and state must be recorded together"
            )
        if (self.resulting_audit is None) != (self.resulting_audit_status is None):
            raise ValueError(
                "repair audit artifact and status must be recorded together"
            )
        if self.resulting_queue is None and self.resulting_queue_finding_ids:
            raise ValueError(
                "repair queue finding IDs require a resulting queue artifact"
            )
        if len(self.resulting_queue_finding_ids) != len(
            set(self.resulting_queue_finding_ids)
        ):
            raise ValueError("resulting repair queue finding IDs must be unique")
        terminal = self.state in {"complete", "needs_review", "failed"}
        if terminal != (self.terminal_reason is not None):
            raise ValueError("only a terminal repair cycle records a terminal reason")
        return self


class RepairPageIdentity(StrictModel):
    document_id: Sha256
    run_request_sha256: Sha256
    repair_config_sha256: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    page_role: PageRole


class RepairPageRecord(StrictModel):
    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-artifacts-v1"] = (
        REPAIR_ARTIFACT_SCHEMA_VERSION
    )
    identity: RepairPageIdentity
    findings: Annotated[
        tuple[RepairFinding, ...], Field(max_length=MAX_REPAIR_FINDINGS_PER_PAGE)
    ] = ()
    cycles: Annotated[
        tuple[RepairCycleRecord, ...], Field(max_length=MAX_REPAIR_CYCLES)
    ] = ()
    canonical_artifacts_changed: tuple[NonEmptyString, ...] = ()
    state: RepairState = "pending"
    terminal_reason: RepairTerminalReason | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair page timestamp")

    @model_validator(mode="after")
    def page_history_is_exact(self) -> RepairPageRecord:
        if self.updated_at < self.created_at:
            raise ValueError("repair page cannot update before it is created")
        changed = list(self.canonical_artifacts_changed)
        if len(changed) != len(set(changed)):
            raise ValueError("canonical repair artifact paths must be unique")
        for value in changed:
            normalize_relative_path(value)
            if value in {"source.pdf", "full-book/source.pdf"}:
                raise ValueError("repair records cannot claim a source PDF mutation")
        finding_ids = [finding.finding_id for finding in self.findings]
        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("repair page finding IDs must be unique")
        cycle_numbers = [cycle.cycle_number for cycle in self.cycles]
        if cycle_numbers != list(range(1, len(cycle_numbers) + 1)):
            raise ValueError("repair page cycles must be contiguous from one")
        if any(
            finding_id not in set(finding_ids)
            for cycle in self.cycles
            for finding_id in cycle.finding_ids
        ):
            raise ValueError("repair cycle names a finding absent from the page")
        if changed and not any(cycle.rerun is not None for cycle in self.cycles):
            raise ValueError("canonical mutations require a persisted repair rerun")
        terminal = self.state in {"complete", "needs_review", "failed"}
        if terminal != (self.terminal_reason is not None):
            raise ValueError("only a terminal repair page records a terminal reason")
        return self


class RepairPageBinding(StrictModel):
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    record: ReviewRerunPinnedArtifact

    @model_validator(mode="after")
    def canonical_record_name(self) -> RepairPageBinding:
        expected = (
            f"{REPAIR_ROOT_RELATIVE_PATH}/pages/p{self.page_index + 1:04d}.repair.json"
        )
        if self.record.artifact != expected:
            raise ValueError("repair session page binding is not at its canonical path")
        return self


class RepairCooperativeStop(StrictModel):
    requested: bool = False
    requested_at: datetime | None = None
    reason: NonEmptyString | None = None
    last_settled_request_sha256: Sha256 | None = None

    @field_validator("requested_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _aware(value, "repair stop timestamp")

    @model_validator(mode="after")
    def stop_fields_are_coherent(self) -> RepairCooperativeStop:
        if self.requested != (
            self.requested_at is not None and self.reason is not None
        ):
            raise ValueError("a cooperative stop requires both timestamp and reason")
        if not self.requested and self.last_settled_request_sha256 is not None:
            raise ValueError("an inactive cooperative stop cannot name a last request")
        return self


def repair_session_id(
    *,
    document_id: str,
    run_request_sha256: str,
    repair_config_sha256: str,
    initial_queue_sha256: str,
    deliverable_pages: tuple[int, ...],
    prerequisite_pages: tuple[int, ...] = (),
) -> str:
    return _content_sha256(
        {
            "identity_version": REPAIR_SESSION_ID_VERSION,
            "document_id": document_id,
            "run_request_sha256": run_request_sha256,
            "repair_config_sha256": repair_config_sha256,
            "initial_queue_sha256": initial_queue_sha256,
            "deliverable_pages": deliverable_pages,
            "prerequisite_pages": prerequisite_pages,
        }
    )


class RepairSession(StrictModel):
    schema_version: Literal[1] = 1
    artifact_schema_version: Literal["origami-repair-artifacts-v1"] = (
        REPAIR_ARTIFACT_SCHEMA_VERSION
    )
    session_id: Sha256
    document_id: Sha256
    run_request_sha256: Sha256
    repair_config_sha256: Sha256
    initial_queue_sha256: Sha256
    latest_queue_sha256: Sha256
    deliverable_pages: Annotated[
        tuple[Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)], ...], Field(min_length=1)
    ]
    prerequisite_pages: tuple[Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)], ...] = ()
    pages: Annotated[
        tuple[RepairPageBinding, ...], Field(max_length=MAX_BOOK_PAGES)
    ] = ()
    totals: RepairAccountingTotals = RepairAccountingTotals()
    cooperative_stop: RepairCooperativeStop = RepairCooperativeStop()
    state: RepairState = "pending"
    terminal_reason: RepairTerminalReason | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None

    @field_validator("created_at", "updated_at", "completed_at")
    @classmethod
    def timestamps_are_aware(cls, value: datetime | None) -> datetime | None:
        return None if value is None else _aware(value, "repair session timestamp")

    @model_validator(mode="after")
    def session_index_is_exact(self) -> RepairSession:
        expected_session_id = repair_session_id(
            document_id=self.document_id,
            run_request_sha256=self.run_request_sha256,
            repair_config_sha256=self.repair_config_sha256,
            initial_queue_sha256=self.initial_queue_sha256,
            deliverable_pages=self.deliverable_pages,
            prerequisite_pages=self.prerequisite_pages,
        )
        if self.session_id != expected_session_id:
            raise ValueError("repair session identity is stale")
        if self.updated_at < self.created_at:
            raise ValueError("repair session cannot update before it is created")
        for label, pages in (
            ("deliverable", self.deliverable_pages),
            ("prerequisite", self.prerequisite_pages),
        ):
            if list(pages) != sorted(set(pages)):
                raise ValueError(f"repair {label} pages must be unique and ascending")
        if set(self.deliverable_pages) & set(self.prerequisite_pages):
            raise ValueError(
                "repair deliverable and prerequisite pages must be disjoint"
            )
        page_indexes = [page.page_index for page in self.pages]
        if page_indexes != sorted(set(page_indexes)):
            raise ValueError("repair session page records must be unique and ascending")
        scheduled = set(self.deliverable_pages) | set(self.prerequisite_pages)
        if any(page_index not in scheduled for page_index in page_indexes):
            raise ValueError(
                "repair session indexes a page outside its requested scope"
            )
        terminal = self.state in {"complete", "needs_review", "failed"}
        if terminal != (self.terminal_reason is not None):
            raise ValueError("only a terminal repair session records a terminal reason")
        if terminal != (self.completed_at is not None):
            raise ValueError("only a terminal repair session records completed_at")
        if self.completed_at is not None and self.completed_at < self.created_at:
            raise ValueError("repair session cannot complete before it is created")
        if self.completed_at is not None and self.completed_at < self.updated_at:
            raise ValueError("repair session cannot complete before its last update")
        return self


class RepairVisionObservation(StrictModel):
    """Repair binding around existing page/crop evidence, not a competing schema."""

    schema_version: Literal[1] = 1
    request_sha256: Sha256
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    inputs: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(min_length=1, max_length=64)
    ]
    observation: ReviewRerunPinnedArtifact
    full_page_gate: ReviewRerunPinnedArtifact | None = None
    outcome: Literal["resolved", "unresolved"]
    provenance: RepairModelProvenance
    observed_at: datetime

    @field_validator("observed_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        return _aware(value, "repair vision observation timestamp")

    @model_validator(mode="after")
    def evidence_is_distinct(self) -> RepairVisionObservation:
        paths = [item.artifact for item in (*self.inputs, self.observation)]
        if len(paths) != len(set(paths)):
            raise ValueError("repair vision inputs and observation must be distinct")
        if self.provenance.vision_input_mode is None:
            raise ValueError("repair vision observation requires vision provenance")
        return self


def read_repair_session(run_root: str | Path) -> RepairSession:
    return RepairSession.model_validate_json(
        _bounded_json(repair_session_path(run_root))
    )


def write_repair_session(
    run_root: str | Path, value: RepairSession | Mapping[str, object]
) -> bool:
    session = (
        value
        if isinstance(value, RepairSession)
        else RepairSession.model_validate_json(_json_bytes(value))
    )
    return atomic_write_json(repair_session_path(run_root), session)


def read_repair_page(run_root: str | Path, page_index: int) -> RepairPageRecord:
    record = RepairPageRecord.model_validate_json(
        _bounded_json(repair_page_path(run_root, page_index))
    )
    if record.identity.page_index != page_index:
        raise BookRepairError(
            "repair page record identity differs from its canonical path"
        )
    return record


def write_repair_page(
    run_root: str | Path, value: RepairPageRecord | Mapping[str, object]
) -> bool:
    record = (
        value
        if isinstance(value, RepairPageRecord)
        else RepairPageRecord.model_validate_json(_json_bytes(value))
    )
    return atomic_write_json(
        repair_page_path(run_root, record.identity.page_index), record
    )


def read_repair_proposal(
    run_root: str | Path, page_index: int, cycle_number: int, attempt_number: int
) -> RepairProposal:
    proposal = RepairProposal.model_validate_json(
        _bounded_json(
            repair_proposal_path(run_root, page_index, cycle_number, attempt_number)
        )
    )
    if (proposal.page_index, proposal.cycle_number, proposal.attempt_number) != (
        page_index,
        cycle_number,
        attempt_number,
    ):
        raise BookRepairError(
            "repair proposal identity differs from its canonical path"
        )
    return proposal


def write_repair_proposal(
    run_root: str | Path, value: RepairProposal | Mapping[str, object]
) -> bool:
    # Validation is deliberately complete before the canonical path is created.
    proposal = (
        value
        if isinstance(value, RepairProposal)
        else RepairProposal.model_validate_json(_json_bytes(value))
    )
    path = repair_proposal_path(
        run_root, proposal.page_index, proposal.cycle_number, proposal.attempt_number
    )
    return atomic_write_json(path, proposal)


def read_repair_success_receipt(
    run_root: str | Path, request_sha256: str
) -> RepairCallSuccessReceipt:
    receipt = RepairCallSuccessReceipt.model_validate_json(
        _bounded_json(repair_call_path(run_root, request_sha256))
    )
    if receipt.request_sha256 != request_sha256:
        raise BookRepairError(
            "repair success receipt identity differs from its filename"
        )
    return receipt


def read_repair_failure_receipt(
    run_root: str | Path, request_sha256: str
) -> RepairCallFailureReceipt:
    receipt = RepairCallFailureReceipt.model_validate_json(
        _bounded_json(repair_call_path(run_root, request_sha256, failed=True))
    )
    if receipt.request_sha256 != request_sha256:
        raise BookRepairError(
            "repair failure receipt identity differs from its filename"
        )
    return receipt


def _verify_success_receipt_output(
    run_root: str | Path, receipt: RepairCallSuccessReceipt
) -> None:
    for binding in (
        *receipt.provenance.request.input_artifacts,
        *receipt.provenance.request.evidence_artifacts,
    ):
        _verify_binding(run_root, binding)
    request = receipt.provenance.request
    if receipt.observation is not None:
        _verify_binding(run_root, receipt.observation)
        return
    if receipt.proposal is None:
        raise BookRepairError("repair success receipt has no settled output")
    _verify_binding(run_root, receipt.proposal)
    proposal = RepairProposal.model_validate_json(
        _bounded_json(_confined_artifact_path(run_root, receipt.proposal.artifact))
    )
    if (
        proposal.document_id != request.document_id
        or proposal.run_request_sha256 != request.run_request_sha256
        or proposal.repair_request_sha256 != request.request_sha256
        or proposal.page_index != request.page_index
        or proposal.cycle_number != request.cycle_number
        or proposal.attempt_number != request.attempt_number
        or proposal.finding_id != request.finding_id
    ):
        raise BookRepairError("repair success receipt proposal identity is stale")


def write_repair_success_receipt(
    run_root: str | Path, value: RepairCallSuccessReceipt | Mapping[str, object]
) -> bool:
    receipt = (
        value
        if isinstance(value, RepairCallSuccessReceipt)
        else RepairCallSuccessReceipt.model_validate_json(_json_bytes(value))
    )
    failed_path = repair_call_path(run_root, receipt.request_sha256, failed=True)
    if failed_path.exists():
        raise BookRepairError(
            "an identical repair request already has a failed receipt"
        )
    _verify_success_receipt_output(run_root, receipt)
    return atomic_write_json(
        repair_call_path(run_root, receipt.request_sha256), receipt
    )


def write_repair_failure_receipt(
    run_root: str | Path, value: RepairCallFailureReceipt | Mapping[str, object]
) -> bool:
    receipt = (
        value
        if isinstance(value, RepairCallFailureReceipt)
        else RepairCallFailureReceipt.model_validate_json(_json_bytes(value))
    )
    success_path = repair_call_path(run_root, receipt.request_sha256)
    if success_path.exists():
        raise BookRepairError(
            "an identical repair request already has a success receipt"
        )
    return atomic_write_json(
        repair_call_path(run_root, receipt.request_sha256, failed=True), receipt
    )


def discover_settled_repair_receipt(
    run_root: str | Path, request_sha256: str
) -> RepairCallReceipt | None:
    """Return an identity-checked settled receipt without executing a network call."""

    success = repair_call_path(run_root, request_sha256)
    failed = repair_call_path(run_root, request_sha256, failed=True)
    if success.exists() and failed.exists():
        raise BookRepairError("one repair request has conflicting settled receipts")
    if success.exists():
        receipt = read_repair_success_receipt(run_root, request_sha256)
        _verify_success_receipt_output(run_root, receipt)
        return receipt
    if failed.exists():
        return read_repair_failure_receipt(run_root, request_sha256)
    return None


def _verify_vision_observation_bindings(
    run_root: str | Path, value: RepairVisionObservation
) -> None:
    for binding in (*value.inputs, value.observation):
        _verify_binding(run_root, binding)
    if value.full_page_gate is not None:
        _verify_binding(run_root, value.full_page_gate)


def read_repair_vision_observation(
    run_root: str | Path, page_index: int, request_sha256: str
) -> RepairVisionObservation:
    observation = RepairVisionObservation.model_validate_json(
        _bounded_json(
            repair_vision_observation_path(run_root, page_index, request_sha256)
        )
    )
    if (observation.page_index, observation.request_sha256) != (
        page_index,
        request_sha256,
    ):
        raise BookRepairError(
            "repair vision observation identity differs from its path"
        )
    _verify_vision_observation_bindings(run_root, observation)
    return observation


def write_repair_vision_observation(
    run_root: str | Path, value: RepairVisionObservation | Mapping[str, object]
) -> bool:
    observation = (
        value
        if isinstance(value, RepairVisionObservation)
        else RepairVisionObservation.model_validate_json(_json_bytes(value))
    )
    _verify_vision_observation_bindings(run_root, observation)
    return atomic_write_json(
        repair_vision_observation_path(
            run_root, observation.page_index, observation.request_sha256
        ),
        observation,
    )


# --------------------------------------------------------------------------- #
# Deterministic diagnosis and strict provider envelopes
# --------------------------------------------------------------------------- #

TEXT_REPAIR_CATEGORIES = frozenset(
    {
        ReviewCategory.CRITICAL_SEMANTIC_ERROR,
        ReviewCategory.FAILED_CRITERION,
        ReviewCategory.PRESERVED_TOKEN,
        ReviewCategory.TRANSLATION_REVIEW,
        ReviewCategory.TRANSLATION_CONFIDENCE,
        ReviewCategory.TRANSLATION_AMBIGUITY,
    }
)
LAYOUT_REPAIR_CATEGORIES = frozenset(
    {ReviewCategory.JAPANESE_RESIDUE, ReviewCategory.PROOF_AUDIT}
)
SUPPORTED_LAYOUT_FINDING_KINDS = frozenset(
    {
        "japanese_residue",
        "text_clipping",
        "placement_overlap",
        "protected_overlap",
        "marker_cleanup",
        "text_box",
    }
)
MAX_REPAIR_CONTEXT_ITEMS = 128
MAX_REPAIR_CONTEXT_TEXT_BYTES = 128 * 1024
MAX_LAYOUT_CLEANUP_EXPANSION = 0.025
MAX_LAYOUT_SUPPLEMENTAL_AREA = 0.01
MAX_LAYOUT_SUPPLEMENTAL_DISTANCE = 0.2
MIN_LAYOUT_FONT_SIZE_PT = 6.0
MIN_LAYOUT_CONTRAST_RATIO = 4.5
MIN_LAYOUT_BACKGROUND_SAMPLES = 16
MAX_LAYOUT_BACKGROUND_OUTLIER_FRACTION = 0.015


def _utc_now() -> datetime:
    return datetime.now(UTC)


def repair_queue_finding_id(item: ReviewQueueItem) -> str:
    """Bind one repair identity to every persisted queue fact, not list position."""

    return _content_sha256(
        {
            "identity_version": "origami-repair-finding-v1",
            "item": item.model_dump(mode="json"),
        }
    )


def repair_finding_from_queue(item: ReviewQueueItem) -> RepairFinding:
    evidence = tuple(
        ReviewRerunPinnedArtifact(artifact=value.artifact, sha256=value.sha256)
        for value in item.evidence
        if value.sha256 is not None
    )
    if not evidence:
        raise BookRepairError("model repair requires fully hashed queue evidence")
    return RepairFinding(
        finding_id=repair_queue_finding_id(item),
        priority=item.priority.value,
        category=item.category.value,
        source_stage=("review_queue" if item.stage is None else item.stage.value),
        region_ids=(() if item.region_id is None else (item.region_id,)),
        evidence=evidence,
        rationale=item.rationale,
    )


def select_text_repair_findings(
    queue: ReviewQueue,
    *,
    page_index: int,
    page_role: PageRole,
    prerequisite_required: bool = False,
) -> tuple[RepairFinding, ...]:
    """Select current P0/P1 semantic blockers inside the strict output scope."""

    if page_role is PageRole.CONTEXT_PREREQUISITE and not prerequisite_required:
        return ()
    if page_role not in {
        PageRole.DELIVERABLE,
        PageRole.CONTEXT_PREREQUISITE,
    }:
        return ()
    selected = [
        repair_finding_from_queue(item)
        for item in queue.items
        if item.page_index == page_index
        and item.priority in {ReviewPriority.P0, ReviewPriority.P1}
        and item.category in TEXT_REPAIR_CATEGORIES
        and item.region_id is not None
    ]
    return tuple(selected)


def select_layout_repair_findings(
    queue: ReviewQueue,
    *,
    page_index: int,
    page_role: PageRole,
    prerequisite_required: bool = False,
) -> tuple[RepairFinding, ...]:
    if page_role is PageRole.CONTEXT_PREREQUISITE and not prerequisite_required:
        return ()
    if page_role not in {
        PageRole.DELIVERABLE,
        PageRole.CONTEXT_PREREQUISITE,
    }:
        return ()
    return tuple(
        repair_finding_from_queue(item)
        for item in queue.items
        if item.page_index == page_index
        and item.priority in {ReviewPriority.P0, ReviewPriority.P1}
        and item.category in LAYOUT_REPAIR_CATEGORIES
        and item.region_id is not None
    )


class RepairCropEvidence(StrictModel):
    region_id: NonEmptyString
    image: ReviewRerunPinnedArtifact
    pixel_box: tuple[int, int, int, int]
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    output_width_px: Annotated[int, Field(gt=0)]
    output_height_px: Annotated[int, Field(gt=0)]
    image_bytes: Annotated[int, Field(gt=0, le=MAX_REPAIR_CROP_BYTES)]

    @model_validator(mode="after")
    def bounded_crop(self) -> RepairCropEvidence:
        left, top, right, bottom = self.pixel_box
        if not (
            0 <= left < right <= self.source_width_px
            and 0 <= top < bottom <= self.source_height_px
        ):
            raise ValueError("repair crop lies outside current OCR image bounds")
        if self.pixel_box == (0, 0, self.source_width_px, self.source_height_px):
            raise ValueError("a crop evidence packet may not contain a whole page")
        if self.output_width_px * self.output_height_px > MAX_REPAIR_CROP_PIXELS:
            raise ValueError("repair crop exceeds the global pixel bound")
        return self


class RepairTextRegionEvidence(StrictModel):
    region_id: NonEmptyString
    source_text: Annotated[str, Field(min_length=1, max_length=20_000)]
    current_english: Annotated[str, Field(min_length=1, max_length=20_000)] | None
    preserve_tokens: Annotated[tuple[NonEmptyString, ...], Field(max_length=256)] = ()
    glossary_terms: Annotated[tuple[GlossaryEntry, ...], Field(max_length=1024)] = ()
    geometry: SourcePolygon
    ocr_confidence: Annotated[float, Field(ge=0.0, le=1.0)] | None = None
    crop: RepairCropEvidence | None = None

    @model_validator(mode="after")
    def exact_region(self) -> RepairTextRegionEvidence:
        if self.geometry.region_id != self.region_id:
            raise ValueError("repair text geometry belongs to another region")
        if self.crop is not None and self.crop.region_id != self.region_id:
            raise ValueError("repair crop belongs to another region")
        if len(self.preserve_tokens) != len(set(self.preserve_tokens)):
            raise ValueError("repair preserve tokens must be unique")
        return self


class RepairNeighborEvidence(StrictModel):
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    source_text: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_CONTEXT_ITEMS)
    ] = ()
    current_english: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_CONTEXT_ITEMS)
    ] = ()
    artifacts: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(min_length=1, max_length=8)
    ]


class RepairTextEvidencePacket(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    full_page_gate: ReviewRerunPinnedArtifact | None = None
    finding: RepairFinding
    ocr_artifact: ReviewRerunPinnedArtifact
    translation_artifact: ReviewRerunPinnedArtifact
    glossary_artifact: ReviewRerunPinnedArtifact
    translation_source_request_sha256: Sha256
    regions: Annotated[
        tuple[RepairTextRegionEvidence, ...], Field(min_length=1, max_length=128)
    ]
    neighbors: Annotated[tuple[RepairNeighborEvidence, ...], Field(max_length=8)] = ()
    page_context: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_CONTEXT_ITEMS)
    ] = ()
    queue_evidence: Annotated[
        tuple[ReviewRerunPinnedArtifact, ...], Field(min_length=1, max_length=32)
    ]
    vision_observation: ReviewRerunPinnedArtifact | None = None

    @model_validator(mode="after")
    def exact_coverage(self) -> RepairTextEvidencePacket:
        if any(
            region.geometry.page_index != self.page_index for region in self.regions
        ):
            raise ValueError("repair text evidence belongs to another page")
        region_ids = tuple(region.region_id for region in self.regions)
        if len(region_ids) != len(set(region_ids)):
            raise ValueError("repair text evidence regions must be unique")
        if tuple(self.finding.region_ids) != region_ids:
            raise ValueError(
                "repair text evidence must cover the finding region set one-to-one"
            )
        if tuple(self.finding.evidence) != self.queue_evidence:
            raise ValueError("repair text queue evidence differs from the finding")
        context_bytes = sum(len(value.encode("utf-8")) for value in self.page_context)
        context_bytes += sum(
            len(value.encode("utf-8"))
            for neighbor in self.neighbors
            for value in (*neighbor.source_text, *neighbor.current_english)
        )
        if context_bytes > MAX_REPAIR_CONTEXT_TEXT_BYTES:
            raise ValueError("repair text context exceeds its UTF-8 bound")
        return self

    @property
    def bindings(self) -> tuple[ReviewRerunPinnedArtifact, ...]:
        values = [
            self.ocr_artifact,
            self.translation_artifact,
            self.glossary_artifact,
            *self.queue_evidence,
            *(binding for neighbor in self.neighbors for binding in neighbor.artifacts),
            *(region.crop.image for region in self.regions if region.crop is not None),
        ]
        if self.vision_observation is not None:
            values.append(self.vision_observation)
        if self.full_page_gate is not None:
            values.append(self.full_page_gate)
        unique: dict[str, ReviewRerunPinnedArtifact] = {}
        for binding in values:
            previous = unique.setdefault(binding.artifact, binding)
            if previous.sha256 != binding.sha256:
                raise BookRepairError(
                    "one text packet carries conflicting artifact hashes"
                )
        return tuple(unique.values())

    def identity_sha256(self) -> str:
        return _content_sha256(self.model_dump(mode="json"))


class LayoutAuditPolicyEvidence(StrictModel):
    minimum_font_size_pt: Annotated[
        float, Field(ge=MIN_LAYOUT_FONT_SIZE_PT, allow_inf_nan=False)
    ] = MIN_LAYOUT_FONT_SIZE_PT
    minimum_text_contrast_ratio: Annotated[
        float, Field(ge=MIN_LAYOUT_CONTRAST_RATIO, allow_inf_nan=False)
    ] = MIN_LAYOUT_CONTRAST_RATIO
    minimum_background_sample_pixels: Annotated[
        int, Field(ge=MIN_LAYOUT_BACKGROUND_SAMPLES)
    ] = MIN_LAYOUT_BACKGROUND_SAMPLES
    maximum_background_outlier_fraction: Annotated[
        float,
        Field(ge=0.0, le=MAX_LAYOUT_BACKGROUND_OUTLIER_FRACTION, allow_inf_nan=False),
    ] = MAX_LAYOUT_BACKGROUND_OUTLIER_FRACTION
    audit_config: ReviewRerunPinnedArtifact


class RepairLayoutEvidencePacket(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    finding: RepairFinding
    finding_kind: Literal[
        "japanese_residue",
        "text_clipping",
        "placement_overlap",
        "protected_overlap",
        "marker_cleanup",
        "text_box",
        "unsupported",
    ]
    region: SourcePolygon
    source_artifact: ReviewRerunPinnedArtifact
    ocr_artifact: ReviewRerunPinnedArtifact
    current_proof: ReviewRerunPinnedArtifact
    translation_artifact: ReviewRerunPinnedArtifact
    translation_source_request_sha256: Sha256
    all_ocr_geometry: Annotated[
        tuple[SourcePolygon, ...], Field(min_length=1, max_length=1024)
    ]
    protected_geometry: Annotated[
        tuple[SourcePolygon, ...], Field(max_length=1024)
    ] = ()
    false_positive_region_ids: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=1024)
    ] = ()
    residue_eligible_boxes: Annotated[
        tuple[NormalizedBox, ...], Field(max_length=128)
    ] = ()
    marker_box: NormalizedBox | None = None
    marker_component_box: tuple[int, int, int, int] | None = None
    image_width_px: Annotated[int, Field(gt=0)]
    image_height_px: Annotated[int, Field(gt=0)]
    audit_policy: LayoutAuditPolicyEvidence
    current_english: NonEmptyString | None = None
    preserve_tokens: Annotated[tuple[NonEmptyString, ...], Field(max_length=256)] = ()

    @model_validator(mode="after")
    def exact_layout_evidence(self) -> RepairLayoutEvidencePacket:
        if self.region.page_index != self.page_index:
            raise ValueError("layout source anchor belongs to another page")
        if tuple(self.finding.region_ids) != (self.region.region_id,):
            raise ValueError("layout finding must bind exactly one source anchor")
        all_ids = [value.region_id for value in self.all_ocr_geometry]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("layout OCR geometry IDs must be unique")
        source = next(
            (
                value
                for value in self.all_ocr_geometry
                if value.region_id == self.region.region_id
            ),
            None,
        )
        if source != self.region:
            raise ValueError("layout source anchor differs from current OCR geometry")
        protected_ids = [value.region_id for value in self.protected_geometry]
        if len(protected_ids) != len(set(protected_ids)):
            raise ValueError("protected layout geometry IDs must be unique")
        if tuple(self.false_positive_region_ids) != tuple(
            sorted(set(self.false_positive_region_ids))
        ):
            raise ValueError(
                "layout false-positive geometry IDs must be unique and sorted"
            )
        if (self.marker_box is None) != (self.marker_component_box is None):
            raise ValueError(
                "marker evidence requires both normalized and pixel geometry"
            )
        if self.marker_component_box is not None:
            left, top, right, bottom = self.marker_component_box
            if not (
                0 <= left < right <= self.image_width_px
                and 0 <= top < bottom <= self.image_height_px
            ):
                raise ValueError("marker component lies outside the current image")
        return self

    @property
    def bindings(self) -> tuple[ReviewRerunPinnedArtifact, ...]:
        values = (
            self.source_artifact,
            self.ocr_artifact,
            self.current_proof,
            self.translation_artifact,
            self.audit_policy.audit_config,
            *self.finding.evidence,
        )
        unique: dict[str, ReviewRerunPinnedArtifact] = {}
        for binding in values:
            previous = unique.setdefault(binding.artifact, binding)
            if previous.sha256 != binding.sha256:
                raise BookRepairError("one layout packet carries conflicting hashes")
        return tuple(unique.values())

    def identity_sha256(self) -> str:
        return _content_sha256(self.model_dump(mode="json"))


class RepairTranslationAction(StrictModel):
    action: Literal["translation_revision"]
    region_id: NonEmptyString
    english: NonEmptyString
    severity: Literal["info", "warning", "error"]
    category: NonEmptyString
    rationale: NonEmptyString


class RepairFalsePositiveAction(StrictModel):
    action: Literal["false_positive"]
    region_id: NonEmptyString
    severity: Literal["info", "warning", "error"]
    category: NonEmptyString
    rationale: NonEmptyString


class RepairVisionRequestAction(StrictModel):
    action: Literal["request_vision_review"]
    region_ids: Annotated[
        tuple[NonEmptyString, ...], Field(min_length=1, max_length=128)
    ]
    evidence_kind: Literal["crops", "full_page"]
    rationale: NonEmptyString


class RepairEscalateAction(StrictModel):
    action: Literal["escalate"]
    unresolved_issue: NonEmptyString
    missing_evidence: Annotated[
        tuple[NonEmptyString, ...], Field(min_length=1, max_length=64)
    ]


type RepairTextAction = Annotated[
    RepairTranslationAction
    | RepairFalsePositiveAction
    | RepairVisionRequestAction
    | RepairEscalateAction,
    Field(discriminator="action"),
]


class RepairTextModelResponse(StrictModel):
    finding_id: NonEmptyString
    rationale: NonEmptyString
    confidence: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    alternatives: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_PROPOSAL_ALTERNATIVES)
    ] = ()
    proposal: RepairTextAction


class RepairLayoutIntentAction(StrictModel):
    action: Literal["layout_revision"]
    region_id: NonEmptyString
    replacement_box: NormalizedBox | None = None
    cleanup_box: NormalizedBox | None = None
    cleanup_excluded_boxes: tuple[NormalizedBox, ...] = ()
    marker_cleanup_boxes: tuple[NormalizedBox, ...] = ()
    supplemental_cleanup_boxes: tuple[NormalizedBox, ...] = ()
    orientation: Literal["horizontal", "vertical"] | None = None
    reason: NonEmptyString


type RepairLayoutAction = Annotated[
    RepairLayoutIntentAction | RepairTranslationAction | RepairEscalateAction,
    Field(discriminator="action"),
]


class RepairLayoutModelResponse(StrictModel):
    finding_id: NonEmptyString
    rationale: NonEmptyString
    confidence: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    alternatives: Annotated[
        tuple[NonEmptyString, ...], Field(max_length=MAX_REPAIR_PROPOSAL_ALTERNATIVES)
    ] = ()
    proposal: RepairLayoutAction


class RepairProviderResponse(StrictModel):
    structured_output_text: Annotated[
        str, Field(min_length=1, max_length=MAX_REPAIR_RESPONSE_TEXT_BYTES)
    ]
    resolved_model: NonEmptyString
    provider: NonEmptyString
    provider_response_id: Annotated[str, Field(min_length=1, max_length=255)] | None = (
        None
    )
    usage: RepairUsage | None = None
    actual_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    predicted_cost_usd: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    started_at: datetime
    settled_at: datetime

    @field_validator("started_at", "settled_at")
    @classmethod
    def aware_provider_time(cls, value: datetime) -> datetime:
        return _aware(value, "repair provider timestamp")

    @model_validator(mode="after")
    def provider_time_order(self) -> RepairProviderResponse:
        if self.settled_at < self.started_at:
            raise ValueError("repair provider response settled before dispatch")
        return self


class RepairVisionAdapterExecution(ReviewRerunVisionExecution):
    call: RepairProviderResponse


class RepairVisionBilledFailure(BookRepairError):
    failure_type: Literal["provider", "schema", "validation", "content"]

    def __init__(
        self,
        response: RepairProviderResponse,
        *,
        failure_type: Literal["provider", "schema", "validation", "content"],
        message: str,
    ) -> None:
        self.response = response
        self.failure_type = failure_type
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class RepairProviderRequest:
    identity: RepairRequestIdentity
    system_prompt: str
    evidence_payload: Mapping[str, object]
    response_schema: Mapping[str, object]


class RepairDispatchError(BookRepairError):
    failure_type: Literal["provider", "schema", "validation", "content"]
    fallback_allowed: bool

    def __init__(
        self,
        message: str,
        *,
        failure_type: Literal[
            "provider", "schema", "validation", "content"
        ] = "provider",
        fallback_allowed: bool,
    ) -> None:
        self.failure_type = failure_type
        self.fallback_allowed = fallback_allowed
        super().__init__(message)


class RepairDispatchAdapter(Protocol):
    def dispatch(self, request: RepairProviderRequest) -> RepairProviderResponse: ...


class OpenRouterRepairClient:
    """One strict structured-output transport; it owns no repair policy or apply."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        endpoint: str = "https://openrouter.ai/api/v1/chat/completions",
        clock: Callable[[], datetime] = _utc_now,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RepairDispatchError(
                "OPENROUTER_API_KEY is required for repair dispatch",
                fallback_allowed=False,
            )
        self._api_key = key
        self._client = client or httpx.Client()
        self._owns_client = client is None
        self._endpoint = endpoint
        self._clock = clock
        self._monotonic = monotonic

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def dispatch(self, request: RepairProviderRequest) -> RepairProviderResponse:
        identity = request.identity
        if identity.provider_policy_sha256 != REPAIR_PROVIDER_POLICY_SHA256:
            raise RepairDispatchError(
                "repair provider policy identity is missing or stale",
                failure_type="validation",
                fallback_allowed=False,
            )
        policy = resolve_model_price_policy(
            identity.requested_model,
            allow_unpriced_model=identity.allow_unpriced_model,
            price_policy=identity.price_policy,
        )
        payload: dict[str, object] = {
            "model": identity.requested_model,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        request.evidence_payload,
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                },
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "origami_repair_proposal",
                    "strict": True,
                    "schema": request.response_schema,
                },
            },
            "max_tokens": identity.max_output_tokens,
            "plugins": [],
            "provider": {
                "allow_fallbacks": False,
                "require_parameters": True,
                "sort": "throughput",
                "zdr": identity.zdr,
            },
        }
        reasoning = identity.reasoning.payload()
        if reasoning is not None:
            payload["reasoning"] = reasoning
        provider = payload["provider"]
        assert isinstance(provider, dict)
        if identity.price_policy is not None:
            provider["max_price"] = {
                "prompt": identity.price_policy.input_usd_per_million_tokens,
                "completion": identity.price_policy.output_usd_per_million_tokens,
            }
        planned_prompt = envelope_input_tokens(payload)
        if (
            planned_prompt + identity.max_output_tokens
            > identity.request_context_limit_tokens
        ):
            raise RepairDispatchError(
                "repair evidence exceeds the configured request context limit",
                failure_type="content",
                fallback_allowed=False,
            )
        predicted = (
            planned_prompt * policy.input_usd_per_million_tokens
            + identity.max_output_tokens * policy.output_usd_per_million_tokens
        ) / 1_000_000
        started_at = _aware(self._clock(), "repair dispatch start")
        try:
            response = self._client.post(
                self._endpoint,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=identity.timeout_seconds,
            )
        except httpx.HTTPError as error:
            raise RepairDispatchError(
                f"repair transport failed: {type(error).__name__}",
                fallback_allowed=False,
            ) from error
        if response.status_code != 200:
            fallback_allowed = response.status_code == 404 and (
                "No endpoints found" in response.text
            )
            raise RepairDispatchError(
                f"repair provider returned HTTP {response.status_code}",
                fallback_allowed=fallback_allowed,
            )
        try:
            parsed_body = response.json()
        except ValueError:
            parsed_body = {}
        body: Mapping[str, object] = (
            parsed_body if isinstance(parsed_body, Mapping) else {}
        )
        choices = body.get("choices")
        content: object = None
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
            message = choices[0].get("message")
            if isinstance(message, Mapping):
                content = message.get("content")
        if not isinstance(content, str) or not content:
            content = "{}"
        if len(content.encode("utf-8")) > MAX_REPAIR_RESPONSE_TEXT_BYTES:
            content = content.encode("utf-8")[:MAX_REPAIR_RESPONSE_TEXT_BYTES].decode(
                "utf-8", errors="ignore"
            )
        usage_payload = body.get("usage")
        usage: RepairUsage | None = None
        if isinstance(usage_payload, Mapping):
            details = usage_payload.get("completion_tokens_details")
            reasoning_tokens = (
                details.get("reasoning_tokens")
                if isinstance(details, Mapping)
                else None
            )
            usage = RepairUsage(
                prompt_tokens=(
                    usage_payload.get("prompt_tokens")
                    if isinstance(usage_payload.get("prompt_tokens"), int)
                    else None
                ),
                completion_tokens=(
                    usage_payload.get("completion_tokens")
                    if isinstance(usage_payload.get("completion_tokens"), int)
                    else None
                ),
                reasoning_tokens=(
                    reasoning_tokens if isinstance(reasoning_tokens, int) else None
                ),
                total_tokens=(
                    usage_payload.get("total_tokens")
                    if isinstance(usage_payload.get("total_tokens"), int)
                    else None
                ),
            )
        actual = body.get("cost")
        if not isinstance(actual, (int, float)) or isinstance(actual, bool):
            actual = None
        metadata = body.get("openrouter_metadata")
        provider_name: object = None
        if isinstance(metadata, Mapping):
            provider_name = metadata.get("provider_name") or metadata.get("provider")
        resolved_model_value = body.get("model")
        resolved_model = (
            resolved_model_value
            if isinstance(resolved_model_value, str) and resolved_model_value
            else identity.requested_model
        )
        response_id_value = body.get("id")
        response_id = response_id_value if isinstance(response_id_value, str) else None
        return RepairProviderResponse(
            structured_output_text=content,
            resolved_model=resolved_model,
            provider=(
                provider_name
                if isinstance(provider_name, str) and provider_name
                else "openrouter:unreported"
            ),
            provider_response_id=response_id,
            usage=usage,
            actual_cost_usd=None if actual is None else float(actual),
            predicted_cost_usd=predicted,
            started_at=started_at,
            settled_at=_aware(self._clock(), "repair dispatch settlement"),
        )


def build_repair_request_identity(
    *,
    document_id: str,
    run_request_sha256: str,
    config: RepairConfig,
    page_index: int,
    finding_id: str,
    cycle_number: int,
    attempt_number: int,
    role: RepairModelRole,
    prompt_version: Literal[
        "origami-repair-text-v1",
        "origami-repair-vision-v1",
        "origami-repair-layout-v1",
    ],
    input_artifacts: Sequence[ReviewRerunPinnedArtifact],
    evidence_artifacts: Sequence[ReviewRerunPinnedArtifact] = (),
    evidence_packet_sha256: str,
    zdr: bool,
    allow_unpriced_model: bool,
    validation_feedback: Sequence[str] = (),
) -> RepairRequestIdentity:
    model = config.model_for_role(role)
    if model is None:
        raise RepairDispatchError(
            f"{role} has no configured model", fallback_allowed=False
        )
    configured_policy = config.price_policy_for_role(role)
    resolved_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=configured_policy,
    )
    is_vision = role in {"repair_vision", "repair_vision_fallback"}
    if is_vision:
        reasoning = config.vision_reasoning
        context_limit = config.vision_request_context_limit_tokens
        output_tokens = config.vision_max_output_tokens
        timeout = config.vision_timeout_seconds
    else:
        reasoning = config.text_reasoning
        context_limit = config.text_request_context_limit_tokens
        output_tokens = config.text_max_output_tokens
        timeout = config.text_timeout_seconds
    feedback_sha = (
        None
        if not validation_feedback
        else _content_sha256({"validation_feedback": tuple(validation_feedback)})
    )
    payload: dict[str, object] = {
        "schema_version": 1,
        "identity_version": REPAIR_REQUEST_ID_VERSION,
        "document_id": document_id,
        "run_request_sha256": run_request_sha256,
        "repair_config_sha256": repair_config_sha256(config),
        "page_index": page_index,
        "finding_id": finding_id,
        "cycle_number": cycle_number,
        "attempt_number": attempt_number,
        "role": role,
        "requested_model": model,
        "prompt_version": prompt_version,
        "reasoning": reasoning.model_dump(mode="json"),
        "input_token_estimator_version": INPUT_TOKEN_ESTIMATOR_VERSION,
        "vision_input_mode": config.vision_input_mode if is_vision else None,
        "zdr": zdr,
        "request_context_limit_tokens": context_limit,
        "max_output_tokens": output_tokens,
        "timeout_seconds": timeout,
        "allow_unpriced_model": allow_unpriced_model,
        "price_policy": {
            "input_usd_per_million_tokens": (
                resolved_policy.input_usd_per_million_tokens
            ),
            "output_usd_per_million_tokens": (
                resolved_policy.output_usd_per_million_tokens
            ),
            "source": resolved_policy.source,
            "as_of": resolved_policy.as_of,
        },
        "provider_policy_sha256": REPAIR_PROVIDER_POLICY_SHA256,
        "input_artifacts": [value.model_dump(mode="json") for value in input_artifacts],
        "evidence_artifacts": [
            value.model_dump(mode="json") for value in evidence_artifacts
        ],
        "validation_feedback_sha256": feedback_sha,
        "evidence_packet_sha256": evidence_packet_sha256,
    }
    return RepairRequestIdentity.model_validate_json(
        _json_bytes({"request_sha256": repair_request_sha256(payload), **payload})
    )


def _text_system_prompt(prompt_version: str) -> str:
    if prompt_version != "origami-repair-text-v1":
        raise BookRepairError("unsupported repair text prompt version")
    return (
        "Repair exactly the named origami translation finding from the supplied "
        "source OCR, crop, current English, glossary, neighboring steps, and pinned "
        "evidence. Return only the strict JSON schema. Preserve every preserve token. "
        "Do not edit OCR, geometry, audit policy, waivers, acceptance, or source files. "
        "Request vision or escalate when the evidence cannot prove a correction."
    )


def _layout_system_prompt(prompt_version: str) -> str:
    if prompt_version != "origami-repair-layout-v1":
        raise BookRepairError("unsupported repair layout prompt version")
    return (
        "Propose exactly one bounded geometry intent for the named supported finding, "
        "or a concise English revision, or escalate. Return only the strict JSON "
        "schema. Never change thresholds, protected geometry, OCR truth, waivers, "
        "acceptance, source files, or pixels."
    )


def _model_provenance(
    request: RepairRequestIdentity, response: RepairProviderResponse
) -> RepairModelProvenance:
    return RepairModelProvenance(
        role=request.role,
        requested_model=request.requested_model,
        resolved_model=response.resolved_model,
        provider=response.provider,
        prompt_version=request.prompt_version,
        reasoning=request.reasoning,
        zdr=request.zdr,
        vision_input_mode=request.vision_input_mode,
    )


def _proposal_common(
    request: RepairRequestIdentity,
    response: RepairProviderResponse,
    *,
    priority: RepairPriority,
    source_geometry: Sequence[SourcePolygon],
    rationale: str,
    confidence: float,
    alternatives: Sequence[str],
) -> dict[str, object]:
    return {
        "document_id": request.document_id,
        "run_request_sha256": request.run_request_sha256,
        "repair_request_sha256": request.request_sha256,
        "page_index": request.page_index,
        "cycle_number": request.cycle_number,
        "attempt_number": request.attempt_number,
        "finding_id": request.finding_id,
        "priority": priority,
        "input_artifacts": request.input_artifacts,
        "evidence_artifacts": request.evidence_artifacts,
        "source_geometry": tuple(source_geometry),
        "alternatives": tuple(alternatives),
        "rationale": rationale,
        "confidence": confidence,
        "model": _model_provenance(request, response),
    }


def proposal_from_text_response(
    request: RepairRequestIdentity,
    response: RepairProviderResponse,
    packet: RepairTextEvidencePacket,
    model_response: RepairTextModelResponse,
) -> RepairProposal:
    if model_response.finding_id != packet.finding.finding_id:
        raise BookRepairError("repair response does not cover the requested finding")
    action = model_response.proposal
    update: dict[str, object]
    if isinstance(action, RepairTranslationAction):
        update = {
            "translation_revision": TranslationRevisionEntry(
                region_id=action.region_id,
                english=action.english,
                disposition="revised",
                severity=action.severity,
                category=action.category,
                rationale=action.rationale,
            )
        }
    elif isinstance(action, RepairFalsePositiveAction):
        update = {
            "false_positive": TranslationRevisionEntry(
                region_id=action.region_id,
                english=None,
                disposition="false_positive",
                severity=action.severity,
                category=action.category,
                rationale=action.rationale,
            )
        }
    elif isinstance(action, RepairVisionRequestAction):
        gate = packet.full_page_gate if action.evidence_kind == "full_page" else None
        update = {
            "request_vision_review": RepairVisionReviewRequest(
                finding_ids=(packet.finding.finding_id,),
                region_ids=action.region_ids,
                evidence_kind=action.evidence_kind,
                full_page_gate=gate,
                rationale=action.rationale,
            )
        }
    else:
        update = {
            "escalate": RepairEscalation(
                unresolved_issue=action.unresolved_issue,
                missing_evidence=action.missing_evidence,
            )
        }
    return RepairProposal.model_validate(
        {
            **_proposal_common(
                request,
                response,
                priority=packet.finding.priority,
                source_geometry=tuple(region.geometry for region in packet.regions),
                rationale=model_response.rationale,
                confidence=model_response.confidence,
                alternatives=model_response.alternatives,
            ),
            **update,
        }
    )


def proposal_from_layout_response(
    request: RepairRequestIdentity,
    response: RepairProviderResponse,
    packet: RepairLayoutEvidencePacket,
    model_response: RepairLayoutModelResponse,
) -> RepairProposal:
    if model_response.finding_id != packet.finding.finding_id:
        raise BookRepairError("layout response does not cover the requested finding")
    action = model_response.proposal
    if isinstance(action, RepairLayoutIntentAction):
        update: dict[str, object] = {
            "layout_revision": PacketLayoutRevision(
                page_index=packet.page_index,
                region_id=action.region_id,
                replacement_box=action.replacement_box,
                cleanup_box=action.cleanup_box,
                cleanup_excluded_boxes=action.cleanup_excluded_boxes,
                marker_cleanup_boxes=action.marker_cleanup_boxes,
                supplemental_cleanup_boxes=action.supplemental_cleanup_boxes,
                orientation=action.orientation,
                reason=action.reason,
            )
        }
    elif isinstance(action, RepairTranslationAction):
        update = {
            "translation_revision": TranslationRevisionEntry(
                region_id=action.region_id,
                english=action.english,
                disposition="revised",
                severity=action.severity,
                category=action.category,
                rationale=action.rationale,
            )
        }
    else:
        update = {
            "escalate": RepairEscalation(
                unresolved_issue=action.unresolved_issue,
                missing_evidence=action.missing_evidence,
            )
        }
    return RepairProposal.model_validate(
        {
            **_proposal_common(
                request,
                response,
                priority=packet.finding.priority,
                source_geometry=(packet.region,),
                rationale=model_response.rationale,
                confidence=model_response.confidence,
                alternatives=model_response.alternatives,
            ),
            **update,
        }
    )


def _artifact_model(
    run_root: str | Path,
    binding: ReviewRerunPinnedArtifact,
    model: type[Any],
) -> Any:
    _verify_binding(run_root, binding)
    return model.model_validate_json(
        _bounded_json(_confined_artifact_path(run_root, binding.artifact))
    )


def validate_text_proposal(
    run_root: str | Path,
    proposal: RepairProposal,
    request: RepairRequestIdentity,
    packet: RepairTextEvidencePacket,
) -> None:
    if request.evidence_packet_sha256 != packet.identity_sha256():
        raise BookRepairError("repair request carries a stale text evidence identity")
    if (
        proposal.repair_request_sha256 != request.request_sha256
        or proposal.finding_id != packet.finding.finding_id
        or proposal.page_index != packet.page_index
    ):
        raise BookRepairError("repair text proposal identity is stale")
    if tuple(proposal.input_artifacts) != tuple(request.input_artifacts):
        raise BookRepairError("repair proposal input hashes differ from its request")
    if tuple(proposal.evidence_artifacts) != tuple(request.evidence_artifacts):
        raise BookRepairError("repair proposal evidence hashes differ from its request")
    for binding in packet.bindings:
        _verify_binding(run_root, binding)
    ocr = _artifact_model(run_root, packet.ocr_artifact, OCRPage)
    translation = _artifact_model(
        run_root, packet.translation_artifact, TranslationArtifact
    )
    glossary = _artifact_model(run_root, packet.glossary_artifact, GlossaryArtifact)
    if (
        ocr.document_id != packet.document_id
        or translation.document_id != packet.document_id
        or glossary.document_id != packet.document_id
        or ocr.page_index != packet.page_index
        or translation.page_index != packet.page_index
    ):
        raise BookRepairError("repair text packet artifact identity is stale")
    if translation.request_sha256 != packet.translation_source_request_sha256:
        raise BookRepairError("translation source_request_sha256 is stale")
    ocr_by_id = {region.region_id: region for region in ocr.regions}
    result_by_id = {result.region_id: result for result in translation.result.results}
    evidence_by_id = {region.region_id: region for region in packet.regions}
    for region_id, evidence in evidence_by_id.items():
        observed = ocr_by_id.get(region_id)
        result = result_by_id.get(region_id)
        if observed is None or result is None:
            raise BookRepairError("repair text region is absent from current artifacts")
        if (
            observed.text != evidence.source_text
            or SourcePolygon.from_region(observed) != evidence.geometry
            or result.english != evidence.current_english
            or tuple(result.preserve_tokens) != evidence.preserve_tokens
        ):
            raise BookRepairError("repair text region evidence is stale")
        if evidence.crop is not None:
            crop = evidence.crop
            if (
                crop.source_width_px != ocr.width_px
                or crop.source_height_px != ocr.height_px
            ):
                raise BookRepairError("repair crop bounds differ from current OCR")
            crop_path = _confined_artifact_path(run_root, crop.image.artifact)
            if crop_path.stat().st_size != crop.image_bytes:
                raise BookRepairError("repair crop byte count is stale")
    entry = proposal.translation_revision or proposal.false_positive
    if entry is not None:
        evidence = evidence_by_id.get(entry.region_id)
        if evidence is None:
            raise BookRepairError("repair text action names an uncovered region")
        if entry.english is not None:
            absent = [
                token
                for token in evidence.preserve_tokens
                if token not in entry.english
            ]
            if absent:
                raise BookRepairError(
                    f"repair revision omitted preserve tokens: {absent}"
                )
            if entry.english == evidence.current_english:
                raise BookRepairError("repair revision is a no-op")
    if proposal.request_vision_review is not None:
        action = proposal.request_vision_review
        if action.finding_ids != (packet.finding.finding_id,):
            raise BookRepairError("vision request does not cover the finding exactly")
        if tuple(action.region_ids) != tuple(evidence_by_id):
            raise BookRepairError(
                "vision request does not cover the current region set"
            )


def _box_bounds(box: NormalizedBox) -> tuple[float, float, float, float]:
    return box.left, box.top, box.right, box.bottom


def _bounds_overlap(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def _contains_bounds(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    *,
    margin: float = 0.0,
) -> bool:
    return (
        outer[0] - margin <= inner[0]
        and outer[1] - margin <= inner[1]
        and outer[2] + margin >= inner[2]
        and outer[3] + margin >= inner[3]
    )


def validate_layout_proposal(
    run_root: str | Path,
    proposal: RepairProposal,
    request: RepairRequestIdentity,
    packet: RepairLayoutEvidencePacket,
) -> None:
    if request.evidence_packet_sha256 != packet.identity_sha256():
        raise BookRepairError("layout request carries stale evidence identity")
    if (
        proposal.repair_request_sha256 != request.request_sha256
        or proposal.finding_id != packet.finding.finding_id
        or proposal.page_index != packet.page_index
        or tuple(proposal.input_artifacts) != tuple(request.input_artifacts)
        or tuple(proposal.evidence_artifacts) != tuple(request.evidence_artifacts)
    ):
        raise BookRepairError("layout proposal request/evidence identity is stale")
    for binding in packet.bindings:
        _verify_binding(run_root, binding)
    if packet.finding_kind == "unsupported":
        if proposal.escalate is not None:
            return
        raise BookRepairError(
            "unsupported layout findings may only produce a named escalation"
        )
    if packet.finding_kind not in SUPPORTED_LAYOUT_FINDING_KINDS:
        raise BookRepairError("unsupported layout finding classification")
    if packet.source_artifact.sha256 != packet.document_id:
        raise BookRepairError("layout source PDF hash differs from the document")
    ocr = _artifact_model(run_root, packet.ocr_artifact, OCRPage)
    if (
        ocr.document_id != packet.document_id
        or ocr.page_index != packet.page_index
        or tuple(SourcePolygon.from_region(region) for region in ocr.regions)
        != packet.all_ocr_geometry
    ):
        raise BookRepairError("layout OCR geometry is stale")
    translation = _artifact_model(
        run_root, packet.translation_artifact, TranslationArtifact
    )
    if (
        translation.document_id != packet.document_id
        or translation.page_index != packet.page_index
        or translation.request_sha256 != packet.translation_source_request_sha256
    ):
        raise BookRepairError("layout translation source identity is stale")
    proof = _artifact_model(run_root, packet.current_proof, PageProofArtifact)
    if proof.document_id != packet.document_id or proof.page_index != packet.page_index:
        raise BookRepairError("layout proof identity is stale")
    proof_false_positives = tuple(
        sorted(
            disposition.region_id
            for disposition in proof.dispositions
            if disposition.disposition.value == "false_positive"
        )
    )
    if proof_false_positives != packet.false_positive_region_ids:
        raise BookRepairError("layout false-positive geometry evidence is stale")
    placement = next(
        (
            value
            for value in proof.placements
            if value.region_id == packet.region.region_id
        ),
        None,
    )
    marker = None if placement is None else placement.protected_marker
    if marker is None:
        if packet.marker_box is not None or packet.marker_component_box is not None:
            raise BookRepairError("layout marker evidence is stale")
    elif (
        packet.marker_box != marker.box
        or packet.marker_component_box != marker.component_bbox_px
    ):
        raise BookRepairError("layout marker geometry differs from current proof")
    if proposal.layout_revision is None:
        if proposal.translation_revision is not None:
            if packet.finding_kind not in {
                "text_clipping",
                "placement_overlap",
                "text_box",
            }:
                raise BookRepairError(
                    "this layout finding cannot hand off to concise English"
                )
            result = next(
                (
                    value
                    for value in translation.result.results
                    if value.region_id == packet.region.region_id
                ),
                None,
            )
            if (
                result is None
                or result.english != packet.current_english
                or tuple(result.preserve_tokens) != packet.preserve_tokens
            ):
                raise BookRepairError(
                    "layout concise-English evidence differs from current translation"
                )
            entry = proposal.translation_revision
            if entry.region_id != packet.region.region_id:
                raise BookRepairError("concise-English handoff names another region")
            assert entry.english is not None
            absent = [
                token for token in packet.preserve_tokens if token not in entry.english
            ]
            if absent:
                raise BookRepairError(
                    f"concise-English handoff omitted preserve tokens: {absent}"
                )
            if entry.english == packet.current_english:
                raise BookRepairError("concise-English handoff is a no-op")
            return
        if proposal.escalate is not None:
            return
        raise BookRepairError("layout repair emitted an unsupported action")
    revision = proposal.layout_revision
    if (
        revision.page_index != packet.page_index
        or revision.region_id != packet.region.region_id
    ):
        raise BookRepairError("layout proposal differs from its source anchor")
    owner = packet.region.polygon.bounds
    other_geometry = tuple(
        value
        for value in packet.all_ocr_geometry
        if value.region_id != revision.region_id
    )
    protected = tuple(packet.protected_geometry)
    if revision.replacement_box is not None:
        replacement = _box_bounds(revision.replacement_box)
        conflicts = [
            value.region_id
            for value in (*other_geometry, *protected)
            if _bounds_overlap(replacement, value.polygon.bounds)
        ]
        if conflicts:
            raise BookRepairError(
                f"replacement box overlaps protected geometry: {sorted(set(conflicts))}"
            )
    effective_cleanup = owner
    if revision.cleanup_box is not None:
        cleanup = _box_bounds(revision.cleanup_box)
        if not _contains_bounds(cleanup, owner):
            raise BookRepairError("cleanup box does not contain its source OCR anchor")
        expansion = (
            owner[0] - cleanup[0],
            owner[1] - cleanup[1],
            cleanup[2] - owner[2],
            cleanup[3] - owner[3],
        )
        if any(value > MAX_LAYOUT_CLEANUP_EXPANSION + 1e-9 for value in expansion):
            raise BookRepairError("cleanup box exceeds the safe expansion limit")
        conflicts = [
            value.region_id
            for value in (*other_geometry, *protected)
            if _bounds_overlap(cleanup, value.polygon.bounds)
        ]
        if conflicts:
            raise BookRepairError(
                f"cleanup box overlaps protected geometry: {sorted(set(conflicts))}"
            )
        if packet.marker_box is not None and _bounds_overlap(
            cleanup, _box_bounds(packet.marker_box)
        ):
            raise BookRepairError("cleanup box overlaps a protected marker")
        effective_cleanup = cleanup
    exclusions: list[tuple[float, float, float, float]] = []
    for box in revision.cleanup_excluded_boxes:
        bounds = _box_bounds(box)
        if not _bounds_overlap(bounds, effective_cleanup) or not _contains_bounds(
            effective_cleanup, bounds, margin=0.005
        ):
            raise BookRepairError("cleanup exclusion exceeds its owned cleanup mask")
        if any(_bounds_overlap(bounds, prior) for prior in exclusions):
            raise BookRepairError("cleanup exclusions overlap")
        if any(
            _bounds_overlap(bounds, value.polygon.bounds) for value in other_geometry
        ):
            raise BookRepairError("cleanup exclusion reaches another OCR region")
        exclusions.append(bounds)
    marker_windows: list[tuple[float, float, float, float]] = []
    for box in revision.marker_cleanup_boxes:
        if packet.marker_box is None or packet.marker_component_box is None:
            raise BookRepairError("marker cleanup lacks page-derived marker evidence")
        bounds = _box_bounds(box)
        if not _contains_bounds(effective_cleanup, bounds):
            raise BookRepairError("marker cleanup reaches outside the owned mask")
        if not _bounds_overlap(bounds, _box_bounds(packet.marker_box)):
            raise BookRepairError("marker cleanup does not reach marker padding")
        component = (
            packet.marker_component_box[0] / packet.image_width_px,
            packet.marker_component_box[1] / packet.image_height_px,
            packet.marker_component_box[2] / packet.image_width_px,
            packet.marker_component_box[3] / packet.image_height_px,
        )
        if _bounds_overlap(bounds, component):
            raise BookRepairError("marker cleanup would erase marker component pixels")
        if any(
            _bounds_overlap(bounds, prior) for prior in (*exclusions, *marker_windows)
        ):
            raise BookRepairError("marker cleanup overlaps preserved or prior geometry")
        marker_windows.append(bounds)
    for box in revision.supplemental_cleanup_boxes:
        bounds = _box_bounds(box)
        area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
        if area > MAX_LAYOUT_SUPPLEMENTAL_AREA:
            raise BookRepairError("supplemental cleanup exceeds the fixed area cap")
        horizontal_gap = max(owner[0] - bounds[2], bounds[0] - owner[2], 0.0)
        vertical_gap = max(owner[1] - bounds[3], bounds[1] - owner[3], 0.0)
        if (
            horizontal_gap > MAX_LAYOUT_SUPPLEMENTAL_DISTANCE
            or vertical_gap > MAX_LAYOUT_SUPPLEMENTAL_DISTANCE
        ):
            raise BookRepairError("supplemental cleanup is too far from its owner")
        if not any(
            _bounds_overlap(bounds, _box_bounds(eligible))
            for eligible in packet.residue_eligible_boxes
        ):
            raise BookRepairError(
                "supplemental cleanup lacks exact residue eligibility evidence"
            )
        conflicts = [
            value.region_id
            for value in (*other_geometry, *protected)
            if value.region_id not in packet.false_positive_region_ids
            and _bounds_overlap(bounds, value.polygon.bounds)
        ]
        if conflicts:
            raise BookRepairError(
                f"supplemental cleanup overlaps protected geometry: {conflicts}"
            )


class RepairProposalDispatchResult(StrictModel):
    request: RepairRequestIdentity
    receipt: RepairCallSuccessReceipt
    proposal: RepairProposal
    cache_hit: bool
    prior_failures: tuple[RepairCallFailureReceipt, ...] = ()

    @model_validator(mode="after")
    def proposal_receipt_is_exact(self) -> RepairProposalDispatchResult:
        if self.receipt.proposal is None or self.receipt.observation is not None:
            raise ValueError("proposal dispatch requires a proposal success receipt")
        return self


class RepairFailedProposalDispatchResult(StrictModel):
    request: RepairRequestIdentity
    receipts: Annotated[
        tuple[RepairCallFailureReceipt, ...], Field(min_length=1, max_length=8)
    ]

    @model_validator(mode="after")
    def last_receipt_matches_request(self) -> RepairFailedProposalDispatchResult:
        if self.receipts[-1].provenance.request != self.request:
            raise ValueError("failed dispatch request differs from its final receipt")
        return self


type RepairProposalDispatchOutcome = (
    RepairProposalDispatchResult | RepairFailedProposalDispatchResult
)


def _call_provenance(
    request: RepairRequestIdentity, response: RepairProviderResponse
) -> RepairCallProvenance:
    return RepairCallProvenance(
        request=request,
        resolved_model=response.resolved_model,
        provider=response.provider,
        provider_response_id=response.provider_response_id,
        usage=response.usage,
        actual_cost_usd=response.actual_cost_usd,
        predicted_cost_usd=response.predicted_cost_usd,
        started_at=response.started_at,
        settled_at=response.settled_at,
    )


def _response_sha256(response: RepairProviderResponse) -> str:
    return hashlib.sha256(response.structured_output_text.encode("utf-8")).hexdigest()


def _write_billed_failure(
    run_root: str | Path,
    request: RepairRequestIdentity,
    response: RepairProviderResponse,
    *,
    failure_type: Literal["provider", "schema", "validation", "content"],
    message: str,
) -> RepairCallFailureReceipt:
    receipt = RepairCallFailureReceipt(
        request_sha256=request.request_sha256,
        response_sha256=_response_sha256(response),
        failure_type=failure_type,
        message=message[:2000],
        structured_output_text=response.structured_output_text,
        provenance=_call_provenance(request, response),
    )
    write_repair_failure_receipt(run_root, receipt)
    return receipt


def _receipt_binding(
    run_root: str | Path, receipt: RepairCallReceipt
) -> ReviewRerunPinnedArtifact:
    path = repair_call_path(
        run_root,
        receipt.request_sha256,
        failed=isinstance(receipt, RepairCallFailureReceipt),
    )
    return ReviewRerunPinnedArtifact(
        artifact=path.relative_to(Path(run_root).resolve()).as_posix(),
        sha256=sha256_file(path),
    )


def _dispatch_one_proposal(
    run_root: str | Path,
    *,
    request: RepairRequestIdentity,
    provider_request: RepairProviderRequest,
    adapter: RepairDispatchAdapter,
    parse: Callable[[str], Any],
    construct: Callable[
        [RepairRequestIdentity, RepairProviderResponse, Any], RepairProposal
    ],
    validate: Callable[[RepairProposal, RepairRequestIdentity], None],
) -> RepairProposalDispatchResult | RepairCallFailureReceipt:
    for binding in (*request.input_artifacts, *request.evidence_artifacts):
        _verify_binding(run_root, binding)
    settled = discover_settled_repair_receipt(run_root, request.request_sha256)
    if isinstance(settled, RepairCallFailureReceipt):
        return settled
    if isinstance(settled, RepairCallSuccessReceipt):
        proposal = read_repair_proposal(
            run_root, request.page_index, request.cycle_number, request.attempt_number
        )
        validate(proposal, request)
        return RepairProposalDispatchResult(
            request=request, receipt=settled, proposal=proposal, cache_hit=True
        )
    response = adapter.dispatch(provider_request)
    try:
        parsed = parse(response.structured_output_text)
    except (ValueError, ValidationError) as error:
        return _write_billed_failure(
            run_root,
            request,
            response,
            failure_type="schema",
            message=f"strict repair response schema rejected the billed response: {error}",
        )
    try:
        proposal = construct(request, response, parsed)
        validate(proposal, request)
    except (BookRepairError, ValueError, ValidationError) as error:
        return _write_billed_failure(
            run_root,
            request,
            response,
            failure_type="validation",
            message=f"deterministic repair validation rejected the billed response: {error}",
        )
    write_repair_proposal(run_root, proposal)
    proposal_path = repair_proposal_path(
        run_root, request.page_index, request.cycle_number, request.attempt_number
    )
    receipt = RepairCallSuccessReceipt(
        request_sha256=request.request_sha256,
        response_sha256=_response_sha256(response),
        proposal=ReviewRerunPinnedArtifact(
            artifact=proposal_path.relative_to(Path(run_root).resolve()).as_posix(),
            sha256=sha256_file(proposal_path),
        ),
        provenance=_call_provenance(request, response),
    )
    write_repair_success_receipt(run_root, receipt)
    return RepairProposalDispatchResult(
        request=request, receipt=receipt, proposal=proposal, cache_hit=False
    )


def _failure_allows_fallback(receipt: RepairCallFailureReceipt) -> bool:
    return receipt.failure_type in {"provider", "schema", "validation", "content"}


def dispatch_text_repair_proposal(
    run_root: str | Path,
    *,
    packet: RepairTextEvidencePacket,
    config: RepairConfig,
    run_request_sha256: str,
    cycle_number: int,
    attempt_number: int,
    zdr: bool,
    allow_unpriced_model: bool,
    adapter: RepairDispatchAdapter,
    validation_feedback: Sequence[str] = (),
    previous_cycle_input_sha256s: Sequence[str] = (),
) -> RepairProposalDispatchOutcome:
    if packet.finding.priority not in {"P0", "P1"}:
        raise BookRepairError("text repair accepts only current P0/P1 blockers")
    if packet.finding.category not in {
        category.value for category in TEXT_REPAIR_CATEGORIES
    }:
        raise BookRepairError("finding is not a text/translation/semantic blocker")
    roles: list[RepairModelRole] = ["repair_text"]
    if config.text_fallback_model is not None:
        roles.append("repair_text_fallback")
    last_failure: RepairCallFailureReceipt | None = None
    prior_failures: list[RepairCallFailureReceipt] = []
    for index, role in enumerate(roles):
        request = build_repair_request_identity(
            document_id=packet.document_id,
            run_request_sha256=run_request_sha256,
            config=config,
            page_index=packet.page_index,
            finding_id=packet.finding.finding_id,
            cycle_number=cycle_number,
            attempt_number=attempt_number,
            role=role,
            prompt_version=config.text_prompt_version,
            input_artifacts=packet.bindings,
            evidence_packet_sha256=packet.identity_sha256(),
            zdr=zdr,
            allow_unpriced_model=allow_unpriced_model,
            validation_feedback=validation_feedback,
        )
        if repair_cycle_input_sha256(request) in set(previous_cycle_input_sha256s):
            raise RepairDispatchError(
                "the same meaning/routing/evidence input already settled",
                failure_type="validation",
                fallback_allowed=False,
            )
        provider_request = RepairProviderRequest(
            identity=request,
            system_prompt=_text_system_prompt(config.text_prompt_version),
            evidence_payload=packet.model_dump(mode="json"),
            response_schema=RepairTextModelResponse.model_json_schema(),
        )
        try:
            outcome = _dispatch_one_proposal(
                run_root,
                request=request,
                provider_request=provider_request,
                adapter=adapter,
                parse=RepairTextModelResponse.model_validate_json,
                construct=lambda req, response, parsed: proposal_from_text_response(
                    req, response, packet, parsed
                ),
                validate=lambda proposal, req: validate_text_proposal(
                    run_root, proposal, req, packet
                ),
            )
        except RepairDispatchError as error:
            if index == 0 and len(roles) > 1 and error.fallback_allowed:
                continue
            raise
        if isinstance(outcome, RepairProposalDispatchResult):
            return outcome.model_copy(update={"prior_failures": tuple(prior_failures)})
        last_failure = outcome
        prior_failures.append(outcome)
        if index == 0 and len(roles) > 1 and _failure_allows_fallback(outcome):
            continue
        break
    assert last_failure is not None
    return RepairFailedProposalDispatchResult(
        request=last_failure.provenance.request,
        receipts=tuple(prior_failures),
    )


def dispatch_layout_repair_proposal(
    run_root: str | Path,
    *,
    packet: RepairLayoutEvidencePacket,
    config: RepairConfig,
    run_request_sha256: str,
    cycle_number: int,
    attempt_number: int,
    zdr: bool,
    allow_unpriced_model: bool,
    adapter: RepairDispatchAdapter,
    validation_feedback: Sequence[str] = (),
    previous_cycle_input_sha256s: Sequence[str] = (),
) -> RepairProposalDispatchOutcome:
    roles: list[RepairModelRole] = ["repair_text"]
    if config.text_fallback_model is not None:
        roles.append("repair_text_fallback")
    last_failure: RepairCallFailureReceipt | None = None
    prior_failures: list[RepairCallFailureReceipt] = []
    for index, role in enumerate(roles):
        request = build_repair_request_identity(
            document_id=packet.document_id,
            run_request_sha256=run_request_sha256,
            config=config,
            page_index=packet.page_index,
            finding_id=packet.finding.finding_id,
            cycle_number=cycle_number,
            attempt_number=attempt_number,
            role=role,
            prompt_version=config.layout_prompt_version,
            input_artifacts=packet.bindings,
            evidence_packet_sha256=packet.identity_sha256(),
            zdr=zdr,
            allow_unpriced_model=allow_unpriced_model,
            validation_feedback=validation_feedback,
        )
        if repair_cycle_input_sha256(request) in set(previous_cycle_input_sha256s):
            raise RepairDispatchError(
                "the same layout meaning/routing/evidence input already settled",
                failure_type="validation",
                fallback_allowed=False,
            )
        provider_request = RepairProviderRequest(
            identity=request,
            system_prompt=_layout_system_prompt(config.layout_prompt_version),
            evidence_payload=packet.model_dump(mode="json"),
            response_schema=RepairLayoutModelResponse.model_json_schema(),
        )
        try:
            outcome = _dispatch_one_proposal(
                run_root,
                request=request,
                provider_request=provider_request,
                adapter=adapter,
                parse=RepairLayoutModelResponse.model_validate_json,
                construct=lambda req, response, parsed: proposal_from_layout_response(
                    req, response, packet, parsed
                ),
                validate=lambda proposal, req: validate_layout_proposal(
                    run_root, proposal, req, packet
                ),
            )
        except RepairDispatchError as error:
            if index == 0 and len(roles) > 1 and error.fallback_allowed:
                continue
            raise
        if isinstance(outcome, RepairProposalDispatchResult):
            return outcome.model_copy(update={"prior_failures": tuple(prior_failures)})
        last_failure = outcome
        prior_failures.append(outcome)
        if index == 0 and len(roles) > 1 and _failure_allows_fallback(outcome):
            continue
        break
    assert last_failure is not None
    return RepairFailedProposalDispatchResult(
        request=last_failure.provenance.request,
        receipts=tuple(prior_failures),
    )


def _add_optional_count(
    current: int | None, value: int | None, *, first: bool
) -> int | None:
    if value is None or (not first and current is None):
        return None
    if first:
        return value
    assert current is not None
    return current + value


def account_repair_receipt(
    totals: RepairAccountingTotals, receipt: RepairCallReceipt
) -> RepairAccountingTotals:
    usage = receipt.provenance.usage
    first = totals.billed_calls == 0
    actual = receipt.provenance.actual_cost_usd
    if first:
        measured = actual
    elif totals.measured_cost_usd is None or actual is None:
        measured = None
    else:
        measured = totals.measured_cost_usd + actual
    return RepairAccountingTotals(
        successful_calls=totals.successful_calls
        + isinstance(receipt, RepairCallSuccessReceipt),
        billed_failed_calls=totals.billed_failed_calls
        + isinstance(receipt, RepairCallFailureReceipt),
        prompt_tokens=_add_optional_count(
            totals.prompt_tokens,
            None if usage is None else usage.prompt_tokens,
            first=first,
        ),
        completion_tokens=_add_optional_count(
            totals.completion_tokens,
            None if usage is None else usage.completion_tokens,
            first=first,
        ),
        reasoning_tokens=_add_optional_count(
            totals.reasoning_tokens,
            None if usage is None else usage.reasoning_tokens,
            first=first,
        ),
        total_tokens=_add_optional_count(
            totals.total_tokens,
            None if usage is None else usage.total_tokens,
            first=first,
        ),
        measured_cost_usd=measured,
        estimated_cost_usd=(
            totals.estimated_cost_usd + receipt.provenance.predicted_cost_usd
        ),
    )


class RepairVisionPreparation(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0, lt=MAX_BOOK_PAGES)]
    mode: Literal["crops", "full_page"]
    crop_manifest: ReviewRerunPinnedArtifact
    source_image: ReviewRerunPinnedArtifact
    ocr_artifact: ReviewRerunPinnedArtifact
    prior_crop_observation: ReviewRerunPinnedArtifact | None = None
    images: Annotated[
        tuple[RepairImageEvidence, ...], Field(min_length=1, max_length=64)
    ]
    candidate_identity_sha256: Sha256 | None = None
    full_page_gate: ReviewRerunPinnedArtifact | None = None
    full_page_unavailable_reason: NonEmptyString | None = None

    @model_validator(mode="after")
    def exact_vision_mode(self) -> RepairVisionPreparation:
        full_pages = [image for image in self.images if image.kind == "full_page"]
        if self.mode == "full_page":
            if (
                len(full_pages) != 1
                or len(self.images) != 1
                or self.candidate_identity_sha256 is None
                or self.full_page_gate is None
                or self.prior_crop_observation is None
                or self.full_page_unavailable_reason is not None
            ):
                raise ValueError(
                    "full-page repair carries one image and an exact passing gate"
                )
        elif full_pages:
            raise ValueError("crop repair preparation cannot carry a full page")
        elif (
            self.full_page_gate is not None
            or self.candidate_identity_sha256 is not None
        ):
            raise ValueError("crop fallback cannot claim a full-page gate")
        elif self.prior_crop_observation is not None:
            raise ValueError("crop preparation cannot claim a prior escalation result")
        return self

    @property
    def bindings(self) -> tuple[ReviewRerunPinnedArtifact, ...]:
        values = [
            self.source_image,
            self.ocr_artifact,
            self.crop_manifest,
            *(image.image for image in self.images),
        ]
        if self.full_page_gate is not None:
            values.append(self.full_page_gate)
        if self.prior_crop_observation is not None:
            values.append(self.prior_crop_observation)
        return tuple(values)

    def identity_sha256(self) -> str:
        return _content_sha256(self.model_dump(mode="json"))


def _relative_binding(root: Path, path: Path) -> ReviewRerunPinnedArtifact:
    resolved_root = root.resolve(strict=True)
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(resolved_root) or not resolved.is_file():
        raise BookRepairError("repair evidence is not a confined regular file")
    return ReviewRerunPinnedArtifact(
        artifact=resolved.relative_to(resolved_root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _pinned_repair_run_request(
    root: Path,
    *,
    session: RepairSession | None = None,
    config: RepairConfig | None = None,
) -> RunRequest:
    request = read_run_request(run_request_path(root))
    if session is not None and request.request_sha256() != session.run_request_sha256:
        raise BookRepairError("persisted run request differs from the repair session")
    repair = request.workflow.repair
    if repair is None or not repair.enabled:
        raise BookRepairError("persisted run request does not enable automatic repair")
    if config is not None and repair_config_sha256(repair) != repair_config_sha256(
        config
    ):
        raise BookRepairError(
            "repair configuration differs from the pinned run request"
        )
    if (
        session is not None
        and repair_config_sha256(repair) != session.repair_config_sha256
    ):
        raise BookRepairError("repair configuration differs from the repair session")
    return request


def _crop_preparation(
    root: Path,
    *,
    page_index: int,
    config: RepairConfig,
    ocr_path: Path,
    source_image: Path,
    region_ids: Sequence[str],
    output_dir: Path,
) -> tuple[
    VisionCropManifest, ReviewRerunPinnedArtifact, tuple[RepairImageEvidence, ...]
]:
    manifest = create_vision_crop_manifest(
        ocr_path,
        source_image,
        region_ids,
        output_dir,
        page_index=page_index,
    )
    manifest_binding = _relative_binding(root, output_dir / VISION_CROP_MANIFEST_NAME)
    images: list[RepairImageEvidence] = []
    for region in manifest.regions:
        for crop in (region.tight, region.context):
            path = output_dir / PurePosixPath(crop.relative_path)
            binding = _relative_binding(root, path)
            if (
                crop.output_width_px * crop.output_height_px > config.max_crop_pixels
                or crop.png_bytes > config.max_crop_bytes
                or path.stat().st_size != crop.png_bytes
            ):
                raise BookRepairError("prepared repair crop exceeds configured bounds")
            images.append(
                RepairImageEvidence(
                    kind="crop",
                    image=binding,
                    source_image_sha256=manifest.source_image_sha256,
                    width_px=crop.output_width_px,
                    height_px=crop.output_height_px,
                )
            )
    if len(images) > config.max_vision_crops_per_request:
        raise BookRepairError("prepared crop count exceeds the configured bound")
    return manifest, manifest_binding, tuple(images)


def prepare_repair_vision_evidence(
    run_root: str | Path,
    *,
    page_index: int,
    document_id: str,
    region_ids: Sequence[str],
    config: RepairConfig,
    candidate: VisionCandidate,
    role: Literal["repair_vision", "repair_vision_fallback"] = "repair_vision",
    gate: ReviewRerunPinnedArtifact | None = None,
    unresolved_crop_observation: ReviewRerunPinnedArtifact | None = None,
) -> RepairVisionPreparation:
    """Prepare crops first; a pinned unresolved crop result alone permits full page."""
    root = Path(run_root).expanduser().resolve(strict=True)
    pinned_request = _pinned_repair_run_request(root, config=config)
    if pinned_request.document_id != document_id:
        raise BookRepairError("vision repair belongs to another document")
    privacy = pinned_request.privacy
    zdr = pinned_request.workflow.zdr
    if not privacy.allows_crops:
        raise BookRepairError("vision upload scope is none; repair vision is blocked")
    paths = book_page_paths(root, page_index)
    source_image = paths.source_image()
    if source_image is None:
        raise BookRepairError("repair vision source image is unavailable")
    preparation_id = hashlib.sha256(
        _json_bytes(
            {
                "document_id": document_id,
                "page_index": page_index,
                "regions": tuple(region_ids),
                "source_image_sha256": sha256_file(source_image),
                "repair_config_sha256": repair_config_sha256(config),
            }
        )
    ).hexdigest()
    output_dir = _repair_child(
        root, "vision", "prepared", f"p{page_index + 1:04d}.{preparation_id}"
    )
    _, manifest_binding, crop_images = _crop_preparation(
        root,
        page_index=page_index,
        config=config,
        ocr_path=paths.ocr_json,
        source_image=source_image,
        region_ids=region_ids,
        output_dir=output_dir,
    )
    source_binding = _relative_binding(root, source_image)
    ocr_binding = _relative_binding(root, paths.ocr_json)
    prior_observation: RepairVisionObservation | None = None
    if unresolved_crop_observation is not None:
        _verify_binding(root, unresolved_crop_observation)
        prior_observation = RepairVisionObservation.model_validate_json(
            _bounded_json(
                _confined_artifact_path(root, unresolved_crop_observation.artifact)
            )
        )
        expected_crop_inputs = tuple(image.image for image in crop_images)
        if (
            prior_observation.document_id != document_id
            or prior_observation.page_index != page_index
            or prior_observation.outcome != "unresolved"
            or prior_observation.full_page_gate is not None
            or set(prior_observation.inputs) != set(expected_crop_inputs)
            or len(prior_observation.inputs) != len(expected_crop_inputs)
        ):
            raise BookRepairError(
                "full-page escalation lacks a matching unresolved crop observation"
            )
    fallback_reason: str | None = None
    if unresolved_crop_observation is None:
        fallback_reason = None
    elif config.vision_input_mode != "adaptive":
        fallback_reason = "repair vision input mode is crop-only"
    elif not privacy.allows_full_pages:
        fallback_reason = "document privacy scope permits crops only"
    elif gate is None:
        fallback_reason = "no exact full-page gate was supplied"
    elif candidate.model != config.model_for_role(role):
        fallback_reason = (
            "gate candidate model differs from configured repair vision route"
        )
    elif (
        candidate.input_usd_per_million_tokens
        != resolve_model_price_policy(
            candidate.model,
            allow_unpriced_model=config.price_policy_for_role(role) is not None,
            price_policy=config.price_policy_for_role(role),
        ).input_usd_per_million_tokens
        or candidate.output_usd_per_million_tokens
        != resolve_model_price_policy(
            candidate.model,
            allow_unpriced_model=config.price_policy_for_role(role) is not None,
            price_policy=config.price_policy_for_role(role),
        ).output_usd_per_million_tokens
    ):
        fallback_reason = "gate candidate pricing differs from repair vision pricing"
    else:
        try:
            _verify_binding(root, gate)
            policy = PageVisionPreparationPolicy(
                max_pixels=config.max_page_image_pixels,
                max_png_bytes=config.max_page_image_bytes,
            )
            identity = page_vision_candidate_identity(
                candidate,
                preparation_policy=policy,
                zdr=zdr,
                max_output_tokens=config.vision_max_output_tokens,
                prompt_version=config.vision_prompt_version,
            )
            decision = read_vision_page_gate_decision(
                _confined_artifact_path(root, gate.artifact)
            )
            matched = next(
                (
                    result
                    for result in decision.results
                    if result.candidate == identity and result.repair_evidence == "pass"
                ),
                None,
            )
            if matched is None:
                fallback_reason = (
                    "exact model/provider/prompt/preparation/privacy/pricing gate "
                    "did not pass repair evidence"
                )
            else:
                page_dir = output_dir / "full-page"
                prepared = prepare_full_page_image(
                    source_image,
                    page_dir,
                    document_id=document_id,
                    page_index=page_index,
                    policy=policy,
                    image_relative_path="input.png",
                )
                if isinstance(prepared, FullPageImageUnavailable):
                    fallback_reason = prepared.reason
                else:
                    image_path = page_dir / PurePosixPath(prepared.relative_path)
                    if (
                        prepared.image_bytes > config.max_page_image_bytes
                        or prepared.transmitted_width_px
                        * prepared.transmitted_height_px
                        > config.max_page_image_pixels
                    ):
                        raise BookRepairError(
                            "prepared full page exceeds configured repair bounds"
                        )
                    return RepairVisionPreparation(
                        document_id=document_id,
                        page_index=page_index,
                        mode="full_page",
                        crop_manifest=manifest_binding,
                        source_image=source_binding,
                        ocr_artifact=ocr_binding,
                        prior_crop_observation=unresolved_crop_observation,
                        images=(
                            RepairImageEvidence(
                                kind="full_page",
                                image=_relative_binding(root, image_path),
                                source_image_sha256=prepared.source_image_sha256,
                                width_px=prepared.transmitted_width_px,
                                height_px=prepared.transmitted_height_px,
                            ),
                        ),
                        candidate_identity_sha256=identity.identity_sha256,
                        full_page_gate=gate,
                    )
        except (BookRepairError, OSError, ValueError, ValidationError) as error:
            fallback_reason = f"full-page gate is unavailable or stale: {error}"
    return RepairVisionPreparation(
        document_id=document_id,
        page_index=page_index,
        mode="crops",
        crop_manifest=manifest_binding,
        source_image=source_binding,
        ocr_artifact=ocr_binding,
        images=crop_images,
        full_page_unavailable_reason=fallback_reason,
    )


def build_text_repair_packet(
    run_root: str | Path,
    *,
    finding: RepairFinding,
    page_index: int,
    glossary: ReviewRerunPinnedArtifact,
    crops: Sequence[RepairCropEvidence] = (),
    neighbors: Sequence[RepairNeighborEvidence] = (),
    page_context: Sequence[str] = (),
    full_page_gate: ReviewRerunPinnedArtifact | None = None,
) -> RepairTextEvidencePacket:
    root = Path(run_root).expanduser().resolve(strict=True)
    paths = book_page_paths(root, page_index)
    current_path = (
        paths.reviewed_translation_json
        if paths.reviewed_translation_json.is_file()
        else paths.translation_json
    )
    ocr_binding = _relative_binding(root, paths.ocr_json)
    translation_binding = _relative_binding(root, current_path)
    _verify_binding(root, glossary)
    ocr = read_ocr_page(paths.ocr_json)
    translation = read_translation_artifact(current_path)
    glossary_value = _artifact_model(root, glossary, GlossaryArtifact)
    if (
        ocr.document_id != translation.document_id
        or ocr.document_id != glossary_value.document_id
        or ocr.page_index != page_index
        or translation.page_index != page_index
        or ocr.source_image_sha256 != translation.source_image_sha256
    ):
        raise BookRepairError(
            "text repair artifacts do not share current page identity"
        )
    ocr_by_id = {region.region_id: region for region in ocr.regions}
    result_by_id = {result.region_id: result for result in translation.result.results}
    crop_by_id = {crop.region_id: crop for crop in crops}
    if len(crop_by_id) != len(crops):
        raise BookRepairError("repair text crops must be unique per region")
    regions: list[RepairTextRegionEvidence] = []
    for region_id in finding.region_ids:
        source = ocr_by_id.get(region_id)
        result = result_by_id.get(region_id)
        if source is None or result is None:
            raise BookRepairError(
                "repair finding region is absent from current artifacts"
            )
        if source.text != result.source_text:
            raise BookRepairError("current translation source text differs from OCR")
        applicable = glossary_value.applicable_entries(
            page_index=page_index,
            region_id=region_id,
            source_text=source.text,
        )
        regions.append(
            RepairTextRegionEvidence(
                region_id=region_id,
                source_text=source.text,
                current_english=result.english,
                preserve_tokens=tuple(result.preserve_tokens),
                glossary_terms=tuple(applicable),
                geometry=SourcePolygon.from_region(source),
                ocr_confidence=source.confidence,
                crop=crop_by_id.get(region_id),
            )
        )
    return RepairTextEvidencePacket(
        document_id=ocr.document_id,
        page_index=page_index,
        full_page_gate=full_page_gate,
        finding=finding,
        ocr_artifact=ocr_binding,
        translation_artifact=translation_binding,
        glossary_artifact=glossary,
        translation_source_request_sha256=translation.request_sha256,
        regions=tuple(regions),
        neighbors=tuple(neighbors),
        page_context=tuple(page_context),
        queue_evidence=finding.evidence,
    )


def bisect_text_repair_packet(
    packet: RepairTextEvidencePacket,
) -> tuple[RepairTextEvidencePacket, RepairTextEvidencePacket]:
    """Bisect only a multi-region evidence set; every child keeps exact evidence."""

    if len(packet.regions) < 2:
        raise BookRepairError("a one-region repair packet cannot be bisected")
    midpoint = len(packet.regions) // 2
    groups = (packet.regions[:midpoint], packet.regions[midpoint:])
    children: list[RepairTextEvidencePacket] = []
    for regions in groups:
        finding = packet.finding.model_copy(
            update={"region_ids": tuple(region.region_id for region in regions)}
        )
        children.append(
            packet.model_copy(update={"finding": finding, "regions": tuple(regions)})
        )
    return children[0], children[1]


def _repair_reviewer(
    proposal: RepairProposal, session: ReviewRerunPinnedArtifact
) -> str:
    return (
        f"repair:{proposal.model.resolved_model}@{proposal.model.prompt_version}"
        f"#{session.sha256[:12]}"
    )


def write_translation_revision_artifact(
    run_root: str | Path,
    *,
    proposal: RepairProposal,
    session: ReviewRerunPinnedArtifact,
) -> ReviewRerunPinnedArtifact:
    """Serialize the existing complete revision schema; applying remains rerun work."""

    entry = proposal.translation_revision or proposal.false_positive
    if entry is None:
        raise BookRepairError("proposal has no canonical translation revision")
    root = Path(run_root).expanduser().resolve(strict=True)
    _verify_binding(root, session)
    receipt = discover_settled_repair_receipt(root, proposal.repair_request_sha256)
    if not isinstance(receipt, RepairCallSuccessReceipt):
        raise BookRepairError("only a settled validated proposal may write a revision")
    proposal_binding = receipt.proposal
    if proposal_binding is None:
        raise BookRepairError(
            "settled repair proposal receipt has no proposal artifact"
        )
    paths = book_page_paths(root, proposal.page_index)
    with run_mutation_lock(root, operation="book-repair-revision"):
        _verify_binding(root, proposal_binding)
        for binding in (
            *receipt.provenance.request.input_artifacts,
            *receipt.provenance.request.evidence_artifacts,
        ):
            _verify_binding(root, binding)
        source = read_translation_artifact(paths.translation_json)
        if (
            source.document_id != proposal.document_id
            or source.page_index != proposal.page_index
            or entry.region_id not in source.source_region_ids
        ):
            raise BookRepairError("translation revision source identity is stale")
        prior_by_region: dict[str, TranslationRevisionEntry] = {}
        if paths.revision_json.is_file():
            prior = TranslationRevisionFile.model_validate_json(
                _bounded_json(paths.revision_json)
            )
            if prior.source_request_sha256 != source.request_sha256:
                raise BookRepairError(
                    "existing translation revisions bind another source request"
                )
            prior_by_region = {
                revision.region_id: revision for revision in prior.revisions
            }
        prior_by_region[entry.region_id] = entry
        revisions = [
            prior_by_region[region_id]
            for region_id in source.source_region_ids
            if region_id in prior_by_region
        ]
        revision = TranslationRevisionFile(
            source_request_sha256=source.request_sha256,
            reviewer_model=_repair_reviewer(proposal, session),
            reviewer_provider=proposal.model.provider,
            accepted_region_ids=[
                region_id
                for region_id in source.source_region_ids
                if region_id not in prior_by_region
            ],
            revisions=revisions,
        )
        atomic_write_json(paths.revision_json, revision)
    return _relative_binding(root, paths.revision_json)


def write_layout_decision_artifact(
    run_root: str | Path,
    *,
    proposal: RepairProposal,
    session: ReviewRerunPinnedArtifact,
    page_count: int,
    reviewed_at: datetime,
) -> ReviewRerunPinnedArtifact:
    """Merge one validated layout intent into the canonical decision schema."""

    revision = proposal.layout_revision
    if revision is None:
        raise BookRepairError("proposal has no canonical layout revision")
    root = Path(run_root).expanduser().resolve(strict=True)
    _verify_binding(root, session)
    receipt = discover_settled_repair_receipt(root, proposal.repair_request_sha256)
    if not isinstance(receipt, RepairCallSuccessReceipt):
        raise BookRepairError("only a settled validated proposal may write a decision")
    proposal_binding = receipt.proposal
    if proposal_binding is None:
        raise BookRepairError(
            "settled repair proposal receipt has no proposal artifact"
        )
    destination = root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)
    with run_mutation_lock(root, operation="book-repair-layout-decision"):
        _verify_binding(root, proposal_binding)
        for binding in (
            *receipt.provenance.request.input_artifacts,
            *receipt.provenance.request.evidence_artifacts,
        ):
            _verify_binding(root, binding)
        existing = (
            read_book_decision_file(destination) if destination.is_file() else None
        )
        if existing is not None and existing.document_id != proposal.document_id:
            raise BookRepairError("book decision belongs to another document")
        prior = () if existing is None else existing.layout_revisions
        same = next(
            (
                value
                for value in prior
                if (value.page_index, value.region_id)
                == (revision.page_index, revision.region_id)
            ),
            None,
        )
        if same == revision:
            raise BookRepairError("layout decision is a no-op")
        merged = tuple(
            sorted(
                (
                    value
                    for value in prior
                    if (value.page_index, value.region_id)
                    != (revision.page_index, revision.region_id)
                ),
                key=lambda value: (value.page_index, value.region_id),
            )
        ) + (revision,)
        merged = tuple(
            sorted(merged, key=lambda value: (value.page_index, value.region_id))
        )
        decision = BookDecisionFile(
            document_id=proposal.document_id,
            reviewer=_repair_reviewer(proposal, session),
            reviewed_at=_aware(reviewed_at, "repair layout decision time"),
            page_indexes=(
                tuple(range(page_count)) if existing is None else existing.page_indexes
            ),
            layout_revisions=merged,
            residue_waivers=(() if existing is None else existing.residue_waivers),
            notes=None if existing is None else existing.notes,
        )
        atomic_write_json(destination, decision)
    return _relative_binding(root, destination)


class RepairRerunExecution(StrictModel):
    actions: Annotated[tuple[ReviewRerunAction, ...], Field(min_length=2, max_length=4)]
    record: ReviewRerunRecord
    record_artifact: ReviewRerunPinnedArtifact
    queue_artifact: ReviewRerunPinnedArtifact
    audit_artifact: ReviewRerunArtifact
    changed_artifacts: tuple[NonEmptyString, ...] = ()


def run_repair_rerun(
    run_root: str | Path,
    *,
    page_index: int,
    actions: Sequence[ReviewRerunAction],
    session: ReviewRerunPinnedArtifact,
    proposal: ReviewRerunPinnedArtifact,
    reviewer: str,
    reason: str,
    requested_at: datetime,
    rerun: Callable[..., Mapping[str, object]] = run_page_rerun,
    rerun_kwargs: Mapping[str, object] | None = None,
) -> RepairRerunExecution:
    root = Path(run_root).expanduser().resolve(strict=True)
    _verify_binding(root, session)
    _verify_binding(root, proposal)
    requested = tuple(actions)
    expected_inputs = page_rerun_inputs(
        root, page_index, requested, initiator="repair_session"
    )
    queue_path = review_queue_path(root)
    ledger_path = root / LEDGER_ARTIFACT_NAME
    if ReviewRerunAction.REVIEW in requested:
        review_config_path = root / PurePosixPath(TEXT_REVIEW_CONFIG_RELATIVE_PATH)
        review_config = TextReviewConfig.model_validate_json(
            _bounded_json(review_config_path)
        )
        proposal_value = RepairProposal.model_validate_json(
            _bounded_json(_confined_artifact_path(root, proposal.artifact))
        )
        if review_config.review_model in {
            proposal_value.model.requested_model,
            proposal_value.model.resolved_model,
        }:
            raise BookRepairError(
                "a repair model cannot independently review its own correction"
            )
    request = {
        "schema_version": 2,
        "initiator": "repair_session",
        "repair_session": session.model_dump(mode="json"),
        "proposal": proposal.model_dump(mode="json"),
        "page_index": page_index,
        "reviewer": reviewer,
        "reason": reason,
        "requested_at": _aware(requested_at, "repair rerun request time").isoformat(),
        "actions": [action.value for action in requested],
        "expected_queue_sha256": sha256_file(queue_path),
        "expected_ledger_sha256": sha256_file(ledger_path),
        "expected_inputs": [value.model_dump(mode="json") for value in expected_inputs],
    }
    projection = rerun(
        root,
        page_index,
        request,
        **dict(rerun_kwargs or {}),
    )
    record_payload = projection.get("record")
    path_value = projection.get("path")
    digest_value = projection.get("record_sha256")
    if (
        not isinstance(record_payload, Mapping)
        or not isinstance(path_value, str)
        or not isinstance(digest_value, str)
    ):
        raise BookRepairError("repair rerun returned no strict record projection")
    record = ReviewRerunRecord.model_validate(record_payload)
    record_binding = ReviewRerunPinnedArtifact(artifact=path_value, sha256=digest_value)
    _verify_binding(root, record_binding)
    if (
        record.initiator != "repair_session"
        or record.page_index != page_index
        or record.requested_actions != requested
        or record.repair_session != session
        or record.proposal != proposal
    ):
        raise BookRepairError("repair rerun provenance or action sequence is stale")
    changed = tuple(
        sorted(
            {
                after.artifact
                for action in record.actions
                for before, after in zip(action.before, action.after, strict=True)
                if before.sha256 != after.sha256 and after.sha256 is not None
            }
        )
    )
    queue_binding = _relative_binding(root, queue_path)
    proof_path = book_page_paths(root, page_index).proof_artifact_json
    audit = ReviewRerunArtifact(
        artifact=proof_path.relative_to(root).as_posix(),
        sha256=sha256_file(proof_path) if proof_path.is_file() else None,
    )
    return RepairRerunExecution(
        actions=requested,
        record=record,
        record_artifact=record_binding,
        queue_artifact=queue_binding,
        audit_artifact=audit,
        changed_artifacts=changed,
    )


def _proposal_piece(proposal: RepairProposal) -> RepairProposalPiece | None:
    if proposal.translation_revision is not None:
        return "translation_revision"
    if proposal.layout_revision is not None:
        return "layout_revision"
    if proposal.false_positive is not None:
        return "false_positive"
    return None


def _read_decision_binding(
    run_root: Path, binding: ReviewRerunPinnedArtifact
) -> RepairProposalDecision:
    _verify_binding(run_root, binding)
    decision = RepairProposalDecision.model_validate_json(
        _bounded_json(_confined_artifact_path(run_root, binding.artifact))
    )
    if PurePosixPath(binding.artifact).stem != decision.decision_sha256:
        raise BookRepairError("repair proposal decision path/content identity is stale")
    return decision


def read_latest_repair_proposal_decision(
    run_root: str | Path, proposal_sha256: str
) -> RepairProposalDecision | None:
    """Read the latest strict pointer for one exact immutable proposal."""

    root = Path(run_root).expanduser().resolve(strict=True)
    pointer_path = repair_proposal_decision_pointer_path(root, proposal_sha256)
    if not pointer_path.is_file():
        return None
    pointer = RepairProposalDecisionPointer.model_validate_json(
        _bounded_json(pointer_path)
    )
    if pointer.proposal.sha256 != proposal_sha256:
        raise BookRepairError("repair decision pointer belongs to another proposal")
    _verify_binding(root, pointer.proposal)
    return _read_decision_binding(root, pointer.decision)


def _validate_interactive_proposal(
    root: Path, request: RepairProposalDecisionRequest
) -> tuple[
    RepairProposal,
    RepairSession,
    RepairCallSuccessReceipt,
    RepairProposalPiece | None,
]:
    _verify_binding(root, request.session)
    _verify_binding(root, request.proposal)
    session = RepairSession.model_validate_json(
        _bounded_json(_confined_artifact_path(root, request.session.artifact))
    )
    proposal = RepairProposal.model_validate_json(
        _bounded_json(_confined_artifact_path(root, request.proposal.artifact))
    )
    current_request = read_run_request(run_request_path(root))
    current_config = current_request.workflow.repair
    if (
        current_request.request_sha256() != session.run_request_sha256
        or current_request.document_id != session.document_id
        or current_config is None
        or not current_config.enabled
        or repair_config_sha256(current_config) != session.repair_config_sha256
    ):
        raise BookRepairError(
            "repair session/proposal is superseded by the current persisted run request"
        )
    canonical_proposal = repair_proposal_path(
        root,
        proposal.page_index,
        proposal.cycle_number,
        proposal.attempt_number,
    )
    if canonical_proposal.relative_to(root).as_posix() != request.proposal.artifact:
        raise BookRepairError("repair proposal is not at its canonical path")
    canonical_session = repair_session_path(root)
    if canonical_session.relative_to(root).as_posix() != request.session.artifact:
        raise BookRepairError("repair session is not at its canonical path")
    if (
        proposal.status != "proposed"
        or session.document_id != proposal.document_id
        or session.run_request_sha256 != proposal.run_request_sha256
    ):
        raise BookRepairError("repair proposal is not current for this session")
    receipt = discover_settled_repair_receipt(root, proposal.repair_request_sha256)
    if not isinstance(receipt, RepairCallSuccessReceipt):
        raise BookRepairError("repair proposal has no settled success receipt")
    if receipt.proposal != request.proposal:
        raise BookRepairError("repair receipt does not bind the selected proposal")
    identity = receipt.provenance.request
    if (
        identity.document_id != proposal.document_id
        or identity.run_request_sha256 != proposal.run_request_sha256
        or identity.request_sha256 != proposal.repair_request_sha256
        or identity.page_index != proposal.page_index
        or identity.cycle_number != proposal.cycle_number
        or identity.attempt_number != proposal.attempt_number
        or tuple(identity.input_artifacts) != tuple(proposal.input_artifacts)
        or tuple(identity.evidence_artifacts) != tuple(proposal.evidence_artifacts)
    ):
        raise BookRepairError("repair request/proposal identity is stale")
    for binding in (
        *identity.input_artifacts,
        *identity.evidence_artifacts,
        *proposal.input_artifacts,
        *proposal.evidence_artifacts,
    ):
        _verify_binding(root, binding)
    piece = _proposal_piece(proposal)
    if request.disposition == "approve":
        if piece is None:
            raise BookRepairError(
                "vision-review and escalation proposals have no canonical edit to approve"
            )
        if (
            request.approval_scope == "independent_piece"
            and request.approved_piece != piece
        ):
            raise BookRepairError(
                "independent-piece approval does not match the strict proposal union"
            )
    return proposal, session, receipt, piece


def _persist_proposal_decision(
    root: Path,
    request: RepairProposalDecisionRequest,
    proposal: RepairProposal,
    *,
    rerun: ReviewRerunPinnedArtifact | None,
) -> RepairProposalDecision:
    payload: dict[str, object] = {
        "schema_version": 1,
        "artifact_schema_version": REPAIR_DECISION_SCHEMA_VERSION,
        "document_id": proposal.document_id,
        "run_request_sha256": proposal.run_request_sha256,
        "proposal": request.proposal,
        "session": request.session,
        "repair_request_sha256": proposal.repair_request_sha256,
        "page_index": proposal.page_index,
        "cycle_number": proposal.cycle_number,
        "attempt_number": proposal.attempt_number,
        "finding_id": proposal.finding_id,
        "disposition": request.disposition,
        "approval_scope": request.approval_scope,
        "approved_piece": request.approved_piece,
        "reviewer": request.reviewer,
        "feedback": request.feedback,
        "requested_at": request.requested_at,
        "rerun": rerun,
    }
    normalized = RepairProposalDecision.model_validate(
        {**payload, "decision_sha256": "0" * 64}
    ).model_dump(mode="json", exclude={"decision_sha256"})
    decision = RepairProposalDecision(
        **normalized, decision_sha256=_content_sha256(normalized)
    )
    destination = repair_proposal_decision_path(
        root, request.proposal.sha256, decision.decision_sha256
    )
    atomic_write_json(destination, decision)
    binding = _relative_binding(root, destination)
    if destination.stem != decision.decision_sha256:
        raise BookRepairError("repair decision content identity changed before write")
    atomic_write_json(
        repair_proposal_decision_pointer_path(root, request.proposal.sha256),
        RepairProposalDecisionPointer(
            proposal=request.proposal,
            decision=binding,
        ),
    )
    return decision


def decide_repair_proposal(
    run_root: str | Path,
    request: RepairProposalDecisionRequest | Mapping[str, object],
) -> tuple[RepairProposalDecision, RepairRerunExecution | None]:
    """Revalidate and decide one proposal; approval alone may mutate canonical state."""

    root = Path(run_root).expanduser().resolve(strict=True)
    command = (
        request
        if isinstance(request, RepairProposalDecisionRequest)
        else RepairProposalDecisionRequest.model_validate(request)
    )
    proposal, _session, _, piece = _validate_interactive_proposal(root, command)
    latest = read_latest_repair_proposal_decision(root, command.proposal.sha256)
    if latest is not None and latest.disposition == "approve":
        if (
            command.disposition == "approve"
            and latest.reviewer == command.reviewer
            and latest.feedback == command.feedback
            and latest.approval_scope == command.approval_scope
            and latest.approved_piece == command.approved_piece
        ):
            return latest, None
        raise BookRepairError("the selected proposal already has an approved decision")
    if command.disposition != "approve":
        with run_mutation_lock(root, operation="repair-proposal-decision"):
            _validate_interactive_proposal(root, command)
            return (
                _persist_proposal_decision(root, command, proposal, rerun=None),
                None,
            )
    if piece in {"translation_revision", "false_positive"}:
        write_translation_revision_artifact(
            root,
            proposal=proposal,
            session=command.session,
        )
        actions = (
            ReviewRerunAction.APPLY_REVISION,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        )
    elif piece == "layout_revision":
        write_layout_decision_artifact(
            root,
            proposal=proposal,
            session=command.session,
            page_count=read_run_request(run_request_path(root)).page_count,
            reviewed_at=command.requested_at,
        )
        actions = (
            ReviewRerunAction.APPLY_BOOK_DECISION,
            ReviewRerunAction.PROOF,
        )
    else:
        raise BookRepairError("the proposal has no independently valid canonical piece")
    execution = run_repair_rerun(
        root,
        page_index=proposal.page_index,
        actions=actions,
        session=command.session,
        proposal=command.proposal,
        reviewer=command.reviewer,
        reason=command.feedback,
        requested_at=command.requested_at,
    )
    with run_mutation_lock(root, operation="repair-proposal-approval"):
        _verify_binding(root, execution.record_artifact)
        decision = _persist_proposal_decision(
            root,
            command,
            proposal,
            rerun=execution.record_artifact,
        )
    return decision, execution


class RepairVisionRerunResult(StrictModel):
    execution: RepairRerunExecution
    observation: RepairVisionObservation
    observation_artifact: ReviewRerunPinnedArtifact
    receipt: RepairCallSuccessReceipt
    convergence: RepairConvergenceDecision
    page: RepairPageRecord
    page_artifact: ReviewRerunPinnedArtifact
    session: RepairSession
    session_artifact: ReviewRerunPinnedArtifact


def execute_prepared_vision_rerun(
    run_root: str | Path,
    *,
    request: RepairRequestIdentity,
    preparation: RepairVisionPreparation,
    candidate: VisionCandidate,
    session: ReviewRerunPinnedArtifact,
    proposal: ReviewRerunPinnedArtifact,
    correct_vision: Callable[..., object],
    requested_at: datetime,
    reviewer: str,
    reason: str,
    review_packet: Callable[..., object] | None = None,
    render_proof: Callable[..., object] | None = None,
    clock: Callable[[], datetime] = _utc_now,
) -> RepairVisionRerunResult:
    """Run fresh vision -> independent semantic review -> proof, never OCR apply."""

    root = Path(run_root).expanduser().resolve(strict=True)
    if request.role not in {"repair_vision", "repair_vision_fallback"}:
        raise BookRepairError("vision rerun requires a repair-vision request identity")
    _verify_binding(root, session)
    session_value = read_repair_session(root)
    pinned_request = _pinned_repair_run_request(root, session=session_value)
    repair = pinned_request.workflow.repair
    assert repair is not None
    if (
        request.document_id != preparation.document_id
        or request.page_index != preparation.page_index
        or request.requested_model != candidate.model
        or request.run_request_sha256 != session_value.run_request_sha256
        or request.repair_config_sha256 != session_value.repair_config_sha256
        or request.zdr != pinned_request.workflow.zdr
        or repair_config_sha256(repair) != request.repair_config_sha256
        or request.evidence_packet_sha256 != preparation.identity_sha256()
    ):
        raise BookRepairError(
            "prepared vision evidence differs from its pinned request"
        )
    for binding in preparation.bindings:
        _verify_binding(root, binding)
    declared = tuple(
        sorted(
            (binding.artifact, binding.sha256)
            for binding in (*request.input_artifacts, *request.evidence_artifacts)
        )
    )
    prepared = tuple(
        sorted((binding.artifact, binding.sha256) for binding in preparation.bindings)
    )
    if declared != prepared:
        raise BookRepairError("vision request does not bind the exact preparation")
    _verify_binding(root, proposal)
    proposal_value = RepairProposal.model_validate_json(
        _bounded_json(_confined_artifact_path(root, proposal.artifact))
    )
    if (
        proposal_value.document_id != request.document_id
        or proposal_value.run_request_sha256 != request.run_request_sha256
        or proposal_value.page_index != request.page_index
        or proposal_value.finding_id != request.finding_id
    ):
        raise BookRepairError("vision requesting proposal identity is stale")
    page_record = read_repair_page(root, request.page_index)
    exhausted = (
        _attempt_count(page_record, request.finding_id)
        >= repair.max_attempts_per_finding
    )
    if proposal_value.request_vision_review is None and not exhausted:
        raise BookRepairError(
            "vision escalation requires exhausted text attempts or explicit proposal"
        )
    settled = discover_settled_repair_receipt(root, request.request_sha256)
    if settled is not None:
        raise BookRepairError("repair vision request is already settled")
    if preparation.mode == "full_page" and preparation.full_page_gate is None:
        raise BookRepairError("full-page vision lacks an exact current gate")
    expected_inputs = tuple(image.image for image in preparation.images)
    ocr_binding = preparation.ocr_artifact
    captured: list[RepairVisionAdapterExecution] = []
    success_receipts: list[RepairCallSuccessReceipt] = []
    billed_failures: list[RepairVisionBilledFailure] = []

    def settle_failure(error: RepairVisionBilledFailure) -> None:
        _write_billed_failure(
            root,
            request,
            error.response,
            failure_type=error.failure_type,
            message=str(error),
        )
        billed_failures.append(error)

    def execute_vision(*args: object, **kwargs: object) -> object:
        try:
            result = correct_vision(*args, **kwargs)
        except RepairVisionBilledFailure as error:
            settle_failure(error)
            raise
        if not isinstance(result, RepairVisionAdapterExecution):
            raise BookRepairError(
                "repair vision adapter must return billed call provenance"
            )
        try:
            if result.status.value != "complete":
                raise BookRepairError(
                    result.detail or "repair vision provider did not complete"
                )
            if (
                result.call.resolved_model != candidate.model
                or result.call.provider != candidate.provider
            ):
                raise BookRepairError(
                    "repair vision call route differs from the exact candidate"
                )
            observed_input_keys = tuple(
                sorted(
                    (observation.input.artifact, observation.input.sha256)
                    for observation in result.observations
                )
            )
            expected_input_keys = tuple(
                sorted((item.artifact, item.sha256) for item in expected_inputs)
            )
            if observed_input_keys != expected_input_keys:
                raise BookRepairError(
                    "vision observation inputs differ from prepared evidence"
                )
            expected_kind = "full_page" if preparation.mode == "full_page" else "crop"
            if any(
                observation.kind != expected_kind for observation in result.observations
            ):
                raise BookRepairError(
                    "vision observation kind differs from prepared evidence"
                )
            output = result.observations[0].output
            if result.output_artifact != output or any(
                observation.output != output for observation in result.observations[1:]
            ):
                raise BookRepairError(
                    "one repair vision request must produce one observation artifact"
                )
            _verify_binding(root, output)
        except BookRepairError as error:
            billed_error = RepairVisionBilledFailure(
                result.call,
                failure_type=(
                    "content" if result.status.value != "complete" else "validation"
                ),
                message=str(error),
            )
            settle_failure(billed_error)
            raise billed_error from error
        receipt = RepairCallSuccessReceipt(
            request_sha256=request.request_sha256,
            response_sha256=_response_sha256(result.call),
            observation=result.output_artifact,
            provenance=_call_provenance(request, result.call),
        )
        write_repair_success_receipt(root, receipt)
        success_receipts.append(receipt)
        captured.append(result)
        return result

    kwargs: dict[str, object] = {
        "correct_vision": execute_vision,
        "clock": clock,
    }
    if review_packet is not None:
        kwargs["review_packet"] = review_packet
    if render_proof is not None:
        kwargs["render_proof"] = render_proof
    execution = run_repair_rerun(
        root,
        page_index=request.page_index,
        actions=(
            ReviewRerunAction.VISION_CORRECT,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        ),
        session=session,
        proposal=proposal,
        reviewer=reviewer,
        reason=reason,
        requested_at=requested_at,
        rerun_kwargs=kwargs,
    )
    if billed_failures:
        failure = billed_failures[-1]
        failure_receipt = _write_billed_failure(
            root,
            request,
            failure.response,
            failure_type=failure.failure_type,
            message=str(failure),
        )
        failed_dispatch = RepairFailedProposalDispatchResult(
            request=request, receipts=(failure_receipt,)
        )
        convergence = _failed_dispatch_convergence(
            page=page_record,
            session=session_value,
            request=request,
            config=repair,
        )
        persist_failed_repair_attempt(
            root,
            page=page_record,
            session=session_value,
            dispatch=failed_dispatch,
            convergence=convergence,
            now=clock(),
        )
        raise RepairDispatchError(
            "repair vision billed response failed strict validation",
            failure_type=failure.failure_type,
            fallback_allowed=False,
        )
    if len(captured) != 1 or len(success_receipts) != 1:
        raise BookRepairError("repair vision produced no unique billed call evidence")
    call = captured[0].call
    if call.resolved_model != candidate.model or call.provider != candidate.provider:
        raise BookRepairError(
            "repair vision call route differs from the exact candidate"
        )
    _verify_binding(root, ocr_binding)
    if not execution.record.actions:
        raise BookRepairError("vision rerun produced no action evidence")
    vision_action = execution.record.actions[0]
    if vision_action.action is not ReviewRerunAction.VISION_CORRECT:
        raise BookRepairError("vision rerun did not begin with fresh vision evidence")
    observations = vision_action.vision_observations
    observed_inputs = tuple(observation.input for observation in observations)
    observed_input_keys = tuple(
        sorted((item.artifact, item.sha256) for item in observed_inputs)
    )
    expected_input_keys = tuple(
        sorted((item.artifact, item.sha256) for item in expected_inputs)
    )
    if observed_input_keys != expected_input_keys:
        raise BookRepairError("vision observation inputs differ from prepared evidence")
    expected_kind = "full_page" if preparation.mode == "full_page" else "crop"
    if any(observation.kind != expected_kind for observation in observations):
        raise BookRepairError("vision observation kind differs from prepared evidence")
    if not observations:
        raise BookRepairError("one repair vision request must produce one observation")
    output = observations[0].output
    if any(observation.output != output for observation in observations[1:]):
        raise BookRepairError("one repair vision request must produce one observation")
    receipt = success_receipts[0]
    if receipt.observation != output:
        raise BookRepairError(
            "settled vision receipt output differs from rerun evidence"
        )
    observation = RepairVisionObservation(
        request_sha256=request.request_sha256,
        document_id=request.document_id,
        page_index=request.page_index,
        inputs=expected_inputs,
        observation=output,
        full_page_gate=preparation.full_page_gate,
        outcome=(
            "resolved"
            if execution.record.state is ReviewRerunState.COMPLETE
            else "unresolved"
        ),
        provenance=RepairModelProvenance(
            role=request.role,
            requested_model=request.requested_model,
            resolved_model=candidate.model,
            provider=candidate.provider,
            prompt_version=request.prompt_version,
            reasoning=request.reasoning,
            zdr=request.zdr,
            vision_input_mode=request.vision_input_mode,
        ),
        observed_at=_aware(clock(), "repair vision observation time"),
    )
    write_repair_vision_observation(root, observation)
    observation_path = repair_vision_observation_path(
        root, request.page_index, request.request_sha256
    )
    persisted = _persist_successful_vision_attempt(
        root,
        page=page_record,
        session=session_value,
        request=request,
        receipt=receipt,
        proposal=proposal,
        execution=execution,
        preparation=preparation,
        config=repair,
        now=clock(),
    )
    return RepairVisionRerunResult(
        execution=execution,
        observation=observation,
        observation_artifact=_relative_binding(root, observation_path),
        receipt=receipt,
        convergence=persisted[0],
        page=persisted[1],
        page_artifact=persisted[2],
        session=persisted[3],
        session_artifact=persisted[4],
    )


class RepairCycleFingerprint(StrictModel):
    request_sha256: Sha256
    evidence_packet_sha256: Sha256
    finding_ids: Annotated[
        tuple[NonEmptyString, ...],
        Field(min_length=1, max_length=MAX_REPAIR_FINDINGS_PER_PAGE),
    ]
    canonical_inputs: Annotated[
        tuple[ReviewRerunArtifact, ...], Field(max_length=MAX_REPAIR_ARTIFACT_BINDINGS)
    ] = ()
    proof_sha256: Sha256 | None = None

    def identity_sha256(self) -> str:
        return _content_sha256(self.model_dump(mode="json"))


class RepairConvergenceDecision(StrictModel):
    state: Literal["running", "complete", "needs_review", "failed"]
    terminal_reason: RepairTerminalReason | None = None
    detail: NonEmptyString

    @model_validator(mode="after")
    def terminal_state_matches_reason(self) -> RepairConvergenceDecision:
        if (self.state != "running") != (self.terminal_reason is not None):
            raise ValueError("only a terminal convergence decision records a reason")
        return self


def evaluate_repair_convergence(
    *,
    current_finding_ids: Sequence[str],
    resulting_finding_ids: Sequence[str],
    cycle_fingerprint: RepairCycleFingerprint,
    previous_cycle_input_sha256s: Sequence[str] = (),
    proposal_sha256: str | None = None,
    previous_proposal_sha256s: Sequence[str] = (),
    canonical_before_sha256s: Sequence[str | None] = (),
    canonical_after_sha256s: Sequence[str | None] = (),
    proof_before_sha256: str | None = None,
    proof_after_sha256: str | None = None,
    attempts_for_finding: int,
    cycle_number: int,
    config: RepairConfig,
    cooperative_stop: bool = False,
    rerun_failed: bool = False,
) -> RepairConvergenceDecision:
    current = tuple(current_finding_ids)
    resulting = tuple(resulting_finding_ids)
    if rerun_failed:
        return RepairConvergenceDecision(
            state="failed",
            terminal_reason="failed",
            detail="the exact canonical rerun failed",
        )
    if not resulting:
        return RepairConvergenceDecision(
            state="complete",
            terminal_reason="resolved",
            detail="fresh audit and queue evidence cleared every page blocker",
        )
    if cooperative_stop:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="cooperative_stop",
            detail="cooperative stop observed at a settled attempt boundary",
        )
    if cycle_fingerprint.identity_sha256() in set(previous_cycle_input_sha256s):
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="repeated_cycle_input",
            detail="the same meaning, routing, evidence, and canonical input already ran",
        )
    if proposal_sha256 is not None and proposal_sha256 in set(
        previous_proposal_sha256s
    ):
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="no_op",
            detail="the validated proposal digest already ran on this page",
        )
    if canonical_before_sha256s and tuple(canonical_before_sha256s) == tuple(
        canonical_after_sha256s
    ):
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="no_op",
            detail="canonical outputs remained byte-identical after apply",
        )
    if proof_before_sha256 is not None and proof_before_sha256 == proof_after_sha256:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="proof_hash_stall",
            detail="proof SHA-256 did not change after a claimed repair",
        )
    if current and set(current) == set(resulting):
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="unchanged_finding_set",
            detail="fresh queue evidence retained the identical finding set",
        )
    if attempts_for_finding >= config.max_attempts_per_finding:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="attempts_exhausted",
            detail="the per-finding repair-attempt cap was reached",
        )
    if cycle_number >= config.max_page_repair_cycles:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="cycles_exhausted",
            detail="the page repair-cycle cap was reached",
        )
    return RepairConvergenceDecision(
        state="running",
        detail="changed evidence remains eligible for one bounded next attempt",
    )


class RepairAttemptOutcome(StrictModel):
    dispatch: RepairProposalDispatchOutcome
    rerun: RepairRerunExecution | None = None
    convergence: RepairConvergenceDecision
    page: RepairPageRecord
    page_artifact: ReviewRerunPinnedArtifact
    session: RepairSession
    session_artifact: ReviewRerunPinnedArtifact


def _page_queue_finding_ids(queue: ReviewQueue, page_index: int) -> tuple[str, ...]:
    return tuple(
        repair_queue_finding_id(item)
        for item in queue.items
        if item.page_index == page_index
        and item.priority in {ReviewPriority.P0, ReviewPriority.P1}
    )


def _receipt_from_binding(
    root: Path, binding: ReviewRerunPinnedArtifact
) -> RepairCallReceipt:
    _verify_binding(root, binding)
    payload = _bounded_json(_confined_artifact_path(root, binding.artifact))
    document = json.loads(payload)
    if not isinstance(document, Mapping):
        raise BookRepairError("repair call receipt is not a JSON object")
    if document.get("status") == "success":
        return RepairCallSuccessReceipt.model_validate_json(payload)
    if document.get("status") == "billed_failure":
        return RepairCallFailureReceipt.model_validate_json(payload)
    raise BookRepairError("repair call receipt has an unknown status")


def _totals_for_page_bindings(
    root: Path, pages: Sequence[RepairPageBinding]
) -> RepairAccountingTotals:
    receipts: dict[str, RepairCallReceipt] = {}
    for page_binding in pages:
        record = read_repair_page(root, page_binding.page_index)
        for cycle in record.cycles:
            for attempt in cycle.attempts:
                for binding in (*attempt.prior_calls, attempt.call):
                    receipt = _receipt_from_binding(root, binding)
                    receipts.setdefault(receipt.request_sha256, receipt)
    totals = RepairAccountingTotals()
    for request_sha256 in sorted(receipts):
        totals = account_repair_receipt(totals, receipts[request_sha256])
    return totals


def _updated_session_for_page(
    root: Path,
    *,
    session: RepairSession,
    page: RepairPageRecord,
    receipts: Sequence[RepairCallReceipt],
    already_accounted: bool,
    queue_sha256: str,
    now: datetime,
) -> tuple[RepairSession, ReviewRerunPinnedArtifact]:
    del receipts, already_accounted, queue_sha256
    with run_mutation_lock(root, operation="book-repair-session-index"):
        latest = read_repair_session(root)
        immutable = (
            "session_id",
            "document_id",
            "run_request_sha256",
            "repair_config_sha256",
            "initial_queue_sha256",
            "deliverable_pages",
            "prerequisite_pages",
        )
        if any(
            getattr(latest, field) != getattr(session, field) for field in immutable
        ):
            raise BookRepairError(
                "repair session changed identity during page settlement"
            )
        pages: dict[int, RepairPageBinding] = {
            value.page_index: value for value in latest.pages
        }
        for page_index in (*latest.deliverable_pages, *latest.prerequisite_pages):
            path = repair_page_path(root, page_index)
            if path.is_file():
                pages[page_index] = RepairPageBinding(
                    page_index=page_index,
                    record=_relative_binding(root, path),
                )
        page_binding = RepairPageBinding(
            page_index=page.identity.page_index,
            record=_relative_binding(
                root, repair_page_path(root, page.identity.page_index)
            ),
        )
        pages[page.identity.page_index] = page_binding
        ordered = tuple(pages[index] for index in sorted(pages))
        queue_path = review_queue_path(root)
        updated = latest.model_copy(
            update={
                "pages": ordered,
                "totals": _totals_for_page_bindings(root, ordered),
                "latest_queue_sha256": sha256_file(queue_path),
                "updated_at": max(latest.updated_at, now),
            }
        )
        write_repair_session(root, updated)
    return updated, _relative_binding(root, repair_session_path(root))


def _persist_successful_vision_attempt(
    root: Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    request: RepairRequestIdentity,
    receipt: RepairCallSuccessReceipt,
    proposal: ReviewRerunPinnedArtifact,
    execution: RepairRerunExecution,
    preparation: RepairVisionPreparation,
    config: RepairConfig,
    now: datetime,
) -> tuple[
    RepairConvergenceDecision,
    RepairPageRecord,
    ReviewRerunPinnedArtifact,
    RepairSession,
    ReviewRerunPinnedArtifact,
]:
    settled_at = _aware(now, "vision repair attempt settlement time")
    existing_cycle = next(
        (cycle for cycle in page.cycles if cycle.cycle_number == request.cycle_number),
        None,
    )
    queue = read_review_queue(review_queue_path(root))
    resulting_ids = _page_queue_finding_ids(queue, request.page_index)
    current_ids = (
        existing_cycle.resulting_queue_finding_ids
        if existing_cycle is not None and existing_cycle.resulting_queue_finding_ids
        else tuple(finding.finding_id for finding in page.findings)
    )
    convergence = evaluate_repair_convergence(
        current_finding_ids=current_ids,
        resulting_finding_ids=resulting_ids,
        cycle_fingerprint=RepairCycleFingerprint(
            request_sha256=request.request_sha256,
            evidence_packet_sha256=preparation.identity_sha256(),
            finding_ids=current_ids or (request.finding_id,),
        ),
        attempts_for_finding=_attempt_count(page, request.finding_id) + 1,
        cycle_number=request.cycle_number,
        config=config,
        cooperative_stop=session.cooperative_stop.requested,
        rerun_failed=execution.record.state is ReviewRerunState.FAILED,
    )
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=request.cycle_number,
        attempt_number=request.attempt_number,
        role=request.role,
        request_sha256=request.request_sha256,
        call=_receipt_binding(root, receipt),
        proposal=proposal,
        validation=RepairProposalValidation(outcome="passed"),
        started_at=receipt.provenance.started_at,
        settled_at=max(receipt.provenance.settled_at, settled_at),
    )
    attempts = (() if existing_cycle is None else existing_cycle.attempts) + (attempt,)
    queue_binding = _relative_binding(root, review_queue_path(root))
    proof_action = next(
        (
            action
            for action in reversed(execution.record.actions)
            if action.action is ReviewRerunAction.PROOF
        ),
        None,
    )
    audit_status: Literal["pass", "fail", "needs_review"] | None
    if proof_action is None:
        audit_status = None
    elif proof_action.state is ReviewRerunState.COMPLETE:
        audit_status = "pass"
    elif proof_action.state is ReviewRerunState.FAILED:
        audit_status = "fail"
    else:
        audit_status = "needs_review"
    cycle = RepairCycleRecord(
        cycle_number=request.cycle_number,
        finding_ids=(
            (request.finding_id,)
            if existing_cycle is None
            else existing_cycle.finding_ids
        ),
        attempts=attempts,
        rerun=execution.record_artifact,
        resulting_audit=(None if proof_action is None else execution.audit_artifact),
        rerun_state=(
            "needs_review"
            if execution.record.state is ReviewRerunState.RUNNING
            else execution.record.state.value
        ),
        resulting_queue=ReviewRerunArtifact(
            artifact=queue_binding.artifact, sha256=queue_binding.sha256
        ),
        resulting_audit_status=audit_status,
        state=convergence.state,
        resulting_queue_finding_ids=resulting_ids,
        terminal_reason=convergence.terminal_reason,
        started_at=(
            attempt.started_at if existing_cycle is None else existing_cycle.started_at
        ),
        updated_at=max(
            attempt.settled_at,
            attempt.started_at if existing_cycle is None else existing_cycle.updated_at,
        ),
    )
    cycles = list(page.cycles)
    if existing_cycle is None:
        if request.cycle_number != len(cycles) + 1:
            raise BookRepairError("vision repair cycles must append contiguously")
        cycles.append(cycle)
    else:
        if existing_cycle.state in {"complete", "needs_review", "failed"}:
            raise BookRepairError("a terminal repair cycle cannot accept vision")
        cycles[request.cycle_number - 1] = cycle
    updated_page = page.model_copy(
        update={
            "cycles": tuple(cycles),
            "canonical_artifacts_changed": tuple(
                sorted(
                    set(page.canonical_artifacts_changed)
                    | set(execution.changed_artifacts)
                )
            ),
            "state": convergence.state,
            "terminal_reason": convergence.terminal_reason,
            "updated_at": max(page.updated_at, settled_at),
        }
    )
    write_repair_page(root, updated_page)
    updated_session, session_binding = _updated_session_for_page(
        root,
        session=session,
        page=updated_page,
        receipts=(receipt,),
        already_accounted=False,
        queue_sha256=queue_binding.sha256,
        now=settled_at,
    )
    return (
        convergence,
        updated_page,
        _relative_binding(root, repair_page_path(root, request.page_index)),
        updated_session,
        session_binding,
    )


def _failed_dispatch_convergence(
    *,
    page: RepairPageRecord,
    session: RepairSession,
    request: RepairRequestIdentity,
    config: RepairConfig,
) -> RepairConvergenceDecision:
    attempts = _attempt_count(page, request.finding_id) + 1
    if session.cooperative_stop.requested:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="cooperative_stop",
            detail="cooperative stop observed after a billed invalid attempt",
        )
    if attempts >= config.max_attempts_per_finding:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="attempts_exhausted",
            detail="billed invalid responses reached the per-finding attempt cap",
        )
    if request.cycle_number >= config.max_page_repair_cycles:
        return RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="cycles_exhausted",
            detail="billed invalid responses reached the page cycle cap",
        )
    return RepairConvergenceDecision(
        state="running",
        detail="billed invalid response persisted; changed feedback may retry",
    )


def persist_failed_repair_attempt(
    run_root: str | Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    dispatch: RepairFailedProposalDispatchResult,
    convergence: RepairConvergenceDecision,
    now: datetime,
) -> tuple[
    RepairPageRecord,
    ReviewRerunPinnedArtifact,
    RepairSession,
    ReviewRerunPinnedArtifact,
]:
    root = Path(run_root).expanduser().resolve(strict=True)
    request = dispatch.request
    settled_at = _aware(now, "failed repair attempt settlement time")
    if (
        page.identity.document_id != request.document_id
        or page.identity.page_index != request.page_index
        or page.identity.run_request_sha256 != request.run_request_sha256
        or page.identity.repair_config_sha256 != request.repair_config_sha256
        or session.document_id != request.document_id
        or session.run_request_sha256 != request.run_request_sha256
        or session.repair_config_sha256 != request.repair_config_sha256
    ):
        raise BookRepairError("failed repair attempt page/session identity is stale")
    persisted_path = repair_page_path(root, request.page_index)
    persisted_page = (
        read_repair_page(root, request.page_index) if persisted_path.is_file() else page
    )
    existing = next(
        (
            attempt
            for cycle in persisted_page.cycles
            for attempt in cycle.attempts
            if attempt.request_sha256 == request.request_sha256
        ),
        None,
    )
    if existing is not None:
        updated_session, session_binding = _updated_session_for_page(
            root,
            session=session,
            page=persisted_page,
            receipts=dispatch.receipts,
            already_accounted=True,
            queue_sha256=sha256_file(review_queue_path(root)),
            now=settled_at,
        )
        return (
            persisted_page,
            _relative_binding(root, persisted_path),
            updated_session,
            session_binding,
        )
    if persisted_page != page:
        raise BookRepairError("failed repair attempt caller page is stale")
    if page.state in {"complete", "needs_review", "failed"}:
        raise BookRepairError("a terminal repair page cannot accept another attempt")
    existing_cycle = next(
        (cycle for cycle in page.cycles if cycle.cycle_number == request.cycle_number),
        None,
    )
    final = dispatch.receipts[-1]
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=request.cycle_number,
        attempt_number=request.attempt_number,
        role=request.role,
        request_sha256=request.request_sha256,
        call=_receipt_binding(root, final),
        prior_calls=tuple(
            _receipt_binding(root, receipt) for receipt in dispatch.receipts[:-1]
        ),
        proposal=None,
        validation=RepairProposalValidation(
            outcome="failed",
            errors=tuple(receipt.message for receipt in dispatch.receipts),
        ),
        started_at=min(receipt.provenance.started_at for receipt in dispatch.receipts),
        settled_at=max(
            settled_at,
            *(receipt.provenance.settled_at for receipt in dispatch.receipts),
        ),
    )
    attempts = (() if existing_cycle is None else existing_cycle.attempts) + (attempt,)
    queue_binding = _relative_binding(root, review_queue_path(root))
    queue = read_review_queue(review_queue_path(root))
    cycle = RepairCycleRecord(
        cycle_number=request.cycle_number,
        finding_ids=(
            (request.finding_id,)
            if existing_cycle is None
            else existing_cycle.finding_ids
        ),
        attempts=attempts,
        resulting_queue=ReviewRerunArtifact(
            artifact=queue_binding.artifact, sha256=queue_binding.sha256
        ),
        state=convergence.state,
        resulting_queue_finding_ids=_page_queue_finding_ids(queue, request.page_index),
        terminal_reason=convergence.terminal_reason,
        started_at=(
            attempt.started_at if existing_cycle is None else existing_cycle.started_at
        ),
        updated_at=max(
            attempt.settled_at,
            attempt.started_at if existing_cycle is None else existing_cycle.updated_at,
        ),
    )
    cycles = list(page.cycles)
    if existing_cycle is None:
        if request.cycle_number != len(cycles) + 1:
            raise BookRepairError("failed repair cycles must append contiguously")
        cycles.append(cycle)
    else:
        if existing_cycle.state in {"complete", "needs_review", "failed"}:
            raise BookRepairError(
                "a terminal repair cycle cannot accept another attempt"
            )
        cycles[request.cycle_number - 1] = cycle
    updated_page = page.model_copy(
        update={
            "cycles": tuple(cycles),
            "state": convergence.state,
            "terminal_reason": convergence.terminal_reason,
            "updated_at": max(page.updated_at, settled_at),
        }
    )
    write_repair_page(root, updated_page)
    updated_session, session_binding = _updated_session_for_page(
        root,
        session=session,
        page=updated_page,
        receipts=dispatch.receipts,
        already_accounted=False,
        queue_sha256=queue_binding.sha256,
        now=settled_at,
    )
    return (
        updated_page,
        _relative_binding(root, repair_page_path(root, request.page_index)),
        updated_session,
        session_binding,
    )


def persist_repair_attempt(
    run_root: str | Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    dispatch: RepairProposalDispatchResult,
    convergence: RepairConvergenceDecision,
    now: datetime,
    rerun: RepairRerunExecution | None = None,
    extra_changed_artifacts: Sequence[str] = (),
) -> tuple[
    RepairPageRecord,
    ReviewRerunPinnedArtifact,
    RepairSession,
    ReviewRerunPinnedArtifact,
]:
    root = Path(run_root).expanduser().resolve(strict=True)
    settled_at = _aware(now, "repair attempt settlement time")
    request = dispatch.request
    if (
        page.identity.page_index != request.page_index
        or page.identity.document_id != request.document_id
        or session.document_id != request.document_id
        or session.run_request_sha256 != request.run_request_sha256
        or page.identity.run_request_sha256 != request.run_request_sha256
        or page.identity.repair_config_sha256 != request.repair_config_sha256
        or session.repair_config_sha256 != request.repair_config_sha256
    ):
        raise BookRepairError("repair attempt page/session identity is stale")
    persisted_path = repair_page_path(root, request.page_index)
    persisted_page = (
        read_repair_page(root, request.page_index) if persisted_path.is_file() else page
    )
    existing = next(
        (
            attempt
            for cycle in persisted_page.cycles
            for attempt in cycle.attempts
            if attempt.request_sha256 == request.request_sha256
        ),
        None,
    )
    if existing is not None:
        updated_session, session_binding = _updated_session_for_page(
            root,
            session=session,
            page=persisted_page,
            receipts=(*dispatch.prior_failures, dispatch.receipt),
            already_accounted=True,
            queue_sha256=sha256_file(review_queue_path(root)),
            now=settled_at,
        )
        return (
            persisted_page,
            _relative_binding(root, persisted_path),
            updated_session,
            session_binding,
        )
    if persisted_page != page:
        raise BookRepairError("repair attempt caller page is stale")
    if session.state in {"complete", "needs_review", "failed"}:
        raise BookRepairError("a terminal repair session cannot accept another attempt")
    if page.state in {"complete", "needs_review", "failed"}:
        raise BookRepairError("a terminal repair page cannot accept another attempt")
    call_binding = _receipt_binding(root, dispatch.receipt)
    attempt = RepairAttemptRecord(
        finding_id=request.finding_id,
        cycle_number=request.cycle_number,
        attempt_number=request.attempt_number,
        role=request.role,
        request_sha256=request.request_sha256,
        cache_hit=dispatch.cache_hit,
        call=call_binding,
        prior_calls=tuple(
            _receipt_binding(root, receipt) for receipt in dispatch.prior_failures
        ),
        proposal=dispatch.receipt.proposal,
        validation=RepairProposalValidation(outcome="passed"),
        started_at=min(
            (
                dispatch.receipt.provenance.started_at,
                *(receipt.provenance.started_at for receipt in dispatch.prior_failures),
            )
        ),
        settled_at=max(dispatch.receipt.provenance.settled_at, settled_at),
    )
    existing_cycle = next(
        (value for value in page.cycles if value.cycle_number == request.cycle_number),
        None,
    )
    cycle_attempts = (() if existing_cycle is None else existing_cycle.attempts) + (
        attempt,
    )
    queue = read_review_queue(review_queue_path(root))
    queue_binding = _relative_binding(root, review_queue_path(root))
    resulting_ids = _page_queue_finding_ids(queue, request.page_index)
    terminal_reason = convergence.terminal_reason
    cycle_state: RepairState = convergence.state
    if rerun is None:
        rerun_binding = None
        rerun_state: Literal["complete", "needs_review", "failed"] | None = None
        audit_artifact = None
        audit_status: Literal["pass", "fail", "needs_review"] | None = None
    else:
        rerun_binding = rerun.record_artifact
        rerun_state = (
            "needs_review"
            if rerun.record.state is ReviewRerunState.RUNNING
            else rerun.record.state.value
        )
        proof_action = next(
            (
                action
                for action in reversed(rerun.record.actions)
                if action.action is ReviewRerunAction.PROOF
            ),
            None,
        )
        if proof_action is None:
            audit_status = None
        elif proof_action.state is ReviewRerunState.COMPLETE:
            audit_status = "pass"
        elif proof_action.state is ReviewRerunState.FAILED:
            audit_status = "fail"
        else:
            audit_status = "needs_review"
        audit_artifact = None if proof_action is None else rerun.audit_artifact
    cycle = RepairCycleRecord(
        cycle_number=request.cycle_number,
        finding_ids=(
            (request.finding_id,)
            if existing_cycle is None
            else existing_cycle.finding_ids
        ),
        attempts=cycle_attempts,
        rerun=rerun_binding,
        resulting_audit=audit_artifact,
        rerun_state=rerun_state,
        resulting_queue=ReviewRerunArtifact(
            artifact=queue_binding.artifact, sha256=queue_binding.sha256
        ),
        resulting_audit_status=audit_status,
        state=cycle_state,
        resulting_queue_finding_ids=resulting_ids,
        terminal_reason=terminal_reason,
        started_at=(
            attempt.started_at if existing_cycle is None else existing_cycle.started_at
        ),
        updated_at=max(
            settled_at,
            attempt.settled_at,
            attempt.started_at if existing_cycle is None else existing_cycle.updated_at,
        ),
    )
    cycles = list(page.cycles)
    if existing_cycle is None:
        if request.cycle_number != len(cycles) + 1:
            raise BookRepairError("repair cycles must be appended contiguously")
        cycles.append(cycle)
    else:
        if existing_cycle.state in {"complete", "needs_review", "failed"}:
            raise BookRepairError(
                "a terminal repair cycle cannot accept another attempt"
            )
        cycles[request.cycle_number - 1] = cycle
    changed = set(page.canonical_artifacts_changed)
    if rerun is not None:
        changed.update(rerun.changed_artifacts)
    changed.update(extra_changed_artifacts)
    page_state: RepairState = convergence.state
    updated_page = page.model_copy(
        update={
            "cycles": tuple(cycles),
            "canonical_artifacts_changed": tuple(sorted(changed)),
            "state": page_state,
            "terminal_reason": convergence.terminal_reason,
            "updated_at": max(page.updated_at, settled_at),
        }
    )
    write_repair_page(root, updated_page)
    updated_session, session_binding = _updated_session_for_page(
        root,
        session=session,
        page=updated_page,
        receipts=(*dispatch.prior_failures, dispatch.receipt),
        already_accounted=False,
        queue_sha256=queue_binding.sha256,
        now=settled_at,
    )
    return (
        updated_page,
        _relative_binding(root, repair_page_path(root, request.page_index)),
        updated_session,
        session_binding,
    )


def _attempt_count(page: RepairPageRecord, finding_id: str) -> int:
    return sum(
        attempt.finding_id == finding_id
        for cycle in page.cycles
        for attempt in cycle.attempts
    )


def _previous_cycle_input_hashes(root: Path, page: RepairPageRecord) -> tuple[str, ...]:
    values: list[str] = []
    for cycle in page.cycles:
        for attempt in cycle.attempts:
            receipt = discover_settled_repair_receipt(root, attempt.request_sha256)
            if receipt is not None:
                values.append(repair_cycle_input_sha256(receipt.provenance.request))
    return tuple(values)


def _previous_proposal_hashes(page: RepairPageRecord) -> tuple[str, ...]:
    return tuple(
        attempt.proposal.sha256
        for cycle in page.cycles
        for attempt in cycle.attempts
        if attempt.proposal is not None
    )


def _proof_sha(root: Path, page_index: int) -> str | None:
    path = book_page_paths(root, page_index).proof_pdf
    return sha256_file(path) if path.is_file() else None


def execute_text_repair_attempt(
    run_root: str | Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    session_binding: ReviewRerunPinnedArtifact,
    packet: RepairTextEvidencePacket,
    config: RepairConfig,
    cycle_number: int,
    attempt_number: int,
    adapter: RepairDispatchAdapter,
    requested_at: datetime,
    review_packet: Callable[..., object] | None = None,
    render_proof: Callable[..., object] | None = None,
    clock: Callable[[], datetime] = _utc_now,
    validation_feedback: Sequence[str] = (),
    require_human_approval: bool = False,
) -> RepairAttemptOutcome:
    root = Path(run_root).expanduser().resolve(strict=True)
    _verify_binding(root, session_binding)
    if read_repair_session(root) != session:
        raise BookRepairError("caller repair session is stale before dispatch")
    pinned_request = _pinned_repair_run_request(root, session=session, config=config)
    if (
        page.identity.run_request_sha256 != session.run_request_sha256
        or page.identity.repair_config_sha256 != session.repair_config_sha256
        or packet.document_id != session.document_id
    ):
        raise BookRepairError("repair page or evidence differs from the pinned session")
    zdr = pinned_request.workflow.zdr
    allow_unpriced_model = pinned_request.workflow.allow_unpriced_model
    before_queue = read_review_queue(review_queue_path(root))
    before_findings = _page_queue_finding_ids(before_queue, packet.page_index)
    before_proof = _proof_sha(root, packet.page_index)
    paths = book_page_paths(root, packet.page_index)
    before_reviewed = (
        sha256_file(paths.reviewed_translation_json)
        if paths.reviewed_translation_json.is_file()
        else None
    )
    dispatch = dispatch_text_repair_proposal(
        root,
        previous_cycle_input_sha256s=_previous_cycle_input_hashes(root, page),
        packet=packet,
        config=config,
        run_request_sha256=session.run_request_sha256,
        cycle_number=cycle_number,
        attempt_number=attempt_number,
        zdr=zdr,
        allow_unpriced_model=allow_unpriced_model,
        adapter=adapter,
        validation_feedback=validation_feedback,
    )
    if isinstance(dispatch, RepairFailedProposalDispatchResult):
        convergence = _failed_dispatch_convergence(
            page=page,
            session=session,
            request=dispatch.request,
            config=config,
        )
        updated = persist_failed_repair_attempt(
            root,
            page=page,
            session=session,
            dispatch=dispatch,
            convergence=convergence,
            now=clock(),
        )
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=convergence,
            page=updated[0],
            page_artifact=updated[1],
            session=updated[2],
            session_artifact=updated[3],
        )
    proposal_binding = dispatch.receipt.proposal
    if proposal_binding is None:
        raise BookRepairError("settled text dispatch has no proposal artifact")
    proposal_value = dispatch.proposal
    if require_human_approval:
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=RepairConvergenceDecision(
                state="needs_review",
                terminal_reason="awaiting_human_approval",
                detail="validated proposal is inert until an exact human decision",
            ),
            page=page,
            page_artifact=_relative_binding(
                root, repair_page_path(root, page.identity.page_index)
            ),
            session=session,
            session_artifact=session_binding,
        )
    if proposal_value.escalate is not None:
        convergence = RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="escalated",
            detail=proposal_value.escalate.unresolved_issue,
        )
        updated = persist_repair_attempt(
            root,
            page=page,
            session=session,
            dispatch=dispatch,
            convergence=convergence,
            now=clock(),
        )
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=convergence,
            page=updated[0],
            page_artifact=updated[1],
            session=updated[2],
            session_artifact=updated[3],
        )
    if proposal_value.request_vision_review is not None:
        convergence = RepairConvergenceDecision(
            state="running",
            detail="validated text proposal requested gated vision evidence",
        )
        updated = persist_repair_attempt(
            root,
            page=page,
            session=session,
            dispatch=dispatch,
            convergence=convergence,
            now=clock(),
        )
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=convergence,
            page=updated[0],
            page_artifact=updated[1],
            session=updated[2],
            session_artifact=updated[3],
        )
    write_translation_revision_artifact(
        root, proposal=proposal_value, session=session_binding
    )
    kwargs: dict[str, object] = {"clock": clock}
    if review_packet is not None:
        kwargs["review_packet"] = review_packet
    if render_proof is not None:
        kwargs["render_proof"] = render_proof
    execution = run_repair_rerun(
        root,
        page_index=packet.page_index,
        actions=(
            ReviewRerunAction.APPLY_REVISION,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        ),
        session=session_binding,
        proposal=proposal_binding,
        reviewer=_repair_reviewer(proposal_value, session_binding),
        reason=packet.finding.rationale,
        requested_at=requested_at,
        rerun_kwargs=kwargs,
    )
    after_queue = read_review_queue(review_queue_path(root))
    after_findings = _page_queue_finding_ids(after_queue, packet.page_index)
    after_reviewed = (
        sha256_file(paths.reviewed_translation_json)
        if paths.reviewed_translation_json.is_file()
        else None
    )
    fingerprint = RepairCycleFingerprint(
        request_sha256=dispatch.request.request_sha256,
        evidence_packet_sha256=packet.identity_sha256(),
        finding_ids=before_findings or (packet.finding.finding_id,),
        canonical_inputs=(
            ReviewRerunArtifact(
                artifact=paths.reviewed_translation_json.relative_to(root).as_posix(),
                sha256=before_reviewed,
            ),
        ),
        proof_sha256=before_proof,
    )
    convergence = evaluate_repair_convergence(
        current_finding_ids=before_findings,
        resulting_finding_ids=after_findings,
        cycle_fingerprint=fingerprint,
        proposal_sha256=proposal_binding.sha256,
        previous_proposal_sha256s=_previous_proposal_hashes(page),
        canonical_before_sha256s=(before_reviewed,),
        canonical_after_sha256s=(after_reviewed,),
        proof_before_sha256=before_proof,
        proof_after_sha256=_proof_sha(root, packet.page_index),
        attempts_for_finding=_attempt_count(page, packet.finding.finding_id) + 1,
        cycle_number=cycle_number,
        config=config,
        cooperative_stop=session.cooperative_stop.requested,
        rerun_failed=execution.record.state is ReviewRerunState.FAILED,
    )
    if proposal_value.false_positive is not None and convergence.state == "complete":
        convergence = convergence.model_copy(
            update={
                "terminal_reason": "false_positive",
                "detail": "fresh review and proof confirmed the region is not source text",
            }
        )
    updated = persist_repair_attempt(
        root,
        page=page,
        session=session,
        dispatch=dispatch,
        convergence=convergence,
        extra_changed_artifacts=(paths.revision_json.relative_to(root).as_posix(),),
        now=clock(),
        rerun=execution,
    )
    return RepairAttemptOutcome(
        dispatch=dispatch,
        rerun=execution,
        convergence=convergence,
        page=updated[0],
        page_artifact=updated[1],
        session=updated[2],
        session_artifact=updated[3],
    )


def execute_layout_repair_attempt(
    run_root: str | Path,
    *,
    page: RepairPageRecord,
    session: RepairSession,
    session_binding: ReviewRerunPinnedArtifact,
    packet: RepairLayoutEvidencePacket,
    config: RepairConfig,
    page_count: int,
    cycle_number: int,
    attempt_number: int,
    adapter: RepairDispatchAdapter,
    requested_at: datetime,
    review_packet: Callable[..., object] | None = None,
    render_proof: Callable[..., object] | None = None,
    clock: Callable[[], datetime] = _utc_now,
    validation_feedback: Sequence[str] = (),
    require_human_approval: bool = False,
) -> RepairAttemptOutcome:
    root = Path(run_root).expanduser().resolve(strict=True)
    _verify_binding(root, session_binding)
    if read_repair_session(root) != session:
        raise BookRepairError("caller repair session is stale before dispatch")
    pinned_request = _pinned_repair_run_request(root, session=session, config=config)
    if (
        page.identity.run_request_sha256 != session.run_request_sha256
        or page.identity.repair_config_sha256 != session.repair_config_sha256
        or packet.document_id != session.document_id
    ):
        raise BookRepairError("repair page or evidence differs from the pinned session")
    zdr = pinned_request.workflow.zdr
    allow_unpriced_model = pinned_request.workflow.allow_unpriced_model
    before_queue = read_review_queue(review_queue_path(root))
    before_findings = _page_queue_finding_ids(before_queue, packet.page_index)
    before_proof = _proof_sha(root, packet.page_index)
    paths = book_page_paths(root, packet.page_index)
    decision_path = root / PurePosixPath(BOOK_DECISION_RELATIVE_PATH)
    before_decision = sha256_file(decision_path) if decision_path.is_file() else None
    before_reviewed = (
        sha256_file(paths.reviewed_translation_json)
        if paths.reviewed_translation_json.is_file()
        else None
    )
    dispatch = dispatch_layout_repair_proposal(
        root,
        previous_cycle_input_sha256s=_previous_cycle_input_hashes(root, page),
        packet=packet,
        config=config,
        run_request_sha256=session.run_request_sha256,
        cycle_number=cycle_number,
        attempt_number=attempt_number,
        zdr=zdr,
        allow_unpriced_model=allow_unpriced_model,
        adapter=adapter,
        validation_feedback=validation_feedback,
    )
    if isinstance(dispatch, RepairFailedProposalDispatchResult):
        convergence = _failed_dispatch_convergence(
            page=page,
            session=session,
            request=dispatch.request,
            config=config,
        )
        updated = persist_failed_repair_attempt(
            root,
            page=page,
            session=session,
            dispatch=dispatch,
            convergence=convergence,
            now=clock(),
        )
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=convergence,
            page=updated[0],
            page_artifact=updated[1],
            session=updated[2],
            session_artifact=updated[3],
        )
    proposal_binding = dispatch.receipt.proposal
    if proposal_binding is None:
        raise BookRepairError("settled layout dispatch has no proposal artifact")
    proposal_value = dispatch.proposal
    if require_human_approval:
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=RepairConvergenceDecision(
                state="needs_review",
                terminal_reason="awaiting_human_approval",
                detail="validated proposal is inert until an exact human decision",
            ),
            page=page,
            page_artifact=_relative_binding(
                root, repair_page_path(root, page.identity.page_index)
            ),
            session=session,
            session_artifact=session_binding,
        )
    if proposal_value.escalate is not None:
        convergence = RepairConvergenceDecision(
            state="needs_review",
            terminal_reason="escalated",
            detail=proposal_value.escalate.unresolved_issue,
        )
        updated = persist_repair_attempt(
            root,
            page=page,
            session=session,
            dispatch=dispatch,
            convergence=convergence,
            now=clock(),
        )
        return RepairAttemptOutcome(
            dispatch=dispatch,
            convergence=convergence,
            page=updated[0],
            page_artifact=updated[1],
            session=updated[2],
            session_artifact=updated[3],
        )
    kwargs: dict[str, object] = {"clock": clock}
    if render_proof is not None:
        kwargs["render_proof"] = render_proof
    if proposal_value.layout_revision is not None:
        write_layout_decision_artifact(
            root,
            proposal=proposal_value,
            session=session_binding,
            page_count=page_count,
            reviewed_at=clock(),
        )
        actions = (
            ReviewRerunAction.APPLY_BOOK_DECISION,
            ReviewRerunAction.PROOF,
        )
        canonical_before = before_decision
        canonical_after = sha256_file(decision_path)
    elif proposal_value.translation_revision is not None:
        write_translation_revision_artifact(
            root, proposal=proposal_value, session=session_binding
        )
        actions = (
            ReviewRerunAction.APPLY_REVISION,
            ReviewRerunAction.REVIEW,
            ReviewRerunAction.PROOF,
        )
        if review_packet is not None:
            kwargs["review_packet"] = review_packet
        canonical_before = before_reviewed
        canonical_after = None
    else:
        raise BookRepairError("layout proposal has no supported canonical action")
    execution = run_repair_rerun(
        root,
        page_index=packet.page_index,
        actions=actions,
        session=session_binding,
        proposal=proposal_binding,
        reviewer=_repair_reviewer(proposal_value, session_binding),
        reason=packet.finding.rationale,
        requested_at=requested_at,
        rerun_kwargs=kwargs,
    )
    if proposal_value.translation_revision is not None:
        canonical_after = (
            sha256_file(paths.reviewed_translation_json)
            if paths.reviewed_translation_json.is_file()
            else None
        )
    after_queue = read_review_queue(review_queue_path(root))
    after_findings = _page_queue_finding_ids(after_queue, packet.page_index)
    fingerprint = RepairCycleFingerprint(
        request_sha256=dispatch.request.request_sha256,
        evidence_packet_sha256=packet.identity_sha256(),
        finding_ids=before_findings or (packet.finding.finding_id,),
        canonical_inputs=(
            ReviewRerunArtifact(
                artifact=(
                    decision_path.relative_to(root).as_posix()
                    if proposal_value.layout_revision is not None
                    else paths.reviewed_translation_json.relative_to(root).as_posix()
                ),
                sha256=canonical_before,
            ),
        ),
        proof_sha256=before_proof,
    )
    convergence = evaluate_repair_convergence(
        current_finding_ids=before_findings,
        resulting_finding_ids=after_findings,
        cycle_fingerprint=fingerprint,
        proposal_sha256=proposal_binding.sha256,
        previous_proposal_sha256s=_previous_proposal_hashes(page),
        canonical_before_sha256s=(canonical_before,),
        canonical_after_sha256s=(canonical_after,),
        proof_before_sha256=before_proof,
        proof_after_sha256=_proof_sha(root, packet.page_index),
        attempts_for_finding=_attempt_count(page, packet.finding.finding_id) + 1,
        cycle_number=cycle_number,
        config=config,
        cooperative_stop=session.cooperative_stop.requested,
        rerun_failed=execution.record.state is ReviewRerunState.FAILED,
    )
    updated = persist_repair_attempt(
        root,
        page=page,
        session=session,
        dispatch=dispatch,
        convergence=convergence,
        extra_changed_artifacts=(
            (
                decision_path.relative_to(root).as_posix()
                if proposal_value.layout_revision is not None
                else paths.revision_json.relative_to(root).as_posix()
            ),
        ),
        now=clock(),
        rerun=execution,
    )
    return RepairAttemptOutcome(
        dispatch=dispatch,
        rerun=execution,
        convergence=convergence,
        page=updated[0],
        page_artifact=updated[1],
        session=updated[2],
        session_artifact=updated[3],
    )


__all__ = [
    "MAX_REPAIR_ARTIFACT_BYTES",
    "REPAIR_ARTIFACT_SCHEMA_VERSION",
    "REPAIR_DECISIONS_RELATIVE_PATH",
    "REPAIR_DECISION_SCHEMA_VERSION",
    "REPAIR_REQUEST_ID_VERSION",
    "REPAIR_ROOT_RELATIVE_PATH",
    "REPAIR_SESSION_ID_VERSION",
    "REPAIR_SESSION_RELATIVE_PATH",
    "BookRepairError",
    "LayoutAuditPolicyEvidence",
    "OpenRouterRepairClient",
    "RepairAccountingTotals",
    "RepairAttemptOutcome",
    "RepairAttemptRecord",
    "RepairCallFailureReceipt",
    "RepairCallProvenance",
    "RepairCallReceipt",
    "RepairCallSuccessReceipt",
    "RepairConfigIdentity",
    "RepairConvergenceDecision",
    "RepairCooperativeStop",
    "RepairCropEvidence",
    "RepairCycleFingerprint",
    "RepairCycleRecord",
    "RepairDispatchAdapter",
    "RepairDispatchError",
    "RepairEscalateAction",
    "RepairEscalation",
    "RepairFailedProposalDispatchResult",
    "RepairFalsePositiveAction",
    "RepairFinding",
    "RepairImageEvidence",
    "RepairLayoutAction",
    "RepairLayoutEvidencePacket",
    "RepairLayoutIntentAction",
    "RepairLayoutModelResponse",
    "RepairModelProvenance",
    "RepairModelRole",
    "RepairNeighborEvidence",
    "RepairPageBinding",
    "RepairPageIdentity",
    "RepairPageRecord",
    "RepairPriority",
    "RepairProposal",
    "RepairProposalDecision",
    "RepairProposalDecisionPointer",
    "RepairProposalDecisionRequest",
    "RepairProposalDispatchOutcome",
    "RepairProposalDispatchResult",
    "RepairProposalStatus",
    "RepairProposalValidation",
    "RepairProviderRequest",
    "RepairProviderResponse",
    "RepairRequestIdentity",
    "RepairRerunExecution",
    "RepairSession",
    "RepairState",
    "RepairTerminalReason",
    "RepairTextAction",
    "RepairTextEvidencePacket",
    "RepairTextModelResponse",
    "RepairTextRegionEvidence",
    "RepairTranslationAction",
    "RepairUsage",
    "RepairVisionAdapterExecution",
    "RepairVisionBilledFailure",
    "RepairVisionObservation",
    "RepairVisionPreparation",
    "RepairVisionRequestAction",
    "RepairVisionRerunResult",
    "RepairVisionReviewRequest",
    "account_repair_receipt",
    "bisect_text_repair_packet",
    "build_repair_request_identity",
    "build_text_repair_packet",
    "decide_repair_proposal",
    "discover_settled_repair_receipt",
    "dispatch_layout_repair_proposal",
    "dispatch_text_repair_proposal",
    "evaluate_repair_convergence",
    "execute_layout_repair_attempt",
    "execute_prepared_vision_rerun",
    "execute_text_repair_attempt",
    "persist_failed_repair_attempt",
    "persist_repair_attempt",
    "prepare_repair_vision_evidence",
    "proposal_from_layout_response",
    "proposal_from_text_response",
    "read_latest_repair_proposal_decision",
    "read_repair_failure_receipt",
    "read_repair_page",
    "read_repair_proposal",
    "read_repair_session",
    "read_repair_success_receipt",
    "read_repair_vision_observation",
    "repair_call_path",
    "repair_config_sha256",
    "repair_cycle_input_sha256",
    "repair_finding_from_queue",
    "repair_page_path",
    "repair_proposal_decision_directory",
    "repair_proposal_decision_path",
    "repair_proposal_decision_pointer_path",
    "repair_proposal_path",
    "repair_queue_finding_id",
    "repair_request_sha256",
    "repair_session_id",
    "repair_session_path",
    "repair_vision_observation_path",
    "run_repair_rerun",
    "select_layout_repair_findings",
    "select_text_repair_findings",
    "validate_layout_proposal",
    "validate_text_proposal",
    "write_layout_decision_artifact",
    "write_repair_failure_receipt",
    "write_repair_page",
    "write_repair_proposal",
    "write_repair_session",
    "write_repair_success_receipt",
    "write_repair_vision_observation",
    "write_translation_revision_artifact",
]
