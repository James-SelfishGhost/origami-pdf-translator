from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)

from .models import (
    BilledResponse,
    FailedModelResponse,
    GlossaryEntry,
    NonEmptyString,
    StrictModel,
    TranslationAmbiguity,
    TranslationBatchResult,
    TranslationRequest,
    TranslationResult,
    TranslationReviewRequest,
    TranslatorProvenance,
    UsageMetadata,
)
from .scorecard import (
    CriticalSemanticError,
    TranslationCriterion,
    TranslationDisposition,
)

OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_PROMPT_VERSION = "origami-translation-v7"
DEFAULT_REVIEW_PROMPT_VERSION = "origami-review-v3"
DEFAULT_OPENROUTER_MODEL = "z-ai/glm-5.2"
DEFAULT_CORRECTIVE_FALLBACK_MODEL = "openai/gpt-5.6-terra"
DEFAULT_MAX_OUTPUT_TOKENS = 8_192
MAX_OUTPUT_TOKENS = 128_000
#: A generous upper bound on any model context window a run may plan against.
#: It exists to keep a configured planning limit a sane integer, not to claim a
#: model supports it.
MAX_MODEL_CONTEXT_TOKENS = 20_000_000
MAX_REQUEST_ITEMS = 128
MAX_ITEM_TEXT_UTF8_BYTES = 16 * 1024
MAX_REQUEST_TEXT_UTF8_BYTES = 256 * 1024
_ROUTE_UNAVAILABLE_DETAIL = (
    "No endpoints found that can handle the requested parameters"
)


class TranslationError(RuntimeError):
    """Base error for failures that must prevent a translation reaching rendering."""


class TranslationConfigurationError(TranslationError):
    pass


class TranslationTransportError(TranslationError):
    pass


class TranslationHTTPError(TranslationError):
    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


class TranslationRouteUnavailableError(TranslationHTTPError):
    """OpenRouter temporarily has no route for the exact request parameters."""


class TranslationProviderError(TranslationError):
    pass


class TranslationTransientProviderError(TranslationProviderError):
    """The provider failed after accepting a request and may succeed on retry."""


class TranslationLengthError(TranslationProviderError):
    """The provider explicitly stopped a response at its completion limit."""


class TranslationSchemaError(TranslationError):
    """A strict model-response schema failure.

    ``model_response`` is false only when the same exception type reports an
    invariant in already-persisted internal evidence. Those deterministic
    failures must not become retryable merely because they share this type.

    ``billed`` carries the provider envelope's sanitized identity, provenance,
    metering, and pre-dispatch estimate when the failure rejected the content
    of a response the provider had already answered with. It stays ``None``
    when no provider envelope was received, or when the envelope metadata
    itself was the thing that failed validation.
    """

    def __init__(self, message: str, *, model_response: bool = True) -> None:
        self.model_response = model_response
        self.billed: BilledResponse | None = None
        super().__init__(message)

    def attach_billed_response(self, billed: BilledResponse) -> None:
        """Record the already-paid response this content failure came from."""

        if self.model_response:
            self.billed = billed


@dataclass(frozen=True, slots=True)
class ModelPricePolicy:
    input_usd_per_million_tokens: float
    output_usd_per_million_tokens: float
    source: str = "operator-supplied"
    as_of: str = "operator-supplied"

    def __post_init__(self) -> None:
        for name, value in (
            ("input_usd_per_million_tokens", self.input_usd_per_million_tokens),
            ("output_usd_per_million_tokens", self.output_usd_per_million_tokens),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise TranslationConfigurationError(
                    f"{name} must be a finite positive number"
                )
        if (
            not isinstance(self.source, str)
            or not self.source.strip()
            or not isinstance(self.as_of, str)
            or not self.as_of.strip()
        ):
            raise TranslationConfigurationError(
                "price policy source and as_of metadata must not be empty"
            )


PINNED_MODEL_PRICING: Mapping[str, ModelPricePolicy] = MappingProxyType(
    {
        "deepseek/deepseek-v4-flash-0731": ModelPricePolicy(
            input_usd_per_million_tokens=0.28,
            output_usd_per_million_tokens=0.56,
            source=(
                "https://openrouter.ai/api/v1/models/"
                "deepseek/deepseek-v4-flash-0731/endpoints"
            ),
            as_of="2026-08-15",
        ),
        "deepseek/deepseek-v4-pro-0813": ModelPricePolicy(
            input_usd_per_million_tokens=1.32,
            output_usd_per_million_tokens=3.96,
            source=(
                "https://openrouter.ai/api/v1/models/"
                "deepseek/deepseek-v4-pro-0813/endpoints"
            ),
            as_of="2026-08-15",
        ),
        "z-ai/glm-5.2": ModelPricePolicy(
            input_usd_per_million_tokens=2.31,
            output_usd_per_million_tokens=7.26,
            source="https://openrouter.ai/api/v1/models/z-ai/glm-5.2/endpoints",
            as_of="2026-08-15",
        ),
        "openai/gpt-5.6-terra": ModelPricePolicy(
            input_usd_per_million_tokens=1.0,
            output_usd_per_million_tokens=6.0,
            source=(
                "https://openrouter.ai/api/v1/models/openai/gpt-5.6-terra/endpoints"
            ),
            as_of="2026-08-16",
        ),
    }
)

_IMAGE_DATA_RE = re.compile(
    r"data:image/(?:gif|jpeg|png|webp);base64,[A-Za-z0-9+/=_-]+",
    flags=re.IGNORECASE,
)


def resolve_model_price_policy(
    model: str,
    *,
    allow_unpriced_model: bool,
    price_policy: ModelPricePolicy | None,
) -> ModelPricePolicy:
    """Resolve the pricing a model's cost estimates and identities are read from.

    This is the accounting basis, never a routing ceiling. An explicit policy
    wins; otherwise the project's pinned pricing for a known model is used. A
    model the project does not price is refused unless it is explicitly allowed,
    and an allowed unpriced model must still state the prices its cost
    accounting will be computed from.

    Only the caller-supplied ``price_policy`` ever becomes ``provider.max_price``
    on the wire; see :meth:`OpenRouterTranslator._chat_payload`.
    """

    if price_policy is not None:
        return price_policy
    normalized_model = model.strip().lower()
    pinned_policy = PINNED_MODEL_PRICING.get(normalized_model)
    if pinned_policy is not None:
        return pinned_policy
    if not allow_unpriced_model:
        raise TranslationConfigurationError(
            "model has no pinned price metadata; explicitly allow an unpriced "
            "model and supply a price policy"
        )
    raise TranslationConfigurationError(
        "an explicitly allowed unpriced model requires a price policy"
    )


_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", flags=re.IGNORECASE)

ReasoningEffort = Literal["max", "xhigh", "high", "medium", "low", "minimal", "none"]


#: Every request records the estimator that produced its planning bound. A native
#: tokenizer or a changed envelope reserve must ship a new version string, because
#: this value enters stage configuration and cache identity.
INPUT_TOKEN_ESTIMATOR_VERSION = "utf8-byte-envelope-v1"

#: One provider chat-template reserve for wrappers the request cannot see.
CHAT_TEMPLATE_RESERVE_TOKENS = 4_096
#: Per-message reserve for separators and model-specific role wrappers.
PER_MESSAGE_RESERVE_TOKENS = 256

#: A strict JSON response needs room for at least one region's object.
MIN_SCHEMA_RESPONSE_RESERVE_TOKENS = 256
#: Per-requested-region schema-output reserve used to bound a reasoning budget.
SCHEMA_RESPONSE_RESERVE_TOKENS_PER_REGION = 256

ReasoningMode = Literal["unavailable", "disabled", "effort", "budget"]


class TranslationContextError(TranslationConfigurationError):
    """One request cannot fit the selected model context window.

    A request builder rechunks and retries a multi-region overflow without
    truncating content. A single region that still does not fit is an inspectable
    configuration block, never a silently shortened prompt.
    """

    @classmethod
    def for_indivisible_region(
        cls,
        *,
        stage: Literal["translation", "semantic review"],
        region_id: str,
        page_number: int,
        planned_input_tokens: int,
        configured_output_tokens: int,
        context_limit_tokens: int,
        estimator_version: str,
    ) -> Self:
        """Describe the exact stage setting that can make one region fit."""

        if stage == "translation":
            output_setting = "workflow.translation_max_output_tokens"
            context_setting = "workflow.translation_request_context_limit_tokens"
        else:
            output_setting = "workflow.review_max_output_tokens"
            context_setting = "workflow.review_request_context_limit_tokens"
        available_output_tokens = context_limit_tokens - planned_input_tokens
        configured_output_unit = "token" if configured_output_tokens == 1 else "tokens"
        available_output_unit = "token" if available_output_tokens == 1 else "tokens"
        detail = (
            f"{stage} region {region_id} on page {page_number} plans "
            f"{planned_input_tokens} input tokens plus a configured output limit of "
            f"{configured_output_tokens} {configured_output_unit}, which exceeds the "
            f"{context_limit_tokens}-token context limit ({estimator_version}). "
        )
        if available_output_tokens > 0:
            recommendation = (
                f"Set {output_setting} to at most {available_output_tokens} "
                f"{available_output_unit}, or raise {context_setting}."
            )
        else:
            recommendation = (
                f"The context limit minus planned input is {available_output_tokens} "
                f"tokens, so no positive {output_setting} value can fit; raise "
                f"{context_setting} above {planned_input_tokens} tokens."
            )
        return cls(detail + recommendation)


class ReasoningConfig(StrictModel):
    """Exactly one model stage's reasoning control, serialized as specified.

    * `unavailable` omits the `reasoning` object entirely: a non-reasoning model.
    * `disabled` sends `effort: "none"` with `exclude: true`.
    * `effort` sends the exact supported effort with `exclude: true`.
    * `budget` sends `max_tokens: N` with `exclude: true`.
    """

    mode: ReasoningMode = "effort"
    effort: ReasoningEffort | None = "minimal"
    max_tokens: Annotated[int, Field(ge=1, le=MAX_OUTPUT_TOKENS)] | None = None

    @model_validator(mode="after")
    def mode_carries_exactly_its_own_setting(self) -> ReasoningConfig:
        if self.mode in {"unavailable", "disabled"}:
            if self.effort is not None or self.max_tokens is not None:
                raise ValueError(
                    f"{self.mode} reasoning carries no effort or token budget"
                )
        elif self.mode == "effort":
            if self.effort is None or self.max_tokens is not None:
                raise ValueError("effort reasoning requires exactly a named effort")
            if self.effort == "none":
                raise ValueError(
                    "effort 'none' is the disabled mode; select mode='disabled'"
                )
        else:
            if self.max_tokens is None or self.effort is not None:
                raise ValueError("budget reasoning requires exactly a token budget")
        return self

    @property
    def is_dispatch_default(self) -> bool:
        """Report the historical default this codebase has always dispatched.

        The default keeps an existing run's request identity stable: only a
        deliberately changed reasoning control enters cache identity.
        """

        return self.mode == "effort" and self.effort == "minimal"

    def payload(self) -> dict[str, object] | None:
        """Return the exact OpenRouter `reasoning` object, or None to omit it."""

        if self.mode == "unavailable":
            return None
        if self.mode == "disabled":
            return {"effort": "none", "exclude": True}
        if self.mode == "effort":
            return {"effort": self.effort, "exclude": True}
        return {"max_tokens": self.max_tokens, "exclude": True}

    def identity(self) -> dict[str, JsonValue]:
        """Return the canonical identity contribution of this control."""

        return {
            "effort": self.effort,
            "max_tokens": self.max_tokens,
            "mode": self.mode,
        }

    def validate_output_budget(
        self, *, max_output_tokens: int, requested_regions: int
    ) -> None:
        """Refuse a budget that leaves no room for the strict JSON response."""

        if self.mode != "budget" or self.max_tokens is None:
            return
        reserve = schema_response_reserve_tokens(requested_regions)
        if self.max_tokens + reserve > max_output_tokens:
            raise TranslationConfigurationError(
                f"a {self.max_tokens}-token reasoning budget leaves no "
                f"{reserve}-token schema-response reserve inside "
                f"{max_output_tokens} output tokens"
            )


#: The control every dispatch used before reasoning became configurable.
DEFAULT_REASONING_CONFIG = ReasoningConfig()


class ModelReasoningCapability(StrictModel):
    """What a model's metadata says about reasoning, without inventing support."""

    supported: bool = False
    mandatory: bool = False
    default_enabled: bool | None = None
    default_effort: ReasoningEffort | None = None
    supported_efforts: tuple[ReasoningEffort, ...] = ()
    supports_max_tokens: bool | None = None
    # Provider observations may exceed the application's dispatch ceiling.
    minimum_budget_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None
    maximum_budget_tokens: (
        Annotated[int, Field(ge=1, le=MAX_MODEL_CONTEXT_TOKENS)] | None
    ) = None

    @model_validator(mode="after")
    def capability_is_self_consistent(self) -> ModelReasoningCapability:
        if not self.supported and (
            self.mandatory
            or self.default_enabled is True
            or self.default_effort is not None
            or self.supported_efforts
            or self.supports_max_tokens is True
            or self.minimum_budget_tokens is not None
            or self.maximum_budget_tokens is not None
        ):
            raise ValueError(
                "an unsupported reasoning capability cannot declare reasoning limits"
            )
        efforts = list(self.supported_efforts)
        if efforts != sorted(set(efforts)):
            raise ValueError("supported_efforts must be unique and sorted")
        if (
            self.default_effort is not None
            and efforts
            and self.default_effort not in efforts
        ):
            raise ValueError("default_effort must be one of the supported efforts")
        if self.supports_max_tokens is False and (
            self.minimum_budget_tokens is not None
            or self.maximum_budget_tokens is not None
        ):
            raise ValueError(
                "a model without max-token reasoning cannot declare budget limits"
            )
        if (
            self.minimum_budget_tokens is not None
            and self.maximum_budget_tokens is not None
            and self.minimum_budget_tokens > self.maximum_budget_tokens
        ):
            raise ValueError("minimum_budget_tokens must not exceed the maximum")
        return self

    def validate_config(self, config: ReasoningConfig) -> None:
        """Reject only impossible combinations for this model's metadata."""

        if config.mode == "unavailable":
            if self.supported:
                raise TranslationConfigurationError(
                    "the model supports reasoning, so it must not be configured as "
                    "unavailable"
                )
            return
        if not self.supported:
            raise TranslationConfigurationError(
                "the model's metadata reports no reasoning support"
            )
        if config.mode == "disabled":
            if self.mandatory:
                raise TranslationConfigurationError(
                    "the model requires reasoning, so it cannot be disabled"
                )
            return
        if config.mode == "effort":
            if self.supported_efforts and config.effort not in self.supported_efforts:
                raise TranslationConfigurationError(
                    f"the model does not support reasoning effort {config.effort!r}; "
                    f"supported: {list(self.supported_efforts)}"
                )
            return
        if self.supports_max_tokens is False:
            raise TranslationConfigurationError(
                "the model's metadata reports no max-token reasoning support"
            )
        budget = config.max_tokens
        assert budget is not None  # guaranteed by ReasoningConfig validation
        if (
            self.minimum_budget_tokens is not None
            and budget < self.minimum_budget_tokens
        ):
            raise TranslationConfigurationError(
                f"a {budget}-token reasoning budget is below the model minimum "
                f"{self.minimum_budget_tokens}"
            )
        if (
            self.maximum_budget_tokens is not None
            and budget > self.maximum_budget_tokens
        ):
            raise TranslationConfigurationError(
                f"a {budget}-token reasoning budget is above the model maximum "
                f"{self.maximum_budget_tokens}"
            )


def schema_response_reserve_tokens(requested_regions: int) -> int:
    """Return the output reserve one strict response for these regions needs."""

    if requested_regions < 1:
        raise ValueError("a request must carry at least one region")
    return max(
        MIN_SCHEMA_RESPONSE_RESERVE_TOKENS,
        requested_regions * SCHEMA_RESPONSE_RESERVE_TOKENS_PER_REGION,
    )


def envelope_input_tokens(
    payload: Mapping[str, object], *, image_tokens: int = 0
) -> int:
    """Return the `utf8-byte-envelope-v1` planning bound for one exact payload.

    One token is counted per UTF-8 byte of the canonical context-bearing envelope
    -- message roles and content, the system prompt, inserted glossary and page
    context, and the strict response schema -- plus one fixed provider
    chat-template reserve and one per-message reserve. Image content is counted
    with the caller's versioned model-specific image-token estimate instead of
    its base64 bytes. Authentication and routing headers are outside model
    context, so they are excluded.
    """

    if image_tokens < 0:
        raise ValueError("image_tokens must not be negative")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("a context-bearing payload requires its messages")
    context: dict[str, object] = {
        "messages": [_context_message(message) for message in messages]
    }
    response_format = payload.get("response_format")
    if response_format is not None:
        context["response_format"] = response_format
    canonical = json.dumps(
        context,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return (
        len(canonical)
        + CHAT_TEMPLATE_RESERVE_TOKENS
        + PER_MESSAGE_RESERVE_TOKENS * len(messages)
        + image_tokens
    )


def _context_message(message: object) -> object:
    """Return one message with image payload bytes excluded from the bound."""

    if not isinstance(message, Mapping):
        raise TypeError("every chat message must be an object")
    content = message.get("content")
    if not isinstance(content, list):
        return dict(message)
    parts: list[object] = []
    for part in content:
        if isinstance(part, Mapping) and part.get("type") == "image_url":
            # Base64 image bytes are never context tokens; the caller's versioned
            # image estimate covers them.
            parts.append({"type": "image_url"})
            continue
        parts.append(part)
    return {**message, "content": parts}


def request_fits_context(
    payload: Mapping[str, object],
    *,
    max_output_tokens: int,
    request_context_limit_tokens: int | None,
    image_tokens: int = 0,
) -> bool:
    """Report whether this exact payload plus its output ceiling fits the window."""

    if request_context_limit_tokens is None:
        return True
    planned = envelope_input_tokens(payload, image_tokens=image_tokens)
    return planned + max_output_tokens <= request_context_limit_tokens


def validate_context_limit(
    *, request_context_limit_tokens: int | None, max_output_tokens: int
) -> None:
    """Refuse an output reservation that leaves no input context at all."""

    if request_context_limit_tokens is None:
        return
    if (
        not isinstance(request_context_limit_tokens, int)
        or isinstance(request_context_limit_tokens, bool)
        or request_context_limit_tokens < 1
    ):
        raise TranslationConfigurationError(
            "request_context_limit_tokens must be a positive integer"
        )
    if max_output_tokens >= request_context_limit_tokens:
        raise TranslationContextError(
            f"an output reservation of {max_output_tokens} tokens leaves no input "
            f"context inside a {request_context_limit_tokens}-token window"
        )


class _ModelResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    region_id: NonEmptyString
    english: NonEmptyString
    glossary_terms: list[NonEmptyString]
    confidence: Literal["high", "medium", "low"]
    ambiguities: list[TranslationAmbiguity]
    needs_review: bool
    review_reason: NonEmptyString | None

    @field_validator("review_reason", mode="before")
    @classmethod
    def blank_review_reason_is_absent(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def review_state_is_consistent(self) -> _ModelResult:
        if not self.needs_review and (self.ambiguities or self.confidence == "low"):
            return self.model_copy(
                update={
                    "needs_review": True,
                    "review_reason": (
                        self.review_reason
                        or "model reported ambiguity or low confidence"
                    ),
                }
            )
        if self.needs_review and self.review_reason is None:
            raise ValueError("review_reason is required when needs_review is true")
        if not self.needs_review and self.review_reason is not None:
            return self.model_copy(update={"review_reason": None})
        return self


class _ModelBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    results: Annotated[list[_ModelResult], Field(min_length=1)]


Severity = Literal["info", "warning", "error", "critical"]


class RegionReviewOutcome(StrictModel):
    """One reviewed region whose fields map losslessly onto the persisted formats.

    The eight criteria, ``critical_errors`` and ``notes`` become one
    ``RegionTranslationScore``; ``disposition``, ``corrected_english``,
    ``severity``, ``category`` and ``rationale`` become one
    ``TranslationRevisionEntry`` unless the region is accepted unchanged.
    """

    region_id: NonEmptyString
    source_meaning_preserved: TranslationCriterion
    fold_type_and_direction: TranslationCriterion
    reference_point_or_edge: TranslationCriterion
    layer_repetition_and_symmetry: TranslationCriterion
    measurements_and_labels_preserved: TranslationCriterion
    terminology_consistency: TranslationCriterion
    natural_concise_english: TranslationCriterion
    safe_region_length: TranslationCriterion
    critical_errors: list[CriticalSemanticError]
    disposition: TranslationDisposition
    corrected_english: NonEmptyString | None
    severity: Severity
    category: NonEmptyString
    rationale: NonEmptyString | None
    notes: NonEmptyString | None

    @field_validator("corrected_english", "rationale", "notes", mode="before")
    @classmethod
    def blank_optional_text_is_absent(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def outcome_maps_to_a_revision(self) -> RegionReviewOutcome:
        if self.disposition == "accepted":
            if self.rationale is not None:
                raise ValueError("accepted regions record findings in notes")
            if self.severity != "info":
                raise ValueError("accepted regions must be severity info")
            return self
        if self.rationale is None:
            raise ValueError(f"{self.disposition} regions require a rationale")
        if self.disposition == "revised" and self.corrected_english is None:
            raise ValueError("revised regions require corrected English")
        if self.disposition == "false_positive" and self.corrected_english is not None:
            raise ValueError("false-positive regions must not carry corrected English")
        return self

    def failed_criteria(self) -> list[str]:
        """Return the named criteria the reviewer scored as failing."""

        return [
            name
            for name, criterion in (
                ("source meaning", self.source_meaning_preserved),
                ("fold type/direction", self.fold_type_and_direction),
                ("reference point/edge", self.reference_point_or_edge),
                ("layer/repetition/symmetry", self.layer_repetition_and_symmetry),
                ("measurements/labels", self.measurements_and_labels_preserved),
                ("terminology consistency", self.terminology_consistency),
                ("natural concise English", self.natural_concise_english),
                ("safe region length", self.safe_region_length),
            )
            if criterion.status == "fail"
        ]


class _ModelReviewBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    regions: Annotated[list[RegionReviewOutcome], Field(min_length=1)]


class TranslationReviewBatchResult(StrictModel):
    requested_region_ids: Annotated[list[NonEmptyString], Field(min_length=1)]
    outcomes: Annotated[list[RegionReviewOutcome], Field(min_length=1)]
    response_id: str | None = None
    created: int | None = None
    provenance: TranslatorProvenance
    usage: UsageMetadata | None = None
    cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None

    @model_validator(mode="after")
    def outcomes_match_request_one_to_one(self) -> TranslationReviewBatchResult:
        requested = self.requested_region_ids
        returned = [outcome.region_id for outcome in self.outcomes]
        if len(requested) != len(set(requested)):
            raise ValueError("requested region IDs must be unique")
        if returned != requested:
            missing = sorted(set(requested) - set(returned))
            extra = sorted(set(returned) - set(requested))
            details = [f"missing={missing}"] if missing else []
            if extra:
                details.append(f"extra={extra}")
            raise ValueError(
                "review outcomes do not match request: "
                + (", ".join(details) or "outcomes must keep the requested order")
            )
        return self


def _review_system_prompt(prompt_version: str) -> str:
    return (
        "Review draft English translations of Japanese origami instructions for "
        "semantic fidelity. Return exactly one region object for every supplied "
        "region_id, copied verbatim, and score every criterion as pass, fail, or "
        "not_applicable: the described action; fold type and direction (valley or "
        "mountain, toward the front or the back); the reference point, edge, or "
        "crease; layer counts, repetition, and symmetry; measurements, labels, and "
        "the listed preserve tokens; terminology matching the accepted glossary; "
        "natural concise English; and length safe for the supplied layout hint. "
        "Fluent prose is not evidence of fidelity. Report every wrong fold "
        "direction or type, wrong reference point, wrong layer or repetition count, "
        "and lost or altered measurement or label as a critical error. "
        "Set disposition=accepted only when the draft needs no change: then "
        "corrected_english and rationale must be null, severity must be info, and "
        "any remark belongs in notes. Use revised with corrected_english and a "
        "rationale for the smallest faithful correction, and copy every preserve "
        "token verbatim into corrected_english. When an item carries normalized "
        "layout geometry, keep labels and vertical or physically small regions "
        "especially compact without dropping meaning. A request may include strict "
        "vision_evidence derived only from confined region and adjacent-diagram "
        "crops. Treat it as supporting evidence, re-score the complete region "
        "yourself, and use its evidence_path only for provenance. A non-blocking "
        "textual finding may support a revised disposition; blocking or conflicting "
        "visual uncertainty must remain needs_review. Use needs_review with a "
        "rationale when the Japanese source is ambiguous or a critical error "
        "remains. Use false_positive with a rationale only when the region is not "
        "Japanese instruction text, such as a diagram artifact or OCR noise; then "
        "corrected_english must be null. Never add instructions, counts, or "
        "measurements that are absent from the Japanese source. Reason internally "
        "but do not emit analysis, deliberation, commentary, or repeated text. "
        "Emit the JSON immediately, keep rationales and notes short, and stop after "
        "exactly one object for every supplied region_id. "
        f"Prompt version: {prompt_version}."
    )


def _translation_system_prompt(prompt_version: str) -> str:
    return (
        "Translate Japanese origami instructions into concise, faithful English. "
        "Return exactly one result for each supplied region_id. Every item has a "
        "preserve_tokens list: copy each listed string verbatim into english, and "
        "never spell a numeric preserve token as a word. Preserve fold direction, "
        "layer counts, and sequence. Use only accepted glossary entries as binding. "
        "In glossary_terms, report only the exact Japanese source_term or "
        "normalized_variant used; never report an English glossary rendering. "
        "Each item may include normalized layout geometry and orientation: "
        "keep physically small or vertical labels especially compact without "
        "dropping meaning. If faithful English cannot be compact, set "
        "needs_review=true. Report ambiguity instead of guessing; any "
        "ambiguity or low confidence must set needs_review=true. Reason "
        "internally but do not emit analysis, deliberation, commentary, or "
        "repeated text. Emit the JSON immediately, use a short review reason "
        "when uncertain, and stop after exactly one result for every "
        "requested region_id. "
        f"Prompt version: {prompt_version}."
    )


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _prompt_glossary(glossary: Sequence[GlossaryEntry]) -> list[dict[str, object]]:
    return [
        {
            "source_term": entry.source_term,
            "normalized_variants": entry.normalized_variants,
            "english": entry.english,
            **(
                {"part_of_speech": entry.part_of_speech}
                if entry.part_of_speech is not None
                else {}
            ),
        }
        for entry in glossary
    ]


def _translation_request_text(request: TranslationRequest) -> str:
    request_content = request.model_dump(
        mode="json", exclude={"image_data_urls", "glossary"}
    )
    request_content["glossary"] = _prompt_glossary(request.glossary)
    return _canonical_json(request_content)


def _review_request_text(request: TranslationReviewRequest) -> str:
    request_content = request.model_dump(mode="json", exclude={"glossary"})
    request_content["glossary"] = _prompt_glossary(request.glossary)
    return _canonical_json(request_content)


def _json_schema_format(name: str, schema: Mapping[str, object]) -> dict[str, object]:
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }


def _region_bound_batch_schema(
    batch_model: type[BaseModel], *, container: str, region_ids: Sequence[str]
) -> dict[str, object]:
    """Return one batch schema bound to the exact region IDs this request asks for.

    The generic schema only declares ``region_id`` a string, so a provider that
    honours strict structured output can still answer a page-3 request with a
    neighbouring page's IDs. That answer is deterministic for a given prompt, so
    every epoch of a shared batch reproduces it and every epoch is billed.
    Binding the permitted ID set and the exact item count to the ordered request
    makes it unrepresentable before dispatch instead of after payment.

    Only keywords inside the strict structured-output subset providers actually
    accept are used: ``enum`` on ``region_id`` plus ``minItems`` and ``maxItems``
    on the batch array. Ordered ``prefixItems`` with a per-position ``const``
    would additionally pin order and forbid duplicates, but it is outside that
    subset -- a strict validator rejects the whole request on an unsupported
    keyword -- so a permutation or a duplicate drawn from the requested set
    stays representable and the runtime one-to-one gate stays the second gate.
    """

    schema = batch_model.model_json_schema()
    properties = schema["properties"]
    container_schema = properties[container]
    item_name = str(container_schema["items"]["$ref"]).rsplit("/", 1)[-1]
    defs = schema["$defs"]
    item_schema = defs[item_name]
    item_properties = item_schema["properties"]
    # At most MAX_REQUEST_ITEMS IDs, far inside every documented enum-size and
    # schema-string budget, so exactness never costs routability.
    exact_ids = list(region_ids)
    return {
        **schema,
        "$defs": {
            **defs,
            item_name: {
                **item_schema,
                "properties": {
                    **item_properties,
                    "region_id": {**item_properties["region_id"], "enum": exact_ids},
                },
            },
        },
        "properties": {
            **properties,
            container: {
                **container_schema,
                "minItems": len(exact_ids),
                "maxItems": len(exact_ids),
            },
        },
    }


def translation_context_payload(
    request: TranslationRequest, *, prompt_version: str, text: str | None = None
) -> dict[str, object]:
    """Return the exact context-bearing envelope a translation dispatch sends.

    Planning and dispatch share this builder, so a chunk sized against the
    context bound can never be assembled differently on the wire.
    """

    request_text = _translation_request_text(request) if text is None else text
    user_content: str | list[dict[str, object]]
    if request.image_data_urls:
        user_content = [{"type": "text", "text": request_text}]
        user_content.extend(
            {"type": "image_url", "image_url": {"url": image_data_url}}
            for image_data_url in request.image_data_urls
        )
    else:
        user_content = request_text
    return {
        "messages": [
            {"role": "system", "content": _translation_system_prompt(prompt_version)},
            {"role": "user", "content": user_content},
        ],
        "response_format": _json_schema_format(
            "origami_translation_batch",
            _region_bound_batch_schema(
                _ModelBatch,
                container="results",
                region_ids=[item.region_id for item in request.items],
            ),
        ),
    }


def review_context_payload(
    request: TranslationReviewRequest, *, prompt_version: str, text: str | None = None
) -> dict[str, object]:
    """Return the exact context-bearing envelope a review dispatch sends."""

    request_text = _review_request_text(request) if text is None else text
    return {
        "messages": [
            {"role": "system", "content": _review_system_prompt(prompt_version)},
            {"role": "user", "content": request_text},
        ],
        "response_format": _json_schema_format(
            "origami_translation_review",
            _region_bound_batch_schema(
                _ModelReviewBatch,
                container="regions",
                region_ids=[item.region_id for item in request.items],
            ),
        ),
    }


def translation_context_tokens(
    request: TranslationRequest, *, prompt_version: str, image_tokens: int = 0
) -> int:
    """Return the versioned planning bound for one translation request.

    No API key is required: a builder can size every chunk before deciding
    whether any network call is needed at all.
    """

    return envelope_input_tokens(
        translation_context_payload(request, prompt_version=prompt_version),
        image_tokens=image_tokens,
    )


def review_context_tokens(
    request: TranslationReviewRequest, *, prompt_version: str
) -> int:
    """Return the versioned planning bound for one semantic-review request."""

    return envelope_input_tokens(
        review_context_payload(request, prompt_version=prompt_version)
    )


#: Provider wording for a pre-generation context-length refusal. Any other 4xx
#: stays an ordinary HTTP error, so a narrower retry is never attempted for a
#: failure a smaller request cannot fix.
_CONTEXT_LENGTH_REJECTION_RE = re.compile(
    r"context[_\s-]?length|maximum context|context window|too many (?:input )?tokens"
    r"|prompt is too long|reduce the length of the messages",
    flags=re.IGNORECASE,
)


def _is_context_length_rejection(status_code: int, detail: str | None) -> bool:
    """Report a provider refusal that only a narrower request can resolve."""

    if status_code not in {400, 413, 422}:
        return False
    return (
        detail is not None and _CONTEXT_LENGTH_REJECTION_RE.search(detail) is not None
    )


class OpenRouterTranslator:
    def __init__(
        self,
        *,
        model: str,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        zdr: bool = True,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
        reasoning_capability: ModelReasoningCapability | None = None,
        request_context_limit_tokens: int | None = None,
        allow_unpriced_model: bool = False,
        price_policy: ModelPricePolicy | None = None,
        allow_image_upload: bool = False,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise TranslationConfigurationError(
                "an explicit OpenRouter model is required"
            )
        if not isinstance(prompt_version, str) or not prompt_version.strip():
            raise TranslationConfigurationError("prompt_version must not be empty")
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if api_key is None or not api_key.strip():
            raise TranslationConfigurationError("OPENROUTER_API_KEY is required")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or timeout <= 0
        ):
            raise TranslationConfigurationError("timeout must be greater than zero")
        if not isinstance(zdr, bool):
            raise TranslationConfigurationError("zdr must be a boolean")
        if (
            not isinstance(max_tokens, int)
            or isinstance(max_tokens, bool)
            or max_tokens <= 0
            or max_tokens > MAX_OUTPUT_TOKENS
        ):
            raise TranslationConfigurationError(
                f"max_tokens must be between 1 and {MAX_OUTPUT_TOKENS}"
            )
        if not isinstance(allow_unpriced_model, bool):
            raise TranslationConfigurationError(
                "allow_unpriced_model must be a boolean"
            )
        if not isinstance(allow_image_upload, bool):
            raise TranslationConfigurationError("allow_image_upload must be a boolean")
        if price_policy is not None and not isinstance(price_policy, ModelPricePolicy):
            raise TranslationConfigurationError(
                "price_policy must be a ModelPricePolicy"
            )
        if not isinstance(reasoning, ReasoningConfig):
            raise TranslationConfigurationError("reasoning must be a ReasoningConfig")
        if reasoning_capability is not None:
            if not isinstance(reasoning_capability, ModelReasoningCapability):
                raise TranslationConfigurationError(
                    "reasoning_capability must be a ModelReasoningCapability"
                )
            reasoning_capability.validate_config(reasoning)
        validate_context_limit(
            request_context_limit_tokens=request_context_limit_tokens,
            max_output_tokens=max_tokens,
        )

        resolved_price_policy = resolve_model_price_policy(
            model,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
        )

        self.model = model
        self.prompt_version = prompt_version
        self._api_key = api_key
        self._timeout = float(timeout)
        self.zdr = zdr
        self._client = client or httpx.Client(timeout=timeout)
        self._owns_client = client is None
        self.max_tokens = max_tokens
        self.reasoning = reasoning
        self.reasoning_capability = reasoning_capability
        self.request_context_limit_tokens = request_context_limit_tokens
        #: What cost estimates and the unmetered-response fallback are priced
        #: from: the explicit policy, else the project's pinned pricing.
        self.price_policy = resolved_price_policy
        #: The only routing ceiling ever sent. ``None`` means the operator asked
        #: for no ``provider.max_price``, so OpenRouter routes on its own terms.
        self.price_ceiling = price_policy
        self._monotonic = monotonic or time.perf_counter
        self.allow_image_upload = allow_image_upload
        #: Billed responses this adapter rejected on strict model content, in
        #: dispatch order. One adapter instance serves exactly one worker, so a
        #: caller drains it to attribute every paid response to its own chunk.
        self._billed_failures: list[FailedModelResponse] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def estimate_request_cost(self, request: TranslationRequest) -> float:
        """Return the reported estimate for the exact payload that would dispatch.

        The estimate is informational: it is recorded in manifests and reports and
        never rejects a request. Structural validation still runs here, so callers
        can preflight every request before any network call.
        """

        _, estimated_cost = self._prepare_request(request)
        return estimated_cost

    def drain_billed_failures(self) -> tuple[FailedModelResponse, ...]:
        """Return and clear every billed response rejected since the last drain.

        A caller drains after each dispatched chunk, so responses a fallback or
        a narrower retry absorbed are still accounted for. The adapter owns no
        page or stage identity, so only the caller can file these receipts.
        """

        drained = tuple(self._billed_failures)
        self._billed_failures.clear()
        return drained

    def translate(self, request: TranslationRequest) -> TranslationBatchResult:
        started_at = self._monotonic()
        payload_bytes, estimated_cost = self._prepare_request(request)
        body = self._post(payload_bytes)
        billed = self._billed_response(
            body, started_at=started_at, estimated_cost=estimated_cost
        )
        try:
            model_batch = self._decode_model_json(
                self._choice_content(body), _ModelBatch, "translation"
            )
            results = self._validate_and_order_results(
                request, model_batch, billed.provenance
            )
            try:
                return TranslationBatchResult(
                    requested_region_ids=[item.region_id for item in request.items],
                    results=results,
                    response_id=billed.response_id,
                    created=billed.created,
                    provenance=billed.provenance,
                    usage=billed.usage,
                    cost=billed.cost,
                    latency_seconds=billed.latency_seconds,
                )
            except ValidationError as exc:
                raise TranslationSchemaError(
                    self._sanitize(
                        f"OpenRouter response metadata failed validation: {exc}"
                    )
                ) from None
        except (TranslationProviderError, TranslationSchemaError) as exc:
            self._record_billed_failure(exc, billed)
            raise

    def _billed_response(
        self,
        body: Mapping[str, object],
        *,
        started_at: float,
        estimated_cost: float | None,
    ) -> BilledResponse:
        """Read one answered envelope's sanitized identity, provenance, and cost.

        This runs before any strict model-content validation, so the facts that
        make a paid response accountable exist whether or not the content is
        acceptable. A failure here is an envelope failure: nothing reliable was
        parsed, so nothing is attributed.
        """

        usage = self._usage(body)
        return BilledResponse(
            response_id=self._optional_str(body, "id"),
            created=self._optional_int(body, "created"),
            provenance=self._provenance(body),
            usage=usage,
            cost=self._cost(body, usage),
            estimated_cost=estimated_cost,
            latency_seconds=max(0.0, self._monotonic() - started_at),
        )

    def _record_billed_failure(
        self,
        error: TranslationProviderError | TranslationSchemaError,
        billed: BilledResponse,
    ) -> None:
        """Bind one rejected response to the envelope the provider billed for."""

        if isinstance(error, TranslationSchemaError):
            if not error.model_response:
                return
            error.attach_billed_response(billed)
        self._billed_failures.append(
            FailedModelResponse(billed=billed, reason=self._sanitize(str(error)))
        )

    def _post(self, payload_bytes: bytes) -> dict[str, object]:
        """Dispatch one prepared payload within one total wall-clock deadline."""

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        started_at = time.monotonic()
        expired = threading.Event()
        try:
            with self._client.stream(
                "POST",
                OPENROUTER_CHAT_COMPLETIONS_URL,
                headers=headers,
                content=payload_bytes,
                timeout=self._timeout,
            ) as response:
                remaining = self._timeout - (time.monotonic() - started_at)
                if remaining <= 0:
                    raise self._total_response_timeout()

                def expire_response() -> None:
                    expired.set()
                    with suppress(httpx.HTTPError, OSError):
                        response.close()

                watchdog = threading.Timer(remaining, expire_response)
                watchdog.daemon = True
                watchdog.start()
                try:
                    response.read()
                finally:
                    watchdog.cancel()
                if expired.is_set():
                    raise self._total_response_timeout()
                body = self._response_json(response)
        except TranslationTransportError:
            raise
        except httpx.HTTPError as exc:
            if expired.is_set():
                raise self._total_response_timeout() from None
            message = self._sanitize(str(exc))
            raise TranslationTransportError(
                f"OpenRouter request failed: {message}"
            ) from None

        if response.status_code < 200 or response.status_code >= 300:
            provider_detail = self._provider_error_detail(body)
            message = f"OpenRouter HTTP {response.status_code}"
            if provider_detail:
                message += f": {provider_detail}"
            if (
                provider_detail
                and "no endpoints found that satisfy the max price"
                in provider_detail.lower()
            ):
                message += (
                    (
                        ". The request sent provider.max_price "
                        f"prompt={self.price_ceiling.input_usd_per_million_tokens:g}"
                        " and completion="
                        f"{self.price_ceiling.output_usd_per_million_tokens:g}"
                        " USD per million tokens, with "
                    )
                    if self.price_ceiling is not None
                    else ". The request sent no provider.max_price ceiling, with "
                )
                message += (
                    f"provider.zdr={str(self.zdr).lower()}. Edit Advanced settings "
                    "→ OpenRouter request price ceilings, or select a model with "
                    "an eligible ZDR route"
                )
            if (
                response.status_code == 404
                and self._provider_error_message(body) == _ROUTE_UNAVAILABLE_DETAIL
            ):
                raise TranslationRouteUnavailableError(
                    response.status_code, self._sanitize(message)
                )
            if _is_context_length_rejection(response.status_code, provider_detail):
                # The provider refused the exact request before generating
                # anything, so its builder may retry narrower chunks. Nothing is
                # truncated and no generation was billed.
                raise TranslationContextError(self._sanitize(message))
            raise TranslationHTTPError(response.status_code, self._sanitize(message))
        if isinstance(body, Mapping) and body.get("error") is not None:
            detail = self._provider_error_detail(body)
            raise TranslationProviderError(
                self._sanitize(
                    f"OpenRouter provider error: {detail or 'unspecified error'}"
                )
            )
        if not isinstance(body, dict):
            raise TranslationSchemaError("OpenRouter response must be a JSON object")
        return body

    def _total_response_timeout(self) -> TranslationTransportError:
        return TranslationTransportError(
            "OpenRouter request exceeded the "
            f"{self._timeout:g}-second total response deadline"
        )

    def _chat_payload(self, context: Mapping[str, object]) -> dict[str, object]:
        """Wrap one context-bearing envelope in its routing and output settings.

        ``provider.max_price`` is sent only when the operator configured an
        explicit ceiling. Without one, no price constraint is invented here: the
        project's pinned pricing informs estimates and cost accounting, and
        OpenRouter is left free to route within the model it was given.
        """

        provider: dict[str, object] = {
            "zdr": self.zdr,
            "require_parameters": True,
            "sort": "throughput",
        }
        if self.price_ceiling is not None:
            provider["max_price"] = {
                "prompt": self.price_ceiling.input_usd_per_million_tokens,
                "completion": self.price_ceiling.output_usd_per_million_tokens,
            }
        payload: dict[str, object] = {
            "model": self.model,
            **context,
            "provider": provider,
            "max_tokens": self.max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        reasoning = self.reasoning.payload()
        if reasoning is not None:
            payload["reasoning"] = reasoning
        return payload

    def _request_payload(
        self, request: TranslationRequest, text: str
    ) -> dict[str, object]:
        return self._chat_payload(
            translation_context_payload(
                request, prompt_version=self.prompt_version, text=text
            )
        )

    def _validate_item_limits(self, request: TranslationRequest) -> None:
        if len(request.items) > MAX_REQUEST_ITEMS:
            raise TranslationConfigurationError(
                f"translation request exceeds the {MAX_REQUEST_ITEMS}-item limit"
            )
        for item in request.items:
            text_bytes = len(item.source_text.encode("utf-8"))
            if text_bytes > MAX_ITEM_TEXT_UTF8_BYTES:
                raise TranslationConfigurationError(
                    f"source text for region {item.region_id} exceeds the "
                    f"{MAX_ITEM_TEXT_UTF8_BYTES}-byte limit"
                )

    def _validate_request_text_limit(self, request_text: str) -> None:
        request_text_bytes = len(request_text.encode("utf-8"))
        if request_text_bytes > MAX_REQUEST_TEXT_UTF8_BYTES:
            raise TranslationConfigurationError(
                "serialized translation text exceeds the "
                f"{MAX_REQUEST_TEXT_UTF8_BYTES}-byte limit"
            )

    def _prepare_request(self, request: TranslationRequest) -> tuple[bytes, float]:
        if request.image_data_urls and not self.allow_image_upload:
            raise TranslationConfigurationError(
                "image uploads are disabled until a controlled vision benchmark "
                "approves the route and source packet"
            )
        self._validate_item_limits(request)
        self.reasoning.validate_output_budget(
            max_output_tokens=self.max_tokens,
            requested_regions=len(request.items),
        )
        request_text = _translation_request_text(request)
        self._validate_request_text_limit(request_text)
        payload = self._request_payload(request, request_text)
        self._enforce_context_limit(payload, len(request.items))
        payload_bytes = self._serialized_payload(payload)
        estimated_cost = self._estimated_payload_cost(payload_bytes)
        return payload_bytes, estimated_cost

    def _enforce_context_limit(
        self, payload: Mapping[str, object], regions: int
    ) -> None:
        """Refuse a planned request that cannot fit the selected context window.

        This is a planning bound, never a truncation switch: an oversized request
        is rechunked by its builder, and a one-region overflow is a configuration
        block a reviewer can inspect.
        """

        limit = self.request_context_limit_tokens
        if limit is None:
            return
        planned = envelope_input_tokens(payload)
        if planned + self.max_tokens <= limit:
            return
        raise TranslationContextError(
            f"{regions} region(s) plan {planned} input tokens plus "
            f"{self.max_tokens} output tokens, which exceeds the "
            f"{limit}-token context limit for {self.model} "
            f"({INPUT_TOKEN_ESTIMATOR_VERSION})"
        )

    def _serialized_payload(self, payload: Mapping[str, object]) -> bytes:
        return _canonical_json(payload).encode("utf-8")

    def _estimated_payload_cost(self, payload_bytes: bytes) -> float:
        input_token_upper_bound = len(payload_bytes)
        return (
            input_token_upper_bound * self.price_policy.input_usd_per_million_tokens
            + self.max_tokens * self.price_policy.output_usd_per_million_tokens
        ) / 1_000_000

    def _response_json(self, response: httpx.Response) -> object:
        try:
            return response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            if 200 <= response.status_code < 300:
                raise TranslationSchemaError(
                    "OpenRouter returned a successful HTTP response with invalid JSON"
                ) from None
            return None

    def _choice_content(self, body: dict[str, object]) -> str:
        try:
            choices = body["choices"]
            if not isinstance(choices, list) or not choices:
                raise TypeError("choices must be a non-empty array")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("choices[0] must be an object")
            finish_reason = choice["finish_reason"]
            if not isinstance(finish_reason, str):
                raise TypeError("choices[0].finish_reason must be a string")
            if finish_reason == "error":
                raise TranslationTransientProviderError(
                    "OpenRouter response did not finish successfully: "
                    "finish_reason=error"
                )
            if finish_reason == "length":
                raise TranslationLengthError(
                    "OpenRouter response did not finish successfully: "
                    "finish_reason=length"
                )
            if finish_reason != "stop":
                raise TranslationProviderError(
                    self._sanitize(
                        "OpenRouter response did not finish successfully: "
                        f"finish_reason={finish_reason}"
                    )
                )
            message = choice["message"]
            if not isinstance(message, dict):
                raise TypeError("choices[0].message must be an object")
            refusal = message.get("refusal")
            if refusal:
                raise TranslationProviderError(
                    self._sanitize(f"OpenRouter model refused the request: {refusal}")
                )
            content = message["content"]
            if not isinstance(content, str):
                raise TypeError("choices[0].message.content must be a JSON string")
        except KeyError as exc:
            raise TranslationSchemaError(
                f"OpenRouter response is missing required field: {exc.args[0]}"
            ) from None
        except TypeError as exc:
            raise TranslationSchemaError(
                f"Invalid OpenRouter response envelope: {exc}"
            ) from None
        return content

    def _decode_model_json[BatchT: BaseModel](
        self, content: str, batch_model: type[BatchT], label: str
    ) -> BatchT:
        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TranslationSchemaError(
                f"Structured {label} JSON is malformed at line {exc.lineno}, "
                f"column {exc.colno}"
            ) from None
        try:
            return batch_model.model_validate(decoded)
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(f"Structured {label} failed schema validation: {exc}")
            ) from None

    def _validate_and_order_results(
        self,
        request: TranslationRequest,
        model_batch: _ModelBatch,
        provenance: TranslatorProvenance,
    ) -> list[TranslationResult]:
        requested = {item.region_id: item for item in request.items}
        returned: dict[str, _ModelResult] = {}
        duplicates: set[str] = set()
        for result in model_batch.results:
            if result.region_id in returned:
                duplicates.add(result.region_id)
            returned[result.region_id] = result
        if duplicates:
            raise TranslationSchemaError(
                f"Structured translation contains duplicate region IDs: {sorted(duplicates)}"
            )

        missing = sorted(set(requested) - set(returned))
        extra = sorted(set(returned) - set(requested))
        if missing or extra:
            details: list[str] = []
            if missing:
                details.append(f"missing={missing}")
            if extra:
                details.append(f"extra={extra}")
            raise TranslationSchemaError(
                "Structured translation region IDs do not match request: "
                + ", ".join(details)
            )

        allowed_glossary_terms = {
            term
            for entry in request.glossary
            for term in (entry.source_term, *entry.normalized_variants)
        }
        validated: list[TranslationResult] = []
        for region_id, item in requested.items():
            result = returned[region_id]
            absent_tokens = [
                token for token in item.preserve_tokens if token not in result.english
            ]
            if absent_tokens:
                raise TranslationSchemaError(
                    f"Structured translation omitted preserve tokens for region {region_id}: "
                    f"{absent_tokens}"
                )
            unknown_glossary_terms = sorted(
                set(result.glossary_terms) - allowed_glossary_terms
            )
            try:
                result_data = result.model_dump()
                if unknown_glossary_terms:
                    result_data["glossary_terms"] = [
                        term
                        for term in result.glossary_terms
                        if term in allowed_glossary_terms
                    ]
                    result_data["needs_review"] = True
                    result_data["review_reason"] = (
                        "model reported unaccepted glossary terms: "
                        + ", ".join(unknown_glossary_terms)
                    )
                result_data["source_text"] = item.source_text
                result_data["preserve_tokens"] = item.preserve_tokens
                validated.append(
                    TranslationResult(
                        **result_data,
                        translator=provenance,
                    )
                )
            except ValidationError as exc:
                raise TranslationSchemaError(
                    self._sanitize(
                        f"Structured translation result {region_id} failed validation: {exc}"
                    )
                ) from None
        return validated

    def _provenance(self, body: Mapping[str, object]) -> TranslatorProvenance:
        resolved_model = body.get("model", self.model)
        provider = body.get("provider")
        if not isinstance(resolved_model, str) or not resolved_model:
            raise TranslationSchemaError(
                "OpenRouter response model must be a non-empty string"
            )
        if provider is not None and (not isinstance(provider, str) or not provider):
            raise TranslationSchemaError(
                "OpenRouter response provider must be a non-empty string"
            )
        return TranslatorProvenance(
            requested_model=self.model,
            resolved_model=resolved_model,
            provider=provider,
            prompt_version=self.prompt_version,
        )

    def _usage(self, body: Mapping[str, object]) -> UsageMetadata:
        raw = body.get("usage")
        if raw is None:
            return UsageMetadata(requests=1)
        if not isinstance(raw, dict):
            raise TranslationSchemaError("OpenRouter response usage must be an object")
        try:
            return UsageMetadata(
                requests=1,
                prompt_tokens=self._optional_nonnegative_int(raw, "prompt_tokens"),
                completion_tokens=self._optional_nonnegative_int(
                    raw, "completion_tokens"
                ),
                total_tokens=self._optional_nonnegative_int(raw, "total_tokens"),
                # Reported reasoning tokens only. An absent value stays unknown
                # instead of being estimated from the visible completion.
                reasoning_tokens=self._reported_reasoning_tokens(raw),
                cost=self._optional_nonnegative_number(raw, "cost"),
            )
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(f"OpenRouter usage metadata failed validation: {exc}")
            ) from None

    def _reported_reasoning_tokens(self, raw: Mapping[str, object]) -> int | None:
        details = raw.get("completion_tokens_details")
        if details is None:
            return None
        if not isinstance(details, Mapping):
            raise TranslationSchemaError(
                "OpenRouter completion_tokens_details must be an object"
            )
        return self._optional_nonnegative_int(details, "reasoning_tokens")

    def _cost(
        self, body: Mapping[str, object], usage: UsageMetadata | None
    ) -> float | None:
        """Return measured provider cost, or the priced completion as a fallback.

        Measured cost always wins. Fallback estimation prices the complete
        completion-token count -- reasoning included, because a provider bills
        reasoning as output -- at this run's output rate.
        """

        if "cost" in body:
            return self._optional_nonnegative_number(body, "cost")
        if usage is None:
            return None
        if usage.cost is not None:
            return usage.cost
        if usage.prompt_tokens is None or usage.completion_tokens is None:
            return None
        return (
            usage.prompt_tokens * self.price_policy.input_usd_per_million_tokens
            + usage.completion_tokens * self.price_policy.output_usd_per_million_tokens
        ) / 1_000_000

    @staticmethod
    def _provider_error_message(body: object) -> str | None:
        if not isinstance(body, Mapping):
            return None
        error = body.get("error")
        if isinstance(error, str):
            return error
        if not isinstance(error, Mapping):
            return None
        message = error.get("message")
        return message if isinstance(message, str) else None

    def _provider_error_detail(self, body: object) -> str | None:
        if not isinstance(body, Mapping):
            return None
        error = body.get("error")
        if isinstance(error, str):
            return error
        if not isinstance(error, Mapping):
            return None
        parts: list[str] = []
        for key in ("code", "type", "message"):
            value = error.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                parts.append(f"{key}={value}")
        return ", ".join(parts) or None

    @staticmethod
    def _optional_str(body: Mapping[str, object], key: str) -> str | None:
        value = body.get(key)
        if value is not None and not isinstance(value, str):
            raise TranslationSchemaError(f"OpenRouter response {key} must be a string")
        return value

    @staticmethod
    def _optional_int(body: Mapping[str, object], key: str) -> int | None:
        value = body.get(key)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise TranslationSchemaError(
                f"OpenRouter response {key} must be an integer"
            )
        return value

    @staticmethod
    def _optional_nonnegative_int(body: Mapping[str, object], key: str) -> int | None:
        value = body.get(key)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TranslationSchemaError(
                f"OpenRouter response {key} must be a non-negative integer"
            )
        return value

    @staticmethod
    def _optional_nonnegative_number(
        body: Mapping[str, object], key: str
    ) -> float | None:
        value = body.get(key)
        if value is None:
            return None
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise TranslationSchemaError(
                f"OpenRouter response {key} must be a finite non-negative number"
            )
        return float(value)

    def _sanitize(self, message: str) -> str:
        redacted = message.replace(self._api_key, "<redacted-api-key>")
        redacted = _BEARER_RE.sub("Bearer <redacted-api-key>", redacted)
        redacted = _IMAGE_DATA_RE.sub("<redacted-image-data>", redacted)
        return redacted[:1000]


class OpenRouterSemanticReviewer(OpenRouterTranslator):
    """Text-only semantic review reusing the translator transport and provenance.

    Review dispatch carries no image content and applies no cost ceiling: the
    conservative estimate is reported for provenance, never enforced.
    """

    def __init__(
        self,
        *,
        model: str,
        prompt_version: str = DEFAULT_REVIEW_PROMPT_VERSION,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
        zdr: bool = True,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        reasoning: ReasoningConfig = DEFAULT_REASONING_CONFIG,
        reasoning_capability: ModelReasoningCapability | None = None,
        request_context_limit_tokens: int | None = None,
        allow_unpriced_model: bool = False,
        price_policy: ModelPricePolicy | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            prompt_version=prompt_version,
            client=client,
            timeout=timeout,
            zdr=zdr,
            max_tokens=max_tokens,
            reasoning=reasoning,
            reasoning_capability=reasoning_capability,
            request_context_limit_tokens=request_context_limit_tokens,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
            allow_image_upload=False,
            monotonic=monotonic,
        )

    def translate(self, request: TranslationRequest) -> TranslationBatchResult:
        raise TranslationConfigurationError(
            "the semantic reviewer only dispatches review requests"
        )

    def estimate_review_cost(self, request: TranslationReviewRequest) -> float:
        """Return the conservative estimate for the exact dispatched review payload."""

        _, estimated_cost = self._prepare_review_request(request)
        return estimated_cost

    def review(self, request: TranslationReviewRequest) -> TranslationReviewBatchResult:
        started_at = self._monotonic()
        payload_bytes, estimated_cost = self._prepare_review_request(request)
        body = self._post(payload_bytes)
        billed = self._billed_response(
            body, started_at=started_at, estimated_cost=estimated_cost
        )
        try:
            model_batch = self._decode_model_json(
                self._choice_content(body), _ModelReviewBatch, "review"
            )
            outcomes = self._validate_and_order_outcomes(request, model_batch)
            try:
                return TranslationReviewBatchResult(
                    requested_region_ids=[item.region_id for item in request.items],
                    outcomes=outcomes,
                    response_id=billed.response_id,
                    created=billed.created,
                    provenance=billed.provenance,
                    usage=billed.usage,
                    cost=billed.cost,
                    latency_seconds=billed.latency_seconds,
                )
            except ValidationError as exc:
                raise TranslationSchemaError(
                    self._sanitize(
                        f"OpenRouter response metadata failed validation: {exc}"
                    )
                ) from None
        except (TranslationProviderError, TranslationSchemaError) as exc:
            self._record_billed_failure(exc, billed)
            raise

    def _prepare_review_request(
        self, request: TranslationReviewRequest
    ) -> tuple[bytes, float]:
        if len(request.items) > MAX_REQUEST_ITEMS:
            raise TranslationConfigurationError(
                f"review request exceeds the {MAX_REQUEST_ITEMS}-item limit"
            )
        for item in request.items:
            reviewed_bytes = len(item.source_text.encode("utf-8")) + len(
                item.draft_english.encode("utf-8")
            )
            if reviewed_bytes > MAX_ITEM_TEXT_UTF8_BYTES:
                raise TranslationConfigurationError(
                    f"reviewed text for region {item.region_id} exceeds the "
                    f"{MAX_ITEM_TEXT_UTF8_BYTES}-byte limit"
                )
        self.reasoning.validate_output_budget(
            max_output_tokens=self.max_tokens,
            requested_regions=len(request.items),
        )
        request_text = _review_request_text(request)
        if len(request_text.encode("utf-8")) > MAX_REQUEST_TEXT_UTF8_BYTES:
            raise TranslationConfigurationError(
                "serialized review text exceeds the "
                f"{MAX_REQUEST_TEXT_UTF8_BYTES}-byte limit"
            )
        payload = self._chat_payload(
            review_context_payload(
                request, prompt_version=self.prompt_version, text=request_text
            )
        )
        self._enforce_context_limit(payload, len(request.items))
        payload_bytes = self._serialized_payload(payload)
        return payload_bytes, self._estimated_payload_cost(payload_bytes)

    def _validate_and_order_outcomes(
        self,
        request: TranslationReviewRequest,
        model_batch: _ModelReviewBatch,
    ) -> list[RegionReviewOutcome]:
        requested = {item.region_id: item for item in request.items}
        returned: dict[str, RegionReviewOutcome] = {}
        duplicates: set[str] = set()
        for outcome in model_batch.regions:
            existing = returned.get(outcome.region_id)
            if existing is not None and existing != outcome:
                duplicates.add(outcome.region_id)
                continue
            returned[outcome.region_id] = outcome
        if duplicates:
            raise TranslationSchemaError(
                f"Structured review contains duplicate region IDs: {sorted(duplicates)}"
            )
        missing = sorted(set(requested) - set(returned))
        if missing:
            raise TranslationSchemaError(
                f"Structured review region IDs do not match request: missing={missing}"
            )
        for region_id, item in requested.items():
            outcome = returned[region_id]
            corrected = outcome.corrected_english
            if outcome.disposition != "accepted" or corrected is None:
                continue
            if corrected.strip() != item.draft_english.strip():
                raise TranslationSchemaError(
                    f"accepted review region changes the draft English: {region_id}"
                )
            returned[region_id] = outcome.model_copy(update={"corrected_english": None})
        blocking_vision = {
            evidence.region_id
            for evidence in request.vision_evidence
            if evidence.uncertainty == "blocking"
        }
        improperly_resolved = sorted(
            region_id
            for region_id in blocking_vision
            if returned[region_id].disposition != "needs_review"
        )
        if improperly_resolved:
            raise TranslationSchemaError(
                "blocking vision ambiguity must remain needs_review: "
                f"{improperly_resolved}"
            )
        for region_id, item in requested.items():
            corrected = returned[region_id].corrected_english
            if corrected is None:
                continue
            absent_tokens = [
                token for token in item.preserve_tokens if token not in corrected
            ]
            if absent_tokens:
                raise TranslationSchemaError(
                    "Structured review omitted preserve tokens for region "
                    f"{region_id}: {absent_tokens}"
                )
        return [returned[region_id] for region_id in requested]
