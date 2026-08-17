from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal, Self

import httpx
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .models import (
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
DEFAULT_MAX_OUTPUT_TOKENS = 16_384
MAX_OUTPUT_TOKENS = 128_000
MAX_REQUEST_ITEMS = 128
MAX_ITEM_TEXT_UTF8_BYTES = 16 * 1024
MAX_REQUEST_TEXT_UTF8_BYTES = 256 * 1024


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


class TranslationProviderError(TranslationError):
    pass


class TranslationLengthError(TranslationProviderError):
    """The provider explicitly stopped a response at its completion limit."""


class TranslationSchemaError(TranslationError):
    """A strict model-response schema failure.

    ``model_response`` is false only when the same exception type reports an
    invariant in already-persisted internal evidence. Those deterministic
    failures must not become retryable merely because they share this type.
    """

    def __init__(self, message: str, *, model_response: bool = True) -> None:
        self.model_response = model_response
        super().__init__(message)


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
    """Resolve the immutable pricing ceiling used for routing and estimation."""

    normalized_model = model.strip().lower()
    pinned_policy = PINNED_MODEL_PRICING.get(normalized_model)
    if pinned_policy is not None:
        if price_policy is not None:
            raise TranslationConfigurationError(
                "a custom price policy cannot override pinned model pricing"
            )
        return pinned_policy
    if not allow_unpriced_model:
        raise TranslationConfigurationError(
            "model has no pinned price metadata; explicitly allow an unpriced "
            "model and supply a price policy"
        )
    if price_policy is None:
        raise TranslationConfigurationError(
            "an explicitly allowed unpriced model requires a price policy"
        )
    return price_policy


_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", flags=re.IGNORECASE)

ReasoningEffort = Literal["max", "xhigh", "high", "medium", "low", "minimal", "none"]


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
        reasoning_effort: ReasoningEffort | None = "minimal",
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
        self.reasoning_effort = reasoning_effort
        self.price_policy = resolved_price_policy
        self._monotonic = monotonic or time.perf_counter
        self.allow_image_upload = allow_image_upload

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

    def translate(self, request: TranslationRequest) -> TranslationBatchResult:
        started_at = self._monotonic()
        payload_bytes, _ = self._prepare_request(request)
        body = self._post(payload_bytes)
        model_batch = self._decode_model_json(
            self._choice_content(body), _ModelBatch, "translation"
        )
        provenance = self._provenance(body)
        results = self._validate_and_order_results(request, model_batch, provenance)
        usage = self._usage(body)
        cost = self._cost(body, usage)
        latency_seconds = max(0.0, self._monotonic() - started_at)
        try:
            return TranslationBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                results=results,
                response_id=self._optional_str(body, "id"),
                created=self._optional_int(body, "created"),
                provenance=provenance,
                usage=usage,
                cost=cost,
                latency_seconds=latency_seconds,
            )
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(f"OpenRouter response metadata failed validation: {exc}")
            ) from None

    def _post(self, payload_bytes: bytes) -> dict[str, object]:
        """Dispatch one prepared payload and return its validated JSON envelope."""

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = self._client.post(
                OPENROUTER_CHAT_COMPLETIONS_URL,
                headers=headers,
                content=payload_bytes,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            message = self._sanitize(str(exc))
            raise TranslationTransportError(
                f"OpenRouter request failed: {message}"
            ) from None

        body = self._response_json(response)
        if response.status_code < 200 or response.status_code >= 300:
            provider_detail = self._provider_error_detail(body)
            message = f"OpenRouter HTTP {response.status_code}"
            if provider_detail:
                message += f": {provider_detail}"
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

    @staticmethod
    def _canonical_json(value: object) -> str:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    @staticmethod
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

    def _request_text(self, request: TranslationRequest) -> str:
        request_content = request.model_dump(
            mode="json", exclude={"image_data_urls", "glossary"}
        )
        request_content["glossary"] = self._prompt_glossary(request.glossary)
        return self._canonical_json(request_content)

    def _chat_payload(
        self,
        *,
        system_prompt: str,
        user_content: str | list[dict[str, object]],
        schema_name: str,
        schema: Mapping[str, object],
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "provider": {
                "zdr": self.zdr,
                "require_parameters": True,
                "sort": "throughput",
                "max_price": {
                    "prompt": self.price_policy.input_usd_per_million_tokens,
                    "completion": self.price_policy.output_usd_per_million_tokens,
                },
            },
            "max_tokens": self.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
            "temperature": 0.0,
            "stream": False,
        }
        if self.reasoning_effort is not None:
            payload["reasoning"] = {
                "effort": self.reasoning_effort,
                "exclude": True,
            }
        return payload

    def _request_payload(
        self, request: TranslationRequest, text: str
    ) -> dict[str, object]:
        user_content: str | list[dict[str, object]]
        if request.image_data_urls:
            user_content = [{"type": "text", "text": text}]
            user_content.extend(
                {"type": "image_url", "image_url": {"url": image_data_url}}
                for image_data_url in request.image_data_urls
            )
        else:
            user_content = text

        return self._chat_payload(
            system_prompt=(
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
                f"Prompt version: {self.prompt_version}."
            ),
            user_content=user_content,
            schema_name="origami_translation_batch",
            schema=_ModelBatch.model_json_schema(),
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
        request_text = self._request_text(request)
        self._validate_request_text_limit(request_text)
        payload = self._request_payload(request, request_text)
        payload_bytes = self._serialized_payload(payload)
        estimated_cost = self._estimated_payload_cost(payload_bytes)
        return payload_bytes, estimated_cost

    def _serialized_payload(self, payload: Mapping[str, object]) -> bytes:
        return self._canonical_json(payload).encode("utf-8")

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

    def _usage(self, body: Mapping[str, object]) -> UsageMetadata | None:
        raw = body.get("usage")
        if raw is None:
            return None
        if not isinstance(raw, dict):
            raise TranslationSchemaError("OpenRouter response usage must be an object")
        try:
            return UsageMetadata(
                prompt_tokens=self._optional_nonnegative_int(raw, "prompt_tokens"),
                completion_tokens=self._optional_nonnegative_int(
                    raw, "completion_tokens"
                ),
                total_tokens=self._optional_nonnegative_int(raw, "total_tokens"),
                cost=self._optional_nonnegative_number(raw, "cost"),
            )
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(f"OpenRouter usage metadata failed validation: {exc}")
            ) from None

    def _cost(
        self, body: Mapping[str, object], usage: UsageMetadata | None
    ) -> float | None:
        if "cost" in body:
            return self._optional_nonnegative_number(body, "cost")
        return usage.cost if usage is not None else None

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
        reasoning_effort: ReasoningEffort | None = "minimal",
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
            reasoning_effort=reasoning_effort,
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
        payload_bytes, _ = self._prepare_review_request(request)
        body = self._post(payload_bytes)
        model_batch = self._decode_model_json(
            self._choice_content(body), _ModelReviewBatch, "review"
        )
        provenance = self._provenance(body)
        outcomes = self._validate_and_order_outcomes(request, model_batch)
        usage = self._usage(body)
        cost = self._cost(body, usage)
        latency_seconds = max(0.0, self._monotonic() - started_at)
        try:
            return TranslationReviewBatchResult(
                requested_region_ids=[item.region_id for item in request.items],
                outcomes=outcomes,
                response_id=self._optional_str(body, "id"),
                created=self._optional_int(body, "created"),
                provenance=provenance,
                usage=usage,
                cost=cost,
                latency_seconds=latency_seconds,
            )
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(f"OpenRouter response metadata failed validation: {exc}")
            ) from None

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
        request_content = request.model_dump(mode="json", exclude={"glossary"})
        request_content["glossary"] = self._prompt_glossary(request.glossary)
        request_text = self._canonical_json(request_content)
        if len(request_text.encode("utf-8")) > MAX_REQUEST_TEXT_UTF8_BYTES:
            raise TranslationConfigurationError(
                "serialized review text exceeds the "
                f"{MAX_REQUEST_TEXT_UTF8_BYTES}-byte limit"
            )
        payload = self._chat_payload(
            system_prompt=_review_system_prompt(self.prompt_version),
            user_content=request_text,
            schema_name="origami_translation_review",
            schema=_ModelReviewBatch.model_json_schema(),
        )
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
