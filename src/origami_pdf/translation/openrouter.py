from __future__ import annotations

import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal, Self

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .models import (
    NonEmptyString,
    TranslationAmbiguity,
    TranslationBatchResult,
    TranslationRequest,
    TranslationResult,
    TranslatorProvenance,
    UsageMetadata,
)

OPENROUTER_CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_PROMPT_VERSION = "origami-translation-v5"
DEFAULT_OPENROUTER_MODEL = "z-ai/glm-5.2"
DEFAULT_MAX_OUTPUT_TOKENS = 8192
MAX_OUTPUT_TOKENS = 16_384
MAX_REQUEST_ITEMS = 128
MAX_ITEM_TEXT_UTF8_BYTES = 16 * 1024
MAX_REQUEST_TEXT_UTF8_BYTES = 256 * 1024
DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS = 0.10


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


class TranslationSchemaError(TranslationError):
    pass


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

    @model_validator(mode="after")
    def review_state_is_consistent(self) -> _ModelResult:
        if self.needs_review and self.review_reason is None:
            raise ValueError("review_reason is required when needs_review is true")
        if not self.needs_review and self.review_reason is not None:
            raise ValueError("review_reason must be null when needs_review is false")
        if self.ambiguities and not self.needs_review:
            raise ValueError("results with ambiguities must require review")
        if self.confidence == "low" and not self.needs_review:
            raise ValueError("low-confidence results must require review")
        return self


class _ModelBatch(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)

    results: Annotated[list[_ModelResult], Field(min_length=1)]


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
        reasoning_effort: ReasoningEffort | None = None,
        max_estimated_request_dollars: float = DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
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
        if (
            not isinstance(max_estimated_request_dollars, (int, float))
            or isinstance(max_estimated_request_dollars, bool)
            or not math.isfinite(max_estimated_request_dollars)
            or max_estimated_request_dollars <= 0
        ):
            raise TranslationConfigurationError(
                "max_estimated_request_dollars must be a finite positive number"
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
        self.max_estimated_request_dollars = float(max_estimated_request_dollars)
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
        """Return the exact conservative estimate used before dispatch."""

        _, estimated_cost = self._prepare_request(request)
        return estimated_cost

    def translate(self, request: TranslationRequest) -> TranslationBatchResult:
        started_at = self._monotonic()
        payload_bytes, _ = self._prepare_request(request)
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

        model_batch = self._parse_model_output(body)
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

    def _request_text(self, request: TranslationRequest) -> str:
        request_content = request.model_dump(
            mode="json", exclude={"image_data_urls", "glossary"}
        )
        request_content["glossary"] = [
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
            for entry in request.glossary
        ]
        return json.dumps(
            request_content,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )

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

        payload: dict[str, object] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Translate Japanese origami instructions into concise, faithful English. "
                        "Return exactly one result for each supplied region_id. Every item has a "
                        "preserve_tokens list: copy each listed string verbatim into english, and "
                        "never spell a numeric preserve token as a word. Preserve fold direction, "
                        "layer counts, and sequence. Use only accepted glossary entries as binding. "
                        "In glossary_terms, report only the exact Japanese source_term or "
                        "normalized_variant used; never report an English glossary rendering. "
                        "Report ambiguity instead of guessing; any ambiguity or low confidence "
                        "must set needs_review=true. Return only the requested JSON schema. "
                        f"Prompt version: {self.prompt_version}."
                    ),
                },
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
                    "name": "origami_translation_batch",
                    "strict": True,
                    "schema": _ModelBatch.model_json_schema(),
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
        if estimated_cost > self.max_estimated_request_dollars:
            raise TranslationConfigurationError(
                "estimated OpenRouter request cost "
                f"${estimated_cost:.6f} exceeds the configured "
                f"${self.max_estimated_request_dollars:.6f} ceiling "
                f"({len(payload_bytes)} input tokens upper-bound, "
                f"{self.max_tokens} output tokens)"
            )
        return payload_bytes, estimated_cost

    def _serialized_payload(self, payload: Mapping[str, object]) -> bytes:
        return json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")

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

    def _parse_model_output(self, body: dict[str, object]) -> _ModelBatch:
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

        try:
            decoded = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TranslationSchemaError(
                f"Structured translation JSON is malformed at line {exc.lineno}, column {exc.colno}"
            ) from None
        try:
            return _ModelBatch.model_validate(decoded)
        except ValidationError as exc:
            raise TranslationSchemaError(
                self._sanitize(
                    f"Structured translation failed schema validation: {exc}"
                )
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
            if unknown_glossary_terms:
                raise TranslationSchemaError(
                    "Structured translation reported glossary terms not present in "
                    f"the accepted request glossary for region {region_id}: "
                    f"{unknown_glossary_terms}"
                )
            try:
                result_data = result.model_dump()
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
