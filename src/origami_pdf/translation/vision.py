from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

import httpx
from dotenv import load_dotenv
from PIL import Image
from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from origami_pdf.manifest import Sha256, atomic_write_bytes, atomic_write_json
from origami_pdf.ocr import OCRPage, OCRRegion, read_ocr_page

from .models import NonEmptyString, RegionId, StrictModel
from .openrouter import (
    OPENROUTER_CHAT_COMPLETIONS_URL,
    TranslationConfigurationError,
    TranslationError,
    TranslationHTTPError,
    TranslationProviderError,
    TranslationSchemaError,
    TranslationTransportError,
)

VISION_PROMPT_VERSION = "origami-crop-vision-v2"
DEFAULT_VISION_MAX_OUTPUT_TOKENS = 1024
MAX_VISION_OUTPUT_TOKENS = 4096
MAX_CROP_AREA_RATIO = 0.70
MAX_CROP_PIXELS = 12_000_000
MAX_CROP_PNG_BYTES = 8 * 1024 * 1024
VISION_CROP_MANIFEST_NAME = "crop-manifest.json"
VISION_BENCHMARK_REPORT_NAME = "benchmark.json"
_MAX_ARTIFACT_BYTES = 32 * 1024 * 1024
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_IMAGE_DATA_RE = re.compile(
    r"data:image/(?:gif|jpeg|png|webp);base64,[A-Za-z0-9+/=_-]+",
    re.IGNORECASE,
)
_PROVIDER_ID_RE = re.compile(r"[^a-z0-9]+")
_JSON_VALUE = TypeAdapter(JsonValue)

PixelBox = tuple[int, int, int, int]
FailureType = Literal[
    "configuration", "budget", "transport", "http", "provider", "schema"
]


class VisionCandidate(StrictModel):
    """One exact provider endpoint and its dated, explicit pricing snapshot."""

    model: NonEmptyString
    provider: NonEmptyString
    endpoint_tag: NonEmptyString
    pricing_snapshot_utc: NonEmptyString
    input_usd_per_million_tokens: Annotated[
        float, Field(gt=0.0, allow_inf_nan=False)
    ]
    output_usd_per_million_tokens: Annotated[
        float, Field(gt=0.0, allow_inf_nan=False)
    ]
    internal_reasoning_usd_per_million_tokens: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ]
    image_token_model: Literal[
        "gemini3_fixed", "qwen_32px_grid", "openai56_32px_grid"
    ]
    output_token_parameter: Literal[
        "max_tokens", "max_completion_tokens"
    ] = "max_tokens"

    @model_validator(mode="after")
    def validate_route_identity(self) -> VisionCandidate:
        for field in ("model", "provider", "endpoint_tag", "pricing_snapshot_utc"):
            value = getattr(self, field)
            if value != value.strip():
                raise ValueError(f"{field} must not have surrounding whitespace")
        return self


    def predicted_image_tokens(self, width: int, height: int) -> int:
        if self.image_token_model == "gemini3_fixed":
            return 1120
        grid_tokens = math.ceil(width / 32) * math.ceil(height / 32)
        if self.image_token_model == "qwen_32px_grid":
            return max(4, grid_tokens)
        return grid_tokens

    def image_token_accounting_note(self) -> str:
        if (
            self.image_token_model == "gemini3_fixed"
            and not self.model.startswith("google/gemini-3")
        ):
            return (
                "Conservative 1120 image tokens per crop; the Gemini 3 fixed policy "
                f"is an intentionally unverified upper bound for {self.model}."
            )
        if self.image_token_model == "gemini3_fixed":
            return "Fixed 1120 image tokens per crop under the Gemini 3 route policy."
        if self.image_token_model == "qwen_32px_grid":
            return "Qwen vision tokens use max(4, ceil(width/32) * ceil(height/32))."
        return "GPT-5.6 vision tokens use ceil(width/32) * ceil(height/32) per crop."


class VisionCrop(StrictModel):
    kind: Literal["tight", "context"]
    relative_path: NonEmptyString
    pixel_box: PixelBox
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    output_width_px: Annotated[int, Field(gt=0)]
    output_height_px: Annotated[int, Field(gt=0)]
    scale_factor: Annotated[int, Field(ge=1, le=4)]
    area_ratio: Annotated[float, Field(gt=0.0, le=MAX_CROP_AREA_RATIO)]
    png_sha256: Sha256
    png_bytes: Annotated[int, Field(gt=0, le=MAX_CROP_PNG_BYTES)]
    media_type: Literal["image/png"] = "image/png"

    @model_validator(mode="after")
    def validate_geometry(self) -> VisionCrop:
        relative = PurePosixPath(self.relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("crop paths must be relative without parent traversal")
        left, top, right, bottom = self.pixel_box
        if left < 0 or top < 0 or right <= left or bottom <= top:
            raise ValueError("crop pixel_box must be a positive top-left-origin box")
        if (right - left, bottom - top) != (
            self.source_width_px,
            self.source_height_px,
        ):
            raise ValueError("source crop dimensions must equal its pixel_box")
        if (self.output_width_px, self.output_height_px) != (
            self.source_width_px * self.scale_factor,
            self.source_height_px * self.scale_factor,
        ):
            raise ValueError("output dimensions must equal integer-scaled source crop")
        if (
            self.source_width_px * self.source_height_px > MAX_CROP_PIXELS
            or self.output_width_px * self.output_height_px > MAX_CROP_PIXELS
        ):
            raise ValueError("crop exceeds pixel limit")
        return self


class VisionRegionCrops(StrictModel):
    region_id: RegionId
    source_text: str
    normalized_polygon: tuple[tuple[float, float], ...]
    tight: VisionCrop
    context: VisionCrop

    @model_validator(mode="after")
    def validate_pair(self) -> VisionRegionCrops:
        tight = self.tight.pixel_box
        context = self.context.pixel_box
        if self.tight.kind != "tight" or self.context.kind != "context":
            raise ValueError("each region requires one tight and one context crop")
        if not (
            context[0] <= tight[0]
            and context[1] <= tight[1]
            and context[2] >= tight[2]
            and context[3] >= tight[3]
            and context != tight
        ):
            raise ValueError("context crop must strictly contain the tight crop")
        return self


class VisionCropManifest(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    requested_region_ids: Annotated[list[RegionId], Field(min_length=1)]
    regions: Annotated[list[VisionRegionCrops], Field(min_length=1)]

    @model_validator(mode="after")
    def validate_coverage(self) -> VisionCropManifest:
        observed = [region.region_id for region in self.regions]
        if len(self.requested_region_ids) != len(set(self.requested_region_ids)):
            raise ValueError("requested region IDs must be unique")
        if observed != self.requested_region_ids:
            raise ValueError("crop records must exactly match requested region IDs")
        full_page = (0, 0, self.source_width_px, self.source_height_px)
        page_pixels = self.source_width_px * self.source_height_px
        for region in self.regions:
            for crop in (region.tight, region.context):
                if crop.pixel_box == full_page:
                    raise ValueError("whole-page crops are forbidden")
                expected = crop.source_width_px * crop.source_height_px / page_pixels
                if not math.isclose(
                    crop.area_ratio, expected, rel_tol=1e-12, abs_tol=1e-12
                ):
                    raise ValueError("crop area ratio does not match its pixel box")
        return self


class VisionFinding(StrictModel):
    region_id: RegionId
    observed_source: str
    is_textual: bool
    english_instruction: NonEmptyString | None
    uncertainty: Literal["none", "low", "moderate", "blocking"]
    evidence_description: NonEmptyString
    candidate_interpretations: list[NonEmptyString] | None

    @model_validator(mode="after")
    def validate_meaning(self) -> VisionFinding:
        translated = self.is_textual and self.uncertainty != "blocking"
        if translated != (self.english_instruction is not None):
            raise ValueError(
                "English is required only for non-blocking textual findings"
            )
        return self


class VisionUsage(StrictModel):
    prompt_tokens: Annotated[int, Field(ge=0)]
    completion_tokens: Annotated[int, Field(ge=0)]
    total_tokens: Annotated[int, Field(ge=0)]
    reasoning_tokens: Annotated[int, Field(ge=0)] | None = None
    cached_tokens: Annotated[int, Field(ge=0)] | None = None
    upstream_inference_cost: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ] | None = None


VisionValidationOutcome = Literal[
    "strict-schema-valid",
    "transport-error",
    "http-error",
    "provider-error",
    "invalid-response-json",
    "invalid-response-envelope",
    "malformed-structured-json",
    "structured-schema-invalid",
    "region-mismatch",
    "provider-mismatch",
]


class VisionFailureProvenance(StrictModel):
    requested_model: NonEmptyString
    resolved_model: NonEmptyString | None
    provider: NonEmptyString | None
    endpoint_tag: NonEmptyString
    zdr: bool
    usage: VisionUsage | None
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    predicted_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    predicted_vs_actual_cost: Annotated[float, Field(allow_inf_nan=False)] | None
    predicted_text_tokens: Annotated[int, Field(ge=0)]
    predicted_image_tokens: Annotated[int, Field(ge=0)]
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    prompt_version: NonEmptyString
    document_id: Sha256
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    source_text_sha256: Sha256
    tight_crop_sha256: Sha256
    context_crop_sha256: Sha256
    validation_outcome: VisionValidationOutcome


class VisionProvenance(StrictModel):
    requested_model: NonEmptyString
    resolved_model: NonEmptyString
    provider: NonEmptyString
    endpoint_tag: NonEmptyString
    zdr: bool
    usage: VisionUsage
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    predicted_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    predicted_vs_actual_cost: Annotated[float, Field(allow_inf_nan=False)]
    predicted_text_tokens: Annotated[int, Field(ge=0)]
    predicted_image_tokens: Annotated[int, Field(ge=0)]
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    prompt_version: NonEmptyString
    document_id: Sha256
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    source_text_sha256: Sha256
    tight_crop_sha256: Sha256
    context_crop_sha256: Sha256
    validation_outcome: Literal["strict-schema-valid"]


class VisionSuccess(StrictModel):
    finding: VisionFinding
    provenance: VisionProvenance


class VisionFailure(StrictModel):
    error_type: FailureType
    message: Annotated[str, Field(min_length=1, max_length=1000)]
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    observed_actual_cost: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ] | None = None
    provenance: VisionFailureProvenance | None = None
    structured_output_text: Annotated[str, Field(max_length=65_536)] | None = None
    parsed_candidate_fields: dict[str, JsonValue] | None = None


class VisionAttempt(StrictModel):
    region_id: RegionId
    requested_model: NonEmptyString
    request_sha256: Sha256
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    cache_hit: bool
    status: Literal["success", "failure"]
    success: VisionSuccess | None
    failure: VisionFailure | None

    @model_validator(mode="after")
    def validate_status(self) -> VisionAttempt:
        if self.status == "success":
            if self.success is None or self.failure is not None:
                raise ValueError("successful attempts require only success evidence")
            if self.success.finding.region_id != self.region_id:
                raise ValueError("finding region must match attempt region")
            if self.success.provenance.requested_model != self.requested_model:
                raise ValueError("provenance model must match attempt model")
        elif self.failure is None or self.success is not None or self.cache_hit:
            raise ValueError("failed attempts require only uncached failure evidence")
        if self.failure is not None and self.failure.provenance is not None:
            provenance = self.failure.provenance
            if provenance.requested_model != self.requested_model:
                raise ValueError("failure provenance model must match attempt model")
            if self.failure.latency_seconds != provenance.latency_seconds:
                raise ValueError("failure latency must match its provenance")
            if self.failure.observed_actual_cost != provenance.actual_cost:
                raise ValueError("failure cost must match its provenance")
        return self


class VisionBenchmarkReport(StrictModel):
    schema_version: Literal[2] = 2
    crop_manifest_sha256: Sha256
    prompt_version: NonEmptyString
    zdr: bool
    max_output_tokens: Annotated[int, Field(gt=0, le=MAX_VISION_OUTPUT_TOKENS)]
    max_estimated_request_dollars: Annotated[
        float, Field(gt=0.0, allow_inf_nan=False)
    ]
    max_estimated_run_dollars: Annotated[
        float, Field(gt=0.0, allow_inf_nan=False)
    ]
    image_token_accounting_notes: dict[NonEmptyString, NonEmptyString]
    candidates: Annotated[list[VisionCandidate], Field(min_length=1)]
    requested_region_ids: Annotated[list[RegionId], Field(min_length=1)]
    attempts: Annotated[list[VisionAttempt], Field(min_length=1)]
    network_requests: Annotated[int, Field(ge=0)]
    cache_hits: Annotated[int, Field(ge=0)]
    estimated_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_attempts(self) -> VisionBenchmarkReport:
        models = [candidate.model for candidate in self.candidates]
        if len(models) != len(set(models)):
            raise ValueError("candidate model names must be unique")
        if set(self.image_token_accounting_notes) != set(models):
            raise ValueError("image token accounting notes must cover every model")
        expected = [
            (model, region)
            for model in models
            for region in self.requested_region_ids
        ]
        observed = [
            (attempt.requested_model, attempt.region_id) for attempt in self.attempts
        ]
        if observed != expected:
            raise ValueError("exactly one attempt is required per model and region")
        if self.cache_hits != sum(attempt.cache_hit for attempt in self.attempts):
            raise ValueError("cache hit total is inconsistent")
        network_attempts = [
            attempt
            for attempt in self.attempts
            if (attempt.status == "success" and not attempt.cache_hit)
            or (
                attempt.failure is not None
                and attempt.failure.provenance is not None
            )
        ]
        if self.network_requests != len(network_attempts):
            raise ValueError("network request total is inconsistent")
        expected_estimate = sum(
            attempt.estimated_cost for attempt in network_attempts
        )
        if not math.isclose(
            self.estimated_network_cost,
            expected_estimate,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("estimated network cost total is inconsistent")
        billed = 0.0
        for attempt in network_attempts:
            if attempt.success is not None:
                billed += attempt.success.provenance.actual_cost
            elif (
                attempt.failure is not None
                and attempt.failure.observed_actual_cost is not None
            ):
                billed += attempt.failure.observed_actual_cost
        if not math.isclose(
            self.actual_network_cost, billed, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("actual network cost total is inconsistent")
        return self


class _VisionCacheEntry(StrictModel):
    schema_version: Literal[1] = 1
    request_sha256: Sha256
    success: VisionSuccess


class VisionReviewError(TranslationError):
    def __init__(
        self,
        error_type: FailureType,
        message: str,
        provenance: VisionFailureProvenance,
        *,
        structured_output_text: str | None = None,
        parsed_candidate_fields: dict[str, JsonValue] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type: FailureType = error_type
        self.provenance: VisionFailureProvenance = provenance
        self.structured_output_text: str | None = structured_output_text
        self.parsed_candidate_fields: dict[str, JsonValue] | None = (
            parsed_candidate_fields
        )


class OpenRouterVisionReviewer:
    """Strict OpenRouter transport accepting only manifest-verified crop pairs."""

    def __init__(
        self,
        *,
        candidate: VisionCandidate,
        zdr: bool,
        max_tokens: int,
        max_estimated_request_dollars: float,
        timeout: float,
        prompt_version: str = VISION_PROMPT_VERSION,
        client: httpx.Client | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        key = os.environ.get("OPENROUTER_API_KEY")
        if key is None or not key.strip():
            raise TranslationConfigurationError("OPENROUTER_API_KEY is required")
        if not isinstance(zdr, bool):
            raise TranslationConfigurationError("zdr must be a boolean")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not (
            1 <= max_tokens <= MAX_VISION_OUTPUT_TOKENS
        ):
            raise TranslationConfigurationError("invalid vision max_tokens")
        for name, value in (
            ("timeout", timeout),
            ("max_estimated_request_dollars", max_estimated_request_dollars),
        ):
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise TranslationConfigurationError(f"{name} must be positive")
        if not prompt_version.strip():
            raise TranslationConfigurationError("prompt_version must not be empty")
        self.candidate = candidate
        self.zdr = zdr
        self.max_tokens = max_tokens
        self.max_estimated_request_dollars = float(max_estimated_request_dollars)
        self.prompt_version = prompt_version
        self._timeout = float(timeout)
        self._key = key
        self._client = client or httpx.Client(timeout=timeout)
        self._owns_client = client is None
        self._clock = monotonic or time.perf_counter

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def prepare(
        self,
        manifest: VisionCropManifest,
        region: VisionRegionCrops,
        output_dir: Path,
    ) -> tuple[str, bytes, float, int, int]:
        tight = _verified_crop_bytes(output_dir, manifest, region.tight)
        context = _verified_crop_bytes(output_dir, manifest, region.context)
        payload = self._payload(region, tight, context)
        text_tokens, image_tokens, estimate = self._estimate(payload, region)
        key = vision_request_sha256(
            manifest,
            region,
            self.candidate,
            zdr=self.zdr,
            max_tokens=self.max_tokens,
            prompt_version=self.prompt_version,
        )
        return key, _json_bytes(payload), estimate, text_tokens, image_tokens

    def review_prepared(
        self,
        *,
        manifest: VisionCropManifest,
        region: VisionRegionCrops,
        payload_bytes: bytes,
        estimate: float,
        text_tokens: int,
        image_tokens: int,
    ) -> VisionSuccess:
        if estimate > self.max_estimated_request_dollars:
            raise TranslationConfigurationError(
                "estimated crop request cost exceeds request ceiling"
            )
        started = self._clock()
        try:
            response = self._client.post(
                OPENROUTER_CHAT_COMPLETIONS_URL,
                headers={
                    "Authorization": f"Bearer {self._key}",
                    "Content-Type": "application/json",
                    "X-OpenRouter-Metadata": "enabled",
                },
                content=payload_bytes,
                timeout=self._timeout,
            )
        except httpx.HTTPError as error:
            latency = max(0.0, self._clock() - started)
            provenance = self._failure_provenance(
                manifest,
                region,
                estimate=estimate,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                latency=latency,
                body=None,
                outcome="transport-error",
            )
            raise VisionReviewError(
                "transport",
                f"OpenRouter crop request failed: {self.sanitize(str(error))}",
                provenance,
            ) from None

        latency = max(0.0, self._clock() - started)
        try:
            body = self._response_json(response)
        except TranslationSchemaError as error:
            provenance = self._failure_provenance(
                manifest,
                region,
                estimate=estimate,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                latency=latency,
                body=None,
                outcome="invalid-response-json",
            )
            raise VisionReviewError("schema", str(error), provenance) from None

        mapped_body = body if isinstance(body, Mapping) else None
        structured_text = self._safe_structured_text(mapped_body)
        parsed_fields = self._safe_candidate_fields(structured_text)
        if not 200 <= response.status_code < 300:
            detail = self._provider_error(body)
            provenance = self._failure_provenance(
                manifest,
                region,
                estimate=estimate,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                latency=latency,
                body=mapped_body,
                outcome="http-error",
            )
            raise VisionReviewError(
                "http",
                self.sanitize(
                    f"OpenRouter HTTP {response.status_code}"
                    + (f": {detail}" if detail else "")
                ),
                provenance,
                structured_output_text=structured_text,
                parsed_candidate_fields=parsed_fields,
            )
        if mapped_body is not None and mapped_body.get("error") is not None:
            provenance = self._failure_provenance(
                manifest,
                region,
                estimate=estimate,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                latency=latency,
                body=mapped_body,
                outcome="provider-error",
            )
            raise VisionReviewError(
                "provider",
                self.sanitize(
                    f"OpenRouter provider error: {self._provider_error(body) or 'unknown'}"
                ),
                provenance,
                structured_output_text=structured_text,
                parsed_candidate_fields=parsed_fields,
            )
        if not isinstance(body, dict):
            provenance = self._failure_provenance(
                manifest,
                region,
                estimate=estimate,
                text_tokens=text_tokens,
                image_tokens=image_tokens,
                latency=latency,
                body=None,
                outcome="invalid-response-envelope",
            )
            raise VisionReviewError(
                "schema", "OpenRouter response must be a JSON object", provenance
            )

        metadata = self._failure_provenance(
            manifest,
            region,
            estimate=estimate,
            text_tokens=text_tokens,
            image_tokens=image_tokens,
            latency=latency,
            body=body,
            outcome="invalid-response-envelope",
        )
        returned_provider = metadata.provider
        if (
            returned_provider is not None
            and not _providers_equivalent(returned_provider, self.candidate.provider)
        ):
            mismatch = metadata.model_copy(
                update={"validation_outcome": "provider-mismatch"}
            )
            raise VisionReviewError(
                "schema",
                "selected provider differs from the pinned provider",
                mismatch,
                structured_output_text=structured_text,
                parsed_candidate_fields=parsed_fields,
            )
        if not self._completion_finished(body):
            invalid_completion = metadata.model_copy(
                update={"validation_outcome": "provider-error"}
            )
            raise VisionReviewError(
                "provider",
                "OpenRouter crop review did not finish successfully",
                invalid_completion,
                structured_output_text=structured_text,
                parsed_candidate_fields=parsed_fields,
            )
        if structured_text is None:
            raise VisionReviewError(
                "schema",
                "invalid OpenRouter response envelope",
                metadata,
                parsed_candidate_fields=parsed_fields,
            )
        try:
            decoded = json.loads(structured_text)
        except json.JSONDecodeError as error:
            malformed = metadata.model_copy(
                update={"validation_outcome": "malformed-structured-json"}
            )
            raise VisionReviewError(
                "schema",
                f"structured JSON is malformed at line {error.lineno}, column {error.colno}",
                malformed,
                structured_output_text=structured_text,
            ) from None
        try:
            finding = VisionFinding.model_validate(decoded)
        except ValidationError as error:
            invalid = metadata.model_copy(
                update={"validation_outcome": "structured-schema-invalid"}
            )
            raise VisionReviewError(
                "schema",
                self.sanitize(f"structured finding failed validation: {error}"),
                invalid,
                structured_output_text=structured_text,
                parsed_candidate_fields=self._candidate_fields(decoded),
            ) from None
        if finding.region_id != region.region_id:
            mismatch = metadata.model_copy(
                update={"validation_outcome": "region-mismatch"}
            )
            raise VisionReviewError(
                "schema",
                "finding region does not match request",
                mismatch,
                structured_output_text=structured_text,
                parsed_candidate_fields=self._candidate_fields(decoded),
            )
        resolved_model = metadata.resolved_model
        usage = metadata.usage
        actual_cost = metadata.actual_cost
        if (
            resolved_model is None
            or usage is None
            or actual_cost is None
        ):
            raise VisionReviewError(
                "schema",
                "response is missing required model, usage, or cost provenance",
                metadata,
                structured_output_text=structured_text,
                parsed_candidate_fields=self._candidate_fields(decoded),
            )
        provider = returned_provider or self.candidate.provider
        return VisionSuccess(
            finding=finding,
            provenance=VisionProvenance(
                requested_model=self.candidate.model,
                resolved_model=resolved_model,
                provider=provider,
                endpoint_tag=self.candidate.endpoint_tag,
                zdr=self.zdr,
                usage=usage,
                actual_cost=actual_cost,
                predicted_cost=estimate,
                predicted_vs_actual_cost=actual_cost - estimate,
                predicted_text_tokens=text_tokens,
                predicted_image_tokens=image_tokens,
                latency_seconds=latency,
                prompt_version=self.prompt_version,
                document_id=manifest.document_id,
                source_ocr_sha256=manifest.source_ocr_sha256,
                source_image_sha256=manifest.source_image_sha256,
                source_text_sha256=_sha(region.source_text.encode()),
                tight_crop_sha256=region.tight.png_sha256,
                context_crop_sha256=region.context.png_sha256,
                validation_outcome="strict-schema-valid",
            ),
        )

    def _failure_provenance(
        self,
        manifest: VisionCropManifest,
        region: VisionRegionCrops,
        *,
        estimate: float,
        text_tokens: int,
        image_tokens: int,
        latency: float,
        body: Mapping[str, object] | None,
        outcome: VisionValidationOutcome,
    ) -> VisionFailureProvenance:
        resolved = body.get("model") if body is not None else None
        if not isinstance(resolved, str) or not resolved.strip():
            resolved = None
        usage = self._safe_usage(body)
        actual_cost = self._safe_cost(body)
        return VisionFailureProvenance(
            requested_model=self.candidate.model,
            resolved_model=resolved,
            provider=self._returned_provider(body),
            endpoint_tag=self.candidate.endpoint_tag,
            zdr=self.zdr,
            usage=usage,
            actual_cost=actual_cost,
            predicted_cost=estimate,
            predicted_vs_actual_cost=(
                None if actual_cost is None else actual_cost - estimate
            ),
            predicted_text_tokens=text_tokens,
            predicted_image_tokens=image_tokens,
            latency_seconds=latency,
            prompt_version=self.prompt_version,
            document_id=manifest.document_id,
            source_ocr_sha256=manifest.source_ocr_sha256,
            source_image_sha256=manifest.source_image_sha256,
            source_text_sha256=_sha(region.source_text.encode()),
            tight_crop_sha256=region.tight.png_sha256,
            context_crop_sha256=region.context.png_sha256,
            validation_outcome=outcome,
        )

    def _safe_usage(self, body: Mapping[str, object] | None) -> VisionUsage | None:
        if body is None:
            return None
        try:
            return self._usage(body)
        except (TranslationSchemaError, ValidationError):
            return None

    def _safe_cost(self, body: Mapping[str, object] | None) -> float | None:
        if body is None:
            return None
        try:
            return self._cost(body)
        except TranslationSchemaError:
            return None

    def _returned_provider(self, body: Mapping[str, object] | None) -> str | None:
        if body is None:
            return None
        metadata = body.get("openrouter_metadata")
        if isinstance(metadata, Mapping):
            endpoints = metadata.get("endpoints")
            available = (
                endpoints.get("available") if isinstance(endpoints, Mapping) else None
            )
            if isinstance(available, list):
                for endpoint in available:
                    if (
                        isinstance(endpoint, Mapping)
                        and endpoint.get("selected") is True
                        and isinstance(endpoint.get("provider"), str)
                        and endpoint.get("provider")
                    ):
                        return str(endpoint["provider"])
        provider = body.get("provider")
        return provider if isinstance(provider, str) and provider.strip() else None

    @staticmethod
    def _safe_structured_text(body: Mapping[str, object] | None) -> str | None:
        if body is None:
            return None
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            return None
        choice = choices[0]
        if not isinstance(choice, Mapping):
            return None
        message = choice.get("message")
        if not isinstance(message, Mapping):
            return None
        content = message.get("content")
        if not isinstance(content, str) or len(content) > 65_536:
            return None
        return content

    @staticmethod
    def _completion_finished(body: Mapping[str, object]) -> bool:
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            return False
        choice = choices[0]
        if not isinstance(choice, Mapping) or choice.get("finish_reason") != "stop":
            return False
        message = choice.get("message")
        return isinstance(message, Mapping) and not bool(message.get("refusal"))

    def _safe_candidate_fields(
        self, structured_text: str | None
    ) -> dict[str, JsonValue] | None:
        if structured_text is None:
            return None
        try:
            decoded = json.loads(structured_text)
        except json.JSONDecodeError:
            return None
        return self._candidate_fields(decoded)

    @staticmethod
    def _candidate_fields(decoded: object) -> dict[str, JsonValue] | None:
        if not isinstance(decoded, dict):
            return None
        allowed = {
            "region_id",
            "observed_source",
            "is_textual",
            "english_instruction",
            "uncertainty",
            "evidence_description",
            "candidate_interpretations",
        }
        try:
            return {
                key: _JSON_VALUE.validate_python(decoded[key])
                for key in allowed
                if key in decoded
            }
        except ValidationError:
            return None

    def _payload(
        self, region: VisionRegionCrops, tight: bytes, context: bytes
    ) -> dict[str, object]:
        user_text = json.dumps(
            {
                "region_id": region.region_id,
                "ocr_source_text": region.source_text,
                "crop_order": ["tight", "upward_biased_context"],
            },
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        payload: dict[str, object] = {
            "model": self.candidate.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Review only the two supplied origami-page crops. The first is the "
                        "exact OCR region and the second is upward-biased context. Transcribe "
                        "only visible evidence and never infer hidden page content. A pure "
                        "diagram marker, symbol, number label, or other non-instructional mark "
                        "must set is_textual=false and english_instruction=null. A crop mixing "
                        "a marker with instructional words must set is_textual=true, translate "
                        "the words when uncertainty is not blocking, and describe the marker "
                        "separately in evidence_description. Return only the strict schema. "
                        f"Prompt version: {self.prompt_version}."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": _data_url(tight)}},
                        {"type": "image_url", "image_url": {"url": _data_url(context)}},
                    ],
                },
            ],
            "provider": {
                "only": [self.candidate.provider],
                "allow_fallbacks": False,
                "zdr": self.zdr,
                "require_parameters": True,
                "max_price": {
                    "prompt": self.candidate.input_usd_per_million_tokens,
                    "completion": self.candidate.output_usd_per_million_tokens,
                },
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "origami_crop_vision_finding",
                    "strict": True,
                    "schema": VisionFinding.model_json_schema(),
                },
            },
            "temperature": 0.0,
            "stream": False,
        }
        payload[self.candidate.output_token_parameter] = self.max_tokens
        return payload

    def _estimate(
        self, payload: Mapping[str, object], region: VisionRegionCrops
    ) -> tuple[int, int, float]:
        # One UTF-8 byte per text token is a conservative upper bound. Base64 is
        # excluded: vision inputs are billed as provider image tokens, not bytes.
        stripped = json.loads(json.dumps(payload, ensure_ascii=False))
        for part in stripped["messages"][1]["content"]:
            if part.get("type") == "image_url":
                part["image_url"]["url"] = ""
        text_tokens = len(_json_bytes(stripped))
        image_tokens = sum(
            self.candidate.predicted_image_tokens(
                crop.output_width_px, crop.output_height_px
            )
            for crop in (region.tight, region.context)
        )
        completion_rate = max(
            self.candidate.output_usd_per_million_tokens,
            self.candidate.internal_reasoning_usd_per_million_tokens,
        )
        estimate = (
            (text_tokens + image_tokens)
            * self.candidate.input_usd_per_million_tokens
            + self.max_tokens * completion_rate
        ) / 1_000_000
        return text_tokens, image_tokens, estimate

    @staticmethod
    def _response_json(response: httpx.Response) -> object:
        try:
            return response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            if 200 <= response.status_code < 300:
                raise TranslationSchemaError("successful response contained invalid JSON")
            return None


    @staticmethod
    def _usage(body: Mapping[str, object]) -> VisionUsage:
        raw = body.get("usage")
        if not isinstance(raw, Mapping):
            raise TranslationSchemaError("response usage must be an object")
        completion_details = raw.get("completion_tokens_details")
        prompt_details = raw.get("prompt_tokens_details")
        cost_details = raw.get("cost_details")
        return VisionUsage(
            prompt_tokens=_nonnegative(raw, "prompt_tokens"),
            completion_tokens=_nonnegative(raw, "completion_tokens"),
            total_tokens=_nonnegative(raw, "total_tokens"),
            reasoning_tokens=_nested_nonnegative(completion_details, "reasoning_tokens"),
            cached_tokens=_nested_nonnegative(prompt_details, "cached_tokens"),
            upstream_inference_cost=_nested_cost(
                cost_details, "upstream_inference_cost"
            ),
        )

    @staticmethod
    def _cost(body: Mapping[str, object]) -> float:
        value = body.get("cost")
        usage = body.get("usage")
        if value is None and isinstance(usage, Mapping):
            value = usage.get("cost")
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise TranslationSchemaError("response must include actual cost")
        return float(value)


    @staticmethod
    def _provider_error(body: object) -> str | None:
        if not isinstance(body, Mapping):
            return None
        error = body.get("error")
        if isinstance(error, str):
            return "redacted provider error"
        if not isinstance(error, Mapping):
            return None
        parts = []
        for key in ("code", "type"):
            value = error.get(key)
            if isinstance(value, (str, int)) and not isinstance(value, bool):
                parts.append(f"{key}={value}")
        return ", ".join(parts) or None

    def sanitize(self, message: str) -> str:
        result = message.replace(self._key, "<redacted-api-key>")
        result = _BEARER_RE.sub("Bearer <redacted-api-key>", result)
        result = _IMAGE_DATA_RE.sub("<redacted-image-data>", result)
        return result[:1000]


def create_vision_crop_manifest(
    ocr_json: Path,
    source_image: Path,
    region_ids: Sequence[str],
    output_dir: Path,
    *,
    page_index: int,
) -> VisionCropManifest:
    """Create deterministic tight and upward-biased crop sidecars."""

    requested = list(region_ids)
    if not requested or any(not value.strip() for value in requested):
        raise ValueError("at least one non-empty region ID is required")
    if len(requested) != len(set(requested)):
        raise ValueError("region IDs must be unique")
    page = read_ocr_page(ocr_json)
    if page.page_index != page_index:
        raise ValueError("explicit page index does not match OCR artifact")
    ocr_hash = _sha_path(ocr_json)
    image_hash = _sha_path(source_image)
    if page.source_image_sha256 != image_hash:
        raise ValueError("source image SHA-256 does not match OCR artifact")
    regions = {region.region_id: region for region in page.regions}
    missing = sorted(set(requested) - set(regions))
    if missing:
        raise ValueError(f"requested OCR region IDs are missing: {missing}")
    destination = Path(output_dir)
    records = []
    with Image.open(source_image) as image:
        image.load()
        if image.size != (page.width_px, page.height_px):
            raise ValueError("source image dimensions do not match OCR artifact")
        for index, region_id in enumerate(requested):
            region = regions[region_id]
            stem = f"r{index + 1:04d}-{_sha(region_id.encode())[:12]}"
            tight_box = _tight_box(region, page)
            records.append(
                VisionRegionCrops(
                    region_id=region_id,
                    source_text=region.text,
                    normalized_polygon=region.polygon,
                    tight=_write_crop(
                        image,
                        destination,
                        f"crops/{stem}.tight.png",
                        "tight",
                        tight_box,
                        page,
                    ),
                    context=_write_crop(
                        image,
                        destination,
                        f"crops/{stem}.context.png",
                        "context",
                        _context_box(tight_box, page),
                        page,
                    ),
                )
            )
    if _sha_path(source_image) != image_hash or _sha_path(ocr_json) != ocr_hash:
        raise ValueError("source image or OCR artifact changed during cropping")
    manifest = VisionCropManifest(
        document_id=page.document_id,
        source_ocr_sha256=ocr_hash,
        source_image_sha256=image_hash,
        page_index=page.page_index,
        source_width_px=page.width_px,
        source_height_px=page.height_px,
        requested_region_ids=requested,
        regions=records,
    )
    atomic_write_json(destination / VISION_CROP_MANIFEST_NAME, manifest)
    return manifest


def vision_request_sha256(
    manifest: VisionCropManifest,
    region: VisionRegionCrops,
    candidate: VisionCandidate,
    *,
    zdr: bool,
    max_tokens: int,
    prompt_version: str,
) -> str:
    return _sha(
        _json_bytes(
            {
                "candidate": candidate.model_dump(mode="json"),
                "document_id": manifest.document_id,
                "source_ocr_sha256": manifest.source_ocr_sha256,
                "source_image_sha256": manifest.source_image_sha256,
                "region_id": region.region_id,
                "source_text": region.source_text,
                "tight_crop_sha256": region.tight.png_sha256,
                "context_crop_sha256": region.context.png_sha256,
                "routing": {
                    "only": [candidate.provider],
                    "allow_fallbacks": False,
                    "require_parameters": True,
                    "zdr": zdr,
                },
                "max_tokens": max_tokens,
                "prompt_version": prompt_version,
            }
        )
    )


def benchmark_vision_crops(
    ocr_json: Path,
    source_image: Path,
    region_ids: Sequence[str],
    candidates: Sequence[VisionCandidate],
    output_dir: Path,
    *,
    page_index: int,
    zdr: bool,
    max_output_tokens: int,
    max_estimated_request_dollars: float,
    max_estimated_run_dollars: float,
    timeout: float,
    prompt_version: str = VISION_PROMPT_VERSION,
    client_factory: Callable[[VisionCandidate], httpx.Client] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> VisionBenchmarkReport:
    candidate_list = list(candidates)
    if not candidate_list or len({item.model for item in candidate_list}) != len(
        candidate_list
    ):
        raise ValueError("explicit candidate model names must be non-empty and unique")
    if (
        not isinstance(max_estimated_run_dollars, (int, float))
        or isinstance(max_estimated_run_dollars, bool)
        or not math.isfinite(max_estimated_run_dollars)
        or max_estimated_run_dollars <= 0
    ):
        raise ValueError("max estimated run dollars must be positive")
    destination = Path(output_dir)
    manifest = create_vision_crop_manifest(
        ocr_json, source_image, region_ids, destination, page_index=page_index
    )
    manifest_hash = _sha_path(destination / VISION_CROP_MANIFEST_NAME)
    load_dotenv(override=False)
    jobs = []
    reviewers = []
    try:
        for candidate in candidate_list:
            reviewer = OpenRouterVisionReviewer(
                candidate=candidate,
                zdr=zdr,
                max_tokens=max_output_tokens,
                max_estimated_request_dollars=max_estimated_request_dollars,
                timeout=timeout,
                prompt_version=prompt_version,
                client=client_factory(candidate) if client_factory else None,
                monotonic=monotonic,
            )
            reviewers.append(reviewer)
            for region in manifest.regions:
                key, payload, estimate, text_tokens, image_tokens = reviewer.prepare(
                    manifest, region, destination
                )
                jobs.append(
                    (
                        candidate,
                        region,
                        reviewer,
                        key,
                        payload,
                        estimate,
                        text_tokens,
                        image_tokens,
                        _cached(
                            destination,
                            key,
                            candidate=candidate,
                            region=region,
                            manifest=manifest,
                            prompt_version=prompt_version,
                            zdr=zdr,
                        ),
                    )
                )
        misses = [job for job in jobs if job[-1] is None]
        run_blocked = sum(job[5] for job in misses) > max_estimated_run_dollars
        attempts = []
        network_requests = 0
        estimated_network_cost = 0.0
        actual_network_cost = 0.0
        actual_blocked = False
        for candidate, region, reviewer, key, payload, estimate, text_tokens, image_tokens, cached in jobs:
            if cached is not None:
                attempts.append(_success_attempt(candidate, region, key, estimate, cached, True))
                continue
            if estimate > max_estimated_request_dollars or run_blocked or actual_blocked:
                reason = (
                    "estimated request cost exceeds request ceiling"
                    if estimate > max_estimated_request_dollars
                    else "estimated uncached requests exceed run ceiling"
                    if run_blocked
                    else "actual run ceiling was already reached"
                )
                attempts.append(_failure_attempt(candidate, region, key, estimate, "budget", reason))
                continue
            network_requests += 1
            estimated_network_cost += estimate
            try:
                success = reviewer.review_prepared(
                    manifest=manifest,
                    region=region,
                    payload_bytes=payload,
                    estimate=estimate,
                    text_tokens=text_tokens,
                    image_tokens=image_tokens,
                )
                cost = success.provenance.actual_cost
                actual_network_cost += cost
                if (
                    cost > max_estimated_request_dollars
                    or actual_network_cost > max_estimated_run_dollars
                ):
                    actual_blocked = actual_network_cost > max_estimated_run_dollars
                    attempts.append(
                        _failure_attempt(
                            candidate,
                            region,
                            key,
                            estimate,
                            "budget",
                            "actual response cost exceeds configured ceiling",
                            provenance=_failure_provenance_from_success(success),
                            parsed_candidate_fields=json.loads(
                                success.finding.model_dump_json()
                            ),
                        )
                    )
                    continue
                _write_cache(destination, key, success)
                attempts.append(
                    _success_attempt(
                        candidate, region, key, estimate, success, False
                    )
                )
            except VisionReviewError as error:
                billed_cost = error.provenance.actual_cost
                if billed_cost is not None:
                    actual_network_cost += billed_cost
                    if actual_network_cost > max_estimated_run_dollars:
                        actual_blocked = True
                attempts.append(
                    _failure_attempt(
                        candidate,
                        region,
                        key,
                        estimate,
                        error.error_type,
                        reviewer.sanitize(str(error)),
                        provenance=error.provenance,
                        structured_output_text=error.structured_output_text,
                        parsed_candidate_fields=error.parsed_candidate_fields,
                    )
                )
            except TranslationError as error:
                attempts.append(
                    _failure_attempt(
                        candidate,
                        region,
                        key,
                        estimate,
                        _error_type(error),
                        reviewer.sanitize(str(error)),
                    )
                )
        report = VisionBenchmarkReport(
            crop_manifest_sha256=manifest_hash,
            prompt_version=prompt_version,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            image_token_accounting_notes={
                candidate.model: candidate.image_token_accounting_note()
                for candidate in candidate_list
            },
            max_estimated_request_dollars=max_estimated_request_dollars,
            max_estimated_run_dollars=max_estimated_run_dollars,
            candidates=candidate_list,
            requested_region_ids=manifest.requested_region_ids,
            attempts=attempts,
            network_requests=network_requests,
            cache_hits=sum(item.cache_hit for item in attempts),
            estimated_network_cost=estimated_network_cost,
            actual_network_cost=actual_network_cost,
        )
        atomic_write_json(destination / VISION_BENCHMARK_REPORT_NAME, report)
        if _sha_path(source_image) != manifest.source_image_sha256:
            raise ValueError("source image changed during benchmark")
        if _sha_path(ocr_json) != manifest.source_ocr_sha256:
            raise ValueError("OCR artifact changed during benchmark")
        return report
    finally:
        for reviewer in reviewers:
            reviewer.close()


def read_vision_crop_manifest(path: Path) -> VisionCropManifest:
    return VisionCropManifest.model_validate_json(_read(path))


def read_vision_benchmark_report(path: Path) -> VisionBenchmarkReport:
    return VisionBenchmarkReport.model_validate_json(_read(path))


def _tight_box(region: OCRRegion, page: OCRPage) -> PixelBox:
    xs = [point[0] for point in region.polygon]
    ys = [point[1] for point in region.polygon]
    left = max(0, min(page.width_px - 1, _pixel_floor(min(xs), page.width_px)))
    top = max(0, min(page.height_px - 1, _pixel_floor(min(ys), page.height_px)))
    right = max(left + 1, min(page.width_px, _pixel_ceil(max(xs), page.width_px)))
    bottom = max(
        top + 1, min(page.height_px, _pixel_ceil(max(ys), page.height_px))
    )
    return left, top, right, bottom


def _pixel_floor(normalized: float, extent: int) -> int:
    scaled = normalized * extent
    nearest = round(scaled)
    return int(nearest) if math.isclose(scaled, nearest, abs_tol=1e-9) else math.floor(scaled)


def _pixel_ceil(normalized: float, extent: int) -> int:
    scaled = normalized * extent
    nearest = round(scaled)
    return int(nearest) if math.isclose(scaled, nearest, abs_tol=1e-9) else math.ceil(scaled)


def _context_box(tight: PixelBox, page: OCRPage) -> PixelBox:
    left, top, right, bottom = tight
    width, height = right - left, bottom - top
    result = (
        max(0, left - max(24, math.ceil(width * 1.25))),
        max(0, top - max(48, math.ceil(height * 4))),
        min(page.width_px, right + max(24, math.ceil(width * 1.25))),
        min(page.height_px, bottom + max(24, math.ceil(height * 1.5))),
    )
    if result == tight:
        raise ValueError("source page has no room for a context crop")
    return result


def _write_crop(
    image: Image.Image,
    output: Path,
    relative: str,
    kind: Literal["tight", "context"],
    box: PixelBox,
    page: OCRPage,
) -> VisionCrop:
    if box == (0, 0, page.width_px, page.height_px):
        raise ValueError("whole-page crop upload is forbidden")
    width, height = box[2] - box[0], box[3] - box[1]
    ratio = width * height / (page.width_px * page.height_px)
    if ratio > MAX_CROP_AREA_RATIO or width * height > MAX_CROP_PIXELS:
        raise ValueError("crop exceeds privacy size guard")
    target, cap = (256, 4) if kind == "tight" else (384, 3)
    scale = max(1, min(cap, math.ceil(target / min(width, height))))
    while scale > 1 and width * height * scale * scale > MAX_CROP_PIXELS:
        scale -= 1
    cropped = image.crop(box)
    if scale > 1:
        cropped = cropped.resize(
            (width * scale, height * scale), Image.Resampling.LANCZOS
        )
    buffer = io.BytesIO()
    cropped.save(buffer, format="PNG", compress_level=9, optimize=False)
    data = buffer.getvalue()
    if len(data) > MAX_CROP_PNG_BYTES:
        raise ValueError("crop exceeds encoded byte guard")
    atomic_write_bytes(output / relative, data)
    return VisionCrop(
        kind=kind,
        relative_path=relative,
        pixel_box=box,
        source_width_px=width,
        source_height_px=height,
        output_width_px=width * scale,
        output_height_px=height * scale,
        scale_factor=scale,
        area_ratio=ratio,
        png_sha256=_sha(data),
        png_bytes=len(data),
    )


def _verified_crop_bytes(
    output: Path, manifest: VisionCropManifest, crop: VisionCrop
) -> bytes:
    root = output.resolve(strict=True)
    path = (output / crop.relative_path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise TranslationConfigurationError("crop path escapes output directory")
    data = _read(path, MAX_CROP_PNG_BYTES)
    if len(data) != crop.png_bytes or _sha(data) != crop.png_sha256:
        raise TranslationConfigurationError("crop bytes do not match manifest")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (
            crop.output_width_px,
            crop.output_height_px,
        ):
            raise TranslationConfigurationError("crop image does not match manifest")
    if crop.pixel_box == (0, 0, manifest.source_width_px, manifest.source_height_px):
        raise TranslationConfigurationError("whole-page uploads are forbidden")
    return data


def _success_attempt(
    candidate: VisionCandidate,
    region: VisionRegionCrops,
    key: str,
    estimate: float,
    success: VisionSuccess,
    cache_hit: bool,
) -> VisionAttempt:
    return VisionAttempt(
        region_id=region.region_id,
        requested_model=candidate.model,
        request_sha256=key,
        estimated_cost=estimate,
        cache_hit=cache_hit,
        status="success",
        success=success,
        failure=None,
    )


def _failure_attempt(
    candidate: VisionCandidate,
    region: VisionRegionCrops,
    key: str,
    estimate: float,
    error_type: FailureType,
    message: str,
    latency: float | None = None,
    cost: float | None = None,
    *,
    provenance: VisionFailureProvenance | None = None,
    structured_output_text: str | None = None,
    parsed_candidate_fields: dict[str, JsonValue] | None = None,
) -> VisionAttempt:
    if provenance is not None:
        latency = provenance.latency_seconds
        cost = provenance.actual_cost
    return VisionAttempt(
        region_id=region.region_id,
        requested_model=candidate.model,
        request_sha256=key,
        estimated_cost=estimate,
        cache_hit=False,
        status="failure",
        success=None,
        failure=VisionFailure(
            error_type=error_type,
            message=message[:1000],
            latency_seconds=latency,
            observed_actual_cost=cost,
            provenance=provenance,
            structured_output_text=structured_output_text,
            parsed_candidate_fields=parsed_candidate_fields,
        ),
    )


def _failure_provenance_from_success(
    success: VisionSuccess,
) -> VisionFailureProvenance:
    return VisionFailureProvenance.model_validate(
        success.provenance.model_dump(mode="python")
    )


def _cached(
    output: Path,
    key: str,
    *,
    candidate: VisionCandidate,
    region: VisionRegionCrops,
    manifest: VisionCropManifest,
    prompt_version: str,
    zdr: bool,
) -> VisionSuccess | None:
    path = output / "cache" / f"{key}.json"
    if not path.is_file():
        return None
    try:
        entry = _VisionCacheEntry.model_validate_json(_read(path))
    except (OSError, ValueError):
        return None
    if entry.request_sha256 != key:
        return None
    success = entry.success
    provenance = success.provenance
    if (
        success.finding.region_id != region.region_id
        or provenance.requested_model != candidate.model
        or not _providers_equivalent(provenance.provider, candidate.provider)
        or provenance.endpoint_tag != candidate.endpoint_tag
        or provenance.zdr != zdr
        or provenance.prompt_version != prompt_version
        or provenance.document_id != manifest.document_id
        or provenance.source_ocr_sha256 != manifest.source_ocr_sha256
        or provenance.source_image_sha256 != manifest.source_image_sha256
        or provenance.source_text_sha256 != _sha(region.source_text.encode())
        or provenance.tight_crop_sha256 != region.tight.png_sha256
        or provenance.context_crop_sha256 != region.context.png_sha256
    ):
        return None
    return success


def _write_cache(output: Path, key: str, success: VisionSuccess) -> None:
    atomic_write_json(
        output / "cache" / f"{key}.json",
        _VisionCacheEntry(request_sha256=key, success=success),
    )


def _providers_equivalent(returned: str, requested: str) -> bool:
    def normalized_prefix(value: str) -> str:
        prefix, _, _ = value.casefold().partition("/")
        return _PROVIDER_ID_RE.sub("", prefix)

    return normalized_prefix(returned) == normalized_prefix(requested)


def _error_type(error: TranslationError) -> FailureType:
    if isinstance(error, TranslationConfigurationError):
        return "configuration"
    if isinstance(error, TranslationTransportError):
        return "transport"
    if isinstance(error, TranslationHTTPError):
        return "http"
    if isinstance(error, TranslationProviderError):
        return "provider"
    return "schema"


def _nonnegative(value: Mapping[str, object], key: str) -> int:
    item = value.get(key)
    if not isinstance(item, int) or isinstance(item, bool) or item < 0:
        raise TranslationSchemaError(f"usage {key} must be non-negative integer")
    return item


def _nested_nonnegative(value: object, key: str) -> int | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TranslationSchemaError("usage token details must be an object")
    item = value.get(key)
    if item is None:
        return None
    if not isinstance(item, int) or isinstance(item, bool) or item < 0:
        raise TranslationSchemaError(f"usage {key} must be non-negative integer")
    return item


def _nested_cost(value: object, key: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TranslationSchemaError("usage cost details must be an object")
    item = value.get(key)
    if item is None:
        return None
    if (
        not isinstance(item, (int, float))
        or isinstance(item, bool)
        or not math.isfinite(item)
        or item < 0
    ):
        raise TranslationSchemaError(f"usage {key} must be non-negative number")
    return float(item)


def _data_url(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _json_bytes(value: Mapping[str, object]) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: Path, maximum: int = _MAX_ARTIFACT_BYTES) -> bytes:
    with Path(path).open("rb") as stream:
        data = stream.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError(f"artifact exceeds {maximum}-byte limit")
    return data
