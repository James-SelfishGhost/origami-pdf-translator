from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import tempfile
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal, Self

import httpx
from dotenv import load_dotenv
from PIL import Image
from PIL import __version__ as PILLOW_VERSION
from pydantic import Field, ValidationError, field_validator, model_validator

from origami_pdf.manifest import Sha256, atomic_write_bytes, atomic_write_json
from origami_pdf.ocr.benchmark import canonicalize_text, polygon_iou
from origami_pdf.ocr.models import Orientation, Polygon, canonicalize_polygon

from .models import NonEmptyString, StrictModel
from .openrouter import (
    OPENROUTER_CHAT_COMPLETIONS_URL,
    TranslationConfigurationError,
    TranslationError,
    TranslationSchemaError,
)
from .vision import VisionCandidate, VisionUsage

MAX_PAGE_VISION_OUTPUT_TOKENS = 32_768
PAGE_VISION_PROMPT_VERSION = "origami-full-page-observation-v3"
PAGE_VISION_RESPONSE_SCHEMA_VERSION = "vision-page-observation-v5"
PAGE_VISION_TRUTH_SCHEMA_VERSION = "vision-page-truth-v1"
PAGE_VISION_SCORING_VERSION = "vision-page-scoring-v1"
PAGE_VISION_MANIFEST_NAME = "manifest.json"
PAGE_VISION_REPORT_NAME = "report.json"
PAGE_VISION_GATE_NAME = "gate.decision.json"
PAGE_VISION_GATE_TEMPLATE_NAME = "gate.template.json"
PAGE_VISION_INPUT_NAME = "input.image.json"
PAGE_VISION_BENCHMARK_PAGE_INDEXES = (0, 7, 8, 9, 12, 28, 73, 80, 111)
MAX_PAGE_VISION_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_PAGE_VISION_SOURCE_BYTES = 256 * 1024 * 1024
MAX_PAGE_VISION_REGIONS = 1024

VisionUploadScope = Literal["none", "crops", "crops_and_full_pages"]
VisionInputMode = Literal["crops", "adaptive", "full_page_benchmark"]
FailureType = Literal["configuration", "transport", "http", "provider", "schema"]
ValidationOutcome = Literal[
    "strict-schema-valid",
    "transport-error",
    "http-error",
    "provider-error",
    "invalid-response-json",
    "invalid-response-envelope",
    "malformed-structured-json",
    "structured-schema-invalid",
    "identity-mismatch",
    "provider-mismatch",
    "model-mismatch",
]
ProtectedTokenKind = Literal[
    "measurement",
    "latin_label",
    "diagram_reference",
    "standalone_step_number",
    "fold_direction",
    "paper_name",
]
HardCaseName = Literal["page_8_in", "page_29_paper_name", "page_112_diagram_marker"]
GateDisposition = Literal["pass", "fail"]

_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_IMAGE_DATA_RE = re.compile(
    r"data:image/(?:gif|jpeg|png|webp);base64,[A-Za-z0-9+/=_-]+",
    re.IGNORECASE,
)
_PROVIDER_ID_RE = re.compile(r"[^a-z0-9]+")
_FULL_PAGE_POLYGON: Polygon = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))


def _json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path, maximum: int = MAX_PAGE_VISION_ARTIFACT_BYTES) -> bytes:
    with Path(path).open("rb") as stream:
        payload = stream.read(maximum + 1)
    if len(payload) > maximum:
        raise ValueError(f"artifact exceeds {maximum} bytes: {path}")
    return payload


def _relative(value: str, label: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError(f"{label} must be a canonical relative path")
    return value


def _aware(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{label} must be timezone-aware")
    return value


def _polygon(value: Polygon) -> Polygon:
    if len(value) > 64:
        raise ValueError("polygon may contain at most 64 points")
    return canonicalize_polygon(value)


class PageVisionPreparationPolicy(StrictModel):
    schema_version: Literal[1] = 1
    policy_version: Literal["full-page-png-lanczos-v1"] = "full-page-png-lanczos-v1"
    max_pixels: Annotated[int, Field(ge=1_000_000, le=100_000_000)] = 20_000_000
    max_png_bytes: Annotated[int, Field(ge=262_144, le=33_554_432)] = 8_388_608
    minimum_width_px: Annotated[int, Field(ge=256, le=8192)] = 768
    minimum_height_px: Annotated[int, Field(ge=256, le=8192)] = 768
    resize_step_percent: Annotated[int, Field(ge=50, le=99)] = 90
    resampling: Literal["lanczos"] = "lanczos"
    encoding: Literal["png"] = "png"
    png_compress_level: Literal[9] = 9
    preserve_complete_frame: Literal[True] = True
    allow_upscale: Literal[False] = False

    def identity_sha256(self) -> str:
        return _sha(_json_bytes(self.model_dump(mode="json")))


class FullPageImageArtifact(StrictModel):
    schema_version: Literal[1] = 1
    status: Literal["available"] = "available"
    kind: Literal["full_page"] = "full_page"
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_image_sha256: Sha256
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    source_pixel_box: tuple[int, int, int, int]
    transmitted_width_px: Annotated[int, Field(gt=0)]
    transmitted_height_px: Annotated[int, Field(gt=0)]
    transmitted_pixel_box: tuple[int, int, int, int]
    normalized_page_polygon: Polygon
    scale_numerator: Annotated[int, Field(gt=0)]
    scale_denominator: Annotated[int, Field(gt=0)]
    media_type: Literal["image/png"] = "image/png"
    relative_path: NonEmptyString
    image_bytes: Annotated[int, Field(gt=0)]
    image_sha256: Sha256
    preparation_policy: PageVisionPreparationPolicy
    encoder: Literal["Pillow"] = "Pillow"
    encoder_version: NonEmptyString

    @field_validator("normalized_page_polygon")
    @classmethod
    def normalized_polygon(cls, value: Polygon) -> Polygon:
        return _polygon(value)

    @field_validator("relative_path")
    @classmethod
    def relative_image_path(cls, value: str) -> str:
        return _relative(value, "full-page image path")

    @model_validator(mode="after")
    def complete_frame_and_bounds(self) -> Self:
        if self.source_pixel_box != (0, 0, self.source_width_px, self.source_height_px):
            raise ValueError("source pixel box must be the complete page")
        if self.transmitted_pixel_box != (
            0,
            0,
            self.transmitted_width_px,
            self.transmitted_height_px,
        ):
            raise ValueError("transmitted pixel box must be the complete page")
        if self.normalized_page_polygon != _FULL_PAGE_POLYGON:
            raise ValueError("normalized polygon must be the complete page")
        policy = self.preparation_policy
        if (
            self.transmitted_width_px > self.source_width_px
            or self.transmitted_height_px > self.source_height_px
        ):
            raise ValueError("page preparation may not upscale")
        if self.transmitted_width_px * self.transmitted_height_px > policy.max_pixels:
            raise ValueError("transmitted page exceeds the pixel bound")
        if self.image_bytes > policy.max_png_bytes:
            raise ValueError("transmitted page exceeds the byte bound")
        if (
            self.transmitted_width_px < policy.minimum_width_px
            or self.transmitted_height_px < policy.minimum_height_px
        ):
            raise ValueError("transmitted page falls below minimum resolution")
        if (
            self.scale_numerator != self.transmitted_width_px
            or self.scale_denominator != self.source_width_px
        ):
            raise ValueError("scale must be the exact transmitted/source width ratio")
        cross_error = abs(
            self.transmitted_width_px * self.source_height_px
            - self.transmitted_height_px * self.source_width_px
        )
        if cross_error > max(self.source_width_px, self.source_height_px):
            raise ValueError("transmitted page does not preserve aspect ratio")
        return self


class FullPageImageUnavailable(StrictModel):
    schema_version: Literal[1] = 1
    status: Literal["unavailable"] = "unavailable"
    kind: Literal["full_page"] = "full_page"
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_image_sha256: Sha256
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    reason: Literal[
        "source-below-minimum-resolution",
        "cannot-meet-byte-bound-at-minimum-resolution",
    ]
    preparation_policy: PageVisionPreparationPolicy


FullPagePreparationResult = FullPageImageArtifact | FullPageImageUnavailable


class VisionProtectedToken(StrictModel):
    kind: ProtectedTokenKind
    text: Annotated[str, Field(min_length=1, max_length=256)]

    @model_validator(mode="after")
    def stripped(self) -> Self:
        if self.text != self.text.strip():
            raise ValueError("protected token may not have surrounding whitespace")
        return self


class VisionTruthRegion(StrictModel):
    truth_region_id: Annotated[str, Field(min_length=1, max_length=255)]
    transcription: Annotated[str, Field(max_length=20_000)]
    alternatives: Annotated[tuple[str, ...], Field(max_length=16)] = ()
    is_textual: bool
    polygon: Polygon
    reading_order: Annotated[int, Field(ge=0)]
    orientation: Orientation = "unknown"
    script: Literal["japanese", "latin", "numeric", "mixed", "symbol", "unknown"]
    protected_tokens: Annotated[
        tuple[VisionProtectedToken, ...], Field(max_length=64)
    ] = ()
    hard_case: HardCaseName | None = None

    @field_validator("polygon")
    @classmethod
    def normalized_polygon(cls, value: Polygon) -> Polygon:
        return _polygon(value)

    @model_validator(mode="after")
    def unique_tokens(self) -> Self:
        values = [(item.kind, item.text) for item in self.protected_tokens]
        if len(values) != len(set(values)):
            raise ValueError("protected tokens must be unique")
        return self


class VisionPageTruth(StrictModel):
    schema_version: Literal[1] = 1
    truth_schema_version: Literal["vision-page-truth-v1"] = (
        PAGE_VISION_TRUTH_SCHEMA_VERSION
    )
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_image_sha256: Sha256
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    regions: Annotated[
        tuple[VisionTruthRegion, ...], Field(max_length=MAX_PAGE_VISION_REGIONS)
    ]

    @model_validator(mode="after")
    def ordered_regions(self) -> Self:
        ids = [item.truth_region_id for item in self.regions]
        orders = [item.reading_order for item in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("truth region IDs must be unique")
        if len(orders) != len(set(orders)) or orders != sorted(orders):
            raise ValueError("truth regions require unique ascending reading order")
        return self


class VisionTruthManifestPage(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    source_image_sha256: Sha256
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    truth_relative_path: NonEmptyString
    truth_sha256: Sha256

    @field_validator("truth_relative_path")
    @classmethod
    def relative_truth_path(cls, value: str) -> str:
        return _relative(value, "truth path")


class VisionTruthManifest(StrictModel):
    schema_version: Literal[1] = 1
    truth_schema_version: Literal["vision-page-truth-v1"] = (
        PAGE_VISION_TRUTH_SCHEMA_VERSION
    )
    scoring_version: Literal["vision-page-scoring-v1"] = PAGE_VISION_SCORING_VERSION
    document_id: Sha256
    reviewer: Annotated[str, Field(min_length=1, max_length=255)]
    reviewed_at: datetime
    pages: Annotated[
        tuple[VisionTruthManifestPage, ...], Field(min_length=9, max_length=9)
    ]

    @field_validator("reviewed_at")
    @classmethod
    def aware_review_time(cls, value: datetime) -> datetime:
        return _aware(value, "truth review time")

    @model_validator(mode="after")
    def exact_packet(self) -> Self:
        if (
            tuple(item.page_index for item in self.pages)
            != PAGE_VISION_BENCHMARK_PAGE_INDEXES
        ):
            raise ValueError(
                "truth manifest must contain PDF pages 1, 8, 9, 10, 13, 29, 74, 81, and 112"
            )
        return self


class VisionObservedRegion(StrictModel):
    observation_id: Annotated[str, Field(min_length=1, max_length=255)]
    transcription: Annotated[str, Field(max_length=20_000)]
    alternatives: Annotated[tuple[str, ...], Field(max_length=16)]
    polygon: Annotated[Polygon, Field(min_length=3, max_length=64)]
    is_textual: bool
    reading_order: Annotated[int, Field(ge=0)]
    orientation: Orientation
    script: Literal["japanese", "latin", "numeric", "mixed", "symbol", "unknown"]
    confidence: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    uncertainty_reason: Annotated[str, Field(max_length=1000)]
    measurements: Annotated[tuple[str, ...], Field(max_length=64)]
    latin_labels: Annotated[tuple[str, ...], Field(max_length=64)]
    diagram_references: Annotated[tuple[str, ...], Field(max_length=64)]
    standalone_step_numbers: Annotated[tuple[str, ...], Field(max_length=64)]

    @field_validator("polygon")
    @classmethod
    def normalized_polygon(cls, value: Polygon) -> Polygon:
        return _polygon(value)

    @model_validator(mode="after")
    def explicit_uncertainty_and_unique_tokens(self) -> Self:
        if self.confidence < 0.95 and not self.uncertainty_reason.strip():
            raise ValueError(
                "observations below 0.95 confidence require an uncertainty reason"
            )
        for name in (
            "measurements",
            "latin_labels",
            "diagram_references",
            "standalone_step_numbers",
        ):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} values must be unique")
        return self


class VisionPageObservationPayload(StrictModel):
    schema_version: Literal[1]
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    input_image_sha256: Sha256
    input_width_px: Annotated[int, Field(gt=0)]
    input_height_px: Annotated[int, Field(gt=0)]
    regions: Annotated[
        tuple[VisionObservedRegion, ...], Field(max_length=MAX_PAGE_VISION_REGIONS)
    ]

    @model_validator(mode="after")
    def ordered_regions(self) -> Self:
        ids = [item.observation_id for item in self.regions]
        orders = [item.reading_order for item in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("observation IDs must be unique")
        if len(orders) != len(set(orders)) or orders != sorted(orders):
            raise ValueError("observed regions require unique ascending reading order")
        return self


def _provider_schema_node(value: object) -> object:
    if isinstance(value, list):
        return [_provider_schema_node(item) for item in value]
    if not isinstance(value, Mapping):
        return value

    prefix_items = value.get("prefixItems")
    converted: dict[str, object] = {}
    for key, item in value.items():
        if key in {
            "default",
            "prefixItems",
            "required",
            "title",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "maxLength",
            "pattern",
            "minItems",
            "maxItems",
        }:
            continue
        if key == "const":
            continue
        converted[key] = _provider_schema_node(item)

    if prefix_items is not None:
        if not isinstance(prefix_items, list) or not prefix_items:
            raise ValueError(
                "provider response tuples require at least one item schema"
            )
        item_schemas = [_provider_schema_node(item) for item in prefix_items]
        first = item_schemas[0]
        if any(_json_bytes(item) != _json_bytes(first) for item in item_schemas[1:]):
            raise ValueError(
                "provider response schema cannot represent a heterogeneous tuple"
            )
        converted["items"] = first
    properties = converted.get("properties")
    if isinstance(properties, Mapping):
        converted["required"] = list(properties)
        converted["additionalProperties"] = False
    if converted.get("type") == "array" and "items" not in converted:
        raise ValueError("provider response arrays require one supported items schema")
    return converted


def page_vision_response_schema() -> dict[str, object]:
    """Return the versioned strict schema accepted by supported vision routes.

    OpenRouter providers including Google AI Studio accept homogeneous array
    ``items`` but reject JSON Schema 2020-12 ``prefixItems`` and several
    validation annotations emitted by Pydantic. The returned schema preserves
    the exact required object shape and primitive types; the received JSON is
    still validated against every bound by :class:`VisionPageObservationPayload`.
    """

    schema = _provider_schema_node(VisionPageObservationPayload.model_json_schema())
    if not isinstance(schema, dict):
        raise TypeError("page observation response schema must be one object")
    return schema


class PageVisionCandidateIdentity(StrictModel):
    schema_version: Literal[1] = 1
    identity_sha256: Sha256
    candidate: VisionCandidate
    prompt_version: NonEmptyString
    response_schema_version: Literal["vision-page-observation-v5"]
    preparation_policy_sha256: Sha256
    vision_upload_scope: Literal["crops_and_full_pages"]
    vision_input_mode: Literal["full_page_benchmark"]
    zdr: bool
    max_output_tokens: Annotated[int, Field(gt=0, le=MAX_PAGE_VISION_OUTPUT_TOKENS)]

    @model_validator(mode="after")
    def exact_identity(self) -> Self:
        payload = self.model_dump(mode="json", exclude={"identity_sha256"})
        if self.identity_sha256 != _sha(_json_bytes(payload)):
            raise ValueError("candidate identity SHA-256 is stale")
        return self


class PageVisionCallProvenance(StrictModel):
    requested_model: NonEmptyString
    resolved_model: NonEmptyString | None
    provider: NonEmptyString | None
    endpoint_tag: NonEmptyString
    zdr: bool
    vision_upload_scope: Literal["crops_and_full_pages"]
    vision_input_mode: Literal["full_page_benchmark"]
    prompt_version: NonEmptyString
    response_schema_version: Literal["vision-page-observation-v5"]
    request_sha256: Sha256
    candidate_identity_sha256: Sha256
    document_id: Sha256
    page_index: Annotated[int, Field(ge=0)]
    source_image_sha256: Sha256
    transmitted_image_sha256: Sha256
    source_width_px: Annotated[int, Field(gt=0)]
    source_height_px: Annotated[int, Field(gt=0)]
    transmitted_width_px: Annotated[int, Field(gt=0)]
    transmitted_height_px: Annotated[int, Field(gt=0)]
    preparation_policy_sha256: Sha256
    usage: VisionUsage | None
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    predicted_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    predicted_text_tokens: Annotated[int, Field(ge=0)]
    predicted_image_tokens: Annotated[int, Field(ge=0)]
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    validation_outcome: ValidationOutcome


class VisionPageObservation(StrictModel):
    schema_version: Literal[1] = 1
    observation: VisionPageObservationPayload
    provenance: PageVisionCallProvenance

    @model_validator(mode="after")
    def exact_input_and_route_identity(self) -> Self:
        body, provenance = self.observation, self.provenance
        if provenance.validation_outcome != "strict-schema-valid":
            raise ValueError("saved observation must be strict-schema-valid")
        if (
            body.document_id != provenance.document_id
            or body.page_index != provenance.page_index
            or body.input_image_sha256 != provenance.transmitted_image_sha256
            or body.input_width_px != provenance.transmitted_width_px
            or body.input_height_px != provenance.transmitted_height_px
        ):
            raise ValueError("observation identity differs from its input provenance")
        if (
            provenance.resolved_model is None
            or provenance.provider is None
            or provenance.usage is None
            or provenance.actual_cost is None
        ):
            raise ValueError(
                "successful observation requires complete route, usage, and cost"
            )
        return self


class PageVisionResponseReceipt(StrictModel):
    schema_version: Literal[1] = 1
    status: Literal["success"] = "success"
    request_sha256: Sha256
    candidate_identity_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    provider_response_id: Annotated[str, Field(min_length=1, max_length=255)] | None
    observation_relative_path: NonEmptyString
    observation_sha256: Sha256
    provenance: PageVisionCallProvenance

    @field_validator("observation_relative_path")
    @classmethod
    def relative_observation_path(cls, value: str) -> str:
        return _relative(value, "observation path")

    @model_validator(mode="after")
    def exact_identity(self) -> Self:
        if (
            self.request_sha256 != self.provenance.request_sha256
            or self.candidate_identity_sha256
            != self.provenance.candidate_identity_sha256
            or self.page_index != self.provenance.page_index
        ):
            raise ValueError("response receipt identity differs from provenance")
        return self


class PageVisionFailureReceipt(StrictModel):
    schema_version: Literal[1] = 1
    status: Literal["failure"] = "failure"
    request_sha256: Sha256
    candidate_identity_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    error_type: FailureType
    message: Annotated[str, Field(min_length=1, max_length=1000)]
    provenance: PageVisionCallProvenance
    structured_output_text: Annotated[str, Field(max_length=65_536)] | None = None

    @model_validator(mode="after")
    def exact_identity(self) -> Self:
        if (
            self.request_sha256 != self.provenance.request_sha256
            or self.candidate_identity_sha256
            != self.provenance.candidate_identity_sha256
            or self.page_index != self.provenance.page_index
            or self.provenance.validation_outcome == "strict-schema-valid"
        ):
            raise ValueError("failure receipt identity or outcome is invalid")
        return self


class VisionPageScoringPolicy(StrictModel):
    schema_version: Literal[1] = 1
    scoring_version: Literal["vision-page-scoring-v1"] = PAGE_VISION_SCORING_VERSION
    polygon_iou_thresholds: Annotated[
        tuple[Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)], ...],
        Field(min_length=1, max_length=8),
    ] = (0.5,)
    transcription_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 1.0
    measurement_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 5.0
    latin_label_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 5.0
    diagram_reference_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 5.0
    standalone_step_number_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 5.0
    fold_direction_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 8.0
    paper_name_weight: Annotated[
        float, Field(gt=0.0, le=100.0, allow_inf_nan=False)
    ] = 8.0

    @model_validator(mode="after")
    def ordered_thresholds(self) -> Self:
        if (
            tuple(sorted(set(self.polygon_iou_thresholds)))
            != self.polygon_iou_thresholds
        ):
            raise ValueError("IoU thresholds must be unique and ascending")
        return self

    def identity_sha256(self) -> str:
        return _sha(_json_bytes(self.model_dump(mode="json")))


class VisionPageBenchmarkManifest(StrictModel):
    schema_version: Literal[1] = 1
    config_id: Sha256
    document_id: Sha256
    dpi: Annotated[int, Field(ge=72, le=1200)]
    vision_upload_scope: Literal["crops_and_full_pages"]
    vision_input_mode: Literal["full_page_benchmark"]
    zdr: bool
    prompt_version: NonEmptyString
    response_schema_version: Literal["vision-page-observation-v5"]
    preparation_policy: PageVisionPreparationPolicy
    truth_manifest_sha256: Sha256
    scoring_policy: VisionPageScoringPolicy
    scoring_policy_sha256: Sha256
    candidates: Annotated[
        tuple[PageVisionCandidateIdentity, ...], Field(min_length=2, max_length=32)
    ]
    pages: Annotated[
        tuple[FullPageImageArtifact, ...], Field(min_length=9, max_length=9)
    ]

    @model_validator(mode="after")
    def deterministic_exact_packet(self) -> Self:
        if (
            tuple(item.page_index for item in self.pages)
            != PAGE_VISION_BENCHMARK_PAGE_INDEXES
        ):
            raise ValueError(
                "benchmark manifest must contain the exact nine-page packet"
            )
        identities = [item.identity_sha256 for item in self.candidates]
        if len(identities) != len(set(identities)):
            raise ValueError("candidate identities must be unique")
        if any(item.document_id != self.document_id for item in self.pages):
            raise ValueError("prepared pages must match the benchmark document")
        if any(
            item.preparation_policy != self.preparation_policy for item in self.pages
        ):
            raise ValueError("prepared pages must use one identical policy")
        if any(
            item.preparation_policy_sha256 != self.preparation_policy.identity_sha256()
            for item in self.candidates
        ):
            raise ValueError("candidate identities must bind the preparation policy")
        if self.scoring_policy_sha256 != self.scoring_policy.identity_sha256():
            raise ValueError("scoring policy hash is stale")
        payload = self.model_dump(mode="json", exclude={"config_id"})
        if self.config_id != _sha(_json_bytes(payload)):
            raise ValueError("benchmark config ID is stale")
        return self


class PolygonThresholdMetrics(StrictModel):
    iou_threshold: Annotated[float, Field(gt=0.0, le=1.0, allow_inf_nan=False)]
    matched_regions: Annotated[int, Field(ge=0)]
    truth_regions: Annotated[int, Field(ge=0)]
    observed_regions: Annotated[int, Field(ge=0)]
    precision: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    recall: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    f1: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def exact_ratios(self) -> Self:
        if (
            self.matched_regions > self.truth_regions
            or self.matched_regions > self.observed_regions
        ):
            raise ValueError("matched regions cannot exceed truth or observed totals")
        precision = (
            self.matched_regions / self.observed_regions
            if self.observed_regions
            else (1.0 if self.truth_regions == 0 else 0.0)
        )
        recall = (
            self.matched_regions / self.truth_regions if self.truth_regions else 1.0
        )
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        if not all(
            math.isclose(observed, expected, rel_tol=1e-12, abs_tol=1e-12)
            for observed, expected in (
                (self.precision, precision),
                (self.recall, recall),
                (self.f1, f1),
            )
        ):
            raise ValueError("polygon precision/recall/F1 totals are inconsistent")
        return self


class VisionUnmatchedRegion(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    region_id: NonEmptyString


class VisionHardCaseOutcomes(StrictModel):
    page_8_in: bool
    page_29_paper_name: bool
    page_112_diagram_marker: bool


class VisionProtectedTokenMetrics(StrictModel):
    total: Annotated[int, Field(ge=0)]
    preserved: Annotated[int, Field(ge=0)]
    exact_rate: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def exact_ratio(self) -> Self:
        if self.preserved > self.total:
            raise ValueError("preserved token count cannot exceed total")
        expected = self.preserved / self.total if self.total else 1.0
        if not math.isclose(self.exact_rate, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("protected-token exact rate is inconsistent")
        return self


class VisionCandidatePageMetrics(StrictModel):
    candidate_identity_sha256: Sha256
    strict_schema_pages: Annotated[int, Field(ge=0, le=9)]
    expected_pages: Literal[9] = 9
    strict_schema_completion_rate: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ]
    polygon_metrics: tuple[PolygonThresholdMetrics, ...]
    task_weighted_character_error_rate: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ]
    reading_order_accuracy: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    protected_tokens: dict[ProtectedTokenKind, VisionProtectedTokenMetrics]
    missed_regions: tuple[VisionUnmatchedRegion, ...]
    false_positives: tuple[VisionUnmatchedRegion, ...]
    unmatched_observations: tuple[VisionUnmatchedRegion, ...]
    hard_cases: VisionHardCaseOutcomes
    total_latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    prompt_tokens: Annotated[int, Field(ge=0)]
    completion_tokens: Annotated[int, Field(ge=0)]
    total_tokens: Annotated[int, Field(ge=0)]
    measured_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    cache_reuse_count: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def required_metrics_are_complete(self) -> Self:
        expected_kinds = {
            "measurement",
            "latin_label",
            "diagram_reference",
            "standalone_step_number",
            "fold_direction",
            "paper_name",
        }
        if set(self.protected_tokens) != expected_kinds:
            raise ValueError("protected-token metrics must cover every required kind")
        if not math.isclose(
            self.strict_schema_completion_rate,
            self.strict_schema_pages / self.expected_pages,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError("strict-schema completion rate is inconsistent")
        if self.cache_reuse_count > self.expected_pages:
            raise ValueError("cache reuse count exceeds the page packet")
        if self.false_positives != self.unmatched_observations:
            raise ValueError("false positives and unmatched observations must agree")
        return self


class VisionPageBenchmarkAttempt(StrictModel):
    candidate_identity_sha256: Sha256
    page_index: Annotated[int, Field(ge=0)]
    request_sha256: Sha256
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    cache_hit: bool
    status: Literal["success", "failure"]
    observation_relative_path: NonEmptyString | None
    response_relative_path: NonEmptyString | None
    failure_relative_path: NonEmptyString | None
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    latency_seconds: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    usage: VisionUsage | None

    @model_validator(mode="after")
    def exact_status_evidence(self) -> Self:
        if self.status == "success":
            if (
                self.observation_relative_path is None
                or self.response_relative_path is None
                or self.failure_relative_path is not None
                or self.actual_cost is None
                or self.usage is None
            ):
                raise ValueError(
                    "success requires observation, response, usage, and cost"
                )
        elif (
            self.failure_relative_path is None
            or self.observation_relative_path is not None
            or self.response_relative_path is not None
        ):
            raise ValueError("failure requires only failure evidence")
        if self.status == "failure" and self.cache_hit and self.actual_cost is None:
            raise ValueError("only billed failures may be reused from cache")
        for path in (
            self.observation_relative_path,
            self.response_relative_path,
            self.failure_relative_path,
        ):
            if path is not None:
                _relative(path, "attempt evidence path")
        return self


class VisionPageBenchmarkReport(StrictModel):
    schema_version: Literal[1] = 1
    config_id: Sha256
    benchmark_manifest_sha256: Sha256
    truth_manifest_sha256: Sha256
    scoring_policy_sha256: Sha256
    candidates: Annotated[
        tuple[PageVisionCandidateIdentity, ...], Field(min_length=2, max_length=32)
    ]
    page_indexes: Annotated[tuple[int, ...], Field(min_length=9, max_length=9)]
    attempts: Annotated[
        tuple[VisionPageBenchmarkAttempt, ...], Field(min_length=18, max_length=288)
    ]
    metrics: Annotated[
        tuple[VisionCandidatePageMetrics, ...], Field(min_length=2, max_length=32)
    ]
    network_requests: Annotated[int, Field(ge=0)]
    cache_hits: Annotated[int, Field(ge=0)]
    estimated_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_network_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    automatic_selection: None = None

    @model_validator(mode="after")
    def exact_coverage_and_totals(self) -> Self:
        if self.page_indexes != PAGE_VISION_BENCHMARK_PAGE_INDEXES:
            raise ValueError("report must cover the exact nine-page packet")
        expected = [
            (candidate.identity_sha256, page)
            for candidate in self.candidates
            for page in self.page_indexes
        ]
        observed = [
            (attempt.candidate_identity_sha256, attempt.page_index)
            for attempt in self.attempts
        ]
        if observed != expected:
            raise ValueError(
                "report requires one ordered attempt per candidate and page"
            )
        if [item.candidate_identity_sha256 for item in self.metrics] != [
            item.identity_sha256 for item in self.candidates
        ]:
            raise ValueError("metrics must cover exact candidates in order")
        if self.cache_hits != sum(item.cache_hit for item in self.attempts):
            raise ValueError("cache hit total is inconsistent")
        if self.network_requests != sum(not item.cache_hit for item in self.attempts):
            raise ValueError("network request total is inconsistent")
        estimate = sum(
            item.estimated_cost for item in self.attempts if not item.cache_hit
        )
        actual = sum(
            (item.actual_cost or 0.0) for item in self.attempts if not item.cache_hit
        )
        if not math.isclose(
            self.estimated_network_cost, estimate, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("estimated network cost is inconsistent")
        if not math.isclose(
            self.actual_network_cost, actual, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("actual network cost is inconsistent")
        for candidate, metric in zip(self.candidates, self.metrics, strict=True):
            candidate_attempts = tuple(
                item
                for item in self.attempts
                if item.candidate_identity_sha256 == candidate.identity_sha256
            )
            successful = sum(item.status == "success" for item in candidate_attempts)
            usages = tuple(
                item.usage for item in candidate_attempts if item.usage is not None
            )
            if (
                metric.strict_schema_pages != successful
                or metric.cache_reuse_count
                != sum(item.cache_hit for item in candidate_attempts)
                or metric.prompt_tokens != sum(item.prompt_tokens for item in usages)
                or metric.completion_tokens
                != sum(item.completion_tokens for item in usages)
                or metric.total_tokens != sum(item.total_tokens for item in usages)
                or not math.isclose(
                    metric.total_latency_seconds,
                    sum(item.latency_seconds for item in candidate_attempts),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    metric.measured_cost,
                    sum((item.actual_cost or 0.0) for item in candidate_attempts),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    "candidate metrics disagree with its exact attempts and receipts"
                )
        return self


class VisionGateMeasuredCriteria(StrictModel):
    strict_schema_completion_rate: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ]
    primary_region_recall: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    task_weighted_character_error_rate: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ]
    reading_order_accuracy: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    hard_cases: VisionHardCaseOutcomes
    critical_token_preservation_rate: Annotated[
        float, Field(ge=0.0, le=1.0, allow_inf_nan=False)
    ]


class VisionEvidenceReference(StrictModel):
    relative_path: Annotated[str, Field(min_length=1, max_length=512)]
    sha256: Sha256

    @field_validator("relative_path")
    @classmethod
    def relative_evidence_path(cls, value: str) -> str:
        return _relative(value, "gate evidence path")


class VisionIndependentReviewEvidence(StrictModel):
    candidate_identity_sha256: Sha256
    reviewer: Annotated[str, Field(min_length=1, max_length=255)]
    reviewed_at: datetime
    supporting_evidence_approved: bool
    critical_contradictions: Annotated[
        tuple[Annotated[str, Field(min_length=1, max_length=1000)], ...],
        Field(max_length=64),
    ] = ()
    evidence: VisionEvidenceReference

    @field_validator("reviewed_at")
    @classmethod
    def aware_review_time(cls, value: datetime) -> datetime:
        return _aware(value, "independent review time")


class VisionYomiTokuBaselineEvidence(StrictModel):
    candidate_identity_sha256: Sha256
    profile_identity: Annotated[str, Field(min_length=1, max_length=255)]
    baseline_region_recall: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    baseline_character_error_rate: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    no_reviewed_critical_token_loss: bool
    usable_geometry_every_page: bool
    usable_reading_order_every_page: bool
    uncertainty_marks_unreadable: bool
    ocr_artifact_contract_pass: bool
    identity_resume_cost_contract_pass: bool
    evidence: VisionEvidenceReference


class VisionCandidateGateTemplate(StrictModel):
    candidate: PageVisionCandidateIdentity
    measured_criteria: VisionGateMeasuredCriteria
    evidence: Annotated[
        tuple[VisionEvidenceReference, ...], Field(min_length=1, max_length=64)
    ]


class VisionPageGateTemplate(StrictModel):
    schema_version: Literal[1] = 1
    config_id: Sha256
    benchmark_manifest_sha256: Sha256
    truth_manifest_sha256: Sha256
    scoring_policy_sha256: Sha256
    report_sha256: Sha256
    candidates: Annotated[
        tuple[VisionCandidateGateTemplate, ...], Field(min_length=2, max_length=32)
    ]
    automatic_selection: None = None

    @model_validator(mode="after")
    def unique_candidates(self) -> Self:
        identities = [item.candidate.identity_sha256 for item in self.candidates]
        if len(identities) != len(set(identities)):
            raise ValueError("gate template candidates must be unique")
        return self


class VisionCandidateGateResult(StrictModel):
    candidate: PageVisionCandidateIdentity
    repair_evidence: GateDisposition
    ocr_layout_adapter: GateDisposition
    measured_criteria: VisionGateMeasuredCriteria
    evidence: Annotated[
        tuple[VisionEvidenceReference, ...], Field(min_length=1, max_length=66)
    ]
    independent_review: VisionIndependentReviewEvidence | None = None
    yomitoku_baseline: VisionYomiTokuBaselineEvidence | None = None

    @model_validator(mode="after")
    def enforce_gate_criteria(self) -> Self:
        if self.ocr_layout_adapter == "pass" and self.repair_evidence != "pass":
            raise ValueError("OCR/layout pass requires repair-evidence pass")
        if self.repair_evidence == "pass":
            review = self.independent_review
            criteria = self.measured_criteria
            if (
                criteria.strict_schema_completion_rate != 1.0
                or not all(criteria.hard_cases.model_dump().values())
                or criteria.critical_token_preservation_rate != 1.0
            ):
                raise ValueError("repair-evidence pass requires all machine criteria")
            if (
                review is None
                or review.candidate_identity_sha256 != self.candidate.identity_sha256
                or not review.supporting_evidence_approved
                or review.critical_contradictions
            ):
                raise ValueError(
                    "repair-evidence pass requires contradiction-free independent approval"
                )
        if self.ocr_layout_adapter == "pass":
            baseline = self.yomitoku_baseline
            criteria = self.measured_criteria
            if (
                baseline is None
                or baseline.candidate_identity_sha256 != self.candidate.identity_sha256
                or criteria.primary_region_recall < baseline.baseline_region_recall
                or criteria.task_weighted_character_error_rate
                > baseline.baseline_character_error_rate
                or criteria.reading_order_accuracy != 1.0
                or not baseline.no_reviewed_critical_token_loss
                or not baseline.usable_geometry_every_page
                or not baseline.usable_reading_order_every_page
                or not baseline.uncertainty_marks_unreadable
                or not baseline.ocr_artifact_contract_pass
                or not baseline.identity_resume_cost_contract_pass
            ):
                raise ValueError(
                    "OCR/layout pass requires complete YomiToku baseline evidence"
                )
        for supplemental in (
            self.independent_review.evidence
            if self.independent_review is not None
            else None,
            self.yomitoku_baseline.evidence
            if self.yomitoku_baseline is not None
            else None,
        ):
            if supplemental is not None and supplemental not in self.evidence:
                raise ValueError(
                    "review evidence must be included in the candidate evidence set"
                )
        return self


class VisionPageGateDecision(StrictModel):
    schema_version: Literal[1] = 1
    config_id: Sha256
    benchmark_manifest_sha256: Sha256
    truth_manifest_sha256: Sha256
    scoring_policy_sha256: Sha256
    report_sha256: Sha256
    reviewer: Annotated[str, Field(min_length=1, max_length=255)]
    reviewed_at: datetime
    results: Annotated[
        tuple[VisionCandidateGateResult, ...], Field(min_length=2, max_length=32)
    ]
    automatic_selection: None = None

    @field_validator("reviewed_at")
    @classmethod
    def aware_review_time(cls, value: datetime) -> datetime:
        return _aware(value, "gate review time")

    @model_validator(mode="after")
    def unique_candidates(self) -> Self:
        values = [item.candidate.identity_sha256 for item in self.results]
        if len(values) != len(set(values)):
            raise ValueError("gate requires one result per exact candidate")
        return self


def _scaled_dimensions(width: int, height: int, scale: float) -> tuple[int, int]:
    target_width = max(1, min(width, math.floor(width * scale)))
    target_height = max(1, min(height, math.floor(height * target_width / width)))
    return target_width, target_height


def _encode_page(image: Image.Image, width: int, height: int) -> bytes:
    prepared = (
        image
        if image.size == (width, height)
        else image.resize((width, height), Image.Resampling.LANCZOS)
    )
    output = io.BytesIO()
    prepared.save(output, format="PNG", optimize=False, compress_level=9)
    return output.getvalue()


def prepare_full_page_image(
    source_image: Path,
    output_dir: Path,
    *,
    document_id: str,
    page_index: int,
    policy: PageVisionPreparationPolicy | None = None,
    image_relative_path: str = "input.png",
) -> FullPagePreparationResult:
    selected = policy or PageVisionPreparationPolicy()
    source = Path(source_image)
    source_payload = _read(source, MAX_PAGE_VISION_SOURCE_BYTES)
    source_sha = _sha(source_payload)
    relative = _relative(image_relative_path, "full-page image path")
    destination = Path(output_dir)
    with Image.open(source) as opened:
        opened.load()
        width, height = opened.size
        if width <= 0 or height <= 0 or width * height > 400_000_000:
            raise ValueError("source page dimensions exceed the decode bound")
        if width < selected.minimum_width_px or height < selected.minimum_height_px:
            unavailable = FullPageImageUnavailable(
                document_id=document_id,
                page_index=page_index,
                source_image_sha256=source_sha,
                source_width_px=width,
                source_height_px=height,
                reason="source-below-minimum-resolution",
                preparation_policy=selected,
            )
            atomic_write_json(destination / PAGE_VISION_INPUT_NAME, unavailable)
            return unavailable
        canonical = opened.convert("RGBA" if "A" in opened.getbands() else "RGB")
        scale = min(1.0, math.sqrt(selected.max_pixels / (width * height)))
        transmitted_width, transmitted_height = _scaled_dimensions(width, height, scale)
        while (
            transmitted_width >= selected.minimum_width_px
            and transmitted_height >= selected.minimum_height_px
        ):
            encoded = _encode_page(canonical, transmitted_width, transmitted_height)
            if len(encoded) <= selected.max_png_bytes:
                if _sha_path(source) != source_sha:
                    raise ValueError("source page changed during preparation")
                atomic_write_bytes(destination / PurePosixPath(relative), encoded)
                artifact = FullPageImageArtifact(
                    document_id=document_id,
                    page_index=page_index,
                    source_image_sha256=source_sha,
                    source_width_px=width,
                    source_height_px=height,
                    source_pixel_box=(0, 0, width, height),
                    transmitted_width_px=transmitted_width,
                    transmitted_height_px=transmitted_height,
                    transmitted_pixel_box=(0, 0, transmitted_width, transmitted_height),
                    normalized_page_polygon=_FULL_PAGE_POLYGON,
                    scale_numerator=transmitted_width,
                    scale_denominator=width,
                    relative_path=relative,
                    image_bytes=len(encoded),
                    image_sha256=_sha(encoded),
                    preparation_policy=selected,
                    encoder_version=PILLOW_VERSION,
                )
                atomic_write_json(destination / PAGE_VISION_INPUT_NAME, artifact)
                return artifact
            next_width = transmitted_width * selected.resize_step_percent // 100
            next_dimensions = _scaled_dimensions(width, height, next_width / width)
            if (
                next_dimensions[0] < selected.minimum_width_px
                or next_dimensions[1] < selected.minimum_height_px
            ):
                minimum_width = max(
                    selected.minimum_width_px,
                    math.ceil(width * selected.minimum_height_px / height),
                )
                minimum_dimensions = (
                    minimum_width,
                    math.floor(height * minimum_width / width),
                )
                if (
                    minimum_dimensions == (transmitted_width, transmitted_height)
                    or minimum_dimensions[0] * minimum_dimensions[1]
                    > selected.max_pixels
                ):
                    break
                next_dimensions = minimum_dimensions
            transmitted_width, transmitted_height = next_dimensions
    unavailable = FullPageImageUnavailable(
        document_id=document_id,
        page_index=page_index,
        source_image_sha256=source_sha,
        source_width_px=width,
        source_height_px=height,
        reason="cannot-meet-byte-bound-at-minimum-resolution",
        preparation_policy=selected,
    )
    atomic_write_json(destination / PAGE_VISION_INPUT_NAME, unavailable)
    return unavailable


def create_vision_truth_manifest(
    output_dir: Path,
    pages: Sequence[VisionPageTruth],
    *,
    reviewer: str,
    reviewed_at: datetime,
) -> VisionTruthManifest:
    ordered = tuple(pages)
    if tuple(item.page_index for item in ordered) != PAGE_VISION_BENCHMARK_PAGE_INDEXES:
        raise ValueError("truth pages must be the exact nine-page packet")
    if len({item.document_id for item in ordered}) != 1:
        raise ValueError("truth pages must belong to one document")
    destination = Path(output_dir)
    entries = []
    for page in ordered:
        relative = f"pages/p{page.page_index + 1:04d}.truth.json"
        artifact = destination / PurePosixPath(relative)
        atomic_write_json(artifact, page)
        entries.append(
            VisionTruthManifestPage(
                page_index=page.page_index,
                source_image_sha256=page.source_image_sha256,
                source_width_px=page.source_width_px,
                source_height_px=page.source_height_px,
                truth_relative_path=relative,
                truth_sha256=_sha_path(artifact),
            )
        )
    manifest = VisionTruthManifest(
        document_id=ordered[0].document_id,
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        pages=tuple(entries),
    )
    atomic_write_json(destination / PAGE_VISION_MANIFEST_NAME, manifest)
    return manifest


def read_vision_truth_manifest(path: Path) -> VisionTruthManifest:
    return VisionTruthManifest.model_validate_json(_read(path))


def load_vision_page_truth(
    manifest_path: Path,
    *,
    expected_images: Mapping[int, FullPageImageArtifact] | None = None,
) -> tuple[VisionTruthManifest, tuple[VisionPageTruth, ...]]:
    manifest_file = Path(manifest_path)
    manifest = read_vision_truth_manifest(manifest_file)
    root = manifest_file.parent.resolve(strict=True)
    pages = []
    hard_cases: list[HardCaseName] = []
    for entry in manifest.pages:
        artifact = (root / PurePosixPath(entry.truth_relative_path)).resolve(
            strict=True
        )
        if root not in artifact.parents:
            raise ValueError("truth path escapes its directory")
        payload = _read(artifact)
        if _sha(payload) != entry.truth_sha256:
            raise ValueError(f"truth hash is stale for page {entry.page_index + 1}")
        page = VisionPageTruth.model_validate_json(payload)
        if (
            page.document_id != manifest.document_id
            or page.page_index != entry.page_index
            or page.source_image_sha256 != entry.source_image_sha256
            or page.source_width_px != entry.source_width_px
            or page.source_height_px != entry.source_height_px
        ):
            raise ValueError("truth page identity differs from its manifest")
        if expected_images is not None:
            image = expected_images.get(entry.page_index)
            if (
                image is None
                or image.document_id != page.document_id
                or image.source_image_sha256 != page.source_image_sha256
                or image.source_width_px != page.source_width_px
                or image.source_height_px != page.source_height_px
            ):
                raise ValueError(
                    "truth page identifies a missing, stale, or wrong image"
                )
        pages.append(page)
        for item in page.regions:
            if item.hard_case is not None:
                required_page = {
                    "page_8_in": 7,
                    "page_29_paper_name": 28,
                    "page_112_diagram_marker": 111,
                }[item.hard_case]
                if page.page_index != required_page:
                    raise ValueError(
                        f"hard case {item.hard_case} is attached to the wrong page"
                    )
                expected_textual = item.hard_case != "page_112_diagram_marker"
                if item.is_textual != expected_textual:
                    raise ValueError(
                        f"hard case {item.hard_case} has the wrong textual classification"
                    )
                hard_cases.append(item.hard_case)
    expected = {"page_8_in", "page_29_paper_name", "page_112_diagram_marker"}
    if set(hard_cases) != expected or len(hard_cases) != len(expected):
        raise ValueError("truth must name each required hard case exactly once")
    return manifest, tuple(pages)


def page_vision_candidate_identity(
    candidate: VisionCandidate,
    *,
    preparation_policy: PageVisionPreparationPolicy,
    zdr: bool,
    max_output_tokens: int,
    prompt_version: str = PAGE_VISION_PROMPT_VERSION,
) -> PageVisionCandidateIdentity:
    fields = {
        "schema_version": 1,
        "candidate": candidate.model_dump(mode="json"),
        "prompt_version": prompt_version,
        "response_schema_version": PAGE_VISION_RESPONSE_SCHEMA_VERSION,
        "preparation_policy_sha256": preparation_policy.identity_sha256(),
        "vision_upload_scope": "crops_and_full_pages",
        "vision_input_mode": "full_page_benchmark",
        "zdr": zdr,
        "max_output_tokens": max_output_tokens,
    }
    return PageVisionCandidateIdentity(
        identity_sha256=_sha(_json_bytes(fields)), **fields
    )


def page_vision_request_sha256(
    identity: PageVisionCandidateIdentity, artifact: FullPageImageArtifact
) -> str:
    return _sha(
        _json_bytes(
            {
                "candidate_identity_sha256": identity.identity_sha256,
                "document_id": artifact.document_id,
                "page_index": artifact.page_index,
                "source_image_sha256": artifact.source_image_sha256,
                "transmitted_image_sha256": artifact.image_sha256,
                "transmitted_width_px": artifact.transmitted_width_px,
                "transmitted_height_px": artifact.transmitted_height_px,
            }
        )
    )


class PageVisionReviewError(TranslationError):
    def __init__(self, receipt: PageVisionFailureReceipt) -> None:
        super().__init__(receipt.message)
        self.receipt = receipt


def _provider_equivalent(first: str, second: str) -> bool:
    def normalized(value: str) -> str:
        return _PROVIDER_ID_RE.sub("", value.lower()).split("/", 1)[0]

    return normalized(first) == normalized(second)


def _usage(body: Mapping[str, object]) -> VisionUsage:
    raw = body.get("usage")
    if not isinstance(raw, Mapping):
        raise TranslationSchemaError("response usage must be an object")

    def integer(name: str) -> int:
        value = raw.get(name)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TranslationSchemaError(f"response usage {name} must be nonnegative")
        return value

    def nested_integer(container_name: str, name: str) -> int | None:
        container = raw.get(container_name)
        if container is None:
            return None
        if not isinstance(container, Mapping):
            raise TranslationSchemaError(
                f"response usage {container_name} must be an object"
            )
        value = container.get(name)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise TranslationSchemaError(f"response usage {name} must be nonnegative")
        return value

    upstream: float | None = None
    cost_details = raw.get("cost_details")
    if cost_details is not None:
        if not isinstance(cost_details, Mapping):
            raise TranslationSchemaError("response cost_details must be an object")
        raw_upstream = cost_details.get("upstream_inference_cost")
        if raw_upstream is not None:
            if (
                not isinstance(raw_upstream, (int, float))
                or isinstance(raw_upstream, bool)
                or not math.isfinite(raw_upstream)
                or raw_upstream < 0
            ):
                raise TranslationSchemaError(
                    "upstream inference cost must be nonnegative"
                )
            upstream = float(raw_upstream)
    return VisionUsage(
        prompt_tokens=integer("prompt_tokens"),
        completion_tokens=integer("completion_tokens"),
        total_tokens=integer("total_tokens"),
        reasoning_tokens=nested_integer(
            "completion_tokens_details", "reasoning_tokens"
        ),
        cached_tokens=nested_integer("prompt_tokens_details", "cached_tokens"),
        upstream_inference_cost=upstream,
    )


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


def _returned_provider(body: Mapping[str, object]) -> str | None:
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


def _structured_text(body: Mapping[str, object] | None) -> str | None:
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
    if not isinstance(content, str) or len(content.encode("utf-8")) > 262_144:
        return None
    return content


def _completion_finished(body: Mapping[str, object]) -> bool:
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return False
    choice = choices[0]
    if not isinstance(choice, Mapping) or choice.get("finish_reason") != "stop":
        return False
    message = choice.get("message")
    return isinstance(message, Mapping) and not bool(message.get("refusal"))


def _verified_page_bytes(root: Path, artifact: FullPageImageArtifact) -> bytes:
    resolved_root = Path(root).resolve(strict=True)
    image = (resolved_root / PurePosixPath(artifact.relative_path)).resolve(strict=True)
    if resolved_root not in image.parents:
        raise ValueError("full-page image path escapes the benchmark directory")
    payload = _read(image, artifact.preparation_policy.max_png_bytes)
    if len(payload) != artifact.image_bytes or _sha(payload) != artifact.image_sha256:
        raise ValueError("full-page image bytes differ from the artifact")
    with Image.open(image) as opened:
        opened.load()
        if opened.format != "PNG" or opened.size != (
            artifact.transmitted_width_px,
            artifact.transmitted_height_px,
        ):
            raise ValueError("full-page image encoding or dimensions are stale")
    return payload


class OpenRouterPageVisionReviewer:
    """Strict one-page transport; no prompt or image body enters a receipt."""

    def __init__(
        self,
        *,
        identity: PageVisionCandidateIdentity,
        timeout: float,
        client: httpx.Client | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        key = os.environ.get("OPENROUTER_API_KEY")
        if key is None or not key.strip():
            raise TranslationConfigurationError("OPENROUTER_API_KEY is required")
        if (
            not isinstance(timeout, (int, float))
            or isinstance(timeout, bool)
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise TranslationConfigurationError("timeout must be positive")
        self.identity = identity
        self.candidate = identity.candidate
        self._key = key
        self._timeout = float(timeout)
        self._client = client or httpx.Client(timeout=timeout)
        self._owns_client = client is None
        self._clock = monotonic or time.perf_counter

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def sanitize(self, message: str) -> str:
        value = message.replace(self._key, "<redacted-api-key>")
        value = _BEARER_RE.sub("Bearer <redacted-api-key>", value)
        value = _IMAGE_DATA_RE.sub("<redacted-image-data>", value)
        return value[:1000]

    def _safe_provider_error_value(self, value: object) -> str | None:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, (int, float)):
            return str(value)
        if not isinstance(value, str):
            return None
        if '"messages"' in value or "image_url" in value:
            return "<redacted-request-payload>"
        bounded = " ".join(value.split())[:600]
        return self.sanitize(bounded)

    def _provider_error_detail(self, body: Mapping[str, object] | None) -> str | None:
        if body is None:
            return None
        details: list[str] = []
        error = body.get("error")
        if isinstance(error, str):
            if value := self._safe_provider_error_value(error):
                details.append(f"message={value}")
        elif isinstance(error, Mapping):
            for key in ("code", "type", "message"):
                if value := self._safe_provider_error_value(error.get(key)):
                    details.append(f"{key}={value}")
            metadata = error.get("metadata")
            if isinstance(metadata, Mapping):
                for key in (
                    "provider_name",
                    "provider",
                    "status",
                    "reason",
                    "parameter",
                    "raw",
                ):
                    if value := self._safe_provider_error_value(metadata.get(key)):
                        details.append(f"metadata.{key}={value}")
        if value := self._safe_provider_error_value(body.get("provider")):
            details.append(f"provider={value}")
        return self.sanitize("; ".join(details)) if details else None

    def prepare(
        self, artifact: FullPageImageArtifact, root: Path
    ) -> tuple[str, bytes, float, int, int]:
        image = _verified_page_bytes(root, artifact)
        payload = self._payload(artifact, image)
        stripped = json.loads(json.dumps(payload, ensure_ascii=False))
        stripped["messages"][1]["content"][1]["image_url"]["url"] = ""
        text_tokens = len(_json_bytes(stripped))
        image_tokens = self.candidate.predicted_image_tokens(
            artifact.transmitted_width_px, artifact.transmitted_height_px
        )
        completion_rate = max(
            self.candidate.output_usd_per_million_tokens,
            self.candidate.internal_reasoning_usd_per_million_tokens,
        )
        estimate = (
            (text_tokens + image_tokens) * self.candidate.input_usd_per_million_tokens
            + self.identity.max_output_tokens * completion_rate
        ) / 1_000_000
        return (
            page_vision_request_sha256(self.identity, artifact),
            _json_bytes(payload),
            estimate,
            text_tokens,
            image_tokens,
        )

    def review_prepared(
        self,
        *,
        artifact: FullPageImageArtifact,
        request_sha256: str,
        payload_bytes: bytes,
        estimate: float,
        text_tokens: int,
        image_tokens: int,
    ) -> tuple[VisionPageObservation, str | None]:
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
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    max(0.0, self._clock() - started),
                    "transport",
                    "transport-error",
                    self.sanitize(f"OpenRouter page request failed: {error}"),
                    None,
                    None,
                )
            ) from None
        latency = max(0.0, self._clock() - started)
        invalid_response_json = False
        try:
            decoded_response = response.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            decoded_response = None
            invalid_response_json = True
        body = decoded_response if isinstance(decoded_response, Mapping) else None
        structured = _structured_text(body)
        if not 200 <= response.status_code < 300:
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "http",
                    "http-error",
                    (
                        f"OpenRouter HTTP {response.status_code}: {detail}"
                        if (detail := self._provider_error_detail(body)) is not None
                        else f"OpenRouter HTTP {response.status_code}"
                    ),
                    body,
                    None,
                )
            )
        if body is None:
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    (
                        "invalid-response-json"
                        if invalid_response_json
                        else "invalid-response-envelope"
                    ),
                    (
                        "OpenRouter response contained invalid JSON"
                        if invalid_response_json
                        else "OpenRouter response must be one JSON object"
                    ),
                    None,
                    structured,
                )
            )
        if body.get("error") is not None or not _completion_finished(body):
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "provider",
                    "provider-error",
                    "OpenRouter page observation did not finish successfully",
                    body,
                    structured,
                )
            )
        provider = _returned_provider(body)
        if provider is not None and not _provider_equivalent(
            provider, self.candidate.provider
        ):
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    "provider-mismatch",
                    "selected provider differs from the pinned provider",
                    body,
                    structured,
                )
            )
        resolved_model = body.get("model")
        if resolved_model != self.candidate.model:
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    "model-mismatch",
                    "resolved model differs from the exact candidate model",
                    body,
                    structured,
                )
            )
        if structured is None:
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    "invalid-response-envelope",
                    "response is missing one bounded structured result",
                    body,
                    None,
                )
            )
        try:
            result = VisionPageObservationPayload.model_validate_json(structured)
        except ValidationError as error:
            outcome: ValidationOutcome = (
                "malformed-structured-json"
                if any(item["type"] == "json_invalid" for item in error.errors())
                else "structured-schema-invalid"
            )
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    outcome,
                    self.sanitize(
                        f"structured page observation failed validation: {error}"
                    ),
                    body,
                    structured,
                )
            ) from None
        if (
            result.document_id != artifact.document_id
            or result.page_index != artifact.page_index
            or result.input_image_sha256 != artifact.image_sha256
            or result.input_width_px != artifact.transmitted_width_px
            or result.input_height_px != artifact.transmitted_height_px
        ):
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    "identity-mismatch",
                    "observation identity differs from the transmitted page",
                    body,
                    structured,
                )
            )
        try:
            usage, actual_cost = _usage(body), _cost(body)
        except TranslationSchemaError as error:
            raise PageVisionReviewError(
                self._failure(
                    artifact,
                    request_sha256,
                    estimate,
                    text_tokens,
                    image_tokens,
                    latency,
                    "schema",
                    "invalid-response-envelope",
                    str(error),
                    body,
                    structured,
                )
            ) from None
        provenance = self._provenance(
            artifact,
            request_sha256,
            estimate,
            text_tokens,
            image_tokens,
            latency,
            "strict-schema-valid",
            resolved_model=self.candidate.model,
            provider=provider or self.candidate.provider,
            usage=usage,
            actual_cost=actual_cost,
        )
        response_id = body.get("id")
        return (
            VisionPageObservation(observation=result, provenance=provenance),
            response_id if isinstance(response_id, str) and response_id else None,
        )

    def _payload(
        self, artifact: FullPageImageArtifact, image: bytes
    ) -> dict[str, object]:
        input_identity = _json_bytes(
            {
                "document_id": artifact.document_id,
                "page_index": artifact.page_index,
                "input_image_sha256": artifact.image_sha256,
                "input_width_px": artifact.transmitted_width_px,
                "input_height_px": artifact.transmitted_height_px,
            }
        ).decode("utf-8")
        payload: dict[str, object] = {
            "model": self.candidate.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Observe only the single complete rendered origami page. Return every "
                        "visible textual region and protected standalone marker in reading "
                        "order. Every polygon coordinate must be a decimal from 0.0 to 1.0: "
                        "divide x pixels by input_width_px and y pixels by input_height_px; "
                        "never return pixel coordinates. A pure diagram marker must set "
                        "is_textual=false; source words set is_textual=true. Preserve "
                        "measurements, Latin labels, diagram references, and standalone step "
                        "numbers exactly. Below 0.95 confidence, uncertainty_reason must state "
                        "the uncertainty; otherwise it may be empty. Never guess or drop "
                        "unreadable evidence. Observation IDs never replace canonical OCR IDs. "
                        "Set schema_version to 1 and return only the strict "
                        f"schema. Prompt version: {self.identity.prompt_version}."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": input_identity},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(image).decode("ascii")
                            },
                        },
                    ],
                },
            ],
            "provider": {
                "only": [self.candidate.provider],
                "allow_fallbacks": False,
                "zdr": self.identity.zdr,
                "require_parameters": True,
                "max_price": {
                    "prompt": self.candidate.input_usd_per_million_tokens,
                    "completion": self.candidate.output_usd_per_million_tokens,
                },
            },
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "origami_full_page_observation_v2",
                    "strict": True,
                    "schema": page_vision_response_schema(),
                },
            },
            "temperature": 0.0,
            "stream": False,
        }
        payload[self.candidate.output_token_parameter] = self.identity.max_output_tokens
        return payload

    def _provenance(
        self,
        artifact: FullPageImageArtifact,
        request_sha256: str,
        estimate: float,
        text_tokens: int,
        image_tokens: int,
        latency: float,
        outcome: ValidationOutcome,
        *,
        resolved_model: str | None,
        provider: str | None,
        usage: VisionUsage | None,
        actual_cost: float | None,
    ) -> PageVisionCallProvenance:
        return PageVisionCallProvenance(
            requested_model=self.candidate.model,
            resolved_model=resolved_model,
            provider=provider,
            endpoint_tag=self.candidate.endpoint_tag,
            zdr=self.identity.zdr,
            vision_upload_scope="crops_and_full_pages",
            vision_input_mode="full_page_benchmark",
            prompt_version=self.identity.prompt_version,
            response_schema_version=PAGE_VISION_RESPONSE_SCHEMA_VERSION,
            request_sha256=request_sha256,
            candidate_identity_sha256=self.identity.identity_sha256,
            document_id=artifact.document_id,
            page_index=artifact.page_index,
            source_image_sha256=artifact.source_image_sha256,
            transmitted_image_sha256=artifact.image_sha256,
            source_width_px=artifact.source_width_px,
            source_height_px=artifact.source_height_px,
            transmitted_width_px=artifact.transmitted_width_px,
            transmitted_height_px=artifact.transmitted_height_px,
            preparation_policy_sha256=artifact.preparation_policy.identity_sha256(),
            usage=usage,
            actual_cost=actual_cost,
            predicted_cost=estimate,
            predicted_text_tokens=text_tokens,
            predicted_image_tokens=image_tokens,
            latency_seconds=latency,
            validation_outcome=outcome,
        )

    def _failure(
        self,
        artifact: FullPageImageArtifact,
        request_sha256: str,
        estimate: float,
        text_tokens: int,
        image_tokens: int,
        latency: float,
        error_type: FailureType,
        outcome: ValidationOutcome,
        message: str,
        body: Mapping[str, object] | None,
        structured: str | None,
    ) -> PageVisionFailureReceipt:
        usage: VisionUsage | None = None
        actual_cost: float | None = None
        if body is not None:
            try:
                usage = _usage(body)
            except (TranslationSchemaError, ValidationError):
                pass
            try:
                actual_cost = _cost(body)
            except TranslationSchemaError:
                pass
        resolved = body.get("model") if body is not None else None
        provenance = self._provenance(
            artifact,
            request_sha256,
            estimate,
            text_tokens,
            image_tokens,
            latency,
            outcome,
            resolved_model=resolved if isinstance(resolved, str) and resolved else None,
            provider=_returned_provider(body) if body is not None else None,
            usage=usage,
            actual_cost=actual_cost,
        )
        return PageVisionFailureReceipt(
            request_sha256=request_sha256,
            candidate_identity_sha256=self.identity.identity_sha256,
            page_index=artifact.page_index,
            error_type=error_type,
            message=self.sanitize(message),
            provenance=provenance,
            structured_output_text=(
                self.sanitize(structured) if structured is not None else None
            ),
        )


def _page_matches(
    truth: Sequence[VisionTruthRegion],
    observed: Sequence[VisionObservedRegion],
    threshold: float,
) -> list[tuple[int, int, float]]:
    ious = [
        [
            polygon_iou(truth_region.polygon, observed_region.polygon)
            for observed_region in observed
        ]
        for truth_region in truth
    ]
    adjacency = [
        [
            index
            for score, index in sorted(
                ((row[index], index) for index in range(len(observed))),
                reverse=True,
            )
            if score + 1e-12 >= threshold
        ]
        for row in ious
    ]
    observed_matches: dict[int, int] = {}

    def augment(truth_index: int, seen: set[int]) -> bool:
        for observed_index in adjacency[truth_index]:
            if observed_index in seen:
                continue
            seen.add(observed_index)
            previous = observed_matches.get(observed_index)
            if previous is None or augment(previous, seen):
                observed_matches[observed_index] = truth_index
                return True
        return False

    for truth_index in range(len(adjacency)):
        augment(truth_index, set())
    return sorted(
        (truth_index, observed_index, ious[truth_index][observed_index])
        for observed_index, truth_index in observed_matches.items()
    )


def _edit_distance(first: str, second: str) -> int:
    previous = list(range(len(second) + 1))
    for first_index, first_character in enumerate(first, start=1):
        current = [first_index]
        for second_index, second_character in enumerate(second, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[second_index] + 1,
                    previous[second_index - 1] + (first_character != second_character),
                )
            )
        previous = current
    return previous[-1]


def _region_weight(region: VisionTruthRegion, policy: VisionPageScoringPolicy) -> float:
    weights = {
        "measurement": policy.measurement_weight,
        "latin_label": policy.latin_label_weight,
        "diagram_reference": policy.diagram_reference_weight,
        "standalone_step_number": policy.standalone_step_number_weight,
        "fold_direction": policy.fold_direction_weight,
        "paper_name": policy.paper_name_weight,
    }
    return policy.transcription_weight + sum(
        weights[item.kind] for item in region.protected_tokens
    )


def _contains_exact_token(text: str, token: str) -> bool:
    normalized_text = unicodedata.normalize("NFC", text)
    normalized_token = unicodedata.normalize("NFC", token)
    if any(
        character.isascii() and character.isalnum() for character in normalized_token
    ):
        return (
            re.search(
                rf"(?<![A-Za-z0-9]){re.escape(normalized_token)}(?![A-Za-z0-9])",
                normalized_text,
            )
            is not None
        )
    return normalized_token in normalized_text


def _token_preserved(
    token: VisionProtectedToken, observed: VisionObservedRegion
) -> bool:
    detected: dict[ProtectedTokenKind, tuple[str, ...] | None] = {
        "measurement": observed.measurements,
        "latin_label": observed.latin_labels,
        "diagram_reference": observed.diagram_references,
        "standalone_step_number": observed.standalone_step_numbers,
        "fold_direction": None,
        "paper_name": None,
    }
    exact_detection = detected[token.kind]
    return (
        exact_detection is None or token.text in exact_detection
    ) and _contains_exact_token(observed.transcription, token.text)


def score_vision_page_candidates(
    candidates: Sequence[PageVisionCandidateIdentity],
    truth_pages: Sequence[VisionPageTruth],
    observations: Mapping[tuple[str, int], VisionPageObservation],
    attempts: Sequence[VisionPageBenchmarkAttempt],
    *,
    policy: VisionPageScoringPolicy,
) -> tuple[VisionCandidatePageMetrics, ...]:
    """Score identical pages deterministically and never select a candidate."""

    truth_by_page = {item.page_index: item for item in truth_pages}
    if tuple(truth_by_page) != PAGE_VISION_BENCHMARK_PAGE_INDEXES:
        raise ValueError("scoring requires the exact nine-page truth packet")
    attempt_by_key = {
        (item.candidate_identity_sha256, item.page_index): item for item in attempts
    }
    result = []
    for identity in candidates:
        candidate_observations = {
            page: observations[(identity.identity_sha256, page)]
            for page in PAGE_VISION_BENCHMARK_PAGE_INDEXES
            if (identity.identity_sha256, page) in observations
        }
        truth_total = sum(len(page.regions) for page in truth_pages)
        observed_total = sum(
            len(item.observation.regions) for item in candidate_observations.values()
        )
        threshold_metrics = []
        primary_matches: dict[int, list[tuple[int, int, float]]] = {}
        for threshold_index, threshold in enumerate(policy.polygon_iou_thresholds):
            matched = 0
            for page_index in PAGE_VISION_BENCHMARK_PAGE_INDEXES:
                observation = candidate_observations.get(page_index)
                page_matches = _page_matches(
                    truth_by_page[page_index].regions,
                    observation.observation.regions if observation is not None else (),
                    threshold,
                )
                matched += len(page_matches)
                if threshold_index == 0:
                    primary_matches[page_index] = page_matches
            precision = (
                matched / observed_total
                if observed_total
                else (1.0 if truth_total == 0 else 0.0)
            )
            recall = matched / truth_total if truth_total else 1.0
            threshold_metrics.append(
                PolygonThresholdMetrics(
                    iou_threshold=threshold,
                    matched_regions=matched,
                    truth_regions=truth_total,
                    observed_regions=observed_total,
                    precision=precision,
                    recall=recall,
                    f1=(
                        2 * precision * recall / (precision + recall)
                        if precision + recall
                        else 0.0
                    ),
                )
            )
        missed: list[VisionUnmatchedRegion] = []
        false_positives: list[VisionUnmatchedRegion] = []
        weighted_edits = 0.0
        weighted_reference = 0.0
        concordant_pairs = 0
        ordered_pairs = 0
        token_counts: dict[ProtectedTokenKind, list[int]] = {
            kind: [0, 0]
            for kind in (
                "measurement",
                "latin_label",
                "diagram_reference",
                "standalone_step_number",
                "fold_direction",
                "paper_name",
            )
        }
        hard_cases: dict[HardCaseName, bool] = {
            "page_8_in": False,
            "page_29_paper_name": False,
            "page_112_diagram_marker": False,
        }
        for page_index in PAGE_VISION_BENCHMARK_PAGE_INDEXES:
            truth_page = truth_by_page[page_index]
            observation = candidate_observations.get(page_index)
            observed_regions = (
                observation.observation.regions if observation is not None else ()
            )
            matches = primary_matches[page_index]
            matched_truth = {item[0] for item in matches}
            matched_observed = {item[1] for item in matches}
            missed.extend(
                VisionUnmatchedRegion(
                    page_index=page_index, region_id=region.truth_region_id
                )
                for index, region in enumerate(truth_page.regions)
                if index not in matched_truth
            )
            false_positives.extend(
                VisionUnmatchedRegion(
                    page_index=page_index, region_id=region.observation_id
                )
                for index, region in enumerate(observed_regions)
                if index not in matched_observed
            )
            for first in range(len(matches)):
                for second in range(first + 1, len(matches)):
                    ordered_pairs += 1
                    if matches[first][1] < matches[second][1]:
                        concordant_pairs += 1
            observed_for_truth = {
                truth_index: observed_index
                for truth_index, observed_index, _ in matches
            }
            for truth_index, truth_region in enumerate(truth_page.regions):
                observed_index = observed_for_truth.get(truth_index)
                observed_region = (
                    observed_regions[observed_index]
                    if observed_index is not None
                    else None
                )
                reference = canonicalize_text(truth_region.transcription)
                prediction = canonicalize_text(
                    observed_region.transcription if observed_region is not None else ""
                )
                weight = _region_weight(truth_region, policy)
                weighted_edits += weight * _edit_distance(reference, prediction)
                weighted_reference += weight * max(1, len(reference))
                hard_case_preserved = (
                    observed_region is not None
                    and observed_region.is_textual == truth_region.is_textual
                )
                for token in truth_region.protected_tokens:
                    preserved = observed_region is not None and _token_preserved(
                        token, observed_region
                    )
                    token_counts[token.kind][0] += 1
                    token_counts[token.kind][1] += int(preserved)
                    hard_case_preserved = hard_case_preserved and preserved
                if truth_region.hard_case is not None:
                    hard_cases[truth_region.hard_case] = hard_case_preserved
        candidate_attempts = [
            attempt_by_key[(identity.identity_sha256, page)]
            for page in PAGE_VISION_BENCHMARK_PAGE_INDEXES
        ]
        usages = [item.usage for item in candidate_attempts if item.usage is not None]
        result.append(
            VisionCandidatePageMetrics(
                candidate_identity_sha256=identity.identity_sha256,
                strict_schema_pages=len(candidate_observations),
                strict_schema_completion_rate=(
                    len(candidate_observations)
                    / len(PAGE_VISION_BENCHMARK_PAGE_INDEXES)
                ),
                polygon_metrics=tuple(threshold_metrics),
                task_weighted_character_error_rate=(
                    weighted_edits / weighted_reference if weighted_reference else 0.0
                ),
                reading_order_accuracy=(
                    concordant_pairs / ordered_pairs if ordered_pairs else 1.0
                ),
                protected_tokens={
                    kind: VisionProtectedTokenMetrics(
                        total=counts[0],
                        preserved=counts[1],
                        exact_rate=counts[1] / counts[0] if counts[0] else 1.0,
                    )
                    for kind, counts in token_counts.items()
                },
                missed_regions=tuple(missed),
                false_positives=tuple(false_positives),
                unmatched_observations=tuple(false_positives),
                hard_cases=VisionHardCaseOutcomes(**hard_cases),
                total_latency_seconds=sum(
                    item.latency_seconds for item in candidate_attempts
                ),
                prompt_tokens=sum(item.prompt_tokens for item in usages),
                completion_tokens=sum(item.completion_tokens for item in usages),
                total_tokens=sum(item.total_tokens for item in usages),
                measured_cost=sum(
                    (item.actual_cost or 0.0) for item in candidate_attempts
                ),
                cache_reuse_count=sum(item.cache_hit for item in candidate_attempts),
            )
        )
    return tuple(result)


def _provenance_matches_candidate(
    provenance: PageVisionCallProvenance,
    identity: PageVisionCandidateIdentity,
    artifact: FullPageImageArtifact,
    request_sha256: str,
    *,
    success: bool,
) -> bool:
    candidate = identity.candidate
    return (
        provenance.request_sha256 == request_sha256
        and provenance.candidate_identity_sha256 == identity.identity_sha256
        and provenance.requested_model == candidate.model
        and (
            provenance.resolved_model == candidate.model
            if success
            else provenance.resolved_model in (None, candidate.model)
        )
        and (
            provenance.provider is None
            or _provider_equivalent(provenance.provider, candidate.provider)
        )
        and provenance.endpoint_tag == candidate.endpoint_tag
        and provenance.zdr == identity.zdr
        and provenance.vision_upload_scope == "crops_and_full_pages"
        and provenance.vision_input_mode == "full_page_benchmark"
        and provenance.prompt_version == identity.prompt_version
        and provenance.response_schema_version == identity.response_schema_version
        and provenance.document_id == artifact.document_id
        and provenance.page_index == artifact.page_index
        and provenance.source_image_sha256 == artifact.source_image_sha256
        and provenance.transmitted_image_sha256 == artifact.image_sha256
        and provenance.source_width_px == artifact.source_width_px
        and provenance.source_height_px == artifact.source_height_px
        and provenance.transmitted_width_px == artifact.transmitted_width_px
        and provenance.transmitted_height_px == artifact.transmitted_height_px
        and provenance.preparation_policy_sha256
        == artifact.preparation_policy.identity_sha256()
    )


def _cached_observation(
    root: Path,
    identity: PageVisionCandidateIdentity,
    artifact: FullPageImageArtifact,
    request_sha256: str,
    observation_relative_path: str,
    response_relative_path: str,
) -> tuple[VisionPageObservation, PageVisionResponseReceipt] | None:
    observation_path = root / PurePosixPath(observation_relative_path)
    response_path = root / PurePosixPath(response_relative_path)
    if not observation_path.is_file() or not response_path.is_file():
        return None
    try:
        observation_payload = _read(observation_path)
        observation = VisionPageObservation.model_validate_json(observation_payload)
        receipt = PageVisionResponseReceipt.model_validate_json(_read(response_path))
    except (OSError, ValueError):
        return None
    provenance = observation.provenance
    if (
        receipt.request_sha256 != request_sha256
        or receipt.candidate_identity_sha256 != identity.identity_sha256
        or receipt.page_index != artifact.page_index
        or receipt.observation_relative_path != observation_relative_path
        or receipt.observation_sha256 != _sha(observation_payload)
        or not _provenance_matches_candidate(
            provenance,
            identity,
            artifact,
            request_sha256,
            success=True,
        )
        or provenance.request_sha256 != request_sha256
        or provenance.candidate_identity_sha256 != identity.identity_sha256
        or provenance.document_id != artifact.document_id
        or provenance.page_index != artifact.page_index
        or provenance.source_image_sha256 != artifact.source_image_sha256
        or provenance.transmitted_image_sha256 != artifact.image_sha256
        or provenance.preparation_policy_sha256
        != artifact.preparation_policy.identity_sha256()
    ):
        return None
    return observation, receipt


def _cached_failure(
    root: Path,
    identity: PageVisionCandidateIdentity,
    artifact: FullPageImageArtifact,
    request_sha256: str,
    failure_relative_path: str,
) -> PageVisionFailureReceipt | None:
    path = root / PurePosixPath(failure_relative_path)
    if not path.is_file():
        return None
    try:
        receipt = PageVisionFailureReceipt.model_validate_json(_read(path))
    except (OSError, ValueError):
        return None
    provenance = receipt.provenance
    if (
        provenance.actual_cost is None
        or receipt.request_sha256 != request_sha256
        or receipt.candidate_identity_sha256 != identity.identity_sha256
        or receipt.page_index != artifact.page_index
        or not _provenance_matches_candidate(
            provenance,
            identity,
            artifact,
            request_sha256,
            success=False,
        )
        or provenance.request_sha256 != request_sha256
        or provenance.candidate_identity_sha256 != identity.identity_sha256
        or provenance.document_id != artifact.document_id
        or provenance.page_index != artifact.page_index
        or provenance.source_image_sha256 != artifact.source_image_sha256
        or provenance.transmitted_image_sha256 != artifact.image_sha256
        or provenance.source_width_px != artifact.source_width_px
        or provenance.source_height_px != artifact.source_height_px
        or provenance.transmitted_width_px != artifact.transmitted_width_px
        or provenance.transmitted_height_px != artifact.transmitted_height_px
        or provenance.preparation_policy_sha256
        != artifact.preparation_policy.identity_sha256()
    ):
        return None
    return receipt


def _failure_attempt(
    receipt: PageVisionFailureReceipt,
    failure_relative_path: str,
    *,
    cache_hit: bool,
) -> VisionPageBenchmarkAttempt:
    provenance = receipt.provenance
    return VisionPageBenchmarkAttempt(
        candidate_identity_sha256=receipt.candidate_identity_sha256,
        page_index=receipt.page_index,
        request_sha256=receipt.request_sha256,
        estimated_cost=provenance.predicted_cost,
        cache_hit=cache_hit,
        status="failure",
        observation_relative_path=None,
        response_relative_path=None,
        failure_relative_path=failure_relative_path,
        actual_cost=provenance.actual_cost,
        latency_seconds=provenance.latency_seconds,
        usage=provenance.usage,
    )


def _success_attempt(
    receipt: PageVisionResponseReceipt,
    observation_relative_path: str,
    response_relative_path: str,
    *,
    cache_hit: bool,
) -> VisionPageBenchmarkAttempt:
    provenance = receipt.provenance
    return VisionPageBenchmarkAttempt(
        candidate_identity_sha256=receipt.candidate_identity_sha256,
        page_index=receipt.page_index,
        request_sha256=receipt.request_sha256,
        estimated_cost=provenance.predicted_cost,
        cache_hit=cache_hit,
        status="success",
        observation_relative_path=observation_relative_path,
        response_relative_path=response_relative_path,
        failure_relative_path=None,
        actual_cost=provenance.actual_cost,
        latency_seconds=provenance.latency_seconds,
        usage=provenance.usage,
    )


def benchmark_vision_pages(
    source_images: Mapping[int, Path],
    truth_manifest_path: Path,
    candidates: Sequence[VisionCandidate],
    output_dir: Path,
    *,
    document_id: str,
    vision_upload_scope: VisionUploadScope,
    dpi: int,
    zdr: bool,
    max_output_tokens: int,
    timeout: float,
    preparation_policy: PageVisionPreparationPolicy | None = None,
    required_candidates: Sequence[VisionCandidate] = (),
    scoring_policy: VisionPageScoringPolicy | None = None,
    prompt_version: str = PAGE_VISION_PROMPT_VERSION,
    client_factory: Callable[[VisionCandidate], httpx.Client] | None = None,
    monotonic: Callable[[], float] | None = None,
) -> VisionPageBenchmarkReport:
    """Run only the explicit full-page comparison; never mutate OCR defaults."""

    if vision_upload_scope != "crops_and_full_pages":
        raise ValueError(
            "full-page benchmark requires vision_upload_scope='crops_and_full_pages'"
        )
    if tuple(sorted(source_images)) != PAGE_VISION_BENCHMARK_PAGE_INDEXES:
        raise ValueError(
            "source images must be exactly PDF pages "
            "1, 8, 9, 10, 13, 29, 74, 81, and 112"
        )
    candidate_list = tuple(candidates)
    if len(candidate_list) < 2:
        raise ValueError(
            "full-page benchmark requires at least primary and fallback candidates"
        )
    policy = preparation_policy or PageVisionPreparationPolicy()
    scoring = scoring_policy or VisionPageScoringPolicy()
    missing_required = [
        item for item in required_candidates if item not in candidate_list
    ]
    if missing_required:
        raise ValueError(
            "benchmark candidates must include every configured corrective "
            f"primary/fallback route: {[item.model for item in missing_required]}"
        )
    identities = tuple(
        page_vision_candidate_identity(
            candidate,
            preparation_policy=policy,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            prompt_version=prompt_version,
        )
        for candidate in candidate_list
    )
    if len({item.identity_sha256 for item in identities}) != len(identities):
        raise ValueError("benchmark candidate identities must be unique")

    with tempfile.TemporaryDirectory(prefix="origami-page-vision-") as temporary:
        temporary_root = Path(temporary)
        prepared: dict[int, FullPageImageArtifact] = {}
        for page_index in PAGE_VISION_BENCHMARK_PAGE_INDEXES:
            result = prepare_full_page_image(
                Path(source_images[page_index]),
                temporary_root / f"p{page_index + 1:04d}",
                document_id=document_id,
                page_index=page_index,
                policy=policy,
            )
            if isinstance(result, FullPageImageUnavailable):
                raise ValueError(  # noqa: TRY004 -- unavailable is a valid result state
                    f"full-page input unavailable for page {page_index + 1}: "
                    f"{result.reason}"
                )
            prepared[page_index] = result
        truth_manifest, truth_pages = load_vision_page_truth(
            truth_manifest_path, expected_images=prepared
        )
        if truth_manifest.document_id != document_id:
            raise ValueError("truth manifest belongs to a different document")
        truth_manifest_sha256 = _sha_path(truth_manifest_path)
        pages = tuple(
            prepared[index].model_copy(
                update={"relative_path": f"pages/p{index + 1:04d}/input.png"}
            )
            for index in PAGE_VISION_BENCHMARK_PAGE_INDEXES
        )
        manifest_fields = {
            "schema_version": 1,
            "document_id": document_id,
            "dpi": dpi,
            "vision_upload_scope": "crops_and_full_pages",
            "vision_input_mode": "full_page_benchmark",
            "zdr": zdr,
            "prompt_version": prompt_version,
            "response_schema_version": PAGE_VISION_RESPONSE_SCHEMA_VERSION,
            "preparation_policy": policy,
            "truth_manifest_sha256": truth_manifest_sha256,
            "scoring_policy": scoring,
            "scoring_policy_sha256": scoring.identity_sha256(),
            "candidates": identities,
            "pages": pages,
        }
        serialized_fields = {
            key: (
                value.model_dump(mode="json")
                if isinstance(value, StrictModel)
                else [
                    item.model_dump(mode="json")
                    if isinstance(item, StrictModel)
                    else item
                    for item in value
                ]
                if isinstance(value, tuple)
                else value
            )
            for key, value in manifest_fields.items()
        }
        config_id = _sha(_json_bytes(serialized_fields))
        manifest = VisionPageBenchmarkManifest(config_id=config_id, **manifest_fields)
        root = Path(output_dir) / f"{dpi}dpi" / config_id
        for page_index, artifact in zip(
            PAGE_VISION_BENCHMARK_PAGE_INDEXES, pages, strict=True
        ):
            temporary_image = temporary_root / f"p{page_index + 1:04d}" / "input.png"
            atomic_write_bytes(
                root / PurePosixPath(artifact.relative_path),
                _read(temporary_image),
            )
            atomic_write_json(
                root / f"pages/p{page_index + 1:04d}/{PAGE_VISION_INPUT_NAME}",
                artifact,
            )
        manifest_path = root / PAGE_VISION_MANIFEST_NAME
        atomic_write_json(manifest_path, manifest)

        load_dotenv(override=False)
        attempts: list[VisionPageBenchmarkAttempt] = []
        observations: dict[tuple[str, int], VisionPageObservation] = {}
        reviewers: list[OpenRouterPageVisionReviewer] = []
        try:
            for identity, candidate in zip(identities, candidate_list, strict=True):
                reviewer: OpenRouterPageVisionReviewer | None = None
                candidate_stem = f"c{identity.identity_sha256[:24]}"
                for artifact in pages:
                    request_sha256 = page_vision_request_sha256(identity, artifact)
                    page_dir = f"pages/p{artifact.page_index + 1:04d}"
                    observation_relative = (
                        f"{page_dir}/{candidate_stem}.observation.json"
                    )
                    response_relative = f"{page_dir}/{candidate_stem}.response.json"
                    failure_relative = f"{page_dir}/{candidate_stem}.failed.json"
                    cached = _cached_observation(
                        root,
                        identity,
                        artifact,
                        request_sha256,
                        observation_relative,
                        response_relative,
                    )
                    if cached is not None:
                        observation, receipt = cached
                        observations[
                            (identity.identity_sha256, artifact.page_index)
                        ] = observation
                        attempts.append(
                            _success_attempt(
                                receipt,
                                observation_relative,
                                response_relative,
                                cache_hit=True,
                            )
                        )
                        continue
                    cached_failure = _cached_failure(
                        root,
                        identity,
                        artifact,
                        request_sha256,
                        failure_relative,
                    )
                    if cached_failure is not None:
                        attempts.append(
                            _failure_attempt(
                                cached_failure,
                                failure_relative,
                                cache_hit=True,
                            )
                        )
                        continue
                    for stale in (observation_relative, response_relative):
                        stale_path = root / PurePosixPath(stale)
                        if stale_path.is_file():
                            stale_path.unlink()
                    if reviewer is None:
                        reviewer = OpenRouterPageVisionReviewer(
                            identity=identity,
                            timeout=timeout,
                            client=(
                                client_factory(candidate)
                                if client_factory is not None
                                else None
                            ),
                            monotonic=monotonic,
                        )
                        reviewers.append(reviewer)
                    (
                        prepared_sha,
                        payload,
                        estimate,
                        text_tokens,
                        image_tokens,
                    ) = reviewer.prepare(artifact, root)
                    if prepared_sha != request_sha256:
                        raise ValueError("prepared request identity changed")
                    try:
                        observation, response_id = reviewer.review_prepared(
                            artifact=artifact,
                            request_sha256=request_sha256,
                            payload_bytes=payload,
                            estimate=estimate,
                            text_tokens=text_tokens,
                            image_tokens=image_tokens,
                        )
                    except PageVisionReviewError as error:
                        atomic_write_json(
                            root / PurePosixPath(failure_relative),
                            error.receipt,
                        )
                        attempts.append(
                            _failure_attempt(
                                error.receipt,
                                failure_relative,
                                cache_hit=False,
                            )
                        )
                        continue
                    atomic_write_json(
                        root / PurePosixPath(observation_relative), observation
                    )
                    receipt = PageVisionResponseReceipt(
                        request_sha256=request_sha256,
                        candidate_identity_sha256=identity.identity_sha256,
                        page_index=artifact.page_index,
                        provider_response_id=response_id,
                        observation_relative_path=observation_relative,
                        observation_sha256=_sha_path(
                            root / PurePosixPath(observation_relative)
                        ),
                        provenance=observation.provenance,
                    )
                    atomic_write_json(root / PurePosixPath(response_relative), receipt)
                    old_failure = root / PurePosixPath(failure_relative)
                    if old_failure.is_file():
                        old_failure.unlink()
                    observations[(identity.identity_sha256, artifact.page_index)] = (
                        observation
                    )
                    attempts.append(
                        _success_attempt(
                            receipt,
                            observation_relative,
                            response_relative,
                            cache_hit=False,
                        )
                    )
        finally:
            for reviewer in reviewers:
                reviewer.close()
        metrics = score_vision_page_candidates(
            identities,
            truth_pages,
            observations,
            attempts,
            policy=scoring,
        )
        report = VisionPageBenchmarkReport(
            config_id=config_id,
            benchmark_manifest_sha256=_sha_path(manifest_path),
            truth_manifest_sha256=truth_manifest_sha256,
            scoring_policy_sha256=scoring.identity_sha256(),
            candidates=identities,
            page_indexes=PAGE_VISION_BENCHMARK_PAGE_INDEXES,
            attempts=tuple(attempts),
            metrics=metrics,
            network_requests=sum(not item.cache_hit for item in attempts),
            cache_hits=sum(item.cache_hit for item in attempts),
            estimated_network_cost=sum(
                item.estimated_cost for item in attempts if not item.cache_hit
            ),
            actual_network_cost=sum(
                (item.actual_cost or 0.0) for item in attempts if not item.cache_hit
            ),
        )
        atomic_write_json(root / PAGE_VISION_REPORT_NAME, report)
        create_vision_page_gate_template(root / PAGE_VISION_REPORT_NAME)
        return report


def create_vision_page_gate_decision(
    report_path: Path,
    *,
    reviewer: str,
    reviewed_at: datetime,
    decisions: Mapping[str, tuple[GateDisposition, GateDisposition]],
    independent_reviews: Mapping[str, VisionIndependentReviewEvidence] | None = None,
    yomitoku_baselines: Mapping[str, VisionYomiTokuBaselineEvidence] | None = None,
) -> VisionPageGateDecision:
    """Persist reviewed outcomes for every exact candidate; infer none."""

    report_file = Path(report_path)
    report = read_vision_page_benchmark_report(report_file)
    candidate_ids = [item.identity_sha256 for item in report.candidates]
    if set(decisions) != set(candidate_ids) or len(decisions) != len(candidate_ids):
        raise ValueError(
            "gate decisions must cover every exact candidate identity once"
        )
    reviews = independent_reviews or {}
    baselines = yomitoku_baselines or {}
    if not set(reviews).issubset(candidate_ids) or not set(baselines).issubset(
        candidate_ids
    ):
        raise ValueError("gate review evidence names an ineligible candidate")
    metrics = {item.candidate_identity_sha256: item for item in report.metrics}
    results = []
    for candidate in report.candidates:
        identity = candidate.identity_sha256
        repair, ocr = decisions[identity]
        independent = reviews.get(identity)
        baseline = baselines.get(identity)
        evidence = list(_candidate_evidence(report, report_file, identity))
        if independent is not None:
            evidence.append(independent.evidence)
        if baseline is not None:
            evidence.append(baseline.evidence)
        results.append(
            VisionCandidateGateResult(
                candidate=candidate,
                repair_evidence=repair,
                ocr_layout_adapter=ocr,
                measured_criteria=_gate_criteria(metrics[identity]),
                evidence=tuple(evidence),
                independent_review=independent,
                yomitoku_baseline=baseline,
            )
        )
    gate = VisionPageGateDecision(
        config_id=report.config_id,
        benchmark_manifest_sha256=report.benchmark_manifest_sha256,
        truth_manifest_sha256=report.truth_manifest_sha256,
        scoring_policy_sha256=report.scoring_policy_sha256,
        report_sha256=_sha_path(report_file),
        reviewer=reviewer,
        reviewed_at=reviewed_at,
        results=tuple(results),
    )
    validate_vision_page_gate_decision(gate, report_file)
    atomic_write_json(report_file.parent / PAGE_VISION_GATE_NAME, gate)
    return gate


def read_full_page_image_artifact(path: Path) -> FullPagePreparationResult:
    payload = json.loads(_read(path))
    if not isinstance(payload, Mapping):
        raise TypeError("full-page image artifact must be one JSON object")
    if payload.get("status") == "available":
        return FullPageImageArtifact.model_validate(payload)
    return FullPageImageUnavailable.model_validate(payload)


def read_vision_page_benchmark_manifest(
    path: Path,
) -> VisionPageBenchmarkManifest:
    return VisionPageBenchmarkManifest.model_validate_json(_read(path))


def read_vision_page_benchmark_report(
    path: Path,
) -> VisionPageBenchmarkReport:
    report_path = Path(path)
    report = VisionPageBenchmarkReport.model_validate_json(_read(report_path))
    manifest_path = report_path.parent / PAGE_VISION_MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError("page benchmark report is missing its manifest")
    manifest = read_vision_page_benchmark_manifest(manifest_path)
    if (
        report.benchmark_manifest_sha256 != _sha_path(manifest_path)
        or report.config_id != manifest.config_id
        or report.truth_manifest_sha256 != manifest.truth_manifest_sha256
        or report.scoring_policy_sha256 != manifest.scoring_policy_sha256
        or report.candidates != manifest.candidates
    ):
        raise ValueError("page benchmark report identity differs from its manifest")
    return report


def _gate_criteria(metric: VisionCandidatePageMetrics) -> VisionGateMeasuredCriteria:
    token_metrics = tuple(metric.protected_tokens.values())
    total = sum(item.total for item in token_metrics)
    preserved = sum(item.preserved for item in token_metrics)
    return VisionGateMeasuredCriteria(
        strict_schema_completion_rate=metric.strict_schema_completion_rate,
        primary_region_recall=metric.polygon_metrics[0].recall,
        task_weighted_character_error_rate=metric.task_weighted_character_error_rate,
        reading_order_accuracy=metric.reading_order_accuracy,
        hard_cases=metric.hard_cases,
        critical_token_preservation_rate=(preserved / total if total else 1.0),
    )


def _evidence_reference(root: Path, relative_path: str) -> VisionEvidenceReference:
    confined = _relative(relative_path, "candidate evidence path")
    resolved_root = root.resolve(strict=True)
    artifact = (resolved_root / PurePosixPath(confined)).resolve(strict=True)
    if resolved_root not in artifact.parents:
        raise ValueError("candidate evidence path escapes the benchmark directory")
    return VisionEvidenceReference(
        relative_path=confined,
        sha256=_sha_path(artifact),
    )


def _validated_attempt_paths(
    report_file: Path,
    report: VisionPageBenchmarkReport,
    candidate: PageVisionCandidateIdentity,
) -> tuple[str, ...]:
    root = report_file.parent
    manifest = read_vision_page_benchmark_manifest(root / PAGE_VISION_MANIFEST_NAME)
    artifacts = {item.page_index: item for item in manifest.pages}
    paths: list[str] = []
    candidate_stem = f"c{candidate.identity_sha256[:24]}"
    for attempt in report.attempts:
        if attempt.candidate_identity_sha256 != candidate.identity_sha256:
            continue
        artifact = artifacts[attempt.page_index]
        request_sha256 = page_vision_request_sha256(candidate, artifact)
        page_dir = f"pages/p{attempt.page_index + 1:04d}"
        observation_path = f"{page_dir}/{candidate_stem}.observation.json"
        response_path = f"{page_dir}/{candidate_stem}.response.json"
        failure_path = f"{page_dir}/{candidate_stem}.failed.json"
        if attempt.request_sha256 != request_sha256:
            raise ValueError("candidate attempt request identity is stale")
        if attempt.status == "success":
            if (
                attempt.observation_relative_path != observation_path
                or attempt.response_relative_path != response_path
                or _cached_observation(
                    root,
                    candidate,
                    artifact,
                    request_sha256,
                    observation_path,
                    response_path,
                )
                is None
            ):
                raise ValueError(
                    "candidate success evidence path or receipt identity is stale"
                )
            paths.extend((observation_path, response_path))
        else:
            if attempt.failure_relative_path != failure_path:
                raise ValueError("candidate failure evidence path is not exact")
            receipt = PageVisionFailureReceipt.model_validate_json(
                _read(root / PurePosixPath(failure_path))
            )
            if (
                receipt.request_sha256 != request_sha256
                or receipt.candidate_identity_sha256 != candidate.identity_sha256
                or receipt.page_index != artifact.page_index
                or not _provenance_matches_candidate(
                    receipt.provenance,
                    candidate,
                    artifact,
                    request_sha256,
                    success=False,
                )
            ):
                raise ValueError("candidate failure receipt identity is stale")
            paths.append(failure_path)
    return tuple(paths)


def _candidate_evidence(
    report: VisionPageBenchmarkReport,
    report_file: Path,
    candidate_identity_sha256: str,
) -> tuple[VisionEvidenceReference, ...]:
    candidate = next(
        (
            item
            for item in report.candidates
            if item.identity_sha256 == candidate_identity_sha256
        ),
        None,
    )
    if candidate is None:
        raise ValueError("candidate evidence names an ineligible identity")
    paths = (
        PAGE_VISION_REPORT_NAME,
        *_validated_attempt_paths(report_file, report, candidate),
    )
    return tuple(_evidence_reference(report_file.parent, path) for path in paths)


def create_vision_page_gate_template(
    report_path: Path,
) -> VisionPageGateTemplate:
    """Write measured candidate rows with no inferred pass/fail decision."""

    report_file = Path(report_path)
    report = read_vision_page_benchmark_report(report_file)
    metrics = {item.candidate_identity_sha256: item for item in report.metrics}
    template = VisionPageGateTemplate(
        config_id=report.config_id,
        benchmark_manifest_sha256=report.benchmark_manifest_sha256,
        truth_manifest_sha256=report.truth_manifest_sha256,
        scoring_policy_sha256=report.scoring_policy_sha256,
        report_sha256=_sha_path(report_file),
        candidates=tuple(
            VisionCandidateGateTemplate(
                candidate=candidate,
                measured_criteria=_gate_criteria(metrics[candidate.identity_sha256]),
                evidence=_candidate_evidence(
                    report, report_file, candidate.identity_sha256
                ),
            )
            for candidate in report.candidates
        ),
    )
    atomic_write_json(report_file.parent / PAGE_VISION_GATE_TEMPLATE_NAME, template)
    return template


def read_vision_page_gate_template(path: Path) -> VisionPageGateTemplate:
    template_path = Path(path)
    template = VisionPageGateTemplate.model_validate_json(_read(template_path))
    report_path = template_path.parent / PAGE_VISION_REPORT_NAME
    if not report_path.is_file():
        raise ValueError("gate template is missing its benchmark report")
    report = read_vision_page_benchmark_report(report_path)
    metrics = {item.candidate_identity_sha256: item for item in report.metrics}
    if (
        template.config_id != report.config_id
        or template.benchmark_manifest_sha256 != report.benchmark_manifest_sha256
        or template.truth_manifest_sha256 != report.truth_manifest_sha256
        or template.scoring_policy_sha256 != report.scoring_policy_sha256
        or template.report_sha256 != _sha_path(report_path)
        or [item.candidate for item in template.candidates] != list(report.candidates)
    ):
        raise ValueError("gate template identity differs from its report")
    for item in template.candidates:
        if item.measured_criteria != _gate_criteria(
            metrics[item.candidate.identity_sha256]
        ) or item.evidence != _candidate_evidence(
            report, report_path, item.candidate.identity_sha256
        ):
            raise ValueError("gate template metrics or evidence differ from its report")
    return template


def validate_vision_page_gate_decision(
    gate: VisionPageGateDecision,
    report_path: Path,
) -> None:
    """Reject a gate whose candidates, metrics, hashes, or evidence are stale."""

    report_file = Path(report_path)
    report = read_vision_page_benchmark_report(report_file)
    if (
        gate.config_id != report.config_id
        or gate.benchmark_manifest_sha256 != report.benchmark_manifest_sha256
        or gate.truth_manifest_sha256 != report.truth_manifest_sha256
        or gate.scoring_policy_sha256 != report.scoring_policy_sha256
        or gate.report_sha256 != _sha_path(report_file)
    ):
        raise ValueError("gate decision hashes do not match the benchmark report")
    if [item.candidate for item in gate.results] != list(report.candidates):
        raise ValueError("gate decision does not cover the exact report candidates")
    metrics = {item.candidate_identity_sha256: item for item in report.metrics}
    for result in gate.results:
        identity = result.candidate.identity_sha256
        metric = metrics[identity]
        if result.measured_criteria != _gate_criteria(metric):
            raise ValueError("gate measured criteria differ from the report")
        expected_evidence = list(_candidate_evidence(report, report_file, identity))
        if result.independent_review is not None:
            expected_evidence.append(result.independent_review.evidence)
        if result.yomitoku_baseline is not None:
            expected_evidence.append(result.yomitoku_baseline.evidence)
        if result.evidence != tuple(expected_evidence):
            raise ValueError(
                "gate evidence does not exactly match this candidate and its reviews"
            )
        for reference in result.evidence:
            if (
                _evidence_reference(report_file.parent, reference.relative_path)
                != reference
            ):
                raise ValueError("gate evidence digest is stale")


def read_vision_page_gate_decision(path: Path) -> VisionPageGateDecision:
    gate_path = Path(path)
    gate = VisionPageGateDecision.model_validate_json(_read(gate_path))
    report_path = gate_path.parent / PAGE_VISION_REPORT_NAME
    if not report_path.is_file():
        raise ValueError("gate decision is missing its benchmark report")
    validate_vision_page_gate_decision(gate, report_path)
    return gate
