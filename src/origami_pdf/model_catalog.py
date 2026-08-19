"""Bounded, non-authoritative OpenRouter model metadata observations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from threading import Lock
from typing import Any, cast

import httpx
from pydantic import ValidationError

from .run_request import ModelPricingSnapshot, ModelSnapshot, RunRequest
from .translation import PINNED_MODEL_PRICING
from .translation.openrouter import (
    MAX_MODEL_CONTEXT_TOKENS,
    ModelReasoningCapability,
    ReasoningEffort,
)

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_ZDR_MODELS_URL = f"{OPENROUTER_MODELS_URL}?zdr=true"
MODEL_CATALOG_MAX_BYTES = 8 * 1024 * 1024
MODEL_CATALOG_MAX_MODELS = 10_000
MODEL_CATALOG_TIMEOUT_SECONDS = 2.0
_MODEL_CATALOG_CHUNK_BYTES = 64 * 1024
_REASONING_EFFORTS = frozenset(
    {"max", "xhigh", "high", "medium", "low", "minimal", "none"}
)
_MISSING = object()


class ModelCatalogError(RuntimeError):
    """Raised when an official metadata response cannot be observed safely."""


def _optional_integer(
    value: Mapping[str, Any],
    *names: str,
    maximum: int = MAX_MODEL_CONTEXT_TOKENS,
) -> int | None:
    observed: int | None = None
    for name in names:
        if name not in value or value[name] is None:
            continue
        candidate = value[name]
        if (
            not isinstance(candidate, int)
            or isinstance(candidate, bool)
            or candidate < 1
            or candidate > maximum
        ):
            raise ValueError(f"{name} is not a bounded positive integer")
        if observed is not None and observed != candidate:
            raise ValueError(f"conflicting values were reported for {names}")
        observed = candidate
    return observed


def _optional_boolean(value: Mapping[str, Any], name: str) -> bool | None:
    if name not in value or value[name] is None:
        return None
    candidate = value[name]
    if not isinstance(candidate, bool):
        raise TypeError(f"{name} is not a boolean")
    return candidate


def _observed_modalities(
    architecture: Mapping[str, Any], name: str
) -> tuple[str, ...] | None:
    if name not in architecture or architecture[name] is None:
        return None
    raw = architecture[name]
    if (
        not isinstance(raw, list)
        or len(raw) > 16
        or any(
            not isinstance(modality, str)
            or not modality.strip()
            or len(modality.strip()) > 64
            for modality in raw
        )
    ):
        raise ValueError(f"{name} is not a bounded string list")
    return tuple(sorted({modality.strip().lower() for modality in raw}))


def _reasoning_capability(record: Mapping[str, Any]) -> ModelReasoningCapability | None:
    parameters_value = record.get("supported_parameters", _MISSING)
    parameters: frozenset[str] | None
    if parameters_value is _MISSING or parameters_value is None:
        parameters = None
    else:
        if not isinstance(parameters_value, list) or any(
            not isinstance(parameter, str) for parameter in parameters_value
        ):
            raise ValueError("supported_parameters is not a string list")
        parameters = frozenset(parameters_value)

    raw = record.get("reasoning", _MISSING)
    if raw is False:
        return ModelReasoningCapability(supported=False, supports_max_tokens=False)
    if raw is _MISSING or raw is None:
        if parameters is None:
            return None
        supported = bool(parameters & {"reasoning", "reasoning_effort"})
        return ModelReasoningCapability(supported=supported)
    if not isinstance(raw, Mapping):
        raise TypeError("reasoning metadata is not an object")

    recognized = {
        "mandatory",
        "default_enabled",
        "default_effort",
        "supported_efforts",
        "supports_max_tokens",
        "minimum_budget_tokens",
        "min_budget_tokens",
        "min_tokens",
        "maximum_budget_tokens",
        "max_budget_tokens",
        "max_tokens",
    }
    if not recognized.intersection(raw):
        return None

    mandatory = _optional_boolean(raw, "mandatory")
    default_enabled = _optional_boolean(raw, "default_enabled")
    supports_max_tokens = _optional_boolean(raw, "supports_max_tokens")
    default_effort_value = raw.get("default_effort")
    if default_effort_value is not None and (
        not isinstance(default_effort_value, str)
        or default_effort_value not in _REASONING_EFFORTS
    ):
        raise ValueError("default_effort is not recognized")
    default_effort = (
        None
        if default_effort_value is None
        else cast(ReasoningEffort, default_effort_value)
    )
    efforts_value = raw.get("supported_efforts", [])
    if not isinstance(efforts_value, list) or any(
        not isinstance(effort, str) or effort not in _REASONING_EFFORTS
        for effort in efforts_value
    ):
        raise ValueError("supported_efforts contains an unrecognized effort")
    efforts: tuple[ReasoningEffort, ...] = tuple(
        cast(ReasoningEffort, effort) for effort in sorted(set(efforts_value))
    )
    minimum = _optional_integer(
        raw, "minimum_budget_tokens", "min_budget_tokens", "min_tokens"
    )
    maximum = _optional_integer(
        raw, "maximum_budget_tokens", "max_budget_tokens", "max_tokens"
    )
    return ModelReasoningCapability(
        supported=True,
        mandatory=mandatory is True,
        default_enabled=default_enabled,
        default_effort=default_effort,
        supported_efforts=efforts,
        supports_max_tokens=supports_max_tokens,
        minimum_budget_tokens=minimum,
        maximum_budget_tokens=maximum,
    )


def normalize_openrouter_model(
    value: object, *, observed_at: datetime
) -> ModelSnapshot | None:
    """Normalize one recognized official model record into the strict snapshot."""

    if not isinstance(value, Mapping):
        return None
    model = value.get("id")
    if (
        not isinstance(model, str)
        or not model
        or model != model.strip()
        or len(model) > 255
    ):
        return None
    try:
        context_length = _optional_integer(value, "context_length")
        top_provider_value = value.get("top_provider")
        top_provider = (
            top_provider_value if isinstance(top_provider_value, Mapping) else {}
        )
        provider_context = _optional_integer(top_provider, "context_length")
        if (
            context_length is not None
            and provider_context is not None
            and context_length != provider_context
        ):
            raise ValueError("model and top-provider context lengths conflict")
        context_length = context_length or provider_context
        max_output_tokens = _optional_integer(top_provider, "max_completion_tokens")
        reasoning = _reasoning_capability(value)
        architecture_value = value.get("architecture", _MISSING)
        input_modalities: tuple[str, ...] | None = None
        output_modalities: tuple[str, ...] | None = None
        if architecture_value is not _MISSING and architecture_value is not None:
            if not isinstance(architecture_value, Mapping):
                raise TypeError("architecture metadata is not an object")
            input_modalities = _observed_modalities(
                architecture_value, "input_modalities"
            )
            output_modalities = _observed_modalities(
                architecture_value, "output_modalities"
            )
        if (
            context_length is None
            and max_output_tokens is None
            and reasoning is None
            and input_modalities is None
            and output_modalities is None
        ):
            return None
        return ModelSnapshot(
            model=model,
            context_length_tokens=context_length,
            max_output_tokens=max_output_tokens,
            reasoning=reasoning,
            input_modalities=input_modalities or (),
            output_modalities=output_modalities or (),
            image_input=(
                None if input_modalities is None else "image" in input_modalities
            ),
            route_available=None,
            zdr_route_available=None,
            capability_verified=True,
            observed_at=observed_at,
            source=OPENROUTER_MODELS_URL,
        )
    except (TypeError, ValueError, ValidationError):
        return None


def _fetch_model_records(client: httpx.Client, url: str) -> list[object]:
    try:
        with client.stream(
            "GET",
            url,
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "identity",
            },
        ) as response:
            response.raise_for_status()
            declared_bytes: int | None = None
            declared = response.headers.get("content-length")
            if declared is not None:
                try:
                    declared_bytes = int(declared)
                except ValueError as error:
                    raise ModelCatalogError(
                        "OpenRouter returned an invalid content length"
                    ) from error
                if declared_bytes < 0 or declared_bytes > MODEL_CATALOG_MAX_BYTES:
                    raise ModelCatalogError(
                        "OpenRouter model metadata exceeds its response limit"
                    )
            body = bytearray()
            for chunk in response.iter_bytes(chunk_size=_MODEL_CATALOG_CHUNK_BYTES):
                if len(body) + len(chunk) > MODEL_CATALOG_MAX_BYTES:
                    raise ModelCatalogError(
                        "OpenRouter model metadata exceeds its response limit"
                    )
                body.extend(chunk)
            if declared_bytes is not None and len(body) != declared_bytes:
                raise ModelCatalogError("OpenRouter model metadata was truncated")
    except (httpx.HTTPError, OSError) as error:
        raise ModelCatalogError("OpenRouter model metadata is unavailable") from error

    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ModelCatalogError(
            "OpenRouter model metadata is not valid JSON"
        ) from error
    if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
        raise ModelCatalogError("OpenRouter model metadata has an unrecognized shape")
    records = payload["data"]
    if len(records) > MODEL_CATALOG_MAX_MODELS:
        raise ModelCatalogError("OpenRouter model metadata contains too many models")
    return records


def _complete_model_ids(records: list[object]) -> frozenset[str]:
    model_ids: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ModelCatalogError("OpenRouter model metadata contains a non-model")
        model = record.get("id")
        if (
            not isinstance(model, str)
            or not model
            or model != model.strip()
            or len(model) > 255
            or model in model_ids
        ):
            raise ModelCatalogError("OpenRouter model metadata contains an invalid id")
        model_ids.add(model)
    return frozenset(model_ids)


def fetch_openrouter_models(
    *,
    client: httpx.Client | None = None,
    observed_at: datetime | None = None,
) -> tuple[ModelSnapshot, ...]:
    """Fetch bounded catalog and ZDR observations without partial route claims."""

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=httpx.Timeout(MODEL_CATALOG_TIMEOUT_SECONDS),
        follow_redirects=False,
    )
    try:
        records = _fetch_model_records(active_client, OPENROUTER_MODELS_URL)
        complete_ids: frozenset[str] | None = None
        zdr_ids: frozenset[str] | None = None
        try:
            candidate_ids = _complete_model_ids(records)
            candidate_zdr_ids = _complete_model_ids(
                _fetch_model_records(active_client, OPENROUTER_ZDR_MODELS_URL)
            )
            if not candidate_zdr_ids.issubset(candidate_ids):
                raise ModelCatalogError(
                    "OpenRouter ZDR metadata contains an unknown model id"
                )
            complete_ids = candidate_ids
            zdr_ids = candidate_zdr_ids
        except ModelCatalogError:
            # A partial route probe is no evidence for either availability field.
            complete_ids = None
            zdr_ids = None
    finally:
        if owns_client:
            active_client.close()

    timestamp = observed_at or datetime.now(UTC)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("observed_at must be timezone-aware")
    snapshots: dict[str, ModelSnapshot] = {}
    for record in records:
        snapshot = normalize_openrouter_model(record, observed_at=timestamp)
        if snapshot is None:
            continue
        if complete_ids is not None and zdr_ids is not None:
            snapshot = snapshot.model_copy(
                update={
                    "route_available": True,
                    "zdr_route_available": snapshot.model in zdr_ids,
                }
            )
        if snapshot.model in snapshots:
            raise ModelCatalogError("OpenRouter returned duplicate model ids")
        snapshots[snapshot.model] = snapshot
    if not snapshots:
        raise ModelCatalogError("OpenRouter returned no recognized model metadata")
    return tuple(snapshots[model] for model in sorted(snapshots))


def _pricing_snapshot(model: str) -> ModelPricingSnapshot | None:
    policy = PINNED_MODEL_PRICING.get(model)
    if policy is None:
        return None
    return ModelPricingSnapshot(
        input_usd_per_million_tokens=policy.input_usd_per_million_tokens,
        output_usd_per_million_tokens=policy.output_usd_per_million_tokens,
        source=policy.source,
        as_of=policy.as_of,
    )


def _with_pinned_pricing(snapshot: ModelSnapshot) -> ModelSnapshot:
    pricing = _pricing_snapshot(snapshot.model)
    if pricing is None or snapshot.pricing == pricing:
        return snapshot
    return snapshot.model_copy(update={"pricing": pricing})


class ModelCatalogCache:
    """Cache controlled refreshes so routine app projections never use network."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._observations: dict[str, ModelSnapshot] = {}
        self._refreshed_at: datetime | None = None
        self._warning: str | None = None

    def refresh(self, *, client: httpx.Client | None = None) -> bool:
        """Attempt one controlled refresh, retaining prior evidence on failure."""

        with self._lock:
            try:
                snapshots = fetch_openrouter_models(client=client)
            except (ModelCatalogError, ValueError):
                self._warning = (
                    "OpenRouter model metadata could not be refreshed; missing models "
                    "and capabilities remain unverified."
                )
                return False
            self._observations = {snapshot.model: snapshot for snapshot in snapshots}
            self._refreshed_at = snapshots[0].observed_at
            self._warning = None
            return True

    def projection(self) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Return JSON-ready catalog entries plus observation status."""

        with self._lock:
            observations = dict(self._observations)
            refreshed_at = self._refreshed_at
            warning = self._warning
        models = set(observations) | set(PINNED_MODEL_PRICING)
        entries: list[dict[str, Any]] = []
        for model in sorted(models):
            snapshot = observations.get(model) or ModelSnapshot(model=model)
            snapshot = _with_pinned_pricing(snapshot)
            entry = snapshot.model_dump(mode="json")
            entry["pricing_pinned"] = model in PINNED_MODEL_PRICING
            entries.append(entry)
        status = (
            "observed"
            if refreshed_at is not None and warning is None
            else "stale"
            if refreshed_at is not None
            else "unverified"
        )
        return entries, {
            "status": status,
            "source": OPENROUTER_MODELS_URL,
            "observed_at": next(
                (
                    entry["observed_at"]
                    for entry in entries
                    if entry["observed_at"] is not None
                ),
                None,
            ),
            "warning": warning,
        }

    def bind_selected_snapshots(self, request: RunRequest) -> RunRequest:
        """Attach only selected observations from this server's trusted cache."""

        selected = sorted(set(request.stage_models().values()))
        with self._lock:
            observations = dict(self._observations)
        snapshots: list[ModelSnapshot] = []
        for model in selected:
            snapshot = observations.get(model)
            if snapshot is None:
                continue
            snapshots.append(_with_pinned_pricing(snapshot))
        return request.model_copy(update={"model_snapshots": tuple(snapshots)})


__all__ = [
    "MODEL_CATALOG_MAX_BYTES",
    "MODEL_CATALOG_TIMEOUT_SECONDS",
    "OPENROUTER_MODELS_URL",
    "OPENROUTER_ZDR_MODELS_URL",
    "ModelCatalogCache",
    "ModelCatalogError",
    "fetch_openrouter_models",
    "normalize_openrouter_model",
]
