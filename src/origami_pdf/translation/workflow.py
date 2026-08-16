from __future__ import annotations

import base64
import hashlib
import math
import re
from pathlib import Path, PurePosixPath
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field, ValidationError, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import OCRPage, read_ocr_page

from .cache import translation_cache_key
from .glossary import GlossaryArtifact
from .models import (
    GlossaryEntry,
    StrictModel,
    TranslationBatchResult,
    TranslationContext,
    TranslationItem,
    TranslationRequest,
)
from .openrouter import (
    DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_PROMPT_VERSION,
    ModelPricePolicy,
    OpenRouterTranslator,
    TranslationConfigurationError,
    TranslationSchemaError,
    resolve_model_price_policy,
)

_IMAGE_MEDIA_TYPES = {
    ".gif": "image/gif",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
_LATIN_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z]+(?:[./_-][A-Za-z0-9]+)*(?![A-Za-z0-9])"
)
_MEASUREMENT_TOKEN = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*\s*(?:cm|mm|m|°)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_NUMBER_TOKEN = re.compile(r"\d+(?:[.,]\d+)*")
_STRUCTURAL_NUMBER_CONTEXT = re.compile(
    r"(?:第\s*)?\d+(?:[、,]\d+)*(?=\s*(?:図|年|等分|回|段|倍|度))"
)
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_NEIGHBOR_TEXT_ITEMS = 64
_MAX_NEIGHBOR_TEXT_UTF8_BYTES = 16 * 1024
_MAX_PACKET_MANIFEST_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_ESTIMATED_RUN_DOLLARS = 0.50
TRANSLATION_PACKET_MANIFEST_NAME = "packet.translation-manifest.json"


class TranslationArtifact(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    source_image_sha256: Sha256
    request_sha256: Sha256
    zdr: bool
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    page_index: Annotated[int, Field(ge=0)]
    source_region_ids: list[Annotated[str, Field(min_length=1)]]
    result: TranslationBatchResult

    @model_validator(mode="after")
    def source_regions_match_result(self) -> TranslationArtifact:
        if self.source_region_ids != self.result.requested_region_ids:
            raise ValueError(
                "translation artifact source region IDs must match the batch request"
            )
        return self


class PacketTranslationPage(StrictModel):
    page_index: Annotated[int, Field(ge=0)]
    source_ocr_sha256: Sha256
    source_image_sha256: Sha256
    request_sha256: Sha256
    translation_path: Annotated[str, Field(min_length=1)]
    translation_sha256: Sha256
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None
    cache_hit: bool
    needs_review: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def validate_page_record(self) -> PacketTranslationPage:
        relative = PurePosixPath(self.translation_path)
        expected = f"p{self.page_index + 1:04d}.translation.json"
        if relative.is_absolute() or ".." in relative.parts or self.translation_path != expected:
            raise ValueError(f"translation_path must be the deterministic relative path {expected}")
        if self.cache_hit and self.actual_cost is not None:
            raise ValueError("cached packet pages must not record a new actual cost")
        if not self.cache_hit and self.actual_cost is None:
            raise ValueError("new packet pages must record their actual response cost")
        return self


class _PacketPageFailure(StrictModel):
    schema_version: Literal[1] = 1
    request_sha256: Sha256
    translation_sha256: Sha256
    reason: Literal["missing_response_cost", "actual_run_ceiling_exceeded"]
    observed_actual_cost: Annotated[
        float, Field(ge=0.0, allow_inf_nan=False)
    ] | None = None
    run_ceiling: Annotated[float, Field(gt=0.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def validate_failure_cost(self) -> _PacketPageFailure:
        if self.reason == "missing_response_cost" and self.observed_actual_cost is not None:
            raise ValueError("missing-cost failures must not record an observed cost")
        if (
            self.reason == "actual_run_ceiling_exceeded"
            and self.observed_actual_cost is None
        ):
            raise ValueError("actual-cost failures must record the observed run cost")
        return self



class TranslationPacketManifest(StrictModel):
    schema_version: Literal[1] = 1
    document_id: Sha256
    glossary_version: Annotated[str, Field(min_length=1)]
    model: Annotated[str, Field(min_length=1)]
    prompt_version: Annotated[str, Field(min_length=1)]
    zdr: bool
    pages: Annotated[list[PacketTranslationPage], Field(min_length=1)]
    cache_hits: Annotated[int, Field(ge=0)]
    estimated_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    actual_cost: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None

    @model_validator(mode="after")
    def validate_packet_totals(self) -> TranslationPacketManifest:
        page_indexes = [page.page_index for page in self.pages]
        if page_indexes != sorted(set(page_indexes)):
            raise ValueError("packet pages must be unique and in document order")
        expected_hits = sum(page.cache_hit for page in self.pages)
        if self.cache_hits != expected_hits:
            raise ValueError("packet cache_hits must equal the cached page count")
        estimated = sum(page.estimated_cost for page in self.pages)
        if not math.isclose(self.estimated_cost, estimated, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("packet estimated_cost must equal the page estimate sum")
        if self.cache_hits == len(self.pages):
            if self.actual_cost is not None:
                raise ValueError("an all-cached packet must have null actual_cost")
        else:
            actual = sum(
                page.actual_cost for page in self.pages if page.actual_cost is not None
            )
            if self.actual_cost is None or not math.isclose(
                self.actual_cost, actual, rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("packet actual_cost must equal the new page cost sum")
        return self


def read_translation_packet_manifest(path: Path) -> TranslationPacketManifest:
    """Read a bounded, strict packet manifest."""

    manifest_path = Path(path)
    with manifest_path.open("rb") as stream:
        payload = stream.read(_MAX_PACKET_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_PACKET_MANIFEST_BYTES:
        raise ValueError(
            f"translation packet manifest exceeds {_MAX_PACKET_MANIFEST_BYTES} bytes"
        )
    return TranslationPacketManifest.model_validate_json(payload)


def build_translation_request(
    page: OCRPage,
    *,
    image_path: Path | None = None,
    glossary: list[GlossaryEntry] | None = None,
    page_title: str | None = None,
    preceding_text: list[str] | None = None,
    following_text: list[str] | None = None,
) -> TranslationRequest:
    """Create a contextual, ordered translation request from normalized OCR."""

    ordered = sorted(page.regions, key=lambda region: region.reading_order)
    if page_title is None:
        page_title = next(
            (
                region.text
                for region in ordered
                if "heading" in region.kind.lower() and region.text.strip()
            ),
            None,
        )
    items = [
        TranslationItem(
            region_id=region.region_id,
            source_text=region.text.strip(),
            preserve_tokens=_preserve_tokens(region.text),
            reading_order=region.reading_order,
            ocr_confidence=region.confidence,
        )
        for region in ordered
        if region.text.strip()
    ]
    if not items:
        raise ValueError("OCR page contains no non-empty text regions")

    image_data_urls = [] if image_path is None else [_image_data_url(image_path)]
    return TranslationRequest(
        items=items,
        context=TranslationContext(
            page_index=page.page_index,
            page_title=page_title,
            preceding_text=list(preceding_text or []),
            following_text=list(following_text or []),
        ),
        glossary=list(glossary or []),
        image_data_urls=image_data_urls,
    )


def translate_ocr_page(
    ocr_path: Path,
    *,
    output_path: Path,
    model: str,
    image_path: Path | None = None,
    glossary: list[GlossaryEntry] | None = None,
    page_title: str | None = None,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    zdr: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_estimated_request_dollars: float = DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    allow_unpriced_model: bool = False,
    price_policy: ModelPricePolicy | None = None,
) -> tuple[TranslationArtifact, bool]:
    """Translate one OCR page, returning ``(artifact, cache_hit)``."""

    effective_price_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    )
    page = read_ocr_page(Path(ocr_path))
    request = build_translation_request(
        page,
        image_path=image_path,
        glossary=glossary,
        page_title=page_title,
    )
    request_sha256 = _request_sha256(
        request,
        page=page,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_output_tokens=max_output_tokens,
        price_policy=effective_price_policy,
    )
    destination = Path(output_path)
    existing = _cached_artifact(destination, page, request_sha256)
    if existing is not None:
        return existing, True

    load_dotenv(override=False)
    with OpenRouterTranslator(
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        max_tokens=max_output_tokens,
        max_estimated_request_dollars=max_estimated_request_dollars,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    ) as translator:
        result = translator.translate(request)
    artifact = _translation_artifact(
        page,
        request,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        result=result,
    )
    atomic_write_json(destination, artifact)
    return artifact, False


def translate_ocr_packet(
    ocr_paths: list[Path],
    *,
    output_dir: Path,
    glossary: GlossaryArtifact,
    model: str,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    zdr: bool = True,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    max_estimated_request_dollars: float = DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    max_estimated_run_dollars: float = DEFAULT_MAX_ESTIMATED_RUN_DOLLARS,
    allow_unpriced_model: bool = False,
    price_policy: ModelPricePolicy | None = None,
) -> TranslationPacketManifest:
    """Translate an ordered OCR packet with contextual caching and a run ceiling."""

    if not ocr_paths:
        raise ValueError("at least one OCR page is required")
    if (
        not isinstance(max_estimated_run_dollars, (int, float))
        or isinstance(max_estimated_run_dollars, bool)
        or not math.isfinite(max_estimated_run_dollars)
        or max_estimated_run_dollars <= 0
    ):
        raise ValueError("max_estimated_run_dollars must be a finite positive number")

    paths = [Path(path) for path in ocr_paths]
    pages = [read_ocr_page(path) for path in paths]
    document_ids = {page.document_id for page in pages}
    if len(document_ids) != 1:
        raise ValueError("packet OCR pages must belong to one document")
    document_id = pages[0].document_id
    if glossary.document_id != document_id:
        raise ValueError("glossary document_id must match the packet OCR document")
    page_indexes = [page.page_index for page in pages]
    if len(page_indexes) != len(set(page_indexes)):
        raise ValueError("packet OCR page indexes must be unique")
    if page_indexes != sorted(page_indexes):
        raise ValueError("packet OCR pages must be supplied in document order")
    effective_price_policy = resolve_model_price_policy(
        model,
        allow_unpriced_model=allow_unpriced_model,
        price_policy=price_policy,
    )

    requests = [
        build_translation_request(
            page,
            glossary=glossary.accepted_entries,
            preceding_text=(
                _neighbor_text(pages[index - 1])
                if index > 0
                and pages[index - 1].page_index == page.page_index - 1
                else []
            ),
            following_text=(
                _neighbor_text(pages[index + 1])
                if index + 1 < len(pages)
                and pages[index + 1].page_index == page.page_index + 1
                else []
            ),
        )
        for index, page in enumerate(pages)
    ]
    request_hashes = [
        _request_sha256(
            request,
            page=page,
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            price_policy=effective_price_policy,
        )
        for page, request in zip(pages, requests, strict=True)
    ]
    destination = Path(output_dir)
    output_paths = [
        destination / f"p{page.page_index + 1:04d}.translation.json" for page in pages
    ]
    artifacts = [
        _cached_artifact(path, page, request_sha256)
        for path, page, request_sha256 in zip(
            output_paths, pages, request_hashes, strict=True
        )
    ]
    misses = [index for index, artifact in enumerate(artifacts) if artifact is None]
    estimates = [0.0] * len(pages)
    for index, artifact in enumerate(artifacts):
        if artifact is None:
            continue
        if artifact.result.cost is None:
            raise TranslationSchemaError(
                "cached packet translation has no response cost and requires explicit "
                f"resolution: {output_paths[index]}"
            )
        failure = _matching_page_failure(
            output_paths[index],
            artifact,
            request_sha256=request_hashes[index],
        )
        if failure is not None:
            raise TranslationConfigurationError(
                "cached packet translation is marked as a failed billed response and "
                f"requires explicit resolution: {output_paths[index]} ({failure.reason})"
            )
    actual_costs: list[float | None] = [None] * len(pages)

    if misses:
        load_dotenv(override=False)
        with OpenRouterTranslator(
            model=model,
            prompt_version=prompt_version,
            zdr=zdr,
            max_tokens=max_output_tokens,
            max_estimated_request_dollars=max_estimated_request_dollars,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
        ) as translator:
            for index in misses:
                estimates[index] = translator.estimate_request_cost(requests[index])
            total_estimated_cost = sum(estimates)
            if total_estimated_cost > max_estimated_run_dollars:
                raise TranslationConfigurationError(
                    "estimated OpenRouter packet cost "
                    f"${total_estimated_cost:.6f} exceeds the configured "
                    f"${max_estimated_run_dollars:.6f} run ceiling"
                )

            total_actual_cost = 0.0
            for index in misses:
                result = translator.translate(requests[index])
                artifact = _translation_artifact(
                    pages[index],
                    requests[index],
                    request_sha256=request_hashes[index],
                    model=model,
                    prompt_version=prompt_version,
                    zdr=zdr,
                    result=result,
                )
                atomic_write_json(output_paths[index], artifact)
                artifacts[index] = artifact
                if result.cost is None:
                    _write_page_failure(
                        output_paths[index],
                        artifact,
                        reason="missing_response_cost",
                        observed_actual_cost=None,
                        run_ceiling=max_estimated_run_dollars,
                    )
                    raise TranslationSchemaError(
                        "OpenRouter response cost is required for every new packet page"
                    )
                actual_costs[index] = result.cost
                total_actual_cost += result.cost
                if total_actual_cost > max_estimated_run_dollars:
                    _write_page_failure(
                        output_paths[index],
                        artifact,
                        reason="actual_run_ceiling_exceeded",
                        observed_actual_cost=total_actual_cost,
                        run_ceiling=max_estimated_run_dollars,
                    )
                    raise TranslationConfigurationError(
                        "actual OpenRouter packet cost "
                        f"${total_actual_cost:.6f} exceeds the configured "
                        f"${max_estimated_run_dollars:.6f} run ceiling"
                    )
    else:
        total_estimated_cost = 0.0
        total_actual_cost = None

    page_records: list[PacketTranslationPage] = []
    for index, (path, page, artifact) in enumerate(
        zip(paths, pages, artifacts, strict=True)
    ):
        if artifact is None:  # pragma: no cover - guarded by the miss loop
            raise RuntimeError("packet translation did not produce every page artifact")
        translation_path = output_paths[index]
        page_records.append(
            PacketTranslationPage(
                page_index=page.page_index,
                source_ocr_sha256=_sha256_path(path),
                source_image_sha256=page.source_image_sha256,
                request_sha256=request_hashes[index],
                translation_path=translation_path.name,
                translation_sha256=_sha256_path(translation_path),
                estimated_cost=estimates[index],
                actual_cost=actual_costs[index],
                cache_hit=index not in misses,
                needs_review=sum(result.needs_review for result in artifact.result.results),
            )
        )

    manifest = TranslationPacketManifest(
        document_id=document_id,
        glossary_version=glossary.glossary_version,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        pages=page_records,
        cache_hits=len(pages) - len(misses),
        estimated_cost=total_estimated_cost,
        actual_cost=total_actual_cost,
    )
    atomic_write_json(destination / TRANSLATION_PACKET_MANIFEST_NAME, manifest)
    return manifest


def _request_sha256(
    request: TranslationRequest,
    *,
    page: OCRPage,
    model: str,
    prompt_version: str,
    zdr: bool,
    max_output_tokens: int,
    price_policy: ModelPricePolicy,
) -> str:
    return translation_cache_key(
        request,
        model=model,
        prompt_version=prompt_version,
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        privacy_settings={
            "max_input_price_per_million_tokens": (
                price_policy.input_usd_per_million_tokens
            ),
            "max_output_price_per_million_tokens": (
                price_policy.output_usd_per_million_tokens
            ),
            "max_output_tokens": max_output_tokens,
            "plugins": False,
            "provider_sort": "throughput",
            "tools": False,
            "zdr": zdr,
        },
    )


def _cached_artifact(
    destination: Path, page: OCRPage, request_sha256: str
) -> TranslationArtifact | None:
    if not destination.is_file():
        return None
    try:
        existing = TranslationArtifact.model_validate_json(
            destination.read_text(encoding="utf-8")
        )
    except (UnicodeDecodeError, ValidationError):
        return None
    if (
        existing.request_sha256 == request_sha256
        and existing.document_id == page.document_id
        and existing.source_image_sha256 == page.source_image_sha256
        and existing.page_index == page.page_index
    ):
        return existing
    return None



def _page_failure_path(translation_path: Path) -> Path:
    return translation_path.with_suffix(".failure.json")


def _write_page_failure(
    translation_path: Path,
    artifact: TranslationArtifact,
    *,
    reason: Literal["missing_response_cost", "actual_run_ceiling_exceeded"],
    observed_actual_cost: float | None,
    run_ceiling: float,
) -> None:
    atomic_write_json(
        _page_failure_path(translation_path),
        _PacketPageFailure(
            request_sha256=artifact.request_sha256,
            translation_sha256=_sha256_path(translation_path),
            reason=reason,
            observed_actual_cost=observed_actual_cost,
            run_ceiling=run_ceiling,
        ),
    )


def _matching_page_failure(
    translation_path: Path,
    artifact: TranslationArtifact,
    *,
    request_sha256: str,
) -> _PacketPageFailure | None:
    failure_path = _page_failure_path(translation_path)
    if not failure_path.is_file():
        return None
    failure = _PacketPageFailure.model_validate_json(
        failure_path.read_text(encoding="utf-8")
    )
    if (
        failure.request_sha256 == request_sha256 == artifact.request_sha256
        and failure.translation_sha256 == _sha256_path(translation_path)
    ):
        return failure
    return None


def _translation_artifact(
    page: OCRPage,
    request: TranslationRequest,
    *,
    request_sha256: str,
    model: str,
    prompt_version: str,
    zdr: bool,
    result: TranslationBatchResult,
) -> TranslationArtifact:
    return TranslationArtifact(
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        request_sha256=request_sha256,
        model=model,
        prompt_version=prompt_version,
        zdr=zdr,
        page_index=page.page_index,
        source_region_ids=[item.region_id for item in request.items],
        result=result,
    )


def _neighbor_text(page: OCRPage) -> list[str]:
    texts = [region.text.strip() for region in page.regions if region.text.strip()]
    bounded: list[str] = []
    used_bytes = 0
    for text in texts[:_MAX_NEIGHBOR_TEXT_ITEMS]:
        encoded = text.encode("utf-8")
        remaining = _MAX_NEIGHBOR_TEXT_UTF8_BYTES - used_bytes
        if remaining <= 0:
            break
        if len(encoded) > remaining:
            truncated = encoded[:remaining]
            while truncated:
                try:
                    bounded.append(truncated.decode("utf-8"))
                    break
                except UnicodeDecodeError:
                    truncated = truncated[:-1]
            break
        bounded.append(text)
        used_bytes += len(encoded)
    return bounded


def _preserve_tokens(text: str) -> list[str]:
    measurements = list(_MEASUREMENT_TOKEN.finditer(text))
    tokens: list[tuple[int, str]] = []
    tokens.extend(
        (match.start(), match.group(0))
        for match in _LATIN_TOKEN.finditer(text)
        if not any(
            match.start() < measurement.end()
            and measurement.start() < match.end()
            for measurement in measurements
        )
    )
    tokens.extend((match.start(), match.group(0)) for match in measurements)
    for context in _STRUCTURAL_NUMBER_CONTEXT.finditer(text):
        tokens.extend(
            (context.start() + match.start(), match.group(0))
            for match in _NUMBER_TOKEN.finditer(context.group(0))
        )
    stripped = text.strip()
    if _NUMBER_TOKEN.fullmatch(stripped):
        tokens.append((text.index(stripped), stripped))
    tokens.sort(key=lambda item: item[0])
    return list(dict.fromkeys(token for _, token in tokens))


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _image_data_url(path: Path) -> str:
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    media_type = _IMAGE_MEDIA_TYPES.get(image_path.suffix.lower())
    if media_type is None:
        supported = ", ".join(sorted(_IMAGE_MEDIA_TYPES))
        raise ValueError(f"unsupported image type; expected one of: {supported}")
    data = image_path.read_bytes()
    if not data:
        raise ValueError(f"image is empty: {image_path}")
    if len(data) > _MAX_IMAGE_BYTES:
        raise ValueError(
            f"image exceeds the {_MAX_IMAGE_BYTES // (1024 * 1024)} MiB request limit"
        )
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{media_type};base64,{encoded}"
