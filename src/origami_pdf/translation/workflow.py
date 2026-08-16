from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field, model_validator

from origami_pdf.manifest import Sha256, atomic_write_json
from origami_pdf.ocr import OCRPage, read_ocr_page

from .cache import translation_cache_key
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
_STANDALONE_NUMBER = re.compile(r"^\s*(\d+(?:[.,]\d+)*)\s*$")
_MAX_IMAGE_BYTES = 20 * 1024 * 1024


class TranslationArtifact(StrictModel):
    schema_version: Literal[2] = 2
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


def build_translation_request(
    page: OCRPage,
    *,
    image_path: Path | None = None,
    glossary: list[GlossaryEntry] | None = None,
    page_title: str | None = None,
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
        context=TranslationContext(page_index=page.page_index, page_title=page_title),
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
    """Translate one OCR page, returning ``(artifact, cache_hit)``.

    An existing artifact is reused only when every meaning- or routing-relevant
    request input hashes to the same value. Image payloads are never persisted.
    """

    page = read_ocr_page(Path(ocr_path))
    request = build_translation_request(
        page,
        image_path=image_path,
        glossary=glossary,
        page_title=page_title,
    )
    request_sha256 = translation_cache_key(
        request,
        model=model,
        prompt_version=prompt_version,
        document_id=page.document_id,
        source_image_sha256=page.source_image_sha256,
        privacy_settings={
            "max_output_tokens": max_output_tokens,
            "plugins": False,
            "tools": False,
            "zdr": zdr,
        },
    )
    destination = Path(output_path)
    if destination.is_file():
        existing = TranslationArtifact.model_validate_json(
            destination.read_text(encoding="utf-8")
        )
        if (
            existing.request_sha256 == request_sha256
            and existing.document_id == page.document_id
            and existing.source_image_sha256 == page.source_image_sha256
        ):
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
    artifact = TranslationArtifact(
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
    atomic_write_json(destination, artifact)
    return artifact, False


def _preserve_tokens(text: str) -> list[str]:
    measurements = list(_MEASUREMENT_TOKEN.finditer(text))
    tokens = [
        match.group(0)
        for match in _LATIN_TOKEN.finditer(text)
        if not any(
            match.start() < measurement.end() and measurement.start() < match.end()
            for measurement in measurements
        )
    ]
    tokens.extend(measurement.group(0) for measurement in measurements)
    standalone = _STANDALONE_NUMBER.fullmatch(text)
    if standalone is not None:
        tokens.append(standalone.group(1))
    return list(dict.fromkeys(tokens))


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
