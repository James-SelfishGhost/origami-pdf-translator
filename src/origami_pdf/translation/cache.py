from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from pydantic import JsonValue

from .models import TranslationRequest

DEFAULT_PRIVACY_SETTINGS: dict[str, JsonValue] = {
    "plugins": False,
    "tools": False,
    "zdr": True,
}


def translation_cache_key(
    request: TranslationRequest,
    *,
    model: str,
    prompt_version: str,
    privacy_settings: Mapping[str, JsonValue] | None = None,
    document_id: str | None = None,
    source_image_sha256: str | None = None,
) -> str:
    """Return a stable digest of every request input that can alter meaning or routing."""
    if not model.strip():
        raise ValueError("model must not be empty")
    if not prompt_version.strip():
        raise ValueError("prompt_version must not be empty")
    if (document_id is None) != (source_image_sha256 is None):
        raise ValueError(
            "document_id and source_image_sha256 must be supplied together"
        )

    request_data = request.model_dump(mode="json", exclude={"image_data_urls"})
    request_data["image_sha256"] = [
        hashlib.sha256(url.encode("utf-8")).hexdigest()
        for url in request.image_data_urls
    ]
    payload = {
        "model": model,
        "privacy": dict(privacy_settings or DEFAULT_PRIVACY_SETTINGS),
        "prompt_version": prompt_version,
        "request": request_data,
        "source_identity": (
            None
            if document_id is None
            else {
                "document_id": document_id,
                "source_image_sha256": source_image_sha256,
            }
        ),
    }
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
