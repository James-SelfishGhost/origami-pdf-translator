"""Versioned persisted models and atomic artifact writes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
NonEmptyString = Annotated[str, StringConstraints(min_length=1)]
SourceLabel = Annotated[str, StringConstraints(min_length=1, max_length=255)]
type PageRectangle = tuple[float, float, float, float]


class StrictModel(BaseModel):
    """Base class for persisted schemas."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class PageBox(StrictModel):
    page_index: int = Field(ge=0)
    media_box: PageRectangle
    crop_box: PageRectangle
    user_unit: float = Field(gt=0, allow_inf_nan=False)
    width_pt: float = Field(gt=0, allow_inf_nan=False)
    height_pt: float = Field(gt=0, allow_inf_nan=False)
    rotation: int = Field(default=0)

    @model_validator(mode="after")
    def validate_geometry(self) -> PageBox:
        if self.rotation not in (0, 90, 180, 270):
            raise ValueError("rotation must be 0, 90, 180, or 270 degrees")
        for name, box in (("media_box", self.media_box), ("crop_box", self.crop_box)):
            if not all(math.isfinite(coordinate) for coordinate in box):
                raise ValueError(f"{name} coordinates must be finite")
            left, bottom, right, top = box
            if right <= left or top <= bottom:
                raise ValueError(f"{name} must have positive width and height")
        media_left, media_bottom, media_right, media_top = self.media_box
        crop_left, crop_bottom, crop_right, crop_top = self.crop_box
        if (
            crop_left < media_left
            or crop_bottom < media_bottom
            or crop_right > media_right
            or crop_top > media_top
        ):
            raise ValueError("crop_box must be contained within media_box")
        expected_width = (crop_right - crop_left) * self.user_unit
        expected_height = (crop_top - crop_bottom) * self.user_unit
        if not math.isclose(self.width_pt, expected_width, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("width_pt must equal crop-box width times user_unit")
        if not math.isclose(
            self.height_pt, expected_height, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise ValueError("height_pt must equal crop-box height times user_unit")
        return self


class PageArtifact(StrictModel):
    page_index: int = Field(ge=0)
    width_px: int = Field(gt=0)
    height_px: int = Field(gt=0)
    source_image: NonEmptyString
    sha256: Sha256


class DocumentManifest(StrictModel):
    schema_version: int = Field(default=1, ge=1)
    document_id: Sha256
    source_label: SourceLabel | None = None
    source_sha256: Sha256
    page_count: int = Field(ge=1)
    pages: list[PageBox]
    status: NonEmptyString = "created"

    @model_validator(mode="after")
    def validate_document(self) -> DocumentManifest:
        if self.document_id != self.source_sha256:
            raise ValueError("document_id must equal the source SHA-256")
        if self.source_label is not None:
            if self.source_label != self.source_label.strip():
                raise ValueError("source_label must not have surrounding whitespace")
            if self.source_label in (".", ".."):
                raise ValueError(
                    "source_label must be a file basename or display label"
                )
            if "/" in self.source_label or "\\" in self.source_label:
                raise ValueError("source_label must not contain a path")
            if any(
                ord(character) < 32 or ord(character) == 127
                for character in self.source_label
            ):
                raise ValueError("source_label must not contain control characters")
        if len(self.pages) != self.page_count:
            raise ValueError("pages must contain exactly page_count entries")
        if [page.page_index for page in self.pages] != list(range(self.page_count)):
            raise ValueError("manifest pages must be contiguous and zero-based")
        return self


class RenderManifest(StrictModel):
    schema_version: int = Field(default=1, ge=1)
    document_id: Sha256
    source_sha256: Sha256
    dpi: int = Field(gt=0)
    pages: list[PageArtifact]

    @model_validator(mode="after")
    def validate_render(self) -> RenderManifest:
        if self.document_id != self.source_sha256:
            raise ValueError("document_id must equal the source SHA-256")
        indexes = [page.page_index for page in self.pages]
        if indexes != sorted(set(indexes)):
            raise ValueError("rendered pages must be unique and in document order")
        return self


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(destination: Path, data: bytes) -> bool:
    """Atomically write bytes, returning False when identical content exists."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if (
        destination.is_file()
        and destination.stat().st_size == len(data)
        and _sha256_path(destination) == hashlib.sha256(data).hexdigest()
    ):
        return False

    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, destination)
        directory_descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        temporary_path.unlink(missing_ok=True)
    return True


def atomic_write_json(destination: Path, value: BaseModel | dict[str, Any]) -> bool:
    """Serialize deterministic Pydantic JSON and replace the target atomically."""

    payload = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    return atomic_write_bytes(destination, encoded)
