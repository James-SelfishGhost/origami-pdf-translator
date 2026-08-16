from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pydantic import TypeAdapter

from .models import OCRPage

_OCR_PAGES = TypeAdapter(tuple[OCRPage, ...])
_MAX_OCR_JSON_BYTES = 64 * 1024 * 1024


def _read_bounded(path: Path) -> bytes:
    with Path(path).open("rb") as stream:
        payload = stream.read(_MAX_OCR_JSON_BYTES + 1)
    if len(payload) > _MAX_OCR_JSON_BYTES:
        raise ValueError(
            f"OCR artifact exceeds {_MAX_OCR_JSON_BYTES} byte input limit: {path}"
        )
    return payload


def _atomic_json(path: Path, payload: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(payload)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def write_ocr_page(path: Path, page: OCRPage) -> None:
    """Atomically write one normalized page artifact as UTF-8 JSON."""

    _atomic_json(Path(path), page.model_dump_json(indent=2))


def read_ocr_page(path: Path) -> OCRPage:
    """Read and strictly validate one normalized page artifact."""

    return OCRPage.model_validate_json(_read_bounded(Path(path)))


def write_ocr_pages(path: Path, pages: tuple[OCRPage, ...] | list[OCRPage]) -> None:
    """Atomically write pages in ascending, unique page-index order."""

    ordered = tuple(pages)
    indices = [page.page_index for page in ordered]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("OCR pages must have unique page indexes in ascending order")
    _atomic_json(
        Path(path),
        _OCR_PAGES.dump_json(ordered, indent=2).decode("utf-8"),
    )


def read_ocr_pages(path: Path) -> tuple[OCRPage, ...]:
    """Read and strictly validate a normalized multi-page artifact."""

    pages = _OCR_PAGES.validate_json(_read_bounded(Path(path)))
    indices = [page.page_index for page in pages]
    if indices != sorted(indices) or len(indices) != len(set(indices)):
        raise ValueError("OCR pages must have unique page indexes in ascending order")
    return pages
