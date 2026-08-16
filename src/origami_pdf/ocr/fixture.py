from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from ..run import sha256_file
from .artifacts import read_ocr_pages
from .models import BackendMetadata, OCRPage


class FixtureOCRBackend:
    """Deterministic test backend; never used as a production fallback."""

    def __init__(self, pages: Iterable[OCRPage]) -> None:
        self._metadata = BackendMetadata(
            name="fixture",
            version="1",
            device="none",
            details={"deterministic": True},
        )
        normalized: dict[int, OCRPage] = {}
        for page in pages:
            if page.page_index in normalized:
                raise ValueError(f"duplicate fixture page_index: {page.page_index}")
            regions = tuple(
                region.model_copy(update={"backend": self._metadata})
                for region in page.regions
            )
            normalized[page.page_index] = page.model_copy(
                update={"regions": regions, "backend": self._metadata}
            )
        self._pages = normalized

    @classmethod
    def from_artifact(cls, path: Path) -> FixtureOCRBackend:
        return cls(read_ocr_pages(path))

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    def recognize(self, image: Path, page_index: int, *, document_id: str) -> OCRPage:
        if page_index < 0:
            raise ValueError("page_index must be 0 or greater")
        try:
            page = self._pages[page_index]
        except KeyError as error:
            available = ", ".join(str(index) for index in sorted(self._pages)) or "none"
            raise KeyError(
                f"fixture has no page_index {page_index}; available page indexes: {available}"
            ) from error
        if page.document_id != document_id:
            raise ValueError(
                "fixture document_id does not match the requested source document"
            )
        image_digest = sha256_file(Path(image))
        if page.source_image_sha256 != image_digest:
            raise ValueError(
                "fixture source_image_sha256 does not match the rendered page image"
            )
        return page
