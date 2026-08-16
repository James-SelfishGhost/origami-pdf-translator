from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from .models import BackendMetadata, OCRPage


class OCRBackendError(RuntimeError):
    """Base error raised by OCR backend adapters."""


class UnavailableBackendError(OCRBackendError):
    """The selected optional backend is not installed."""


class IncompatibleBackendError(OCRBackendError):
    """The installed backend does not expose the supported public API."""


@runtime_checkable
class OCRBackend(Protocol):
    """Backend-independent interface for recognizing one rendered page."""

    @property
    def metadata(self) -> BackendMetadata: ...

    def recognize(
        self, image: Path, page_index: int, *, document_id: str
    ) -> OCRPage: ...
