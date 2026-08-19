from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from pypdf import PdfReader, PdfWriter


class AssemblyError(ValueError):
    pass


class AssemblyWriteError(AssemblyError):
    """Raised when valid assembly work cannot be persisted or reread."""


def _looks_like_path(value: str) -> bool:
    candidate = value.strip()
    if candidate.startswith(("/", "\\", "./", "../", "~/", "file:")):
        return True
    if (
        len(candidate) >= 3
        and candidate[0].isalpha()
        and candidate[1] == ":"
        and candidate[2] in "/\\"
    ):
        return True
    return ("/" in candidate or "\\" in candidate) and candidate.casefold().endswith(
        ".pdf"
    )


def _normalize_metadata(metadata: Mapping[str, str] | None) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise AssemblyError("PDF metadata must be a mapping of string keys and values")

    normalized: dict[str, str] = {}
    for raw_key, value in metadata.items():
        if not isinstance(raw_key, str) or not isinstance(value, str):
            raise AssemblyError("PDF metadata keys and values must be strings")
        key = raw_key.strip().lstrip("/")
        if not key:
            raise AssemblyError("PDF metadata keys must not be blank")
        if "\x00" in key or "\x00" in value:
            raise AssemblyError("PDF metadata must not contain NUL characters")
        if _looks_like_path(value):
            raise AssemblyError("PDF metadata must not contain filesystem paths")

        normalized_key = f"/{key}"
        if normalized_key in normalized:
            raise AssemblyError(
                f"duplicate PDF metadata key after normalization: {normalized_key}"
            )
        normalized[normalized_key] = value
    return dict(sorted(normalized.items()))


def assemble_pdf(
    page_pdfs: Iterable[str | Path],
    output: str | Path,
    *,
    metadata: Mapping[str, str] | None = None,
) -> Path:
    ordered_paths = [Path(path) for path in page_pdfs]
    if not ordered_paths:
        raise AssemblyError("at least one page PDF is required")
    normalized_metadata = _normalize_metadata(metadata)
    output_path = Path(output)
    output_resolved = output_path.resolve()
    if any(path.resolve() == output_resolved for path in ordered_paths):
        raise AssemblyError("assembled output must not overwrite an input page PDF")

    readers: list[PdfReader] = []
    writer = PdfWriter()
    for index, path in enumerate(ordered_paths):
        try:
            reader = PdfReader(path, strict=True)
        except Exception as error:
            raise AssemblyError(f"cannot read page PDF {path}: {error}") from error
        if len(reader.pages) != 1:
            raise AssemblyError(
                f"page input at position {index} must contain exactly one page; "
                f"{path} contains {len(reader.pages)}"
            )
        readers.append(reader)
        writer.add_page(reader.pages[0])

    if normalized_metadata:
        writer.add_metadata(normalized_metadata)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{output_path.name}.",
            suffix=".pdf",
            dir=output_path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer.write(temporary)
        PdfReader(temporary_path, strict=True)
        os.replace(temporary_path, output_path)
    except Exception as error:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        if isinstance(error, AssemblyError):
            raise
        raise AssemblyWriteError(
            f"cannot write assembled PDF {output_path}: {error}"
        ) from error
    finally:
        writer.close()
    return output_path
