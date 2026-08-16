from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path

from pypdf import PdfReader, PdfWriter


class AssemblyError(ValueError):
    pass


def assemble_pdf(page_pdfs: Iterable[str | Path], output: str | Path) -> Path:
    ordered_paths = [Path(path) for path in page_pdfs]
    if not ordered_paths:
        raise AssemblyError("at least one page PDF is required")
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
        raise AssemblyError(
            f"cannot write assembled PDF {output_path}: {error}"
        ) from error
    finally:
        writer.close()
    return output_path
