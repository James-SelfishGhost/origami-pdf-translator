from __future__ import annotations

import hashlib
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from origami_pdf.manifest import (
    DocumentManifest,
    PageBox,
    atomic_write_json,
)
from origami_pdf.run import create_run, sha256_file


def _page_box(
    page_index: int, width_pt: float, height_pt: float, rotation: int = 0
) -> PageBox:
    return PageBox(
        page_index=page_index,
        media_box=(0.0, 0.0, width_pt, height_pt),
        crop_box=(0.0, 0.0, width_pt, height_pt),
        user_unit=1.0,
        width_pt=width_pt,
        height_pt=height_pt,
        rotation=rotation,
    )


def _manifest(source_hash: str) -> DocumentManifest:
    return DocumentManifest(
        document_id=source_hash,
        source_label="source.pdf",
        source_sha256=source_hash,
        page_count=2,
        pages=[
            _page_box(0, 200.0, 300.0),
            _page_box(1, 400.0, 250.0, rotation=90),
        ],
    )


def test_manifest_round_trip_is_versioned_and_reproducible(tmp_path: Path) -> None:
    source_hash = hashlib.sha256(b"source").hexdigest()
    manifest = _manifest(source_hash)
    destination = tmp_path / "manifest.json"

    assert atomic_write_json(destination, manifest) is True
    first_bytes = destination.read_bytes()
    assert atomic_write_json(destination, manifest) is False
    assert destination.read_bytes() == first_bytes

    restored = DocumentManifest.model_validate_json(first_bytes)
    assert restored == manifest
    assert restored.schema_version == 1
    assert restored.source_label == "source.pdf"
    assert first_bytes.endswith(b"\n")
    assert b'"source_path"' not in first_bytes


def test_manifest_rejects_unknown_and_inconsistent_fields() -> None:
    source_hash = hashlib.sha256(b"source").hexdigest()
    payload = _manifest(source_hash).model_dump(mode="python")
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        DocumentManifest.model_validate(payload)

    payload.pop("unexpected")
    payload["document_id"] = hashlib.sha256(b"other").hexdigest()
    with pytest.raises(ValidationError, match="document_id"):
        DocumentManifest.model_validate(payload)

    payload = _manifest(source_hash).model_dump(mode="python")
    payload["source_path"] = "/immutable/source.pdf"
    with pytest.raises(ValidationError, match="source_path"):
        DocumentManifest.model_validate(payload)


@pytest.mark.parametrize(
    "source_label",
    ["/absolute/source.pdf", "../source.pdf", r"C:\private\source.pdf", " bad.pdf"],
)
def test_manifest_rejects_path_like_source_labels(source_label: str) -> None:
    source_hash = hashlib.sha256(b"source").hexdigest()
    payload = _manifest(source_hash).model_dump(mode="python")
    payload["source_label"] = source_label

    with pytest.raises(ValidationError, match="source_label"):
        DocumentManifest.model_validate(payload)


def test_page_box_rejects_inconsistent_or_invalid_geometry() -> None:
    valid = _page_box(0, 200.0, 300.0).model_dump()

    for update in (
        {"width_pt": 199.0},
        {"crop_box": (0.0, 0.0, 201.0, 300.0)},
        {"user_unit": 0.0},
        {"media_box": (0.0, 0.0, float("inf"), 300.0)},
    ):
        with pytest.raises(ValidationError):
            PageBox.model_validate(valid | update)


def test_source_hash_and_run_creation_are_atomic_and_idempotent(tmp_path: Path) -> None:
    source = tmp_path / "book.pdf"
    original = b"%PDF-1.7\nimmutable source bytes\n%%EOF\n"
    source.write_bytes(original)
    original_mode = stat.S_IMODE(source.stat().st_mode)
    expected_hash = hashlib.sha256(original).hexdigest()
    run_root = tmp_path / "runs"

    first = create_run(source, run_root)
    second = create_run(source, run_root)

    assert sha256_file(source) == expected_hash
    assert source.read_bytes() == original
    assert stat.S_IMODE(source.stat().st_mode) == original_mode
    assert first == second
    assert first.document_id == expected_hash
    assert first.run_dir == run_root.resolve() / expected_hash
    assert stat.S_IMODE(run_root.stat().st_mode) == 0o700
    assert stat.S_IMODE(first.run_dir.stat().st_mode) == 0o700
    assert first.source_copy.read_bytes() == original
    assert stat.S_IMODE(first.source_copy.stat().st_mode) == 0o400
    assert list(run_root.glob(".source-*.pdf")) == []


def test_changed_source_gets_a_new_content_addressed_run(tmp_path: Path) -> None:
    source = tmp_path / "book.pdf"
    source.write_bytes(b"first")
    first = create_run(source, tmp_path / "runs")

    source.write_bytes(b"second")
    second = create_run(source, tmp_path / "runs")

    assert first.document_id != second.document_id
    assert first.source_copy.read_bytes() == b"first"
    assert second.source_copy.read_bytes() == b"second"
