from pathlib import Path

import pytest

from origami_pdf.translation import apply_translation_revisions


def test_revision_application_rejects_translation_artifact_output_collision_before_read(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    artifact_bytes = b"not valid translation JSON\n"
    artifact_path.write_bytes(artifact_bytes)
    revision_path.write_text("not valid revision JSON\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not overwrite the translation artifact"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            artifact_path,
        )

    assert artifact_path.read_bytes() == artifact_bytes


def test_revision_application_rejects_revision_file_output_collision_before_read(
    tmp_path: Path,
) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    revision_bytes = b"not valid revision JSON\n"
    artifact_path.write_text("not valid translation JSON\n", encoding="utf-8")
    revision_path.write_bytes(revision_bytes)

    with pytest.raises(ValueError, match="must not overwrite the revision file"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            revision_path,
        )

    assert revision_path.read_bytes() == revision_bytes


def test_revision_application_detects_symlink_output_collision(tmp_path: Path) -> None:
    artifact_path = tmp_path / "translation.json"
    revision_path = tmp_path / "revision.json"
    output_path = tmp_path / "output.json"
    artifact_path.write_text("not valid translation JSON\n", encoding="utf-8")
    revision_path.write_text("not valid revision JSON\n", encoding="utf-8")
    output_path.symlink_to(artifact_path)

    with pytest.raises(ValueError, match="must not overwrite the translation artifact"):
        apply_translation_revisions(
            artifact_path,
            revision_path,
            output_path,
        )
