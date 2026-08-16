from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.ocr import BackendMetadata, OCRPage, write_ocr_page
from origami_pdf.translation import DEFAULT_OPENROUTER_MODEL, ModelPricePolicy

DOCUMENT_ID = "a" * 64
SOURCE_IMAGE_SHA256 = "b" * 64
RUNNER = CliRunner()


def _ocr_artifact(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / DOCUMENT_ID
    ocr_path = run_dir / "ocr" / "page-0001.json"
    write_ocr_page(
        ocr_path,
        OCRPage(
            document_id=DOCUMENT_ID,
            source_image_sha256=SOURCE_IMAGE_SHA256,
            page_index=0,
            width_px=100,
            height_px=100,
            backend=BackendMetadata(name="fixture", version="1", device="cpu"),
        ),
    )
    return ocr_path


def test_translate_cli_rejects_external_output_without_acknowledgement(
    tmp_path: Path,
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-page",
            str(ocr_path),
            "--output",
            str(tmp_path / "outside.json"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow-external-output" in result.output


def test_translate_cli_allows_external_output_only_with_acknowledgement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    output = tmp_path / "outside.json"
    called = False

    def fake_translate(_: Path, **kwargs: object) -> tuple[SimpleNamespace, bool]:
        nonlocal called
        called = True
        artifact = SimpleNamespace(
            model=kwargs["model"],
            zdr=kwargs["zdr"],
            result=SimpleNamespace(results=[object()], cost=0.0003),
        )
        return artifact, False

    monkeypatch.setattr(cli, "translate_ocr_page", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-page",
            str(ocr_path),
            "--output",
            str(output),
            "--allow-external-output",
        ],
    )

    assert result.exit_code == 0, result.output
    assert called is True


def test_translate_cli_passes_explicit_unpriced_policy_and_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    output = ocr_path.parent / "translation.json"
    captured: dict[str, object] = {}

    def fake_translate(path: Path, **kwargs: object) -> tuple[SimpleNamespace, bool]:
        captured["path"] = path
        captured.update(kwargs)
        artifact = SimpleNamespace(
            model=kwargs["model"],
            zdr=kwargs["zdr"],
            result=SimpleNamespace(results=[object()], cost=0.0004),
        )
        return artifact, False

    monkeypatch.setattr(cli, "translate_ocr_page", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-page",
            str(ocr_path),
            "--output",
            str(output),
            "--model",
            "example/unpriced",
            "--allow-unpriced-model",
            "--input-price-per-million-tokens",
            "0.5",
            "--output-price-per-million-tokens",
            "1.25",
            "--max-output-tokens",
            "256",
            "--max-estimated-request-dollars",
            "0.002",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["model"] == "example/unpriced"
    assert captured["allow_unpriced_model"] is True
    assert captured["max_output_tokens"] == 256
    assert captured["max_estimated_request_dollars"] == 0.002
    policy = captured["price_policy"]
    assert isinstance(policy, ModelPricePolicy)
    assert policy.input_usd_per_million_tokens == 0.5
    assert policy.output_usd_per_million_tokens == 1.25
    assert json.loads(result.output)["cost"] == 0.0004


def test_translate_cli_default_model_has_pinned_budget_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    output = ocr_path.parent / "translation.json"
    captured: dict[str, object] = {}

    def fake_translate(_: Path, **kwargs: object) -> tuple[SimpleNamespace, bool]:
        captured.update(kwargs)
        artifact = SimpleNamespace(
            model=kwargs["model"],
            zdr=kwargs["zdr"],
            result=SimpleNamespace(results=[object()], cost=0.0003),
        )
        return artifact, False

    monkeypatch.setattr(cli, "translate_ocr_page", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        ["translate-page", str(ocr_path), "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert captured["model"] == DEFAULT_OPENROUTER_MODEL
    assert captured["allow_unpriced_model"] is False
    assert captured["price_policy"] is None


def test_translate_cli_rejects_unpriced_model_before_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    output = ocr_path.parent / "translation.json"
    called = False

    def fake_translate(_: Path, **__: object) -> tuple[SimpleNamespace, bool]:
        nonlocal called
        called = True
        raise AssertionError("translation workflow must not be called")

    monkeypatch.setattr(cli, "translate_ocr_page", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-page",
            str(ocr_path),
            "--output",
            str(output),
            "--model",
            "example/unpriced",
        ],
    )

    assert result.exit_code != 0
    assert "no pinned price metadata" in result.output
    assert called is False


def test_apply_revisions_cli_rejects_external_output_without_acknowledgement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir = tmp_path / "runs" / DOCUMENT_ID
    run_dir.mkdir(parents=True)
    translation = run_dir / "translation.json"
    revision = run_dir / "revision.json"
    translation.write_text("{}", encoding="utf-8")
    revision.write_text("{}", encoding="utf-8")
    artifact_type = SimpleNamespace(
        model_validate_json=lambda _: SimpleNamespace(document_id=DOCUMENT_ID)
    )
    monkeypatch.setattr(cli, "TranslationArtifact", artifact_type)

    result = RUNNER.invoke(
        cli.app,
        [
            "apply-revisions",
            str(translation),
            str(revision),
            "--output",
            str(tmp_path / "outside.json"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow-external-output" in result.output
