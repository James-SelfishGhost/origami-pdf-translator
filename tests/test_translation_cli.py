from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.main import get_command
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.ocr import BackendMetadata, OCRPage, write_ocr_page
from origami_pdf.translation import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    DEFAULT_OPENROUTER_MODEL,
    ModelPricePolicy,
    TranslationSchemaError,
)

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
            result=SimpleNamespace(
                results=[SimpleNamespace(needs_review=False)], cost=0.0003
            ),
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


def test_translate_cli_passes_explicit_unpriced_policy(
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
            result=SimpleNamespace(
                results=[SimpleNamespace(needs_review=True)], cost=0.0004
            ),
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
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["model"] == "example/unpriced"
    assert captured["allow_unpriced_model"] is True
    assert captured["max_output_tokens"] == 256
    assert "max_estimated_request_dollars" not in captured
    assert (
        "--max-estimated-request-dollars"
        not in RUNNER.invoke(cli.app, ["translate-page", "--help"]).output
    )
    policy = captured["price_policy"]
    assert isinstance(policy, ModelPricePolicy)
    assert policy.input_usd_per_million_tokens == 0.5
    assert policy.output_usd_per_million_tokens == 1.25
    payload = json.loads(result.output)
    assert payload["cost"] == 0.0004
    assert payload["needs_review"] == 1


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
            result=SimpleNamespace(
                results=[SimpleNamespace(needs_review=False)], cost=0.0003
            ),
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
    assert captured["fallback_model"] is None
    assert captured["fallback_price_policy"] is None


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


def test_translate_packet_fallback_is_explicit() -> None:
    command = get_command(cli.app)
    translate_packet = command.get_command(None, "translate-packet")
    assert translate_packet is not None
    fallback = next(
        parameter
        for parameter in translate_packet.params
        if "--fallback-model" in getattr(parameter, "opts", ())
    )
    assert fallback.default is None


def test_translate_packet_uses_bundled_default_when_glossary_is_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    output_dir = ocr_path.parents[1] / "translation"
    captured: dict[str, object] = {}

    def fake_translate(paths: list[Path], **kwargs: object) -> SimpleNamespace:
        captured["paths"] = paths
        captured.update(kwargs)
        return SimpleNamespace(
            model=kwargs["model"],
            zdr=kwargs["zdr"],
            pages=[],
            cache_hits=0,
            estimated_cost=0.0,
            actual_cost=0.0,
        )

    monkeypatch.setattr(cli, "translate_ocr_packet", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-packet",
            str(ocr_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    glossary = captured["glossary"]
    assert glossary.document_id == DOCUMENT_ID
    assert glossary.glossary_version == "origami-fukui-v1"
    assert len(glossary.accepted_entries) == 38


def test_translate_packet_cli_rejects_external_output_without_acknowledgement(
    tmp_path: Path,
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    glossary = tmp_path / "glossary.json"
    glossary.write_text("{}", encoding="utf-8")
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-packet",
            str(ocr_path),
            "--glossary",
            str(glossary),
            "--output-dir",
            str(tmp_path / "outside"),
        ],
    )

    assert result.exit_code != 0
    assert "--allow-external-output" in result.output


def test_translate_packet_cli_reports_cost_cache_and_review_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    glossary = tmp_path / "glossary.json"
    glossary.write_text("{}", encoding="utf-8")
    output_dir = tmp_path / "outside"
    captured: dict[str, object] = {}

    def fake_translate(paths: list[Path], **kwargs: object) -> SimpleNamespace:
        captured["paths"] = paths
        captured.update(kwargs)
        return SimpleNamespace(
            model=kwargs["model"],
            zdr=kwargs["zdr"],
            pages=[
                SimpleNamespace(needs_review=2),
                SimpleNamespace(needs_review=0),
            ],
            cache_hits=1,
            estimated_cost=0.002,
            actual_cost=0.001,
        )

    monkeypatch.setattr(cli, "read_glossary", lambda _: object())
    monkeypatch.setattr(cli, "translate_ocr_packet", fake_translate)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-packet",
            str(ocr_path),
            "--glossary",
            str(glossary),
            "--output-dir",
            str(output_dir),
            "--allow-external-output",
            "--max-api-concurrency",
            "3",
            "--fallback-model",
            "example/fallback",
            "--allow-unpriced-model",
            "--fallback-input-price-per-million-tokens",
            "1",
            "--fallback-output-price-per-million-tokens",
            "6",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["pages"] == 2
    assert payload["cache_hits"] == 1
    assert payload["needs_review"] == 2
    assert payload["actual_cost"] == 0.001
    assert "max_estimated_run_dollars" not in captured
    help_output = RUNNER.invoke(cli.app, ["translate-packet", "--help"]).output
    assert "--max-estimated-request-dollars" not in help_output
    assert "--max-estimated-run-dollars" not in help_output
    assert captured["max_api_concurrency"] == 3
    assert captured["fallback_model"] == "example/fallback"
    fallback_policy = captured["fallback_price_policy"]
    assert isinstance(fallback_policy, ModelPricePolicy)
    assert fallback_policy.input_usd_per_million_tokens == 1.0
    assert fallback_policy.output_usd_per_million_tokens == 6.0
    assert DEFAULT_CORRECTIVE_FALLBACK_MODEL == "openai/gpt-5.6-terra"


def test_translate_packet_cli_reports_provider_failures_as_runtime_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr_path = _ocr_artifact(tmp_path)
    glossary = tmp_path / "glossary.json"
    glossary.write_text("{}", encoding="utf-8")

    def fail_translation(*_: object, **__: object) -> None:
        raise TranslationSchemaError("structured response omitted region")

    monkeypatch.setattr(cli, "read_glossary", lambda _: object())
    monkeypatch.setattr(cli, "translate_ocr_packet", fail_translation)
    result = RUNNER.invoke(
        cli.app,
        [
            "translate-packet",
            str(ocr_path),
            "--glossary",
            str(glossary),
            "--output-dir",
            str(tmp_path / "outside"),
            "--allow-external-output",
        ],
    )

    assert result.exit_code == 1
    assert "Error: structured response omitted region" in result.output
    assert "Invalid value for OCR_JSONS" not in result.output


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
