from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from PIL import Image
from pypdf import PdfWriter
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.pdf import render_pdf_pages
from origami_pdf.run import create_run, sha256_file

RUNNER = CliRunner()
POLYGON = ((0.1, 0.1), (0.6, 0.1), (0.6, 0.4), (0.1, 0.4))
TEXTS = {"yomitoku": "hello", "paddle": "world"}


def _benchmark_dir_from_output(output: str) -> Path:
    line = next(
        line for line in output.splitlines() if line.startswith("Benchmark: ")
    )
    return Path(line.removeprefix("Benchmark: "))


@pytest.fixture
def two_page_pdf(tmp_path: Path) -> Path:
    path = tmp_path / "two-pages.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=300)
    writer.add_blank_page(width=200, height=300)
    with path.open("wb") as stream:
        writer.write(stream)
    return path


class _SyntheticBackend:
    """Fake backend that reads only the rendered image; never a model."""

    def __init__(self, name: str, text: str) -> None:
        self._metadata = BackendMetadata(name=name, version="1", device="cpu")
        self._text = text

    @property
    def metadata(self) -> BackendMetadata:
        return self._metadata

    def recognize(self, image: Path, page_index: int, *, document_id: str) -> OCRPage:
        digest = sha256_file(Path(image))
        with Image.open(image) as opened:
            width, height = opened.size
        region = OCRRegion(
            region_id=f"{self._metadata.name}-r1",
            page_index=page_index,
            polygon=POLYGON,
            text=self._text,
            reading_order=0,
            backend=self._metadata,
        )
        return OCRPage(
            document_id=document_id,
            source_image_sha256=digest,
            page_index=page_index,
            width_px=width,
            height_px=height,
            regions=(region,),
            backend=self._metadata,
        )


@pytest.fixture
def fake_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    def build(backend: str, *, device: str, lite: bool) -> _SyntheticBackend:
        assert device == "cpu"
        return _SyntheticBackend(backend, TEXTS[backend])

    monkeypatch.setattr(cli, "_build_ocr_backend", build)


def test_benchmark_cli_requires_explicit_pages(two_page_pdf: Path) -> None:
    result = RUNNER.invoke(cli.app, ["benchmark-ocr", str(two_page_pdf)])

    assert result.exit_code != 0
    assert "--pages" in result.output


@pytest.mark.parametrize(
    ("backends", "message"),
    [
        ("yomitoku", "requires at least two distinct"),
        ("yomitoku,yomitoku", "must not repeat"),
        ("yomitoku,", "empty entries"),
        ("yomitoku,tesseract", "unsupported backend"),
    ],
)
def test_benchmark_cli_rejects_bad_backend_lists(
    two_page_pdf: Path, tmp_path: Path, backends: str, message: str
) -> None:
    result = RUNNER.invoke(
        cli.app,
        [
            "benchmark-ocr",
            str(two_page_pdf),
            "--pages",
            "1",
            "--run-root",
            str(tmp_path / "runs"),
            "--backends",
            backends,
        ],
    )

    assert result.exit_code != 0
    assert message in result.output


def test_benchmark_cli_rejects_missing_truth_directory(
    two_page_pdf: Path, tmp_path: Path, fake_backends: None
) -> None:
    result = RUNNER.invoke(
        cli.app,
        [
            "benchmark-ocr",
            str(two_page_pdf),
            "--pages",
            "1",
            "--run-root",
            str(tmp_path / "runs"),
            "--truth-dir",
            str(tmp_path / "absent"),
        ],
    )

    assert result.exit_code != 0
    assert "--truth-dir" in result.output


def test_benchmark_cli_writes_artifacts_into_content_addressed_run(
    two_page_pdf: Path, tmp_path: Path, fake_backends: None
) -> None:
    run_root = tmp_path / "runs"
    result = RUNNER.invoke(
        cli.app,
        [
            "benchmark-ocr",
            str(two_page_pdf),
            "--pages",
            "2",
            "--run-root",
            str(run_root),
            "--dpi",
            "72",
        ],
    )

    assert result.exit_code == 0, result.output
    benchmark_dir = _benchmark_dir_from_output(result.output)
    dpi_root = run_root / sha256_file(two_page_pdf) / "benchmarks" / "ocr" / "72dpi"
    assert benchmark_dir.parent == dpi_root
    assert re.fullmatch(r"[0-9a-f]{16}", benchmark_dir.name)
    assert "No automatic winner" in result.output

    report = json.loads((benchmark_dir / "report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    by_backend = {entry["backend"]: entry for entry in report["results"]}
    assert set(by_backend) == {"yomitoku", "paddle"}
    assert by_backend["yomitoku"]["metadata"]["details"]["config_tier"] == "lite"
    assert by_backend["paddle"]["metadata"]["details"]["config_tier"] == (
        "ocr-only-japanese-server"
    )
    lite_details = by_backend["yomitoku"]["metadata"]["details"]
    assert lite_details["text_recognizer_model"] == "parseq-tiny-dynw-v4"
    assert lite_details["dynamic_width"] is True
    assert lite_details["batch_bucketing"] is True
    assert lite_details["detector_infer_onnx"] is True
    assert lite_details["runtime_scope"] == "lazy-load-plus-selected-pages"
    assert lite_details["constructor_seconds"] >= 0.0
    assert (
        by_backend["paddle"]["metadata"]["details"]["constructor_seconds"] >= 0.0
    )
    assert by_backend["yomitoku"]["character_error_rate"] is None
    assert (benchmark_dir / "report.txt").is_file()

    for backend in ("yomitoku", "paddle"):
        raw = json.loads(
            (benchmark_dir / "raw" / backend / "p0002.json").read_text(
                encoding="utf-8"
            )
        )
        assert raw["page_index"] == 1
        assert raw["regions"][0]["text"] == TEXTS[backend]
    assert (benchmark_dir / "overlays" / "p0002.png").is_file()

    disagreements = json.loads(
        (benchmark_dir / "disagreements.json").read_text(encoding="utf-8")
    )
    assert disagreements["backends"] == ["yomitoku", "paddle"]
    assert [entry["kind"] for entry in disagreements["disagreements"]] == [
        "differing_text"
    ]
    entry = disagreements["disagreements"][0]
    assert entry["region"]["text"] == "hello"
    assert entry["other_region"]["text"] == "world"


def test_benchmark_cli_scores_valid_truth_and_refuses_bad_hash(
    two_page_pdf: Path, tmp_path: Path, fake_backends: None
) -> None:
    run_root = tmp_path / "runs"
    context = create_run(two_page_pdf, run_root)
    artifact = render_pdf_pages(context.source_copy, context.run_dir, [1], 72)[0]
    truth_metadata = BackendMetadata(name="truth", version="1", device="none")
    truth_page = OCRPage(
        document_id=context.document_id,
        source_image_sha256=artifact.sha256,
        page_index=1,
        width_px=artifact.width_px,
        height_px=artifact.height_px,
        regions=(
            OCRRegion(
                region_id="t-r1",
                page_index=1,
                polygon=POLYGON,
                text="hello",
                reading_order=0,
                backend=truth_metadata,
            ),
        ),
        backend=truth_metadata,
    )
    truth_dir = tmp_path / "truth"
    write_ocr_page(truth_dir / "p0002.json", truth_page)

    arguments = [
        "benchmark-ocr",
        str(two_page_pdf),
        "--pages",
        "2",
        "--run-root",
        str(run_root),
        "--dpi",
        "72",
        "--truth-dir",
        str(truth_dir),
    ]
    result = RUNNER.invoke(cli.app, arguments)

    assert result.exit_code == 0, result.output
    scored_dir = _benchmark_dir_from_output(result.output)
    assert scored_dir.parent == context.run_dir / "benchmarks" / "ocr" / "72dpi"
    report = json.loads((scored_dir / "report.json").read_text(encoding="utf-8"))
    by_backend = {entry["backend"]: entry for entry in report["results"]}
    assert by_backend["yomitoku"]["character_error_rate"] == 0.0
    assert by_backend["paddle"]["character_error_rate"] > 0.0

    corrupted = truth_page.model_copy(update={"source_image_sha256": "c" * 64})
    write_ocr_page(truth_dir / "p0002.json", corrupted)
    refused = RUNNER.invoke(cli.app, arguments)

    assert refused.exit_code != 0
    assert "SHA-256 mismatch" in refused.output

    unscored = RUNNER.invoke(cli.app, arguments[: len(arguments) - 2])
    assert unscored.exit_code == 0, unscored.output
    unscored_dir = _benchmark_dir_from_output(unscored.output)
    assert unscored_dir != scored_dir
    assert unscored_dir.parent == scored_dir.parent
    assert (scored_dir / "report.json").is_file()
