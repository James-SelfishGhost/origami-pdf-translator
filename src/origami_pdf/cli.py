"""Command-line entry points for local PDF inspection and rendering."""

from __future__ import annotations

import json
import time
import webbrowser
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from .book_acceptance import (
    AcceptanceRefused,
    acceptance_summary,
    approve_run,
)
from .book_service import BookServiceError, execute_book_run, review_queue_summary
from .book_setup import baseline_book_decision
from .book_workflow import (
    REFERENCE_PAGES,
    BookWorkflowConfig,
    BookWorkflowError,
)
from .config import PipelineConfig
from .dashboard import HOST, serve_run
from .full_book import (
    MAX_STAGE_ATTEMPTS,
    MAX_STAGE_WORKERS,
    FullBookError,
)
from .manifest import DocumentManifest, RenderManifest, atomic_write_json
from .mutation_lock import RunMutationLockError
from .ocr import (
    OCRBackend,
    OCRBackendError,
    PaddleOCRBackend,
    YomiTokuBackend,
    load_truth_pages,
    read_ocr_page,
    run_ocr_benchmark,
    write_ocr_page,
)
from .pdf import (
    PDFError,
    PDFPreflight,
    parse_page_selection,
    render_pdf_pages,
)
from .platform_probe import collect_platform_report, write_platform_report
from .rendering import (
    BOOK_ROOT_DIR,
    PacketError,
    ProofAuditError,
    ReviewDraftError,
    build_review_draft,
    render_packet,
    render_page_proof,
)
from .review_queue import (
    DEFAULT_PRIMARY_OCR_BACKEND,
    DEFAULT_SECONDARY_OCR_BACKEND,
    ReviewQueueError,
    build_review_queue,
    review_queue_path,
    write_review_queue,
)
from .run import (
    RunContext,
    SourceChangedError,
    create_run,
    import_source_pdf,
    sha256_file,
)
from .run_request import (
    DEFAULT_GLOSSARY_RELATIVE_PATH,
    PrivacySettings,
    RunRequestError,
    default_run_request,
    read_run_request,
)
from .translation import (
    DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    DEFAULT_MAX_API_CONCURRENCY,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_PROMPT_VERSION,
    DEFAULT_REVIEW_PROMPT_VERSION,
    DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    MAX_API_CONCURRENCY,
    PAGE_VISION_BENCHMARK_PAGE_INDEXES,
    PAGE_VISION_REPORT_NAME,
    PINNED_MODEL_PRICING,
    TRANSLATION_PACKET_MANIFEST_NAME,
    VISION_BENCHMARK_REPORT_NAME,
    ModelPricePolicy,
    TranslationArtifact,
    TranslationError,
    VisionCandidate,
    VisionCorrectiveConfig,
    apply_translation_revisions,
    benchmark_vision_crops,
    benchmark_vision_pages,
    default_glossary,
    read_glossary,
    translate_ocr_packet,
    translate_ocr_page,
)
from .web_app import app_url, create_app_server

app = typer.Typer(
    name="origami-pdf",
    help="Build page-faithful English PDFs from scanned Japanese origami books.",
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)

SourceArgument = Annotated[
    Path,
    typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
]
RunDirectoryArgument = Annotated[
    Path,
    typer.Argument(exists=True, file_okay=False, dir_okay=True, readable=True),
]
RunRootOption = Annotated[
    Path, typer.Option("--run-root", help="Artifact root directory.")
]
JsonOption = Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")]


def _prepare(
    source: Path, config: PipelineConfig
) -> tuple[RunContext, PDFPreflight, DocumentManifest]:
    return import_source_pdf(source, config.run_root)


def _echo_json(payload: dict[str, Any]) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _command_error(error: Exception, parameter: str) -> typer.BadParameter:
    return typer.BadParameter(str(error), param_hint=parameter)


@app.command("probe-platform")
def probe_platform_command(
    backend: Annotated[
        Literal["cpu", "rocm"],
        typer.Option(
            "--backend",
            help="Execution backend to probe; CPU skips ROCm execution.",
        ),
    ] = "cpu",
    uv_lock: Annotated[
        Path | None,
        typer.Option(
            "--uv-lock",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Lock file whose SHA-256 should enter the report.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            file_okay=True,
            dir_okay=False,
            writable=True,
            help="Optional JSON evidence destination.",
        ),
    ] = None,
) -> None:
    """Observe host, runtime, GPU, and optional ROCm capability without changes."""

    try:
        report = collect_platform_report(
            requested_backend=backend,
            uv_lock_path=uv_lock,
        )
        if output is not None:
            write_platform_report(output, report)
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "--backend") from error
    _echo_json(report.model_dump(mode="json"))


@app.command("inspect")
def inspect_command(
    source: SourceArgument,
    run_root: RunRootOption = Path("runs"),
    json_output: JsonOption = False,
) -> None:
    """Hash, snapshot, and inspect a source PDF without changing it."""

    try:
        config = PipelineConfig(run_root=run_root)
        context, preflight, manifest = _prepare(source, config)
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        raise _command_error(error, "SOURCE") from error

    if json_output:
        _echo_json(
            {
                "manifest": manifest.model_dump(mode="json"),
                "profiles": [
                    profile.model_dump(mode="json") for profile in preflight.profiles
                ],
                "run_directory": str(context.run_dir),
            }
        )
        return

    typer.echo(f"Document: {context.document_id}")
    typer.echo(f"Pages: {preflight.page_count}")
    typer.echo(f"Run: {context.run_dir}")
    for page, profile in zip(preflight.pages, preflight.profiles, strict=True):
        typer.echo(
            f"  Page {page.page_index + 1}: {page.width_pt:g} x {page.height_pt:g} pt, "
            f"rotation {page.rotation}, {profile.content_type}, "
            f"text {profile.text_character_count} chars, images {profile.image_count}"
        )


@app.command("render")
def render_command(
    source: SourceArgument,
    run_root: RunRootOption = Path("runs"),
    pages: Annotated[
        str | None,
        typer.Option("--pages", help="1-based pages, for example: 1,3-5."),
    ] = None,
    dpi: Annotated[int, typer.Option("--dpi", min=1, help="Raster resolution.")] = 300,
    json_output: JsonOption = False,
) -> None:
    """Create deterministic canonical page images for selected pages."""

    try:
        config = PipelineConfig(run_root=run_root, dpi=dpi)
        context, preflight, _ = _prepare(source, config)
        selected = parse_page_selection(pages, preflight.page_count)
        artifacts = render_pdf_pages(
            context.source_copy,
            context.run_dir,
            selected,
            config.dpi,
        )
        render_manifest = RenderManifest(
            document_id=context.document_id,
            source_sha256=context.source_sha256,
            dpi=config.dpi,
            pages=artifacts,
        )
        render_manifest_path = context.run_dir / f"render-{config.dpi}dpi.json"
        atomic_write_json(render_manifest_path, render_manifest)
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        parameter = (
            "--pages"
            if isinstance(error, ValueError) and pages is not None
            else "SOURCE"
        )
        raise _command_error(error, parameter) from error

    if json_output:
        _echo_json(
            {
                "render_manifest": render_manifest.model_dump(mode="json"),
                "render_manifest_path": str(render_manifest_path),
                "run_directory": str(context.run_dir),
            }
        )
        return

    typer.echo(f"Document: {context.document_id}")
    typer.echo(f"Rendered {len(artifacts)} page(s) at {config.dpi} DPI")
    for artifact in artifacts:
        typer.echo(
            f"  Page {artifact.page_index + 1}: {artifact.width_px} x "
            f"{artifact.height_px} px -> {artifact.source_image}"
        )
    typer.echo(f"Run: {context.run_dir}")


_YOMITOKU_LITE_RECOGNIZER = "parseq-tiny-dynw-v4"


def _build_ocr_backend(
    backend: str, *, device: str, lite: bool
) -> YomiTokuBackend | PaddleOCRBackend:
    """Construct one supported local OCR backend by CLI name."""

    if backend == "yomitoku":
        configs = (
            {
                "ocr": {
                    "text_recognizer": {
                        "model_name": _YOMITOKU_LITE_RECOGNIZER,
                        "dynamic_width": True,
                        "batch_bucketing": True,
                        "device": device,
                    },
                    "text_detector": {
                        "device": device,
                        "infer_onnx": device == "cpu",
                    },
                }
            }
            if lite
            else None
        )
        return YomiTokuBackend(device=device, configs=configs)
    if backend == "paddle":
        return PaddleOCRBackend(device=device)
    raise ValueError("backend must be 'yomitoku' or 'paddle'")


@app.command("ocr")
def ocr_command(
    source: SourceArgument,
    run_root: RunRootOption = Path("runs"),
    pages: Annotated[
        str | None,
        typer.Option("--pages", help="1-based pages, for example: 1,3-5."),
    ] = None,
    dpi: Annotated[int, typer.Option("--dpi", min=1)] = 300,
    backend: Annotated[str, typer.Option("--backend")] = "yomitoku",
    device: Annotated[str, typer.Option("--device")] = "cpu",
    lite: Annotated[
        bool,
        typer.Option("--lite/--full", help="Use YomiToku's CPU-oriented lite models."),
    ] = True,
) -> None:
    """Render selected pages and run a normalized local OCR backend."""

    try:
        config = PipelineConfig(run_root=run_root, dpi=dpi)
        context, preflight, _ = _prepare(source, config)
        selected = parse_page_selection(pages, preflight.page_count)
        artifacts = render_pdf_pages(
            context.source_copy,
            context.run_dir,
            selected,
            config.dpi,
        )
        if backend == "paddle" and not lite:
            raise ValueError("--full applies only to the YomiToku backend")
        ocr_backend = _build_ocr_backend(backend, device=device, lite=lite)

        started = time.perf_counter()
        outputs: list[dict[str, object]] = []
        for artifact in artifacts:
            image_path = context.run_dir / artifact.source_image
            page = ocr_backend.recognize(
                image_path,
                artifact.page_index,
                document_id=context.document_id,
            )
            if page.source_image_sha256 != artifact.sha256:
                raise ValueError(
                    "OCR source image SHA-256 does not match the rendered page artifact"
                )
            output_path = (
                context.run_dir
                / "pages"
                / f"p{artifact.page_index + 1:04d}"
                / "ocr"
                / f"{backend}.json"
            )
            write_ocr_page(output_path, page)
            outputs.append(
                {
                    "page": artifact.page_index + 1,
                    "regions": len(page.regions),
                    "output": str(output_path),
                }
            )
        _echo_json(
            {
                "backend": ocr_backend.metadata.model_dump(mode="json"),
                "elapsed_seconds": time.perf_counter() - started,
                "pages": outputs,
            }
        )
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        raise _command_error(error, "--backend") from error


def _parse_backend_labels(specification: str) -> tuple[str, ...]:
    labels = tuple(term.strip() for term in specification.split(","))
    if any(not label for label in labels):
        raise ValueError("backend list may not contain empty entries")
    if len(set(labels)) != len(labels):
        raise ValueError("backend list must not repeat a backend")
    if len(labels) < 2:
        raise ValueError("benchmarking requires at least two distinct backends")
    unsupported = [label for label in labels if label not in ("yomitoku", "paddle")]
    if unsupported:
        raise ValueError(
            "unsupported backend(s): "
            + ", ".join(unsupported)
            + "; supported backends are 'yomitoku' and 'paddle'"
        )
    return labels


def _backend_config_details(
    label: str, *, device: str, lite: bool
) -> dict[str, str | bool]:
    """Record the requested tier before lazy adapter loading.

    Runtime and reading-order comparisons need this context. PaddleOCR uses
    the adapter's OCR-only Japanese profile; YomiToku defaults to its
    CPU-oriented lite profile.
    """

    if label == "yomitoku":
        if not lite:
            return {"config_tier": "full"}
        return {
            "config_tier": "lite",
            "text_recognizer_model": _YOMITOKU_LITE_RECOGNIZER,
            "dynamic_width": True,
            "batch_bucketing": True,
            "detector_infer_onnx": device == "cpu",
        }
    return {"config_tier": "ocr-only-japanese-server"}


@app.command("benchmark-ocr")
def benchmark_ocr_command(
    source: SourceArgument,
    pages: Annotated[
        str,
        typer.Option("--pages", help="Required 1-based pages, for example: 1,3-5."),
    ],
    run_root: RunRootOption = Path("runs"),
    backends: Annotated[
        str,
        typer.Option("--backends", help="Comma-separated distinct backends."),
    ] = "yomitoku,paddle",
    dpi: Annotated[int, typer.Option("--dpi", min=1)] = 300,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    lite: Annotated[
        bool,
        typer.Option("--lite/--full", help="Use YomiToku's CPU-oriented lite models."),
    ] = True,
    truth_dir: Annotated[
        Path | None,
        typer.Option(
            "--truth-dir",
            exists=True,
            file_okay=False,
            readable=True,
            help="Directory of strict pXXXX.json truth pages.",
        ),
    ] = None,
) -> None:
    """Benchmark OCR backends over identical rendered pages; no winner is chosen."""

    try:
        labels = _parse_backend_labels(backends)
    except ValueError as error:
        raise _command_error(error, "--backends") from error
    try:
        config = PipelineConfig(run_root=run_root, dpi=dpi)
        context, preflight, _ = _prepare(source, config)
        selected = parse_page_selection(pages, preflight.page_count)
        artifacts = render_pdf_pages(
            context.source_copy,
            context.run_dir,
            selected,
            config.dpi,
        )
        truth = None
        if truth_dir is not None:
            try:
                truth = load_truth_pages(
                    truth_dir, artifacts, document_id=context.document_id
                )
            except (OSError, ValueError) as error:
                raise _command_error(error, "--truth-dir") from error
        constructed: dict[str, OCRBackend] = {}
        construction_seconds: dict[str, float] = {}
        for label in labels:
            construction_started = time.perf_counter()
            constructed[label] = _build_ocr_backend(label, device=device, lite=lite)
            construction_seconds[label] = time.perf_counter() - construction_started
        result = run_ocr_benchmark(
            constructed,
            artifacts,
            run_dir=context.run_dir,
            document_id=context.document_id,
            dpi=config.dpi,
            truth=truth,
            backend_details={
                label: _backend_config_details(label, device=device, lite=lite)
                for label in labels
            },
            constructor_seconds=construction_seconds,
        )
    except OCRBackendError as error:
        raise _command_error(error, "--backends") from error
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        parameter = "--pages" if isinstance(error, ValueError) else "SOURCE"
        raise _command_error(error, parameter) from error

    typer.echo(f"Document: {context.document_id}")
    typer.echo(f"Run: {context.run_dir}")
    typer.echo(f"Benchmark: {result.benchmark_dir}")
    typer.echo("")
    typer.echo(result.report.human_summary())
    typer.echo("")
    typer.echo(f"Report JSON: {result.report_json_path}")
    typer.echo(f"Summary: {result.report_summary_path}")
    typer.echo(f"Disagreements: {result.disagreements_path}")
    typer.echo(f"Overlays: {result.benchmark_dir / 'overlays'}")


def _output_is_inside_document_run(
    input_json: Path,
    document_id: str,
    output: Path,
) -> bool:
    resolved_input = Path(input_json).expanduser().resolve(strict=True)
    run_ancestor = next(
        (parent for parent in resolved_input.parents if parent.name == document_id),
        None,
    )
    if run_ancestor is None:
        return False
    resolved_output = Path(output).expanduser().resolve(strict=False)
    return resolved_output.is_relative_to(run_ancestor)


def _translation_output_is_inside_run(ocr_json: Path, output: Path) -> bool:
    page = read_ocr_page(ocr_json)
    return _output_is_inside_document_run(ocr_json, page.document_id, output)


def _translation_packet_output_is_inside_run(
    ocr_jsons: list[Path], output_dir: Path
) -> bool:
    if not ocr_jsons:
        return False
    page = read_ocr_page(ocr_jsons[0])
    return _output_is_inside_document_run(ocr_jsons[0], page.document_id, output_dir)


def _translation_price_policy(
    *,
    model: str,
    allow_unpriced_model: bool,
    input_price_per_million_tokens: float | None,
    output_price_per_million_tokens: float | None,
) -> ModelPricePolicy | None:
    supplied_prices = (
        input_price_per_million_tokens,
        output_price_per_million_tokens,
    )
    if (supplied_prices[0] is None) != (supplied_prices[1] is None):
        raise ValueError(
            "both --input-price-per-million-tokens and "
            "--output-price-per-million-tokens are required together"
        )
    model_has_pinned_price = model.strip().lower() in PINNED_MODEL_PRICING
    if not model_has_pinned_price and not allow_unpriced_model:
        raise ValueError(
            "model has no pinned price metadata; pass --allow-unpriced-model "
            "and supply both token prices"
        )
    if not model_has_pinned_price and supplied_prices[0] is None:
        raise ValueError(
            "an explicitly allowed unpriced model requires both token prices"
        )
    if model_has_pinned_price and supplied_prices[0] is not None:
        raise ValueError("custom prices cannot override pinned model pricing")
    if supplied_prices[0] is None or supplied_prices[1] is None:
        return None
    return ModelPricePolicy(
        input_usd_per_million_tokens=supplied_prices[0],
        output_usd_per_million_tokens=supplied_prices[1],
    )


def _fallback_price_policy(
    *,
    fallback_model: str | None,
    allow_unpriced_model: bool,
    input_price_per_million_tokens: float | None,
    output_price_per_million_tokens: float | None,
) -> ModelPricePolicy | None:
    if fallback_model is None:
        if (
            input_price_per_million_tokens is not None
            or output_price_per_million_tokens is not None
        ):
            raise ValueError("fallback prices require --fallback-model")
        return None
    return _translation_price_policy(
        model=fallback_model,
        allow_unpriced_model=allow_unpriced_model,
        input_price_per_million_tokens=input_price_per_million_tokens,
        output_price_per_million_tokens=output_price_per_million_tokens,
    )


@app.command("translate-page")
def translate_page_command(
    ocr_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    output: Annotated[Path, typer.Option("--output")],
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Explicit OpenRouter text model; default is the pinned budget route.",
        ),
    ] = DEFAULT_OPENROUTER_MODEL,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="On restricts requests to ZDR endpoints; --no-zdr allows regular routing.",
        ),
    ] = True,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Maximum completion tokens included in the pre-request cost estimate.",
        ),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    allow_unpriced_model: Annotated[
        bool,
        typer.Option(
            "--allow-unpriced-model",
            help="Acknowledge a model without pinned pricing; explicit prices are also required.",
        ),
    ] = False,
    input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--input-price-per-million-tokens",
            help="Input price for an explicitly allowed unpriced model.",
        ),
    ] = None,
    output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--output-price-per-million-tokens",
            help="Output price for an explicitly allowed unpriced model.",
        ),
    ] = None,
    fallback_model: Annotated[
        str | None,
        typer.Option(
            "--fallback-model",
            help="Corrective model for schema-invalid or length-truncated responses.",
        ),
    ] = None,
    fallback_input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-input-price-per-million-tokens",
            help="Input price for an explicitly allowed unpriced fallback model.",
        ),
    ] = None,
    fallback_output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-output-price-per-million-tokens",
            help="Output price for an explicitly allowed unpriced fallback model.",
        ),
    ] = None,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge writing outside the OCR artifact's content-addressed run.",
        ),
    ] = False,
) -> None:
    """Translate normalized OCR as text only; no page image is uploaded."""

    try:
        if not allow_external_output and not _translation_output_is_inside_run(
            ocr_json, output
        ):
            raise ValueError(
                "--output must be inside the OCR artifact's content-addressed run; "
                "pass --allow-external-output to acknowledge an external destination"
            )
        price_policy = _translation_price_policy(
            model=model,
            allow_unpriced_model=allow_unpriced_model,
            input_price_per_million_tokens=input_price_per_million_tokens,
            output_price_per_million_tokens=output_price_per_million_tokens,
        )
        fallback_price_policy = _fallback_price_policy(
            fallback_model=fallback_model,
            allow_unpriced_model=allow_unpriced_model,
            input_price_per_million_tokens=(fallback_input_price_per_million_tokens),
            output_price_per_million_tokens=(fallback_output_price_per_million_tokens),
        )
        artifact, cache_hit = translate_ocr_page(
            ocr_json,
            output_path=output,
            model=model,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
            fallback_model=fallback_model,
            fallback_price_policy=fallback_price_policy,
        )
        _echo_json(
            {
                "model": artifact.model,
                "zdr": artifact.zdr,
                "regions": len(artifact.result.results),
                "needs_review": sum(
                    result.needs_review for result in artifact.result.results
                ),
                "cache_hit": cache_hit,
                "cost": artifact.result.cost,
                "output": str(output),
            }
        )
    except TranslationError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "OCR_JSON") from error


@app.command("translate-packet")
def translate_packet_command(
    ocr_jsons: Annotated[
        list[Path],
        typer.Argument(
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Ordered normalized OCR page artifacts.",
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
    glossary_json: Annotated[
        Path | None,
        typer.Option(
            "--glossary",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Accepted glossary override; defaults to the bundled reviewed glossary.",
        ),
    ] = None,
    model: Annotated[
        str,
        typer.Option(
            "--model",
            help="Explicit OpenRouter text model; default is the pinned budget route.",
        ),
    ] = DEFAULT_OPENROUTER_MODEL,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="On restricts requests to ZDR endpoints; --no-zdr allows regular routing.",
        ),
    ] = True,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Maximum completion tokens included in every request estimate.",
        ),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    max_api_concurrency: Annotated[
        int,
        typer.Option(
            "--max-api-concurrency",
            min=1,
            max=MAX_API_CONCURRENCY,
            help="Maximum simultaneous translation requests; defaults to one.",
        ),
    ] = DEFAULT_MAX_API_CONCURRENCY,
    allow_unpriced_model: Annotated[
        bool,
        typer.Option(
            "--allow-unpriced-model",
            help="Acknowledge a model without pinned pricing; explicit prices are also required.",
        ),
    ] = False,
    input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--input-price-per-million-tokens",
            help="Input price for an explicitly allowed unpriced model.",
        ),
    ] = None,
    output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--output-price-per-million-tokens",
            help="Output price for an explicitly allowed unpriced model.",
        ),
    ] = None,
    fallback_model: Annotated[
        str | None,
        typer.Option(
            "--fallback-model",
            help="Corrective model for schema-invalid or length-truncated responses.",
        ),
    ] = None,
    fallback_input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-input-price-per-million-tokens",
            help="Input price for an explicitly allowed unpriced fallback model.",
        ),
    ] = None,
    fallback_output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-output-price-per-million-tokens",
            help="Output price for an explicitly allowed unpriced fallback model.",
        ),
    ] = None,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge writing outside the OCR artifacts' content-addressed run.",
        ),
    ] = False,
) -> None:
    """Translate ordered OCR pages as a cached, contextual text-only packet."""

    try:
        if not allow_external_output and not _translation_packet_output_is_inside_run(
            ocr_jsons, output_dir
        ):
            raise ValueError(
                "--output-dir must be inside the OCR artifact's content-addressed run; "
                "pass --allow-external-output to acknowledge an external destination"
            )
        price_policy = _translation_price_policy(
            model=model,
            allow_unpriced_model=allow_unpriced_model,
            input_price_per_million_tokens=input_price_per_million_tokens,
            output_price_per_million_tokens=output_price_per_million_tokens,
        )
        fallback_price_policy = _fallback_price_policy(
            fallback_model=fallback_model,
            allow_unpriced_model=allow_unpriced_model,
            input_price_per_million_tokens=(fallback_input_price_per_million_tokens),
            output_price_per_million_tokens=(fallback_output_price_per_million_tokens),
        )
        manifest = translate_ocr_packet(
            ocr_jsons,
            output_dir=output_dir,
            glossary=(
                read_glossary(glossary_json)
                if glossary_json is not None
                else default_glossary(read_ocr_page(ocr_jsons[0]).document_id)
            ),
            model=model,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            max_api_concurrency=max_api_concurrency,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
            fallback_model=fallback_model,
            fallback_price_policy=fallback_price_policy,
        )
        _echo_json(
            {
                "model": manifest.model,
                "zdr": manifest.zdr,
                "pages": len(manifest.pages),
                "cache_hits": manifest.cache_hits,
                "needs_review": sum(page.needs_review for page in manifest.pages),
                "estimated_cost": manifest.estimated_cost,
                "actual_cost": manifest.actual_cost,
                "manifest": str(output_dir / TRANSLATION_PACKET_MANIFEST_NAME),
            }
        )
    except TranslationError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "OCR_JSONS") from error


def _parse_vision_candidates(specifications: list[str]) -> list[VisionCandidate]:
    candidates: list[VisionCandidate] = []
    for specification in specifications:
        fields = [field.strip() for field in specification.split(",")]
        if len(fields) not in (8, 9):
            raise ValueError(
                "each --candidate must contain MODEL,PROVIDER,ENDPOINT_TAG,"
                "PRICING_SNAPSHOT_UTC,INPUT_USD_PER_MILLION,"
                "OUTPUT_USD_PER_MILLION,REASONING_USD_PER_MILLION,"
                "IMAGE_TOKEN_MODEL and optional OUTPUT_TOKEN_PARAMETER"
            )
        (
            model,
            provider,
            endpoint,
            snapshot,
            input_price,
            output_price,
            reasoning_price,
            image_model,
        ) = fields[:8]
        output_parameter = fields[8] if len(fields) == 9 else "max_tokens"
        image_token_model: Literal[
            "gemini3_fixed", "qwen_32px_grid", "openai56_32px_grid"
        ]
        if image_model == "gemini3_fixed":
            image_token_model = "gemini3_fixed"
        elif image_model == "qwen_32px_grid":
            image_token_model = "qwen_32px_grid"
        elif image_model == "openai56_32px_grid":
            image_token_model = "openai56_32px_grid"
        else:
            raise ValueError(
                "IMAGE_TOKEN_MODEL must be 'gemini3_fixed', 'qwen_32px_grid', "
                "or 'openai56_32px_grid'"
            )
        output_token_parameter: Literal["max_tokens", "max_completion_tokens"]
        if output_parameter == "max_tokens":
            output_token_parameter = "max_tokens"
        elif output_parameter == "max_completion_tokens":
            output_token_parameter = "max_completion_tokens"
        else:
            raise ValueError(
                "OUTPUT_TOKEN_PARAMETER must be 'max_tokens' or 'max_completion_tokens'"
            )
        try:
            candidates.append(
                VisionCandidate(
                    model=model,
                    provider=provider,
                    endpoint_tag=endpoint,
                    pricing_snapshot_utc=snapshot,
                    input_usd_per_million_tokens=float(input_price),
                    output_usd_per_million_tokens=float(output_price),
                    internal_reasoning_usd_per_million_tokens=float(reasoning_price),
                    image_token_model=image_token_model,
                    output_token_parameter=output_token_parameter,
                )
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"invalid --candidate {model!r}: {error}") from None
    if not candidates:
        raise ValueError("at least one --candidate is required")
    return candidates


@app.command("benchmark-vision-crops")
def benchmark_vision_crops_command(
    ocr_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    source_image: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    page: Annotated[
        int,
        typer.Option("--page", min=1, help="Explicit one-based OCR page number."),
    ],
    regions: Annotated[
        list[str],
        typer.Option(
            "--region", help="Explicit OCR region ID; repeat for each crop pair."
        ),
    ],
    candidate_specs: Annotated[
        list[str],
        typer.Option(
            "--candidate",
            help=(
                "Repeat an exact route as MODEL,PROVIDER,ENDPOINT_TAG,"
                "PRICING_SNAPSHOT_UTC,INPUT_USD_PER_MILLION,"
                "OUTPUT_USD_PER_MILLION,REASONING_USD_PER_MILLION,"
                "IMAGE_TOKEN_MODEL: gemini3_fixed, qwen_32px_grid, or "
                "openai56_32px_grid; optionally append OUTPUT_TOKEN_PARAMETER "
                "(max_tokens or max_completion_tokens)."
            ),
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
    timeout: Annotated[
        float,
        typer.Option(
            "--timeout", help="Required OpenRouter request timeout in seconds."
        ),
    ],
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Explicit completion-token ceiling used for routing and estimates.",
        ),
    ] = DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="On restricts requests to ZDR endpoints; --no-zdr allows regular routing.",
        ),
    ] = True,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge writing generated crop evidence outside the OCR run.",
        ),
    ] = False,
) -> None:
    """Benchmark exact OpenRouter routes using generated crop pairs, never pages."""

    try:
        ocr_page = read_ocr_page(ocr_json)
        if not allow_external_output and not _output_is_inside_document_run(
            ocr_json, ocr_page.document_id, output_dir
        ):
            raise ValueError(
                "--output-dir must be inside the OCR artifact's content-addressed run; "
                "pass --allow-external-output to acknowledge an external destination"
            )
        report = benchmark_vision_crops(
            ocr_json,
            source_image,
            regions,
            _parse_vision_candidates(candidate_specs),
            output_dir,
            page_index=page - 1,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
        )
        _echo_json(
            {
                "attempts": len(report.attempts),
                "successes": sum(item.status == "success" for item in report.attempts),
                "failures": sum(item.status == "failure" for item in report.attempts),
                "cache_hits": report.cache_hits,
                "network_requests": report.network_requests,
                "estimated_network_cost": report.estimated_network_cost,
                "actual_network_cost": report.actual_network_cost,
                "zdr": report.zdr,
                "report": str(output_dir / VISION_BENCHMARK_REPORT_NAME),
            }
        )
    except TranslationError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "OCR_JSON") from error


def _parse_page_vision_images(specifications: list[str]) -> dict[int, Path]:
    expected = {index + 1 for index in PAGE_VISION_BENCHMARK_PAGE_INDEXES}
    parsed: dict[int, Path] = {}
    for specification in specifications:
        page_text, separator, path_text = specification.partition("=")
        if not separator or not page_text or not path_text:
            raise ValueError("each --page-image must be PAGE=PATH")
        try:
            page = int(page_text)
        except ValueError:
            raise ValueError("--page-image PAGE must be an integer") from None
        if page not in expected:
            raise ValueError(
                "--page-image PAGE must be one of 1, 8, 9, 10, 13, 29, 74, 81, or 112"
            )
        if page in parsed:
            raise ValueError(f"duplicate --page-image for page {page}")
        image = Path(path_text).expanduser()
        if not image.is_file():
            raise ValueError(f"--page-image does not exist or is not a file: {image}")
        parsed[page] = image
    if set(parsed) != expected:
        missing = sorted(expected - set(parsed))
        raise ValueError(
            f"--page-image must cover the exact nine-page packet; missing {missing}"
        )
    return {page - 1: parsed[page] for page in sorted(parsed)}


@app.command("benchmark-vision-pages")
def benchmark_vision_pages_command(
    request_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    truth_manifest: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    page_image_specs: Annotated[
        list[str],
        typer.Option(
            "--page-image",
            help=(
                "Rendered source page as PAGE=PATH; repeat for exactly "
                "1,8,9,10,13,29,74,81,112."
            ),
        ),
    ],
    candidate_specs: Annotated[
        list[str],
        typer.Option(
            "--candidate",
            help=(
                "Repeat the same exact candidate syntax used by "
                "benchmark-vision-crops; at least primary and fallback are required."
            ),
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
    dpi: Annotated[int, typer.Option("--dpi", min=72, max=1200)] = 300,
    timeout: Annotated[
        float,
        typer.Option(
            "--timeout", help="Required OpenRouter request timeout in seconds."
        ),
    ] = 120.0,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Explicit completion-token ceiling used for every candidate.",
        ),
    ] = DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="On restricts requests to ZDR endpoints; off permits the configured route.",
        ),
    ] = True,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge writing generated page benchmark evidence outside the run.",
        ),
    ] = False,
) -> None:
    """Compare exact routes on the fixed nine full pages; select no winner."""

    try:
        request = read_run_request(request_json)
        if not allow_external_output and not _output_is_inside_document_run(
            request_json, request.document_id, output_dir
        ):
            raise ValueError(
                "--output-dir must be inside the request's content-addressed run; "
                "pass --allow-external-output to acknowledge an external destination"
            )
        candidates = _parse_vision_candidates(candidate_specs)
        corrective = request.workflow.vision_corrective
        required_candidates = (
            ()
            if corrective is None
            else tuple(
                item
                for item in (
                    corrective.candidate,
                    corrective.fallback_candidate,
                )
                if item is not None
            )
        )
        report = benchmark_vision_pages(
            _parse_page_vision_images(page_image_specs),
            truth_manifest,
            candidates,
            output_dir,
            document_id=request.document_id,
            vision_upload_scope=request.privacy.vision_upload_scope,
            dpi=dpi,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            timeout=timeout,
            required_candidates=required_candidates,
        )
        report_path = (
            output_dir / f"{dpi}dpi" / report.config_id / PAGE_VISION_REPORT_NAME
        )
        _echo_json(
            {
                "config_id": report.config_id,
                "candidates": len(report.candidates),
                "pages": len(report.page_indexes),
                "successes": sum(item.status == "success" for item in report.attempts),
                "failures": sum(item.status == "failure" for item in report.attempts),
                "cache_hits": report.cache_hits,
                "network_requests": report.network_requests,
                "estimated_network_cost": report.estimated_network_cost,
                "actual_network_cost": report.actual_network_cost,
                "vision_input_mode": "full_page_benchmark",
                "report": str(report_path),
            }
        )
    except TranslationError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "REQUEST_JSON") from error


@app.command("apply-revisions")
def apply_revisions_command(
    translation_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    revision_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    output: Annotated[Path, typer.Option("--output")],
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge writing outside the translation artifact's run.",
        ),
    ] = False,
) -> None:
    """Apply an explicit review artifact without modifying either input."""

    try:
        translation = TranslationArtifact.model_validate_json(
            translation_json.read_text(encoding="utf-8")
        )
        if not allow_external_output and not _output_is_inside_document_run(
            translation_json,
            translation.document_id,
            output,
        ):
            raise ValueError(
                "--output must be inside the translation artifact's "
                "content-addressed run; pass --allow-external-output to "
                "acknowledge an external destination"
            )
        reviewed = apply_translation_revisions(
            translation_json,
            revision_json,
            output,
        )
        _echo_json(
            {
                "regions": len(reviewed.result.results),
                "reviewed": sum(
                    result.review is not None for result in reviewed.result.results
                ),
                "output": str(output),
            }
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "REVISION_JSON") from error


@app.command("render-page-proof")
def render_page_proof_command(
    source_pdf: SourceArgument,
    source_image: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    ocr_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    translation_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Proof PDF path; defaults inside the content-addressed run bundle.",
        ),
    ] = None,
    run_root: RunRootOption = Path("runs"),
    post_clean_ocr_json: Annotated[
        Path | None,
        typer.Option(
            "--post-clean-ocr",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Normalized OCR JSON produced from a raster of the final proof PDF.",
        ),
    ] = None,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge that --output is outside the generated proof bundle.",
        ),
    ] = False,
) -> None:
    """Build a cleaned, vector-typeset, structurally audited one-page proof."""

    try:
        context = create_run(source_pdf, run_root)
        page_index = read_ocr_page(ocr_json).page_index
        bundle = context.run_dir / "proofs" / f"page-{page_index + 1:04d}"
        destination = output or bundle / "proof.pdf"
        destination_resolved = destination.expanduser().resolve()
        bundle_resolved = bundle.expanduser().resolve()
        if not bundle_resolved.is_relative_to(context.run_dir.resolve()):
            raise RuntimeError(
                "generated proof bundle resolves outside its content-addressed run"
            )
        if (
            not destination_resolved.is_relative_to(bundle_resolved)
            and not allow_external_output
        ):
            raise ValueError(
                "external proof output requires --allow-external-output; "
                f"default bundle is {bundle}"
            )
        artifact_path = bundle / "audit.json"
        artifact = render_page_proof(
            context.source_copy,
            source_image,
            ocr_json,
            translation_json,
            destination,
            artifact_json=artifact_path,
            bundle_dir=bundle,
            post_clean_ocr_json=post_clean_ocr_json,
        )
    except ProofAuditError as error:
        _echo_json(
            {
                "audit_status": error.artifact.audit.status,
                "checks": [
                    {
                        "name": check.name,
                        "status": check.status,
                        "blocking": check.blocking,
                        "message": check.message,
                    }
                    for check in error.artifact.audit.checks
                ],
                "output": error.artifact.output_pdf,
                "output_sha256": error.artifact.output_pdf_sha256,
                "artifact": str(error.artifact_path),
            }
        )
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "TRANSLATION_JSON") from error

    _echo_json(
        {
            "page": artifact.page_index + 1,
            "placements": len(artifact.placements),
            "audit_status": artifact.audit.status,
            "checks": [
                {
                    "name": check.name,
                    "status": check.status,
                    "blocking": check.blocking,
                    "message": check.message,
                }
                for check in artifact.audit.checks
            ],
            "output": artifact.output_pdf,
            "output_sha256": artifact.output_pdf_sha256,
            "artifact": str(artifact_path),
            "bundle": str(bundle),
        }
    )


@app.command("render-packet")
def render_packet_command(
    source_pdf: SourceArgument,
    spec_json: Annotated[
        Path,
        typer.Argument(exists=True, file_okay=True, dir_okay=False, readable=True),
    ],
    output_dir: Annotated[
        Path | None,
        typer.Option(
            "--output-dir",
            help="Packet directory; defaults inside the content-addressed run.",
        ),
    ] = None,
    run_root: RunRootOption = Path("runs"),
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge that --output-dir is outside the generated run.",
        ),
    ] = False,
) -> None:
    """Render, assemble, audit, and report one ordered 6-10 page packet."""

    try:
        context = create_run(source_pdf, run_root)
        run_resolved = context.run_dir.resolve()
        default_dir = context.run_dir / "packet"
        if not default_dir.expanduser().resolve().is_relative_to(run_resolved):
            raise RuntimeError(
                "generated packet directory resolves outside its content-addressed run"
            )
        destination = output_dir or default_dir
        if (
            not destination.expanduser().resolve().is_relative_to(run_resolved)
            and not allow_external_output
        ):
            raise ValueError(
                "external packet output requires --allow-external-output; "
                f"default directory is {default_dir}"
            )
        artifact = render_packet(context.source_copy, spec_json, destination)
    except PacketError as error:
        _echo_json(
            {
                "packet_status": error.artifact.status,
                "pages": [
                    {
                        "page": page.page_index + 1,
                        "status": page.status,
                        "output": page.output_pdf,
                        "error": page.error,
                    }
                    for page in error.artifact.pages
                ],
                "checks": [
                    {
                        "name": check.name,
                        "status": check.status,
                        "blocking": check.blocking,
                        "message": check.message,
                    }
                    for check in error.artifact.checks
                ],
                "report": error.artifact.report_html,
                "artifact": str(error.artifact_path),
                "progress_error": (
                    None if error.progress_error is None else str(error.progress_error)
                ),
            }
        )
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "SPEC_JSON") from error

    _echo_json(
        {
            "packet_status": artifact.status,
            "pages": [page.page_index + 1 for page in artifact.pages],
            "checks": [
                {
                    "name": check.name,
                    "status": check.status,
                    "blocking": check.blocking,
                    "message": check.message,
                }
                for check in artifact.checks
            ],
            "packet_pdf": artifact.packet_pdf,
            "packet_pdf_sha256": artifact.packet_pdf_sha256,
            "source_reference_pdf": artifact.source_reference_pdf,
            "report": artifact.report_html,
            "output_dir": str(Path(destination).expanduser().resolve()),
        }
    )


@app.command("serve-run")
def serve_run_command(
    run_dir: RunDirectoryArgument,
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Loopback TCP port."),
    ] = 8000,
) -> None:
    """Serve a read-only local dashboard for one content-addressed run."""

    typer.echo(f"Dashboard: http://{HOST}:{port}/")
    typer.echo(f"Run: {run_dir.expanduser().resolve()}")
    try:
        serve_run(run_dir, port)
    except KeyboardInterrupt:
        typer.echo("Dashboard stopped.")
    except (OSError, ValueError) as error:
        raise _command_error(error, "RUN_DIR") from error


@app.command("serve")
def serve_command(
    run_root: RunRootOption = Path("runs"),
    port: Annotated[
        int,
        typer.Option("--port", min=1, max=65535, help="Loopback TCP port."),
    ] = 8000,
    open_browser: Annotated[
        bool,
        typer.Option(
            "--open/--no-open",
            help="Open the workbench in the default local browser.",
        ),
    ] = True,
) -> None:
    """Serve the local browser workbench for every run under one artifact root."""

    url = app_url(port)
    typer.echo(f"Workbench: {url}")
    typer.echo(f"Run root: {run_root.expanduser().resolve()}")
    try:
        with create_app_server(run_root, port) as server:
            if open_browser:
                webbrowser.open(url, new=2, autoraise=True)
            server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("Workbench stopped.")
    except (OSError, ValueError) as error:
        raise _command_error(error, "--run-root") from error


# --------------------------------------------------------------------------- #
# Whole-book workflow
# --------------------------------------------------------------------------- #

BOOK_DECISION_NAME = "book.decision.json"


def _confined_book_output(
    run_dir: Path,
    default_path: Path,
    output: Path | None,
    *,
    label: str,
    allow_external_output: bool,
) -> Path:
    """Keep one generated book artifact inside its content-addressed run."""

    run_resolved = run_dir.expanduser().resolve()
    if not default_path.expanduser().resolve().is_relative_to(run_resolved):
        raise RuntimeError(
            f"the generated {label} resolves outside its content-addressed run"
        )
    destination = default_path if output is None else output
    if (
        not destination.expanduser().resolve().is_relative_to(run_resolved)
        and not allow_external_output
    ):
        raise ValueError(
            f"an external {label} requires --allow-external-output; the default "
            f"path is {default_path}"
        )
    return destination


def _run_relative_artifact(run_dir: Path, path: Path, *, label: str) -> str:
    """Return one run-relative binding for a persisted run input.

    The run request is a persisted, path-confined artifact, so every input it
    names must live inside the content-addressed run it configures.
    """

    run_resolved = run_dir.expanduser().resolve()
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(run_resolved):
        raise ValueError(
            f"the {label} must live inside the content-addressed run at "
            f"{run_resolved}; the run request binds run-relative paths only"
        )
    return resolved.relative_to(run_resolved).as_posix()


def _book_price_policy(
    model: str,
    *,
    allow_unpriced_model: bool,
    input_price_per_million_tokens: float | None,
    output_price_per_million_tokens: float | None,
) -> ModelPricePolicy | None:
    """Resolve one configured model's price policy.

    A book run configures primary, fallback, and review models. Pinned pricing
    always wins, so explicit prices reach only models that have none without
    overriding a pinned route.
    """

    if model.strip().lower() in PINNED_MODEL_PRICING:
        return _translation_price_policy(
            model=model,
            allow_unpriced_model=allow_unpriced_model,
            input_price_per_million_tokens=None,
            output_price_per_million_tokens=None,
        )
    return _translation_price_policy(
        model=model,
        allow_unpriced_model=allow_unpriced_model,
        input_price_per_million_tokens=input_price_per_million_tokens,
        output_price_per_million_tokens=output_price_per_million_tokens,
    )


@app.command("init-book-decision")
def init_book_decision_command(
    source_pdf: SourceArgument,
    reviewer: Annotated[
        str,
        typer.Option("--reviewer", help="Person accountable for this configuration."),
    ],
    run_root: RunRootOption = Path("runs"),
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Decision path; defaults inside the content-addressed run.",
        ),
    ] = None,
    allow_external_output: Annotated[
        bool,
        typer.Option(
            "--allow-external-output",
            help="Acknowledge that --output is outside the generated run.",
        ),
    ] = False,
) -> None:
    """Declare exact whole-book page coverage with no correction of any kind.

    The written decision is configuration, not review: it carries no layout
    revision and no residue waiver, so it accepts and waives nothing.
    """

    try:
        context, preflight, _ = _prepare(source_pdf, PipelineConfig(run_root=run_root))
        default_path = context.run_dir / BOOK_ROOT_DIR / BOOK_DECISION_NAME
        destination = _confined_book_output(
            context.run_dir,
            default_path,
            output,
            label="book decision",
            allow_external_output=allow_external_output,
        )
        decision = baseline_book_decision(
            document_id=context.document_id,
            page_count=preflight.page_count,
            reviewer=reviewer,
        )
        atomic_write_json(destination, decision)
        decision_path = destination.expanduser().resolve(strict=True)
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        raise _command_error(error, "SOURCE_PDF") from error

    _echo_json(
        {
            "document_id": decision.document_id,
            "reviewer": decision.reviewer,
            "reviewed_at": decision.reviewed_at.isoformat(),
            "page_count": preflight.page_count,
            "pages": [index + 1 for index in decision.page_indexes],
            "layout_revisions": len(decision.layout_revisions),
            "residue_waivers": len(decision.residue_waivers),
            "notes": decision.notes,
            "decision": str(decision_path),
            "decision_sha256": sha256_file(decision_path),
            "run_directory": str(context.run_dir),
        }
    )


@app.command("run-book")
def run_book_command(
    source_pdf: SourceArgument,
    decision_json: Annotated[
        Path,
        typer.Option(
            "--decision",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Book decision covering every source page.",
        ),
    ],
    run_root: RunRootOption = Path("runs"),
    glossary_json: Annotated[
        Path | None,
        typer.Option(
            "--glossary",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Accepted glossary; defaults to the run's glossary/accepted.json.",
        ),
    ] = None,
    pages: Annotated[
        str | None,
        typer.Option(
            "--pages",
            help="1-based subset to execute; a subset is never finalized.",
        ),
    ] = None,
    reference_pages: Annotated[
        str | None,
        typer.Option(
            "--reference-pages",
            help="1-based reviewed terminology pages; defaults to the reviewed set.",
        ),
    ] = None,
    dpi: Annotated[
        int, typer.Option("--dpi", min=72, max=600, help="Raster resolution.")
    ] = 300,
    ocr_device: Annotated[
        str, typer.Option("--ocr-device", help="Torch device for local OCR.")
    ] = "cpu",
    ocr_lite: Annotated[
        bool,
        typer.Option(
            "--ocr-lite/--no-ocr-lite",
            help="Pinned CPU recognizer profile; enabled by default.",
        ),
    ] = True,
    model: Annotated[
        str,
        typer.Option("--model", help="OpenRouter text model used for translation."),
    ] = DEFAULT_OPENROUTER_MODEL,
    prompt_version: Annotated[
        str, typer.Option("--prompt-version", help="Translation prompt version.")
    ] = DEFAULT_PROMPT_VERSION,
    review_model: Annotated[
        str, typer.Option("--review-model", help="OpenRouter model used for review.")
    ] = DEFAULT_OPENROUTER_MODEL,
    review_prompt_version: Annotated[
        str, typer.Option("--review-prompt-version", help="Review prompt version.")
    ] = DEFAULT_REVIEW_PROMPT_VERSION,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="On restricts requests to ZDR endpoints; --no-zdr allows regular routing.",
        ),
    ] = True,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Maximum completion tokens allowed for each model request.",
        ),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    max_api_concurrency: Annotated[
        int,
        typer.Option(
            "--max-api-concurrency",
            min=1,
            max=MAX_API_CONCURRENCY,
            help="Maximum simultaneous model requests; defaults to one.",
        ),
    ] = DEFAULT_MAX_API_CONCURRENCY,
    max_page_workers: Annotated[
        int,
        typer.Option(
            "--max-page-workers",
            min=1,
            max=MAX_STAGE_WORKERS,
            help="Maximum simultaneous page workers per stage; defaults to one.",
        ),
    ] = 1,
    max_attempts: Annotated[
        int,
        typer.Option(
            "--max-attempts",
            min=1,
            max=MAX_STAGE_ATTEMPTS,
            help="Bounded attempts per page-stage; defaults to three.",
        ),
    ] = 3,
    allow_unpriced_model: Annotated[
        bool,
        typer.Option(
            "--allow-unpriced-model",
            help="Acknowledge a model without pinned pricing; prices are required.",
        ),
    ] = False,
    input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--input-price-per-million-tokens",
            help="Input price for every configured model without pinned pricing.",
        ),
    ] = None,
    output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--output-price-per-million-tokens",
            help="Output price for every configured model without pinned pricing.",
        ),
    ] = None,
    fallback_model: Annotated[
        str | None,
        typer.Option(
            "--fallback-model",
            help="Corrective translation model for malformed or truncated responses.",
        ),
    ] = DEFAULT_CORRECTIVE_FALLBACK_MODEL,
    fallback_input_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-input-price-per-million-tokens",
            help="Input price for an unpriced corrective fallback model.",
        ),
    ] = None,
    fallback_output_price_per_million_tokens: Annotated[
        float | None,
        typer.Option(
            "--fallback-output-price-per-million-tokens",
            help="Output price for an unpriced corrective fallback model.",
        ),
    ] = None,
    vision_corrective_config_json: Annotated[
        Path | None,
        typer.Option(
            "--vision-corrective-config",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Strict JSON route config enabling bounded crop-vision correction.",
        ),
    ] = None,
    include_informational: Annotated[
        bool,
        typer.Option(
            "--include-informational",
            help="Keep informational audit-trail items in the derived review queue.",
        ),
    ] = False,
) -> None:
    """Resume one whole book: every stage, then the review queue, then the book.

    This builds the same strict run request the local web app persists and hands
    it to the one shared execution service, so both entry points produce exactly
    the same stage identities, artifacts, and provenance. Finalization runs only
    when the canonical stage report settles every source page. The derived
    review queue remains diagnostic, and a --pages subset is a resumable slice
    that is never finalized.
    """

    try:
        context, preflight, _ = _prepare(
            source_pdf, PipelineConfig(run_root=run_root, dpi=dpi)
        )
        page_count = preflight.page_count
        references = (
            REFERENCE_PAGES
            if reference_pages is None
            else tuple(parse_page_selection(reference_pages, page_count))
        )
        vision_corrective = (
            None
            if vision_corrective_config_json is None
            else VisionCorrectiveConfig.model_validate_json(
                vision_corrective_config_json.read_text(encoding="utf-8")
            )
        )
        book_config = BookWorkflowConfig(
            dpi=dpi,
            ocr_device=ocr_device,
            ocr_lite=ocr_lite,
            translation_model=model,
            translation_prompt_version=prompt_version,
            translation_price_policy=_book_price_policy(
                model,
                allow_unpriced_model=allow_unpriced_model,
                input_price_per_million_tokens=input_price_per_million_tokens,
                output_price_per_million_tokens=output_price_per_million_tokens,
            ),
            fallback_model=fallback_model,
            fallback_price_policy=_fallback_price_policy(
                fallback_model=fallback_model,
                allow_unpriced_model=allow_unpriced_model,
                input_price_per_million_tokens=(
                    fallback_input_price_per_million_tokens
                ),
                output_price_per_million_tokens=(
                    fallback_output_price_per_million_tokens
                ),
            ),
            review_model=review_model,
            review_prompt_version=review_prompt_version,
            review_price_policy=_book_price_policy(
                review_model,
                allow_unpriced_model=allow_unpriced_model,
                input_price_per_million_tokens=input_price_per_million_tokens,
                output_price_per_million_tokens=output_price_per_million_tokens,
            ),
            vision_corrective=vision_corrective,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            allow_unpriced_model=allow_unpriced_model,
            reference_pages=references,
            max_api_concurrency=max_api_concurrency,
            max_page_workers=max_page_workers,
            max_attempts=max_attempts,
        )
        # The run-book command can authorize only the existing bounded crop path.
        # Full-page uploads remain exclusive to benchmark-vision-pages.
        request = default_run_request(
            document_id=context.document_id,
            page_count=page_count,
            requested_pages=(
                None
                if pages is None
                else tuple(parse_page_selection(pages, page_count))
            ),
            workflow=book_config,
            privacy=PrivacySettings(
                vision_upload_scope=(
                    "crops" if vision_corrective is not None else "none"
                ),
            ),
            include_informational_queue_items=include_informational,
            decision_relative_path=_run_relative_artifact(
                context.run_dir, decision_json, label="book decision"
            ),
            glossary_relative_path=(
                DEFAULT_GLOSSARY_RELATIVE_PATH
                if glossary_json is None
                else _run_relative_artifact(
                    context.run_dir, glossary_json, label="accepted glossary"
                )
            ),
        )
        summary = execute_book_run(context.run_dir, request)
    except (
        BookServiceError,
        BookWorkflowError,
        FullBookError,
        ReviewQueueError,
        RunMutationLockError,
        RunRequestError,
        TranslationError,
    ) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, PDFError, SourceChangedError, RuntimeError) as error:
        raise _command_error(error, "SOURCE_PDF") from error

    _echo_json(summary)
    blockers = summary["blockers"]
    if blockers:
        typer.echo(f"Error: {'; '.join(blockers)}", err=True)
        raise typer.Exit(code=1)


@app.command("approve-run")
def approve_run_command(
    run_dir: RunDirectoryArgument,
    reviewer: Annotated[
        str,
        typer.Option("--reviewer", help="Person making the final acceptance decision."),
    ],
    comment: Annotated[
        str,
        typer.Option("--comment", help="Nonempty final review comment."),
    ],
    delivery_destination: Annotated[
        Path | None,
        typer.Option(
            "--delivery-destination",
            help="Optional delivery destination to record; this command copies nothing.",
        ),
    ] = None,
    acknowledge_external_destination: Annotated[
        bool,
        typer.Option(
            "--acknowledge-external-destination",
            help="Acknowledge a recorded destination outside the run directory.",
        ),
    ] = False,
) -> None:
    """Accept only the exact current strict passing finalization."""

    try:
        transaction = approve_run(
            run_dir,
            reviewer=reviewer,
            comment=comment,
            delivery_destination=delivery_destination,
            acknowledge_external_destination=acknowledge_external_destination,
        )
    except AcceptanceRefused as error:
        _echo_json(
            {
                "status": "refused",
                "code": error.code.value,
                "detail": error.detail,
            }
        )
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        _echo_json(
            {
                "status": "refused",
                "code": "acceptance_service_error",
                "detail": str(error),
            }
        )
        raise typer.Exit(code=1) from error

    _echo_json(acceptance_summary(run_dir, transaction))


@app.command("review-book")
def review_book_command(
    run_dir: RunDirectoryArgument,
    include_informational: Annotated[
        bool,
        typer.Option(
            "--include-informational",
            help="Keep informational audit-trail items in the derived queue.",
        ),
    ] = False,
    primary_ocr_backend: Annotated[
        str,
        typer.Option(
            "--primary-ocr-backend", help="Backend whose regions are canonical."
        ),
    ] = DEFAULT_PRIMARY_OCR_BACKEND,
    secondary_ocr_backend: Annotated[
        str,
        typer.Option(
            "--secondary-ocr-backend", help="Backend used only to corroborate."
        ),
    ] = DEFAULT_SECONDARY_OCR_BACKEND,
) -> None:
    """Rebuild and print one run's deterministic, prioritized review queue."""

    try:
        root = run_dir.expanduser().resolve(strict=True)
        queue = build_review_queue(
            root,
            include_informational=include_informational,
            primary_ocr_backend=primary_ocr_backend,
            secondary_ocr_backend=secondary_ocr_backend,
        )
        queue_path = review_queue_path(root)
        write_review_queue(queue_path, queue)
    except ReviewQueueError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    except (OSError, ValueError, RuntimeError) as error:
        raise _command_error(error, "RUN_DIR") from error

    summary = review_queue_summary(queue, queue_path)
    summary["document_id"] = queue.document_id
    summary["generated_at"] = queue.generated_at.isoformat()
    summary["run_directory"] = str(root)
    _echo_json(summary)


@app.command("build-review-draft")
def build_review_draft_command(
    run_dir: RunDirectoryArgument,
    render_manifest: Annotated[
        Path | None,
        typer.Option(
            "--render-manifest",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Source-render manifest; defaults to render-300dpi.json in the run.",
        ),
    ] = None,
) -> None:
    """Build an explicit REVIEW DRAFT / NOT ACCEPTED PDF for human review."""

    try:
        root = run_dir.expanduser().resolve(strict=True)
        artifact = build_review_draft(
            root / "source.pdf",
            root,
            render_manifest_json=render_manifest,
        )
    except (OSError, ValueError, ReviewDraftError, RuntimeError) as error:
        raise _command_error(error, "RUN_DIR") from error

    _echo_json(
        {
            "accepted": artifact.accepted,
            "artifact_label": artifact.artifact_label,
            "document_id": artifact.document_id,
            "page_count": artifact.page_count,
            "translated_proof_pages": [
                page.page_index + 1
                for page in artifact.pages
                if page.disposition == "translated_proof"
            ],
            "source_review_blocked_pages": [
                {
                    "page": page.page_index + 1,
                    "region_ids": list(page.blocked_region_ids),
                    "categories": list(page.blocked_categories),
                }
                for page in artifact.pages
                if page.disposition == "source_review_blocked"
            ],
            "review_draft_pdf": artifact.review_draft_pdf,
            "review_draft_pdf_sha256": artifact.review_draft_pdf_sha256,
        }
    )


if __name__ == "__main__":
    app()
