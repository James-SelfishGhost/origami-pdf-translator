"""Command-line entry points for local PDF inspection and rendering."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated, Any, Literal

import typer

from .config import PipelineConfig
from .dashboard import HOST, serve_run
from .manifest import DocumentManifest, RenderManifest, atomic_write_json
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
    preflight_pdf,
    render_pdf_pages,
)
from .rendering import (
    PacketError,
    ProofAuditError,
    render_packet,
    render_page_proof,
)
from .run import RunContext, SourceChangedError, create_run
from .translation import (
    DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    DEFAULT_MAX_ESTIMATED_RUN_DOLLARS,
    DEFAULT_MAX_OUTPUT_TOKENS,
    DEFAULT_OPENROUTER_MODEL,
    DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    PINNED_MODEL_PRICING,
    TRANSLATION_PACKET_MANIFEST_NAME,
    VISION_BENCHMARK_REPORT_NAME,
    ModelPricePolicy,
    TranslationArtifact,
    TranslationError,
    VisionCandidate,
    apply_translation_revisions,
    benchmark_vision_crops,
    read_glossary,
    translate_ocr_packet,
    translate_ocr_page,
)

app = typer.Typer(
    name="origami-pdf",
    help="Inspect and render immutable source PDFs.",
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
    context = create_run(source, config.run_root)
    preflight = preflight_pdf(context.source_copy)
    manifest = DocumentManifest(
        document_id=context.document_id,
        source_label=context.source_path.name,
        source_sha256=context.source_sha256,
        page_count=preflight.page_count,
        pages=preflight.pages,
    )
    atomic_write_json(context.run_dir / "manifest.json", manifest)
    return context, preflight, manifest


def _echo_json(payload: dict[str, Any]) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _command_error(error: Exception, parameter: str) -> typer.BadParameter:
    return typer.BadParameter(str(error), param_hint=parameter)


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
            help="Require ZDR by default; --no-zdr explicitly allows retained routing.",
        ),
    ] = True,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Maximum completion tokens included in the pre-request budget.",
        ),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    max_estimated_request_dollars: Annotated[
        float,
        typer.Option(
            "--max-estimated-request-dollars",
            help="Reject requests whose conservative estimate exceeds this ceiling.",
        ),
    ] = DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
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
        artifact, cache_hit = translate_ocr_page(
            ocr_json,
            output_path=output,
            model=model,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            max_estimated_request_dollars=max_estimated_request_dollars,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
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
    glossary_json: Annotated[
        Path,
        typer.Option(
            "--glossary",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
        ),
    ],
    output_dir: Annotated[Path, typer.Option("--output-dir")],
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
            help="Require ZDR by default; --no-zdr explicitly allows retained routing.",
        ),
    ] = True,
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Maximum completion tokens included in every request estimate.",
        ),
    ] = DEFAULT_MAX_OUTPUT_TOKENS,
    max_estimated_request_dollars: Annotated[
        float,
        typer.Option(
            "--max-estimated-request-dollars",
            help="Reject any request whose conservative estimate exceeds this ceiling.",
        ),
    ] = DEFAULT_MAX_ESTIMATED_REQUEST_DOLLARS,
    max_estimated_run_dollars: Annotated[
        float,
        typer.Option(
            "--max-estimated-run-dollars",
            help="Reject all cache misses before dispatch when their estimate exceeds this total.",
        ),
    ] = DEFAULT_MAX_ESTIMATED_RUN_DOLLARS,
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
        manifest = translate_ocr_packet(
            ocr_jsons,
            output_dir=output_dir,
            glossary=read_glossary(glossary_json),
            model=model,
            zdr=zdr,
            max_output_tokens=max_output_tokens,
            max_estimated_request_dollars=max_estimated_request_dollars,
            max_estimated_run_dollars=max_estimated_run_dollars,
            allow_unpriced_model=allow_unpriced_model,
            price_policy=price_policy,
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
                "OUTPUT_TOKEN_PARAMETER must be 'max_tokens' or "
                "'max_completion_tokens'"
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
        typer.Option("--region", help="Explicit OCR region ID; repeat for each crop pair."),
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
    max_estimated_request_dollars: Annotated[
        float,
        typer.Option(
            "--max-estimated-request-dollars",
            help="Required per-request estimated and actual dollar ceiling.",
        ),
    ],
    max_estimated_run_dollars: Annotated[
        float,
        typer.Option(
            "--max-estimated-run-dollars",
            help="Required preflight and actual run dollar ceiling.",
        ),
    ],
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Required OpenRouter request timeout in seconds."),
    ],
    max_output_tokens: Annotated[
        int,
        typer.Option(
            "--max-output-tokens",
            help="Explicit completion-token ceiling used for routing and budgeting.",
        ),
    ] = DEFAULT_VISION_MAX_OUTPUT_TOKENS,
    zdr: Annotated[
        bool,
        typer.Option(
            "--zdr/--no-zdr",
            help="Default ZDR; --no-zdr acknowledges retained routing.",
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
            max_estimated_request_dollars=max_estimated_request_dollars,
            max_estimated_run_dollars=max_estimated_run_dollars,
            timeout=timeout,
        )
        _echo_json(
            {
                "attempts": len(report.attempts),
                "successes": sum(item.status == "success" for item in report.attempts),
                "failures": sum(item.status == "failure" for item in report.attempts),
                "cache_hits": report.cache_hits,
                "network_requests": report.network_requests,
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
                    None
                    if error.progress_error is None
                    else str(error.progress_error)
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


if __name__ == "__main__":
    app()
