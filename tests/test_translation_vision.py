from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.ocr import BackendMetadata, OCRPage, OCRRegion, write_ocr_page
from origami_pdf.translation import (
    VISION_BENCHMARK_REPORT_NAME,
    VISION_PROMPT_VERSION,
    OpenRouterVisionReviewer,
    TranslationConfigurationError,
    VisionCandidate,
    VisionFinding,
    VisionReviewError,
    benchmark_vision_crops,
    create_vision_crop_manifest,
    read_vision_benchmark_report,
    vision_request_sha256,
)

API_KEY = "vision-test-secret"
DOCUMENT_ID = hashlib.sha256(b"source-pdf").hexdigest()
BACKEND = BackendMetadata(name="fixture", version="1", device="cpu")
RUNNER = CliRunner()


def candidate(
    *,
    model: str = "google/gemini-3.1-flash-lite",
    provider: str = "google-vertex",
    input_price: float = 0.25,
) -> VisionCandidate:
    return VisionCandidate(
        model=model,
        provider=provider,
        endpoint_tag=f"{provider}:vision",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=input_price,
        output_usd_per_million_tokens=1.5,
        internal_reasoning_usd_per_million_tokens=1.5,
        image_token_model="gemini3_fixed",
    )


def fixture_page(
    tmp_path: Path, *, polygon: tuple[tuple[float, float], ...] | None = None
) -> tuple[Path, Path]:
    image_path = tmp_path / "p0001.png"
    image = Image.new("RGB", (400, 400), "white")
    for x in range(160, 201):
        for y in range(200, 221):
            image.putpixel((x, y), (x % 255, y % 255, (x + y) % 255))
    image.save(image_path, format="PNG")
    image_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    region = OCRRegion(
        region_id="p001-r0001",
        page_index=0,
        polygon=polygon or ((0.4, 0.5), (0.5, 0.5), (0.5, 0.55), (0.4, 0.55)),
        text="点線で谷折り",
        confidence=0.4,
        orientation="horizontal",
        reading_order=0,
        kind="text",
        backend=BACKEND,
    )
    page = OCRPage(
        document_id=DOCUMENT_ID,
        source_image_sha256=image_hash,
        page_index=0,
        width_px=400,
        height_px=400,
        regions=(region,),
        backend=BACKEND,
    )
    ocr_path = tmp_path / "p0001.ocr.json"
    write_ocr_page(ocr_path, page)
    return ocr_path, image_path


def finding(*, region_id: str = "p001-r0001") -> dict[str, object]:
    return {
        "region_id": region_id,
        "observed_source": "点線で谷折り",
        "is_textual": True,
        "english_instruction": "Valley-fold along the dotted line.",
        "uncertainty": "low",
        "evidence_description": "Japanese text is visible in both crops.",
        "candidate_interpretations": None,
    }


def response(
    *, model: str, provider: str, content: object | None = None
) -> dict[str, Any]:
    return {
        "id": "gen-vision-1",
        "model": model,
        "provider": provider,
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(content or finding(), ensure_ascii=False),
                },
            }
        ],
        "usage": {
            "prompt_tokens": 2400,
            "completion_tokens": 80,
            "total_tokens": 2480,
            "cost": 0.001,
            "completion_tokens_details": {"reasoning_tokens": 10},
            "prompt_tokens_details": {"cached_tokens": 0},
            "cost_details": {"upstream_inference_cost": 0.0009},
        },
        "cost": 0.0011,
    }


def test_candidate_image_token_accounting_uses_route_formula_not_base64_bytes() -> None:
    gemini = candidate()
    qwen = VisionCandidate(
        model="qwen/qwen3-vl-30b-a3b-instruct",
        provider="alibaba",
        endpoint_tag="alibaba:vision",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=0.13,
        output_usd_per_million_tokens=0.52,
        internal_reasoning_usd_per_million_tokens=0.0,
        image_token_model="qwen_32px_grid",
    )
    luna = VisionCandidate(
        model="openai/gpt-5.6-luna",
        provider="openai",
        endpoint_tag="openai:gpt-5.6-luna",
        pricing_snapshot_utc="2026-08-16T04:50:19Z",
        input_usd_per_million_tokens=0.10,
        output_usd_per_million_tokens=0.60,
        internal_reasoning_usd_per_million_tokens=0.60,
        image_token_model="openai56_32px_grid",
    )
    assert gemini.predicted_image_tokens(10, 10) == 1120
    assert gemini.predicted_image_tokens(1600, 1200) == 1120
    assert qwen.predicted_image_tokens(768, 768) == 576
    assert qwen.predicted_image_tokens(10, 10) == 4
    assert luna.predicted_image_tokens(768, 768) == 576
    assert luna.predicted_image_tokens(10, 10) == 1
    assert "GPT-5.6 vision tokens" in luna.image_token_accounting_note()


def test_output_token_parameter_changes_payload_and_cache_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "completion-token-policy"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )
    route = VisionCandidate(
        model="openai/gpt-5.6-luna",
        provider="azure",
        endpoint_tag="azure:gpt-5.6-luna",
        pricing_snapshot_utc="2026-08-16T04:50:19Z",
        input_usd_per_million_tokens=0.20,
        output_usd_per_million_tokens=1.20,
        internal_reasoning_usd_per_million_tokens=1.20,
        image_token_model="openai56_32px_grid",
        output_token_parameter="max_completion_tokens",
    )
    reviewer = OpenRouterVisionReviewer(
        candidate=route,
        zdr=False,
        max_tokens=321,
        timeout=5,
        client=httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(500))
        ),
    )
    region = manifest.regions[0]
    completion_key, payload, _, _, _ = reviewer.prepare(manifest, region, output)
    request_payload = json.loads(payload)
    assert request_payload["max_completion_tokens"] == 321
    assert "max_tokens" not in request_payload

    default_route = route.model_copy(update={"output_token_parameter": "max_tokens"})
    default_key = vision_request_sha256(
        manifest,
        region,
        default_route,
        zdr=False,
        max_tokens=321,
        prompt_version=VISION_PROMPT_VERSION,
    )
    assert completion_key != default_key


def test_crop_geometry_hashes_and_source_identity_are_exact(tmp_path: Path) -> None:
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "vision"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )

    record = manifest.regions[0]
    assert record.tight.pixel_box == (160, 200, 200, 220)
    assert record.context.pixel_box == (110, 120, 250, 250)
    assert record.tight.scale_factor == 4
    assert record.context.scale_factor == 3
    for crop in (record.tight, record.context):
        payload = (output / crop.relative_path).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == crop.png_sha256
        assert crop.area_ratio < 0.70
        with Image.open(output / crop.relative_path) as opened:
            assert opened.size == (crop.output_width_px, crop.output_height_px)
    assert (
        manifest.source_image_sha256 == hashlib.sha256(image.read_bytes()).hexdigest()
    )
    assert manifest.source_ocr_sha256 == hashlib.sha256(ocr.read_bytes()).hexdigest()


def test_crop_generation_rejects_whole_page_or_oversized_regions(
    tmp_path: Path,
) -> None:
    polygon = ((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95))
    ocr, image = fixture_page(tmp_path, polygon=polygon)
    with pytest.raises(ValueError, match="privacy size guard|whole-page"):
        create_vision_crop_manifest(
            ocr, image, ["p001-r0001"], tmp_path / "vision", page_index=0
        )


def test_finding_schema_enforces_text_translation_contract() -> None:
    with pytest.raises(ValidationError, match="English is required"):
        VisionFinding(
            **{
                **finding(),
                "english_instruction": None,
                "candidate_interpretations": None,
            }
        )
    with pytest.raises(ValidationError, match="English is required"):
        VisionFinding(
            **{
                **finding(),
                "is_textual": False,
                "english_instruction": "Not allowed",
                "candidate_interpretations": None,
            }
        )
    with pytest.raises(ValidationError, match="candidate_interpretations"):
        VisionFinding.model_validate(
            {
                key: value
                for key, value in finding().items()
                if key != "candidate_interpretations"
            }
        )


def test_transport_sends_only_two_crops_and_records_full_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "vision"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        captured["metadata"] = request.headers["X-OpenRouter-Metadata"]
        return httpx.Response(
            200,
            json=response(
                model="google/gemini-3.1-flash-lite",
                provider="Google Vertex",
            ),
        )

    clock = iter((10.0, 10.25))
    reviewer = OpenRouterVisionReviewer(
        candidate=candidate(),
        zdr=True,
        max_tokens=512,
        timeout=5,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        monotonic=lambda: next(clock),
    )
    region = manifest.regions[0]
    key, payload, estimate, text_tokens, image_tokens = reviewer.prepare(
        manifest, region, output
    )
    success = reviewer.review_prepared(
        manifest=manifest,
        region=region,
        payload_bytes=payload,
        estimate=estimate,
        text_tokens=text_tokens,
        image_tokens=image_tokens,
    )

    request_payload = captured["payload"]
    assert isinstance(request_payload, dict)
    parts = request_payload["messages"][1]["content"]
    assert [part["type"] for part in parts] == ["text", "image_url", "image_url"]
    assert all(
        part["image_url"]["url"].startswith("data:image/png;base64,")
        for part in parts[1:]
    )
    assert request_payload["provider"] == {
        "only": ["google-vertex"],
        "allow_fallbacks": False,
        "zdr": True,
        "require_parameters": True,
        "max_price": {"prompt": 0.25, "completion": 1.5},
    }
    assert captured["metadata"] == "enabled"
    assert request_payload["response_format"]["json_schema"]["strict"] is True
    system_prompt = request_payload["messages"][0]["content"]
    assert "pure diagram marker" in system_prompt
    assert "is_textual=false" in system_prompt
    assert "mixing a marker with instructional words" in system_prompt
    assert success.provenance.requested_model == candidate().model
    assert success.provenance.resolved_model == candidate().model
    assert success.provenance.provider == "Google Vertex"
    assert success.provenance.zdr is True
    assert success.provenance.actual_cost == 0.0011
    assert success.provenance.predicted_cost == estimate
    assert success.provenance.predicted_vs_actual_cost == pytest.approx(
        0.0011 - estimate
    )
    assert success.provenance.predicted_text_tokens == text_tokens
    assert success.provenance.predicted_image_tokens == image_tokens == 2240
    assert success.provenance.usage.reasoning_tokens == 10
    assert success.provenance.usage.upstream_inference_cost == 0.0009
    assert success.provenance.latency_seconds == 0.25
    assert success.provenance.prompt_version == VISION_PROMPT_VERSION
    assert success.provenance.source_ocr_sha256 == manifest.source_ocr_sha256
    assert success.provenance.source_image_sha256 == manifest.source_image_sha256
    assert (
        success.provenance.source_text_sha256
        == hashlib.sha256(region.source_text.encode()).hexdigest()
    )
    assert success.provenance.tight_crop_sha256 == region.tight.png_sha256
    assert success.provenance.context_crop_sha256 == region.context.png_sha256
    assert success.provenance.validation_outcome == "strict-schema-valid"
    assert key == vision_request_sha256(
        manifest,
        region,
        candidate(),
        zdr=True,
        max_tokens=512,
        prompt_version=VISION_PROMPT_VERSION,
    )


def test_transport_rejects_genuinely_different_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "provider-mismatch"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=response(model=candidate().model, provider="Different Provider"),
        )

    reviewer = OpenRouterVisionReviewer(
        candidate=candidate(),
        zdr=True,
        max_tokens=256,
        timeout=5,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    region = manifest.regions[0]
    _, payload, estimate, text_tokens, image_tokens = reviewer.prepare(
        manifest, region, output
    )
    with pytest.raises(VisionReviewError, match="differs") as raised:
        reviewer.review_prepared(
            manifest=manifest,
            region=region,
            payload_bytes=payload,
            estimate=estimate,
            text_tokens=text_tokens,
            image_tokens=image_tokens,
        )
    assert raised.value.provenance.provider == "Different Provider"
    assert raised.value.provenance.validation_outcome == "provider-mismatch"


def test_endpoint_tag_suffix_matches_returned_provider_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    route = VisionCandidate(
        model="qwen/qwen3-vl-30b-a3b-instruct",
        provider="novita/bf16",
        endpoint_tag="novita/bf16",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=0.20,
        output_usd_per_million_tokens=0.70,
        internal_reasoning_usd_per_million_tokens=0.0,
        image_token_model="qwen_32px_grid",
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=response(model=route.model, provider="Novita"),
        )

    report = benchmark_vision_crops(
        ocr,
        image,
        ["p001-r0001"],
        [route],
        tmp_path / "provider-suffix",
        page_index=0,
        zdr=False,
        max_output_tokens=256,
        timeout=5,
        client_factory=lambda _: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    success = report.attempts[0].success
    assert success is not None
    assert success.provenance.provider == "Novita"


def test_gemini_25_report_labels_conservative_image_token_assumption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    route = VisionCandidate(
        model="google/gemini-2.5-flash",
        provider="google-ai-studio",
        endpoint_tag="google-ai-studio:gemini-2.5-flash",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=0.30,
        output_usd_per_million_tokens=2.50,
        internal_reasoning_usd_per_million_tokens=2.50,
        image_token_model="gemini3_fixed",
    )

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=response(model=route.model, provider="Google AI Studio"),
        )

    report = benchmark_vision_crops(
        ocr,
        image,
        ["p001-r0001"],
        [route],
        tmp_path / "gemini-25-accounting",
        page_index=0,
        zdr=False,
        max_output_tokens=256,
        timeout=5,
        client_factory=lambda _: httpx.Client(transport=httpx.MockTransport(handler)),
    )
    note = report.image_token_accounting_notes[route.model]
    assert "Conservative 1120" in note
    assert "unverified upper bound" in note


def test_malformed_structured_output_has_no_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "vision"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )

    def handler(_: httpx.Request) -> httpx.Response:
        body = response(model=candidate().model, provider=candidate().provider)
        body["choices"][0]["message"]["content"] = "prefix {not-json} suffix"
        return httpx.Response(200, json=body)

    reviewer = OpenRouterVisionReviewer(
        candidate=candidate(),
        zdr=True,
        max_tokens=256,
        timeout=5,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    region = manifest.regions[0]
    _, payload, estimate, text_tokens, image_tokens = reviewer.prepare(
        manifest, region, output
    )
    with pytest.raises(VisionReviewError, match="malformed"):
        reviewer.review_prepared(
            manifest=manifest,
            region=region,
            payload_bytes=payload,
            estimate=estimate,
            text_tokens=text_tokens,
            image_tokens=image_tokens,
        )


def test_billed_schema_invalid_response_preserves_safe_evidence_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    invalid_finding = {
        **finding(),
        "is_textual": True,
        "english_instruction": None,
    }

    qwen = VisionCandidate(
        model="qwen/qwen3-vl-30b-a3b-instruct",
        provider="novita",
        endpoint_tag="novita:qwen3-vl",
        pricing_snapshot_utc="2026-08-16T03:35:52Z",
        input_usd_per_million_tokens=0.20,
        output_usd_per_million_tokens=0.70,
        internal_reasoning_usd_per_million_tokens=0.0,
        image_token_model="qwen_32px_grid",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requested_model = json.loads(request.content)["model"]
        body = response(
            model=requested_model,
            provider=(
                "Google Vertex" if requested_model == candidate().model else "Novita"
            ),
            content=invalid_finding,
        )
        body["cost"] = 0.02
        body["usage"]["cost"] = 0.02
        return httpx.Response(200, json=body)

    clock = iter((20.0, 20.4, 21.0, 21.4))
    report = benchmark_vision_crops(
        ocr,
        image,
        ["p001-r0001"],
        [candidate(), qwen],
        tmp_path / "billed-invalid",
        page_index=0,
        zdr=True,
        max_output_tokens=512,
        timeout=5,
        client_factory=lambda _: httpx.Client(transport=httpx.MockTransport(handler)),
        monotonic=lambda: next(clock),
    )

    assert report.actual_network_cost == pytest.approx(0.04)
    assert report.network_requests == 2
    assert report.estimated_network_cost > 0.0
    attempt = report.attempts[0]
    assert attempt.status == "failure"
    failure_record = attempt.failure
    assert failure_record is not None
    assert failure_record.error_type == "schema"
    assert failure_record.observed_actual_cost == 0.02
    assert failure_record.latency_seconds == pytest.approx(0.4)
    provenance = failure_record.provenance
    assert provenance is not None
    assert provenance.requested_model == candidate().model
    assert provenance.resolved_model == candidate().model
    assert provenance.provider == "Google Vertex"
    assert provenance.actual_cost == 0.02
    assert provenance.usage is not None
    assert provenance.validation_outcome == "structured-schema-invalid"
    assert failure_record.structured_output_text is not None
    assert json.loads(failure_record.structured_output_text) == invalid_finding
    assert failure_record.parsed_candidate_fields == invalid_finding
    billed_second = report.attempts[1].failure
    assert report.attempts[1].status == "failure"
    assert billed_second is not None
    assert billed_second.error_type == "schema"
    assert billed_second.observed_actual_cost == 0.02


def test_cache_identity_covers_route_prices_privacy_prompt_text_and_crops(
    tmp_path: Path,
) -> None:
    ocr, image = fixture_page(tmp_path)
    output = tmp_path / "vision"
    manifest = create_vision_crop_manifest(
        ocr, image, ["p001-r0001"], output, page_index=0
    )
    region = manifest.regions[0]
    default_route = candidate()

    def key(
        *,
        route: VisionCandidate | None = None,
        zdr: bool = True,
        prompt: str = VISION_PROMPT_VERSION,
        item: object = region,
    ) -> str:
        selected_route = route if route is not None else default_route
        return vision_request_sha256(
            manifest,
            item,
            selected_route,
            zdr=zdr,
            max_tokens=512,
            prompt_version=prompt,
        )

    baseline = key()
    assert key(route=candidate(provider="google-ai-studio")) != baseline
    assert key(route=candidate(input_price=0.26)) != baseline
    assert key(zdr=False) != baseline
    assert key(prompt="changed") != baseline
    assert key(item=region.model_copy(update={"source_text": "changed"})) != baseline
    changed_tight = region.tight.model_copy(update={"png_sha256": "f" * 64})
    assert key(item=region.model_copy(update={"tight": changed_tight})) != baseline


def test_expensive_route_still_dispatches_and_partial_failures_are_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    expensive = candidate(input_price=1_000_000.0)

    def priced(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=response(model=expensive.model, provider=expensive.provider)
        )

    destination = tmp_path / "expensive"
    dispatched = benchmark_vision_crops(
        ocr,
        image,
        ["p001-r0001"],
        [expensive],
        destination,
        page_index=0,
        zdr=False,
        max_output_tokens=512,
        timeout=5,
        client_factory=lambda _: httpx.Client(transport=httpx.MockTransport(priced)),
    )
    attempt = dispatched.attempts[0]
    assert dispatched.network_requests == 1
    assert attempt.status == "success"
    assert attempt.estimated_cost > 1_000.0
    assert dispatched.estimated_network_cost == pytest.approx(attempt.estimated_cost)
    assert dispatched.actual_network_cost == pytest.approx(0.0011)
    dispatched_success = attempt.success
    assert dispatched_success is not None
    assert dispatched_success.provenance.predicted_cost == pytest.approx(
        attempt.estimated_cost
    )
    assert dispatched_success.provenance.actual_cost == pytest.approx(0.0011)
    assert dispatched.zdr is False
    persisted = read_vision_benchmark_report(destination / VISION_BENCHMARK_REPORT_NAME)
    assert persisted.estimated_network_cost == pytest.approx(attempt.estimated_cost)
    assert persisted.actual_network_cost == pytest.approx(0.0011)
    recorded = json.loads((destination / VISION_BENCHMARK_REPORT_NAME).read_text())
    assert "max_estimated_request_dollars" not in recorded
    assert "max_estimated_run_dollars" not in recorded

    models = [
        candidate(),
        candidate(model="qwen/qwen3-vl-30b-a3b-instruct", provider="novita"),
    ]

    def factory(route: VisionCandidate) -> httpx.Client:
        def handler(_: httpx.Request) -> httpx.Response:
            if route.model.startswith("qwen"):
                return httpx.Response(503, json={"error": {"message": "unavailable"}})
            return httpx.Response(
                200, json=response(model=route.model, provider=route.provider)
            )

        return httpx.Client(transport=httpx.MockTransport(handler))

    partial = benchmark_vision_crops(
        ocr,
        image,
        ["p001-r0001"],
        models,
        tmp_path / "partial",
        page_index=0,
        zdr=True,
        max_output_tokens=512,
        timeout=5,
        client_factory=factory,
    )
    assert [(item.requested_model, item.status) for item in partial.attempts] == [
        (models[0].model, "success"),
        (models[1].model, "failure"),
    ]
    http_failure = partial.attempts[1].failure
    assert http_failure is not None
    assert http_failure.error_type == "http"
    assert http_failure.latency_seconds is not None
    assert http_failure.provenance is not None
    assert http_failure.provenance.requested_model == models[1].model
    assert http_failure.provenance.validation_outcome == "http-error"
    assert not hasattr(partial, "winner")


def test_structural_crop_and_configuration_failures_never_reach_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def forbidden(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise AssertionError("network must not be reached")

    forbidding_factory = lambda _: httpx.Client(
        transport=httpx.MockTransport(forbidden)
    )
    whole_page = tmp_path / "whole-page"
    whole_page.mkdir()
    oversized_ocr, oversized_image = fixture_page(
        whole_page, polygon=((0.05, 0.05), (0.95, 0.05), (0.95, 0.95), (0.05, 0.95))
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    with pytest.raises(ValueError, match="privacy size guard|whole-page"):
        benchmark_vision_crops(
            oversized_ocr,
            oversized_image,
            ["p001-r0001"],
            [candidate()],
            tmp_path / "oversized-out",
            page_index=0,
            zdr=False,
            max_output_tokens=512,
            timeout=5,
            client_factory=forbidding_factory,
        )
    assert calls == 0

    ocr, image = fixture_page(tmp_path)
    with pytest.raises(ValueError, match="unique"):
        benchmark_vision_crops(
            ocr,
            image,
            ["p001-r0001"],
            [candidate(), candidate()],
            tmp_path / "duplicate-out",
            page_index=0,
            zdr=False,
            max_output_tokens=512,
            timeout=5,
            client_factory=forbidding_factory,
        )
    assert calls == 0

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("origami_pdf.translation.vision.load_dotenv", lambda **_: None)
    with pytest.raises(TranslationConfigurationError, match="OPENROUTER_API_KEY"):
        benchmark_vision_crops(
            ocr,
            image,
            ["p001-r0001"],
            [candidate()],
            tmp_path / "unconfigured-out",
            page_index=0,
            zdr=False,
            max_output_tokens=512,
            timeout=5,
            client_factory=forbidding_factory,
        )
    assert calls == 0


def test_success_cache_reuses_response_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", API_KEY)
    ocr, image = fixture_page(tmp_path)
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200, json=response(model=candidate().model, provider=candidate().provider)
        )

    factory = lambda _: httpx.Client(transport=httpx.MockTransport(handler))
    arguments = {
        "ocr_json": ocr,
        "source_image": image,
        "region_ids": ["p001-r0001"],
        "candidates": [candidate()],
        "output_dir": tmp_path / "cached",
        "page_index": 0,
        "zdr": True,
        "max_output_tokens": 512,
        "timeout": 5,
        "client_factory": factory,
    }
    first = benchmark_vision_crops(**arguments)
    second = benchmark_vision_crops(**arguments)
    assert calls == 1
    assert first.cache_hits == 0
    assert second.cache_hits == 1
    assert second.network_requests == 0


def test_cli_privacy_defaults_and_explicit_no_zdr_acknowledgement() -> None:
    result = RUNNER.invoke(
        cli.app, ["benchmark-vision-crops", "--help"], terminal_width=240
    )
    assert result.exit_code == 0
    help_text = " ".join(result.output.split())
    assert "--zdr" in result.output
    assert "--no-zdr" in result.output
    assert "acknowledges" in help_text
    assert "retained routing" in help_text
    assert "--region" in result.output
    assert "--candidate" in result.output
    assert "--timeout" in result.output
    assert "--max-estimated-request-dollars" not in help_text
    assert "--max-estimated-run-dollars" not in help_text
    assert "dollar" not in help_text


def test_cli_no_zdr_is_executable_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ocr, image = fixture_page(tmp_path)
    captured: dict[str, object] = {}

    def fake_benchmark(*args: object, **kwargs: object) -> SimpleNamespace:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            attempts=[],
            cache_hits=0,
            network_requests=0,
            estimated_network_cost=1_234.5,
            actual_network_cost=0.0,
            zdr=kwargs["zdr"],
        )

    monkeypatch.setattr(cli, "benchmark_vision_crops", fake_benchmark)
    result = RUNNER.invoke(
        cli.app,
        [
            "benchmark-vision-crops",
            str(ocr),
            str(image),
            "--page",
            "1",
            "--region",
            "p001-r0001",
            "--candidate",
            (
                "google/gemini-3.1-flash-lite,google-ai-studio,route-a,"
                "2026-08-16T03:35:52Z,0.25,1.50,1.50,gemini3_fixed"
            ),
            "--candidate",
            (
                "openai/gpt-5.6-luna,azure,azure:gpt-5.6-luna,"
                "2026-08-16T04:50:19Z,0.20,1.20,1.20,openai56_32px_grid,"
                "max_completion_tokens"
            ),
            "--output-dir",
            str(tmp_path / "external"),
            "--allow-external-output",
            "--timeout",
            "30",
            "--no-zdr",
        ],
    )
    assert result.exit_code == 0
    positional = captured["args"]
    assert isinstance(positional, tuple)
    routes = positional[3]
    assert isinstance(routes, list)
    assert [route.image_token_model for route in routes] == [
        "gemini3_fixed",
        "openai56_32px_grid",
    ]
    assert [route.output_token_parameter for route in routes] == [
        "max_tokens",
        "max_completion_tokens",
    ]
    assert captured["kwargs"]["zdr"] is False
    assert json.loads(result.output)["zdr"] is False
    assert "max_estimated_request_dollars" not in captured["kwargs"]
    assert "max_estimated_run_dollars" not in captured["kwargs"]
    assert json.loads(result.output)["estimated_network_cost"] == 1_234.5
