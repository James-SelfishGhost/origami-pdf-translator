from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError
from typer.testing import CliRunner

from origami_pdf import cli
from origami_pdf.run_request import default_run_request, write_run_request
from origami_pdf.translation import (
    PAGE_VISION_BENCHMARK_PAGE_INDEXES,
    PAGE_VISION_GATE_NAME,
    PAGE_VISION_GATE_TEMPLATE_NAME,
    PAGE_VISION_REPORT_NAME,
    PAGE_VISION_RESPONSE_SCHEMA_VERSION,
    FullPageImageArtifact,
    FullPageImageUnavailable,
    PageVisionPreparationPolicy,
    VisionCandidate,
    VisionEvidenceReference,
    VisionIndependentReviewEvidence,
    VisionPageObservationPayload,
    VisionPageTruth,
    VisionProtectedToken,
    VisionTruthRegion,
    VisionYomiTokuBaselineEvidence,
    benchmark_vision_pages,
    create_vision_page_gate_decision,
    create_vision_truth_manifest,
    page_vision_candidate_identity,
    page_vision_request_sha256,
    page_vision_response_schema,
    prepare_full_page_image,
    read_vision_page_benchmark_report,
    read_vision_page_gate_decision,
    read_vision_page_gate_template,
)
from origami_pdf.translation import page_vision as page_vision_module

DOCUMENT_ID = hashlib.sha256(b"page-vision-source-pdf").hexdigest()
RUNNER = CliRunner()


def candidate(model: str, provider: str) -> VisionCandidate:
    return VisionCandidate(
        model=model,
        provider=provider,
        endpoint_tag=f"{provider}:vision",
        pricing_snapshot_utc="2026-08-18T12:00:00Z",
        input_usd_per_million_tokens=0.25,
        output_usd_per_million_tokens=1.5,
        internal_reasoning_usd_per_million_tokens=1.5,
        image_token_model="gemini3_fixed",
    )


def write_page(
    path: Path, page_index: int, size: tuple[int, int] = (800, 1000)
) -> None:
    image = Image.new("RGB", size, (245, 245, 240))
    image.putpixel((page_index % size[0], page_index % size[1]), (10, 20, 30))
    image.save(path, format="PNG")


def truth_region(page_index: int) -> VisionTruthRegion:
    text = "谷折り"
    tokens: tuple[VisionProtectedToken, ...] = ()
    hard_case = None
    if page_index == 7:
        text = "IN"
        tokens = (VisionProtectedToken(kind="latin_label", text="IN"),)
        hard_case = "page_8_in"
    elif page_index == 28:
        text = "雲龍紙"
        tokens = (VisionProtectedToken(kind="paper_name", text="雲龍紙"),)
        hard_case = "page_29_paper_name"
    elif page_index == 111:
        text = "A"
        tokens = (VisionProtectedToken(kind="diagram_reference", text="A"),)
        hard_case = "page_112_diagram_marker"
    return VisionTruthRegion(
        truth_region_id=f"p{page_index + 1:04d}-truth-1",
        transcription=text,
        alternatives=(),
        is_textual=page_index != 111,
        polygon=((0.1, 0.1), (0.4, 0.1), (0.4, 0.2), (0.1, 0.2)),
        reading_order=0,
        orientation="horizontal",
        script="japanese" if page_index not in (7, 111) else "latin",
        protected_tokens=tokens,
        hard_case=hard_case,
    )


def build_packet(tmp_path: Path) -> tuple[dict[int, Path], Path]:
    images: dict[int, Path] = {}
    truths = []
    for page_index in PAGE_VISION_BENCHMARK_PAGE_INDEXES:
        image = tmp_path / f"p{page_index + 1:04d}.png"
        write_page(image, page_index)
        images[page_index] = image
        truths.append(
            VisionPageTruth(
                document_id=DOCUMENT_ID,
                page_index=page_index,
                source_image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                source_width_px=800,
                source_height_px=1000,
                regions=(truth_region(page_index),),
            )
        )
    truth_dir = tmp_path / "truth"
    create_vision_truth_manifest(
        truth_dir,
        truths,
        reviewer="fixture reviewer",
        reviewed_at=datetime(2026, 8, 18, 12, 0, tzinfo=UTC),
    )
    return images, truth_dir / "manifest.json"


def observed_payload(identity: dict[str, Any]) -> dict[str, object]:
    page_index = int(identity["page_index"])
    truth = truth_region(page_index)
    token = truth.protected_tokens[0] if truth.protected_tokens else None
    return {
        "schema_version": 1,
        "document_id": identity["document_id"],
        "page_index": page_index,
        "input_image_sha256": identity["input_image_sha256"],
        "input_width_px": identity["input_width_px"],
        "input_height_px": identity["input_height_px"],
        "regions": [
            {
                "is_textual": truth.is_textual,
                "observation_id": f"model-observation-{page_index}",
                "transcription": truth.transcription,
                "alternatives": [],
                "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.2], [0.1, 0.2]],
                "reading_order": 0,
                "orientation": "horizontal",
                "script": truth.script,
                "confidence": 1.0,
                "uncertainty_reason": "",
                "measurements": [],
                "latin_labels": [token.text]
                if token and token.kind == "latin_label"
                else [],
                "diagram_references": [token.text]
                if token and token.kind == "diagram_reference"
                else [],
                "standalone_step_numbers": [],
            }
        ],
    }


def mock_client(route: VisionCandidate, requests: list[dict[str, Any]]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requests.append(payload)
        assert [part["type"] for part in payload["messages"][1]["content"]] == [
            "text",
            "image_url",
        ]
        identity = json.loads(payload["messages"][1]["content"][0]["text"])
        return httpx.Response(
            200,
            json={
                "id": f"response-{identity['page_index']}",
                "model": route.model,
                "provider": route.provider,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                observed_payload(identity), ensure_ascii=False
                            ),
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 100,
                    "total_tokens": 1300,
                    "cost": 0.001,
                },
                "cost": 0.001,
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_full_page_preparation_preserves_frame_hashes_and_bounds(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    write_page(source, 3, (1600, 1200))
    policy = PageVisionPreparationPolicy(
        max_pixels=1_000_000,
        max_png_bytes=262_144,
        minimum_width_px=256,
        minimum_height_px=256,
    )
    result = prepare_full_page_image(
        source,
        tmp_path / "prepared",
        document_id=DOCUMENT_ID,
        page_index=3,
        policy=policy,
    )

    assert isinstance(result, FullPageImageArtifact)
    assert result.source_pixel_box == (0, 0, 1600, 1200)
    assert result.transmitted_pixel_box == (
        0,
        0,
        result.transmitted_width_px,
        result.transmitted_height_px,
    )
    assert result.normalized_page_polygon == (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    )
    transmitted = (tmp_path / "prepared" / result.relative_path).read_bytes()
    assert hashlib.sha256(transmitted).hexdigest() == result.image_sha256
    assert hashlib.sha256(source.read_bytes()).hexdigest() == result.source_image_sha256
    with Image.open(tmp_path / "prepared" / result.relative_path) as image:
        assert image.format == "PNG"
        assert image.size == (result.transmitted_width_px, result.transmitted_height_px)


def test_preparation_settles_unavailable_instead_of_upscaling_or_cropping(
    tmp_path: Path,
) -> None:
    source = tmp_path / "small.png"
    write_page(source, 0, (300, 300))
    result = prepare_full_page_image(
        source,
        tmp_path / "prepared",
        document_id=DOCUMENT_ID,
        page_index=0,
        policy=PageVisionPreparationPolicy(minimum_width_px=512, minimum_height_px=512),
    )
    assert isinstance(result, FullPageImageUnavailable)
    assert result.reason == "source-below-minimum-resolution"
    assert not (tmp_path / "prepared" / "input.png").exists()


def test_page_observation_rejects_non_normalized_geometry_and_duplicate_order() -> None:
    identity = {
        "document_id": DOCUMENT_ID,
        "page_index": 0,
        "input_image_sha256": "1" * 64,
        "input_width_px": 800,
        "input_height_px": 1000,
    }
    payload = observed_payload(identity)
    payload["regions"][0]["polygon"] = [[-0.1, 0.1], [0.4, 0.1], [0.4, 0.2]]
    with pytest.raises(ValidationError, match="normalized"):
        VisionPageObservationPayload.model_validate_json(json.dumps(payload))
    payload = observed_payload(identity)
    payload["regions"].append({**payload["regions"][0], "observation_id": "other"})
    with pytest.raises(ValidationError, match="reading order"):
        VisionPageObservationPayload.model_validate_json(json.dumps(payload))


def test_page_observation_requires_reasons_only_for_material_uncertainty() -> None:
    identity = {
        "document_id": DOCUMENT_ID,
        "page_index": 0,
        "input_image_sha256": "1" * 64,
        "input_width_px": 800,
        "input_height_px": 1000,
    }
    payload = observed_payload(identity)
    payload["regions"][0]["confidence"] = 0.99
    VisionPageObservationPayload.model_validate_json(json.dumps(payload))

    payload["regions"][0]["confidence"] = 0.94
    with pytest.raises(ValidationError, match="below 0.95 confidence"):
        VisionPageObservationPayload.model_validate_json(json.dumps(payload))


def test_provider_response_schema_uses_supported_strict_subset() -> None:
    schema = page_vision_response_schema()

    def assert_supported(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                assert_supported(item)
            return
        if not isinstance(node, dict):
            return
        for unsupported in (
            "prefixItems",
            "const",
            "default",
            "title",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "maxLength",
            "pattern",
            "minItems",
            "maxItems",
        ):
            assert unsupported not in node
        properties = node.get("properties")
        if isinstance(properties, dict):
            assert node["required"] == list(properties)
            assert node["additionalProperties"] is False
        if node.get("type") == "array":
            assert "items" in node
        for item in node.values():
            assert_supported(item)

    assert PAGE_VISION_RESPONSE_SCHEMA_VERSION == "vision-page-observation-v5"
    assert_supported(schema)
    assert schema["properties"]["schema_version"]["type"] == "integer"
    assert "enum" not in schema["properties"]["schema_version"]
    assert "schema_version" in schema["required"]
    point = schema["$defs"]["VisionObservedRegion"]["properties"]["polygon"]["items"]
    assert point["items"] == {"type": "number"}


def test_post_response_validation_requires_explicit_schema_version() -> None:
    payload = observed_payload(
        {
            "document_id": DOCUMENT_ID,
            "page_index": 0,
            "input_image_sha256": "1" * 64,
            "input_width_px": 800,
            "input_height_px": 1000,
        }
    )
    payload.pop("schema_version")
    with pytest.raises(ValidationError, match="schema_version"):
        VisionPageObservationPayload.model_validate_json(json.dumps(payload))


def test_protected_tokens_use_exact_detection_not_substrings() -> None:
    observed = page_vision_module.VisionObservedRegion(
        observation_id="observation-1",
        transcription="INSIDE",
        alternatives=(),
        polygon=((0.1, 0.1), (0.4, 0.1), (0.4, 0.2), (0.1, 0.2)),
        is_textual=True,
        reading_order=0,
        orientation="horizontal",
        script="latin",
        confidence=1.0,
        uncertainty_reason="",
        measurements=(),
        latin_labels=("IN",),
        diagram_references=(),
        standalone_step_numbers=(),
    )
    assert not page_vision_module._token_preserved(
        VisionProtectedToken(kind="latin_label", text="IN"), observed
    )


def test_page_112_hard_case_is_explicitly_non_text() -> None:
    truth = truth_region(111)
    assert truth.hard_case == "page_112_diagram_marker"
    assert truth.is_textual is False
    assert (
        observed_payload(
            {
                "document_id": DOCUMENT_ID,
                "page_index": 111,
                "input_image_sha256": "1" * 64,
                "input_width_px": 800,
                "input_height_px": 1000,
            }
        )["regions"][0]["is_textual"]
        is False
    )


def test_candidate_and_request_identity_cover_policy_privacy_pricing_and_image(
    tmp_path: Path,
) -> None:
    source = tmp_path / "page.png"
    write_page(source, 0)
    artifact = prepare_full_page_image(
        source, tmp_path / "prepared", document_id=DOCUMENT_ID, page_index=0
    )
    assert isinstance(artifact, FullPageImageArtifact)
    route = candidate("google/model-a", "provider-a")
    policy = PageVisionPreparationPolicy()
    identity = page_vision_candidate_identity(
        route, preparation_policy=policy, zdr=True, max_output_tokens=1024
    )
    changed_price = page_vision_candidate_identity(
        route.model_copy(update={"input_usd_per_million_tokens": 0.5}),
        preparation_policy=policy,
        zdr=True,
        max_output_tokens=1024,
    )
    changed_privacy = page_vision_candidate_identity(
        route, preparation_policy=policy, zdr=False, max_output_tokens=1024
    )
    assert identity.identity_sha256 != changed_price.identity_sha256
    assert identity.identity_sha256 != changed_privacy.identity_sha256
    changed_artifact = artifact.model_copy(update={"image_sha256": "2" * 64})
    assert page_vision_request_sha256(identity, artifact) != page_vision_request_sha256(
        identity, changed_artifact
    )


def test_nine_page_benchmark_persists_receipts_metrics_cache_and_exact_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "page-vision-test-key")
    images, truth_manifest = build_packet(tmp_path)
    routes = (
        candidate("google/model-a", "provider-a"),
        candidate("google/model-b", "provider-b"),
    )
    requests: list[dict[str, Any]] = []
    output = tmp_path / "benchmarks" / "vision-pages"
    first = benchmark_vision_pages(
        images,
        truth_manifest,
        routes,
        output,
        document_id=DOCUMENT_ID,
        vision_upload_scope="crops_and_full_pages",
        dpi=300,
        zdr=False,
        max_output_tokens=1024,
        timeout=5,
        client_factory=lambda route: mock_client(route, requests),
    )

    assert len(requests) == first.network_requests == 18
    assert (
        requests[0]["response_format"]["json_schema"]["schema"]
        == page_vision_response_schema()
    )
    assert first.cache_hits == 0 and first.automatic_selection is None
    assert all(metric.strict_schema_completion_rate == 1.0 for metric in first.metrics)
    assert all(metric.polygon_metrics[0].f1 == 1.0 for metric in first.metrics)
    assert all(
        metric.task_weighted_character_error_rate == 0.0 for metric in first.metrics
    )
    assert all(
        metric.hard_cases.page_8_in
        and metric.hard_cases.page_29_paper_name
        and metric.hard_cases.page_112_diagram_marker
        for metric in first.metrics
    )
    root = output / "300dpi" / first.config_id
    assert (root / PAGE_VISION_REPORT_NAME).is_file()
    assert all(
        (root / attempt.response_relative_path).is_file()
        for attempt in first.attempts
        if attempt.response_relative_path
    )

    second = benchmark_vision_pages(
        images,
        truth_manifest,
        routes,
        output,
        document_id=DOCUMENT_ID,
        vision_upload_scope="crops_and_full_pages",
        dpi=300,
        zdr=False,
        max_output_tokens=1024,
        timeout=5,
        client_factory=lambda _: pytest.fail("cache hit opened a network client"),
    )
    assert second.config_id == first.config_id
    assert second.network_requests == 0 and second.cache_hits == 18

    decisions = {
        first.candidates[0].identity_sha256: ("pass", "pass"),
        first.candidates[1].identity_sha256: ("fail", "fail"),
    }
    with pytest.raises(ValueError, match="independent approval"):
        create_vision_page_gate_decision(
            root / PAGE_VISION_REPORT_NAME,
            reviewer="gate reviewer",
            reviewed_at=datetime(2026, 8, 18, 13, 0, tzinfo=UTC),
            decisions=decisions,
        )
    review_path = root / "reviews/candidate-a.independent.json"
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text('{"approved":true}\n', encoding="utf-8")
    baseline_path = root / "reviews/yomitoku-baseline.json"
    baseline_path.write_text('{"profile":"yomitoku-lite"}\n', encoding="utf-8")
    candidate_identity = first.candidates[0].identity_sha256
    independent = VisionIndependentReviewEvidence(
        candidate_identity_sha256=candidate_identity,
        reviewer="independent reviewer",
        reviewed_at=datetime(2026, 8, 18, 12, 30, tzinfo=UTC),
        supporting_evidence_approved=True,
        critical_contradictions=(),
        evidence=VisionEvidenceReference(
            relative_path="reviews/candidate-a.independent.json",
            sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
        ),
    )
    baseline = VisionYomiTokuBaselineEvidence(
        candidate_identity_sha256=candidate_identity,
        profile_identity="yomitoku-lite-reviewed-v1",
        baseline_region_recall=1.0,
        baseline_character_error_rate=0.0,
        no_reviewed_critical_token_loss=True,
        usable_geometry_every_page=True,
        usable_reading_order_every_page=True,
        uncertainty_marks_unreadable=True,
        ocr_artifact_contract_pass=True,
        identity_resume_cost_contract_pass=True,
        evidence=VisionEvidenceReference(
            relative_path="reviews/yomitoku-baseline.json",
            sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        ),
    )
    with pytest.raises(ValueError, match="YomiToku baseline"):
        create_vision_page_gate_decision(
            root / PAGE_VISION_REPORT_NAME,
            reviewer="gate reviewer",
            reviewed_at=datetime(2026, 8, 18, 13, 0, tzinfo=UTC),
            decisions=decisions,
            independent_reviews={candidate_identity: independent},
            yomitoku_baselines={
                candidate_identity: baseline.model_copy(
                    update={"usable_geometry_every_page": False}
                )
            },
        )
    gate = create_vision_page_gate_decision(
        root / PAGE_VISION_REPORT_NAME,
        reviewer="gate reviewer",
        reviewed_at=datetime(2026, 8, 18, 13, 0, tzinfo=UTC),
        decisions=decisions,
        independent_reviews={candidate_identity: independent},
        yomitoku_baselines={candidate_identity: baseline},
    )
    assert [item.candidate.identity_sha256 for item in gate.results] == [
        item.identity_sha256 for item in first.candidates
    ]
    assert (
        gate.results[0].repair_evidence == gate.results[0].ocr_layout_adapter == "pass"
    )
    assert (root / PAGE_VISION_GATE_NAME).is_file()
    assert read_vision_page_gate_decision(root / PAGE_VISION_GATE_NAME) == gate
    assert (
        read_vision_page_gate_template(root / PAGE_VISION_GATE_TEMPLATE_NAME)
        .candidates[0]
        .candidate
        == first.candidates[0]
    )
    orphan_report = tmp_path / "orphan" / PAGE_VISION_REPORT_NAME
    orphan_report.parent.mkdir(parents=True, exist_ok=True)
    orphan_report.write_bytes((root / PAGE_VISION_REPORT_NAME).read_bytes())
    with pytest.raises(ValueError, match="missing its manifest"):
        read_vision_page_benchmark_report(orphan_report)
    review_path.write_text('{"approved":false}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="digest is stale"):
        read_vision_page_gate_decision(root / PAGE_VISION_GATE_NAME)


def test_benchmark_persists_each_failed_candidate_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "page-vision-test-key")
    images, truth_manifest = build_packet(tmp_path)
    primary = candidate("google/model-a", "provider-a")
    failing = candidate("google/model-b", "provider-b")
    requests: list[dict[str, Any]] = []

    def clients(route: VisionCandidate) -> httpx.Client:
        if route == primary:
            return mock_client(route, requests)
        return httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    400,
                    json={
                        "error": {
                            "code": 400,
                            "type": "invalid_request_error",
                            "message": (
                                "Provider schema rejected; Bearer page-vision-test-key"
                            ),
                            "metadata": {
                                "provider_name": "Google AI Studio",
                                "raw": (
                                    "INVALID_ARGUMENT: prefixItems is unsupported "
                                    "data:image/png;base64,AAAA"
                                ),
                            },
                            "request_body": {
                                "messages": [{"content": "private full-page prompt"}]
                            },
                        },
                        "usage": {
                            "prompt_tokens": 1200,
                            "completion_tokens": 0,
                            "total_tokens": 1200,
                            "cost": 0.0005,
                        },
                        "cost": 0.0005,
                    },
                )
            )
        )

    report = benchmark_vision_pages(
        images,
        truth_manifest,
        (primary, failing),
        tmp_path / "failed-benchmark",
        document_id=DOCUMENT_ID,
        vision_upload_scope="crops_and_full_pages",
        dpi=300,
        zdr=True,
        max_output_tokens=1024,
        timeout=5,
        client_factory=clients,
    )
    root = tmp_path / "failed-benchmark" / "300dpi" / report.config_id
    failures = [item for item in report.attempts if item.status == "failure"]
    assert len(failures) == 9
    assert all(
        item.failure_relative_path is not None
        and (root / item.failure_relative_path).is_file()
        for item in failures
    )
    first_failure = json.loads(
        (root / failures[0].failure_relative_path).read_text(encoding="utf-8")
    )
    failure_message = first_failure["message"]
    assert "OpenRouter HTTP 400" in failure_message
    assert "Google AI Studio" in failure_message
    assert "INVALID_ARGUMENT" in failure_message
    assert "prefixItems" in failure_message
    assert "page-vision-test-key" not in failure_message
    assert "data:image" not in failure_message
    assert first_failure["structured_output_text"] is None
    assert "private full-page prompt" not in json.dumps(first_failure)
    assert "AAAA" not in failure_message
    assert "private full-page prompt" not in failure_message
    assert report.metrics[1].strict_schema_completion_rate == 0.0
    cached = benchmark_vision_pages(
        images,
        truth_manifest,
        (primary, failing),
        tmp_path / "failed-benchmark",
        document_id=DOCUMENT_ID,
        vision_upload_scope="crops_and_full_pages",
        dpi=300,
        zdr=True,
        max_output_tokens=1024,
        timeout=5,
        client_factory=lambda _: pytest.fail(
            "identity-matching billed failure opened a network client"
        ),
    )
    assert cached.network_requests == 0
    assert cached.cache_hits == 18


def test_benchmark_privacy_and_cli_exact_page_arguments_are_enforced(
    tmp_path: Path,
) -> None:
    images, truth_manifest = build_packet(tmp_path)
    routes = (
        candidate("google/model-a", "provider-a"),
        candidate("google/model-b", "provider-b"),
    )
    with pytest.raises(ValueError, match="crops_and_full_pages"):
        benchmark_vision_pages(
            images,
            truth_manifest,
            routes,
            tmp_path / "output",
            document_id=DOCUMENT_ID,
            vision_upload_scope="crops",
            dpi=300,
            zdr=True,
            max_output_tokens=1024,
            timeout=5,
        )

    request_path = tmp_path / "run.request.json"
    write_run_request(
        request_path, default_run_request(document_id=DOCUMENT_ID, page_count=114)
    )
    result = RUNNER.invoke(
        cli.app,
        [
            "benchmark-vision-pages",
            str(request_path),
            str(truth_manifest),
            "--page-image",
            f"1={images[0]}",
            "--candidate",
            "google/model-a,provider-a,provider-a:vision,2026-08-18T12:00:00Z,0.25,1.5,1.5,gemini3_fixed",
            "--candidate",
            "google/model-b,provider-b,provider-b:vision,2026-08-18T12:00:00Z,0.25,1.5,1.5,gemini3_fixed",
            "--output-dir",
            str(tmp_path / "outside"),
            "--allow-external-output",
        ],
    )
    assert result.exit_code != 0
    assert "exact nine-page" in result.output
    assert "packet; missing" in result.output
