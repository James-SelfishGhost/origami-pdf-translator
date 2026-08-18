from __future__ import annotations

import hashlib
import http.client
import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import httpx
import pytest
from PIL import Image
from pydantic import BaseModel
from pypdf import PdfWriter
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
from origami_pdf import model_catalog, web_app
from origami_pdf.model_catalog import ModelCatalogCache
from origami_pdf.review_queue import ReviewPriority
from origami_pdf.run_coordinator import (
    JobNotRunning,
    JobState,
    RunJob,
    read_run_job,
    run_job_path,
    write_run_job,
)
from origami_pdf.run_request import read_run_request, run_request_path
from origami_pdf.translation import read_glossary

BLANK_PAGE_COUNT = 3


def build_pdf(pages: int = BLANK_PAGE_COUNT) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=300)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class FakeJob(BaseModel):
    state: str
    blocked: dict[str, Any] | None = None


class FakeDocumentStage(BaseModel):
    name: str
    state: str
    artifact: str | None = None


class FakeProgress(BaseModel):
    job: dict[str, Any]
    stages: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    document: list[FakeDocumentStage] = [
        FakeDocumentStage(name="finish", state="pending")
    ]


class FakeCoordinator:
    """Record coordinator calls so route behaviour is testable in isolation."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.shutdown_count = 0
        self.running = False

    def job(self, run_dir: Path) -> FakeJob:
        return FakeJob(state="running" if self.running else "ready")

    def progress(self, run_dir: Path) -> FakeProgress:
        return FakeProgress(job={"state": "running" if self.running else "ready"})

    def start(self, run_dir: Path, request: Any) -> FakeJob:
        self.calls.append(("start", request.document_id))
        self.running = True
        return self.job(run_dir)

    def resume(self, run_dir: Path, request: Any) -> FakeJob:
        self.calls.append(("resume", request.document_id))
        self.running = True
        return self.job(run_dir)

    def retry(self, run_dir: Path, request: Any) -> FakeJob:
        self.calls.append(("retry", request.document_id))
        return self.job(run_dir)

    def stop(self, run_dir: Path) -> FakeJob:
        self.calls.append(("stop", run_dir.name))
        if not self.running:
            raise JobNotRunning("no job is running for this run")
        self.running = False
        return self.job(run_dir)

    def shutdown(self, *, timeout: float | None = None) -> None:
        self.shutdown_count += 1


class AcceptedCoordinator(FakeCoordinator):
    def progress(self, run_dir: Path) -> FakeProgress:
        return FakeProgress(
            job={"state": "complete"},
            document=[
                {
                    "name": "finish",
                    "state": "complete",
                    "artifact": "full-book/book.translated.pdf",
                }
            ],
        )


def request(
    server: Any,
    path: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    payload = response.read()
    response_headers = {name.lower(): value for name, value in response.getheaders()}
    connection.close()
    return response.status, response_headers, payload


@contextmanager
def running_server(run_root: Path, *, coordinator: Any | None = None) -> Iterator[Any]:
    server = web_app.create_app_server(run_root, 0)
    if coordinator is not None:
        server.coordinator.shutdown()
        server.coordinator = coordinator
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def upload(server: Any, payload: bytes, filename: str) -> dict[str, Any]:
    status, headers, body = request(
        server,
        "/api/runs",
        method="POST",
        body=payload,
        headers={
            "Content-Type": "application/pdf",
            "Content-Length": str(len(payload)),
            "X-Origami-Filename": filename,
        },
    )
    assert status == 201, body
    assert headers["content-type"].startswith("application/json")
    return json.loads(body)


def test_the_server_binds_loopback_and_owns_one_coordinator(tmp_path: Path) -> None:
    server = web_app.create_app_server(tmp_path / "runs", 0)
    try:
        assert server.server_address[0] == "127.0.0.1"
        assert server.run_root == (tmp_path / "runs").resolve()
        assert oct(server.run_root.stat().st_mode)[-3:] == "700"
    finally:
        server.server_close()


def test_streamed_upload_creates_and_reopens_one_content_addressed_run(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf()
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        created = upload(server, payload, "Real%20Origami.pdf")
        reopened = upload(server, payload, "Real%20Origami.pdf")

    assert created["ok"] is True
    assert created["run"]["document_id"] == document_id
    assert created["run"]["page_count"] == BLANK_PAGE_COUNT
    assert created["run"]["filename"] == "Real Origami.pdf"
    assert created["request"]["document_id"] == document_id
    assert created["request"]["workflow"]["translation_price_policy"] == {
        "input_usd_per_million_tokens": 2.31,
        "output_usd_per_million_tokens": 7.26,
        "source": "https://openrouter.ai/api/v1/models/z-ai/glm-5.2/endpoints",
        "as_of": "2026-08-15",
    }
    assert reopened["run"]["document_id"] == document_id

    run_dir = run_root / document_id
    source = run_dir / "source.pdf"
    assert source.read_bytes() == payload
    assert oct(source.stat().st_mode)[-3:] == "400"
    stored = read_run_request(run_request_path(run_dir))
    assert stored.page_count == BLANK_PAGE_COUNT
    assert stored.workflow.translation_price_policy is not None
    assert sorted(entry.name for entry in run_root.iterdir()) == [document_id]


def test_opening_legacy_request_materializes_hidden_price_ceilings(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf()
    document_id = hashlib.sha256(payload).hexdigest()
    request_path = run_request_path(run_root / document_id)

    with running_server(run_root) as server:
        upload(server, payload, "legacy-price-policy.pdf")
        legacy = json.loads(request_path.read_text(encoding="utf-8"))
        legacy["workflow"]["translation_price_policy"] = None
        legacy["workflow"]["review_price_policy"] = None
        legacy["workflow"]["fallback_price_policy"] = None
        request_path.write_text(json.dumps(legacy), encoding="utf-8")

        status, _, body = request(server, f"/api/runs/{document_id}/request")

    assert status == 200
    projected = json.loads(body)["request"]["workflow"]
    assert projected["translation_price_policy"][
        "input_usd_per_million_tokens"
    ] == pytest.approx(2.31)
    assert projected["review_price_policy"]["output_usd_per_million_tokens"] == (
        pytest.approx(7.26)
    )
    assert projected["fallback_price_policy"][
        "output_usd_per_million_tokens"
    ] == pytest.approx(6.0)
    stored = read_run_request(request_path)
    assert stored.workflow.translation_price_policy is not None
    assert stored.workflow.review_price_policy is not None
    assert stored.workflow.fallback_price_policy is not None


def test_the_real_coordinator_projection_reaches_the_api(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(12)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        created = upload(server, payload, "twelve.pdf")
        status, headers, body = request(server, f"/api/runs/{document_id}/progress")
        derived = request(
            server, f"/api/runs/{document_id}/review-queue", method="POST"
        )

    progress = json.loads(body)["progress"]
    assert status == 200
    assert headers["cache-control"].startswith("no-store")
    assert created["progress"]["job"]["state"] == "ready"
    assert created["run"]["warnings"] == []
    assert progress["job"]["state"] == "ready"
    assert progress["job"]["page_count"] == 12
    stages = {stage["stage"]: stage for stage in progress["stages"]}
    assert stages["render"]["counts"]["pending"] == 12
    assert stages["vision_correct"]["state"] == "not_configured"
    assert [entry["name"] for entry in progress["document"]] == [
        "prepare",
        "audit",
        "finish",
    ]
    assert progress["blocked"] is None
    assert len(progress["pages"]) == 12

    # Without a full-book ledger there is not enough persisted evidence to
    # derive a review queue, and that is a reported condition, not a crash.
    assert derived[0] == 422
    assert json.loads(derived[2])["ok"] is False
    assert "ledger" in json.loads(derived[2])["error"]


def test_upload_rejects_bad_framing_and_oversized_declarations(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    with running_server(run_root) as server:
        wrong_type = request(
            server,
            "/api/runs",
            method="POST",
            body=payload,
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
            },
        )
        oversized = request(
            server,
            "/api/runs",
            method="POST",
            body=b"",
            headers={
                "Content-Type": "application/pdf",
                "Content-Length": str(web_app.MAX_UPLOAD_BYTES + 1),
            },
        )
        not_a_pdf = request(
            server,
            "/api/runs",
            method="POST",
            body=b"not a pdf at all",
            headers={
                "Content-Type": "application/pdf",
                "Content-Length": "16",
            },
        )
        listed = request(server, "/api/runs")

    assert wrong_type[0] == 400
    assert json.loads(wrong_type[2])["ok"] is False
    assert oversized[0] == 413
    assert not_a_pdf[0] == 422
    assert json.loads(not_a_pdf[2])["ok"] is False
    assert listed[0] == 405
    assert listed[1]["allow"] == "POST"
    assert not (run_root / ".uploads").exists()


def test_run_library_ignores_unrelated_and_partial_directories(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "one.pdf")
        (run_root / "output").mkdir()
        (run_root / ("a" * 64)).mkdir()
        partial = run_root / ("b" * 64)
        partial.mkdir()
        (partial / "source.pdf").write_bytes(b"%PDF-1.7\n")
        status, headers, body = request(server, "/api/app")

    state = json.loads(body)
    assert status == 200
    assert headers["cache-control"].startswith("no-store")
    assert state["ok"] is True
    assert isinstance(state["credential_available"], bool)
    assert [run["document_id"] for run in state["runs"]] == [document_id]
    assert any("output" in warning for warning in state["warnings"])
    assert any("a" * 64 in warning for warning in state["warnings"])
    assert any("b" * 64 in warning for warning in state["warnings"])
    assert state["defaults"]["max_page_count"] > 0
    assert state["defaults"]["reference_pages"]
    assert "request" not in state["defaults"]
    vision_template = state["templates"]["vision_corrective"]
    assert vision_template["candidate"]["model"] == "openai/gpt-5.6-terra"
    assert vision_template["fallback_candidate"]["model"] == "google/gemini-3.7-flash"
    assert vision_template["zdr"] is False
    assert state["models"]
    assert all(entry["pricing_pinned"] is True for entry in state["models"])


def test_run_library_seeds_default_glossary_for_an_existing_run(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "old-run.pdf")
        glossary_path = run_root / document_id / "glossary" / "accepted.json"
        glossary_path.unlink()
        glossary_path.parent.rmdir()
        status, _, body = request(server, "/api/app")

    state = json.loads(body)
    glossary = read_glossary(glossary_path)
    assert status == 200
    assert [run["document_id"] for run in state["runs"]] == [document_id]
    assert glossary.document_id == document_id
    assert glossary.glossary_version == "origami-fukui-v1"
    assert glossary.accepted_entries


def test_opening_a_run_preserves_its_existing_glossary_bytes(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "reviewed-run.pdf")
        glossary_path = run_root / document_id / "glossary" / "accepted.json"
        operator_glossary = json.loads(glossary_path.read_bytes())
        operator_glossary["glossary_version"] = "operator-reviewed-v7"
        operator_glossary["reviewer"] = "operator@example.test"
        existing_bytes = json.dumps(
            operator_glossary,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        glossary_path.write_bytes(existing_bytes)

        status, _, body = request(server, f"/api/runs/{document_id}")

    assert status == 200
    assert json.loads(body)["run"]["document_id"] == document_id
    assert glossary_path.read_bytes() == existing_bytes
    assert read_glossary(glossary_path).glossary_version == "operator-reviewed-v7"

def test_default_glossary_seeding_uses_the_run_mutation_boundary(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "locked-run.pdf")

    run_dir = run_root / document_id
    manifest = web_app.read_manifest(run_dir)
    glossary_path = run_dir / "glossary" / "accepted.json"
    operator_bytes = glossary_path.read_bytes()
    glossary_path.unlink()

    with (
        web_app.run_mutation_lock(run_dir, operation="operator-glossary-edit"),
        pytest.raises(web_app.RunMutationBusy),
    ):
        web_app._ensure_default_glossary(run_dir, manifest)
    assert not glossary_path.exists()

    glossary_path.write_bytes(operator_bytes)
    assert web_app._ensure_default_glossary(run_dir, manifest) is False
    assert glossary_path.read_bytes() == operator_bytes


def test_glossary_migration_failure_does_not_hide_other_runs(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    run_root = tmp_path / "runs"
    blocked_payload = build_pdf(1)
    healthy_payload = build_pdf(2)
    blocked_id = hashlib.sha256(blocked_payload).hexdigest()
    healthy_id = hashlib.sha256(healthy_payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, blocked_payload, "blocked.pdf")
        upload(server, healthy_payload, "healthy.pdf")
        blocked_glossary = run_root / blocked_id / "glossary" / "accepted.json"
        blocked_glossary.unlink()
        original = web_app._ensure_default_glossary

        def fail_blocked(run_dir: Path, manifest: Any) -> bool:
            if manifest.document_id == blocked_id:
                raise OSError(f"{run_dir}/glossary is read-only")
            return original(run_dir, manifest)

        monkeypatch.setattr(web_app, "_ensure_default_glossary", fail_blocked)
        status, _, body = request(server, "/api/app")

    state = json.loads(body)
    assert status == 200
    assert {run["document_id"] for run in state["runs"]} == {
        blocked_id,
        healthy_id,
    }
    blocked = next(run for run in state["runs"] if run["document_id"] == blocked_id)
    assert any("default glossary could not be seeded" in item for item in blocked["warnings"])
    assert str(tmp_path) not in body.decode("utf-8")


def test_model_catalog_maps_verified_capabilities_and_caches_the_observation() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        url = str(request.url)
        assert "authorization" not in request.headers
        if url == model_catalog.OPENROUTER_ZDR_MODELS_URL:
            return httpx.Response(200, json={"data": [{"id": "z-ai/glm-5.2"}]})
        assert url == model_catalog.OPENROUTER_MODELS_URL
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "z-ai/glm-5.2",
                        "context_length": 1_048_576,
                        "top_provider": {
                            "context_length": 1_048_576,
                            "max_completion_tokens": 262_144,
                        },
                        "supported_parameters": [
                            "reasoning",
                            "reasoning_effort",
                        ],
                        "reasoning": {
                            "mandatory": False,
                            "default_enabled": True,
                            "default_effort": "high",
                            "supported_efforts": ["xhigh", "high"],
                            "supports_max_tokens": False,
                        },
                        "pricing": {"prompt": "999", "completion": "999"},
                    },
                    {
                        "id": "provider/budget-reasoner",
                        "context_length": 200_000,
                        "top_provider": {"max_completion_tokens": 64_000},
                        "supported_parameters": ["reasoning"],
                        "reasoning": {
                            "mandatory": True,
                            "default_enabled": True,
                            "default_effort": None,
                            "supported_efforts": [],
                            "supports_max_tokens": True,
                            "minimum_budget_tokens": 1_024,
                            "maximum_budget_tokens": 32_768,
                        },
                    },
                ]
            },
        )

    cache = ModelCatalogCache()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert cache.refresh(client=client) is True
    first, status = cache.projection()
    second, second_status = cache.projection()

    glm = next(entry for entry in first if entry["model"] == "z-ai/glm-5.2")
    assert calls == 2
    assert second == first
    assert second_status == status
    assert status == {
        "status": "observed",
        "source": model_catalog.OPENROUTER_MODELS_URL,
        "observed_at": glm["observed_at"],
        "warning": None,
    }
    assert glm["capability_verified"] is True
    assert glm["context_length_tokens"] == 1_048_576
    assert glm["max_output_tokens"] == 262_144
    assert glm["route_available"] is True
    assert glm["zdr_route_available"] is True
    assert glm["reasoning"] == {
        "supported": True,
        "mandatory": False,
        "default_enabled": True,
        "default_effort": "high",
        "supported_efforts": ["high", "xhigh"],
        "supports_max_tokens": False,
        "minimum_budget_tokens": None,
        "maximum_budget_tokens": None,
    }
    reasoner = next(
        entry for entry in first if entry["model"] == "provider/budget-reasoner"
    )
    assert reasoner["pricing"] is None
    assert reasoner["pricing_pinned"] is False
    assert reasoner["reasoning"]["supports_max_tokens"] is True
    assert reasoner["reasoning"]["minimum_budget_tokens"] == 1_024
    assert reasoner["reasoning"]["maximum_budget_tokens"] == 32_768
    assert reasoner["route_available"] is True
    assert reasoner["zdr_route_available"] is False
    assert glm["pricing"] == {
        "input_usd_per_million_tokens": 2.31,
        "output_usd_per_million_tokens": 7.26,
        "source": ("https://openrouter.ai/api/v1/models/z-ai/glm-5.2/endpoints"),
        "as_of": "2026-08-15",
    }
    assert glm["pricing_pinned"] is True


@pytest.mark.parametrize("zdr_failure", ["http", "oversize", "malformed"])
def test_failed_zdr_probe_keeps_all_route_availability_unverified(
    zdr_failure: str,
) -> None:
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        urls.append(url)
        if url == model_catalog.OPENROUTER_ZDR_MODELS_URL:
            if zdr_failure == "http":
                return httpx.Response(503)
            if zdr_failure == "oversize":
                return httpx.Response(
                    200,
                    headers={
                        "Content-Length": str(model_catalog.MODEL_CATALOG_MAX_BYTES + 1)
                    },
                    json={"data": [{"id": "z-ai/glm-5.2"}]},
                )
            return httpx.Response(200, json={"data": [{"id": 7}]})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "z-ai/glm-5.2",
                        "context_length": 1_048_576,
                        "top_provider": {"max_completion_tokens": 262_144},
                    }
                ]
            },
        )

    cache = ModelCatalogCache()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert cache.refresh(client=client) is True
    entries, _ = cache.projection()
    glm = next(entry for entry in entries if entry["model"] == "z-ai/glm-5.2")

    assert urls == [
        model_catalog.OPENROUTER_MODELS_URL,
        model_catalog.OPENROUTER_ZDR_MODELS_URL,
    ]
    assert glm["capability_verified"] is True
    assert glm["route_available"] is None
    assert glm["zdr_route_available"] is None


def test_model_catalog_failure_falls_back_without_verifying_manual_ids() -> None:
    cache = ModelCatalogCache()
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(503))
    ) as client:
        assert cache.refresh(client=client) is False

    entries, status = cache.projection()
    assert status["status"] == "unverified"
    assert "remain unverified" in status["warning"]
    assert entries
    assert all(entry["capability_verified"] is False for entry in entries)
    assert all(entry["route_available"] is None for entry in entries)
    assert all(entry["zdr_route_available"] is None for entry in entries)
    assert not any(entry["model"] == "manual/provider-model" for entry in entries)


def test_app_refreshes_models_only_when_explicitly_requested(
    tmp_path: Path, monkeypatch: Any
) -> None:
    calls = 0
    observed_at = datetime(2026, 8, 17, 12, 0, tzinfo=UTC)
    snapshot = model_catalog.normalize_openrouter_model(
        {
            "id": "z-ai/glm-5.2",
            "context_length": 1_048_576,
            "top_provider": {"max_completion_tokens": 262_144},
            "supported_parameters": ["reasoning_effort"],
            "reasoning": {
                "mandatory": False,
                "default_enabled": True,
                "default_effort": "high",
                "supported_efforts": ["high", "xhigh"],
                "supports_max_tokens": False,
            },
        },
        observed_at=observed_at,
    )
    assert snapshot is not None

    def fetched(**_: Any) -> tuple[Any, ...]:
        nonlocal calls
        calls += 1
        return (snapshot,)

    monkeypatch.setattr(model_catalog, "fetch_openrouter_models", fetched)
    with running_server(tmp_path / "runs") as server:
        refreshed = request(server, "/api/app?refresh_models=1")
        cached = request(server, "/api/app")

    refreshed_body = json.loads(refreshed[2])
    assert refreshed[0] == 200
    assert cached[0] == 200
    assert calls == 1
    catalog_status = refreshed_body["model_catalog"]
    assert catalog_status["status"] == "observed"
    assert catalog_status["source"] == model_catalog.OPENROUTER_MODELS_URL
    assert catalog_status["warning"] is None
    assert datetime.fromisoformat(catalog_status["observed_at"]) == observed_at
    assert json.loads(cached[2])["models"] == refreshed_body["models"]


def test_save_persists_selected_observations_and_drops_stale_snapshots(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    json_headers = {"Content-Type": "application/json"}

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "z-ai/glm-5.2",
                        "context_length": 1_048_576,
                        "top_provider": {"max_completion_tokens": 262_144},
                        "supported_parameters": ["reasoning_effort"],
                        "reasoning": {
                            "mandatory": False,
                            "default_enabled": True,
                            "default_effort": "high",
                            "supported_efforts": ["high", "xhigh"],
                            "supports_max_tokens": False,
                        },
                    }
                ]
            },
        )

    with running_server(run_root) as server:
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            assert server.model_catalog.refresh(client=client) is True
        upload(server, payload, "one.pdf")
        persisted = json.loads(request(server, f"/api/runs/{document_id}/request")[2])[
            "request"
        ]
        persisted["workflow"]["review_model"] = "manual/provider-model"
        persisted["workflow"]["review_price_policy"] = {
            "input_usd_per_million_tokens": 1.0,
            "output_usd_per_million_tokens": 2.0,
            "source": "operator-observed",
            "as_of": "2026-08-17",
        }
        persisted["workflow"]["allow_unpriced_model"] = True
        persisted["workflow"]["translation_reasoning"] = {
            "mode": "effort",
            "effort": "high",
            "max_tokens": None,
        }
        persisted["model_snapshots"] = [
            {"model": "retired/provider-model", "capability_verified": False}
        ]
        encoded = json.dumps(persisted).encode("utf-8")
        saved = request(
            server,
            f"/api/runs/{document_id}/request",
            method="PUT",
            body=encoded,
            headers={**json_headers, "Content-Length": str(len(encoded))},
        )

    assert saved[0] == 200
    response_request = json.loads(saved[2])["request"]
    assert response_request["workflow"]["review_model"] == "manual/provider-model"
    assert [snapshot["model"] for snapshot in response_request["model_snapshots"]] == [
        "z-ai/glm-5.2"
    ]
    assert response_request["model_snapshots"][0]["capability_verified"] is True
    assert (
        response_request["model_snapshots"][0]["reasoning"]["default_effort"] == "high"
    )
    stored = read_run_request(run_request_path(run_root / document_id))
    assert stored.model_snapshots[0].model == "z-ai/glm-5.2"
    assert "manual/provider-model" in stored.unverified_models()


def test_run_library_labels_audited_artifacts_accepted(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    coordinator = AcceptedCoordinator()

    with running_server(run_root, coordinator=coordinator) as server:
        uploaded = upload(server, payload, "accepted.pdf")
        status, _, body = request(server, "/api/app")

    state = json.loads(body)
    assert status == 200
    assert len(state["runs"]) == 1
    assert state["runs"][0]["document_id"] == uploaded["run"]["document_id"]
    assert state["runs"][0]["state"] == "accepted"


def test_app_state_never_returns_the_api_secret(tmp_path: Path) -> None:
    secret = "sk-or-v1-" + "9" * 32
    previous = os.environ.get("OPENROUTER_API_KEY")
    os.environ["OPENROUTER_API_KEY"] = secret
    try:
        with running_server(tmp_path / "runs") as server:
            status, _, body = request(server, "/api/app")
    finally:
        if previous is None:
            del os.environ["OPENROUTER_API_KEY"]
        else:
            os.environ["OPENROUTER_API_KEY"] = previous

    assert status == 200
    assert secret.encode("utf-8") not in body
    assert json.loads(body)["credential_available"] is True


def test_request_round_trips_and_auto_includes_prerequisites(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(120)
    document_id = hashlib.sha256(payload).hexdigest()
    json_headers = {"Content-Type": "application/json"}

    with running_server(run_root) as server:
        upload(server, payload, "book.pdf")
        status, _, body = request(server, f"/api/runs/{document_id}/request")
        persisted = json.loads(body)["request"]
        edited = json.loads(json.dumps(persisted))
        edited["requested_pages"] = [73]
        edited.pop("prerequisite_pages", None)
        edited["workflow"]["zdr"] = False
        edited["privacy"] = {
            "non_zdr_route_acknowledged": False,
            "bounded_crop_upload_acknowledged": True,
            "acknowledged_by": "legacy operator",
            "acknowledged_at": "2026-08-17T12:00:00Z",
        }
        encoded = json.dumps(edited).encode("utf-8")
        saved_status, _, saved_body = request(
            server,
            f"/api/runs/{document_id}/request",
            method="PUT",
            body=encoded,
            headers={**json_headers, "Content-Length": str(len(encoded))},
        )
        foreign = {**persisted, "document_id": "c" * 64, "source_sha256": "c" * 64}
        foreign_encoded = json.dumps(foreign).encode("utf-8")
        foreign_status, _, foreign_body = request(
            server,
            f"/api/runs/{document_id}/request",
            method="PUT",
            body=foreign_encoded,
            headers={**json_headers, "Content-Length": str(len(foreign_encoded))},
        )
        view_status, _, view_body = request(server, f"/api/runs/{document_id}")

    assert status == 200
    assert persisted["requested_pages"] is None
    saved = json.loads(saved_body)
    assert saved_status == 200
    assert saved["request"]["requested_pages"] == [73]
    assert saved["request"]["prerequisite_pages"]
    assert 73 not in saved["request"]["prerequisite_pages"]
    assert saved["request"]["workflow"]["zdr"] is False
    assert saved["request"]["privacy"] == {"allow_bounded_crop_uploads": True}

    stored = read_run_request(run_request_path(run_root / document_id))
    assert stored.requested_pages == (73,)
    assert stored.prerequisite_pages == tuple(saved["request"]["prerequisite_pages"])
    stored_job = read_run_job(run_job_path(run_root / document_id))
    assert stored_job.state is JobState.READY
    assert saved["job"]["request_sha256"] == stored.request_sha256()
    assert stored_job.request_sha256 == stored.request_sha256()

    assert foreign_status == 422
    assert json.loads(foreign_body)["ok"] is False

    view = json.loads(view_body)
    assert view_status == 200
    labels = {page["page_index"]: page["label"] for page in view["run"]["pages"]}
    assert labels[73] == "requested"
    assert labels[stored.prerequisite_pages[0]] == "prerequisite"
    assert labels[1] == "unselected"


def test_request_save_returns_conflict_without_replacing_an_active_job(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    json_headers = {"Content-Type": "application/json"}

    with running_server(run_root) as server:
        upload(server, payload, "one.pdf")
        run_dir = run_root / document_id
        persisted_request = read_run_request(run_request_path(run_dir))
        ready = read_run_job(run_job_path(run_dir))
        started_at = ready.created_at
        running = RunJob.model_validate(
            {
                **ready.model_dump(),
                "state": JobState.RUNNING,
                "generation": 1,
                "started_at": started_at,
                "owner_pid": os.getpid(),
                "message": "fixture worker is active",
            }
        )
        write_run_job(run_job_path(run_dir), running)
        encoded = persisted_request.model_dump_json().encode("utf-8")
        status, _, body = request(
            server,
            f"/api/runs/{document_id}/request",
            method="PUT",
            body=encoded,
            headers={**json_headers, "Content-Length": str(len(encoded))},
        )

    assert status == 409
    assert json.loads(body)["ok"] is False
    assert read_run_request(run_request_path(run_dir)) == persisted_request
    assert read_run_job(run_job_path(run_dir)) == running


def test_source_previews_are_bounded_cached_and_range_checked(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf()
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "three.pdf")
        first = request(server, f"/api/runs/{document_id}/preview/0")
        thumb = request(server, f"/api/runs/{document_id}/preview/0?size=thumb")
        last = request(server, f"/api/runs/{document_id}/preview/2")
        outside = request(server, f"/api/runs/{document_id}/preview/9")
        malformed = request(server, f"/api/runs/{document_id}/preview/-1")
        unsupported = request(
            server, f"/api/runs/{document_id}/preview/0?size=enormous"
        )

    cached = run_root / document_id / web_app.PREVIEW_DIRNAME
    assert first[0] == 200
    assert first[1]["content-type"] == "image/png"
    assert first[1]["cache-control"] == "public, max-age=31536000, immutable"
    assert first[2].startswith(b"\x89PNG\r\n")
    assert thumb[0] == 200
    assert len(thumb[2]) < len(first[2])
    assert Image.open(BytesIO(thumb[2])).size <= web_app.PREVIEW_SIZES["thumb"]
    assert Image.open(BytesIO(first[2])).size <= web_app.PREVIEW_SIZES["page"]
    assert last[0] == 200
    assert outside[0] == 404
    assert outside[1]["content-type"].startswith("text/plain")
    assert malformed[0] == 404
    assert unsupported[0] == 404
    assert sorted(path.name for path in cached.iterdir()) == [
        "page-0001.png",
        "page-0001.thumb.png",
        "page-0003.png",
    ]
    assert (cached / "page-0001.png").read_bytes() == first[2]
    assert (cached / "page-0001.thumb.png").read_bytes() == thumb[2]


def test_artifacts_stay_confined_to_their_run(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    secret = tmp_path / "outside.json"
    secret.write_text('{"secret": true}', encoding="utf-8")

    with running_server(run_root) as server:
        upload(server, payload, "one.pdf")
        allowed = request(
            server,
            f"/api/runs/{document_id}/artifact/full-book/run.request.json",
        )
        traversal = request(
            server,
            f"/api/runs/{document_id}/artifact/%2e%2e/%2e%2e/outside.json",
        )
        absolute = request(server, f"/api/runs/{document_id}/artifact/%2Fetc%2Fpasswd")
        unknown_run = request(server, f"/api/runs/{'d' * 64}")

    assert allowed[0] == 200
    assert allowed[1]["content-type"] == "application/json"
    assert json.loads(allowed[2])["document_id"] == document_id
    assert traversal[0] == 404
    assert absolute[0] == 404
    assert unknown_run[0] == 404
    unknown = json.loads(unknown_run[2])
    assert unknown["ok"] is False
    assert str(tmp_path) not in unknown["error"]


def test_actions_reach_the_coordinator_and_map_state_conflicts(
    tmp_path: Path,
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    coordinator = FakeCoordinator()

    with running_server(run_root, coordinator=coordinator) as server:
        upload(server, payload, "one.pdf")
        started = request(server, f"/api/runs/{document_id}/start", method="POST")
        stopped = request(server, f"/api/runs/{document_id}/stop", method="POST")
        conflict = request(server, f"/api/runs/{document_id}/stop", method="POST")
        resumed = request(server, f"/api/runs/{document_id}/resume", method="POST")
        retried = request(server, f"/api/runs/{document_id}/retry", method="POST")
        progress = request(server, f"/api/runs/{document_id}/progress")
        wrong_method = request(server, f"/api/runs/{document_id}/start")
        missing = request(server, f"/api/runs/{'e' * 64}/start", method="POST")

    assert [call[0] for call in coordinator.calls] == [
        "start",
        "stop",
        "stop",
        "resume",
        "retry",
    ]
    assert coordinator.calls[0] == ("start", document_id)
    assert started[0] == 200
    body = json.loads(started[2])
    assert body["ok"] is True
    assert body["job"]["state"] == "running"
    assert body["progress"]["job"]["state"] == "running"
    assert stopped[0] == 200
    assert conflict[0] == 409
    assert json.loads(conflict[2])["ok"] is False
    assert resumed[0] == 200
    assert retried[0] == 200
    assert json.loads(progress[2])["progress"]["job"]["state"] == "running"
    assert wrong_method[0] == 405
    assert wrong_method[1]["allow"] == "POST"
    assert missing[0] == 404
    assert coordinator.shutdown_count == 1


def test_progress_failure_details_redact_the_run_root(tmp_path: Path) -> None:
    class FailingCoordinator(FakeCoordinator):
        def progress(self, run_dir: Path) -> FakeProgress:
            return FakeProgress(
                job={"state": "failed"},
                pages=[
                    {
                        "page_index": 0,
                        "state": "failed",
                        "stage": "translate",
                        "detail": f"OSError: {run_dir}/pages/p0001/private.json",
                    }
                ],
            )

    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    coordinator = FailingCoordinator()

    with running_server(run_root, coordinator=coordinator) as server:
        upload(server, payload, "one.pdf")
        view = request(server, f"/api/runs/{document_id}")
        progress = request(server, f"/api/runs/{document_id}/progress")

    assert view[0] == 200
    assert str(run_root) not in view[2].decode("utf-8")
    assert progress[0] == 200
    decoded = progress[2].decode("utf-8")
    assert str(run_root) not in decoded
    assert "pages/p0001/private.json" in decoded


def test_review_queue_route_never_exposes_the_run_root(
    tmp_path: Path, monkeypatch: Any
) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()
    queue = SimpleNamespace(
        status="clear",
        include_informational=False,
        page_count=1,
        reviewed_pages=(),
        items=(),
        counts=SimpleNamespace(
            by_priority=dict.fromkeys(ReviewPriority, 0),
            by_category={},
        ),
        ledger=SimpleNamespace(artifact="full_book.ledger.json"),
        report=None,
        document_id=document_id,
        generated_at=datetime(2026, 8, 17, 12, 0, tzinfo=UTC),
    )
    monkeypatch.setattr(web_app, "build_review_queue", lambda *_args, **_kwargs: queue)
    monkeypatch.setattr(web_app, "write_review_queue", lambda *_args, **_kwargs: True)

    with running_server(run_root) as server:
        upload(server, payload, "one.pdf")
        response = request(
            server, f"/api/runs/{document_id}/review-queue", method="POST"
        )

    assert response[0] == 200
    body = json.loads(response[2])
    assert body["queue"]["queue"] == "full-book/review-queue.json"
    assert str(run_root) not in response[2].decode("utf-8")
    assert str(tmp_path) not in response[2].decode("utf-8")


def test_review_editor_is_mounted_inside_each_run(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    payload = build_pdf(1)
    document_id = hashlib.sha256(payload).hexdigest()

    with running_server(run_root) as server:
        upload(server, payload, "one.pdf")
        page = request(server, f"/runs/{document_id}/review")
        review = request(server, f"/runs/{document_id}/api/review")
        state = request(server, f"/runs/{document_id}/api/state")
        missing = request(server, f"/runs/{'f' * 64}/review")
        unknown_route = request(server, f"/runs/{document_id}/nope")

    assert page[0] == 200
    assert page[1]["content-type"].startswith("text/html")
    assert page[1]["cache-control"] == "no-store"
    assert f'var base="/runs/{document_id}"' in page[2].decode("utf-8")
    assert b"Origami translation editor" in page[2]
    # A freshly imported run has no canonical review queue yet: the mounted
    # route must reach the strict editor and report that, never 404.
    assert review[0] == 422
    assert review[1]["content-type"].startswith("application/json")
    assert "review queue" in json.loads(review[2])["error"]
    assert state[0] == 200
    assert json.loads(state[2])["mode"] == "empty"
    assert missing[0] == 404
    assert unknown_route[0] == 404


def test_mounted_review_urls_are_rebased_under_the_run() -> None:
    payload = {
        "pages": [
            {
                "artifacts": {
                    "proof": {
                        "url": "/artifact/full-book/pages/page-0001/proof.pdf",
                        "preview_url": "/preview/full-book/pages/p1/proof.pdf?v=1",
                        "path": "full-book/pages/page-0001/proof.pdf",
                    }
                }
            }
        ],
        "queue_sha256": "a" * 64,
    }

    rebased = web_app._prefixed_urls(payload, "/runs/" + "b" * 64)

    proof = rebased["pages"][0]["artifacts"]["proof"]
    expected = f"/runs/{'b' * 64}/artifact/full-book/pages/page-0001/proof.pdf"
    assert proof["url"] == expected
    assert proof["preview_url"].startswith(f"/runs/{'b' * 64}/preview/")
    assert proof["path"] == "full-book/pages/page-0001/proof.pdf"
    assert rebased["queue_sha256"] == "a" * 64


def test_static_workbench_resources_are_served_flat(tmp_path: Path) -> None:
    with running_server(tmp_path / "runs") as server:
        index = request(server, "/")
        styles = request(server, "/styles.css")
        script = request(server, "/app.js")
        package = request(server, "/__init__.py")
        escape = request(server, "/..%2f..%2fetc%2fpasswd")

    assert index[0] == 200
    assert index[1]["content-type"] == "text/html; charset=utf-8"
    assert index[1]["cache-control"] == "no-store"
    assert b"<!doctype html>" in index[2].lower()
    assert styles[0] == 200
    assert styles[1]["content-type"] == "text/css; charset=utf-8"
    assert script[0] == 200
    assert script[1]["content-type"] == "text/javascript; charset=utf-8"
    assert package[0] == 404
    assert escape[0] == 404


def test_workbench_progress_attention_is_accessible_and_deduplicated(
    tmp_path: Path,
) -> None:
    with running_server(tmp_path / "runs") as server:
        index = request(server, "/")[2]
        styles = request(server, "/styles.css")[2]
        script = request(server, "/app.js")[2]

    assert b'id="run-attention"' in index
    assert b'role="region"' in index
    assert b'aria-labelledby="attention-title"' in index
    assert b'aria-live="polite"' in index
    assert b'id="attention-failure-list"' in index
    assert b"Active work with prior failures" in script
    assert b"const grouped = new Map();" in script
    assert b"if (!grouped.has(detail))" in script
    assert b"formatPageRanges(group.pages)" in script
    assert b"text(detail, group.detail);" in script
    assert b"element.textContent = value" in script
    assert b'.run-attention[data-state="running-with-failures"]' in styles


def test_workbench_names_every_outbound_price_ceiling(tmp_path: Path) -> None:
    with running_server(tmp_path / "runs") as server:
        index = request(server, "/")[2]
        script = request(server, "/app.js")[2]

    assert b"OpenRouter request price ceilings" in index
    assert b"provider.max_price" in index
    assert b"no routing cap is hidden" in index
    assert b"Use this explicit ceiling" in script
    assert b"workflow.translation_price_policy" in script
    assert b"workflow.review_price_policy" in script
    assert b"workflow.fallback_price_policy" in script


def test_upload_labels_are_reduced_to_safe_display_names() -> None:
    assert web_app.uploaded_source_label(None) == "upload.pdf"
    assert web_app.uploaded_source_label("") == "upload.pdf"
    assert web_app.uploaded_source_label("../../etc/passwd") == "passwd"
    assert web_app.uploaded_source_label("C:%5CUsers%5Cbook.pdf") == "book.pdf"
    assert web_app.uploaded_source_label("%E6%9C%AC.pdf") == "本.pdf"
    assert web_app.uploaded_source_label("bad%ZZname.pdf") == "bad%ZZname.pdf"
    assert web_app.uploaded_source_label("a%00b.pdf") == "ab.pdf"
    assert web_app.uploaded_source_label(".") == "upload.pdf"
    assert len(web_app.uploaded_source_label("n" * 400)) == 255


def test_serve_command_reports_its_loopback_workbench(
    tmp_path: Path, monkeypatch: Any
) -> None:
    created: dict[str, Any] = {}
    opened: list[str] = []

    class DummyServer:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_: object) -> None:
            created["closed"] = True

        def serve_forever(self) -> None:
            created["served"] = True
            raise KeyboardInterrupt

    def fake_create(run_root: Any, port: int) -> DummyServer:
        created["run_root"] = Path(run_root)
        created["port"] = port
        return DummyServer()

    monkeypatch.setattr(cli_module, "create_app_server", fake_create)
    monkeypatch.setattr(
        cli_module.webbrowser, "open", lambda url, **_: opened.append(url)
    )

    result = CliRunner().invoke(
        cli_module.app,
        ["serve", "--run-root", str(tmp_path / "runs"), "--port", "8123"],
    )

    assert result.exit_code == 0, result.output
    assert "http://127.0.0.1:8123/" in result.output
    assert "Workbench stopped." in result.output
    assert created["port"] == 8123
    assert created["run_root"] == tmp_path / "runs"
    assert created["closed"] is True
    assert opened == ["http://127.0.0.1:8123/"]
