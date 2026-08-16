from __future__ import annotations

import http.client
import json
import threading
from datetime import UTC, datetime
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from pypdf import PdfWriter
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
from origami_pdf.dashboard import (
    build_run_state,
    create_run_server,
    resolve_artifact_path,
)
from origami_pdf.progress import (
    PageProgress,
    PageProgressState,
    RunProgress,
    RunProgressState,
    write_progress,
)

ACCEPTED_RUN = Path(
    "runs/7d201977239a1e2f7cece383bf507c7b407c0025041c34435ef61c070db745b3"
)

DOCUMENT_ID = "7" * 64


class DashboardParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.external_scripts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.add(str(values["id"]))
        if tag == "script" and values.get("src"):
            self.external_scripts.append(str(values["src"]))


def write_blank_pdf(path: Path, pages: int = 1) -> None:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=300)
    with path.open("wb") as stream:
        writer.write(stream)


def write_historical_run(root: Path, *, malformed_page_audit: bool = False) -> None:
    packet_dir = root / "packet"
    packet_dir.mkdir(parents=True)
    write_blank_pdf(packet_dir / "packet.source-reference.pdf", pages=7)
    pages: list[dict[str, Any]] = []
    for position, page_index in enumerate((0, 8, 9, 12, 73, 80, 111)):
        bundle = packet_dir / "pages" / f"page-{page_index + 1:04d}"
        bundle.mkdir(parents=True)
        proof = bundle / "proof.pdf"
        write_blank_pdf(proof)
        audit_path = bundle / "audit.json"
        audit: dict[str, Any] | None = {
            "status": "pass",
            "checks": [
                {
                    "name": "readability",
                    "status": "pass",
                    "blocking": True,
                    "message": "readable",
                }
            ],
        }
        if malformed_page_audit and position == 2:
            audit = None
            audit_path.write_text("{partial", encoding="utf-8")
        else:
            audit_path.write_text(json.dumps(audit), encoding="utf-8")
        page: dict[str, Any] = {
            "page_index": page_index,
            "status": "pass",
            "output_pdf": str(proof),
            "proof_artifact_json": str(audit_path),
            "dispositions": [
                {"page_index": page_index, "region_id": "r1", "disposition": "translated"},
                {"page_index": page_index, "region_id": "r2", "disposition": "preserved"},
            ],
        }
        if audit is not None:
            page["audit"] = audit
        pages.append(page)
    checks = [
        {
            "name": f"check-{index}",
            "status": "pass",
            "blocking": True,
            "message": "passed",
        }
        for index in range(15)
    ]
    (packet_dir / "packet.audit.json").write_text(
        json.dumps(
            {
                "document_id": DOCUMENT_ID,
                "reviewer": '<script id="injected">alert(1)</script>',
                "status": "pass",
                "source_reference_pdf": str(packet_dir / "packet.source-reference.pdf"),
                "pages": pages,
                "checks": checks,
            }
        ),
        encoding="utf-8",
    )


def request(server: Any, path: str) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request("GET", path)
    response = connection.getresponse()
    body = response.read()
    headers = {name.lower(): value for name, value in response.getheaders()}
    connection.close()
    return response.status, headers, body


def test_historical_packet_synthesizes_seven_completed_pages(tmp_path: Path) -> None:
    write_historical_run(tmp_path)

    state = build_run_state(tmp_path)

    assert state["mode"] == "historical"
    assert state["status"] == "complete"
    assert [page["page_index"] for page in state["pages"]] == [0, 8, 9, 12, 73, 80, 111]
    assert {page["state"] for page in state["pages"]} == {"complete"}
    assert state["checks"] == {"passed": 15, "total": 15, "failed": []}
    first = state["pages"][0]
    assert first["artifacts"]["source"]["pdf_page"] == 1
    assert first["artifacts"]["output"]["path"].endswith("page-0001/proof.pdf")
    assert first["disposition_counts"] == {"preserved": 1, "translated": 1}


def test_current_accepted_run_is_immediately_inspectable() -> None:
    state = build_run_state(ACCEPTED_RUN)

    assert state["mode"] == "historical"
    assert [page["page_number"] for page in state["pages"]] == [
        1,
        9,
        10,
        13,
        74,
        81,
        112,
    ]
    assert state["progress"] == {"complete": 7, "total": 7}
    assert state["checks"]["passed"] == state["checks"]["total"] == 15
    assert all(page["artifacts"]["output"] for page in state["pages"])
    assert all(page["artifacts"]["source"] for page in state["pages"])
    assert all(
        page["artifacts"]["source"]["preview_url"].startswith("/preview/")
        for page in state["pages"]
    )
    assert all(
        page["artifacts"]["output"]["preview_url"].startswith("/preview/")
        for page in state["pages"]
    )


def test_live_progress_distinguishes_all_active_page_states(tmp_path: Path) -> None:
    packet_dir = tmp_path / "packet"
    packet_dir.mkdir()
    audit_path = packet_dir / "pages" / "page-0003" / "audit.json"
    audit_path.parent.mkdir(parents=True)
    audit_path.write_text(
        json.dumps(
            {
                "audit": {
                    "status": "fail",
                    "checks": [
                        {
                            "name": "raster_japanese_residue",
                            "status": "fail",
                            "blocking": True,
                            "message": "Japanese residue remains",
                        }
                    ],
                },
                "dispositions": [
                    {"region_id": "r1", "disposition": "translated"}
                ],
            }
        ),
        encoding="utf-8",
    )
    now = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    progress = RunProgress(
        document_id=DOCUMENT_ID,
        status=RunProgressState.RUNNING,
        stage="rendering page 2",
        started_at=now,
        updated_at=now,
        pages=(
            PageProgress(page_index=0, state=PageProgressState.PENDING, stage="queued", updated_at=now),
            PageProgress(page_index=1, state=PageProgressState.RUNNING, stage="typesetting", updated_at=now),
            PageProgress(
                page_index=2,
                state=PageProgressState.NEEDS_REVIEW,
                stage="audit failed",
                updated_at=now,
                audit_artifact="pages/page-0003/audit.json",
            ),
            PageProgress(page_index=3, state=PageProgressState.FAILED, stage="page failed", updated_at=now, error="renderer stopped"),
        ),
    )
    write_progress(packet_dir / "progress.json", progress)

    state = build_run_state(tmp_path)

    assert state["mode"] == "live"
    assert [page["state"] for page in state["pages"]] == [
        "pending",
        "running",
        "needs_review",
        "failed",
    ]
    assert state["pages"][3]["error"] == "renderer stopped"
    assert state["pages"][2]["audit_failures"][0]["name"] == "raster_japanese_residue"
    assert state["pages"][2]["disposition_counts"] == {"translated": 1}


def test_malformed_live_and_page_json_fall_back_without_crashing(tmp_path: Path) -> None:
    write_historical_run(tmp_path, malformed_page_audit=True)
    (tmp_path / "packet" / "progress.json").write_text("{incomplete", encoding="utf-8")

    state = build_run_state(tmp_path)

    assert state["mode"] == "historical"
    assert len(state["pages"]) == 7
    assert any("progress artifact is unavailable" in warning for warning in state["warnings"])
    assert any("page 10 audit is unavailable" in warning for warning in state["warnings"])


def test_artifact_resolution_rejects_traversal_absolute_and_symlink_escape(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    inside = run / "proof.pdf"
    inside.write_bytes(b"pdf")
    outside = tmp_path / "outside.pdf"
    outside.write_bytes(b"outside")
    (run / "linked.pdf").symlink_to(outside)

    assert resolve_artifact_path(run, "proof.pdf") == inside
    assert resolve_artifact_path(run, "%70roof.pdf") == inside
    for unsafe in ("../outside.pdf", "%2e%2e/outside.pdf", str(outside), "linked.pdf"):
        try:
            resolve_artifact_path(run, unsafe)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unsafe artifact path was accepted: {unsafe}")


def test_http_routes_headers_and_dashboard_dom_contract(tmp_path: Path) -> None:
    write_historical_run(tmp_path)
    server = create_run_server(tmp_path, 0)
    assert server.server_address[0] == "127.0.0.1"
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        status, headers, html = request(server, "/")
        assert status == 200
        assert headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'self'" in headers["content-security-policy"]
        assert headers["cache-control"] == "no-store"
        parser = DashboardParser()
        parser.feed(html.decode("utf-8"))
        assert {"page-rail", "refresh-toggle", "source-viewer", "output-viewer"} <= parser.ids
        assert parser.external_scripts == []
        assert b'<script id="injected">' not in html

        status, headers, body = request(server, "/api/state")
        assert status == 200
        assert headers["content-type"].startswith("application/json")
        assert "no-store" in headers["cache-control"]
        state = json.loads(body)
        assert len(state["pages"]) == 7
        output_preview = state["pages"][0]["artifacts"]["output"]["preview_url"]
        source_preview = state["pages"][0]["artifacts"]["source"]["preview_url"]

        status, headers, preview = request(server, output_preview)
        assert status == 200
        assert headers["content-type"] == "image/png"
        assert "immutable" in headers["cache-control"]
        with Image.open(BytesIO(preview)) as image:
            image.load()
            assert image.format == "PNG"
            assert image.width <= 1201
            assert image.height <= 1601
        assert not list(tmp_path.rglob("*.png"))
        assert request(server, source_preview)[0] == 404
        assert request(
            server, output_preview.replace("?v=", "?v=stale-", 1)
        )[0] == 404

        status, headers, body = request(
            server, "/artifact/packet/pages/page-0001/proof.pdf"
        )
        assert status == 200
        assert headers["content-type"] == "application/pdf"
        assert "immutable" in headers["cache-control"]
        assert body.startswith(b"%PDF")

        assert request(server, "/artifact/%2e%2e/outside.pdf")[0] == 404
        assert request(server, "/artifact/packet/packet.report.html")[0] == 404
        assert request(server, "/missing")[0] == 404

        oversized = tmp_path / "oversized.pdf"
        with oversized.open("wb") as stream:
            stream.truncate(32 * 1024 * 1024 + 1)
        metadata = oversized.stat()
        oversized_preview = (
            "/preview/oversized.pdf"
            f"?v={metadata.st_mtime_ns:x}-{metadata.st_size:x}"
        )
        assert request(server, oversized_preview)[0] == 404
        assert request(server, "/preview/%2e%2e/outside.pdf?v=anything")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_serve_run_cli_uses_fixed_loopback_dashboard(
    tmp_path: Path, monkeypatch: Any
) -> None:
    seen: dict[str, Any] = {}

    def fake_serve(run_dir: Path, port: int) -> None:
        seen.update(run_dir=run_dir, port=port)

    monkeypatch.setattr(cli_module, "serve_run", fake_serve)
    result = CliRunner().invoke(
        cli_module.app, ["serve-run", str(tmp_path), "--port", "8765"]
    )

    assert result.exit_code == 0
    assert seen == {"run_dir": tmp_path, "port": 8765}
    assert "http://127.0.0.1:8765/" in result.output
