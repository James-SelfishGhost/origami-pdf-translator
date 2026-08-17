from __future__ import annotations

import hashlib
import http.client
import json
import threading
from datetime import UTC, datetime
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import BaseModel
from pypdf import PdfWriter
from typer.testing import CliRunner

import origami_pdf.cli as cli_module
import origami_pdf.dashboard as dashboard_module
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
from origami_pdf.review_rerun import (
    ReviewRerunArtifact,
    ReviewRerunBusy,
    ReviewRerunConflict,
    ReviewRerunUnavailable,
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
                {
                    "page_index": page_index,
                    "region_id": "r1",
                    "disposition": "translated",
                },
                {
                    "page_index": page_index,
                    "region_id": "r2",
                    "disposition": "preserved",
                },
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


def write_current_book_audit_run(root: Path) -> dict[str, Path]:
    full_book = root / "full-book"
    page_dir = full_book / "pages" / "page-0001"
    page_dir.mkdir(parents=True)
    write_blank_pdf(full_book / "book.source-reference.pdf")

    decision_path = full_book / "book.decision.json"
    decision_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "document_id": DOCUMENT_ID,
                "reviewer": "reviewer",
                "reviewed_at": "2026-08-16T12:00:00Z",
                "page_indexes": [0],
            }
        ),
        encoding="utf-8",
    )
    proof_pdf = page_dir / "proof.pdf"
    proof_pdf.write_bytes(b"%PDF-1.7 current page proof")
    proof_audit = {
        "status": "pass",
        "checks": [
            {
                "name": "page-proof",
                "status": "pass",
                "blocking": True,
                "message": "current proof passed",
            }
        ],
    }
    proof_json = page_dir / "audit.json"
    proof_json.write_text(json.dumps({"audit": proof_audit}), encoding="utf-8")
    page_result = {
        "page_index": 0,
        "status": "pass",
        "source_image": "pages/p0001/source-300dpi.png",
        "proof_artifact_json": proof_json.relative_to(root).as_posix(),
        "output_pdf": proof_pdf.relative_to(root).as_posix(),
        "output_pdf_sha256": hashlib.sha256(proof_pdf.read_bytes()).hexdigest(),
        "audit": proof_audit,
    }
    evidence_path = page_dir / "page.evidence.json"
    evidence_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "document_id": DOCUMENT_ID,
                "page_index": 0,
                "status": "pass",
                "result": page_result,
            }
        ),
        encoding="utf-8",
    )
    ledger_path = root / "full_book.ledger.json"
    ledger_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "spec": {"document_id": DOCUMENT_ID},
                "pages": [
                    {
                        "page_index": 0,
                        "stages": [
                            {
                                "stage": "proof",
                                "state": "complete",
                                "output_artifact": evidence_path.relative_to(
                                    root
                                ).as_posix(),
                                "output_sha256": hashlib.sha256(
                                    evidence_path.read_bytes()
                                ).hexdigest(),
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    now = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    write_progress(
        root / "progress.json",
        RunProgress(
            document_id=DOCUMENT_ID,
            status=RunProgressState.NEEDS_REVIEW,
            stage="live page evidence requires review",
            started_at=now,
            updated_at=now,
            pages=(
                PageProgress(
                    page_index=0,
                    state=PageProgressState.NEEDS_REVIEW,
                    stage="live proof evidence",
                    updated_at=now,
                    output_artifact=evidence_path.relative_to(root).as_posix(),
                ),
            ),
            result_artifact="full-book/book.audit.json",
        ),
    )
    audit_path = full_book / "book.audit.json"
    audit_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "document_id": DOCUMENT_ID,
                "decision_sha256": hashlib.sha256(
                    decision_path.read_bytes()
                ).hexdigest(),
                "status": "pass",
                "page_indexes": [0],
                "pages": [page_result],
                "checks": [
                    {
                        "name": "full-book-current",
                        "status": "pass",
                        "blocking": True,
                        "message": "current aggregate passed",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return {
        "audit": audit_path,
        "decision": decision_path,
        "evidence": evidence_path,
        "ledger": ledger_path,
        "proof": proof_pdf,
    }


def request(
    server: Any,
    path: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    response_body = response.read()
    response_headers = {name.lower(): value for name, value in response.getheaders()}
    connection.close()
    return response.status, response_headers, response_body


def test_current_full_book_audit_remains_authoritative(tmp_path: Path) -> None:
    write_current_book_audit_run(tmp_path)

    state = build_run_state(tmp_path)

    assert state["mode"] == "live"
    assert state["status"] == "needs_review"
    assert state["checks"] == {"passed": 1, "total": 1, "failed": []}
    assert state["pages"][0]["stage"] == "live proof evidence"
    assert not any("full-book audit is stale" in item for item in state["warnings"])


def test_changed_book_inputs_exclude_stale_passing_audit(tmp_path: Path) -> None:
    mutation_reasons: dict[str, str] = {}
    mutations = (
        "decision",
        "proof",
        "ledger",
        "ledgerless_decision",
        "ledgerless_evidence",
        "ledgerless_proof_audit",
    )
    for mutation in mutations:
        root = tmp_path / mutation
        paths = write_current_book_audit_run(root)
        if mutation.startswith("ledgerless_"):
            paths["ledger"].unlink()
        if mutation in {"decision", "ledgerless_decision"}:
            paths["decision"].write_text('{"changed":"decision"}', encoding="utf-8")
        elif mutation == "proof":
            paths["proof"].write_bytes(b"%PDF-1.7 changed page proof")
        elif mutation == "ledger":
            ledger = json.loads(paths["ledger"].read_text(encoding="utf-8"))
            ledger["pages"][0]["stages"][0]["output_sha256"] = "0" * 64
            paths["ledger"].write_text(json.dumps(ledger), encoding="utf-8")
        elif mutation == "ledgerless_evidence":
            evidence = json.loads(paths["evidence"].read_text(encoding="utf-8"))
            evidence["result"]["status"] = "fail"
            paths["evidence"].write_text(json.dumps(evidence), encoding="utf-8")
        else:
            proof_audit_path = root / "full-book" / "pages" / "page-0001" / "audit.json"
            proof_audit_path.write_text(
                '{"audit":{"status":"fail","checks":[]}}', encoding="utf-8"
            )

        state = build_run_state(root)

        assert state["mode"] == "live"
        assert state["status"] == "needs_review"
        assert state["stage"] == "live page evidence requires review"
        assert state["checks"] == {"passed": 0, "total": 0, "failed": []}
        assert state["pages"][0]["stage"] == "live proof evidence"
        stale = [
            item for item in state["warnings"] if "full-book audit is stale" in item
        ]
        assert len(stale) == 1
        assert "excluded from current checks" in stale[0]
        assert "projecting live ledger/page evidence" in stale[0]
        mutation_reasons[mutation] = stale[0]

    assert "book decision" in mutation_reasons["decision"]
    assert "proof PDF" in mutation_reasons["proof"]
    assert "ledger" in mutation_reasons["ledger"]
    assert "book decision" in mutation_reasons["ledgerless_decision"]
    assert "page 1 proof changed" in mutation_reasons["ledgerless_evidence"]
    assert "page 1 proof audit changed" in mutation_reasons["ledgerless_proof_audit"]


def test_missing_full_book_audit_keeps_existing_fallback_behavior(
    tmp_path: Path,
) -> None:
    paths = write_current_book_audit_run(tmp_path)
    paths["audit"].unlink()

    state = build_run_state(tmp_path)

    assert state["mode"] == "live"
    assert state["status"] == "needs_review"
    assert state["checks"] == {"passed": 0, "total": 0, "failed": []}
    assert state["pages"][0]["stage"] == "live proof evidence"
    assert state["warnings"] == [
        "progress result artifact is missing or outside the run"
    ]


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


def test_current_full_book_run_is_immediately_inspectable(tmp_path: Path) -> None:
    full_book_dir = tmp_path / "full-book"
    full_book_dir.mkdir()
    write_blank_pdf(full_book_dir / "book.source-reference.pdf", pages=114)
    now = datetime(2026, 8, 16, 12, 0, tzinfo=UTC)
    pages: list[PageProgress] = []
    for page_index in range(114):
        evidence_path = (
            full_book_dir
            / "pages"
            / f"page-{page_index + 1:04d}"
            / "page.evidence.json"
        )
        evidence_path.parent.mkdir(parents=True)
        evidence_path.write_text(
            json.dumps({"page_index": page_index}), encoding="utf-8"
        )
        pages.append(
            PageProgress(
                page_index=page_index,
                state=PageProgressState.NEEDS_REVIEW,
                stage=f"page {page_index + 1} proof awaiting review",
                updated_at=now,
                output_artifact=evidence_path.relative_to(tmp_path).as_posix(),
            )
        )
    write_progress(
        tmp_path / "progress.json",
        RunProgress(
            document_id=DOCUMENT_ID,
            status=RunProgressState.NEEDS_REVIEW,
            stage="review required",
            started_at=now,
            updated_at=now,
            pages=tuple(pages),
        ),
    )

    state = build_run_state(tmp_path)

    assert state["mode"] == "live"
    assert state["status"] == "needs_review"
    assert [page["page_number"] for page in state["pages"]] == list(range(1, 115))
    assert state["progress"]["total"] == len(state["pages"]) == 114
    assert state["progress"]["complete"] == sum(
        page["state"] == "complete" for page in state["pages"]
    )
    assert state["checks"] == {"passed": 0, "total": 0, "failed": []}
    assert state["warnings"] == []
    assert all(page["artifacts"]["output"] for page in state["pages"])
    assert all(page["artifacts"]["source"] for page in state["pages"])
    assert [page["artifacts"]["source"]["pdf_page"] for page in state["pages"]] == list(
        range(1, 115)
    )
    assert all(
        page["artifacts"]["source"]["preview_url"].startswith("/preview/")
        for page in state["pages"]
    )
    assert len({page["artifacts"]["output"]["path"] for page in state["pages"]}) == 114
    assert all(
        page["artifacts"]["output"]["url"].startswith("/artifact/")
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
                "dispositions": [{"region_id": "r1", "disposition": "translated"}],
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
            PageProgress(
                page_index=0,
                state=PageProgressState.PENDING,
                stage="queued",
                updated_at=now,
            ),
            PageProgress(
                page_index=1,
                state=PageProgressState.RUNNING,
                stage="typesetting",
                updated_at=now,
            ),
            PageProgress(
                page_index=2,
                state=PageProgressState.NEEDS_REVIEW,
                stage="audit failed",
                updated_at=now,
                audit_artifact="pages/page-0003/audit.json",
            ),
            PageProgress(
                page_index=3,
                state=PageProgressState.FAILED,
                stage="page failed",
                updated_at=now,
                error="renderer stopped",
            ),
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


def test_malformed_live_and_page_json_fall_back_without_crashing(
    tmp_path: Path,
) -> None:
    write_historical_run(tmp_path, malformed_page_audit=True)
    (tmp_path / "packet" / "progress.json").write_text("{incomplete", encoding="utf-8")

    state = build_run_state(tmp_path)

    assert state["mode"] == "historical"
    assert len(state["pages"]) == 7
    assert any(
        "progress artifact is unavailable" in warning for warning in state["warnings"]
    )
    assert any(
        "page 10 audit is unavailable" in warning for warning in state["warnings"]
    )


def test_artifact_resolution_rejects_traversal_absolute_and_symlink_escape(
    tmp_path: Path,
) -> None:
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
        assert {
            "page-rail",
            "refresh-toggle",
            "source-viewer",
            "output-viewer",
            "rerun-form",
            "rerun-combination",
            "rerun-network-warning",
            "rerun-config-status",
            "rerun-pins",
            "rerun-last-record",
            "rerun-status",
        } <= parser.ids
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
        assert request(server, output_preview.replace("?v=", "?v=stale-", 1))[0] == 404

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
            f"/preview/oversized.pdf?v={metadata.st_mtime_ns:x}-{metadata.st_size:x}"
        )
        assert request(server, oversized_preview)[0] == 404
        assert request(server, "/preview/%2e%2e/outside.pdf?v=anything")[0] == 404
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_review_get_routes_parse_zero_based_pages_and_handle_methods(
    tmp_path: Path, monkeypatch: Any
) -> None:
    requested_pages: list[int | None] = []

    def fake_build_review_state(
        run_dir: Path, page_index: int | None = None
    ) -> dict[str, Any]:
        assert run_dir == tmp_path.resolve()
        requested_pages.append(page_index)
        if page_index == 9:
            raise IndexError("page index 9 is not present")
        return {"schema_version": 1, "selected_page_index": page_index}

    monkeypatch.setattr(
        dashboard_module.review_editor,
        "build_review_state",
        fake_build_review_state,
    )
    server = create_run_server(tmp_path, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        status, headers, body = request(server, "/api/review")
        assert status == 200
        assert json.loads(body)["selected_page_index"] is None
        assert headers["content-type"].startswith("application/json")
        assert "no-store" in headers["cache-control"]

        status, headers, body = request(server, "/api/review/pages/0")
        assert status == 200
        assert json.loads(body)["selected_page_index"] == 0
        assert requested_pages[-1] == 0

        status, headers, body = request(server, "/api/review/pages/0", method="HEAD")
        assert status == 200
        assert body == b""
        assert int(headers["content-length"]) > 0

        for path in (
            "/api/review/pages/-1",
            "/api/review/pages/not-a-page",
            "/api/review/pages/0/",
            "/api/review/pages/9",
            "/api/review/missing",
        ):
            status, headers, body = request(server, path)
            assert status == 404
            assert headers["content-type"].startswith("application/json")
            assert "no-store" in headers["cache-control"]
            assert json.loads(body)["error"]

        status, headers, _ = request(
            server, "/api/review/pages/0/revision", method="GET"
        )
        assert status == 405
        assert headers["allow"] == "PUT"
        status, headers, _ = request(server, "/api/review", method="POST")
        assert status == 405
        assert headers["allow"] == "GET, HEAD"
        status, headers, _ = request(server, "/api/review", method="PUT")
        assert status == 405
        assert headers["allow"] == "GET, HEAD"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def test_review_put_routes_bound_json_and_map_editor_failures(
    tmp_path: Path, monkeypatch: Any
) -> None:
    immutable_paths = (
        tmp_path / "source.pdf",
        tmp_path / "rendered" / "page-0001" / "source.pdf",
        tmp_path / "ocr" / "p0001.json",
        tmp_path / "full-book" / "book.audit.json",
        tmp_path / "full-book" / "final.pdf",
    )
    for position, path in enumerate(immutable_paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"immutable-{position}".encode())
    immutable_before = {path: path.read_bytes() for path in immutable_paths}
    calls: list[tuple[str, int | None, object]] = []

    def success(
        name: str, run_dir: Path, envelope: object, page_index: int | None = None
    ) -> dict[str, Any]:
        assert run_dir == tmp_path.resolve()
        calls.append((name, page_index, envelope))
        destination = tmp_path / "full-book" / "review" / "p0001.revisions.json"
        if name == "revision":
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text('{"saved":true}\n', encoding="utf-8")
        return {
            "artifact": envelope,
            "artifact_sha256": "a" * 64,
            "path": str(destination.relative_to(tmp_path)),
        }

    monkeypatch.setattr(
        dashboard_module.review_editor,
        "put_translation_revision",
        lambda run_dir, page_index, envelope: success(
            "revision", run_dir, envelope, page_index
        ),
    )
    monkeypatch.setattr(
        dashboard_module.review_editor,
        "put_book_decision",
        lambda run_dir, envelope: success("book-decision", run_dir, envelope),
    )
    monkeypatch.setattr(
        dashboard_module.review_editor,
        "put_glossary",
        lambda run_dir, envelope: success("glossary", run_dir, envelope),
    )
    monkeypatch.setattr(
        dashboard_module.review_editor,
        "put_review_decisions",
        lambda run_dir, envelope: success("decisions", run_dir, envelope),
    )

    envelope = {"expected_sha256": None, "artifact": {"reviewer": "human"}}
    encoded = json.dumps(envelope).encode()
    json_headers = {"Content-Type": "application/json; charset=utf-8"}
    server = create_run_server(tmp_path, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        routes = (
            ("/api/review/pages/0/revision", "revision", 0),
            ("/api/review/book-decision", "book-decision", None),
            ("/api/review/glossary", "glossary", None),
            ("/api/review/decisions", "decisions", None),
        )
        for path, operation, page_index in routes:
            status, headers, body = request(
                server,
                path,
                method="PUT",
                body=encoded,
                headers=json_headers,
            )
            assert status == 200
            assert headers["content-type"].startswith("application/json")
            assert "no-store" in headers["cache-control"]
            assert json.loads(body)["artifact_sha256"] == "a" * 64
            assert calls[-1] == (operation, page_index, envelope)

        maximum_body = encoded + b" " * (4 * 1024 * 1024 - len(encoded))
        assert (
            request(
                server,
                "/api/review/glossary",
                method="PUT",
                body=maximum_body,
                headers=json_headers,
            )[0]
            == 200
        )

        calls_before_invalid = len(calls)
        invalid_requests = (
            (b"{broken", {"Content-Type": "application/json"}),
            (encoded, {"Content-Type": "text/plain"}),
            (encoded, {}),
        )
        for invalid_body, invalid_headers in invalid_requests:
            status, headers, body = request(
                server,
                "/api/review/glossary",
                method="PUT",
                body=invalid_body,
                headers=invalid_headers,
            )
            assert status == 400
            assert headers["content-type"].startswith("application/json")
            assert "no-store" in headers["cache-control"]
            assert json.loads(body)["error"]
        assert len(calls) == calls_before_invalid

        status, headers, body = request(
            server,
            "/api/review/glossary",
            method="PUT",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(4 * 1024 * 1024 + 1),
            },
        )
        assert status == 400
        assert "no-store" in headers["cache-control"]
        assert json.loads(body)["error"]
        assert len(calls) == calls_before_invalid

        def busy(run_dir: Path, request_envelope: object) -> dict[str, Any]:
            raise dashboard_module.review_editor.ReviewEditorBusy(
                "full-book/rerun/.rerun.lock"
            )

        monkeypatch.setattr(dashboard_module.review_editor, "put_book_decision", busy)
        status, headers, body = request(
            server,
            "/api/review/book-decision",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 423
        assert json.loads(body)["lock"] == "full-book/rerun/.rerun.lock"
        assert "no-store" in headers["cache-control"]

        class Conflict(Exception):
            def __init__(self, current_sha256: str | None) -> None:
                super().__init__("stale artifact precondition")
                self.current_sha256 = current_sha256

        monkeypatch.setattr(
            dashboard_module.review_editor, "ReviewEditorConflict", Conflict
        )

        def conflict(run_dir: Path, request_envelope: object) -> dict[str, Any]:
            raise Conflict("b" * 64)

        monkeypatch.setattr(
            dashboard_module.review_editor, "put_book_decision", conflict
        )
        status, headers, body = request(
            server,
            "/api/review/book-decision",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 409
        assert json.loads(body)["current_sha256"] == "b" * 64
        assert "no-store" in headers["cache-control"]

        class EditorValidationError(Exception):
            pass

        monkeypatch.setattr(
            dashboard_module.review_editor,
            "ReviewEditorValidationError",
            EditorValidationError,
        )

        def invalid(run_dir: Path, request_envelope: object) -> dict[str, Any]:
            raise EditorValidationError("artifact identity does not match route")

        monkeypatch.setattr(dashboard_module.review_editor, "put_glossary", invalid)
        status, headers, body = request(
            server,
            "/api/review/glossary",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 422
        assert json.loads(body)["error"]
        assert "no-store" in headers["cache-control"]

        class RequiredValue(BaseModel):
            value: int

        def pydantic_invalid(run_dir: Path, request_envelope: object) -> dict[str, Any]:
            RequiredValue.model_validate({})
            raise AssertionError("validation unexpectedly succeeded")

        monkeypatch.setattr(
            dashboard_module.review_editor,
            "put_review_decisions",
            pydantic_invalid,
        )
        status, headers, body = request(
            server,
            "/api/review/decisions",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 422
        assert "no-store" in headers["cache-control"]
        assert json.loads(body)["error"]

        def failed(run_dir: Path, request_envelope: object) -> dict[str, Any]:
            raise OSError("disk unavailable")

        monkeypatch.setattr(
            dashboard_module.review_editor, "put_review_decisions", failed
        )
        status, headers, body = request(
            server,
            "/api/review/decisions",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 500
        assert json.loads(body)["error"]
        assert "no-store" in headers["cache-control"]

        def missing_page(
            run_dir: Path, page_index: int, request_envelope: object
        ) -> dict[str, Any]:
            raise IndexError(f"page index {page_index} is not present")

        monkeypatch.setattr(
            dashboard_module.review_editor,
            "put_translation_revision",
            missing_page,
        )
        status, headers, body = request(
            server,
            "/api/review/pages/9/revision",
            method="PUT",
            body=encoded,
            headers=json_headers,
        )
        assert status == 404
        assert "no-store" in headers["cache-control"]
        assert json.loads(body)["error"]

        calls_before_head = len(calls)
        status, headers, body = request(
            server, "/api/review/pages/0/revision", method="HEAD"
        )
        assert status == 405
        assert headers["allow"] == "PUT"
        assert body == b""
        assert len(calls) == calls_before_head
        assert (
            request(
                server,
                "/api/review/pages/-1/revision",
                method="PUT",
                body=encoded,
                headers=json_headers,
            )[0]
            == 404
        )
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)

    assert {path: path.read_bytes() for path in immutable_paths} == immutable_before
    assert (tmp_path / "full-book" / "review" / "p0001.revisions.json").read_text(
        encoding="utf-8"
    ) == '{"saved":true}\n'


def test_page_rerun_post_forwards_strict_request_and_maps_live_conflicts(
    tmp_path: Path, monkeypatch: Any
) -> None:
    calls: list[dict[str, Any]] = []
    required = ReviewRerunArtifact(
        artifact="full-book/review/p0001.revisions.json",
        sha256="d" * 64,
    )

    def fake_run_page_rerun(
        run_dir: Path, page_index: int, envelope: dict[str, Any]
    ) -> dict[str, Any]:
        assert run_dir == tmp_path.resolve()
        assert page_index == 0
        calls.append(envelope)
        if envelope["reviewer"] == "Busy reviewer":
            raise ReviewRerunBusy("rerun is already active", lock_path=".rerun.lock")
        if envelope["reviewer"] == "Stale reviewer":
            raise ReviewRerunConflict(
                {"full_book.ledger.json": "c" * 64},
                required=(required,),
            )
        if envelope["reviewer"] == "Unconfigured reviewer":
            raise ReviewRerunUnavailable(
                "strict semantic review config is missing",
                missing="full-book/review/text-review.config.json",
            )
        return {
            "record": {
                "page_index": page_index,
                "state": "needs_review",
                "detail": "proof audit still requires review",
            },
            "record_sha256": "e" * 64,
            "path": "full-book/rerun/p0001.rerun.json",
        }

    monkeypatch.setattr(
        dashboard_module.review_rerun,
        "run_page_rerun",
        fake_run_page_rerun,
    )
    server = create_run_server(tmp_path, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    strict_request = {
        "schema_version": 1,
        "page_index": 0,
        "reviewer": "Exact reviewer",
        "reason": "Apply the persisted revision and prove this source page.",
        "requested_at": "2026-08-16T12:00:00Z",
        "actions": ["apply_revision", "proof"],
        "expected_queue_sha256": "a" * 64,
        "expected_ledger_sha256": "b" * 64,
        "expected_inputs": [
            {
                "artifact": "full-book/review/p0001.revisions.json",
                "sha256": "d" * 64,
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    try:
        status, _, body = request(
            server,
            "/api/review/pages/0/rerun",
            method="POST",
            body=json.dumps(strict_request).encode(),
            headers=headers,
        )
        assert status == 200
        assert json.loads(body)["record"]["state"] == "needs_review"
        assert calls == [strict_request]

        busy = {**strict_request, "reviewer": "Busy reviewer"}
        assert (
            request(
                server,
                "/api/review/pages/0/rerun",
                method="POST",
                body=json.dumps(busy).encode(),
                headers=headers,
            )[0]
            == 423
        )

        stale = {**strict_request, "reviewer": "Stale reviewer"}
        status, _, body = request(
            server,
            "/api/review/pages/0/rerun",
            method="POST",
            body=json.dumps(stale).encode(),
            headers=headers,
        )
        assert status == 409
        conflict = json.loads(body)
        assert conflict["current"] == {"full_book.ledger.json": "c" * 64}
        assert conflict["required_inputs"] == [required.model_dump(mode="json")]

        unconfigured = {**strict_request, "reviewer": "Unconfigured reviewer"}
        status, _, body = request(
            server,
            "/api/review/pages/0/rerun",
            method="POST",
            body=json.dumps(unconfigured).encode(),
            headers=headers,
        )
        assert status == 422
        assert json.loads(body)["unavailable"] == (
            "full-book/review/text-review.config.json"
        )

        status, response_headers, body = request(
            server, "/api/review/pages/0/rerun", method="HEAD"
        )
        assert status == 405
        assert response_headers["allow"] == "POST"
        assert body == b""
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


def test_decision_forms_are_server_bound_and_never_use_browser_storage(
    tmp_path: Path,
) -> None:
    write_historical_run(tmp_path)
    server = create_run_server(tmp_path, 0)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        status, _, body = request(server, "/")
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)

    assert status == 200
    html = body.decode("utf-8")
    parser = DashboardParser()
    parser.feed(html)
    assert parser.external_scripts == []
    # Every persisted destination the editor can write has exactly one form, and
    # the disabled OCR sheet stays disabled because no strict consumer exists.
    for kind in (
        "translation_revision",
        "review_decisions",
        "glossary",
        "book_decision",
    ):
        assert html.count(f'data-kind="{kind}"') == 1
    assert "no strict OCR correction consumer exists" in html
    # The six layout geometries stay separate normalized fields, and residue is
    # its own explicit control.
    for field in (
        'name="replacement"',
        'name="cleanup"',
        'name="exclusions"',
        'name="markers"',
        'name="supplemental"',
        'name="orientation"',
        'name="waive_residue"',
        'name="waiver_reason"',
    ):
        assert field in html
    # Saves must go to the fixed review routes and adopt the server response.
    for route in (
        "'/api/review/decisions'",
        "'/api/review/glossary'",
        "'/api/review/book-decision'",
        "'/revision'",
    ):
        assert route in html
    assert html.count('id="rerun-form"') == 1
    assert "'/api/review/pages/'+page+'/rerun'" in html
    for request_field in (
        "schema_version:1",
        "page_index:page",
        "reviewer,reason",
        "requested_at:NOW()",
        "actions:C(plan.actions)",
        "expected_queue_sha256:plan.expected_queue_sha256",
        "expected_ledger_sha256:plan.expected_ledger_sha256",
        "expected_inputs:C(plan.expected_inputs)",
    ):
        assert request_field in html
    rerun_request_source = html.split("let request={", 1)[1].split(
        "};M.rerunRunning", 1
    )[0]
    for inferred_config in (
        "review_model",
        "provider",
        "review_prompt_version",
        "zdr",
        "review_price_policy",
    ):
        assert inferred_config not in rerun_request_source
    for response_state in (
        "response.status===409",
        "response.status===422",
        "response.status===423",
        "Needs review",
        "Failed",
        "completion is not claimed",
        "persisted audit evidence",
    ):
        assert response_state in html
    assert "No model, provider, prompt, or price policy is inferred." in html
    assert "await refreshReview(false)" in html
    # Nothing in the browser may become authority for a persisted decision.
    for storage in (
        "localStorage",
        "sessionStorage",
        "indexedDB",
        "document.cookie",
        "openDatabase",
    ):
        assert storage not in html


def test_dashboard_defaults_to_best_available_book_page_preview() -> None:
    html = dashboard_module._DASHBOARD_HTML

    assert 'aria-pressed="true">Book pages</button>' in html
    assert "<b>Best available English</b>" in html
    assert "function workingArt(" in html
    assert (
        "if(proof)art($('proof-viewer'),a.proof,'Rendered proof missing.',shown);"
        "else workingArt($('proof-viewer'),a.source_image,regions(),shown)"
    ) in html
    assert (
        "Working preview: available English is placed over the source regions below"
        in html
    )
    assert "M.finding=null;M.highlightRegion=false" in html
    assert "It is hidden while browsing pages." in html
    assert '<details id="technical-tools"' in html
    assert 'id="draft-viewer"' not in html


def test_dirty_decision_drafts_pin_their_artifact_digest_and_scope() -> None:
    html = dashboard_module._DASHBOARD_HTML
    save_source = html.split("async function save(f){", 1)[1].split(
        "async function refreshReview", 1
    )[0]
    render_source = html.split("function renderForms(", 1)[1].split(
        "async function save", 1
    )[0]

    # A dirty form builds from the exact artifact pinned when it was populated
    # and sends that artifact's digest, never a newer polled descriptor digest.
    assert "artifact:C(base)" in html
    assert "BUILD[k](f,draft.artifact)" in save_source
    assert "expected_sha256:draft.sha256" in save_source
    assert "expected_sha256:d.sha256" not in save_source
    drift_guard = save_source.index("if(draft.sha256!==d.sha256)")
    put_request = save_source.index("await fetch(ROUTE[k]()")
    assert drift_guard < put_request
    assert "the pinned draft was not sent" in save_source

    # Polling keeps an unchanged draft saveable, but disables it when either its
    # populated scope or persisted digest has moved.
    assert "drift=!draft||draft.sha256!==d.sha256" in render_source
    assert "submit.disabled=!d.supported||!base||moved||drift" in render_source
    assert "Unsaved draft pinned to " in render_source

    # A race after the client-side guard still uses the pinned precondition.
    # The server's 409 refreshes live state but retains the dirty draft for an
    # explicit compare/reload instead of rebasing it onto the other tab's write.
    conflict_source, success_source = save_source.split("if(response.status===409)", 1)
    assert "M.dirty.delete(k)" not in conflict_source
    assert "M.dirty.add(k);await refreshReview()" in success_source
    assert "Draft retained; reload and compare before saving." in success_source

    # Only a successful PUT adopts the canonical artifact and digest returned by
    # the server into both live descriptors and the next draft base.
    adopt_source = html.split("function adoptSaved(", 1)[1].split(
        "function blockDirtyNavigation", 1
    )[0]
    assert "current.artifact=C(payload.artifact)" in adopt_source
    assert "current.sha256=payload.artifact_sha256" in adopt_source
    assert "M.draft[k]={artifact:C(payload.artifact)" in adopt_source
    assert "M.dirty.delete(k);adoptSaved(k,payload)" in success_source

    # Page/finding and region controls cannot silently move a dirty form to a
    # different selection. Reload remains a form-scoped explicit discard.
    assert "async function select(i){if(blockDirtyNavigation())return;" in html
    assert "$('region-select').onchange=()=>{if(blockDirtyNavigation())" in html
    assert "function move(n){if(blockDirtyNavigation())return;" in html
    assert "Save or reload it before changing page or region." in html
    assert "renderForms(f.dataset.kind)" in html
