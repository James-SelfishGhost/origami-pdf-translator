"""Loopback-only, read-only dashboard for inspecting one artifact run."""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import UTC, datetime
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import parse_qs, quote, unquote, urlsplit

import pypdfium2 as pdfium

from .progress import (
    PROGRESS_ARTIFACT_NAME,
    PageProgressState,
    RunProgress,
    read_progress,
)

HOST = "127.0.0.1"
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_PREVIEW_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_PREVIEW_WIDTH_PX = 1200
_MAX_PREVIEW_HEIGHT_PX = 1600
_MAX_PREVIEW_PIXELS = (_MAX_PREVIEW_WIDTH_PX + 1) * (
    _MAX_PREVIEW_HEIGHT_PX + 1
)
_ALLOWED_MIME_TYPES = {
    ".json": "application/json",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'none'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'self'; script-src 'unsafe-inline'; "
        "style-src 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; frame-src 'self'; object-src 'self'"
    ),
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}


def build_run_state(run_dir: str | Path) -> dict[str, Any]:
    """Build a defensive JSON view from live progress and persisted audits."""

    root = _validated_run_dir(run_dir)
    warnings: list[str] = []
    manifest_path = root / "manifest.json"
    manifest = (
        _read_optional_json(manifest_path, warnings, "manifest")
        if manifest_path.is_file()
        else {}
    )
    progress, progress_path = _load_progress(root, warnings)
    packet, packet_path = _load_packet(root, progress, progress_path, warnings)

    packet_pages = _packet_pages(packet)
    packet_by_index = {
        page["page_index"]: page
        for page in packet_pages
        if (
            isinstance(page.get("page_index"), int)
            and not isinstance(page["page_index"], bool)
            and page["page_index"] >= 0
        )
    }
    packet_source = _artifact_from_value(
        root,
        packet_path.parent if packet_path is not None else root,
        packet.get("source_reference_pdf") if packet else None,
    )
    if packet_source is None:
        packet_source = _artifact_descriptor(root, root / "packet" / "packet.source-reference.pdf")

    if progress is not None and progress_path is not None:
        pages = [
            _live_page_state(
                root,
                progress_path.parent,
                item,
                packet_by_index.get(item.page_index),
                packet_path,
                packet_source,
                position,
                warnings,
            )
            for position, item in enumerate(progress.pages)
        ]
        mode = "live"
        status = progress.status.value
        stage = progress.stage
        started_at = progress.started_at.isoformat()
        updated_at = progress.updated_at.isoformat()
        document_id = progress.document_id
    elif packet:
        pages = [
            _historical_page_state(
                root,
                packet_path,
                page,
                packet_source,
                position,
                warnings,
            )
            for position, page in enumerate(packet_pages)
        ]
        mode = "historical"
        status = _packet_run_status(packet.get("status"))
        stage = "accepted packet" if status == "complete" else "packet audit"
        started_at = None
        updated_at = _mtime_iso(packet_path)
        document_id = _string(packet.get("document_id"))
    else:
        pages = []
        mode = "empty"
        status = "failed" if warnings else "running"
        stage = "waiting for run artifacts"
        started_at = None
        updated_at = datetime.now(UTC).isoformat()
        document_id = _string(manifest.get("document_id")) if manifest else None

    checks = _checks(packet)
    passed_checks = sum(1 for check in checks if check["status"] == "pass")
    completed_pages = sum(1 for page in pages if page["state"] == "complete")
    return {
        "schema_version": 1,
        "mode": mode,
        "document_id": document_id,
        "source_label": _string(manifest.get("source_label")) if manifest else None,
        "status": status,
        "stage": stage,
        "started_at": started_at,
        "updated_at": updated_at,
        "progress": {"complete": completed_pages, "total": len(pages)},
        "checks": {
            "passed": passed_checks,
            "total": len(checks),
            "failed": [check for check in checks if check["status"] != "pass"],
        },
        "pages": pages,
        "warnings": warnings,
    }


def create_run_server(run_dir: str | Path, port: int = 8000) -> ThreadingHTTPServer:
    """Create, but do not start, the fixed-loopback dashboard server."""

    root = _validated_run_dir(run_dir)
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    handler = partial(_RunRequestHandler, run_dir=root)
    server = ThreadingHTTPServer((HOST, port), handler)
    server.daemon_threads = True
    return server


def serve_run(run_dir: str | Path, port: int = 8000) -> None:
    """Serve one selected run until interrupted, never leaving loopback."""

    with create_run_server(run_dir, port) as server:
        server.serve_forever()


def resolve_artifact_path(run_dir: str | Path, encoded_path: str) -> Path:
    """Resolve one URL-decoded artifact path without allowing any root escape."""

    root = _validated_run_dir(run_dir)
    try:
        decoded = unquote(encoded_path, errors="strict")
    except UnicodeError as error:
        raise ValueError("artifact path is not valid UTF-8") from error
    if not decoded or "\\" in decoded or "\x00" in decoded:
        raise ValueError("artifact path is invalid")
    relative = PurePosixPath(decoded)
    if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError("artifact path must be normalized and relative")
    if relative.as_posix() != decoded:
        raise ValueError("artifact path must be normalized")
    suffix = relative.suffix.lower()
    if suffix not in _ALLOWED_MIME_TYPES:
        raise ValueError("artifact type is not allowed")
    candidate = (root / Path(*relative.parts)).resolve(strict=True)
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError("artifact resolves outside the selected run")
    return candidate


def _preview_token(path: Path) -> str:
    metadata = path.stat()
    return f"{metadata.st_mtime_ns:x}-{metadata.st_size:x}"


def _render_pdf_preview(path: Path) -> bytes:
    metadata = path.stat()
    if metadata.st_size <= 0 or metadata.st_size > _MAX_PREVIEW_SOURCE_BYTES:
        raise ValueError("PDF preview source is oversized")
    image: Any = None
    try:
        document = pdfium.PdfDocument(str(path))
    except Exception as error:
        raise ValueError("PDF preview source could not be opened") from error
    try:
        if len(document) != 1:
            raise ValueError("PDF previews require exactly one page")
        page = document[0]
        try:
            width_pt, height_pt = page.get_size()
            if (
                not math.isfinite(width_pt)
                or not math.isfinite(height_pt)
                or width_pt <= 0
                or height_pt <= 0
            ):
                raise ValueError("PDF preview page geometry is invalid")
            scale = min(
                2.0,
                _MAX_PREVIEW_WIDTH_PX / width_pt,
                _MAX_PREVIEW_HEIGHT_PX / height_pt,
            )
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("PDF preview scale is invalid")
            bitmap = cast(Any, page).render(scale=scale, rotation=0)
            try:
                image = bitmap.to_pil().convert("RGB").copy()
            finally:
                bitmap.close()
        finally:
            page.close()
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("PDF preview could not be rendered") from error
    finally:
        document.close()
    if image is None:
        raise ValueError("PDF preview produced no image")
    try:
        if (
            image.width > _MAX_PREVIEW_WIDTH_PX + 1
            or image.height > _MAX_PREVIEW_HEIGHT_PX + 1
            or image.width * image.height > _MAX_PREVIEW_PIXELS
        ):
            raise ValueError("rendered PDF preview is oversized")
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
    finally:
        image.close()


class _RunRequestHandler(BaseHTTPRequestHandler):
    server_version = "OrigamiRun/1"

    def __init__(self, *args: Any, run_dir: Path, **kwargs: Any) -> None:
        self.run_dir = run_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        self._dispatch(send_body=True)

    def do_HEAD(self) -> None:
        self._dispatch(send_body=False)

    def _dispatch(self, *, send_body: bool) -> None:
        target = urlsplit(self.path)
        if target.path == "/":
            self._send(
                HTTPStatus.OK,
                _DASHBOARD_HTML.encode("utf-8"),
                "text/html; charset=utf-8",
                cache_control="no-store",
                send_body=send_body,
            )
            return
        if target.path == "/api/state":
            try:
                state = build_run_state(self.run_dir)
                body = (json.dumps(state, ensure_ascii=False, sort_keys=True) + "\n").encode(
                    "utf-8"
                )
            except Exception as error:  # noqa: BLE001 -- keep partial runs inspectable
                body = json.dumps(
                    {"error": f"run state could not be read: {error}"},
                    ensure_ascii=False,
                ).encode("utf-8")
                self._send(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    body,
                    "application/json; charset=utf-8",
                    cache_control="no-store, no-cache, must-revalidate",
                    send_body=send_body,
                    extra_headers={"Pragma": "no-cache", "Expires": "0"},
                )
                return
            self._send(
                HTTPStatus.OK,
                body,
                "application/json; charset=utf-8",
                cache_control="no-store, no-cache, must-revalidate",
                send_body=send_body,
                extra_headers={"Pragma": "no-cache", "Expires": "0"},
            )
            return
        preview_prefix = "/preview/"
        if target.path.startswith(preview_prefix):
            try:
                artifact = resolve_artifact_path(
                    self.run_dir, target.path[len(preview_prefix) :]
                )
                if artifact.suffix.lower() != ".pdf":
                    raise ValueError("preview source must be a PDF")
                token = parse_qs(target.query).get("v", [None])[0]
                if token != _preview_token(artifact):
                    raise ValueError("preview token does not match source metadata")
                body = _render_pdf_preview(artifact)
            except Exception:  # noqa: BLE001 -- malformed PDFs are unavailable previews
                self._send_error(
                    HTTPStatus.NOT_FOUND, "Preview unavailable", send_body
                )
                return
            self._send(
                HTTPStatus.OK,
                body,
                "image/png",
                cache_control="public, max-age=31536000, immutable",
                send_body=send_body,
            )
            return
        prefix = "/artifact/"
        if target.path.startswith(prefix):
            try:
                artifact = resolve_artifact_path(self.run_dir, target.path[len(prefix) :])
            except (OSError, ValueError):
                self._send_error(HTTPStatus.NOT_FOUND, "Artifact not found", send_body)
                return
            content_type = _ALLOWED_MIME_TYPES[artifact.suffix.lower()]
            try:
                body = artifact.read_bytes()
            except OSError:
                self._send_error(HTTPStatus.NOT_FOUND, "Artifact not found", send_body)
                return
            self._send(
                HTTPStatus.OK,
                body,
                content_type,
                cache_control="public, max-age=31536000, immutable",
                send_body=send_body,
                extra_headers={
                    "Content-Disposition": (
                        "inline; filename*=UTF-8''" + quote(artifact.name, safe="")
                    )
                },
            )
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Route not found", send_body)

    def _send_error(self, status: HTTPStatus, message: str, send_body: bool) -> None:
        self._send(
            status,
            (message + "\n").encode("utf-8"),
            "text/plain; charset=utf-8",
            cache_control="no-store",
            send_body=send_body,
        )

    def _send(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
        *,
        cache_control: str,
        send_body: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        if send_body:
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _validated_run_dir(run_dir: str | Path) -> Path:
    root = Path(run_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"run directory is not a directory: {run_dir}")
    return root


def _load_progress(
    root: Path, warnings: list[str]
) -> tuple[RunProgress | None, Path | None]:
    candidates = (root / PROGRESS_ARTIFACT_NAME, root / "packet" / PROGRESS_ARTIFACT_NAME)
    for candidate in candidates:
        if not candidate.exists():
            continue
        try:
            return read_progress(candidate), candidate
        except (OSError, ValueError) as error:
            warnings.append(f"progress artifact is unavailable: {error}")
            return None, candidate
    return None, None


def _load_packet(
    root: Path,
    progress: RunProgress | None,
    progress_path: Path | None,
    warnings: list[str],
) -> tuple[dict[str, Any], Path | None]:
    candidates: list[Path] = []
    if progress is not None and progress_path is not None and progress.result_artifact:
        pointed = _confined_existing(
            root, progress_path.parent / Path(progress.result_artifact), ".json"
        )
        if pointed is not None:
            candidates.append(pointed)
        else:
            warnings.append("progress result artifact is missing or outside the run")
    candidates.append(root / "packet" / "packet.audit.json")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        value = _read_optional_json(candidate, warnings, "packet audit")
        if value:
            return value, candidate
    return {}, None


def _live_page_state(
    root: Path,
    base: Path,
    page: Any,
    packet_page: dict[str, Any] | None,
    packet_path: Path | None,
    packet_source: dict[str, Any] | None,
    position: int,
    warnings: list[str],
) -> dict[str, Any]:
    audit = _load_page_audit(
        root,
        base,
        page.audit_artifact,
        packet_page,
        packet_path,
        warnings,
        page.page_index,
    )
    source = _artifact_from_value(root, base, page.source_artifact)
    if source is None and packet_page:
        source = _artifact_from_value(
            root,
            packet_path.parent if packet_path else root,
            packet_page.get("source_reference_pdf"),
        )
    if source is None:
        source = _source_page_pdf(root, page.page_index)
    if source is None and packet_source is not None:
        source = {**packet_source, "pdf_page": position + 1}
    output = _artifact_from_value(root, base, page.output_artifact)
    if output is None and packet_page:
        output = _artifact_from_value(
            root,
            packet_path.parent if packet_path else root,
            packet_page.get("output_pdf"),
        )
    audit_link = _artifact_from_value(root, base, page.audit_artifact)
    return _page_payload(
        page.page_index,
        position,
        page.state.value,
        page.stage,
        page.updated_at.isoformat(),
        page.error,
        audit,
        source,
        output,
        audit_link,
    )


def _historical_page_state(
    root: Path,
    packet_path: Path | None,
    page: dict[str, Any],
    packet_source: dict[str, Any] | None,
    position: int,
    warnings: list[str],
) -> dict[str, Any]:
    page_index = page.get("page_index")
    if (
        not isinstance(page_index, int)
        or isinstance(page_index, bool)
        or page_index < 0
    ):
        page_index = position
        warnings.append(f"packet page at position {position + 1} has no valid index")
    base = packet_path.parent if packet_path else root
    audit_path_value = page.get("proof_artifact_json")
    audit = _load_page_audit(
        root, base, audit_path_value, page, packet_path, warnings, page_index
    )
    raw_status = page.get("status")
    if raw_status == "pass":
        state = PageProgressState.COMPLETE.value
        stage = "audit passed"
    elif isinstance(audit, dict) and audit:
        state = PageProgressState.NEEDS_REVIEW.value
        stage = "review required"
    else:
        state = PageProgressState.FAILED.value
        stage = "page failed"
    source = _artifact_from_value(root, base, page.get("source_reference_pdf"))
    if source is None:
        source = _source_page_pdf(root, page_index)
    if source is None and packet_source is not None:
        source = {**packet_source, "pdf_page": position + 1}
    return _page_payload(
        page_index,
        position,
        state,
        stage,
        _mtime_iso(packet_path),
        _string(page.get("error")),
        audit,
        source,
        _artifact_from_value(root, base, page.get("output_pdf")),
        _artifact_from_value(root, base, audit_path_value),
    )


def _page_payload(
    page_index: int,
    position: int,
    state: str,
    stage: str,
    updated_at: str | None,
    error: str | None,
    audit: dict[str, Any],
    source: dict[str, Any] | None,
    output: dict[str, Any] | None,
    audit_link: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "page_index": page_index,
        "page_number": page_index + 1,
        "position": position,
        "state": state,
        "stage": stage,
        "updated_at": updated_at,
        "error": error,
        "audit_failures": _audit_failures(audit),
        "disposition_counts": _disposition_counts(audit),
        "artifacts": {"source": source, "output": output, "audit": audit_link},
    }


def _load_page_audit(
    root: Path,
    base: Path,
    audit_value: Any,
    packet_page: dict[str, Any] | None,
    packet_path: Path | None,
    warnings: list[str],
    page_index: int,
) -> dict[str, Any]:
    if packet_page and isinstance(packet_page.get("audit"), dict):
        embedded = dict(packet_page["audit"])
        if isinstance(packet_page.get("dispositions"), list):
            embedded["dispositions"] = packet_page["dispositions"]
        return embedded
    descriptor = _artifact_from_value(root, base, audit_value)
    if descriptor is None:
        return {}
    path = resolve_artifact_path(root, descriptor["path"])
    persisted = _read_optional_json(path, warnings, f"page {page_index + 1} audit")
    nested = persisted.get("audit")
    if isinstance(nested, dict):
        audit = dict(nested)
        if isinstance(persisted.get("dispositions"), list):
            audit["dispositions"] = persisted["dispositions"]
        return audit
    return persisted


def _packet_pages(packet: dict[str, Any]) -> list[dict[str, Any]]:
    pages = packet.get("pages")
    if not isinstance(pages, list):
        return []
    return [page for page in pages if isinstance(page, dict)]


def _checks(packet: dict[str, Any]) -> list[dict[str, Any]]:
    raw = packet.get("checks")
    if not isinstance(raw, list):
        return []
    checks: list[dict[str, Any]] = []
    for check in raw:
        if not isinstance(check, dict):
            continue
        checks.append(
            {
                "name": _string(check.get("name")) or "unnamed check",
                "status": _string(check.get("status")) or "unknown",
                "blocking": bool(check.get("blocking")),
                "message": _string(check.get("message")) or "No check detail available",
            }
        )
    return checks


def _audit_failures(audit: dict[str, Any]) -> list[dict[str, Any]]:
    raw = audit.get("checks")
    if not isinstance(raw, list):
        return []
    failures = []
    for check in raw:
        if not isinstance(check, dict) or check.get("status") == "pass":
            continue
        failures.append(
            {
                "name": _string(check.get("name")) or "unnamed check",
                "status": _string(check.get("status")) or "unknown",
                "blocking": bool(check.get("blocking")),
                "message": _string(check.get("message")) or "No check detail available",
            }
        )
    return failures


def _disposition_counts(audit: dict[str, Any]) -> dict[str, int]:
    raw = audit.get("dispositions")
    if not isinstance(raw, list):
        return {}
    counts = Counter(
        disposition
        for item in raw
        if isinstance(item, dict)
        and isinstance((disposition := item.get("disposition")), str)
    )
    return dict(sorted(counts.items()))


def _read_optional_json(
    path: Path, warnings: list[str], label: str
) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_JSON_BYTES + 1)
        if len(payload) > _MAX_JSON_BYTES:
            raise ValueError(f"exceeds {_MAX_JSON_BYTES} bytes")
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise TypeError("root must be a JSON object")
        return value
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError) as error:
        warnings.append(f"{label} is unavailable: {error}")
        return {}


def _artifact_from_value(
    root: Path, base: Path, value: Any
) -> dict[str, Any] | None:
    if not isinstance(value, str) or not value:
        return None
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return _artifact_descriptor(root, candidate)


def _artifact_descriptor(root: Path, candidate: Path) -> dict[str, Any] | None:
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    suffix = resolved.suffix.lower()
    if (
        not resolved.is_file()
        or not resolved.is_relative_to(root)
        or suffix not in _ALLOWED_MIME_TYPES
    ):
        return None
    relative = resolved.relative_to(root).as_posix()
    encoded = quote(relative, safe="/")
    descriptor = {
        "path": relative,
        "url": "/artifact/" + encoded,
        "mime": _ALLOWED_MIME_TYPES[suffix],
        "label": resolved.name,
    }
    if suffix == ".pdf":
        try:
            token = _preview_token(resolved)
        except OSError:
            token = None
        if token is not None:
            descriptor["preview_url"] = "/preview/" + encoded + "?v=" + token
    return descriptor


def _source_page_pdf(root: Path, page_index: int) -> dict[str, Any] | None:
    source_root = (
        root
        / "milestone4"
        / "post-clean"
        / f"page-{page_index + 1:04d}"
    )
    if not source_root.is_dir():
        return None
    for candidate in sorted(source_root.glob("*/source.pdf")):
        descriptor = _artifact_descriptor(root, candidate)
        if descriptor is not None:
            return descriptor
    return None


def _confined_existing(root: Path, candidate: Path, suffix: str) -> Path | None:
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    if (
        not resolved.is_file()
        or not resolved.is_relative_to(root)
        or resolved.suffix.lower() != suffix
    ):
        return None
    return resolved


def _packet_run_status(value: Any) -> str:
    if value == "pass":
        return "complete"
    if value in {"blocked", "not_run"}:
        return "needs_review"
    return "failed"


def _mtime_iso(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat()
    except OSError:
        return None


def _string(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


_DASHBOARD_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Origami translation run inspector</title>
<style>
:root {
  color-scheme: light;
  --paper: #f6f8f7;
  --sheet: #ffffff;
  --ink: #14283d;
  --muted: #667681;
  --rule: #c7d2d7;
  --blue: #1769aa;
  --blue-pale: #dceaf3;
  --vermilion: #d84a32;
  --vermilion-pale: #f7dfda;
  --washi: #789b82;
  --washi-pale: #e2ebe4;
  --amber: #a86816;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font-family: var(--sans); }
button, a { font: inherit; }
a { color: var(--blue); text-underline-offset: .18em; }
:focus-visible { outline: 3px solid var(--blue); outline-offset: 3px; }
.masthead { border-bottom: 2px solid var(--ink); background: var(--sheet); padding: 1rem clamp(1rem, 4vw, 3.5rem); }
.masthead-line { display: flex; align-items: end; justify-content: space-between; gap: 1rem; max-width: 1500px; margin: auto; }
.kicker, .label { color: var(--blue); font-family: var(--mono); font-size: .72rem; font-weight: 700; letter-spacing: .11em; text-transform: uppercase; }
h1 { font-size: clamp(1.35rem, 2.7vw, 2.25rem); line-height: 1.05; margin: .35rem 0 0; letter-spacing: -.035em; }
.refresh { display: flex; align-items: center; gap: .75rem; }
#last-updated { color: var(--muted); font-family: var(--mono); font-size: .72rem; white-space: nowrap; }
#refresh-toggle { border: 1px solid var(--ink); border-radius: 0; background: var(--sheet); color: var(--ink); min-height: 2.5rem; padding: .5rem .8rem; cursor: pointer; }
.summary { display: grid; grid-template-columns: minmax(14rem, 1.2fr) minmax(12rem, 1fr) minmax(10rem, .7fr); border-bottom: 1px solid var(--rule); background: var(--sheet); }
.summary > section { min-width: 0; padding: 1rem clamp(1rem, 3vw, 2rem); border-right: 1px solid var(--rule); }
.summary > section:last-child { border-right: 0; }
.status-line { display: flex; align-items: baseline; gap: .6rem; margin-top: .45rem; }
.status-name { font-size: 1.2rem; font-weight: 750; text-transform: capitalize; }
.stage { color: var(--muted); }
progress { display: block; width: 100%; height: .55rem; margin-top: .8rem; accent-color: var(--blue); }
.metric { font: 700 1.25rem/1 var(--mono); margin-top: .55rem; }
.workspace { display: grid; grid-template-columns: minmax(15rem, 20rem) minmax(0, 1fr); max-width: 1600px; margin: auto; min-height: calc(100vh - 12rem); }
.rail { position: relative; border-right: 1px solid var(--rule); padding: 1.4rem 1rem 3rem clamp(1rem, 3vw, 2rem); background: #eef3f3; }
.rail::before { content: ""; position: absolute; top: 4.4rem; bottom: 2rem; left: calc(clamp(1rem, 3vw, 2rem) + .64rem); width: 1px; background: var(--blue); }
#page-rail { list-style: none; padding: 0; margin: 1rem 0 0; position: relative; }
.page-card { position: relative; margin: 0 0 .7rem 1.65rem; border: 1px solid var(--rule); background: var(--sheet); }
.page-card::before { content: ""; position: absolute; width: .55rem; height: .55rem; border: 2px solid var(--blue); background: var(--paper); left: -2rem; top: 1.05rem; transform: rotate(45deg); }
.page-card::after { content: ""; position: absolute; top: -1px; right: -1px; border-style: solid; border-width: 0 1.15rem 1.15rem 0; border-color: transparent var(--state-color, var(--rule)) transparent transparent; }
.page-card[data-state="complete"] { --state-color: var(--washi); }
.page-card[data-state="running"] { --state-color: var(--blue); }
.page-card[data-state="needs_review"] { --state-color: var(--amber); }
.page-card[data-state="failed"] { --state-color: var(--vermilion); }
.page-card[data-state="pending"] { --state-color: var(--rule); }
.page-card.selected { border-color: var(--blue); box-shadow: inset 3px 0 0 var(--blue); }
.page-select { width: 100%; border: 0; background: transparent; color: inherit; padding: .8rem 1.8rem .8rem .85rem; cursor: pointer; text-align: left; }
.page-number { display: block; font-size: 1rem; font-weight: 750; }
.page-meta { display: block; color: var(--muted); font: .72rem/1.4 var(--mono); margin-top: .18rem; text-transform: uppercase; }
.inspector { padding: clamp(1rem, 3vw, 2.2rem); min-width: 0; }
.inspector-header { display: flex; justify-content: space-between; align-items: start; gap: 1rem; border-bottom: 1px solid var(--ink); padding-bottom: .8rem; }
h2 { margin: .2rem 0 0; font-size: clamp(1.3rem, 2.5vw, 2rem); }
.state-chip { border: 1px solid currentColor; padding: .35rem .5rem; font: 700 .72rem/1 var(--mono); text-transform: uppercase; white-space: nowrap; }
.comparison { display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--ink); border: 1px solid var(--ink); margin-top: 1.25rem; }
.proof-panel { min-width: 0; background: var(--sheet); padding: .8rem; }
.proof-panel figcaption { display: flex; align-items: baseline; justify-content: space-between; gap: .5rem; min-height: 2rem; }
.proof-title { font-weight: 750; }
.viewer { display: grid; place-items: center; min-height: min(65vh, 48rem); background: #e8edec; border-top: 1px solid var(--rule); }
.viewer object, .viewer img { width: 100%; height: min(65vh, 48rem); object-fit: contain; border: 0; background: var(--sheet); }
.fallback { max-width: 25rem; margin: 2rem; color: var(--muted); text-align: center; line-height: 1.5; }
.details-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-top: 1.5rem; }
.detail { border-top: 3px solid var(--blue); padding-top: .75rem; }
.detail h3 { margin: 0 0 .65rem; font-size: 1rem; }
.detail ul { margin: 0; padding-left: 1.2rem; }
.detail li + li { margin-top: .5rem; }
.count-list { display: flex; flex-wrap: wrap; gap: .5rem; }
.count { border: 1px solid var(--rule); padding: .4rem .55rem; font: .75rem/1.2 var(--mono); }
.notice { border-left: 4px solid var(--vermilion); background: var(--vermilion-pale); padding: .75rem 1rem; margin: 1rem 0; }
#empty-state { max-width: 42rem; margin: 4rem auto; border: 1px solid var(--rule); background: var(--sheet); padding: 2rem; }
#empty-state h2 { margin-top: 0; }
.hidden { display: none !important; }
.mono { font-family: var(--mono); overflow-wrap: anywhere; }
@media (max-width: 850px) {
  .summary { grid-template-columns: 1fr; }
  .summary > section { border-right: 0; border-bottom: 1px solid var(--rule); }
  .workspace { grid-template-columns: 1fr; }
  .rail { border-right: 0; border-bottom: 1px solid var(--rule); }
  .rail::before { display: none; }
  #page-rail { display: flex; gap: .6rem; overflow-x: auto; padding-bottom: .5rem; }
  .page-card { min-width: 10rem; margin: 0; }
  .page-card::before { display: none; }
  .comparison, .details-grid { grid-template-columns: 1fr; }
  .viewer, .viewer object, .viewer img { min-height: 60vh; height: 60vh; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; transition: none !important; } }
</style>
</head>
<body>
<header class="masthead">
  <div class="masthead-line">
    <div><div class="kicker">Local drafting table / read-only</div><h1>Origami translation run inspector</h1></div>
    <div class="refresh"><span id="last-updated" aria-live="polite">Loading state…</span><button id="refresh-toggle" type="button" aria-pressed="false">Pause updates</button></div>
  </div>
</header>
<section class="summary" aria-label="Run summary">
  <section><div class="label">Run condition</div><div class="status-line"><span id="run-status" class="status-name">Loading</span><span id="run-stage" class="stage"></span></div><progress id="run-progress" max="1" value="0"><span>0%</span></progress></section>
  <section><div class="label">Page progress</div><div id="page-metric" class="metric">— / —</div><div id="document-id" class="stage mono"></div></section>
  <section><div class="label">Packet checks</div><div id="check-metric" class="metric">— / —</div><div id="check-note" class="stage">Awaiting packet audit</div></section>
</section>
<div id="warning" class="notice hidden" role="status"></div>
<div class="workspace">
  <nav class="rail" aria-label="Page order"><div class="label">Source page order</div><ol id="page-rail" aria-live="polite"></ol></nav>
  <main class="inspector" id="inspector">
    <div id="empty-state"><h2>Reading run artifacts</h2><p>The inspector is waiting for progress or packet audit data in this run directory.</p></div>
    <div id="page-view" class="hidden">
      <header class="inspector-header"><div><div class="label" id="page-position">Selected proof</div><h2 id="page-title">Source page</h2><div id="page-stage" class="stage"></div></div><span id="page-state" class="state-chip"></span></header>
      <div id="page-error" class="notice hidden" role="alert"></div>
      <section class="comparison" aria-label="Source and translated proof comparison">
        <figure class="proof-panel"><figcaption><span class="proof-title">Source / reference</span><a id="source-link" class="hidden" target="_blank" rel="noopener">Open artifact</a></figcaption><div id="source-viewer" class="viewer"></div></figure>
        <figure class="proof-panel"><figcaption><span class="proof-title">Translated proof</span><a id="output-link" class="hidden" target="_blank" rel="noopener">Open artifact</a></figcaption><div id="output-viewer" class="viewer"></div></figure>
      </section>
      <section class="details-grid"><div class="detail"><h3>Audit attention</h3><ul id="audit-list"></ul></div><div class="detail"><h3>Region dispositions</h3><div id="disposition-list" class="count-list"></div><p><a id="audit-link" class="hidden" target="_blank" rel="noopener">Open page audit JSON</a></p></div></section>
    </div>
  </main>
</div>
<script>
'use strict';
const ui = {
  updated: document.getElementById('last-updated'), toggle: document.getElementById('refresh-toggle'),
  status: document.getElementById('run-status'), stage: document.getElementById('run-stage'),
  progress: document.getElementById('run-progress'), pageMetric: document.getElementById('page-metric'),
  documentId: document.getElementById('document-id'), checkMetric: document.getElementById('check-metric'),
  checkNote: document.getElementById('check-note'), warning: document.getElementById('warning'), rail: document.getElementById('page-rail'),
  empty: document.getElementById('empty-state'), pageView: document.getElementById('page-view'),
  pagePosition: document.getElementById('page-position'), pageTitle: document.getElementById('page-title'), pageStage: document.getElementById('page-stage'), pageState: document.getElementById('page-state'), pageError: document.getElementById('page-error'),
  sourceViewer: document.getElementById('source-viewer'), outputViewer: document.getElementById('output-viewer'), sourceLink: document.getElementById('source-link'), outputLink: document.getElementById('output-link'), auditLink: document.getElementById('audit-link'), auditList: document.getElementById('audit-list'), dispositionList: document.getElementById('disposition-list')
};
let selectedPageIndex = null;
let paused = false;
let currentState = null;
function text(node, value) { node.textContent = value == null ? '' : String(value); }
function labelState(value) { return String(value || 'unknown').replaceAll('_', ' '); }
function artifactUrl(artifact) { return artifact && artifact.url ? artifact.url + (artifact.pdf_page ? '#page=' + artifact.pdf_page : '') : null; }
function setLink(node, artifact) { const url = artifactUrl(artifact); node.classList.toggle('hidden', !url); if (url) { node.href = url; node.title = artifact.label || 'Open artifact'; } else { node.removeAttribute('href'); node.removeAttribute('title'); } }
function fallback(message, artifact) { const box = document.createElement('p'); box.className = 'fallback'; text(box, message); const url = artifactUrl(artifact); if (url) { box.append(document.createElement('br')); const link = document.createElement('a'); link.href = url; link.target = '_blank'; link.rel = 'noopener'; text(link, 'Open the artifact in a new tab'); box.append(link); } return box; }
function renderArtifact(viewer, artifact, missingMessage) {
  viewer.replaceChildren(); const url = artifactUrl(artifact);
  if (!url) { viewer.append(fallback(missingMessage, null)); return; }
  if (artifact.mime === 'application/pdf' && artifact.preview_url) {
    const image = document.createElement('img'); image.src = artifact.preview_url; image.alt = (artifact.label || 'PDF artifact') + ' preview';
    image.addEventListener('error', () => { if (viewer.contains(image)) viewer.replaceChildren(fallback('The PDF preview is unavailable.', artifact)); }, {once: true});
    viewer.append(image); return;
  }
  if (artifact.mime && artifact.mime.startsWith('image/')) { const image = document.createElement('img'); image.src = url; image.alt = artifact.label || 'Page artifact'; viewer.append(image); return; }
  viewer.append(fallback('Preview is unavailable for this artifact type.', artifact));
}
function renderPage(page) {
  selectedPageIndex = page.page_index;
  ui.empty.classList.add('hidden'); ui.pageView.classList.remove('hidden');
  text(ui.pagePosition, 'Packet position ' + (page.position + 1)); text(ui.pageTitle, 'Source page ' + page.page_number);
  text(ui.pageStage, page.stage || 'Stage unavailable'); text(ui.pageState, labelState(page.state));
  ui.pageState.dataset.state = page.state; text(ui.pageError, page.error || ''); ui.pageError.classList.toggle('hidden', !page.error);
  const artifacts = page.artifacts || {}; renderArtifact(ui.sourceViewer, artifacts.source, 'Source/reference proof is not available yet.'); renderArtifact(ui.outputViewer, artifacts.output, 'Translated proof is not available yet.');
  setLink(ui.sourceLink, artifacts.source); setLink(ui.outputLink, artifacts.output); setLink(ui.auditLink, artifacts.audit);
  ui.auditList.replaceChildren(); const failures = Array.isArray(page.audit_failures) ? page.audit_failures : [];
  if (!failures.length) { const item = document.createElement('li'); text(item, page.state === 'complete' ? 'All available page checks passed.' : 'No page audit failures are available yet.'); ui.auditList.append(item); }
  failures.forEach(check => { const item = document.createElement('li'); const strong = document.createElement('strong'); text(strong, (check.name || 'Check') + ' — ' + labelState(check.status)); item.append(strong, document.createElement('br'), document.createTextNode(check.message || 'No detail available')); ui.auditList.append(item); });
  ui.dispositionList.replaceChildren(); const counts = page.disposition_counts || {}; const entries = Object.entries(counts);
  if (!entries.length) { const note = document.createElement('span'); note.className = 'stage'; text(note, 'No disposition data available yet.'); ui.dispositionList.append(note); }
  entries.forEach(([name, count]) => { const item = document.createElement('span'); item.className = 'count'; text(item, name + ' ' + count); ui.dispositionList.append(item); });
  document.querySelectorAll('.page-card').forEach(card => card.classList.toggle('selected', Number(card.dataset.pageIndex) === page.page_index));
}
function render(state) {
  currentState = state; const pages = Array.isArray(state.pages) ? state.pages : []; const progress = state.progress || {complete: 0, total: pages.length}; const checks = state.checks || {passed: 0, total: 0, failed: []};
  text(ui.status, labelState(state.status)); text(ui.stage, state.stage || 'Stage unavailable'); ui.progress.max = Math.max(1, progress.total || 0); ui.progress.value = progress.complete || 0;
  text(ui.pageMetric, (progress.complete || 0) + ' / ' + (progress.total || 0)); text(ui.documentId, state.document_id ? 'Run ' + state.document_id.slice(0, 12) : 'Run identity unavailable');
  text(ui.checkMetric, (checks.passed || 0) + ' / ' + (checks.total || 0)); text(ui.checkNote, checks.total ? ((checks.failed || []).length ? (checks.failed || []).length + ' checks need attention' : 'All packet checks passed') : 'Awaiting packet audit');
  text(ui.updated, 'Updated ' + (state.updated_at ? new Date(state.updated_at).toLocaleTimeString() : 'just now'));
  const warnings = Array.isArray(state.warnings) ? state.warnings : []; text(ui.warning, warnings.join(' ')); ui.warning.classList.toggle('hidden', !warnings.length);
  ui.rail.replaceChildren(); pages.forEach(page => { const card = document.createElement('li'); card.className = 'page-card'; card.dataset.state = page.state; card.dataset.pageIndex = String(page.page_index); const button = document.createElement('button'); button.type = 'button'; button.className = 'page-select'; button.addEventListener('click', () => renderPage(page)); const number = document.createElement('span'); number.className = 'page-number'; text(number, 'Page ' + page.page_number); const meta = document.createElement('span'); meta.className = 'page-meta'; text(meta, labelState(page.state) + ' · ' + (page.stage || 'waiting')); button.append(number, meta); card.append(button); ui.rail.append(card); });
  if (!pages.length) { ui.pageView.classList.add('hidden'); ui.empty.classList.remove('hidden'); ui.empty.querySelector('h2').textContent = warnings.length ? 'Run artifacts need attention' : 'Waiting for run artifacts'; ui.empty.querySelector('p').textContent = warnings.length ? warnings.join(' ') : 'Progress will appear here when the pipeline creates its first run artifact.'; return; }
  const selected = pages.find(page => page.page_index === selectedPageIndex) || pages.find(page => page.state === 'running') || pages.find(page => page.state === 'needs_review' || page.state === 'failed') || pages[0]; renderPage(selected);
}
async function refresh() {
  if (paused) return;
  try { const response = await fetch('/api/state', {cache: 'no-store'}); const payload = await response.json(); if (!response.ok || payload.error) throw new Error(payload.error || 'State request failed'); render(payload); }
  catch (error) { text(ui.updated, 'Update failed'); text(ui.warning, error.message || 'Run state could not be loaded'); ui.warning.classList.remove('hidden'); }
}
ui.toggle.addEventListener('click', () => { paused = !paused; ui.toggle.setAttribute('aria-pressed', String(paused)); text(ui.toggle, paused ? 'Resume updates' : 'Pause updates'); text(ui.updated, paused ? 'Updates paused' : 'Refreshing…'); if (!paused) refresh(); });
refresh(); setInterval(refresh, 2000);
</script>
</body>
</html>
'''
