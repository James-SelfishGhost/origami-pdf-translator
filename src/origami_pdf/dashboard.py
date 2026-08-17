"""Loopback-only dashboard for inspecting and reviewing one artifact run."""

from __future__ import annotations

import hashlib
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
from pydantic import ValidationError

from . import review_editor, review_rerun
from .progress import (
    PROGRESS_ARTIFACT_NAME,
    PageProgressState,
    RunProgress,
    read_progress,
)

HOST = "127.0.0.1"
_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_REVIEW_BODY_BYTES = 4 * 1024 * 1024
_MAX_PREVIEW_SOURCE_BYTES = 32 * 1024 * 1024
_MAX_PREVIEW_WIDTH_PX = 1200
_MAX_PREVIEW_HEIGHT_PX = 1600
_MAX_PREVIEW_PIXELS = (_MAX_PREVIEW_WIDTH_PX + 1) * (_MAX_PREVIEW_HEIGHT_PX + 1)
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
        "frame-ancestors 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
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
        for reference in (
            root / "full-book" / "book.source-reference.pdf",
            root / "packet" / "packet.source-reference.pdf",
        ):
            packet_source = _artifact_descriptor(root, reference)
            if packet_source is not None:
                break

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
    handler = partial(RunRequestHandler, run_dir=root)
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
    if relative.is_absolute() or any(
        part in ("", ".", "..") for part in relative.parts
    ):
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


def render_pdf_page_png(
    path: Path,
    *,
    page_index: int = 0,
    page_count: int | None = None,
    max_width_px: int = _MAX_PREVIEW_WIDTH_PX,
    max_height_px: int = _MAX_PREVIEW_HEIGHT_PX,
) -> bytes:
    """Render one bounded PNG preview of exactly one page of a local PDF.

    ``page_count`` asserts the exact page count the caller requires, so a
    single-page proof preview and a whole-book source preview share one bounded
    renderer without either accepting the other's document shape. The pixel
    bounds may only be narrowed, never raised above the module ceilings, so a
    contact-sheet thumbnail and a large page preview stay equally bounded.
    """

    if not 0 < max_width_px <= _MAX_PREVIEW_WIDTH_PX:
        raise ValueError("PDF preview width bound is invalid")
    if not 0 < max_height_px <= _MAX_PREVIEW_HEIGHT_PX:
        raise ValueError("PDF preview height bound is invalid")

    metadata = path.stat()
    if metadata.st_size <= 0 or metadata.st_size > _MAX_PREVIEW_SOURCE_BYTES:
        raise ValueError("PDF preview source is oversized")
    image: Any = None
    try:
        document = pdfium.PdfDocument(str(path))
    except Exception as error:
        raise ValueError("PDF preview source could not be opened") from error
    try:
        if page_count is not None and len(document) != page_count:
            raise ValueError(f"PDF preview source must have {page_count} pages")
        if not 0 <= page_index < len(document):
            raise ValueError("PDF preview page is outside the document")
        page = document[page_index]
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
                max_width_px / width_pt,
                max_height_px / height_pt,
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
            image.width > max_width_px + 1
            or image.height > max_height_px + 1
            or image.width * image.height > _MAX_PREVIEW_PIXELS
        ):
            raise ValueError("rendered PDF preview is oversized")
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
    finally:
        image.close()


class RunRequestHandler(BaseHTTPRequestHandler):
    server_version = "OrigamiRun/1"

    def __init__(self, *args: Any, run_dir: Path, **kwargs: Any) -> None:
        self.run_dir = run_dir
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        self._dispatch(send_body=True)

    def do_HEAD(self) -> None:
        self._dispatch(send_body=False)

    def do_PUT(self) -> None:
        self._dispatch_put()

    def do_POST(self) -> None:
        self._dispatch_post()

    def do_PATCH(self) -> None:
        self._dispatch_unsupported_method()

    def do_DELETE(self) -> None:
        self._dispatch_unsupported_method()

    def do_OPTIONS(self) -> None:
        self._dispatch_unsupported_method()

    def _review_editor_page(self) -> bytes:
        """Return the review editor document served at this handler's root."""

        return _DASHBOARD_HTML.encode("utf-8")

    def _dispatch(self, *, send_body: bool) -> None:
        target = urlsplit(self.path)
        if target.path == "/":
            self._send(
                HTTPStatus.OK,
                self._review_editor_page(),
                "text/html; charset=utf-8",
                cache_control="no-store",
                send_body=send_body,
            )
            return
        if target.path == "/api/state":
            try:
                state = build_run_state(self.run_dir)
            except Exception as error:  # noqa: BLE001 -- keep partial runs inspectable
                self._send_api_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"run state could not be read: {error}"},
                    send_body=send_body,
                )
                return
            self._send_api_json(HTTPStatus.OK, state, send_body=send_body)
            return
        if target.path == "/api/review":
            self._send_review_state(None, send_body=send_body)
            return
        page_index = self._review_page_index(target.path)
        if page_index is not None:
            self._send_review_state(page_index, send_body=send_body)
            return
        if self._review_put_target(target.path) is not None:
            self._send_method_not_allowed(("PUT",), send_body=send_body)
            return
        if self._review_rerun_page_index(target.path) is not None:
            self._send_method_not_allowed(("POST",), send_body=send_body)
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
                body = render_pdf_page_png(artifact, page_count=1)
            except Exception:  # noqa: BLE001 -- malformed PDFs are unavailable previews
                self._send_error(HTTPStatus.NOT_FOUND, "Preview unavailable", send_body)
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
                artifact = resolve_artifact_path(
                    self.run_dir, target.path[len(prefix) :]
                )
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
        self._send_not_found(target.path, send_body=send_body)

    def _dispatch_put(self) -> None:
        target = urlsplit(self.path)
        put_target = self._review_put_target(target.path)
        if put_target is None:
            allowed = self._allowed_methods(target.path)
            if allowed is not None:
                self._send_method_not_allowed(allowed, send_body=True)
            else:
                self._send_not_found(target.path, send_body=True)
            return
        try:
            envelope = self._read_json_body()
        except (ValueError, RecursionError) as error:
            self._send_api_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"malformed JSON request: {error}"},
                send_body=True,
            )
            return
        except Exception as error:  # noqa: BLE001 -- map request I/O failures
            self._send_api_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"request body could not be read: {error}"},
                send_body=True,
            )
            return

        operation, page_index = put_target
        try:
            if operation == "revision":
                result = review_editor.put_translation_revision(
                    self.run_dir, cast(int, page_index), envelope
                )
            elif operation == "book-decision":
                result = review_editor.put_book_decision(self.run_dir, envelope)
            elif operation == "glossary":
                result = review_editor.put_glossary(self.run_dir, envelope)
            else:
                result = review_editor.put_review_decisions(self.run_dir, envelope)
        except IndexError as error:
            self._send_api_json(
                HTTPStatus.NOT_FOUND,
                {"error": str(error)},
                send_body=True,
            )
            return
        except review_editor.ReviewEditorBusy as error:
            self._send_api_json(
                HTTPStatus.LOCKED,
                {"error": str(error), "lock": error.lock_path},
                send_body=True,
            )
            return
        except review_editor.ReviewEditorConflict as error:
            self._send_api_json(
                HTTPStatus.CONFLICT,
                {"error": str(error), "current_sha256": error.current_sha256},
                send_body=True,
            )
            return
        except (review_editor.ReviewEditorValidationError, ValidationError) as error:
            self._send_api_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(error)},
                send_body=True,
            )
            return
        except Exception as error:  # noqa: BLE001 -- persistence failures stay server-side
            self._send_api_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"review artifact could not be persisted: {error}"},
                send_body=True,
            )
            return
        self._send_api_json(HTTPStatus.OK, result, send_body=True)

    def _dispatch_post(self) -> None:
        target = urlsplit(self.path)
        page_index = self._review_rerun_page_index(target.path)
        if page_index is None:
            self._dispatch_unsupported_method()
            return
        try:
            request = self._read_json_body()
        except (ValueError, RecursionError) as error:
            self._send_api_json(
                HTTPStatus.BAD_REQUEST,
                {"error": f"malformed JSON request: {error}"},
                send_body=True,
            )
            return
        except Exception as error:  # noqa: BLE001 -- map request I/O failures
            self._send_api_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"request body could not be read: {error}"},
                send_body=True,
            )
            return
        try:
            result = review_rerun.run_page_rerun(self.run_dir, page_index, request)
        except IndexError as error:
            self._send_api_json(
                HTTPStatus.NOT_FOUND, {"error": str(error)}, send_body=True
            )
            return
        except review_rerun.ReviewRerunBusy as error:
            self._send_api_json(
                HTTPStatus.LOCKED,
                {"error": str(error), "lock": error.lock_path},
                send_body=True,
            )
            return
        except review_rerun.ReviewRerunConflict as error:
            self._send_api_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(error),
                    "current": error.current,
                    "required_inputs": [
                        entry.model_dump(mode="json") for entry in error.required
                    ],
                },
                send_body=True,
            )
            return
        except review_rerun.ReviewRerunUnavailable as error:
            self._send_api_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(error), "unavailable": error.missing},
                send_body=True,
            )
            return
        except (review_rerun.ReviewRerunValidationError, ValidationError) as error:
            self._send_api_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(error)},
                send_body=True,
            )
            return
        except Exception as error:  # noqa: BLE001 -- rerun failures stay server-side
            self._send_api_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"the page rerun could not complete: {error}"},
                send_body=True,
            )
            return
        self._send_api_json(HTTPStatus.OK, result, send_body=True)

    def _dispatch_unsupported_method(self) -> None:
        target = urlsplit(self.path)
        allowed = self._allowed_methods(target.path)
        if allowed is None:
            self._send_not_found(target.path, send_body=True)
            return
        self._send_method_not_allowed(allowed, send_body=True)

    def _send_review_state(self, page_index: int | None, *, send_body: bool) -> None:
        try:
            state = review_editor.build_review_state(self.run_dir, page_index)
        except IndexError as error:
            self._send_api_json(
                HTTPStatus.NOT_FOUND, {"error": str(error)}, send_body=send_body
            )
            return
        except (review_editor.ReviewEditorValidationError, ValidationError) as error:
            self._send_api_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": str(error)},
                send_body=send_body,
            )
            return
        except Exception as error:  # noqa: BLE001 -- malformed runs remain inspectable
            self._send_api_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"review state could not be read: {error}"},
                send_body=send_body,
            )
            return
        self._send_api_json(HTTPStatus.OK, state, send_body=send_body)

    def _body_length(self, *, content_type: str, limit: int) -> int:
        """Validate one exact, bounded, non-chunked request framing."""

        content_types = self.headers.get_all("Content-Type", [])
        if (
            len(content_types) != 1
            or content_types[0].partition(";")[0].strip().lower() != content_type
        ):
            raise ValueError(f"Content-Type must be {content_type}")
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError("Transfer-Encoding is not supported")
        content_lengths = self.headers.get_all("Content-Length", [])
        if len(content_lengths) != 1:
            raise ValueError("exactly one Content-Length header is required")
        encoded_length = content_lengths[0].strip()
        if not encoded_length.isascii() or not encoded_length.isdigit():
            raise ValueError("Content-Length must be a non-negative decimal integer")
        content_length = int(encoded_length)
        if content_length > limit:
            self.close_connection = True
            raise ValueError(f"request body exceeds {limit} bytes")
        return content_length

    def _read_json_bytes(self, *, limit: int = _MAX_REVIEW_BODY_BYTES) -> bytes:
        """Read one bounded JSON request body without interpreting it."""

        return self.rfile.read(
            self._body_length(content_type="application/json", limit=limit)
        )

    def _read_json_body(self) -> Any:
        return json.loads(self._read_json_bytes())

    @staticmethod
    def _review_page_index(path: str) -> int | None:
        prefix = "/api/review/pages/"
        if not path.startswith(prefix):
            return None
        encoded_index = path[len(prefix) :]
        if (
            not encoded_index
            or not encoded_index.isascii()
            or not encoded_index.isdigit()
        ):
            return None
        try:
            return int(encoded_index)
        except ValueError:
            return None

    @classmethod
    def _review_put_target(cls, path: str) -> tuple[str, int | None] | None:
        revision_suffix = "/revision"
        if path.endswith(revision_suffix):
            page_index = cls._review_page_index(path[: -len(revision_suffix)])
            if page_index is not None:
                return "revision", page_index
        fixed = {
            "/api/review/book-decision": "book-decision",
            "/api/review/glossary": "glossary",
            "/api/review/decisions": "decisions",
        }
        operation = fixed.get(path)
        return (operation, None) if operation is not None else None

    @classmethod
    def _review_rerun_page_index(cls, path: str) -> int | None:
        suffix = "/rerun"
        if not path.endswith(suffix):
            return None
        return cls._review_page_index(path[: -len(suffix)])

    @classmethod
    def _allowed_methods(cls, path: str) -> tuple[str, ...] | None:
        if (
            path in {"/", "/api/state", "/api/review"}
            or cls._review_page_index(path) is not None
            or path.startswith(("/artifact/", "/preview/"))
        ):
            return "GET", "HEAD"
        if cls._review_rerun_page_index(path) is not None:
            return ("POST",)
        if cls._review_put_target(path) is not None:
            return ("PUT",)
        return None

    def _send_method_not_allowed(
        self, allowed: tuple[str, ...], *, send_body: bool
    ) -> None:
        self._send_api_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"error": "method not allowed"},
            send_body=send_body,
            extra_headers={"Allow": ", ".join(allowed)},
        )

    def _send_not_found(self, path: str, *, send_body: bool) -> None:
        if path.startswith("/api/"):
            self._send_api_json(
                HTTPStatus.NOT_FOUND,
                {"error": "route not found"},
                send_body=send_body,
            )
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Route not found", send_body)

    def _send_api_json(
        self,
        status: HTTPStatus,
        value: object,
        *,
        send_body: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        self._send(
            status,
            body,
            "application/json; charset=utf-8",
            cache_control="no-store, no-cache, must-revalidate",
            send_body=send_body,
            extra_headers={
                "Pragma": "no-cache",
                "Expires": "0",
                **(extra_headers or {}),
            },
        )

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
    candidates = (
        root / PROGRESS_ARTIFACT_NAME,
        root / "packet" / PROGRESS_ARTIFACT_NAME,
    )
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
    book_audit_path = root / "full-book" / "book.audit.json"
    candidates: list[Path] = [book_audit_path]
    if progress is not None and progress_path is not None and progress.result_artifact:
        pointed = _confined_existing(
            root, progress_path.parent / Path(progress.result_artifact), ".json"
        )
        if pointed is not None:
            candidates.append(pointed)
        else:
            warnings.append("progress result artifact is missing or outside the run")
    candidates.append(root / "packet" / "packet.audit.json")

    seen: set[Path] = set()
    for candidate in candidates:
        is_book_audit = candidate == book_audit_path
        resolved = _confined_existing(root, candidate, ".json")
        if resolved is None or resolved in seen:
            continue
        seen.add(resolved)
        label = "full-book audit" if is_book_audit else "packet audit"
        value = _read_optional_json(resolved, warnings, label)
        if not value:
            continue
        if is_book_audit:
            stale_reason = _stale_book_audit_reason(root, resolved, value)
            if stale_reason is not None:
                warnings.append(
                    "full-book audit is stale and was excluded from current checks: "
                    f"{stale_reason}; projecting live ledger/page evidence"
                )
                return {}, None
        return value, resolved
    return {}, None


def _stale_book_audit_reason(
    root: Path, audit_path: Path, audit: dict[str, Any]
) -> str | None:
    """Explain why a finalized aggregate no longer binds current canonical proof."""

    audit_mtime = _mtime_ns(audit_path)
    document_id = audit.get("document_id")
    if not isinstance(document_id, str):
        return "its document identity is missing"

    decision_path = root / "full-book" / "book.decision.json"
    decision_file = _confined_existing(root, decision_path, ".json")
    recorded_decision = audit.get("decision_sha256")
    if not isinstance(recorded_decision, str):
        return "its book decision binding is missing"
    if decision_file is None:
        return "its recorded book decision is missing"
    if _sha256_file(decision_file) != recorded_decision:
        return "the canonical book decision digest changed"
    if _mtime_ns(decision_file) > audit_mtime:
        return "the canonical book decision is newer than the audit"

    raw_indexes = audit.get("page_indexes")
    raw_pages = audit.get("pages")
    if not isinstance(raw_indexes, list) or not isinstance(raw_pages, list):
        return "its page evidence binding is missing"
    if any(
        not isinstance(index, int) or isinstance(index, bool) or index < 0
        for index in raw_indexes
    ) or raw_indexes != sorted(set(raw_indexes)):
        return "its page index binding is invalid"
    pages: dict[int, dict[str, Any]] = {}
    for page in raw_pages:
        if not isinstance(page, dict):
            continue
        page_index = page.get("page_index")
        if isinstance(page_index, int) and not isinstance(page_index, bool):
            pages[page_index] = page
    if list(pages) != raw_indexes:
        return "its page results do not exactly cover the decided pages"

    ledger_path = root / "full_book.ledger.json"
    ledger_file = _confined_existing(root, ledger_path, ".json")
    ledger_by_index: dict[int, dict[str, Any]] | None = None
    if ledger_file is not None:
        ledger = _read_freshness_json(ledger_file, limit=64 * 1024 * 1024)
        if ledger is None:
            return "the canonical full-book ledger is unavailable"
        if _mtime_ns(ledger_file) > audit_mtime:
            return "the canonical full-book ledger is newer than the audit"
        spec = ledger.get("spec")
        if not isinstance(spec, dict) or spec.get("document_id") != document_id:
            return "the canonical full-book ledger belongs to another document"
        ledger_pages = ledger.get("pages")
        if not isinstance(ledger_pages, list):
            return "the canonical full-book ledger has no page evidence"
        ledger_by_index = {}
        for page in ledger_pages:
            if not isinstance(page, dict):
                continue
            page_index = page.get("page_index")
            if isinstance(page_index, int) and not isinstance(page_index, bool):
                ledger_by_index[page_index] = page

    for page_index in raw_indexes:
        evidence_path = (
            root
            / "full-book"
            / "pages"
            / f"page-{page_index + 1:04d}"
            / "page.evidence.json"
        )
        evidence_file = _confined_existing(root, evidence_path, ".json")
        if evidence_file is None:
            return f"canonical page {page_index + 1} evidence is unavailable"
        evidence = _read_freshness_json(evidence_file)
        if evidence is None:
            return f"canonical page {page_index + 1} evidence is unavailable"
        if (
            evidence.get("document_id") != document_id
            or evidence.get("page_index") != page_index
            or evidence.get("result") != pages[page_index]
        ):
            return f"canonical page {page_index + 1} proof changed"
        if _mtime_ns(evidence_file) > audit_mtime:
            return f"canonical page {page_index + 1} evidence is newer than the audit"

        if ledger_by_index is not None:
            page_ledger = ledger_by_index.get(page_index)
            stages = (
                page_ledger.get("stages") if isinstance(page_ledger, dict) else None
            )
            proof_stage = (
                next(
                    (
                        stage
                        for stage in stages
                        if isinstance(stage, dict) and stage.get("stage") == "proof"
                    ),
                    None,
                )
                if isinstance(stages, list)
                else None
            )
            expected_artifact = evidence_path.relative_to(root).as_posix()
            evidence_sha256 = _sha256_file(evidence_file)
            if (
                not isinstance(proof_stage, dict)
                or proof_stage.get("state") not in {"complete", "needs_review"}
                or proof_stage.get("output_artifact") != expected_artifact
                or proof_stage.get("output_sha256") != evidence_sha256
            ):
                return f"the ledger proof evidence for page {page_index + 1} changed"

        page_result = pages[page_index]
        output_pdf = _bound_artifact(root, page_result.get("output_pdf"), ".pdf")
        output_sha256 = page_result.get("output_pdf_sha256")
        if isinstance(output_sha256, str) and (
            output_pdf is None or _sha256_file(output_pdf) != output_sha256
        ):
            return f"canonical page {page_index + 1} proof PDF changed"
        declared_proof_json = page_result.get("proof_artifact_json")
        proof_json = _bound_artifact(root, declared_proof_json, ".json")
        if isinstance(declared_proof_json, str):
            if proof_json is None:
                return f"canonical page {page_index + 1} proof audit is unavailable"
            if _mtime_ns(proof_json) > audit_mtime:
                return f"canonical page {page_index + 1} proof audit changed"
    return None


def _read_freshness_json(
    path: Path, *, limit: int = _MAX_JSON_BYTES
) -> dict[str, Any] | None:
    try:
        with path.open("rb") as stream:
            payload = stream.read(limit + 1)
        if len(payload) > limit:
            return None
        value = json.loads(payload)
        return value if isinstance(value, dict) and value else None
    except (OSError, UnicodeError, TypeError, ValueError, json.JSONDecodeError):
        return None


def _bound_artifact(root: Path, value: Any, suffix: str) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    candidate = Path(value).expanduser()
    return _confined_existing(
        root, candidate if candidate.is_absolute() else root / candidate, suffix
    )


def _sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def _mtime_ns(path: Path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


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


def _read_optional_json(path: Path, warnings: list[str], label: str) -> dict[str, Any]:
    try:
        with path.open("rb") as stream:
            payload = stream.read(_MAX_JSON_BYTES + 1)
        if len(payload) > _MAX_JSON_BYTES:
            raise ValueError(f"exceeds {_MAX_JSON_BYTES} bytes")
        value = json.loads(payload)
        if not isinstance(value, dict):
            raise TypeError("root must be a JSON object")
        return value
    except (
        OSError,
        UnicodeError,
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        warnings.append(f"{label} is unavailable: {error}")
        return {}


def _artifact_from_value(root: Path, base: Path, value: Any) -> dict[str, Any] | None:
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
    page_directory = f"page-{page_index + 1:04d}"
    for source_root in (
        root / "full-book" / "post-clean" / page_directory,
        root / "milestone4" / "post-clean" / page_directory,
    ):
        if not source_root.is_dir():
            continue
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


_DASHBOARD_HTML = r"""<!doctype html>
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
.filters,.form-fields{display:grid;gap:.6rem}.filters{margin:.8rem 0}.filters label,.field{display:grid;gap:.2rem;font-size:.75rem;font-weight:700}.filters input,.filters select,.field input,.field select,.field textarea{width:100%;padding:.5rem;border:1px solid var(--rule);background:var(--sheet)}#queue-rail{list-style:none;padding:0;margin:0}.queue-card{margin:.5rem 0;border:1px solid var(--rule);background:var(--sheet)}.queue-card.selected{border-color:var(--blue);box-shadow:inset 3px 0 var(--blue)}.queue-select{width:100%;border:0;background:transparent;text-align:left;padding:.7rem}.queue-top{display:flex;justify-content:space-between;font:700 .7rem var(--mono)}.queue-meta{display:block;color:var(--muted);font-size:.75rem;margin-top:.3rem}.region-nav{display:flex;gap:.5rem;align-items:end;margin:1rem 0}.region-nav label{display:grid;gap:.2rem;flex:1}.region-nav select{padding:.5rem;background:var(--sheet);border:1px solid var(--rule)}.fallback-banner{padding:.75rem;border:1px solid var(--amber);background:#eee4ce;font-weight:700}.tri-pane{position:relative;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1px;background:var(--ink);border:1px solid var(--ink)}.tri-pane::after{content:"";position:absolute;z-index:3;top:-5px;bottom:-5px;left:66%;width:1px;background:var(--vermilion);transform:rotate(2.5deg)}.canvas{position:relative}.overlay{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.overlay polygon{fill:rgb(216 74 50 / 18%);stroke:var(--vermilion);stroke-width:.006}.evidence-grid,.forms{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1rem;margin-top:1rem}.evidence-card,.editor-form{border-top:3px solid var(--blue);padding:.8rem;background:var(--sheet)}.crop img{width:100%;max-height:12rem;object-fit:contain}.form-fields{grid-template-columns:1fr 1fr;margin-top:.7rem}.wide{grid-column:1/-1}.field textarea{min-height:4rem}.form-meta{margin-top:.6rem;padding:.5rem;background:var(--paper);font:.65rem var(--mono);color:var(--muted)}.form-actions{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap;margin-top:.6rem}.primary{background:var(--blue);color:var(--sheet);border-color:var(--blue)}.form-status{margin:0;font-size:.75rem;flex:1}.form-status[data-kind=error]{color:var(--vermilion);font-weight:700}.form-status[data-kind=drift]{color:var(--amber);font-weight:700}.unsupported{padding:.7rem;background:var(--paper);color:var(--muted)}@media(max-width:1050px){.tri-pane{grid-template-columns:1fr}.tri-pane::after{display:none}}@media(max-width:700px){.forms,.evidence-grid,.form-fields{grid-template-columns:1fr}.wide{grid-column:auto}}
.readings{margin:.35rem 0 0;padding-left:1.1rem;font:.72rem/1.5 var(--mono)}.readings b{color:var(--blue)}.field .label{margin-bottom:.15rem}.field input[type=checkbox]{width:auto;justify-self:start}#residue-evidence{margin:.3rem 0 0;font-size:.7rem;overflow-wrap:anywhere}.form-status[data-kind=success]{color:var(--washi);font-weight:700}
.rerun-panel{margin:1.5rem 0;border:1px solid var(--ink);border-top:5px solid var(--vermilion);background:var(--sheet);padding:1rem}.rerun-panel h2{margin-top:0}.rerun-grid{display:grid;grid-template-columns:minmax(14rem,1fr) minmax(12rem,1fr);gap:.8rem}.rerun-warning{grid-column:1/-1;border-left:4px solid var(--amber);background:#eee4ce;padding:.75rem;font-weight:700}.rerun-pins{grid-column:1/-1;margin:0;padding:.7rem .7rem .7rem 1.8rem;background:var(--paper);font:.7rem/1.5 var(--mono);overflow-wrap:anywhere}.rerun-record{grid-column:1/-1;border-top:1px solid var(--rule);padding-top:.7rem}.rerun-actions{grid-column:1/-1;display:flex;align-items:center;gap:.75rem;flex-wrap:wrap}.rerun-actions button{padding:.65rem .9rem}.rerun-status{margin:0;flex:1;font-size:.8rem}.rerun-status[data-kind=error]{color:var(--vermilion);font-weight:700}.rerun-status[data-kind=needs_review]{color:var(--amber);font-weight:700}.rerun-status[data-kind=success]{color:var(--washi);font-weight:700}@media(max-width:700px){.rerun-grid{grid-template-columns:1fr}.rerun-warning,.rerun-pins,.rerun-record,.rerun-actions{grid-column:auto}}
html,body{height:100%}body{display:flex;flex-direction:column;overflow:hidden}.masthead{padding:.7rem clamp(1rem,4vw,3.5rem)}.summary{flex:0 0 auto}.summary>section{padding:.65rem clamp(1rem,3vw,2rem)}.workspace{flex:1;min-height:0;width:100%;overflow:hidden}.rail,.inspector{min-height:0;overflow-y:auto}.rail{padding-top:1rem}.rail-modes{display:grid;grid-template-columns:1fr 1fr;gap:.35rem;margin:.65rem 0}.rail-modes button{border:1px solid var(--rule);background:var(--sheet);padding:.55rem;cursor:pointer}.rail-modes button[aria-pressed=true]{border-color:var(--blue);background:var(--blue);color:var(--sheet)}.rail-count{margin:.5rem 0;color:var(--muted);font:.72rem/1.4 var(--mono)}.queue-card{margin:.35rem 0}.queue-select{padding:.55rem .65rem}.page-ready{color:#426d4f}.page-blocked{color:var(--amber)}.page-nav{display:flex;gap:.45rem;flex-wrap:wrap}.page-nav button,.region-nav button{border:1px solid var(--ink);background:var(--sheet);padding:.5rem .7rem;cursor:pointer}.page-nav button:disabled{opacity:.35;cursor:not-allowed}.tri-pane{grid-template-columns:repeat(2,minmax(0,1fr));margin-top:.85rem}.tri-pane::after{display:none}.viewer{min-height:min(72vh,56rem)}.viewer object,.viewer img{height:min(72vh,56rem)}.highlight-note{margin:.75rem 0 0;padding:.55rem .75rem;background:var(--vermilion-pale);border-left:4px solid var(--vermilion);font-size:.82rem}.technical-tools{margin:1rem 0 2rem;border:1px solid var(--rule);background:var(--sheet)}.technical-tools>summary{cursor:pointer;padding:.85rem 1rem;font-weight:750;background:#eef3f3}.technical-body{padding:0 1rem 1rem}.fallback-banner{margin-top:.75rem}.inspector-header{position:sticky;top:0;z-index:5;background:var(--paper);padding-top:.25rem}.page-card-clear{border-left:4px solid var(--washi)}.page-card-blocked{border-left:4px solid var(--amber)}@media(max-width:850px){body{height:auto;overflow:auto}.workspace{overflow:visible}.rail,.inspector{overflow:visible}.tri-pane{grid-template-columns:1fr}.viewer,.viewer object,.viewer img{height:65vh}}
.viewer .canvas{position:relative;display:inline-block;max-width:100%;max-height:min(72vh,56rem);line-height:0}.viewer .canvas>img{display:block;width:auto;height:auto;max-width:100%;max-height:min(72vh,56rem)}.working-text{position:absolute;display:flex;align-items:center;justify-content:center;overflow:hidden;padding:1px 3px;background:rgb(255 255 255 / 94%);color:#17212b;text-align:center;line-height:1.05;border:1px solid rgb(20 40 61 / 20%);box-shadow:0 0 0 1px rgb(255 255 255 / 45%)}.working-text.needs-review{border:2px dashed var(--amber);background:rgb(255 247 220 / 96%)}.working-text.missing{color:#7a4b0b;font-weight:700}.proof-kind{font:.7rem/1.2 var(--mono);color:var(--muted);text-transform:uppercase}.proof-kind.working{color:var(--amber);font-weight:700}
.working-text{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word}
</style>
</head>
<body>
<header class="masthead"><div class="masthead-line"><div><div class="kicker">Local drafting table / persisted review</div><h1>Origami translation editor</h1></div><div class="refresh"><span id="last-updated" aria-live="polite">Loading…</span><button id="refresh-toggle">Pause updates</button></div></div></header>
<section class="summary"><section><div class="label">Book status</div><div id="run-status" class="metric">Loading</div><progress id="run-progress" max="1"></progress></section><section><div class="label">Rendered proofs</div><div id="page-metric" class="metric">—</div></section><section><div class="label">Open issues</div><div id="queue-metric" class="metric">—</div><div id="queue-digest" class="stage mono"></div></section></section>
<div id="warning" class="notice hidden" role="alert"></div>
<div class="workspace"><nav id="page-rail" class="rail" aria-label="Book pages and review issues"><div class="label">Review browser</div><div class="rail-modes"><button id="mode-pages" type="button" aria-pressed="true">Book pages</button><button id="mode-issues" type="button" aria-pressed="false">Issues</button></div><div class="filters"><label>Find<input id="filter-text" type="search" placeholder="Page or issue"></label><label>Priority<select id="filter-priority"><option value="">All</option><option>P0</option><option>P1</option><option>P2</option><option>P3</option></select></label><label>Category<select id="filter-category"><option value="">All</option></select></label></div><p id="rail-count" class="rail-count"></p><ol id="queue-rail"></ol><p id="rail-help" class="stage">Choose a page to compare source and English proof.</p></nav>
<main id="inspector" class="inspector"><div id="empty-state"><h2>Reading review artifacts</h2><p>Waiting for the server projection.</p></div><div id="page-view" class="hidden">
<header class="inspector-header"><div><div id="page-position" class="label"></div><h2 id="page-title"></h2><div id="page-stage" class="stage"></div></div><div class="page-nav"><button id="prev-page" type="button">← Previous page</button><button id="next-page" type="button">Next page →</button><span id="page-state" class="state-chip"></span></div></header>
<div id="highlight-note" class="highlight-note hidden"></div>
<div id="source-fallback" class="fallback-banner hidden">Source fallback: the review-draft pane shows source because no draft page exists. This is not translated proof.</div>
<section class="tri-pane"><figure class="proof-panel"><figcaption><b>Japanese source</b></figcaption><div id="source-viewer" class="viewer"></div></figure><figure id="output-viewer" class="proof-panel"><figcaption><b>Best available English</b><span id="proof-kind" class="proof-kind"></span></figcaption><div id="proof-viewer" class="viewer"></div></figure></section>
<details id="technical-tools" class="technical-tools"><summary>Technical review tools</summary><div class="technical-body"><div class="region-nav"><button id="prev-region">←</button><label>OCR region<select id="region-select"></select></label><button id="next-region">→</button></div><section class="evidence-grid"><article class="evidence-card"><h3>Tight crop</h3><div id="tight-crop" class="crop"></div></article><article class="evidence-card"><h3>Context crop</h3><div id="context-crop" class="crop"></div></article><article class="evidence-card"><h3>Text context & neighbors</h3><div id="text-context"></div></article><article class="evidence-card"><h3>Exact evidence</h3><ul id="evidence-list"></ul></article></section>
<section id="rerun-panel" class="rerun-panel"><h2>One-page rerun</h2><p class="stage">Runs only the selected source page from exact persisted queue, ledger, and input digests. It never finalizes the book.</p><form id="rerun-form" class="rerun-grid"><label class="field">Action combination<select id="rerun-combination" name="plan"></select></label><label class="field">Reviewer<input name="reviewer" autocomplete="off"></label><label class="field wide">Reason<textarea name="reason"></textarea></label><div id="rerun-network-warning" class="rerun-warning hidden" role="note"></div><div class="wide"><div class="label">Pinned request inputs</div><ul id="rerun-pins" class="rerun-pins"></ul></div><div class="rerun-record"><div class="label">Last persisted rerun record</div><p id="rerun-last-record" class="mono">No persisted rerun record.</p></div><div class="rerun-actions"><button id="rerun-submit" class="primary" type="submit">Run selected page</button><p id="rerun-status" class="rerun-status" role="status" aria-live="polite"></p></div></form></section>
<p id="rerun-config-status" class="rerun-status mono" role="status"></p>
<h2>Persisted decision sheets</h2><p class="stage">Dirty sheets stay pinned to the artifact and digest they loaded. Polling shows drift without rebasing; reload is the explicit discard.</p>
<section class="forms">
<form id="revision-form" class="editor-form" data-kind="translation_revision"><h3>Translation revision</h3><div class="form-fields"><label class="field">Disposition<select name="disposition"><option>accepted</option><option>revised</option><option>needs_review</option><option>false_positive</option></select></label><label class="field">Severity<select name="severity"><option>info</option><option>warning</option><option>error</option><option>critical</option></select></label><label class="field">Reviewer<input name="reviewer" autocomplete="off"></label><label class="field">Category<input name="category" value="translation"></label><label class="field wide">English<textarea name="english"></textarea></label><label class="field wide">Rationale<textarea name="rationale"></textarea></label></div><div class="form-meta">Edits one region of <b class="scope">—</b>. Page coverage, every other region, and the recorded reviewer model stay exactly as persisted. Expected digest: <b class="digest">none</b></div><div class="form-actions"><button class="primary" type="submit">Save translation revision</button><button class="reload" type="button">Reload persisted</button><p class="form-status"></p></div></form>
<form id="finding-form" class="editor-form" data-kind="review_decisions"><h3>Exact finding decision</h3><div class="form-fields"><label class="field">Action<select name="action"><option>confirmed</option><option>rejected</option><option>waived</option><option>adjudicated</option></select></label><label class="field">Reviewer<input name="reviewer" autocomplete="off"></label><label class="field wide">Reason<textarea name="reason"></textarea></label><label class="field">OCR resolution<select name="resolution"><option>unresolved</option><option>primary</option><option>secondary</option><option>equivalent</option></select></label><label class="field">Equivalent adopts<select name="adopt"><option>primary</option><option>secondary</option></select></label><div class="field wide"><span class="label">Disputed OCR readings — server evidence; persisted OCR is never edited</span><ul id="ocr-readings" class="readings"><li>Select an OCR disagreement finding.</li></ul></div></div><div class="form-meta">Decides <b class="scope">—</b> against the exact evidence digests the queue derived it from. Expected digest: <b class="digest">none</b></div><div class="form-actions"><button class="primary" type="submit">Save exact decision</button><button class="reload" type="button">Reload persisted</button><p class="form-status"></p></div></form>
<form id="glossary-form" class="editor-form" data-kind="glossary"><h3>Glossary &amp; applicability</h3><div class="form-fields"><label class="field">Source term<input name="source_term"></label><label class="field">English<input name="english"></label><label class="field">Status<select name="status"><option>candidate</option><option>accepted</option><option>rejected</option></select></label><label class="field">Reviewer<input name="reviewer" autocomplete="off"></label><label class="field">Glossary version<input name="glossary_version"></label><label class="field">Applicability here<select name="applicability"><option value="">No override</option><option>include</option><option>exclude</option></select></label><label class="field wide">Normalized variants (one per line)<textarea name="variants"></textarea></label><label class="field wide">Applicability reason<textarea name="reason"></textarea></label><label class="field wide">Notes<textarea name="notes"></textarea></label></div><div class="form-meta">Updates one term and one exact override for <b class="scope">—</b>. Unrelated entries and overrides are preserved, an override requires an explicitly accepted entry, and the term must occur in this region's source. Expected digest: <b class="digest">none</b></div><div class="form-actions"><button class="primary" type="submit">Save glossary</button><button class="reload" type="button">Reload persisted</button><p class="form-status"></p></div></form>
<form id="layout-form" class="editor-form" data-kind="book_decision"><h3>Layout, cleanup &amp; residue</h3><div class="form-fields"><label class="field">Reviewer<input name="reviewer" autocomplete="off"></label><label class="field">Orientation<select name="orientation"><option value="">Unchanged</option><option>horizontal</option><option>vertical</option></select></label><label class="field">Replacement box<input name="replacement" placeholder="left, top, right, bottom"></label><label class="field">Cleanup box<input name="cleanup" placeholder="left, top, right, bottom"></label><label class="field wide">Cleanup exclusions — preserve source pixels (one box per line)<textarea name="exclusions"></textarea></label><label class="field wide">Marker cleanup windows — re-enable the base mask (one box per line)<textarea name="markers"></textarea></label><label class="field wide">Supplemental cleanup — erase source text merged into this translation (one box per line)<textarea name="supplemental"></textarea></label><label class="field wide">Layout reason<textarea name="reason"></textarea></label><label class="field wide"><input type="checkbox" name="waive_residue"> Waive exact Japanese residue for this region</label><label class="field wide">Residue waiver reason<textarea name="waiver_reason"></textarea></label><div class="field wide"><span class="label">Current residue evidence</span><p id="residue-evidence" class="mono">—</p></div></div><div class="form-meta">Upserts one layout revision for <b class="scope">—</b>. Replacement, cleanup, exclusion, marker, supplemental cleanup, and orientation are separate normalized decisions and none authorizes another; a waiver binds only to the exact residue evidence path and digest. Expected digest: <b class="digest">none</b></div><div class="form-actions"><button class="primary" type="submit">Save layout decision</button><button class="reload" type="button">Reload persisted</button><p class="form-status"></p></div></form>
<section class="editor-form"><h3>OCR correction</h3><div class="unsupported">Disabled: no strict OCR correction consumer exists. Use exact OCR adjudication only for a projected OCR disagreement; source OCR stays immutable.</div><button disabled>Save OCR correction</button></section>
</section></div></details></div></main></div>
<script>
'use strict';
const $=x=>document.getElementById(x),A=x=>Array.isArray(x)?x:[],T=(n,v)=>n.textContent=v==null?'':String(v),C=x=>x==null?x:JSON.parse(JSON.stringify(x)),E=(f,n)=>f.elements[n],NOW=()=>new Date().toISOString();
const M={run:null,review:null,page:null,pageIndex:null,region:null,finding:null,mode:'pages',highlightRegion:false,dirty:new Set(),draft:{},paused:false,rerunPlan:null,rerunRunning:false,rerunNotice:null};
function S(){return M.page||M.review||{}}function Q(){return S().queue||{}}function items(){return A(Q().items)}function pages(){return A((M.review||{}).pages)}function sel(){return S().selected_page||{}}function regions(){return A(sel().regions)}function rid(r){return r&&r.region_id}function reg(){return regions().find(r=>rid(r)===M.region)||regions()[0]||null}function key(i){return i&&(i.finding_id||[i.page_index,i.region_id,i.category,i.stage].join(':'))}function pick(){return A(sel().queue_items).find(i=>key(i)===M.finding)||items().find(i=>key(i)===M.finding)||null}
function descriptor(k){let d=(S().editable||{})[k];return d?{supported:d.supported!==false,artifact:d.artifact,template:d.template,sha256:d.sha256,path:d.path}:{supported:false,artifact:null,template:null,sha256:null,path:null}}
function scopeOf(k){return k==='review_decisions'?'finding '+(M.finding||'none'):'page '+((sel().page_number)||'?')+' region '+(rid(reg())||'none')}
function pinDraft(k,d,scope){let base=d.artifact||d.template;return M.draft[k]={artifact:C(base),sha256:d.sha256==null?null:d.sha256,scope,path:d.path}}
function adoptSaved(k,payload){[M.review,M.page].forEach(state=>{let editable=state&&state.editable,current=editable&&editable[k];if(current){current.artifact=C(payload.artifact);current.template=null;current.sha256=payload.artifact_sha256;current.path=payload.path}});M.draft[k]={artifact:C(payload.artifact),sha256:payload.artifact_sha256,scope:scopeOf(k),path:payload.path}}
function blockDirtyNavigation(){if(!M.dirty.size)return false;M.dirty.forEach(k=>{let f=document.querySelector('form[data-kind="'+k+'"]'),st=f&&f.querySelector('.form-status'),draft=M.draft[k];if(st){T(st,'Unsaved draft for '+(draft&&draft.scope||'the current selection')+'. Save or reload it before changing page or region.');st.dataset.kind='drift'}});return true}
function req(f,n,label){let v=(E(f,n).value||'').trim();if(!v)throw Error(label+' is required.');return v}
function rerunProjection(){return sel().rerun||{}}
function rerunPlans(){return A(rerunProjection().plans)}
function chosenRerunPlan(){let plans=rerunPlans(),wanted=M.rerunPlan||E($('rerun-form'),'plan').value;return plans.find(p=>p.id===wanted)||plans.find(p=>p.available)||plans[0]||null}
function rerunRecordSummary(record){if(!record)return {text:'No persisted rerun record.',kind:''};let prefix='Persisted '+(record.state||'unknown')+' rerun '+(record.rerun_id||'without an id')+'. ';if(record.state==='running')return {text:'Running — '+prefix+'No completion is claimed while the record is running.',kind:'needs_review'};if(record.state==='needs_review')return {text:'Needs review — '+prefix+(record.detail||'The returned record requires reviewer attention.'),kind:'needs_review'};if(record.state==='failed')return {text:'Failed — '+prefix+(record.detail||'The returned record contains no failure detail.'),kind:'error'};if(record.state!=='complete')return {text:prefix+'The state is not recognized; completion is not claimed.',kind:'error'};let requested=A(record.requested_actions),proof=A(record.actions).find(a=>a.action==='proof'),audit=proof&&A(proof.after).find(a=>(a.artifact||'').endsWith('/audit.json')&&a.sha256);if(requested.includes('proof')){if(!proof||proof.state!=='complete'||!audit)return {text:prefix+'The record lacks returned complete proof action and audit evidence; proof completion is not claimed.',kind:'error'};return {text:'Complete — returned proof action is complete with persisted audit evidence '+audit.artifact+' · '+audit.sha256+'.',kind:'success'}}return {text:prefix+'Requested actions are complete. Page or proof completion is not claimed because this rerun returned no proof audit evidence.',kind:'success'}}
function setRerunNotice(text,kind){M.rerunNotice={pageIndex:sel().page_index,text,kind};renderRerun()}
function addRerunPin(list,text){let item=document.createElement('li');T(item,text);list.append(item)}
function renderRerunConfigStatus(){let config=rerunProjection().review_config||{},persisted=config.config||{},path=config.artifact&&config.artifact.path||'full-book/review/text-review.config.json',status=$('rerun-config-status');T(status,config.configured?'Network review configured only by '+path+': model '+(persisted.review_model||'unnamed')+', prompt '+(persisted.review_prompt_version||'unnamed')+'.':'Network review unavailable: '+(config.error||'strict persisted configuration is missing')+' Required artifact: '+path+'.');status.dataset.kind=config.configured?'success':'error'}
function renderRerun(){let form=$('rerun-form'),select=E(form,'plan'),plans=rerunPlans(),old=M.rerunPlan||select.value;select.replaceChildren(...plans.map(plan=>{let option=document.createElement('option');option.value=plan.id;option.disabled=!plan.available;T(option,plan.label+(plan.available?'':' — unavailable'));return option}));let selected=plans.find(plan=>plan.id===old)||plans.find(plan=>plan.available)||plans[0]||null;M.rerunPlan=selected&&selected.id;select.value=M.rerunPlan||'';let projection=rerunProjection(),config=projection.review_config||{},warning=$('rerun-network-warning');if(selected&&selected.network_review){let configured=config.config||{},description=config.configured?'This sends page evidence to the network review model explicitly persisted as '+(configured.review_model||'unnamed')+' with prompt '+(configured.review_prompt_version||'unnamed')+'. No model, provider, prompt, or price policy is inferred.':(config.error||'Network review configuration is unavailable; nothing will be inferred.');T(warning,'Network semantic review warning: '+description);warning.classList.remove('hidden')}else{warning.classList.add('hidden');T(warning,'')}let pins=$('rerun-pins');pins.replaceChildren();if(selected){addRerunPin(pins,'review queue · '+(selected.expected_queue_sha256||'unavailable'));addRerunPin(pins,'full-book ledger · '+(selected.expected_ledger_sha256||'unavailable'));A(selected.expected_inputs).forEach(input=>addRerunPin(pins,input.artifact+' · '+(input.sha256||'unavailable (persisted input absent)')));if(!A(selected.expected_inputs).length)addRerunPin(pins,'Required input pins unavailable: '+(selected.unavailable_reason||'server did not project them.'))}else addRerunPin(pins,'No supported rerun plan was projected by the server.');let last=projection.last_record||{},summary=rerunRecordSummary(last.record);T($('rerun-last-record'),summary.text+(last.artifact&&last.artifact.path?' Record: '+last.artifact.path+'.':''));let notice=M.rerunNotice&&M.rerunNotice.pageIndex===sel().page_index?M.rerunNotice:null,status=$('rerun-status');T(status,notice?notice.text:selected&&!selected.available?'Unavailable: '+(selected.unavailable_reason||'required persisted inputs are not configured.'):'');status.dataset.kind=notice?notice.kind:selected&&!selected.available?'error':'';$('rerun-submit').disabled=M.rerunRunning||!selected||!selected.available}
async function submitRerun(form){let plan=chosenRerunPlan(),page=sel().page_index;if(!plan||!plan.available){setRerunNotice('Unavailable: '+(plan&&plan.unavailable_reason||'the server did not project a runnable plan.'),'error');return}let reviewer,reason;try{reviewer=req(form,'reviewer','Reviewer');reason=req(form,'reason','Reason')}catch(error){setRerunNotice(error.message,'error');return}let request={schema_version:1,page_index:page,reviewer,reason,requested_at:NOW(),actions:C(plan.actions),expected_queue_sha256:plan.expected_queue_sha256,expected_ledger_sha256:plan.expected_ledger_sha256,expected_inputs:C(plan.expected_inputs)};M.rerunRunning=true;setRerunNotice('Submitting the exact pinned request. No completion is claimed until a persisted record returns.','');let response,payload;try{response=await fetch('/api/review/pages/'+page+'/rerun',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(request)});payload=await response.json()}catch(error){M.rerunRunning=false;setRerunNotice('Rerun request failed before server state could be adopted: '+error.message,'error');return}M.rerunRunning=false;if(response.status===409){let current=Object.entries(payload.current||{}).sort().map(([path,digest])=>path+' · '+(digest||'absent')),required=A(payload.required_inputs).map(input=>input.artifact+' · '+(input.sha256||'absent'));try{await loadPage(page)}catch(error){current.push('projection refresh failed · '+error.message)}setRerunNotice('Conflict: pinned artifacts changed. Current digests: '+(current.join('; ')||'unavailable')+'. Current required inputs: '+(required.join('; ')||'unavailable')+'. Server state reloaded; compare before retrying.','error');return}if(response.status===422){setRerunNotice('Unavailable request or configuration: '+(payload.error||payload.unavailable||'strict server validation failed')+'. Nothing was run and no configuration was inferred.','error');return}if(response.status===423){setRerunNotice('Busy: '+(payload.error||'another rerun owns this run')+'. No concurrent rerun was started.','needs_review');return}if(!response.ok){setRerunNotice(payload.error||'The rerun failed without a persisted result.','error');return}if(!payload.record||payload.record.page_index!==page){setRerunNotice('The server response did not contain the selected page persisted rerun record; completion is not claimed.','error');return}let result=rerunRecordSummary(payload.record),recordEvidence=(payload.path?' Record: '+payload.path+'.':'')+(payload.record_sha256?' Digest: '+payload.record_sha256+'.':'');M.rerunPlan=plan.id;try{await refreshReview(false)}catch(error){result.text+=' Server refresh failed: '+error.message+'.'}setRerunNotice(result.text+recordEvidence,result.kind)}
function box(text,label){let v=text.split(/[,;\s]+/).filter(Boolean).map(Number);if(v.length!==4||v.some(x=>!Number.isFinite(x)))throw Error(label+' needs exactly four numbers: left, top, right, bottom.');if(v.some(x=>x<0||x>1))throw Error(label+' must use normalized page fractions between 0 and 1, not pixels.');if(v[0]>=v[2]||v[1]>=v[3])throw Error(label+' needs positive width and height: left below right and top below bottom.');return {left:v[0],top:v[1],right:v[2],bottom:v[3]}}
function oneBox(f,n,label){let t=(E(f,n).value||'').trim();return t?box(t,label):null}
function boxList(f,n,label){let out=(E(f,n).value||'').split('\n').map(s=>s.trim()).filter(Boolean).map((s,i)=>box(s,label+' #'+(i+1))),k=out.map(b=>[b.left,b.top,b.right,b.bottom].join(','));if(new Set(k).size!==k.length)throw Error(label+' entries must be distinct.');return out}
function fill(f,values){Object.entries(values).forEach(([n,v])=>{let el=E(f,n);if(!el)return;if(el.type==='checkbox')el.checked=!!v;else el.value=v==null?'':String(v)})}
function order(x,y){let k=d=>[String(d.page_index).padStart(8,'0'),d.region_id||'',d.category,d.finding_id].join('\u0000');return k(x)<k(y)?-1:k(x)>k(y)?1:0}
function pageRegion(x,y){let k=d=>[String(d.page_index).padStart(8,'0'),d.region_id].join('\u0000');return k(x)<k(y)?-1:k(x)>k(y)?1:0}
const PREFILL={
translation_revision(f,a){let r=reg(),id=rid(r),e=A(a.revisions).find(x=>x.region_id===id),accepted=A(a.accepted_region_ids).includes(id);fill(f,{disposition:e?e.disposition:'accepted',severity:e?e.severity:'warning',category:e?e.category:'translation',english:e?e.english:(accepted?null:(r&&r.english)),rationale:e?e.rationale:null,reviewer:a.reviewer})},
review_decisions(f,a){let i=pick(),d=i&&A(a.decisions).find(x=>x.finding_id===i.finding_id),b=i&&i.ocr_adjudication;fill(f,{action:d?d.action:'confirmed',reviewer:d?d.reviewer:null,reason:d?d.reason:null,resolution:(d&&d.ocr_adjudication&&d.ocr_adjudication.resolution)||'unresolved',adopt:'primary'});f.querySelectorAll('[name=action] option').forEach(o=>o.disabled=!!i&&((i.priority==='P0'&&o.value!=='confirmed')||(o.value==='adjudicated'&&i.category!=='ocr_disagreement')));let ul=$('ocr-readings');ul.replaceChildren();(b&&b.supported?[['primary',b.primary_backend,b.primary_text],['secondary',b.secondary_backend,b.secondary_text]]:[]).forEach(([role,backend,text])=>{let li=document.createElement('li'),n=document.createElement('b');T(n,role+' · '+backend+': ');li.append(n,document.createTextNode(text==null?'(no region detected)':text));ul.append(li)});if(!b||!b.supported){let li=document.createElement('li');T(li,!i?'Select a queue finding.':i.category!=='ocr_disagreement'?'Only an ocr_disagreement finding is adjudicated.':'No exact backend readings: '+(b&&b.error||'unavailable')+'.');ul.append(li)}},
glossary(f,a){let r=reg(),term=(r&&A(r.glossary_terms)[0])||'',e=A(a.entries).find(x=>x.source_term===term)||null,o=e&&A(a.applicability_overrides).find(x=>x.page_index===sel().page_index&&x.region_id===rid(r)&&x.source_term===e.source_term);fill(f,{source_term:e?e.source_term:term,english:e?e.english:(r&&r.english),status:e?e.status:'candidate',reviewer:a.reviewer,glossary_version:a.glossary_version,applicability:o?o.decision:'',variants:e?A(e.normalized_variants).join('\n'):null,notes:e?e.notes:null,reason:o?o.reason:null})},
book_decision(f,a){let r=reg(),id=rid(r),page=sel().page_index,v=A(a.layout_revisions).find(x=>x.page_index===page&&x.region_id===id),w=A(a.residue_waivers).find(x=>x.page_index===page&&x.region_id===id),b=sel().residue_waiver||{},fmt=x=>x?[x.left,x.top,x.right,x.bottom].join(', '):null;fill(f,{reviewer:a.reviewer,orientation:(v&&v.orientation)||'',replacement:fmt(v&&v.replacement_box),cleanup:fmt(v&&v.cleanup_box),exclusions:A(v&&v.cleanup_excluded_boxes).map(fmt).join('\n'),markers:A(v&&v.marker_cleanup_boxes).map(fmt).join('\n'),supplemental:A(v&&v.supplemental_cleanup_boxes).map(fmt).join('\n'),reason:v?v.reason:null,waive_residue:!!w,waiver_reason:w?w.reason:null});T($('residue-evidence'),b.supported?b.evidence_path+' · '+b.evidence_sha256+' · residue regions: '+A(b.region_ids).join(', '):'Unavailable: '+(b.error||'no page evidence')+'.')}};
const BUILD={
translation_revision(f,a){let r=reg();if(!r)throw Error('Select an OCR region before revising a translation.');let id=rid(r),out=C(a),d=E(f,'disposition').value,english=(E(f,'english').value||'').trim(),severity=E(f,'severity').value;out.reviewer=req(f,'reviewer','Reviewer');out.reviewed_at=NOW();out.accepted_region_ids=A(out.accepted_region_ids).filter(x=>x!==id);out.revisions=A(out.revisions).filter(x=>x.region_id!==id);if(d==='accepted'){out.accepted_region_ids.push(id)}else{if(d==='revised'&&!english)throw Error('A revised region requires replacement English.');if(d==='revised'&&severity==='critical')throw Error('A critical finding must stay needs_review, not revised.');if(d==='false_positive'&&english)throw Error('A false-positive region cannot carry English; clear the English field.');if(d==='false_positive'&&severity==='critical')throw Error('A false-positive region cannot be critical.');out.revisions.push({region_id:id,english:d==='false_positive'?null:(english||null),disposition:d,severity,category:req(f,'category','Category'),rationale:req(f,'rationale','Rationale')})}out.accepted_region_ids.sort();out.revisions.sort((x,y)=>x.region_id<y.region_id?-1:1);return out},
review_decisions(f,a){let i=pick();if(!i)throw Error('Select a queue finding before deciding it.');if(!i.finding_id||!i.decision_supported)throw Error('This finding has no hashed evidence, so no decision may close it.');let action=E(f,'action').value;if(i.priority==='P0'&&action!=='confirmed')throw Error('A P0 book-blocking finding can only be confirmed; it is cleared by fixing its producer.');if(action==='adjudicated'&&i.category!=='ocr_disagreement')throw Error('Only an ocr_disagreement finding can be adjudicated.');let now=NOW(),rec={finding_id:i.finding_id,page_index:i.page_index,category:i.category,stage:i.stage||null,region_id:i.region_id||null,action,reviewer:req(f,'reviewer','Reviewer'),decided_at:now,reason:req(f,'reason','Reason'),evidence:A(i.decision_evidence).map(e=>({artifact:e.artifact,sha256:e.sha256})),ocr_adjudication:null};if(!rec.evidence.length)throw Error('This finding exposes no exact evidence to bind a decision to.');if(action==='adjudicated'){let b=i.ocr_adjudication;if(!b||!b.supported)throw Error('No exact backend readings: '+(b&&b.error||'unavailable')+'.');let res=E(f,'resolution').value,adopt=E(f,'adopt').value,chosen=res==='unresolved'?null:res==='secondary'?b.secondary_text:res==='primary'?b.primary_text:(adopt==='secondary'?b.secondary_text:b.primary_text);if(res==='equivalent'&&(b.primary_text==null||b.secondary_text==null))throw Error('An equivalent adjudication needs both backend readings.');if(res!=='unresolved'&&chosen==null)throw Error('That backend did not read this region, so its reading cannot be adopted.');rec.ocr_adjudication={resolution:res,primary_backend:b.primary_backend,secondary_backend:b.secondary_backend,primary_text:b.primary_text,secondary_text:b.secondary_text,selected_text:chosen}}let out=C(a);out.updated_at=now;out.decisions=A(out.decisions).filter(x=>x.finding_id!==rec.finding_id).concat([rec]).sort(order);return out},
glossary(f,a){let r=reg();if(!r)throw Error('Select an OCR region before editing the glossary.');let out=C(a),now=NOW(),term=req(f,'source_term','Source term'),english=req(f,'english','English'),status=E(f,'status').value,text=(r.ocr_text||r.ocr||'').trim(),page=sel().page_index,id=rid(r);out.reviewer=req(f,'reviewer','Reviewer');out.reviewed_at=now;out.glossary_version=req(f,'glossary_version','Glossary version');let variants=(E(f,'variants').value||'').split('\n').map(s=>s.trim()).filter(Boolean);if(new Set(variants).size!==variants.length)throw Error('Normalized variants must be unique.');if(!variants.concat([term]).some(t=>text.includes(t)))throw Error('Neither the term nor a variant occurs in region '+id+' source text, so this region cannot be its evidence.');let entries=A(out.entries),at=entries.findIndex(e=>e.source_term===term),prev=at<0?null:entries[at],source={page_index:page,region_id:id,evidence_text:text},sources=A(prev&&prev.sources).filter(s=>!(s.page_index===page&&s.region_id===id)).concat([source]),entry={source_term:term,normalized_variants:variants,english,part_of_speech:(prev&&prev.part_of_speech)||null,sources,status,notes:(E(f,'notes').value||'').trim()||null};if(at<0){entries.push(entry)}else{entries[at]=entry}out.entries=entries;let decision=E(f,'applicability').value,overrides=A(out.applicability_overrides).filter(o=>!(o.page_index===page&&o.region_id===id&&o.source_term===term));if(decision){if(status!=='accepted')throw Error('An applicability override requires a globally accepted entry; accept this term explicitly first.');overrides.push({page_index:page,region_id:id,source_term:term,decision,reviewer:out.reviewer,reviewed_at:now,reason:req(f,'reason','Applicability reason'),proposed_english:decision==='include'?english:null})}out.applicability_overrides=overrides;return out},
book_decision(f,a){let r=reg();if(!r)throw Error('Select an OCR region before deciding layout.');let out=C(a),now=NOW(),id=rid(r),page=sel().page_index;out.reviewer=req(f,'reviewer','Reviewer');out.reviewed_at=now;let replacement=oneBox(f,'replacement','Replacement box'),cleanup=oneBox(f,'cleanup','Cleanup box'),exclusions=boxList(f,'exclusions','Cleanup exclusion'),markers=boxList(f,'markers','Marker cleanup window'),supplemental=boxList(f,'supplemental','Supplemental cleanup box'),orientation=E(f,'orientation').value||null,revisions=A(out.layout_revisions).filter(x=>!(x.page_index===page&&x.region_id===id));if(replacement||cleanup||exclusions.length||markers.length||supplemental.length||orientation){revisions.push({page_index:page,region_id:id,replacement_box:replacement,cleanup_box:cleanup,cleanup_excluded_boxes:exclusions,marker_cleanup_boxes:markers,supplemental_cleanup_boxes:supplemental,orientation,reason:req(f,'reason','Layout reason')})}out.layout_revisions=revisions.sort(pageRegion);let waivers=A(out.residue_waivers).filter(x=>!(x.page_index===page&&x.region_id===id));if(E(f,'waive_residue').checked){let i=pick();if(!i||i.category!=='japanese_residue')throw Error('A residue waiver requires the selected finding to be a japanese_residue finding.');let b=sel().residue_waiver;if(!b||!b.supported)throw Error('No exact residue evidence: '+(b&&b.error||'unavailable')+'.');if(!A(b.region_ids).includes(id))throw Error('Region '+id+' is not in the current residue evidence, so it cannot be waived.');waivers.push({page_index:b.page_index,region_id:id,evidence_path:b.evidence_path,evidence_sha256:b.evidence_sha256,reason:req(f,'waiver_reason','Residue waiver reason')})}out.residue_waivers=waivers.sort(pageRegion);return out}};
const ROUTE={translation_revision:()=>'/api/review/pages/'+(sel().page_index==null?M.pageIndex:sel().page_index)+'/revision',review_decisions:()=>'/api/review/decisions',glossary:()=>'/api/review/glossary',book_decision:()=>'/api/review/book-decision'};
function artifactUrl(a){a=a&&a.artifact||a;return a&&(a.preview_url||((a.mime||'').startsWith('image/')&&a.url))}
function frame(el,a,msg){el.replaceChildren();a=a&&a.artifact||a;let u=artifactUrl(a);if(!u){let p=document.createElement('p');p.className='fallback';T(p,msg);el.append(p);return null}let box=document.createElement('div');box.className='canvas';let img=document.createElement('img');img.src=u;img.alt=a.label||'Persisted artifact';box.append(img);el.append(box);return {box,img}}
function highlight(box,overlay){let b=overlay&&overlay.box;if(!b)return;let v=[b.left,b.top,b.right,b.bottom],s=document.createElementNS('http://www.w3.org/2000/svg','svg'),g=document.createElementNS('http://www.w3.org/2000/svg','polygon');s.classList.add('overlay');s.setAttribute('viewBox','0 0 1 1');g.setAttribute('points',[[v[0],v[1]],[v[2],v[1]],[v[2],v[3]],[v[0],v[3]]].map(x=>x.join(',')).join(' '));s.append(g);box.append(s)}
function art(el,a,msg,overlay){let host=frame(el,a,msg);if(host)highlight(host.box,overlay)}
function fitWorkingText(host){let fit=()=>{[...host.box.querySelectorAll('.working-text')].forEach(d=>{let size=Math.min(14,Math.max(5,d.clientHeight*.46));d.style.fontSize=size+'px';while(size>4&&(d.scrollHeight>d.clientHeight+1||d.scrollWidth>d.clientWidth+1)){size-=.5;d.style.fontSize=size+'px'}})};if(host.img.complete)requestAnimationFrame(fit);else host.img.addEventListener('load',fit,{once:true})}
function workingArt(el,a,rs,overlay){let host=frame(el,a,'Source page image missing; no working preview can be drawn.');if(!host)return;A(rs).forEach(r=>{let b=r.box||{},text=(r.review&&r.review.corrected_english)||(r.revision&&r.revision.english)||r.english,blocked=(r.review&&r.review.disposition==='needs_review')||(r.revision&&r.revision.disposition==='needs_review')||A(r.queue_items).some(i=>i.priority==='P0'||i.priority==='P1');if(![b.left,b.top,b.right,b.bottom].every(Number.isFinite))return;let shown=text&&String(text).replace(/\s+difficulty rating\s+/i,'\ndifficulty rating '),d=document.createElement('div');d.className='working-text'+(blocked?' needs-review':'')+(shown?'':' missing');d.style.left=(b.left*100)+'%';d.style.top=(b.top*100)+'%';d.style.width=((b.right-b.left)*100)+'%';d.style.height=((b.bottom-b.top)*100)+'%';d.title=(blocked?'Needs review · ':'')+(r.region_id||'region')+' · '+(r.ocr_text||r.ocr||'');T(d,shown||'Needs translation');host.box.append(d)});fitWorkingText(host);highlight(host.box,overlay)}
function pageMatches(x,q,p,c){let priorities=A(x.priorities),categories=A(x.categories),text=['page '+x.page_number,x.status,...priorities,...categories].join(' ').toLowerCase();return (!p||priorities.includes(p))&&(!c||categories.includes(c))&&(!q||text.includes(q))}
function renderQueue(){let q=$('filter-text').value.toLowerCase(),priority=$('filter-priority').value,category=$('filter-category').value,rail=$('queue-rail');rail.replaceChildren();$('mode-pages').setAttribute('aria-pressed',M.mode==='pages');$('mode-issues').setAttribute('aria-pressed',M.mode==='issues');if(M.mode==='pages'){let all=pages(),list=all.filter(x=>pageMatches(x,q,priority,category));list.forEach(x=>{let li=document.createElement('li'),b=document.createElement('button'),clear=x.status==='clear';li.className='queue-card '+(clear?'page-card-clear':'page-card-blocked')+(+x.page_index===M.pageIndex?' selected':'');b.className='queue-select';let top=document.createElement('span'),meta=document.createElement('span');top.className='queue-top';meta.className='queue-meta '+(clear?'page-ready':'page-blocked');T(top,'Page '+x.page_number);T(meta,clear?'Rendered proof ready':(x.queue_count||0)+' open issue'+(x.queue_count===1?'':'s')+' · '+A(x.categories).map(v=>v.replaceAll('_',' ')).join(', '));b.append(top,meta);b.onclick=()=>selectPage(+x.page_index);li.append(b);rail.append(li)});T($('rail-count'),list.length+' of '+all.length+' pages');T($('rail-help'),'Choose a page to compare source and the best available English.')}else{let all=items(),list=all.filter(i=>(!priority||i.priority===priority)&&(!category||i.category===category)&&(!q||JSON.stringify(i).toLowerCase().includes(q)));list.forEach(i=>{let li=document.createElement('li'),b=document.createElement('button');li.className='queue-card'+(key(i)===M.finding?' selected':'');li.dataset.priority=i.priority;b.className='queue-select';let top=document.createElement('span'),meta=document.createElement('span');top.className='queue-top';meta.className='queue-meta';T(top,(i.priority||'—')+' · Page '+(+i.page_index+1)+(i.region_id?' · '+i.region_id:''));T(meta,(i.category||'finding').replaceAll('_',' ')+' — '+(i.action||''));b.append(top,meta);b.onclick=()=>select(i);li.append(b);rail.append(li)});T($('rail-count'),list.length+' of '+all.length+' issues');T($('rail-help'),'Choose an issue to highlight its OCR region and open the technical evidence.')}T($('queue-metric'),items().length+' open');T($('queue-digest'),S().queue_sha256||'Digest unavailable')}
async function selectPage(i){if(blockDirtyNavigation())return;M.finding=null;M.highlightRegion=false;await loadPage(i);renderQueue();$('inspector').scrollTop=0}
async function select(i){if(blockDirtyNavigation())return;M.mode='issues';M.finding=key(i);M.region=i.region_id||null;M.highlightRegion=!!i.region_id;await loadPage(+i.page_index);renderQueue();$('inspector').scrollTop=0}
async function loadPage(i,force=false){M.pageIndex=i;let response=await fetch('/api/review/pages/'+i,{cache:'no-store'}),p=await response.json();if(!response.ok)throw Error(p.error||'Page unavailable');M.page=p;M.region=regions().some(x=>rid(x)===M.region)?M.region:rid(regions()[0]);renderPage(force);renderRerun();renderRerunConfigStatus()}
function renderPage(force=false){let p=sel(),r=reg(),a=p.artifacts||{},sf=p.source_fallback||{},fb=!!sf.active,proof=!!(a.proof&&a.proof.exists&&artifactUrl(a.proof)),shown=M.highlightRegion?r:null,pageItems=A(p.queue_items),count=pageItems.length,categories=[...new Set(pageItems.map(i=>i.category))],blockers=A(sf.blocked_categories).map(x=>x.replaceAll('_',' ')).join(', ');$('empty-state').classList.add('hidden');$('page-view').classList.remove('hidden');T($('page-position'),'Source page '+(p.page_number||M.pageIndex+1)+' of '+(S().page_count||'?'));T($('page-title'),'Page '+(p.page_number||M.pageIndex+1)+(shown?' · '+rid(shown):''));T($('page-stage'),count?(count+' open issue'+(count===1?'':'s')+' · '+categories.map(x=>x.replaceAll('_',' ')).join(', ')):'No open issues on this page');T($('page-state'),p.status||'');$('prev-page').disabled=M.pageIndex<=0;$('next-page').disabled=M.pageIndex>=pages().length-1;$('region-select').replaceChildren(...regions().map(x=>{let o=document.createElement('option');o.value=rid(x);T(o,rid(x));return o}));$('region-select').value=M.region||'';T($('highlight-note'),shown?'Red outline: selected OCR region '+rid(shown)+'. It is hidden while browsing pages.':'');$('highlight-note').classList.toggle('hidden',!shown);let note=proof?(fb?'Rendered proof shown below. The assembled review draft still blocks this page because: '+(blockers||'review findings')+'.':''):'Working preview: available English is placed over the source regions below so you can review the most complete page possible. Dashed amber boxes still need review. This is not final typesetting.';T($('source-fallback'),note);$('source-fallback').classList.toggle('hidden',!note);T($('proof-kind'),proof?'rendered proof':'working preview');$('proof-kind').classList.toggle('working',!proof);art($('source-viewer'),a.source_image,'Source page image missing.',shown);if(proof)art($('proof-viewer'),a.proof,'Rendered proof missing.',shown);else workingArt($('proof-viewer'),a.source_image,regions(),shown);art($('tight-crop'),r&&r.crop_artifact,'No persisted region crop.');art($('context-crop'),A(r&&r.context_artifacts)[0],'No persisted context artifact.');let context=(r&&r.context)||{};T($('text-context'),[r&&r.ocr_text,r&&r.english,context.previous_region,context.next_region,context.previous_page,context.next_page].filter(Boolean).join('\n\n')||'Text context unavailable');let ul=$('evidence-list');ul.replaceChildren();pageItems.filter(i=>!i.region_id||i.region_id===rid(r)).flatMap(i=>A(i.decision_evidence)).forEach(e=>{let li=document.createElement('li');T(li,e.artifact+' · '+e.sha256);ul.append(li)});if(!ul.children.length){let li=document.createElement('li');T(li,'No exact evidence is bound to this region.');ul.append(li)}renderForms(force)}
function renderForms(reloadKind=false){document.querySelectorAll('form[data-kind]').forEach(f=>{let k=f.dataset.kind,d=descriptor(k),st=f.querySelector('.form-status'),base=d.artifact||d.template,scope=scopeOf(k),submit=f.querySelector('[type=submit]'),draft=M.draft[k],dirty=M.dirty.has(k);T(f.querySelector('.digest'),d.sha256||'none (destination absent)');T(f.querySelector('.scope'),dirty&&draft?draft.scope:scope);if(dirty&&reloadKind!==k){let moved=!draft||draft.scope!==scope,drift=!draft||draft.sha256!==d.sha256;submit.disabled=!d.supported||!base||moved||drift;if(moved){T(st,'This draft was written for '+(draft&&draft.scope||'another selection')+'; reload before saving.');st.dataset.kind='error'}else if(drift){T(st,'Persisted drift detected; this draft remains pinned to '+(draft.sha256||'an absent destination')+'. Reload and compare before saving.');st.dataset.kind='drift'}else{T(st,'Unsaved draft pinned to '+(draft.sha256||'an absent destination')+'.');st.dataset.kind='drift'}return}if(reloadKind===k)M.dirty.delete(k);draft=pinDraft(k,d,scope);submit.disabled=!d.supported||!base;T(st,!d.supported?'Unsupported by the server; no browser-only write.':!base?'No strict server artifact or template exists for this destination yet.':'');st.dataset.kind=(!d.supported||!base)?'error':'';if(draft.artifact)PREFILL[k](f,draft.artifact)})}
async function save(f){let k=f.dataset.kind,d=descriptor(k),st=f.querySelector('.form-status'),draft=M.draft[k];if(!d.supported||!draft||!draft.artifact){T(st,'No strict server artifact or template is available; nothing was sent.');st.dataset.kind='error';return}if(draft.scope!==scopeOf(k)){T(st,'This draft was written for '+draft.scope+'; reload before saving.');st.dataset.kind='error';return}if(draft.sha256!==d.sha256){f.querySelector('[type=submit]').disabled=true;T(st,'Persisted drift detected; the pinned draft was not sent. Reload and compare before saving.');st.dataset.kind='drift';return}let artifact;try{artifact=BUILD[k](f,draft.artifact)}catch(error){T(st,error.message);st.dataset.kind='error';return}let response,payload;try{response=await fetch(ROUTE[k](),{method:'PUT',headers:{'Content-Type':'application/json'},body:JSON.stringify({expected_sha256:draft.sha256,artifact})});payload=await response.json()}catch(error){T(st,'Save failed: '+error.message);st.dataset.kind='error';return}if(response.status===409){M.dirty.add(k);await refreshReview();T(st,'Conflict: the pinned digest is stale; the persisted digest is now '+(payload.current_sha256||'unknown')+'. Draft retained; reload and compare before saving.');st.dataset.kind='error';return}if(!response.ok){T(st,payload.error||'Save failed');st.dataset.kind='error';return}M.dirty.delete(k);adoptSaved(k,payload);let note=payload.queue?(payload.queue.rebuilt?' Queue rebuilt: '+(payload.queue.status||'unknown')+'.':' Queue not rebuilt: '+payload.queue.error):'';await refreshReview();T(st,'Saved '+payload.path+'.'+note+' Server response adopted.');st.dataset.kind='success'}
async function refreshReview(force=false){let response=await fetch('/api/review',{cache:'no-store'}),p=await response.json();if(!response.ok)throw Error(p.error||'Review state failed');M.review=p;if(M.pageIndex==null){let first=A(p.pages).find(x=>x.artifacts&&x.artifacts.proof&&x.artifacts.proof.exists)||A(p.pages)[0]||{page_index:0};M.finding=null;M.highlightRegion=false;M.pageIndex=+first.page_index}let cats=[...new Set(items().map(i=>i.category))].sort(),select=$('filter-category'),old=select.value,all=document.createElement('option');all.value='';T(all,'All');select.replaceChildren(all,...cats.map(c=>{let x=document.createElement('option');x.value=c;T(x,c.replaceAll('_',' '));return x}));select.value=cats.includes(old)?old:'';if(M.pageIndex!=null)await loadPage(M.pageIndex,force);renderQueue();if(M.pageIndex==null)renderForms(force)}
async function refresh(){if(M.paused)return;try{let [s]=await Promise.all([fetch('/api/state',{cache:'no-store'}).then(r=>r.json()),refreshReview()]);M.run=s;T($('run-status'),s.status||'unknown');let p=s.progress||{};$('run-progress').max=Math.max(1,p.total||1);$('run-progress').value=p.complete||0;T($('page-metric'),(p.complete||0)+' of '+(p.total||0));T($('last-updated'),'Updated '+new Date().toLocaleTimeString());$('warning').classList.add('hidden')}catch(e){T($('warning'),e.message);$('warning').classList.remove('hidden')}}
$('rerun-form').onsubmit=event=>{event.preventDefault();submitRerun($('rerun-form'))};
$('rerun-combination').onchange=()=>{M.rerunPlan=E($('rerun-form'),'plan').value;M.rerunNotice=null;renderRerun()};
document.querySelectorAll('form[data-kind]').forEach(f=>{let mark=()=>{let k=f.dataset.kind,d=descriptor(k),scope=scopeOf(k);if(!M.dirty.has(k)&&(!M.draft[k]||M.draft[k].scope!==scope||M.draft[k].sha256!==d.sha256))pinDraft(k,d,scope);M.dirty.add(k);let s=f.querySelector('.form-status');T(s,'Unsaved draft pinned to '+(M.draft[k].sha256||'an absent destination')+'.');s.dataset.kind='drift'};f.oninput=mark;f.onchange=mark;f.onsubmit=e=>{e.preventDefault();save(f)};f.querySelector('.reload').onclick=()=>renderForms(f.dataset.kind)});['filter-text','filter-priority','filter-category'].forEach(id=>$(id).oninput=renderQueue);function setMode(mode){M.mode=mode;M.finding=mode==='pages'?null:M.finding;M.highlightRegion=mode==='issues'&&!!M.finding;renderQueue();renderPage()}$('mode-pages').onclick=()=>setMode('pages');$('mode-issues').onclick=()=>setMode('issues');$('prev-page').onclick=()=>selectPage(Math.max(0,M.pageIndex-1));$('next-page').onclick=()=>selectPage(Math.min(pages().length-1,M.pageIndex+1));$('region-select').onchange=()=>{if(blockDirtyNavigation()){$('region-select').value=M.region||'';return}M.region=$('region-select').value;M.highlightRegion=true;renderPage()};function move(n){if(blockDirtyNavigation())return;let rs=regions(),i=rs.findIndex(x=>rid(x)===M.region);if(rs.length){M.region=rid(rs[(i+n+rs.length)%rs.length]);M.highlightRegion=true;renderPage()}}$('prev-region').onclick=()=>move(-1);$('next-region').onclick=()=>move(1);$('refresh-toggle').onclick=()=>{M.paused=!M.paused;T($('refresh-toggle'),M.paused?'Resume updates':'Pause updates');if(!M.paused)refresh()};document.onkeydown=e=>{if(/INPUT|TEXTAREA|SELECT|BUTTON/.test(e.target.tagName))return;if(e.key==='ArrowLeft')selectPage(Math.max(0,M.pageIndex-1));if(e.key==='ArrowRight')selectPage(Math.min(pages().length-1,M.pageIndex+1));if(e.key==='n')move(1);if(e.key==='p')move(-1);if(M.mode==='issues'){let list=items(),at=list.findIndex(i=>key(i)===M.finding);if((e.key==='j'||e.key==='ArrowDown')&&list.length)select(list[Math.min(list.length-1,at+1)]);if((e.key==='k'||e.key==='ArrowUp')&&list.length)select(list[Math.max(0,at-1)])}};refresh();setInterval(refresh,2500);
</script>
</body>
</html>
"""
