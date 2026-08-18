"""Loopback-only run-root server for the browser-first local book workflow.

The browser may import a PDF, configure a run, start or stop work, watch
progress, and open the existing review editor, but every answer this server
gives is read back from persisted run artifacts. Browser state is never
runnable configuration, and no route reveals a filesystem path or a secret.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from contextlib import suppress
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from functools import partial
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import BaseModel, ValidationError

from .book_service import (
    BookServiceError,
    build_full_book_review_draft,
    review_draft_availability,
    review_queue_summary,
)
from .book_setup import ensure_book_decision
from .book_workflow import BookWorkflowConfig
from .dashboard import HOST, RunRequestHandler, render_pdf_page_png
from .manifest import DocumentManifest, atomic_write_bytes
from .model_catalog import ModelCatalogCache
from .mutation_lock import RunMutationBusy, RunMutationLockError, run_mutation_lock
from .pdf import MAX_PAGE_COUNT, MAX_SOURCE_BYTES, PDFError
from .rendering import ReviewDraftError
from .review_queue import (
    ReviewQueueError,
    build_review_queue,
    review_queue_path,
    write_review_queue,
)
from .run import SourceChangedError, import_source_pdf
from .run_coordinator import (
    CoordinatorError,
    JobAlreadyRunning,
    JobBusy,
    JobNotRunning,
    JobStateConflict,
    RunCoordinator,
    credentials_available,
)
from .run_request import (
    RUN_REQUEST_ARTIFACT_NAME,
    FinalizerConfig,
    ProofRunConfig,
    RunRequest,
    RunRequestError,
    bind_run_request,
    input_token_estimator_version,
    parse_run_request,
    run_request_for_run,
    run_request_path,
    write_run_request,
)
from .translation import seed_default_glossary
from .translation.corrective_vision import DEFAULT_CORRECTIVE_VISION_CONFIG

#: Packaged static resources for the workbench page.
WEB_ROOT = Path(__file__).resolve().parent / "web"

#: One upload may not exceed what preflight will accept as a source PDF.
MAX_UPLOAD_BYTES = MAX_SOURCE_BYTES

#: Bounded per-run cache of source page previews.
PREVIEW_DIRNAME = "web-previews"

#: The only two bounded preview geometries: contact sheet and selected page.
PREVIEW_SIZES: dict[str, tuple[int, int]] = {
    "thumb": (320, 420),
    "page": (1200, 1600),
}

# PDFium rendering is not thread-safe enough to let a contact sheet fan out
# dozens of page renders from ThreadingHTTPServer. Cached reads stay concurrent;
# only cache misses serialize through this process-local renderer boundary.
_PREVIEW_RENDER_LOCK = Lock()

_MANIFEST_NAME = "manifest.json"
_SOURCE_NAME = "source.pdf"
_STAGING_DIRNAME = ".uploads"
_DEFAULT_UPLOAD_LABEL = "upload.pdf"
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_MAX_PREVIEW_CACHE_BYTES = 8 * 1024 * 1024
_MAX_SOURCE_LABEL_CHARS = 255

_DOCUMENT_ID = re.compile(r"^[0-9a-f]{64}$")
_STATIC_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RUN_API_ROUTE = re.compile(r"^/api/runs/(?P<document>[0-9a-f]{64})(?P<rest>/.*)?$")
_RUN_MOUNT_ROUTE = re.compile(r"^/runs/(?P<document>[0-9a-f]{64})(?P<rest>/.*)?$")
_PAGE_INDEX = re.compile(r"^[0-9]{1,4}$")

_STATIC_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".webp": "image/webp",
    ".ico": "image/vnd.microsoft.icon",
}

_ACTIONS = ("start", "stop", "resume", "retry")

#: The review editor is mounted per run, so its absolute API calls need a base.
_MOUNT_BASE_SCRIPT = (
    "<script>(function(){{var base={prefix};var inner=window.fetch;"
    "window.fetch=function(target,options){{"
    'if(typeof target==="string"&&target.charAt(0)==="/"'
    "&&target.slice(0,base.length)!==base){{target=base+target}}"
    "return inner.call(window,target,options)}};}})();</script>"
)


class RunLookupError(LookupError):
    """Raised when a requested document has no readable run directory."""


class RunRootServer(ThreadingHTTPServer):
    """A loopback server that owns one artifact root and one job coordinator."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: Any,
        *,
        run_root: Path,
        coordinator: RunCoordinator,
        model_catalog: ModelCatalogCache | None = None,
    ) -> None:
        self.run_root = run_root
        self.coordinator = coordinator
        self.model_catalog = model_catalog or ModelCatalogCache()
        super().__init__(address, handler)

    def server_close(self) -> None:
        try:
            super().server_close()
        finally:
            self.coordinator.shutdown()


# --------------------------------------------------------------------------- #
# Run root projection
# --------------------------------------------------------------------------- #


def validated_run_root(run_root: str | Path) -> Path:
    """Create, confine, and return the private artifact root for this server."""

    root = Path(run_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise ValueError("the run root is not a directory")
    os.chmod(root, 0o700)
    return root


def resolve_run_dir(run_root: Path, document_id: str) -> Path:
    """Return one existing run directory addressed by its content-addressed id."""

    if not _DOCUMENT_ID.match(document_id):
        raise RunLookupError("a run is addressed by its 64-character document id")
    try:
        resolved = (run_root / document_id).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RunLookupError("no imported run has that document id") from error
    if (
        not resolved.is_dir()
        or resolved.parent != run_root
        or not (resolved / _SOURCE_NAME).is_file()
    ):
        raise RunLookupError("no imported run has that document id")
    return resolved


def read_manifest(run_dir: Path) -> DocumentManifest:
    """Read one run's bounded, strictly validated document manifest."""

    path = run_dir / _MANIFEST_NAME
    with path.open("rb") as stream:
        payload = stream.read(_MAX_MANIFEST_BYTES + 1)
    if len(payload) > _MAX_MANIFEST_BYTES:
        raise ValueError("document manifest exceeds its input limit")
    return DocumentManifest.model_validate_json(payload)


def _imported_at(run_dir: Path) -> str | None:
    try:
        stamp = (run_dir / _SOURCE_NAME).stat().st_mtime
    except OSError:
        return None
    return datetime.fromtimestamp(stamp, UTC).isoformat()


def redact_local_paths(message: str, *, run_root: Path) -> str:
    """Report a failure without disclosing where this machine stores anything.

    A run-relative artifact reference stays intact and useful; the absolute
    prefixes that locate it on this filesystem are removed.
    """

    redacted = message.replace(f"{run_root}/", "").replace(
        str(run_root), "the run root"
    )
    home = str(Path.home())
    return redacted.replace(f"{home}/", "~/").replace(home, "~")


def _redacted_tree(value: Any, run_root: Path) -> Any:
    """Redact this machine's absolute paths from a projected report."""

    if isinstance(value, dict):
        return {key: _redacted_tree(item, run_root) for key, item in value.items()}
    if isinstance(value, list):
        return [_redacted_tree(item, run_root) for item in value]
    if isinstance(value, str):
        return redact_local_paths(value, run_root=run_root)
    return value


def _json_mapping(value: Any) -> dict[str, Any]:
    """Project one library result, model, or dataclass as JSON-ready fields."""

    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return json.loads(json.dumps(asdict(value), default=str))
    raise TypeError("the library result cannot be projected as JSON")


def _ensure_default_glossary(run_dir: Path, manifest: DocumentManifest) -> bool:
    """Seed the run-bound bundled glossary without racing reviewed edits."""

    with run_mutation_lock(run_dir, operation="seed-default-glossary"):
        return seed_default_glossary(
            run_dir / "glossary" / "accepted.json",
            document_id=manifest.document_id,
        )


def _ensure_view_request(
    run_dir: Path, manifest: DocumentManifest
) -> tuple[RunRequest, bool]:
    """Project this run's request, seeding one only when none is persisted yet.

    A persisted request is authoritative and is never rewritten here. Read-only
    projection used to re-persist a canonicalized request, which silently moved
    the artifact's digest away from the one a READY job had already pinned, so a
    save followed by any page refresh made start fail with a spurious "the
    persisted run request changed" conflict. Only a pre-6.5 run with no request
    at all is seeded, and that seeding is reported as a migration.
    """

    def load() -> RunRequest:
        return run_request_for_run(
            run_dir,
            document_id=manifest.document_id,
            source_sha256=manifest.source_sha256,
            page_count=manifest.page_count,
        )

    path = run_request_path(run_dir)
    if path.is_file():
        return load(), False
    try:
        with run_mutation_lock(run_dir, operation="seed-run-request"):
            if path.is_file():
                return load(), False
            seeded = load()
            return seeded, write_run_request(path, seeded)
    except RunMutationBusy:
        # An active owner is binding this run's request right now. Project the
        # same runnable default and leave persistence to that owner.
        return load(), False


def _job_state(
    coordinator: RunCoordinator, run_dir: Path, run_root: Path
) -> tuple[str | None, str | None]:
    """Return the persisted job state, or the reason it could not be read."""

    try:
        return str(coordinator.job(run_dir).state), None
    except (CoordinatorError, OSError, ValueError, ValidationError) as error:
        reason = redact_local_paths(str(error), run_root=run_root)
        return None, f"job state could not be read: {reason}"


def _run_summary(
    coordinator: RunCoordinator,
    run_dir: Path,
    manifest: DocumentManifest,
    run_root: Path,
) -> dict[str, Any]:
    glossary_warning: str | None = None
    try:
        _ensure_default_glossary(run_dir, manifest)
    except (OSError, ValueError, ValidationError, RunMutationLockError) as error:
        reason = redact_local_paths(str(error), run_root=run_root)
        glossary_warning = f"default glossary could not be seeded: {reason}"
    document_id = manifest.document_id
    _, migrated = _ensure_view_request(run_dir, manifest)
    state, state_warning = _job_state(coordinator, run_dir, run_root)
    if state is not None:
        with suppress(CoordinatorError, OSError, ValueError, ValidationError):
            projected = coordinator.progress(run_dir)
            finish = next(
                stage for stage in projected.document if stage.name == "finish"
            )
            if finish.state == "complete" and finish.artifact is not None:
                state = "accepted"
    warnings = [
        warning
        for warning in (glossary_warning, state_warning)
        if warning is not None
    ]
    if migrated:
        warnings.append(
            "initialized default settings for a pre-6.5 run; review them before "
            "starting new work"
        )
    return {
        "document_id": document_id,
        "filename": manifest.source_label,
        "page_count": manifest.page_count,
        "source_sha256": manifest.source_sha256,
        "imported_at": _imported_at(run_dir),
        "state": state,
        "request_saved": True,
        "review_url": f"/runs/{document_id}/review",
        "artifact_base": f"/api/runs/{document_id}/artifact/",
        "preview_base": f"/api/runs/{document_id}/preview/",
        "warnings": warnings,
    }


def list_runs(
    run_root: Path, coordinator: RunCoordinator
) -> tuple[list[dict[str, Any]], list[str]]:
    """List every readable run, reporting rather than failing on the rest."""

    runs: list[dict[str, Any]] = []
    warnings: list[str] = []
    try:
        entries = sorted(run_root.iterdir())
    except OSError as error:
        return [], [f"the run root could not be listed: {error.strerror}"]
    for entry in entries:
        name = entry.name
        if name.startswith(".") or not entry.is_dir():
            continue
        if not _DOCUMENT_ID.match(name):
            warnings.append(f"ignored an unrelated directory in the run root: {name}")
            continue
        if not (entry / _SOURCE_NAME).is_file():
            warnings.append(f"ignored a run without its immutable source: {name}")
            continue
        if not (entry / _MANIFEST_NAME).is_file():
            warnings.append(f"ignored a run without a document manifest: {name}")
            continue
        try:
            manifest = read_manifest(entry)
        except (OSError, ValueError, ValidationError):
            warnings.append(f"ignored a run with an unreadable manifest: {name}")
            continue
        if manifest.document_id != name:
            warnings.append(
                f"ignored a run whose manifest names another document: {name}"
            )
            continue
        runs.append(_run_summary(coordinator, entry, manifest, run_root))
    runs.sort(
        key=lambda run: (run["imported_at"] or "", run["document_id"]), reverse=True
    )
    return runs, warnings


def build_app_state(
    run_root: Path,
    coordinator: RunCoordinator,
    *,
    model_catalog: ModelCatalogCache | None = None,
) -> dict[str, Any]:
    """Build the run library, credential state, and default configuration."""

    runs, warnings = list_runs(run_root, coordinator)
    workflow = BookWorkflowConfig()
    catalog = model_catalog or ModelCatalogCache()
    models, catalog_status = catalog.projection()
    if catalog_status["warning"] is not None:
        warnings.append(catalog_status["warning"])
    return {
        "ok": True,
        "credential_available": credentials_available(),
        "runs": runs,
        "defaults": {
            "workflow": workflow.model_dump(mode="json"),
            "proof": ProofRunConfig().model_dump(mode="json"),
            "finalizer": FinalizerConfig().model_dump(mode="json"),
            "reference_pages": list(workflow.reference_pages),
            "request_artifact": RUN_REQUEST_ARTIFACT_NAME,
            "input_token_estimator_version": input_token_estimator_version(),
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "max_page_count": MAX_PAGE_COUNT,
            "preview_sizes": {
                name: list(bounds) for name, bounds in PREVIEW_SIZES.items()
            },
        },
        "templates": {
            "vision_corrective": DEFAULT_CORRECTIVE_VISION_CONFIG.model_dump(
                mode="json"
            ),
        },
        "models": models,
        "model_catalog": catalog_status,
        "warnings": warnings,
    }


def _page_labels(request: RunRequest, page_count: int) -> list[dict[str, Any]]:
    requested = frozenset(request.requested_pages or ())
    prerequisites = frozenset(request.prerequisite_pages)
    pages: list[dict[str, Any]] = []
    for page_index in range(page_count):
        if request.is_whole_book or page_index in requested:
            label = "requested"
        elif page_index in prerequisites:
            label = "prerequisite"
        else:
            label = "unselected"
        pages.append({"page_index": page_index, "label": label})
    return pages


def _projected_progress(
    coordinator: RunCoordinator, run_dir: Path, run_root: Path
) -> tuple[dict[str, Any] | None, str | None]:
    """Project persisted progress, reporting rather than hiding a read failure."""

    try:
        return _redacted_tree(
            coordinator.progress(run_dir).model_dump(mode="json"),
            run_root,
        ), None
    except (CoordinatorError, OSError, ValueError, ValidationError) as error:
        reason = redact_local_paths(str(error), run_root=run_root)
        return None, f"progress could not be projected: {reason}"


def build_run_view(
    run_root: Path, document_id: str, coordinator: RunCoordinator
) -> dict[str, Any]:
    """Project one run's identity, persisted request, and persisted progress.

    Importing, previewing, and configuring a run must keep working even when the
    job projection cannot be read, so a projection failure is a visible warning
    on the run rather than a failed request.
    """

    run_dir = resolve_run_dir(run_root, document_id)
    manifest = read_manifest(run_dir)
    request, migrated = _ensure_view_request(run_dir, manifest)
    run = _run_summary(coordinator, run_dir, manifest, run_root)
    run["pages"] = _page_labels(request, manifest.page_count)
    progress, warning = _projected_progress(coordinator, run_dir, run_root)
    if warning is not None:
        run["warnings"].append(warning)
    if migrated:
        run["warnings"].append(
            "initialized default settings for a pre-6.5 run; review them before "
            "starting new work"
        )
    return {
        "ok": True,
        "run": run,
        "request": request.model_dump(mode="json"),
        "progress": progress,
    }


# --------------------------------------------------------------------------- #
# Source previews
# --------------------------------------------------------------------------- #


def source_page_preview(
    run_dir: Path, page_index: int, *, page_count: int, size: str = "page"
) -> bytes:
    """Return one bounded PNG preview of an immutable source page, cached in run.

    A contact sheet asks for `thumb`, a selected page asks for `page`. The
    source is content-addressed and immutable, so a rendered preview is a
    permanent derivative and is cached inside its own run.
    """

    if not 0 <= page_index < page_count:
        raise ValueError("the requested page is outside the document")
    bounds = PREVIEW_SIZES.get(size)
    if bounds is None:
        raise ValueError("unsupported preview size")
    width_px, height_px = bounds
    suffix = "" if size == "page" else f".{size}"
    cached = run_dir / PREVIEW_DIRNAME / f"page-{page_index + 1:04d}{suffix}.png"
    try:
        cached_size = cached.stat().st_size
    except OSError:
        cached_size = -1
    if 0 < cached_size <= _MAX_PREVIEW_CACHE_BYTES and not cached.is_symlink():
        return cached.read_bytes()
    with _PREVIEW_RENDER_LOCK:
        try:
            cached_size = cached.stat().st_size
        except OSError:
            cached_size = -1
        if 0 < cached_size <= _MAX_PREVIEW_CACHE_BYTES and not cached.is_symlink():
            return cached.read_bytes()
        body = render_pdf_page_png(
            run_dir / _SOURCE_NAME,
            page_index=page_index,
            page_count=page_count,
            max_width_px=width_px,
            max_height_px=height_px,
        )
        atomic_write_bytes(cached, body)
        return body


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #


def uploaded_source_label(raw: str | None) -> str:
    """Reduce one client-declared filename to a safe display label."""

    if not raw:
        return _DEFAULT_UPLOAD_LABEL
    try:
        decoded = unquote(raw, encoding="utf-8", errors="strict")
    except (UnicodeError, ValueError):
        return _DEFAULT_UPLOAD_LABEL
    candidate = PurePosixPath(decoded.replace("\\", "/")).name.strip()
    candidate = "".join(
        character
        for character in candidate
        if ord(character) >= 32 and ord(character) != 127
    ).strip()
    if not candidate or candidate in (".", ".."):
        return _DEFAULT_UPLOAD_LABEL
    return candidate[:_MAX_SOURCE_LABEL_CHARS]


def _prefixed_urls(value: Any, prefix: str) -> Any:
    """Rebase the review editor's root-relative artifact URLs under one mount."""

    if isinstance(value, dict):
        return {
            key: (
                prefix + item
                if key in ("url", "preview_url")
                and isinstance(item, str)
                and item.startswith("/")
                else _prefixed_urls(item, prefix)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_prefixed_urls(item, prefix) for item in value]
    return value


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #


class _RootHandler(RunRequestHandler):
    """Serve the workbench, the run-root API, and one mounted review editor."""

    server_version = "OrigamiWorkbench/1"
    server: RunRootServer  # type: ignore[assignment]

    def __init__(self, *args: Any, run_dir: Path, **kwargs: Any) -> None:
        self._mount_prefix: str | None = None
        self._responded = False
        super().__init__(*args, run_dir=run_dir, **kwargs)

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
        self._responded = True
        super()._send(
            status,
            body,
            content_type,
            cache_control=cache_control,
            send_body=send_body,
            extra_headers=extra_headers,
        )

    # -- inherited review editor integration ------------------------------- #

    def _review_editor_page(self) -> bytes:
        page = super()._review_editor_page().decode("utf-8")
        prefix = self._mount_prefix
        if not prefix:
            return page.encode("utf-8")
        script = _MOUNT_BASE_SCRIPT.format(prefix=json.dumps(prefix))
        return page.replace("</head>", script + "</head>", 1).encode("utf-8")

    def _send_api_json(
        self,
        status: HTTPStatus,
        value: object,
        *,
        send_body: bool,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        prefix = self._mount_prefix
        if prefix:
            value = _prefixed_urls(value, prefix)
        super()._send_api_json(
            status, value, send_body=send_body, extra_headers=extra_headers
        )

    # -- routing ----------------------------------------------------------- #

    def do_GET(self) -> None:
        self._route(method="GET", send_body=True)

    def do_HEAD(self) -> None:
        self._route(method="GET", send_body=False)

    def do_POST(self) -> None:
        self._route(method="POST", send_body=True)

    def do_PUT(self) -> None:
        self._route(method="PUT", send_body=True)

    def do_PATCH(self) -> None:
        self._route(method="PATCH", send_body=True)

    def do_DELETE(self) -> None:
        self._route(method="DELETE", send_body=True)

    def do_OPTIONS(self) -> None:
        self._route(method="OPTIONS", send_body=True)

    def _route(self, *, method: str, send_body: bool) -> None:
        """Answer exactly one request, never leaving a caller without a reply."""

        try:
            self._dispatch_route(method=method, send_body=send_body)
        except Exception:  # noqa: BLE001 -- an unmapped fault is still an answer
            if self._responded:
                self.close_connection = True
                return
            self._send_failure(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "the request could not be completed",
                send_body=send_body,
            )

    def _dispatch_route(self, *, method: str, send_body: bool) -> None:
        target = urlsplit(self.path)
        path = target.path
        if path in ("/", "/index.html"):
            self._serve_static("index.html", method=method, send_body=send_body)
            return
        if path == "/api/app":
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._send_state(target.query, send_body=send_body)
            return
        if path == "/api/runs":
            if self._require(method, ("POST",), send_body=send_body):
                self._handle_upload()
            return
        run_api = _RUN_API_ROUTE.match(path)
        if run_api is not None:
            self._route_run_api(
                run_api.group("document"),
                run_api.group("rest") or "",
                target.query,
                method=method,
                send_body=send_body,
            )
            return
        mount = _RUN_MOUNT_ROUTE.match(path)
        if mount is not None:
            self._route_review_mount(
                mount.group("document"),
                mount.group("rest") or "",
                target.query,
                method=method,
                send_body=send_body,
            )
            return
        static_name = path[1:]
        if method in ("GET", "HEAD") and _STATIC_NAME.match(static_name):
            self._serve_static(static_name, method=method, send_body=send_body)
            return
        self._send_not_found(path, send_body=send_body)

    def _route_run_api(
        self,
        document_id: str,
        rest: str,
        query: str,
        *,
        method: str,
        send_body: bool,
    ) -> None:
        if rest in ("", "/"):
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._send_run_view(document_id, send_body=send_body)
            return
        if rest == "/request":
            if method == "PUT":
                self._handle_put_request(document_id)
            elif self._require(method, ("GET", "HEAD", "PUT"), send_body=send_body):
                self._send_request(document_id, send_body=send_body)
            return
        if rest == "/progress":
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._send_progress(document_id, send_body=send_body)
            return
        if rest == "/review-queue":
            if self._require(method, ("POST",), send_body=send_body):
                self._handle_review_queue(document_id)
            return
        if rest == "/review-draft":
            if method == "POST":
                self._handle_review_draft(document_id, build=True)
            elif self._require(method, ("GET", "HEAD", "POST"), send_body=send_body):
                self._handle_review_draft(document_id, build=False)
            return
        action = rest[1:]
        if action in _ACTIONS:
            if self._require(method, ("POST",), send_body=send_body):
                self._handle_action(document_id, action)
            return
        if rest.startswith("/preview/"):
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._send_preview(
                    document_id,
                    rest[len("/preview/") :],
                    query,
                    send_body=send_body,
                )
            return
        if rest.startswith("/artifact/"):
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._delegate(document_id, rest, query, send_body=send_body)
            return
        self._send_not_found(self.path, send_body=send_body)

    def _route_review_mount(
        self,
        document_id: str,
        rest: str,
        query: str,
        *,
        method: str,
        send_body: bool,
    ) -> None:
        if rest in ("/review", "/review/"):
            if self._require(method, ("GET", "HEAD"), send_body=send_body):
                self._delegate(
                    document_id, "/", query, send_body=send_body, mounted=True
                )
            return
        if rest.startswith(("/api/", "/artifact/", "/preview/")):
            self._delegate(
                document_id,
                rest,
                query,
                send_body=send_body,
                mounted=True,
                method=method,
            )
            return
        self._send_not_found(self.path, send_body=send_body)

    def _delegate(
        self,
        document_id: str,
        target_path: str,
        query: str,
        *,
        send_body: bool,
        mounted: bool = False,
        method: str = "GET",
    ) -> None:
        """Answer one request with the existing single-run dashboard handler."""

        try:
            self.run_dir = resolve_run_dir(self.server.run_root, document_id)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=send_body)
            return
        if mounted:
            self._mount_prefix = f"/runs/{document_id}"
        self.path = target_path + (f"?{query}" if query else "")
        if method == "PUT":
            self._dispatch_put()
        elif method == "POST":
            self._dispatch_post()
        elif method in ("GET", "HEAD"):
            self._dispatch(send_body=send_body)
        else:
            self._dispatch_unsupported_method()

    # -- run root API ------------------------------------------------------ #

    def _send_state(self, query: str, *, send_body: bool) -> None:
        refresh_values = parse_qs(query, keep_blank_values=True).get(
            "refresh_models", []
        )
        if len(refresh_values) > 1 or (
            refresh_values and refresh_values[0] not in {"0", "1"}
        ):
            self._send_failure(
                HTTPStatus.BAD_REQUEST,
                "refresh_models must be exactly 0 or 1",
                send_body=send_body,
            )
            return
        if refresh_values == ["1"]:
            self.server.model_catalog.refresh()
        try:
            state = build_app_state(
                self.server.run_root,
                self.server.coordinator,
                model_catalog=self.server.model_catalog,
            )
        except Exception as error:  # noqa: BLE001 -- the library stays inspectable
            self._send_failure(
                HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=send_body
            )
            return
        self._send_api_json(HTTPStatus.OK, state, send_body=send_body)

    def _send_run_view(self, document_id: str, *, send_body: bool) -> None:
        try:
            view = build_run_view(
                self.server.run_root, document_id, self.server.coordinator
            )
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=send_body)
            return
        except (RunRequestError, ValidationError, ValueError) as error:
            self._send_failure(
                HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=send_body
            )
            return
        except Exception as error:  # noqa: BLE001 -- partial runs remain inspectable
            self._send_failure(
                HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=send_body
            )
            return
        self._send_api_json(HTTPStatus.OK, view, send_body=send_body)

    def _send_request(self, document_id: str, *, send_body: bool) -> None:
        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
            request, _ = _ensure_view_request(run_dir, manifest)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=send_body)
            return
        except (RunRequestError, ValidationError, ValueError) as error:
            self._send_failure(
                HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=send_body
            )
            return
        except OSError as error:
            self._send_failure(
                HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=send_body
            )
            return
        self._send_api_json(
            HTTPStatus.OK,
            {"ok": True, "request": request.model_dump(mode="json")},
            send_body=send_body,
        )

    def _send_progress(self, document_id: str, *, send_body: bool) -> None:
        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            progress = self.server.coordinator.progress(run_dir)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=send_body)
            return
        except Exception as error:  # noqa: BLE001 -- progress stays readable
            self._send_failure(
                HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=send_body
            )
            return
        self._send_api_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "progress": _redacted_tree(
                    progress.model_dump(mode="json"),
                    self.server.run_root,
                ),
            },
            send_body=send_body,
        )

    def _send_preview(
        self, document_id: str, encoded_page: str, query: str, *, send_body: bool
    ) -> None:
        try:
            if not _PAGE_INDEX.match(encoded_page):
                raise ValueError("a preview page is a zero-based decimal index")
            sizes = parse_qs(query).get("size", ["page"])
            if len(sizes) != 1:
                raise ValueError("exactly one preview size may be requested")
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
            body = source_page_preview(
                run_dir,
                int(encoded_page),
                page_count=manifest.page_count,
                size=sizes[0],
            )
        except RunLookupError:
            self._send_error(HTTPStatus.NOT_FOUND, "Run not found", send_body)
            return
        except Exception:  # noqa: BLE001 -- an unrenderable page is not available
            self._send_error(HTTPStatus.NOT_FOUND, "Preview unavailable", send_body)
            return
        self._send(
            HTTPStatus.OK,
            body,
            "image/png",
            cache_control="public, max-age=31536000, immutable",
            send_body=send_body,
        )

    # -- mutation ---------------------------------------------------------- #

    def _handle_upload(self) -> None:
        run_root = self.server.run_root
        label = uploaded_source_label(self.headers.get("X-Origami-Filename"))
        try:
            length = self._body_length(
                content_type="application/pdf", limit=MAX_UPLOAD_BYTES
            )
        except ValueError as error:
            declared = (self.headers.get("Content-Length") or "").strip()
            oversized = declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES
            self._send_failure(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE
                if oversized
                else HTTPStatus.BAD_REQUEST,
                error,
                send_body=True,
            )
            return
        if length <= 0:
            self._send_failure(
                HTTPStatus.BAD_REQUEST, "the upload is empty", send_body=True
            )
            return
        staging = run_root / _STAGING_DIRNAME
        try:
            staging.mkdir(parents=True, exist_ok=True)
            os.chmod(staging, 0o700)
            staged = self._stage_upload(staging, length)
        except OSError as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        except ValueError as error:
            self._send_failure(HTTPStatus.BAD_REQUEST, error, send_body=True)
            return
        try:
            context, _, manifest = import_source_pdf(
                staged, run_root, source_label=label
            )
        except (PDFError, ValueError, ValidationError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except (OSError, SourceChangedError, RuntimeError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        finally:
            staged.unlink(missing_ok=True)
            with suppress(OSError):
                staging.rmdir()
        try:
            request = run_request_for_run(
                context.run_dir,
                document_id=manifest.document_id,
                source_sha256=manifest.source_sha256,
                page_count=manifest.page_count,
            )
            write_run_request(run_request_path(context.run_dir), request)
            # Coverage configuration, never acceptance: a reopened run keeps
            # whatever decision, reviewed or baseline, it already persisted.
            ensure_book_decision(
                context.run_dir,
                document_id=manifest.document_id,
                page_count=manifest.page_count,
                relative_path=request.decision_relative_path,
            )
            view = build_run_view(
                run_root, manifest.document_id, self.server.coordinator
            )
        except (RunRequestError, ValidationError, ValueError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except Exception as error:  # noqa: BLE001 -- persistence failures stay local
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        self._send_api_json(HTTPStatus.CREATED, view, send_body=True)

    def _stage_upload(self, staging: Path, length: int) -> Path:
        """Stream one bounded upload into a private staging file."""

        descriptor, name = tempfile.mkstemp(
            dir=staging, prefix=".upload-", suffix=".pdf"
        )
        staged = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(_UPLOAD_CHUNK_BYTES, remaining))
                    if not chunk:
                        self.close_connection = True
                        raise ValueError("the upload ended before its declared length")
                    remaining -= len(chunk)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
        return staged

    def _handle_put_request(self, document_id: str) -> None:
        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=True)
            return
        except (OSError, ValueError, ValidationError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        try:
            payload = self._read_json_bytes()
        except ValueError as error:
            self._send_failure(HTTPStatus.BAD_REQUEST, error, send_body=True)
            return
        except OSError as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        try:
            request = bind_run_request(
                parse_run_request(payload),
                document_id=manifest.document_id,
                source_sha256=manifest.source_sha256,
                page_count=manifest.page_count,
            )
            request = self.server.model_catalog.bind_selected_snapshots(request)
        except (RunRequestError, ValidationError, ValueError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        try:
            job = self.server.coordinator.save_request(run_dir, request)
        except (JobAlreadyRunning, JobBusy, JobStateConflict) as error:
            self._send_failure(HTTPStatus.CONFLICT, error, send_body=True)
            return
        except (CoordinatorError, OSError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        self._send_api_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "request": request.model_dump(mode="json"),
                "job": job.model_dump(mode="json"),
            },
            send_body=True,
        )

    def _handle_action(self, document_id: str, action: str) -> None:
        coordinator = self.server.coordinator
        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=True)
            return
        except (OSError, ValueError, ValidationError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        try:
            if action == "stop":
                job = coordinator.stop(run_dir)
            else:
                _ensure_default_glossary(run_dir, manifest)
                request = run_request_for_run(
                    run_dir,
                    document_id=manifest.document_id,
                    source_sha256=manifest.source_sha256,
                    page_count=manifest.page_count,
                )
                if action == "start":
                    job = coordinator.start(run_dir, request)
                elif action == "resume":
                    job = coordinator.resume(run_dir, request)
                else:
                    job = coordinator.retry(run_dir, request)
            progress = coordinator.progress(run_dir)
        except (
            JobAlreadyRunning,
            JobBusy,
            JobNotRunning,
            JobStateConflict,
            RunMutationBusy,
            RunMutationLockError,
        ) as error:
            self._send_failure(HTTPStatus.CONFLICT, error, send_body=True)
            return
        except (
            BookServiceError,
            RunRequestError,
            ValidationError,
            ValueError,
        ) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except (CoordinatorError, OSError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        self._send_api_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "job": job.model_dump(mode="json"),
                "progress": _redacted_tree(
                    progress.model_dump(mode="json"),
                    self.server.run_root,
                ),
            },
            send_body=True,
        )

    def _handle_review_queue(self, document_id: str) -> None:
        """Derive this run's canonical review queue from persisted evidence."""

        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
            request = run_request_for_run(
                run_dir,
                document_id=manifest.document_id,
                source_sha256=manifest.source_sha256,
                page_count=manifest.page_count,
            )
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=True)
            return
        except (RunRequestError, ValueError, ValidationError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except OSError as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        try:
            with run_mutation_lock(run_dir, operation="derive-review-queue"):
                queue = build_review_queue(
                    run_dir,
                    include_informational=request.include_informational_queue_items,
                )
                queue_path = review_queue_path(run_dir)
                write_review_queue(queue_path, queue)
        except RunMutationBusy as error:
            self._send_failure(HTTPStatus.CONFLICT, error, send_body=True)
            return
        except ReviewQueueError as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except (RunMutationLockError, OSError, ValueError, ValidationError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        summary = review_queue_summary(queue, queue_path)
        summary["document_id"] = queue.document_id
        summary["generated_at"] = queue.generated_at.isoformat()
        self._send_api_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "queue": summary,
                "review_url": f"/runs/{document_id}/review",
            },
            send_body=True,
        )

    def _handle_review_draft(self, document_id: str, *, build: bool) -> None:
        """Report or build the whole-book review draft, never a misleading one."""

        try:
            run_dir = resolve_run_dir(self.server.run_root, document_id)
            manifest = read_manifest(run_dir)
            request = run_request_for_run(
                run_dir,
                document_id=manifest.document_id,
                source_sha256=manifest.source_sha256,
                page_count=manifest.page_count,
            )
            availability = review_draft_availability(run_dir, request)
        except RunLookupError as error:
            self._send_failure(HTTPStatus.NOT_FOUND, error, send_body=True)
            return
        except (BookServiceError, RunRequestError, ValueError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except OSError as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        report = _redacted_tree(_json_mapping(availability), self.server.run_root)
        if not build:
            self._send_api_json(
                HTTPStatus.OK,
                {"ok": True, "review_draft": report},
                send_body=True,
            )
            return
        if not report.get("available"):
            self._send_failure(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                str(
                    report.get("reason") or "the whole-book review draft is unavailable"
                ),
                send_body=True,
            )
            return
        try:
            with run_mutation_lock(run_dir, operation="build-review-draft"):
                built = build_full_book_review_draft(run_dir, request)
        except RunMutationBusy as error:
            self._send_failure(HTTPStatus.CONFLICT, error, send_body=True)
            return
        except (BookServiceError, ReviewDraftError, ValueError) as error:
            self._send_failure(HTTPStatus.UNPROCESSABLE_ENTITY, error, send_body=True)
            return
        except (RunMutationLockError, OSError) as error:
            self._send_failure(HTTPStatus.INTERNAL_SERVER_ERROR, error, send_body=True)
            return
        payload = _json_mapping(built)
        self._send_api_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "review_draft": _redacted_tree(payload, self.server.run_root),
                "artifact_base": f"/api/runs/{document_id}/artifact/",
            },
            send_body=True,
        )

    # -- static and error responses ---------------------------------------- #

    def _serve_static(self, name: str, *, method: str, send_body: bool) -> None:
        if not self._require(method, ("GET", "HEAD"), send_body=send_body):
            return
        suffix = PurePosixPath(name).suffix.lower()
        content_type = _STATIC_MIME_TYPES.get(suffix)
        if content_type is None:
            self._send_not_found(self.path, send_body=send_body)
            return
        candidate = WEB_ROOT / name
        try:
            resolved = candidate.resolve(strict=True)
            if resolved.parent != WEB_ROOT or not resolved.is_file():
                raise OSError("static resource escaped the packaged web root")
            body = resolved.read_bytes()
        except OSError:
            self._send_not_found(self.path, send_body=send_body)
            return
        self._send(
            HTTPStatus.OK,
            body,
            content_type,
            cache_control="no-store",
            send_body=send_body,
        )

    def _require(
        self, method: str, allowed: tuple[str, ...], *, send_body: bool
    ) -> bool:
        if method in allowed or (method == "GET" and "HEAD" in allowed):
            return True
        self._send_api_json(
            HTTPStatus.METHOD_NOT_ALLOWED,
            {"ok": False, "error": "method not allowed"},
            send_body=send_body,
            extra_headers={"Allow": ", ".join(allowed)},
        )
        return False

    def _send_failure(
        self, status: HTTPStatus, error: BaseException | str, *, send_body: bool
    ) -> None:
        message = redact_local_paths(
            str(error) or status.phrase, run_root=self.server.run_root
        )
        self._send_api_json(
            status,
            {"ok": False, "error": message or status.phrase},
            send_body=send_body,
        )

    def _send_not_found(self, path: str, *, send_body: bool) -> None:
        if path.startswith("/api/"):
            self._send_failure(
                HTTPStatus.NOT_FOUND, "route not found", send_body=send_body
            )
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Route not found", send_body)


# --------------------------------------------------------------------------- #
# Server lifecycle
# --------------------------------------------------------------------------- #


def create_app_server(run_root: str | Path, port: int = 8000) -> RunRootServer:
    """Create, but do not start, the fixed-loopback run-root server."""

    root = validated_run_root(run_root)
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    coordinator = RunCoordinator(root)
    handler = partial(_RootHandler, run_dir=root)
    try:
        return RunRootServer(
            (HOST, port), handler, run_root=root, coordinator=coordinator
        )
    except BaseException:
        coordinator.shutdown()
        raise


def serve_app(run_root: str | Path, port: int = 8000) -> None:
    """Serve the local workbench for one artifact root until interrupted."""

    with create_app_server(run_root, port) as server:
        server.serve_forever()


def app_url(port: int) -> str:
    """Return the loopback URL this server answers on."""

    return f"http://{HOST}:{port}/"


__all__ = [
    "MAX_UPLOAD_BYTES",
    "PREVIEW_DIRNAME",
    "PREVIEW_SIZES",
    "WEB_ROOT",
    "RunLookupError",
    "RunRootServer",
    "app_url",
    "build_app_state",
    "build_run_view",
    "create_app_server",
    "list_runs",
    "read_manifest",
    "resolve_run_dir",
    "serve_app",
    "source_page_preview",
    "uploaded_source_label",
    "validated_run_root",
]
