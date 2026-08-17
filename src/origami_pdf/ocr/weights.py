"""Resolve local model-weight caches into auditable provenance records.

Collection is strictly read-only and offline: it never downloads, never
guesses, and returns ``None`` for a missing cache so the caller can record
the miss explicitly instead of fabricating provenance.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Iterator
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any

from .models import ModelWeight, ModelWeightFile

# YomiToku model repositories are published under CC BY-NC-SA; the license
# text is not part of the downloaded snapshot (only model weights are), so
# it is recorded from the upstream documentation cited in docs/RESEARCH.md.
YOMITOKU_MODEL_LICENSE = "CC-BY-NC-SA-4.0"

_REVISION = re.compile(r"^[0-9a-f]{40,64}$")


def anonymize_path(path: Path) -> str:
    """Render a cache path without disclosing an absolute host path."""

    expanded = path.expanduser()
    try:
        return "~/" + expanded.relative_to(Path.home()).as_posix()
    except ValueError:
        return f"<external-cache>/{expanded.name}"


def installed_package_versions(distributions: Iterable[str]) -> dict[str, str]:
    """Return installed runtime versions without importing their modules."""

    versions: dict[str, str] = {}
    for distribution in distributions:
        try:
            versions[f"runtime.{distribution}"] = importlib_metadata.version(
                distribution
            )
        except importlib_metadata.PackageNotFoundError:
            continue
    return versions


def yomitoku_repo_configs(analyzer: object) -> dict[str, str]:
    """Map sub-module paths to ``hf_hub_repo`` ids on a live analyzer.

    YomiToku modules load weights via ``Net.from_pretrained(cfg.hf_hub_repo)``,
    so every weight-bearing sub-module carries ``_cfg.hf_hub_repo``. The scan
    is bounded to two attribute levels (``analyzer.layout.layout_parser``).
    """

    found: dict[str, str] = {}
    _scan_hf_configs(analyzer, "", found, depth=2)
    return found


def _scan_hf_configs(
    node: object, prefix: str, found: dict[str, str], *, depth: int
) -> None:
    attrs = getattr(node, "__dict__", None)
    if not isinstance(attrs, dict):
        return
    for attr_name, attr in attrs.items():
        if attr_name.startswith("_") or isinstance(
            attr, (str, bytes, int, float, bool, dict, list, tuple, set, type(None))
        ):
            continue
        label = f"{prefix}.{attr_name}" if prefix else attr_name
        repo = _hf_repo(attr)
        if repo is not None:
            found.setdefault(label, repo)
        elif depth > 0:
            _scan_hf_configs(attr, label, found, depth=depth - 1)


def _hf_repo(module: object) -> str | None:
    cfg = getattr(module, "_cfg", None)
    if cfg is None:
        return None
    try:
        repo = getattr(cfg, "hf_hub_repo", None)
    except Exception:  # noqa: BLE001 - OmegaConf may raise on attribute access
        return None
    if isinstance(repo, str) and repo:
        return repo
    return None


def huggingface_revision(repo_id: str) -> str | None:
    """Read a safe immutable revision from one repository's ``main`` ref."""

    repo_dir = _hf_hub_cache() / f"models--{repo_id.replace('/', '--')}"
    ref = repo_dir / "refs" / "main"
    if not ref.is_file() or ref.is_symlink():
        return None
    revision = ref.read_text(encoding="utf-8").strip()
    if _REVISION.fullmatch(revision) is None:
        raise RuntimeError(f"unsafe Hugging Face revision for {repo_id!r}")
    return revision


def huggingface_weight(
    repo_id: str,
    *,
    name: str,
    license: str | None,
    revision: str | None = None,
) -> ModelWeight | None:
    """Resolve and hash one safely contained Hugging Face cache snapshot."""

    repo_dir = _hf_hub_cache() / f"models--{repo_id.replace('/', '--')}"
    snapshots_root = repo_dir / "snapshots"
    blobs_root = repo_dir / "blobs"
    if revision is None:
        revision = huggingface_revision(repo_id)
    if revision is None:
        return None
    if _REVISION.fullmatch(revision) is None:
        raise RuntimeError(f"unsafe Hugging Face revision for {repo_id!r}")
    if (
        not snapshots_root.is_dir()
        or snapshots_root.is_symlink()
        or not blobs_root.is_dir()
        or blobs_root.is_symlink()
    ):
        return None
    snapshot = snapshots_root / revision
    if not snapshot.is_dir() or snapshot.is_symlink():
        return None
    resolved_snapshots = snapshots_root.resolve(strict=True)
    resolved_snapshot = snapshot.resolve(strict=True)
    try:
        resolved_snapshot.relative_to(resolved_snapshots)
    except ValueError as error:
        raise RuntimeError(
            f"Hugging Face snapshot escapes its cache root for {repo_id!r}"
        ) from error
    resolved_repo = repo_dir.resolve(strict=True)
    resolved_blobs = blobs_root.resolve(strict=True)
    for cache_component in (resolved_snapshots, resolved_snapshot, resolved_blobs):
        try:
            cache_component.relative_to(resolved_repo)
        except ValueError as error:
            raise RuntimeError(
                f"Hugging Face cache component escapes repo root for {repo_id!r}"
            ) from error
    files = _weight_files(
        resolved_snapshot,
        allowed_symlink_root=resolved_blobs,
    )
    if not files:
        return None
    return ModelWeight(
        name=name,
        repo_id=repo_id,
        revision=revision,
        source="huggingface",
        license=license,
        cache_path=anonymize_path(snapshot),
        files=files,
    )


def _hf_hub_cache() -> Path:
    for variable in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        configured = os.environ.get(variable)
        if configured:
            return Path(configured).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    cache_home = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return cache_home / "huggingface" / "hub"


def local_model_weight(
    path: Path,
    *,
    name: str,
    source: str,
    license: str | None,
) -> ModelWeight | None:
    """Hash one concrete local runtime model without following symlinks."""

    candidate = path.expanduser()
    if not candidate.is_file():
        return None
    if candidate.is_symlink():
        raise RuntimeError(f"runtime model may not be a symlink: {candidate}")
    size_bytes, digest = _stable_sha256(candidate.resolve(strict=True))
    return ModelWeight(
        name=name,
        repo_id=None,
        revision=None,
        source=source,
        license=license,
        cache_path=anonymize_path(candidate.parent),
        files=(
            ModelWeightFile(
                relpath=candidate.name,
                size_bytes=size_bytes,
                sha256=digest,
            ),
        ),
    )


def paddlex_submodels(config: object) -> dict[str, str | None]:
    """Map each enabled ``model_name`` to its explicit ``model_dir``.

    Walks a merged PaddleX pipeline config (a nested plain/``AttrDict``
    mapping) and prunes ``SubModules``/``SubPipelines`` branches whose
    sibling ``use_*`` flag is ``False``, so only submodels the pipeline is
    actually configured to build are reported. A ``None`` dir means the
    managed official-models cache.
    """

    found: dict[str, str | None] = {}
    for _, node in _walk_enabled(config):
        model_name = node.get("model_name")
        if isinstance(model_name, str) and model_name:
            model_dir = node.get("model_dir")
            found.setdefault(
                model_name,
                model_dir if isinstance(model_dir, str) and model_dir else None,
            )
    return found


def paddlex_text_recognition_model(config: object) -> str | None:
    """Return the enabled ``TextRecognition`` submodule's model name."""

    for key, node in _walk_enabled(config):
        if key == "TextRecognition":
            model_name = node.get("model_name")
            if isinstance(model_name, str) and model_name:
                return model_name
    return None


def _walk_enabled(
    node: object, key: str | None = None
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    if isinstance(node, dict):
        yield key, node
        for child_key, child in node.items():
            if child_key in ("SubModules", "SubPipelines") and isinstance(child, dict):
                for branch_key, branch in child.items():
                    if not _branch_disabled(node, str(branch_key)):
                        yield from _walk_enabled(branch, str(branch_key))
            else:
                yield from _walk_enabled(child, str(child_key))
    elif isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_enabled(item, key)


def _branch_disabled(parent: dict[str, Any], branch_key: str) -> bool:
    """Return whether a sibling ``use_*`` flag disables a pipeline branch.

    Flag and branch names differ only in casing/underscores (for example
    ``use_textline_orientation`` disables ``TextLineOrientation``), so both
    sides are compared with underscores stripped.
    """

    target = branch_key.replace("_", "").lower()
    for key, setting in parent.items():
        if (
            isinstance(key, str)
            and key.startswith("use_")
            and setting is False
            and key[4:].replace("_", "").lower() == target
        ):
            return True
    return False


def paddlex_weight(model_name: str, model_dir: str | None) -> ModelWeight | None:
    """Resolve one PaddleX model directory into provenance, else ``None``.

    Official snapshots ship a ``README.md`` whose YAML front matter carries
    the model license; the download hoster (HF/AIStudio/ModelScope/BOS) is
    not recorded in the cache, so no repo id or revision is claimed.
    """

    official_root = paddlex_official_models_dir()
    root = Path(model_dir).expanduser() if model_dir else official_root / model_name
    if not root.is_dir():
        return None
    if root.is_symlink():
        raise RuntimeError(f"PaddleX model root may not be a symlink: {root}")
    if model_dir is None:
        if not official_root.is_dir() or official_root.is_symlink():
            raise RuntimeError(
                f"PaddleX official-models root is unsafe: {official_root}"
            )
        try:
            root.resolve(strict=True).relative_to(official_root.resolve(strict=True))
        except ValueError as error:
            raise RuntimeError(
                f"PaddleX model root escapes official-models cache: {root}"
            ) from error
    files = _weight_files(root)
    if not files:
        return None
    return ModelWeight(
        name=model_name,
        repo_id=None,
        revision=None,
        source="paddlex-official-models" if model_dir is None else "local-model-dir",
        license=_front_matter_license(root / "README.md"),
        cache_path=anonymize_path(root),
        files=files,
    )


def paddlex_official_models_dir() -> Path:
    cache = os.environ.get("PADDLE_PDX_CACHE_HOME")
    base = Path(cache).expanduser() if cache else Path.home() / ".paddlex"
    return base / "official_models"


def _front_matter_license(readme: Path) -> str | None:
    if not readme.is_file():
        return None
    try:
        lines = readme.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    if not lines or lines[0].strip() != "---":
        return None
    for line in lines[1:64]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        if key.strip().lower() == "license":
            return value.strip() or None
    return None


def _weight_files(
    root: Path, *, allowed_symlink_root: Path | None = None
) -> tuple[ModelWeightFile, ...]:
    resolved_root = root.resolve(strict=True)
    resolved_symlink_root = (
        allowed_symlink_root.resolve(strict=True)
        if allowed_symlink_root is not None
        else None
    )
    files: list[ModelWeightFile] = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if any(part.startswith(".") for part in relative.parts):
            continue
        parent = root
        for part in relative.parts[:-1]:
            parent = parent / part
            if parent.is_symlink():
                raise RuntimeError(
                    f"model cache contains a directory symlink: {parent}"
                )
        if not path.is_file():
            continue
        resolved = path.resolve(strict=True)
        allowed_root = resolved_symlink_root if path.is_symlink() else resolved_root
        if allowed_root is None:
            raise RuntimeError(f"model cache contains an unexpected symlink: {path}")
        try:
            resolved.relative_to(allowed_root)
        except ValueError as error:
            raise RuntimeError(
                f"model cache file escapes its allowed root: {path}"
            ) from error
        size_bytes, digest = _stable_sha256(resolved)
        files.append(
            ModelWeightFile(
                relpath=relative.as_posix(),
                size_bytes=size_bytes,
                sha256=digest,
            )
        )
    return tuple(files)


def _stable_sha256(path: Path) -> tuple[int, str]:
    """Hash an opened file and fail if its identity changes during the read."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    identity_before = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    identity_after = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if identity_before != identity_after:
        raise RuntimeError(f"model cache file changed while hashing: {path}")
    return after.st_size, digest.hexdigest()
