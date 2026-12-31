"""Containment checks for names that come from an untrusted checkpoint.

A checkpoint's index/manifest names its shard files. Those names are joined
onto the checkpoint directory and the result is read -- in one streaming
path it is later deleted. A name like ``../../victim``, an absolute path, a
Windows drive/UNC path, or a symlink pointing out of the directory must
therefore be refused before any read or unlink, in one shared place, so
every converter entry point gets the same boundary: files stay inside the
directory the operator named.

Pure stdlib on purpose: the lightweight converters (flux/kokoro/qwen3_tts)
must not gain a numpy import just to validate a filename.
"""
from __future__ import annotations

import pathlib
import re

_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def _reject(name, error):
    raise error(f"unsafe path in checkpoint metadata: {name!r} "
                "(must stay inside the checkpoint directory)")


def contained_path(base, name, error=ValueError) -> pathlib.Path:
    """`base / name`, refusing anything that escapes `base`.

    Rejects non-strings, empty names, NUL, backslashes (Windows separators),
    absolute POSIX paths, Windows drive/UNC paths, ``..``/empty components,
    and symlinks (in any component) whose target resolves outside `base`.
    Subdirectories inside `base` stay allowed. Returns the lexical path
    (not the resolved one) so unlinking it removes a symlink itself, never
    its target. Residual risk: a symlink swapped between this check and
    the later open/unlink (TOCTOU) is not covered; the check is re-run at
    each use site that deletes.
    """
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
        _reject(name, error)
    if name.startswith("/") or _WINDOWS_DRIVE.match(name):
        _reject(name, error)
    parts = name.split("/")
    if any(p in ("", "..") for p in parts):
        _reject(name, error)
    base = pathlib.Path(base)
    candidate = base.joinpath(*parts)
    base_resolved = base.resolve()
    resolved = candidate.resolve()
    if resolved != base_resolved and base_resolved not in resolved.parents:
        _reject(name, error)
    if resolved == base_resolved:
        _reject(name, error)
    return candidate


def check_contained(base, path, error=ValueError) -> pathlib.Path:
    """A path discovered inside `base` (e.g. by glob) whose resolved target
    must also stay inside `base` -- a symlinked shard pointing out is refused."""
    base_resolved = pathlib.Path(base).resolve()
    resolved = pathlib.Path(path).resolve()
    if resolved == base_resolved or base_resolved not in resolved.parents:
        _reject(str(path), error)
    return pathlib.Path(path)


def guarded_unlink(base, name, error=ValueError) -> None:
    """Delete `base / name` only after re-validating containment.

    Refuses directories; a missing file is fine (streaming shards may
    already be gone). The lexical path is unlinked, so an in-directory
    symlink deletes the link, not its target.
    """
    p = contained_path(base, name, error)
    if p.is_dir() and not p.is_symlink():
        raise error(f"refusing to delete directory {p}")
    p.unlink(missing_ok=True)


def safe_tensor_name(name, error=ValueError) -> str:
    """A tensor name that is safe as a filename and as an index-line field.

    No separators, no whitespace/newlines (index injection), no leading
    dot/dash, no ``..`` run.
    """
    if not isinstance(name, str) or not _SAFE_NAME.match(name) or ".." in name:
        raise error(f"unsafe tensor name in checkpoint metadata: {name!r}")
    return name


def safe_url_relative(name, error=ValueError) -> str:
    """A shard name safe to append to a repository URL path.

    Same traversal rules as `contained_path`, plus no query/fragment/
    scheme characters that would change which URL is fetched.
    """
    if not isinstance(name, str) or any(c in name for c in "?#%") or "://" in name:
        _reject(name, error)
    # Reuse the lexical rules without touching the filesystem.
    if not name or "\x00" in name or "\\" in name or name.startswith("/") or _WINDOWS_DRIVE.match(name):
        _reject(name, error)
    if any(p in ("", "..") for p in name.split("/")):
        _reject(name, error)
    return name
