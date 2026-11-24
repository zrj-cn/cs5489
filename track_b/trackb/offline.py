"""Guards against implicit downloads and helpers for local-asset checks.

Every model load in this project goes through `enforce_offline()` first, so
Hugging Face hub / transformers / peft / datasets refuse network access, and
through `require_local_dir()`, so a missing asset produces an actionable
message instead of a download attempt.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "GIT_LFS_SKIP_SMUDGE": "1",
    "DO_NOT_TRACK": "1",
}


class MissingAssetError(RuntimeError):
    """A required local file/directory is absent. The message says how to get it."""


def enforce_offline() -> None:
    """Force local-only behaviour for HF libraries. Call before importing them."""
    for k, v in OFFLINE_ENV.items():
        os.environ[k] = v


def require_local_dir(path: Path | None, what: str, must_contain: Iterable[str] = (),
                      any_of: Iterable[Iterable[str]] = (), how: str = "") -> Path:
    """Check that `path` is an existing local directory with the expected files.

    `must_contain`: names (glob patterns allowed) that each must match a file.
    `any_of`: groups where at least one pattern in each group must match.
    """
    hint = f"\n  How to obtain it: {how}" if how else ""
    hint += "\n  See DOWNLOADS.md for the full manifest."
    if path is None:
        raise MissingAssetError(f"{what}: no path configured.{hint}")
    if not path.exists():
        raise MissingAssetError(f"{what}: expected a local directory at {path}, which does not exist.{hint}")
    if not path.is_dir():
        raise MissingAssetError(f"{what}: {path} is not a directory.{hint}")
    missing = [pat for pat in must_contain if not any(path.glob(pat))]
    for group in any_of:
        group = list(group)
        if not any(any(path.glob(pat)) for pat in group):
            missing.append(" or ".join(group))
    if missing:
        raise MissingAssetError(
            f"{what}: {path} exists but is missing: {', '.join(missing)}.{hint}")
    _check_not_lfs_pointer(path, what, hint)
    return path


def _check_not_lfs_pointer(path: Path, what: str, hint: str) -> None:
    """Catch weights cloned without `git lfs pull` (tiny text pointer files)."""
    for f in list(path.glob("*.safetensors"))[:4]:
        if f.stat().st_size < 1024:
            with open(f, "rb") as fh:
                head = fh.read(64)
            if head.startswith(b"version https://git-lfs"):
                raise MissingAssetError(
                    f"{what}: {f} is a Git LFS pointer, not the real weights.{hint}")
