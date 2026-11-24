"""Project paths and the helper that puts an upstream repo on `sys.path`.

ActionFormer and TemporalMaxer both ship a top-level package called `libs`,
so only one of them can be importable in a process. `use_repo` enforces that.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (this file: track_a/tracka/paths.py)
THIRD_PARTY = ROOT / "third_party"
REPOS = {
    "actionformer": THIRD_PARTY / "actionformer_release",
    "temporalmaxer": THIRD_PARTY / "TemporalMaxer",
}

DATA = ROOT / "data" / "thumos14" / "actionformer"
FEATS = DATA / "i3d_features"
AF_JSON = DATA / "annotations" / "thumos14.json"
TRACKA_JSON = DATA / "annotations" / "thumos14_tracka.json"
SPLITS = ROOT / "data" / "splits" / "thumos14_trackb.json"

RUNS = ROOT / "runs" / "tracka"
RESULTS = ROOT / "results" / "tracka"

_active: str | None = None


def use_repo(name: str = "actionformer") -> Path:
    """Make `import libs` resolve to the given upstream repo (once per process)."""
    global _active
    if name not in REPOS:
        raise ValueError(f"unknown repo {name!r}; choose from {sorted(REPOS)}")
    if _active is not None and _active != name:
        raise RuntimeError(f"repo {_active!r} already active; {name!r} needs a new process")
    repo = REPOS[name]
    if not repo.is_dir():
        raise FileNotFoundError(f"{repo} missing; see DOWNLOADS.md (Track A)")
    # upstream metrics.py uses np.float, removed in numpy 1.24; restore the alias
    # (it was exactly the builtin float) instead of editing upstream code
    import numpy as np
    if not hasattr(np, "float"):
        np.float = float
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    _active = name
    return repo
