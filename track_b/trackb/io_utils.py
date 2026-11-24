"""Small I/O helpers: JSONL, detection result files, score caches."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=_np_default)
    return path


def read_json(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, default=_np_default) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _np_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def save_scores(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def load_scores(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def detections_file(results: dict[str, list[dict]], meta: dict) -> dict:
    """ActivityNet-style result file used by ActionFormer-type evaluators."""
    return {"version": "trackb-0.1", "results": results, "external_data": {}, "meta": meta}


def write_detections_csv(path: Path, results: dict[str, list[dict]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("video_id,label,start,end,score\n")
        for vid, dets in sorted(results.items()):
            for d in dets:
                fh.write(f"{vid},{d['label']},{d['segment'][0]:.3f},{d['segment'][1]:.3f},{d['score']:.6f}\n")
    return path
