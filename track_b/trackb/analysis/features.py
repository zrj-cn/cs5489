"""Load frozen Visual Jev representations saved during scoring and build the
feature representations compared in the probe experiments.

Recognition (one contact sheet per supplied segment, 9 tiles):
  pyes        20 yes-minus-no LM logit margins: the zero-shot decisions themselves
  vis_mean    vision-tower tokens pooled per tile, then averaged over tiles
              (order-free "bag of frames" appearance)
  vis_meanstd mean and standard deviation over tiles
  vis_tdiff   mean over tiles plus mean |tile_{i+1} - tile_i| (a temporal-difference
              representation, the Track B analogue of Track A's feature differences)
  vis_concat  the 9 tile vectors concatenated in time order (order-aware)
  lm_img      last LM layer averaged over image tokens (contextualised visual tokens)
  lm_last     last LM layer at the final prefix token (image + shared context summary)
  lm_last+pyes

Detection (one sheet per 1 s window; centre tile + whole-window summaries):
  pyes, vis_center, vis_mean, lm_img, lm_last, and any of them with temporal
  context from neighbouring windows (see `temporal_context`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..io_utils import load_scores, read_jsonl

REC_FEATURES = ["pyes", "vis_mean", "vis_meanstd", "vis_tdiff", "vis_concat", "lm_img", "lm_last",
                "lm_last+pyes"]


def load_recognition(run_dir: Path, split: str, backend: str) -> dict:
    """Rows (labels, P(yes), video ids) and raw features, aligned by sample id."""
    # a run may be split into shards: recognition_<split>_<backend>[_shardKofN].jsonl
    stem = f"recognition_{split}_{backend}"
    rows = [r for f in sorted(run_dir.glob(f"{stem}*.jsonl")) for r in read_jsonl(f)]
    feats: dict[str, dict] = {}
    for f in sorted(run_dir.glob(f"{stem}*_features/*.npz")):
        z = load_scores(f)
        for i, sid in enumerate(z["sample_id"]):
            feats[str(sid)] = {k: z[k][i] for k in ("vis_tiles", "lm_img", "lm_last", "margin")}
    rows = [r for r in rows if r["sample_id"] in feats]
    raw = {k: np.stack([feats[r["sample_id"]][k] for r in rows]).astype(np.float32)
           for k in ("vis_tiles", "lm_img", "lm_last", "margin")}
    return {"rows": rows, "y": np.array([r["label_index"] for r in rows]),
            "groups": np.array([r["video_id"] for r in rows]),
            "p_yes": np.array([r["p_yes"] for r in rows]), "raw": raw}


def recognition_features(raw: dict, name: str) -> np.ndarray:
    t = raw["vis_tiles"]                         # [N, 9, H]
    if name == "pyes":
        return raw["margin"]
    if name == "vis_mean":
        return t.mean(1)
    if name == "vis_meanstd":
        return np.concatenate([t.mean(1), t.std(1)], 1)
    if name == "vis_tdiff":
        return np.concatenate([t.mean(1), np.abs(np.diff(t, axis=1)).mean(1)], 1)
    if name == "vis_concat":
        return t.reshape(len(t), -1)
    if name == "lm_img":
        return raw["lm_img"]
    if name == "lm_last":
        return raw["lm_last"]
    if name == "lm_last+pyes":
        return np.concatenate([raw["lm_last"], raw["margin"]], 1)
    raise ValueError(f"unknown recognition feature {name!r}")


# --------------------------------------------------------------------------- #
# detection windows
# --------------------------------------------------------------------------- #
def load_detection_video(scores_dir: Path, video_id: str) -> dict:
    s = load_scores(scores_dir / f"{video_id}.npz")
    f = load_scores(scores_dir / "features" / f"{video_id}.npz")
    if not np.allclose(s["centers"], f["centers"]):
        raise RuntimeError(f"{video_id}: score and feature windows differ")
    out = {"video_id": video_id, "centers": s["centers"], "probs": s["probs"].astype(np.float32),
           "duration": float(s["duration"]), "stride": float(s["stride"]),
           "bg_probs": s["bg_probs"] if s["bg_probs"].size else None, "latency": s["latency"],
           "class_names": [str(c) for c in s["class_names"]]}
    for k in ("vis_center", "vis_mean", "lm_img", "lm_last", "margin"):
        out[k] = f[k].astype(np.float32)
    return out


def window_labels(centers: np.ndarray, gt: list[dict], class_names: list[str]) -> np.ndarray:
    """Multi-label targets [T, C]: class c is active if a GT instance covers the centre."""
    Y = np.zeros((len(centers), len(class_names)), np.int8)
    idx = {n: i for i, n in enumerate(class_names)}
    for a in gt:
        s, e = a["segment"]
        Y[(centers >= s) & (centers <= e), idx[a["label"]]] = 1
    return Y


def temporal_context(X: np.ndarray, offsets=(-2, -1, 1, 2), diffs: bool = True) -> np.ndarray:
    """Stack a window's features with its neighbours' (edge-replicated) and,
    optionally, the forward/backward differences X[t+1]-X[t] and X[t]-X[t-1]."""
    T = len(X)
    parts = [X]
    for o in offsets:
        parts.append(X[np.clip(np.arange(T) + o, 0, T - 1)])
    if diffs:
        nxt = X[np.clip(np.arange(T) + 1, 0, T - 1)]
        prv = X[np.clip(np.arange(T) - 1, 0, T - 1)]
        parts += [nxt - X, X - prv]
    return np.concatenate(parts, 1)


def detection_features(v: dict, name: str) -> np.ndarray:
    """`name` is a base feature, optionally with '+ctx' (neighbours and differences)."""
    base, _, ctx = name.partition("+")
    if base == "pyes":
        X = v["margin"]
    elif base in ("vis_center", "vis_mean", "lm_img", "lm_last"):
        X = v[base]
    else:
        raise ValueError(f"unknown detection feature {name!r}")
    return temporal_context(X) if ctx == "ctx" else X
