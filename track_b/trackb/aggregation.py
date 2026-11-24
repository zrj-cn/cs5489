"""Turn per-window class score sequences into action intervals.

Input: centers t_k (uniform stride) and P(yes) scores S[k, c] for a full
video. No ground-truth boundaries are involved anywhere in this module.

Pipeline:
  1. optional temporal smoothing of each class sequence
  2. background rejection -> boolean activity mask per (time, class)
       threshold   active if S[k,c] >= tau_c
       relative    ... and S[k,c] >= alpha * max_c' S[k,c']
       background  ... and S[k,c] > S_bg[k]  (needs a background question)
     A time step with no active class is background; nothing is forced into
     an action class.
  3. contiguous active runs -> intervals [t_first - stride/2, t_last + stride/2]
     (gaps <= merge_gap merged, intervals < min_duration dropped), repeated
     for each threshold in `thresholds` to get multi-scale candidates
  4. confidence per interval: mean | max | contrast (average of the inside
     mean and the inside-minus-surroundings contrast)
  5. per-class temporal NMS, then the top `max_per_video` detections

Optional class gate (step 0, `gate`): class probabilities from a separate
"which action is this?" question, per video or per chunk of it, reweight or
remove classes before step 1. Specs: "none", "<level>:soft<alpha>" (scores
times gate^alpha) or "<level>:top<k>" (only the k most likely classes stay),
with level "video" or "chunk". Needs gate arrays (tuning.attach_gates).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Sequence

import numpy as np


@dataclass
class Detection:
    label: str
    label_index: int
    start: float
    end: float
    score: float

    def to_dict(self) -> dict:
        return {"label": self.label, "label_id": self.label_index,
                "segment": [round(self.start, 3), round(self.end, 3)], "score": round(self.score, 6)}


@dataclass
class AggregationParams:
    smooth_kernel_s: float = 0.0
    smooth_type: str = "mean"             # mean | median | max
    thresholds: list[float] = field(default_factory=lambda: [0.5])
    class_thresholds: dict[str, float] = field(default_factory=dict)  # optional per-class tau (override)
    rejection: str = "threshold"          # threshold | relative | background
    relative_alpha: float = 0.5
    merge_gap_s: float = 0.0
    min_duration_s: float = 0.0
    score_type: str = "mean"              # mean | max | contrast
    contrast_margin: float = 0.25         # fraction of interval length on each side
    nms_iou: float = 0.5
    nms_type: str = "hard"                # hard | soft | none
    soft_sigma: float = 0.5
    min_score: float = 0.0
    max_per_video: int = 200
    gate: str = "none"                    # none | video|chunk:soft<alpha> | video|chunk:top<k>

    @classmethod
    def from_dict(cls, d: dict | None) -> "AggregationParams":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown aggregation keys: {sorted(unknown)}")
        if "thresholds" in d and not isinstance(d["thresholds"], (list, tuple)):
            d["thresholds"] = [d["thresholds"]]
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
def smooth(scores: np.ndarray, stride: float, kernel_s: float, kind: str = "mean") -> np.ndarray:
    """Centered smoothing along time (axis 0) with edge replication."""
    k = int(round(kernel_s / stride)) if kernel_s > 0 else 1
    if k <= 1 or scores.shape[0] <= 1:
        return scores.copy()
    if k % 2 == 0:
        k += 1
    h = k // 2
    pad = np.pad(scores, ((h, h),) + ((0, 0),) * (scores.ndim - 1), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)   # [T, ..., k]
    if kind == "mean":
        return win.mean(-1)
    if kind == "median":
        return np.median(win, -1)
    if kind == "max":
        return win.max(-1)
    raise ValueError(f"unknown smooth_type {kind!r}")


def active_mask(scores: np.ndarray, tau: np.ndarray, p: AggregationParams,
                bg: np.ndarray | None = None) -> np.ndarray:
    """Boolean [T, C]: which classes are judged present at each time step."""
    m = scores >= tau[None, :]
    if p.rejection == "threshold":
        return m
    if p.rejection == "relative":
        return m & (scores >= p.relative_alpha * scores.max(axis=1, keepdims=True))
    if p.rejection == "background":
        if bg is None:
            raise ValueError("rejection=background needs a background question "
                             "(questions.background_question.detection)")
        return m & (scores > bg[:, None])
    raise ValueError(f"unknown rejection rule {p.rejection!r}")


def apply_gate(scores: np.ndarray, spec: str, gate_chunk: np.ndarray | None,
               gate_video: np.ndarray | None) -> np.ndarray:
    """Reweight [T, C] scores with class-gate probabilities (see module docstring)."""
    if spec == "none":
        return scores
    try:
        level, mode = spec.split(":")
    except ValueError:
        raise ValueError(f"gate spec must be none, <level>:soft<alpha> or <level>:top<k>, got {spec!r}") from None
    if level == "video":
        if gate_video is None:
            raise ValueError("gate needs class-gate scores for this video (score-gate, tuning.attach_gates)")
        w = np.broadcast_to(np.asarray(gate_video, np.float64)[None, :], scores.shape)
    elif level == "chunk":
        if gate_chunk is None:
            raise ValueError("gate needs class-gate scores for this video (score-gate, tuning.attach_gates)")
        w = np.asarray(gate_chunk, np.float64)
    else:
        raise ValueError(f"gate level must be video or chunk, got {level!r}")
    if w.shape != scores.shape:
        raise ValueError(f"gate shape {w.shape} does not match scores {scores.shape}")
    if mode.startswith("soft"):
        return scores * w ** float(mode[4:])
    if mode.startswith("top"):
        k = int(mode[3:])
        kth = -np.sort(-w, axis=1)[:, k - 1:k]
        return scores * (w >= kth)
    raise ValueError(f"unknown gate mode {mode!r}")


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (i0, i1) index ranges of consecutive True values."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def _merge_runs(rs: list[tuple[int, int]], max_gap_steps: int) -> list[tuple[int, int]]:
    if not rs or max_gap_steps <= 0:
        return rs
    out = [rs[0]]
    for a, b in rs[1:]:
        if a - out[-1][1] - 1 <= max_gap_steps:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _confidence(seq: np.ndarray, i0: int, i1: int, p: AggregationParams) -> float:
    inside = seq[i0:i1 + 1]
    if p.score_type == "mean":
        return float(inside.mean())
    if p.score_type == "max":
        return float(inside.max())
    if p.score_type == "contrast":
        m = max(1, int(round((i1 - i0 + 1) * p.contrast_margin)))
        outside = np.concatenate([seq[max(0, i0 - m):i0], seq[i1 + 1:i1 + 1 + m]])
        out_mean = float(outside.mean()) if outside.size else 0.0
        return float(np.clip(inside.mean() - out_mean, 0.0, 1.0) * 0.5 + inside.mean() * 0.5)
    raise ValueError(f"unknown score_type {p.score_type!r}")


def tiou_1d(seg: tuple[float, float], segs: np.ndarray) -> np.ndarray:
    """tIoU between one [s, e] and an array of segments [N, 2]."""
    if len(segs) == 0:
        return np.zeros(0)
    segs = np.asarray(segs, np.float64)
    inter = np.clip(np.minimum(seg[1], segs[:, 1]) - np.maximum(seg[0], segs[:, 0]), 0, None)
    union = (seg[1] - seg[0]) + (segs[:, 1] - segs[:, 0]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def temporal_nms(dets: list[Detection], iou: float, kind: str = "hard",
                 sigma: float = 0.5, min_score: float = 0.0) -> list[Detection]:
    """Per-class NMS. Soft-NMS uses a Gaussian decay exp(-tiou^2 / sigma)."""
    if kind == "none" or not dets:
        return sorted(dets, key=lambda d: -d.score)
    out: list[Detection] = []
    by_cls: dict[int, list[Detection]] = {}
    for d in dets:
        by_cls.setdefault(d.label_index, []).append(d)
    for ds in by_cls.values():
        segs = np.array([[d.start, d.end] for d in ds])
        scores = np.array([d.score for d in ds], np.float64)
        alive = np.ones(len(ds), bool)
        while alive.any():
            i = int(np.argmax(np.where(alive, scores, -np.inf)))
            if scores[i] < min_score:
                break
            alive[i] = False
            keep = ds[i]
            out.append(Detection(keep.label, keep.label_index, keep.start, keep.end, float(scores[i])))
            ov = tiou_1d((keep.start, keep.end), segs)
            if kind == "hard":
                alive &= ov <= iou
            elif kind == "soft":
                scores = np.where(alive, scores * np.exp(-(ov ** 2) / sigma), scores)
            else:
                raise ValueError(f"unknown nms_type {kind!r}")
    return sorted(out, key=lambda d: -d.score)


def aggregate(centers: np.ndarray, scores: np.ndarray, duration: float,
              class_names: Sequence[str], params: AggregationParams,
              bg_scores: np.ndarray | None = None, stride: float | None = None,
              gate_chunk: np.ndarray | None = None, gate_video: np.ndarray | None = None) -> list[Detection]:
    """Score sequences [T, C] at uniform `centers` -> detections for one video."""
    centers = np.asarray(centers, np.float64)
    scores = np.asarray(scores, np.float64)
    T, C = scores.shape if scores.ndim == 2 else (0, len(class_names))
    if T == 0:
        return []
    if C != len(class_names):
        raise ValueError(f"{C} score columns but {len(class_names)} class names")
    if stride is None:
        stride = float(np.median(np.diff(centers))) if T > 1 else max(duration, 1e-3)
    scores = apply_gate(scores, params.gate, gate_chunk, gate_video)
    s = smooth(scores, stride, params.smooth_kernel_s, params.smooth_type)
    bg = smooth(bg_scores[:, None], stride, params.smooth_kernel_s, params.smooth_type)[:, 0] \
        if bg_scores is not None else None
    gap = int(round(params.merge_gap_s / stride))
    cands: list[Detection] = []
    for thr in params.thresholds:
        tau = np.array([params.class_thresholds.get(n, thr) for n in class_names], np.float64)
        mask = active_mask(s, tau, params, bg)
        for c, name in enumerate(class_names):
            for i0, i1 in _merge_runs(runs(mask[:, c]), gap):
                st = max(0.0, centers[i0] - stride / 2)
                en = min(duration, centers[i1] + stride / 2)
                if en - st < params.min_duration_s:
                    continue
                cands.append(Detection(name, c, st, en, _confidence(s[:, c], i0, i1, params)))
    # several thresholds can produce the same interval; keep one copy
    uniq: dict[tuple, Detection] = {}
    for d in cands:
        key = (d.label_index, round(d.start, 6), round(d.end, 6))
        if key not in uniq or d.score > uniq[key].score:
            uniq[key] = d
    dets = temporal_nms(list(uniq.values()), params.nms_iou, params.nms_type,
                        params.soft_sigma, params.min_score)
    dets = [d for d in dets if d.score >= params.min_score]
    return dets[:params.max_per_video]
