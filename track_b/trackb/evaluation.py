"""Metrics: recognition accuracy (supplied segments) and detection mAP (full videos).

Detection AP follows the ActivityNet / ActionFormer protocol: predictions of a
class are sorted by score, each is matched to the unmatched ground-truth
instance of the same class and video with the highest tIoU >= threshold, and
AP is the area under the interpolated (monotone) precision-recall curve.
THUMOS14 is reported at tIoU 0.3:0.1:0.7 and their average.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from .aggregation import tiou_1d

DEFAULT_TIOUS = (0.3, 0.4, 0.5, 0.6, 0.7)


# --------------------------------------------------------------------------- #
# recognition
# --------------------------------------------------------------------------- #
def recognition_metrics(labels: Sequence[int], preds: Sequence[int], class_names: Sequence[str]) -> dict:
    y = np.asarray(labels, int)
    p = np.asarray(preds, int)
    C = len(class_names)
    if len(y) == 0:
        return {"n": 0, "accuracy": float("nan")}
    cm = np.zeros((C, C), int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    per_class = {}
    for c, name in enumerate(class_names):
        n = int(cm[c].sum())
        if n:
            per_class[name] = {"n": n, "accuracy": float(cm[c, c] / n)}
    accs = [v["accuracy"] for v in per_class.values()]
    return {"n": int(len(y)), "accuracy": float((y == p).mean()),
            "mean_class_accuracy": float(np.mean(accs)) if accs else float("nan"),
            "per_class": per_class, "confusion": cm.tolist(), "class_names": list(class_names)}


def topk_accuracy(labels: Sequence[int], scores: np.ndarray, k: int) -> float:
    y = np.asarray(labels, int)
    top = np.argsort(-np.asarray(scores), axis=1)[:, :k]
    return float(np.mean([y[i] in top[i] for i in range(len(y))])) if len(y) else float("nan")


# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
def interpolated_ap(prec: np.ndarray, rec: np.ndarray) -> float:
    """VOC/ActivityNet all-point interpolated average precision."""
    mprec = np.concatenate([[0.0], prec, [0.0]])
    mrec = np.concatenate([[0.0], rec, [1.0]])
    for i in range(len(mprec) - 2, -1, -1):
        mprec[i] = max(mprec[i], mprec[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0] + 1
    return float(np.sum((mrec[idx] - mrec[idx - 1]) * mprec[idx]))


def average_precision_class(gt: list[tuple[str, float, float]], pred: list[tuple[str, float, float, float]],
                            tious: Sequence[float]) -> np.ndarray:
    """AP of one class at each tIoU threshold.

    gt:   (video_id, start, end)
    pred: (video_id, start, end, score)
    """
    ap = np.zeros(len(tious))
    if len(gt) == 0:
        return ap * np.nan
    if len(pred) == 0:
        return ap
    gt_by_vid: dict[str, np.ndarray] = {}
    gt_index: dict[str, list[int]] = {}
    for j, (v, s, e) in enumerate(gt):
        gt_index.setdefault(v, []).append(j)
    for v, idxs in gt_index.items():
        gt_by_vid[v] = np.array([[gt[j][1], gt[j][2]] for j in idxs])
    order = np.argsort([-p[3] for p in pred], kind="stable")
    tp = np.zeros((len(tious), len(pred)))
    fp = np.zeros((len(tious), len(pred)))
    used = {t: {v: np.zeros(len(g), bool) for v, g in gt_by_vid.items()} for t in range(len(tious))}
    for rank, i in enumerate(order):
        v, s, e, _ = pred[i]
        if v not in gt_by_vid:
            fp[:, rank] = 1
            continue
        ov = tiou_1d((s, e), gt_by_vid[v])
        cand = np.argsort(-ov, kind="stable")
        for ti, thr in enumerate(tious):
            matched = False
            for j in cand:
                if ov[j] < thr:
                    break
                if used[ti][v][j]:
                    continue
                used[ti][v][j] = True
                matched = True
                break
            tp[ti, rank] = matched
            fp[ti, rank] = not matched
    n_gt = len(gt)
    for ti in range(len(tious)):
        ctp, cfp = np.cumsum(tp[ti]), np.cumsum(fp[ti])
        rec = ctp / n_gt
        prec = ctp / np.maximum(ctp + cfp, 1e-12)
        ap[ti] = interpolated_ap(prec, rec)
    return ap


def detection_map(gt: dict[str, list[dict]], pred: dict[str, list[dict]],
                  class_names: Sequence[str], tious: Iterable[float] = DEFAULT_TIOUS) -> dict:
    """gt / pred: {video_id: [{"label", "segment": [s, e], ("score")}]}.

    Only videos present in `gt` are evaluated; predictions for other videos
    are ignored (they would otherwise all be false positives).
    """
    tious = list(tious)
    per_class = {}
    for name in class_names:
        g = [(v, a["segment"][0], a["segment"][1]) for v, anns in gt.items() for a in anns if a["label"] == name]
        p = [(v, d["segment"][0], d["segment"][1], d["score"])
             for v, ds in pred.items() if v in gt for d in ds if d["label"] == name]
        per_class[name] = average_precision_class(g, p, tious)
    mat = np.array([per_class[n] for n in class_names])          # [C, T]
    valid = ~np.isnan(mat).all(axis=1)
    map_t = np.nanmean(mat[valid], axis=0) if valid.any() else np.full(len(tious), np.nan)
    return {
        "tious": tious,
        "mAP": {f"{t:.1f}": float(m) for t, m in zip(tious, map_t)},
        "average_mAP": float(np.mean(map_t)),
        "per_class_AP": {n: {f"{t:.1f}": float(a) for t, a in zip(tious, per_class[n])}
                         for n in class_names if not np.isnan(per_class[n]).all()},
        "n_videos": len(gt),
        "n_gt": int(sum(len(v) for v in gt.values())),
        "n_pred": int(sum(len(pred.get(v, [])) for v in gt)),
    }
