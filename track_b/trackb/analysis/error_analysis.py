"""False-positive breakdown and per-class analysis of detection results.

Follows the spirit of DETAD (Alwassel et al., ECCV 2018): take the top-k
detections of each class, k = number of ground-truth instances of that class
(G), and label every detection that is not a true positive at tIoU 0.5 as
  double       right class, tIoU >= 0.5 with an instance already matched
  localization right class, 0.1 <= tIoU < 0.5 with some instance
  confusion    wrong class, tIoU >= 0.1 with an instance of another class
  background   tIoU < 0.1 with every instance
"""
from __future__ import annotations

import numpy as np

from ..aggregation import tiou_1d

TYPES = ["true positive", "double", "localization", "confusion", "background"]


def fp_breakdown(gt: dict, pred: dict, class_names, tiou: float = 0.5, k_mult: float = 1.0) -> dict:
    counts = dict.fromkeys(TYPES, 0)
    for c in class_names:
        g = {v: np.array([a["segment"] for a in anns if a["label"] == c]).reshape(-1, 2) for v, anns in gt.items()}
        n_gt = sum(len(x) for x in g.values())
        if n_gt == 0:
            continue
        dets = sorted(((v, d) for v, ds in pred.items() if v in gt for d in ds if d["label"] == c),
                      key=lambda x: -x[1]["score"])[: int(round(k_mult * n_gt))]
        used = {v: np.zeros(len(x), bool) for v, x in g.items()}
        for v, d in dets:
            seg = d["segment"]
            ov = tiou_1d(seg, g[v]) if len(g[v]) else np.zeros(0)
            if ov.size and ov.max() >= tiou:
                free = np.where((ov >= tiou) & ~used[v])[0]
                if free.size:
                    used[v][free[np.argmax(ov[free])]] = True
                    counts["true positive"] += 1
                else:
                    counts["double"] += 1
                continue
            if ov.size and ov.max() >= 0.1:
                counts["localization"] += 1
                continue
            other = np.array([a["segment"] for a in gt[v] if a["label"] != c]).reshape(-1, 2)
            if other.size and tiou_1d(seg, other).max() >= 0.1:
                counts["confusion"] += 1
            else:
                counts["background"] += 1
    n = sum(counts.values())
    return {"counts": counts, "fractions": {k: v / n for k, v in counts.items()} if n else {}, "n": n}


def length_bins(gt: dict, pred: dict, class_names, edges=(0, 2, 4, 8, 1e9), tiou: float = 0.5) -> dict:
    """Recall at tIoU of the top-(2G) detections per class, by ground-truth length."""
    hit = {i: [0, 0] for i in range(len(edges) - 1)}
    for c in class_names:
        n_gt = sum(1 for anns in gt.values() for a in anns if a["label"] == c)
        dets = sorted(((v, d) for v, ds in pred.items() if v in gt for d in ds if d["label"] == c),
                      key=lambda x: -x[1]["score"])[: 2 * n_gt]
        by_v: dict[str, list] = {}
        for v, d in dets:
            by_v.setdefault(v, []).append(d["segment"])
        for v, anns in gt.items():
            for a in anns:
                if a["label"] != c:
                    continue
                L = a["segment"][1] - a["segment"][0]
                b = int(np.searchsorted(edges, L, side="right") - 1)
                hit[b][1] += 1
                if v in by_v and tiou_1d(tuple(a["segment"]), np.array(by_v[v])).max() >= tiou:
                    hit[b][0] += 1
    labels = [f"{edges[i]:g}-{edges[i + 1]:g} s" if edges[i + 1] < 1e8 else f">{edges[i]:g} s"
              for i in range(len(edges) - 1)]
    return {"bins": labels, "recall": [h[0] / h[1] if h[1] else float("nan") for h in hit.values()],
            "n": [h[1] for h in hit.values()]}
