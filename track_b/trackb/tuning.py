"""Aggregate cached window scores into detections, and select aggregation
settings by grid search on development videos (never on test)."""
from __future__ import annotations

import itertools
from pathlib import Path

from .aggregation import AggregationParams, aggregate
from .evaluation import detection_map
from .pipeline import load_video_scores


def detections_from_scores(scores: list[dict], params: AggregationParams) -> dict[str, list[dict]]:
    out = {}
    for s in scores:
        dets = aggregate(s["centers"], s["probs"], s["duration"], s["class_names"], params,
                         bg_scores=s["bg_probs"], stride=s["stride"],
                         gate_chunk=s.get("gate_chunk"), gate_video=s.get("gate_video"))
        out[s["video_id"]] = [d.to_dict() for d in dets]
    return out


def load_scores_for(video_ids: list[str], scores_dir: Path) -> list[dict]:
    missing = [v for v in video_ids if not (scores_dir / f"{v}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos have no cached scores in {scores_dir} "
                                f"(e.g. {missing[:3]}); run `score-videos` first")
    return [load_video_scores(scores_dir / f"{v}.npz") for v in video_ids]


def attach_gates(scores: list[dict], gate_dir: Path) -> list[dict]:
    """Add class-gate probabilities (from `score-gate`) to loaded score caches:
    gate_chunk [T, C] (the gate of the chunk each candidate came from) and
    gate_video [C] (their average over the video's candidates)."""
    import numpy as np

    from .backends.videojev import chunk_owner
    from .io_utils import load_scores

    missing = [s["video_id"] for s in scores if not (gate_dir / f"{s['video_id']}.npz").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} videos have no class-gate scores in {gate_dir} "
                                f"(e.g. {missing[:3]}); run `score-gate` first")
    for s in scores:
        g = load_scores(gate_dir / f"{s['video_id']}.npz")
        s["gate_chunk"] = g["probs"][chunk_owner(s["centers"], g["chunks"])]
        s["gate_video"] = s["gate_chunk"].mean(0)
    return scores


def grid_search(scores: list[dict], gt: dict, class_names: list[str], base: dict,
                grid: dict[str, list], tious, objective: str = "average_mAP") -> tuple[dict, list[dict]]:
    keys = sorted(grid)
    table = []
    best, best_val = None, -1.0
    for values in itertools.product(*(grid[k] for k in keys)):
        d = dict(base)
        d.update(dict(zip(keys, values)))
        params = AggregationParams.from_dict(d)
        res = detection_map(gt, detections_from_scores(scores, params), class_names, tious)
        val = res[objective] if objective == "average_mAP" else res["mAP"][objective]
        table.append({"params": dict(zip(keys, values)), objective: val, "mAP": res["mAP"]})
        if val > best_val:
            best, best_val = params.to_dict(), val
    table.sort(key=lambda r: -r[objective])
    return best, table


def cv_grid_search(scores: list[dict], gt: dict, class_names: list[str], base: dict,
                   grid: dict[str, list], tious, objective: str = "average_mAP",
                   k: int = 5, seed: int = 0) -> dict:
    """Cross-validated estimate of "grid-search the aggregation, then detect".

    Videos are split into K folds (a video's windows never straddle folds).
    For each fold the setting with the best `objective` on the other K-1 folds
    is applied to the held-out fold. Reports the out-of-fold mAP (all held-out
    detections pooled) and the per-fold mAPs, plus which settings were chosen.
    """
    import numpy as np

    keys = sorted(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*(grid[k_] for k_ in keys))]
    vids = [s["video_id"] for s in scores]
    # aggregation is per video, so every setting's detections are computed once
    dets = []
    for c in combos:
        d = dict(base)
        d.update(c)
        dets.append(detections_from_scores(scores, AggregationParams.from_dict(d)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(vids))
    folds = [sorted(vids[i] for i in f) for f in np.array_split(perm, k)]

    def score_of(res):
        return res[objective] if objective == "average_mAP" else res["mAP"][objective]

    oof: dict[str, list[dict]] = {}
    fold_rows = []
    for fi, held in enumerate(folds):
        train = [v for v in vids if v not in set(held)]
        gt_tr = {v: gt[v] for v in train}
        vals = [score_of(detection_map(gt_tr, {v: d[v] for v in train}, class_names, tious)) for d in dets]
        bi = int(np.argmax(vals))
        gt_te = {v: gt[v] for v in held}
        te = detection_map(gt_te, {v: dets[bi][v] for v in held}, class_names, tious)
        oof.update({v: dets[bi][v] for v in held})
        fold_rows.append({"fold": fi, "n_videos": len(held), "chosen": combos[bi],
                          "train_" + objective: vals[bi], "heldout_average_mAP": te["average_mAP"],
                          "heldout_mAP": te["mAP"]})
    res = detection_map(gt, oof, class_names, tious)
    fm = [r["heldout_average_mAP"] for r in fold_rows]
    return {"k": k, "seed": seed, "folds": fold_rows, "fold_mean": float(np.nanmean(fm)),
            "fold_std": float(np.nanstd(fm)),
            "oof": {"average_mAP": res["average_mAP"], "mAP": res["mAP"], "per_class_AP": res["per_class_AP"]},
            "n_settings": len(combos)}
