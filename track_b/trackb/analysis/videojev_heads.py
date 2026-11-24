"""Learned detection heads on VideoJev's frozen grounding scores (CPU; reads caches).

The same protocol as the Visual Jev window heads (detection_study.py, §6):
train pool = the 200 annotated validation videos (train + dev), test = 213
test videos touched once per variant.

  * features per 0.5 s candidate:
      logit           VideoJev's 20 grounding logits (the zero-shot decisions)
      logit+ctx       plus the candidates +-1 s and +-2 s away and the
                      forward/backward differences (same time span as §6)
      logit+ctx+gate  plus log class-gate probabilities (chunk and video level)
  * one logistic regression per class; C by 5-fold video-grouped CV on
    out-of-fold per-window mAP
  * aggregation grid-searched on the heads' out-of-fold probabilities
    (VideoJev's 192-setting grid x gate {none, chunk:soft0.25}); its 5-fold CV
    detection mAP is the selection criterion between variants
  * test: each variant once; paired video bootstrap against the zero-shot
    VideoJev + class gate system (frozen dev setting)

    python -m trackb.analysis.videojev_heads [--variants logit logit+ctx logit+ctx+gate]

Output: results/trackb/tables/videojev_heads.json
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from ..aggregation import AggregationParams
from ..config import load_config, resolve_path
from ..data import build_dataset
from ..evaluation import detection_map
from ..io_utils import read_json, write_json
from ..tuning import attach_gates, cv_grid_search, detections_from_scores, grid_search, load_scores_for
from .detection_study import TIOUS, MultiLabelHead, frame_ap, with_probs
from .features import temporal_context, window_labels
from .style import TAB_DIR
from .videojev_study import boot

SCORES = "runs/thumos14_videojev/scores/videojev_4b_local_77ba23931840"
GATE_FROZEN = "runs/thumos14_videojev_gate/tuned_aggregation_frozen_for_test.json"
VARIANTS = ["logit", "logit+ctx", "logit+ctx+gate"]
CS = [0.01, 0.1, 1.0]
STEP_OFFSETS = (-4, -2, 2, 4)      # candidates are 0.5 s apart: +-1 s and +-2 s


def features(v: dict, name: str) -> np.ndarray:
    X = v["logits"].astype(np.float32)
    if "ctx" in name:
        X = temporal_context(X, offsets=STEP_OFFSETS)
    if name.endswith("+gate"):
        eps = 1e-6
        gv = np.broadcast_to(v["gate_video"][None, :], v["gate_chunk"].shape)
        X = np.concatenate([X, np.log(v["gate_chunk"] + eps), np.log(gv + eps)], 1).astype(np.float32)
    return X


def load(vids, sdir, gdir):
    from ..io_utils import load_scores
    vs = attach_gates(load_scores_for(vids, sdir), gdir)
    for v in vs:
        v["logits"] = load_scores(sdir / f"{v['video_id']}.npz")["logits"]
    return vs


def run_variant(args):
    name, trv, tev, gt_tr, gt_te, names, base, grid, folds = args
    t0 = time.perf_counter()
    X = np.concatenate([features(v, name) for v in trv])
    Y = np.concatenate([window_labels(v["centers"], gt_tr[v["video_id"]], names) for v in trv])
    vid_of = np.concatenate([[i] * len(v["centers"]) for i, v in enumerate(trv)])
    best, hp = None, []
    for C in CS:
        oof = np.zeros(Y.shape, np.float32)
        for tr_i, te_i in folds:
            trm, tem = np.isin(vid_of, tr_i), np.isin(vid_of, te_i)
            oof[tem] = MultiLabelHead(C, None).fit(X[trm], Y[trm]).predict_proba(X[tem])
        fm = float(np.mean([average_precision_score(Y[:, c], oof[:, c]) for c in range(Y.shape[1]) if Y[:, c].any()]))
        hp.append({"C": C, "oof_frame_mAP": fm})
        if best is None or fm > best[0]:
            best = (fm, C, oof)
    fm, C, oof = best
    oof_v = with_probs(trv, oof)
    for w, v in zip(oof_v, trv):                     # keep the gates for the aggregation grid
        w["gate_chunk"], w["gate_video"] = v["gate_chunk"], v["gate_video"]
    cvr = cv_grid_search(oof_v, gt_tr, names, base, grid, TIOUS, k=5)
    agg, _ = grid_search(oof_v, gt_tr, names, base, grid, TIOUS)
    head = MultiLabelHead(C, None).fit(X, Y)
    te_v = with_probs(tev, head.predict_proba(np.concatenate([features(v, name) for v in tev])))
    for w, v in zip(te_v, tev):
        w["gate_chunk"], w["gate_video"] = v["gate_chunk"], v["gate_video"]
    dets = detections_from_scores(te_v, AggregationParams.from_dict(agg))
    m = detection_map(gt_te, dets, names, TIOUS)
    res = {"dim": int(X.shape[1]), "hp_search": hp, "C": C, "oof_frame_mAP": fm,
           "cv_average_mAP": cvr["oof"]["average_mAP"], "cv_mAP": cvr["oof"]["mAP"], "aggregation": agg,
           "test_frame_mAP": frame_ap(te_v, gt_te, names)["frame_mAP"], "test_mAP": m["mAP"],
           "test_average_mAP": m["average_mAP"], "test_per_class_AP": m["per_class_AP"],
           "s": round(time.perf_counter() - t0)}
    print(f"{name:16s} C={C}: OOF frame-mAP {fm:.3f}, CV mAP {res['cv_average_mAP']:.4f}, "
          f"test mAP {m['average_mAP']:.4f} {m['mAP']} ({res['s']}s)", flush=True)
    return name, res, dets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="track_b/configs/thumos14_videojev.yaml")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    names = ds.class_names
    base = cfg.get("aggregation", {})
    grid = dict(cfg["tuning"]["grid"])
    grid["gate"] = ["none", "chunk:soft0.25"]
    sdir = resolve_path(SCORES)
    gdir = next(p for p in sdir.glob("gate_*") if p.is_dir())
    tr_vids, te_vids = ds.split("train") + ds.split("dev"), ds.split("test")
    trv, tev = load(tr_vids, sdir, gdir), load(te_vids, sdir, gdir)
    gt_tr, gt_te = ds.ground_truth(tr_vids), ds.ground_truth(te_vids)
    print(f"loaded {len(trv)} train-pool and {len(tev)} test videos", flush=True)
    folds = list(GroupKFold(5).split(np.zeros(len(trv)), groups=np.arange(len(trv))))

    out = {"protocol": __doc__, "train_pool": len(trv), "test": len(tev), "grid_size": int(np.prod([len(v) for v in grid.values()])),
           "variants": {}}
    dets = {}
    with ProcessPoolExecutor(len(a.variants)) as ex:
        for name, res, d in ex.map(run_variant, [(n, trv, tev, gt_tr, gt_te, names, base, grid, folds) for n in a.variants]):
            out["variants"][name], dets[name] = res, d
    sel = max(out["variants"], key=lambda n: out["variants"][n]["cv_average_mAP"])
    out["selected_by_cv"] = sel
    # zero-shot reference: VideoJev + class gate with its frozen dev setting
    gp = AggregationParams.from_dict(read_json(resolve_path(GATE_FROZEN))["params"])
    dets["zero-shot gate"] = detections_from_scores(tev, gp)
    zs = detection_map(gt_te, dets["zero-shot gate"], names, TIOUS)
    out["zero_shot_gate_reference"] = {"test_mAP": zs["mAP"], "test_average_mAP": zs["average_mAP"]}
    out["bootstrap_selected_vs_zero_shot_gate"] = boot(te_vids, gt_te, dets, sel, "zero-shot gate", names)
    print(f"selected by CV: {sel}; zero-shot gate {zs['average_mAP']:.4f}; "
          f"bootstrap {out['bootstrap_selected_vs_zero_shot_gate']}", flush=True)
    write_json(TAB_DIR / "videojev_heads.json", out)


if __name__ == "__main__":
    main()
