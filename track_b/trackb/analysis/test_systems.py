"""Zero-shot detection systems on the full test set under one protocol.

    python -m trackb.analysis.test_systems

Aggregation is grid-searched on the 40 dev videos (the only videos every
local system was scored on besides test) and applied unchanged to all 213
test videos. A paired video bootstrap gives the uncertainty of the
Visual Jev vs unadapted Qwen3-VL difference.
"""
from __future__ import annotations

import argparse

import numpy as np

from ..aggregation import AggregationParams
from ..config import load_config
from ..data import build_dataset
from ..evaluation import detection_map
from ..io_utils import write_json
from ..tuning import detections_from_scores, grid_search
from .api_compare import only_cache
from .detection_study import TIOUS, frame_ap, load_videos
from .style import TAB_DIR

SYSTEMS = {"Visual Jev 4B (adapter)": "runs/exp/det_dev/span4", "Qwen3-VL-4B (no adapter)": "runs/exp/det_dev/qwen_best"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    names = ds.class_names
    base, grid = cfg.get("aggregation", {}), cfg.get("tuning", {}).get("grid", {})
    dev, test = ds.split("dev"), ds.split("test")
    gdev, gte = ds.ground_truth(dev), ds.ground_truth(test)
    out, dets = {}, {}
    for name, run in SYSTEMS.items():
        sd = only_cache(run)
        vd, vt = load_videos(sd, dev, features=False), load_videos(sd, test, features=False)
        best, _ = grid_search(vd, gdev, names, base, grid, TIOUS)
        dets[name] = detections_from_scores(vt, AggregationParams.from_dict(best))
        m = detection_map(gte, dets[name], names, TIOUS)
        fa = frame_ap(vt, gte, names)
        out[name] = {"aggregation_tuned_on_dev": best, "test_mAP": m["mAP"], "test_average_mAP": m["average_mAP"],
                     "test_frame_mAP": fa["frame_mAP"], "test_bg_false_yes_rate": fa["bg_false_yes_rate"],
                     "test_per_class_AP": m["per_class_AP"]}
        print(f"{name}: test mAP {m['average_mAP']:.4f} {m['mAP']}  frame-mAP {fa['frame_mAP']:.3f}  "
              f"bg-yes {fa['bg_false_yes_rate']:.3f}", flush=True)
    (n1, n2) = list(SYSTEMS)
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(a.n_boot):
        pick = rng.choice(len(test), len(test), replace=True)
        g = {f"{test[i]}#{j}": gte[test[i]] for j, i in enumerate(pick)}
        mm = [detection_map(g, {f"{test[i]}#{j}": dets[n].get(test[i], []) for j, i in enumerate(pick)}, names,
                            TIOUS)["average_mAP"] for n in (n1, n2)]
        diffs.append(mm[0] - mm[1])
    out["bootstrap"] = {"diff": f"{n1} minus {n2}", "n_boot": a.n_boot, "mean": float(np.mean(diffs)),
                        "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
    print(out["bootstrap"])
    write_json(TAB_DIR / "test_systems.json", out)


if __name__ == "__main__":
    main()
