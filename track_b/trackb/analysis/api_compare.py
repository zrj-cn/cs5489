"""TypeSafe Jev API vs local Visual Jev (and unadapted Qwen3-VL) on matched inputs.

    python -m trackb.analysis.api_compare

Recognition: every system scored the same dev and test segments with the same
contact sheets and question texts -> accuracy, paired McNemar tests, and
whether the systems make complementary errors (agreement, oracle-of-two,
probability-averaging ensemble).

Detection: same 4 s / 9-frame windows. The API was run on all 40 dev videos
and, within the $3 budget, on a predefined test subset (every 4th test
video, data/splits/api_test_subset.json). Aggregation for each system is
grid-searched on dev only and then applied to the test subset, so the two
systems are compared under the same protocol on the same videos.
"""
from __future__ import annotations

import argparse

import numpy as np

from ..aggregation import AggregationParams
from ..config import load_config, resolve_path
from ..data import build_dataset
from ..evaluation import detection_map
from ..io_utils import read_json, write_json
from ..tuning import cv_grid_search, detections_from_scores, grid_search
from . import style
from .detection_study import TIOUS, frame_ap, load_videos
from .final_report import rec_rows
from .recognition_ablation import mcnemar_exact, paired_bootstrap
from .style import INK2, SERIES, TAB_DIR, plt

SYSTEMS = {"Jev API (jev-1.13.0)": ("runs/exp/api/rec", "jev_api"),
           "Visual Jev 4B (local)": ("runs/exp/rec_main/vj", "visual_jev_local"),
           "Qwen3-VL-4B, no adapter": ("runs/exp/rec_main/qwen", "qwen3vl_base_local")}


def only_cache(run: str):
    d = resolve_path(run) / "scores"
    c = [p for p in d.iterdir() if p.is_dir()]
    assert len(c) == 1, c
    return c[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    ap.add_argument("--vj-det", default="runs/exp/det_dev/span4")
    ap.add_argument("--api-det", default="runs/exp/api/det")
    ap.add_argument("--n-boot", type=int, default=300)
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    names = ds.class_names
    style.setup()
    out: dict = {"recognition": {}, "detection": {}}

    # ------------------------- recognition ------------------------- #
    for split in ("dev", "test"):
        rows = {k: {r["sample_id"]: r for r in rec_rows(run, split, be)} for k, (run, be) in SYSTEMS.items()}
        rows = {k: v for k, v in rows.items() if v}
        ids = sorted(set.intersection(*(set(v) for v in rows.values())))
        if not ids:
            continue
        y = np.array([rows[next(iter(rows))][i]["label_index"] for i in ids])
        vids = np.array([rows[next(iter(rows))][i]["video_id"] for i in ids])
        P = {k: np.array([v[i]["p_yes"] for i in ids]) for k, v in rows.items()}
        C = {k: p.argmax(1) == y for k, p in P.items()}
        res = {"n": len(ids)}
        for k in P:
            res[k] = {"accuracy": float(C[k].mean())}
        api, vj = list(SYSTEMS)[:2]
        if api in P and vj in P:
            n01, n10, p = mcnemar_exact(C[vj], C[api])
            lo, hi = paired_bootstrap(C[api].astype(float) - C[vj].astype(float), vids)
            ens = (P[api] + P[vj]).argmax(1) == y
            res["api_vs_visual_jev"] = {
                "delta": float(C[api].mean() - C[vj].mean()), "delta_ci95_video_bootstrap": [lo, hi],
                "mcnemar_p": p, "only_visual_jev_right": n01, "only_api_right": n10,
                "prediction_agreement": float((P[api].argmax(1) == P[vj].argmax(1)).mean()),
                "oracle_of_two": float((C[api] | C[vj]).mean()), "average_ensemble": float(ens.mean()),
                # how peaked the answers are: P(yes) of the predicted class and of the runner-up
                "median_top1_p": {k: float(np.median(np.sort(P[k], 1)[:, -1])) for k in (api, vj)},
                "median_top2_p": {k: float(np.median(np.sort(P[k], 1)[:, -2])) for k in (api, vj)},
                "per_class_accuracy": {k: {n: float(C[k][y == c].mean()) for c, n in enumerate(names)
                                           if (y == c).any()} for k in (api, vj)}}
        out["recognition"][split] = res
        print(f"[recognition {split}] " + "  ".join(f"{k}: {res[k]['accuracy']:.3f}" for k in P)
              + (f"  | API-VJ {res['api_vs_visual_jev']['delta']:+.3f} p={res['api_vs_visual_jev']['mcnemar_p']:.3g}"
                 f" oracle {res['api_vs_visual_jev']['oracle_of_two']:.3f} "
                 f"ensemble {res['api_vs_visual_jev']['average_ensemble']:.3f}" if "api_vs_visual_jev" in res
                 else ""))
    led = read_json(resolve_path("runs/api_spend.json"))
    out["api_spend"] = led

    # -------------------------- detection -------------------------- #
    dev = ds.split("dev")
    sub = read_json(resolve_path("data/splits/api_test_subset.json"))["videos"]
    gdev, gsub = ds.ground_truth(dev), ds.ground_truth(sub)
    base, grid = cfg.get("aggregation", {}), cfg.get("tuning", {}).get("grid", {})
    det = {}
    for name, run in (("Jev API (jev-1.13.0)", a.api_det), ("Visual Jev 4B (local)", a.vj_det)):
        sdir = only_cache(run)
        have = {p.stem for p in sdir.glob("*.npz")}
        if not set(dev) <= have or not set(sub) <= have:
            print(f"  {name}: incomplete caches ({len(set(dev) & have)}/40 dev, {len(set(sub) & have)}/{len(sub)} test)")
            continue
        vdev, vsub = load_videos(sdir, dev, features=False), load_videos(sdir, sub, features=False)
        cvr = cv_grid_search(vdev, gdev, names, base, grid, TIOUS, k=5)
        best, _ = grid_search(vdev, gdev, names, base, grid, TIOUS)
        m = detection_map(gsub, detections_from_scores(vsub, AggregationParams.from_dict(best)), names, TIOUS)
        lat = np.concatenate([v["latency"] for v in vsub])
        det[name] = {"dev_frame_mAP": frame_ap(vdev, gdev, names)["frame_mAP"],
                     "dev_cv_average_mAP": cvr["oof"]["average_mAP"],
                     "test_subset_frame_mAP": frame_ap(vsub, gsub, names)["frame_mAP"],
                     "test_subset_mAP": m["mAP"], "test_subset_average_mAP": m["average_mAP"],
                     "aggregation_tuned_on_dev": best, "median_latency_s": float(np.median(lat)),
                     "test_subset_per_class_AP": m["per_class_AP"]}
        print(f"[detection] {name}: dev frame-mAP {det[name]['dev_frame_mAP']:.3f}, dev CV mAP "
              f"{det[name]['dev_cv_average_mAP']:.3f}, test-subset mAP {m['average_mAP']:.3f} {m['mAP']}")
    # paired video bootstrap of the mAP difference on the subset (mAP over 54 videos is noisy)
    if len(det) == 2:
        (n1, d1), (n2, d2) = det.items()
        dets = {}
        for name, run in (("Jev API (jev-1.13.0)", a.api_det), ("Visual Jev 4B (local)", a.vj_det)):
            vsub = load_videos(only_cache(run), sub, features=False)
            dets[name] = detections_from_scores(vsub, AggregationParams.from_dict(det[name]["aggregation_tuned_on_dev"]))
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(a.n_boot):
            pick = rng.choice(len(sub), len(sub), replace=True)
            # duplicate videos get distinct ids so that each copy counts
            g = {f"{sub[i]}#{j}": gsub[sub[i]] for j, i in enumerate(pick)}
            m = [detection_map(g, {f"{sub[i]}#{j}": dets[n][sub[i]] for j, i in enumerate(pick)}, names,
                               TIOUS)["average_mAP"] for n in (n1, n2)]
            diffs.append(m[0] - m[1])
        out["detection_subset_bootstrap"] = {"diff": f"{n1} minus {n2}", "n_boot": a.n_boot,
                                             "mean": float(np.mean(diffs)),
                                             "ci95": [float(np.percentile(diffs, 2.5)),
                                                      float(np.percentile(diffs, 97.5))],
                                             "frac_positive": float(np.mean(np.array(diffs) > 0))}
        print(f"[detection] paired video bootstrap, {n1} - {n2}: {out['detection_subset_bootstrap']}")
    out["detection"] = det
    out["detection_note"] = (f"test subset = {len(sub)} of 213 test videos (every 4th); aggregation grid-searched "
                             "on the 40 dev videos for each system")
    write_json(TAB_DIR / "api_compare.json", out)

    # figure: recognition accuracy (dev, test) and detection on the matched subset
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    ax = axs[0]
    splits = [s for s in ("dev", "test") if s in out["recognition"]]
    ks = [k for k in SYSTEMS if all(k in out["recognition"][s] for s in splits)]
    x = np.arange(len(splits))
    for j, k in enumerate(ks):
        vals = [out["recognition"][s][k]["accuracy"] for s in splits]
        ax.bar(x + (j - (len(ks) - 1) / 2) * 0.26, vals, 0.24, color=SERIES[j], label=k)
        for xi, v in zip(x, vals):
            ax.text(xi + (j - (len(ks) - 1) / 2) * 0.26, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{s} ({out['recognition'][s]['n']} segments)" for s in splits])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("zero-shot recognition accuracy")
    ax.set_title("Same contact sheets and questions", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axs[1]
    if det:
        ks2 = list(det)
        tl = [f"{t}" for t in TIOUS]
        for j, k in enumerate(ks2):
            ax.plot(TIOUS, [det[k]["test_subset_mAP"][t] for t in tl], "-o", ms=6, color=SERIES[j],
                    label=f"{k}: avg {det[k]['test_subset_average_mAP']:.3f}")
        ax.set_xlabel("tIoU threshold")
        ax.set_ylabel(f"mAP, {len(sub)}-video test subset")
        ax.set_title("Detection, aggregation tuned on dev for each", fontsize=10)
        ax.legend(fontsize=7.5)
    fig.suptitle("Hosted Jev API vs local Visual Jev", fontweight="bold", y=1.03)
    style.save(fig, "api_vs_local")


if __name__ == "__main__":
    main()
