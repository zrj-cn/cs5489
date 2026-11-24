"""Detection error analysis for Track A runs (proposal Section 4).

    python -m tracka.error_analysis --split dev  --settings af_dev af_dev_content af_dev_diff
    python -m tracka.error_analysis --split test --settings af_final af_final_diff --timelines 6

For every run (each seed of each setting) and its last-epoch predictions:

* False-positive breakdown (DETAD, Alwassel et al. 2018) at tIoU 0.5. Per
  class, the top-G scoring predictions (G = #ground-truth instances of that
  class) are each labelled:
    tp          tIoU >= 0.5 with an unmatched GT of the same class
    double      tIoU >= 0.5 with a same-class GT that is already matched
    localization  same class, 0.1 <= best tIoU < 0.5
    confusion   tIoU >= 0.1 only with GT of other classes (wrong label)
    background  tIoU < 0.1 with every GT (fires on background)
* Boundary error of true positives: predicted minus GT start / end (s), and
  mean absolute error. Negative start error = started too early.
* Recall at tIoU 0.5 / 0.7 with the top 1x predictions per video, by GT
  duration bin (short < 3 s, medium 3-6 s, long > 6 s), to see how short
  actions fare.
* Optional timelines: GT and top predictions of each setting for chosen videos.

Results are averaged over seeds; writes results/tracka/errors_<split>.json
(and timelines_<split>.png).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from .paths import RESULTS, RUNS, TRACKA_JSON

BINS = [("short<3s", 0, 3), ("3-6s", 3, 6), ("long>6s", 6, 1e9)]
CATS = ("tp", "double", "localization", "confusion", "background")


def tiou_matrix(p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """p (N,2), g (M,2) -> (N,M)."""
    if len(p) == 0 or len(g) == 0:
        return np.zeros((len(p), len(g)))
    inter = np.clip(np.minimum(p[:, None, 1], g[None, :, 1]) - np.maximum(p[:, None, 0], g[None, :, 0]), 0, None)
    union = (p[:, 1] - p[:, 0])[:, None] + (g[:, 1] - g[:, 0])[None] - inter
    return inter / np.maximum(union, 1e-8)


def load_gt(json_file: Path, split: str):
    db = json.loads(Path(json_file).read_text())["database"]
    gt, names = {}, {}
    for vid, r in db.items():
        if r["subset"].lower() != split:
            continue
        seen, rows = set(), []
        for a in r["annotations"]:
            k = (a["label_id"], round(a["segment"][0], 3), round(a["segment"][1], 3))
            if k in seen:
                continue
            seen.add(k)
            rows.append((a["segment"][0], a["segment"][1], a["label_id"]))
            names[a["label_id"]] = a["label"]
        gt[vid] = np.array(rows, dtype=np.float64).reshape(-1, 3)
    return gt, names


def load_preds(pkl: Path):
    with open(pkl, "rb") as f:
        r = pickle.load(f)
    vids = np.array(r["video-id"])
    P = np.stack([np.asarray(r["t-start"]), np.asarray(r["t-end"]), np.asarray(r["label"]),
                  np.asarray(r["score"])], 1).astype(np.float64) if len(vids) else np.zeros((0, 4))
    return vids, P


def fp_breakdown(gt, vids, P, thr=0.5):
    counts = {c: 0 for c in CATS}
    errs_s, errs_e = [], []
    classes = sorted({int(c) for g in gt.values() for c in g[:, 2]})
    for c in classes:
        G = sum(int((g[:, 2] == c).sum()) for g in gt.values())
        sel = np.where(P[:, 2] == c)[0]
        sel = sel[np.argsort(-P[sel, 3])][:G]
        matched = {v: np.zeros(int((gt[v][:, 2] == c).sum()), bool) for v in gt}
        for i in sel:
            v = vids[i]
            g = gt.get(v)
            if g is None or len(g) == 0:
                counts["background"] += 1
                continue
            t_all = tiou_matrix(P[i:i + 1, :2], g[:, :2])[0]
            same = g[:, 2] == c
            gs = g[same]
            ts = t_all[same]
            if ts.size and ts.max() >= thr:
                order = np.argsort(-ts)
                hit = next((j for j in order if ts[j] >= thr and not matched[v][j]), None)
                if hit is not None:
                    matched[v][hit] = True
                    counts["tp"] += 1
                    errs_s.append(P[i, 0] - gs[hit, 0])
                    errs_e.append(P[i, 1] - gs[hit, 1])
                else:
                    counts["double"] += 1
            elif ts.size and ts.max() >= 0.1:
                counts["localization"] += 1
            elif t_all.max() >= 0.1:
                counts["confusion"] += 1
            else:
                counts["background"] += 1
    n = max(sum(counts.values()), 1)
    es, ee = np.array(errs_s), np.array(errs_e)
    return {
        "fractions": {k: v / n for k, v in counts.items()}, "counts": counts,
        "start_err_mean": float(es.mean()) if es.size else None,
        "end_err_mean": float(ee.mean()) if ee.size else None,
        "start_mae": float(np.abs(es).mean()) if es.size else None,
        "end_mae": float(np.abs(ee).mean()) if ee.size else None,
        "start_err": es.tolist(), "end_err": ee.tolist(),
    }


def recall_by_duration(gt, vids, P, thrs=(0.5, 0.7)):
    out = {}
    for name, lo, hi in BINS:
        hits = {t: 0 for t in thrs}
        total = 0
        for v, g in gt.items():
            keep = ((g[:, 1] - g[:, 0]) >= lo) & ((g[:, 1] - g[:, 0]) < hi)
            if not keep.any():
                continue
            idx = np.where(vids == v)[0]
            idx = idx[np.argsort(-P[idx, 3])][:len(g)]  # top 1x for the whole video
            total += int(keep.sum())
            for t in thrs:
                for gi in np.where(keep)[0]:
                    m = (P[idx, 2] == g[gi, 2])
                    if m.any() and tiou_matrix(P[idx[m], :2], g[gi:gi + 1, :2]).max() >= t:
                        hits[t] += 1
        out[name] = {"n_gt": total, **{f"recall@{t}": hits[t] / max(total, 1) for t in thrs}}
    return out


def run_files(setting_dir: Path, split: str):
    out = []
    for sd in sorted(setting_dir.glob("seed*")):
        f = sorted(sd.glob(f"preds_{split}_ep*.pkl"))
        if f:
            out.append(f[-1])
    return out


def analyse(settings, split="dev", runs=RUNS, json_file=TRACKA_JSON, out=RESULTS, timelines=0):
    gt, names = load_gt(json_file, split)
    report = {"split": split, "bins": [b[0] for b in BINS], "settings": {}}
    preds_first = {}
    for s in settings:
        files = run_files(Path(runs) / s, split)
        if not files:
            print(f"skip {s}: no {split} predictions")
            continue
        per = []
        for f in files:
            vids, P = load_preds(f)
            per.append({"fp": fp_breakdown(gt, vids, P), "dur": recall_by_duration(gt, vids, P)})
        preds_first[s] = load_preds(files[0])
        agg = {
            "n_seeds": len(per),
            "fractions": {k: float(np.mean([p["fp"]["fractions"][k] for p in per])) for k in CATS},
            **{k: float(np.mean([p["fp"][k] for p in per])) for k in
               ("start_err_mean", "end_err_mean", "start_mae", "end_mae")},
            "duration_recall": {b: {k: float(np.mean([p["dur"][b][k] for p in per]))
                                    for k in per[0]["dur"][b]} for b in report["bins"]},
            "boundary_err_hist": {
                "start": np.histogram(np.concatenate([p["fp"]["start_err"] for p in per]),
                                      bins=np.linspace(-3, 3, 25))[0].tolist(),
                "end": np.histogram(np.concatenate([p["fp"]["end_err"] for p in per]),
                                    bins=np.linspace(-3, 3, 25))[0].tolist(),
                "edges": np.linspace(-3, 3, 25).tolist()},
        }
        report["settings"][s] = agg
        fr = agg["fractions"]
        print(f"{s:26s} tp {fr['tp']:.3f} dbl {fr['double']:.3f} loc {fr['localization']:.3f} "
              f"conf {fr['confusion']:.3f} bg {fr['background']:.3f} | start MAE {agg['start_mae']:.3f}s "
              f"end MAE {agg['end_mae']:.3f}s | R@0.5 " + " ".join(
                  f"{b}:{agg['duration_recall'][b]['recall@0.5']:.3f}" for b in report["bins"]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"errors_{split}.json").write_text(json.dumps(report, indent=1))
    if timelines and preds_first:
        plot_timelines(gt, names, preds_first, out / f"timelines_{split}.png", timelines)
    return report


def plot_timelines(gt, names, preds, path, n_videos, score_thr=0.2, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.RandomState(seed)
    cand = [v for v, g in gt.items() if len(g) >= 2]
    vids = sorted(rng.choice(cand, size=min(n_videos, len(cand)), replace=False))
    cmap = plt.get_cmap("tab20")
    rows = 1 + len(preds)
    fig, axes = plt.subplots(len(vids), 1, figsize=(14, 0.55 * rows * len(vids) + 1), squeeze=False)
    for ax, v in zip(axes[:, 0], vids):
        g = gt[v]
        for s, e, c in g:
            ax.barh(rows - 1, e - s, left=s, color=cmap(int(c) % 20), height=0.8)
        ylabels = ["GT"]
        for k, (name, (pv, P)) in enumerate(preds.items()):
            idx = np.where((pv == v) & (P[:, 3] >= score_thr))[0]
            idx = idx[np.argsort(-P[idx, 3])][:3 * len(g) + 5]
            y = rows - 2 - k
            for i in idx:
                ax.barh(y, P[i, 1] - P[i, 0], left=P[i, 0], color=cmap(int(P[i, 2]) % 20),
                        height=0.8, alpha=float(np.clip(P[i, 3], 0.25, 1.0)))
            ylabels.append(name)
        ax.set_yticks(range(rows)[::-1])
        ax.set_yticklabels(ylabels, fontsize=7)
        lab = ", ".join(sorted({names[int(c)] for c in g[:, 2]}))
        ax.set_title(f"{v}  ({lab})  predictions with score >= {score_thr}, opacity = score", fontsize=8)
        ax.set_xlim(0, max(g[:, 1].max() * 1.15, 10))
    axes[-1, 0].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--json", type=Path, default=TRACKA_JSON)
    ap.add_argument("--out", type=Path, default=RESULTS)
    ap.add_argument("--timelines", type=int, default=0, help="number of videos to plot")
    a = ap.parse_args(argv)
    analyse(a.settings, a.split, a.runs, a.json, a.out, a.timelines)


if __name__ == "__main__":
    main()
