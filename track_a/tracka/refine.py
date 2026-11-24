"""Training-free boundary refinement with feature differences (Track A follow-up).

    python -m tracka.refine tune  --settings af_dev af_dev_diff        # grid on dev predictions
    python -m tracka.refine apply --settings af_final af_final_diff    # chosen config on test

Detections keep their label and score. Each start (end) is moved towards the
strongest peak of a windowed change score within +-radius seconds:

    c_w(t) = || mean(x[t : t+w]) - mean(x[t-w : t]) ||_2 / median_t(c_w)
    peak   = argmax over |time(t) - s| <= radius of c_w(t)
    s'     = s + alpha * (time(peak) - s)       only if c_w(peak) >= thr

time(t) is the boundary between steps t-1 and t, i.e. (4t + 8 - 2)/fps.
The difference signal is thus used only to localise, never to classify.
Hyper-parameters are chosen by mean dev avg-mAP over seeds of the dev runs
(`tune`, which writes results/tracka/refine/refine_dev.json with the best
config); `apply` evaluates exactly that config once on the final test runs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np

from .paths import FEATS, RESULTS, RUNS, TRACKA_JSON, use_repo

FEAT_STRIDE, NUM_FRAMES = 4, 16
OUT = RESULTS / "refine"
GRID = {"w": [1, 2, 4], "radius": [0.25, 0.5, 1.0], "alpha": [0.25, 0.5, 1.0], "thr": [0.0, 1.5]}


def windowed_change(x: np.ndarray, w: int) -> np.ndarray:
    """c[t] for t in [0, T): difference of the means of w steps after and before t."""
    T = len(x)
    cs = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    c = np.zeros(T)
    t = np.arange(w, T - w + 1)
    if len(t):
        after = (cs[t + w] - cs[t]) / w
        before = (cs[t] - cs[t - w]) / w
        c[t] = np.linalg.norm(after - before, axis=1)
    med = np.median(c[t]) if len(t) else 1.0
    return c / max(med, 1e-8)


def snap(times: np.ndarray, score: np.ndarray, tq: np.ndarray, radius: float, alpha: float,
         thr: float) -> np.ndarray:
    out = tq.copy()
    lo = np.searchsorted(times, tq - radius, "left")
    hi = np.searchsorted(times, tq + radius, "right")
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b <= a:
            continue
        j = a + int(np.argmax(score[a:b]))
        if score[j] >= thr:
            out[i] = tq[i] + alpha * (times[j] - tq[i])
    return out


class Refiner:
    def __init__(self, json_file=TRACKA_JSON, feats=FEATS):
        self.db = json.loads(Path(json_file).read_text())["database"]
        self.feats = Path(feats)
        self.cache = {}

    def signal(self, vid: str, w: int):
        key = (vid, w)
        if key not in self.cache:
            x = np.load(self.feats / f"{vid}.npy").astype(np.float64)
            fps = self.db[vid]["fps"]
            times = (np.arange(len(x)) * FEAT_STRIDE + NUM_FRAMES / 2 - FEAT_STRIDE / 2) / fps
            self.cache[key] = (times, windowed_change(x, w))
        return self.cache[key]

    def refine(self, preds: dict, w, radius, alpha, thr) -> dict:
        vids = np.asarray(preds["video-id"])
        s = np.asarray(preds["t-start"], dtype=np.float64).copy()
        e = np.asarray(preds["t-end"], dtype=np.float64).copy()
        for v in np.unique(vids):
            idx = np.where(vids == v)[0]
            times, c = self.signal(v, w)
            s[idx] = snap(times, c, s[idx], radius, alpha, thr)
            e[idx] = snap(times, c, e[idx], radius, alpha, thr)
        bad = e <= s + 1e-3  # never invert a segment: keep the original then
        s[bad] = np.asarray(preds["t-start"])[bad]
        e[bad] = np.asarray(preds["t-end"])[bad]
        return {**preds, "t-start": s, "t-end": e}


def evaluator(split: str, json_file=TRACKA_JSON):
    use_repo("actionformer")
    from libs.utils import ANETdetection
    return ANETdetection(str(json_file), split, tiou_thresholds=np.linspace(0.3, 0.7, 5))


def score(det, preds) -> tuple[float, list]:
    import joblib
    import pandas as pd
    df = pd.DataFrame({k: np.asarray(v) for k, v in preds.items()})
    with joblib.parallel_backend("threading"):
        mAP, avg, _ = det.evaluate(df, verbose=False)
    return float(avg), [float(m) for m in mAP]


def last_preds(setting: str, split: str, runs=RUNS):
    out = []
    for sd in sorted((Path(runs) / setting).glob("seed*")):
        f = sorted(sd.glob(f"preds_{split}_ep*.pkl"))
        if f:
            with open(f[-1], "rb") as fh:
                out.append((sd.name, f[-1].name, pickle.load(fh)))
    return out


def tune(settings, runs=RUNS):
    det, R = evaluator("dev"), Refiner()
    keys = list(GRID)
    report = {"grid": GRID, "settings": {}}
    for st in settings:
        preds = last_preds(st, "dev", runs)
        base = [score(det, p)[0] for _, _, p in preds]
        rows = []
        for vals in itertools.product(*GRID.values()):
            cfg = dict(zip(keys, vals))
            avgs = [score(det, R.refine(p, **cfg))[0] for _, _, p in preds]
            rows.append({**cfg, "avg_mAP": float(np.mean(avgs)), "per_seed": avgs})
        rows.sort(key=lambda r: -r["avg_mAP"])
        report["settings"][st] = {"baseline": float(np.mean(base)), "baseline_per_seed": base,
                                  "best": rows[0], "top5": rows[:5], "all": rows}
        print(f"{st:24s} dev avg mAP {100 * np.mean(base):.2f} -> best refine "
              f"{100 * rows[0]['avg_mAP']:.2f}  {{{', '.join(f'{k}={rows[0][k]}' for k in keys)}}}")
    # one config shared by all settings: best mean gain over the tuned settings
    gains = {}
    for vals in itertools.product(*GRID.values()):
        cfg = dict(zip(keys, vals))
        g = []
        for st, r in report["settings"].items():
            row = next(x for x in r["all"] if all(x[k] == cfg[k] for k in keys))
            g.append(row["avg_mAP"] - r["baseline"])
        gains[vals] = float(np.mean(g))
    best = max(gains, key=gains.get)
    report["chosen"] = {**dict(zip(keys, best)), "mean_dev_gain": gains[best]}
    print(f"chosen (mean dev gain {100 * gains[best]:+.2f}): {report['chosen']}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refine_dev.json").write_text(json.dumps(report, indent=1))
    return report


def apply(settings, split="test", runs=RUNS):
    chosen = json.loads((OUT / "refine_dev.json").read_text())["chosen"]
    cfg = {k: chosen[k] for k in GRID}
    det, R = evaluator(split), Refiner()
    report = {"config": cfg, "split": split, "settings": {}}
    for st in settings:
        res = []
        for seed, fname, p in last_preds(st, split, runs):
            b, bm = score(det, p)
            r, rm = score(det, R.refine(p, **cfg))
            res.append({"seed": seed, "file": fname, "base": b, "refined": r, "base_mAP": bm, "refined_mAP": rm})
        b = np.array([x["base"] for x in res]) * 100
        r = np.array([x["refined"] for x in res]) * 100
        report["settings"][st] = {"runs": res, "base_mean": b.mean(), "refined_mean": r.mean(),
                                  "gain_mean": (r - b).mean(), "gain_std": (r - b).std(ddof=1) if len(r) > 1 else 0.0}
        print(f"{st:24s} {split} avg mAP {b.mean():.2f} -> {r.mean():.2f} (gain {(r - b).mean():+.2f})")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"refine_{split}.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["tune", "apply"])
    ap.add_argument("--settings", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args(argv)
    if a.mode == "tune":
        tune(a.settings)
    else:
        if a.split == "dev":
            raise SystemExit("apply is for the held-out split; tune already reports dev")
        apply(a.settings, a.split)


if __name__ == "__main__":
    main()
