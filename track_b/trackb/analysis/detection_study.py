"""Detection experiments on cached window scores (no GPU needed).

  ablation   compare window designs scored on the same videos (dev):
             per-window AP, cross-validated detection mAP, boundary profiles
  probe      learned window heads on frozen features: train on the train pool,
             choose hyper-parameters by video-grouped CV, tune aggregation on
             out-of-fold probabilities, evaluate once on test
  final      zero-shot and probe detection on test with settings fixed on the
             train pool, plus timelines and error analysis

    python -m trackb.analysis.detection_study ablation --root runs/exp/det_dev --split dev
    python -m trackb.analysis.detection_study probe --scores-dir <cache dir> ...

All aggregation settings are selected with `tuning.cv_grid_search` /
`tuning.grid_search`; test videos are never used for any choice.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..aggregation import AggregationParams
from ..config import load_config, resolve_path
from ..data import build_dataset
from ..evaluation import detection_map
from ..io_utils import read_json, write_json
from ..tuning import cv_grid_search, detections_from_scores, grid_search
from . import style
from .features import detection_features, load_detection_video, window_labels
from .style import INK2, MUTED, RESULTS, SERIES, TAB_DIR, plt

DET_DIR = RESULTS / "detections"

warnings.filterwarnings("ignore", category=ConvergenceWarning)
TIOUS = [0.3, 0.4, 0.5, 0.6, 0.7]


def find_scores_dir(run_dir: Path) -> Path:
    cands = [d for d in (run_dir / "scores").iterdir() if d.is_dir()]
    if len(cands) != 1:
        raise RuntimeError(f"expected one score cache under {run_dir}/scores, found {cands}")
    return cands[0]


def load_videos(scores_dir: Path, vids: list[str], features: bool = True) -> list[dict]:
    if features:
        return [load_detection_video(scores_dir, v) for v in vids]
    from ..pipeline import load_video_scores
    return [load_video_scores(scores_dir / f"{v}.npz") for v in vids]


def frame_ap(videos: list[dict], gt: dict, class_names: list[str], key: str = "probs") -> dict:
    """Per-window AP: is class c active at the window centre? (no aggregation)."""
    P = np.concatenate([v[key] for v in videos])
    Y = np.concatenate([window_labels(v["centers"], gt[v["video_id"]], class_names) for v in videos])
    aps = {c: float(average_precision_score(Y[:, i], P[:, i])) for i, c in enumerate(class_names)
           if Y[:, i].any()}
    bg = Y.sum(1) == 0
    return {"frame_mAP": float(np.mean(list(aps.values()))), "per_class": aps,
            "n_windows": int(len(Y)), "background_frac": float(bg.mean()),
            # background windows on which some class is still answered "yes"
            "bg_false_yes_rate": float((P[bg].max(1) >= 0.5).mean()) if bg.any() else float("nan")}


def boundary_profile(videos: list[dict], gt: dict, class_names: list[str], key: str = "probs",
                     max_off: float = 10.0) -> dict:
    """Mean score of the true class at window centres placed at start+tau / end+tau."""
    offs = np.arange(-max_off, max_off + 0.01, 1.0)
    acc = {"start": [[] for _ in offs], "end": [[] for _ in offs]}
    idx = {c: i for i, c in enumerate(class_names)}
    for v in videos:
        c = v["centers"]
        for a in gt[v["video_id"]]:
            s, e = a["segment"]
            if e - s < 2.0:
                continue                      # profiles of instances long enough to have an inside
            col = v[key][:, idx[a["label"]]]
            for which, t0 in (("start", s), ("end", e)):
                for j, o in enumerate(offs):
                    k = np.argmin(np.abs(c - (t0 + o)))
                    if abs(c[k] - (t0 + o)) <= 0.51:
                        acc[which][j].append(col[k])
    return {"offsets": offs.tolist(), **{w: [float(np.mean(x)) if x else float("nan") for x in acc[w]]
                                         for w in acc}}


def tune_cfg(cfg: dict) -> tuple[dict, dict]:
    return cfg.get("aggregation", {}), cfg.get("tuning", {}).get("grid", {})


# --------------------------------------------------------------------------- #
def cmd_ablation(a) -> None:
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    vids = ds.split(a.split)
    gt = ds.ground_truth(vids)
    base, grid = tune_cfg(cfg)
    root = resolve_path(a.root)
    style.setup()
    table = {}
    profiles = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "scores").is_dir()):
        try:
            sdir = find_scores_dir(d)
        except RuntimeError as e:
            print(f"  skip {d.name}: {e}")
            continue
        if not all((sdir / f"{v}.npz").exists() for v in vids):
            print(f"  skip {d.name}: not all {len(vids)} videos scored")
            continue
        t0 = time.perf_counter()
        videos = load_videos(sdir, vids, features=False)
        fa = frame_ap(videos, gt, ds.class_names)
        cvr = cv_grid_search(videos, gt, ds.class_names, base, grid, TIOUS, k=a.folds)
        best, tab = grid_search(videos, gt, ds.class_names, base, grid, TIOUS)
        lat = np.concatenate([v["latency"] for v in videos])
        table[d.name] = {"frame_mAP": fa["frame_mAP"], "bg_false_yes_rate": fa["bg_false_yes_rate"],
                         "cv_oof_average_mAP": cvr["oof"]["average_mAP"], "cv_oof_mAP": cvr["oof"]["mAP"],
                         "cv_fold_mean": cvr["fold_mean"], "cv_fold_std": cvr["fold_std"],
                         "tuned_in_sample_average_mAP": tab[0]["average_mAP"], "tuned_params": tab[0]["params"],
                         "median_latency_s": float(np.median(lat)), "n_windows": fa["n_windows"],
                         "frame_ap_per_class": fa["per_class"]}
        profiles[d.name] = boundary_profile(videos, gt, ds.class_names)
        print(f"  {d.name:16s} frame-mAP {fa['frame_mAP']:.3f}  CV mAP {cvr['oof']['average_mAP']:.4f} "
              f"(folds {cvr['fold_mean']:.3f}+-{cvr['fold_std']:.3f})  in-sample {tab[0]['average_mAP']:.4f}  "
              f"bg-yes {fa['bg_false_yes_rate']:.3f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    write_json(TAB_DIR / f"detection_ablation_{a.split}.json", {"table": table, "profiles": profiles})
    lines = ["| Window design | per-window mAP | CV detection mAP (avg 0.3:0.7) | mAP@0.3 | mAP@0.5 | mAP@0.7 | "
             "background windows with a 'yes' | s / window |", "|---|---|---|---|---|---|---|---|"]
    for k, t in table.items():
        m = t["cv_oof_mAP"]
        lines.append(f"| {LAB.get(k, k)} | {t['frame_mAP']:.3f} | {t['cv_oof_average_mAP']:.3f} "
                     f"(folds {t['cv_fold_mean']:.3f} ± {t['cv_fold_std']:.3f}) | {m['0.3']:.3f} | {m['0.5']:.3f} | "
                     f"{m['0.7']:.3f} | {t['bg_false_yes_rate']:.2f} | {t['median_latency_s']:.2f} |")
    (TAB_DIR / f"detection_ablation_{a.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # boundary profiles
    keys = [k for k in ORDER if k in profiles] + [k for k in profiles if k not in ORDER]
    # the profile figure is about window span only; the other designs are in the table / bar chart
    pkeys = [k for k in ("single", "span2", "span4", "span8") if k in profiles]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for j, k in enumerate(pkeys):
        pr = profiles[k]
        for ax, w in zip(axs, ("start", "end")):
            ax.plot(pr["offsets"], pr[w], "-", color=SERIES[j % len(SERIES)], label=LAB.get(k, k))
    for ax, w in zip(axs, ("start", "end")):
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_xlabel(f"window centre minus ground-truth {w} (s)")
        bg_x, in_x = (0.03, 0.97) if w == "start" else (0.97, 0.03)
        ax.text(bg_x, 0.97, "background", transform=ax.transAxes, ha="left" if w == "start" else "right",
                va="top", fontsize=8, color=INK2)
        ax.text(in_x, 0.97, "inside action", transform=ax.transAxes, ha="right" if w == "start" else "left",
                va="top", fontsize=8, color=INK2)
    axs[0].set_ylabel("mean P(yes) of the true class")
    axs[0].set_title("Around action starts")
    axs[1].set_title("Around action ends")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Longer windows answer 'yes' before the action starts and after it ends", fontweight="bold",
                 y=1.02)
    style.save(fig, f"detection_boundary_profile_{a.split}")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(keys))
    ax.bar(x - 0.2, [table[k]["frame_mAP"] for k in keys], 0.38, color=SERIES[0], label="per-window AP (no aggregation)")
    ax.bar(x + 0.2, [table[k]["cv_oof_average_mAP"] for k in keys], 0.38, color=SERIES[1],
           label="detection mAP, 5-fold CV (avg tIoU 0.3:0.7)")
    for i, k in enumerate(keys):
        ax.text(i - 0.2, table[k]["frame_mAP"] + 0.01, f"{table[k]['frame_mAP']:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.2, table[k]["cv_oof_average_mAP"] + 0.01, f"{table[k]['cv_oof_average_mAP']:.2f}",
                ha="center", fontsize=8)
    ax.set_xticks(x, [LAB.get(k, k) for k in keys], rotation=20, ha="right")
    ax.set_ylabel("dev (40 videos)")
    ax.set_title("Zero-shot detection vs window design", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
    ax.set_ylim(0, max(table[k]["frame_mAP"] for k in keys) * 1.12)
    style.save(fig, f"detection_ablation_{a.split}")


LAB = {"single": "single frame (no context)", "span2": "9 frames / 2 s", "span4": "9 frames / 4 s",
       "span8": "9 frames / 8 s", "span16": "9 frames / 16 s", "span8_windowq": "8 s, whole-window question",
       "span4_shuffled": "4 s, context shuffled", "qwen_span4": "Qwen3-VL no adapter, 4 s",
       "qwen_best": "4 s, Qwen3-VL without adapter", "best_shuffled": "4 s, context frames shuffled",
       "api_span4": "4 s, Jev API"}
ORDER = ["single", "span2", "span4", "span8", "span16", "span8_windowq", "best_shuffled", "qwen_best", "api_span4"]


# --------------------------------------------------------------------------- #
# learned window heads
# --------------------------------------------------------------------------- #
PROBE_FEATURES = ["pyes", "pyes+ctx", "vis_center", "vis_center+ctx", "lm_last", "lm_last+ctx", "lm_img+ctx"]


def stack(videos, gt, names, feat):
    X = np.concatenate([detection_features(v, feat) for v in videos])
    Y = np.concatenate([window_labels(v["centers"], gt[v["video_id"]], names) for v in videos])
    g = np.concatenate([[i] * len(v["centers"]) for i, v in enumerate(videos)])
    return X, Y, g


def make_head(dim: int, C: float, pca: int | None):
    steps = [("scale", StandardScaler())]
    if pca and pca < dim:
        steps.append(("pca", PCA(pca, svd_solver="randomized", random_state=0)))
    steps.append(("clf", LogisticRegression(C=C, max_iter=1000)))
    return Pipeline(steps)


class MultiLabelHead:
    """One logistic regression per class on a shared standardise(+PCA) transform."""

    def __init__(self, C: float, pca: int | None):
        self.C, self.pca = C, pca

    def fit(self, X, Y):
        steps = [StandardScaler()]
        if self.pca and self.pca < X.shape[1]:
            steps.append(PCA(self.pca, svd_solver="randomized", random_state=0))
        Z = X
        for s in steps:
            Z = s.fit_transform(Z)
        self.steps = steps
        self.models = []
        for c in range(Y.shape[1]):
            m = LogisticRegression(C=self.C, max_iter=1000, class_weight=None)
            m.fit(Z, Y[:, c]) if Y[:, c].any() else None
            self.models.append(m if Y[:, c].any() else None)
        return self

    def predict_proba(self, X):
        Z = X
        for s in self.steps:
            Z = s.transform(Z)
        return np.stack([m.predict_proba(Z)[:, 1] if m is not None else np.zeros(len(Z))
                         for m in self.models], 1)


def with_probs(videos, P):
    out, i = [], 0
    for v in videos:
        n = len(v["centers"])
        w = dict(v)
        w["probs"] = P[i:i + n]
        w["bg_probs"] = None
        out.append(w)
        i += n
    return out


def cmd_probe(a) -> None:
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    names = ds.class_names
    base, grid = tune_cfg(cfg)
    style.setup()
    tr_vids = sum((ds.split(s) for s in a.train_splits), [])
    te_vids = ds.split(a.test_split)
    sdirs = [resolve_path(s) for s in a.scores_dirs]

    def load(vs):
        out = []
        for v in vs:
            d = next((s for s in sdirs if (s / f"{v}.npz").exists()), None)
            if d is None:
                raise FileNotFoundError(f"{v} not scored in any of {sdirs}")
            out.append(load_detection_video(d, v))
        return out

    t0 = time.perf_counter()
    trv, tev = load(tr_vids), load(te_vids)
    gt_tr, gt_te = ds.ground_truth(tr_vids), ds.ground_truth(te_vids)
    print(f"loaded {len(trv)} train-pool and {len(tev)} test videos ({time.perf_counter() - t0:.0f}s)")

    res = {"train_splits": a.train_splits, "test_split": a.test_split, "folds": a.folds, "features": {}}
    out_json = TAB_DIR / (f"probe_detection_{a.tag}.part-{a.part}.json" if a.part else f"probe_detection_{a.tag}.json")
    folds = list(GroupKFold(a.folds).split(np.zeros(len(trv)), groups=np.arange(len(trv))))
    if not a.skip_zero_shot:
        zero_shot_reference(a, res, trv, tev, gt_tr, gt_te, names, base, grid)
    run_heads(a, res, trv, tev, gt_tr, gt_te, names, base, grid, folds, out_json)
    if not a.part:
        write_table(res, a.tag)


def zero_shot_reference(a, res, trv, tev, gt_tr, gt_te, names, base, grid) -> None:
    """Zero-shot P(yes) with aggregation tuned on the train pool, same protocol as the heads."""
    zs_tr = frame_ap(trv, gt_tr, names)
    cv_zs = cv_grid_search(trv, gt_tr, names, base, grid, TIOUS, k=a.folds)
    best_zs, _ = grid_search(trv, gt_tr, names, base, grid, TIOUS)
    dets_zs = detections_from_scores(tev, AggregationParams.from_dict(best_zs))
    te_zs = detection_map(gt_te, dets_zs, names, TIOUS)
    DET_DIR.mkdir(parents=True, exist_ok=True)
    write_json(DET_DIR / f"zeroshot_{a.test_split}_{a.tag}.json",
               {"aggregation": best_zs, "selected_on": a.train_splits, "results": dets_zs})
    res["zero_shot"] = {"train_frame_mAP": zs_tr["frame_mAP"], "cv_average_mAP": cv_zs["oof"]["average_mAP"],
                        "test_frame_mAP": frame_ap(tev, gt_te, names)["frame_mAP"],
                        "test_mAP": te_zs["mAP"], "test_average_mAP": te_zs["average_mAP"],
                        "aggregation": best_zs, "test_per_class_AP": te_zs["per_class_AP"]}
    print(f"zero-shot: CV mAP {cv_zs['oof']['average_mAP']:.4f}, test mAP {te_zs['average_mAP']:.4f} "
          f"{te_zs['mAP']}", flush=True)


def run_heads(a, res, trv, tev, gt_tr, gt_te, names, base, grid, folds, out_json) -> None:
    DET_DIR.mkdir(parents=True, exist_ok=True)
    for feat in a.features:
        t0 = time.perf_counter()
        X, Y, g = stack(trv, gt_tr, names, feat)
        vid_of = g
        best = None
        hp_rows = []
        for C in a.C:
            for pca in (a.pca if X.shape[1] > 256 else [None]):
                oof = np.zeros(Y.shape, np.float32)
                for tr_i, te_i in folds:
                    trm, tem = np.isin(vid_of, tr_i), np.isin(vid_of, te_i)
                    h = MultiLabelHead(C, pca).fit(X[trm], Y[trm])
                    oof[tem] = h.predict_proba(X[tem])
                aps = [average_precision_score(Y[:, c], oof[:, c]) for c in range(Y.shape[1]) if Y[:, c].any()]
                fm = float(np.mean(aps))
                hp_rows.append({"C": C, "pca": pca, "oof_frame_mAP": fm})
                if best is None or fm > best[0]:
                    best = (fm, C, pca, oof)
        fm, C, pca, oof = best
        # aggregation tuned on out-of-fold train-pool probabilities (honest for the probe)
        oof_v = with_probs(trv, oof)
        cvr = cv_grid_search(oof_v, gt_tr, names, base, grid, TIOUS, k=a.folds)
        agg, _ = grid_search(oof_v, gt_tr, names, base, grid, TIOUS)
        head = MultiLabelHead(C, pca).fit(X, Y)
        Xte = np.concatenate([detection_features(v, feat) for v in tev])
        Pte = head.predict_proba(Xte)
        te_v = with_probs(tev, Pte)
        dets = detections_from_scores(te_v, AggregationParams.from_dict(agg))
        m = detection_map(gt_te, dets, names, TIOUS)
        res["features"][feat] = {"dim": int(X.shape[1]), "hp_search": hp_rows, "C": C, "pca": pca,
                                 "oof_frame_mAP": fm, "cv_average_mAP": cvr["oof"]["average_mAP"],
                                 "aggregation": agg, "test_frame_mAP": frame_ap(te_v, gt_te, names)["frame_mAP"],
                                 "test_mAP": m["mAP"], "test_average_mAP": m["average_mAP"],
                                 "test_per_class_AP": m["per_class_AP"], "s": round(time.perf_counter() - t0)}
        np.savez_compressed(DET_DIR / f"probe_{feat}_{a.test_split}_probs_{a.tag}.npz",
                            **{v["video_id"]: p["probs"] for v, p in zip(tev, te_v)})
        write_json(DET_DIR / f"probe_{feat}_{a.test_split}_{a.tag}.json",
                   {"aggregation": agg, "C": C, "pca": pca, "results": dets})
        print(f"  {feat:15s} C={C} pca={pca}: OOF frame-mAP {fm:.3f}, CV mAP {cvr['oof']['average_mAP']:.4f}, "
              f"test mAP {m['average_mAP']:.4f} {m['mAP']}  ({time.perf_counter() - t0:.0f}s)", flush=True)
        write_json(out_json, res)


def cmd_merge(a) -> None:
    """Combine `probe --part` outputs into probe_detection_<tag>.json and the table."""
    res = None
    for p in sorted(TAB_DIR.glob(f"probe_detection_{a.tag}.part-*.json")):
        r = read_json(p)
        if res is None:
            res = {k: v for k, v in r.items() if k != "features"}
            res["features"] = {}
        if "zero_shot" in r:
            res["zero_shot"] = r["zero_shot"]
        res["features"].update(r["features"])
    order = [f for f in PROBE_FEATURES if f in res["features"]] + [f for f in res["features"] if f not in PROBE_FEATURES]
    res["features"] = {f: res["features"][f] for f in order}
    write_json(TAB_DIR / f"probe_detection_{a.tag}.json", res)
    write_table(res, a.tag)


def write_table(res: dict, tag: str) -> None:
    lines = ["| Window scores | dim | OOF per-window mAP | CV detection mAP | test per-window mAP | "
             "test mAP@0.3 | @0.5 | @0.7 | test avg mAP |", "|---|---|---|---|---|---|---|---|---|"]
    z = res["zero_shot"]
    lines.append(f"| zero-shot P(yes) (no training) | - | {z['train_frame_mAP']:.3f} (no fit) | "
                 f"{z['cv_average_mAP']:.3f} | {z['test_frame_mAP']:.3f} | {z['test_mAP']['0.3']:.3f} | "
                 f"{z['test_mAP']['0.5']:.3f} | {z['test_mAP']['0.7']:.3f} | {z['test_average_mAP']:.3f} |")
    for f, r in res["features"].items():
        lines.append(f"| {PLAB.get(f, f)} | {r['dim']} | {r['oof_frame_mAP']:.3f} | {r['cv_average_mAP']:.3f} | "
                     f"{r['test_frame_mAP']:.3f} | {r['test_mAP']['0.3']:.3f} | {r['test_mAP']['0.5']:.3f} | "
                     f"{r['test_mAP']['0.7']:.3f} | {r['test_average_mAP']:.3f} |")
    (TAB_DIR / f"probe_detection_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


PLAB = {"pyes": "head on zero-shot margins", "pyes+ctx": "margins + neighbours/differences",
        "vis_center": "head on centre-frame vision features", "vis_center+ctx": "centre-frame vision + context",
        "lm_last": "head on LM last-token feature", "lm_last+ctx": "LM last token + context",
        "lm_img+ctx": "LM image-token mean + context", "vis_mean+ctx": "window-mean vision + context"}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ablation")
    p.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    p.add_argument("--root", default="runs/exp/det_dev")
    p.add_argument("--split", default="dev")
    p.add_argument("--folds", type=int, default=5)
    p.set_defaults(fn=cmd_ablation)
    p = sub.add_parser("probe")
    p.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    p.add_argument("--scores-dirs", nargs="+", required=True)
    p.add_argument("--train-splits", nargs="+", default=["train", "dev"])
    p.add_argument("--test-split", default="test")
    p.add_argument("--features", nargs="+", default=PROBE_FEATURES)
    p.add_argument("--C", type=float, nargs="+", default=[0.01, 0.1])
    p.add_argument("--pca", type=int, nargs="+", default=[128])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--tag", default="main")
    p.add_argument("--part", help="write probe_detection_<tag>.part-<PART>.json (run parts in parallel, then merge)")
    p.add_argument("--skip-zero-shot", action="store_true")
    p.set_defaults(fn=cmd_probe)
    p = sub.add_parser("merge")
    p.add_argument("--tag", default="main")
    p.set_defaults(fn=cmd_merge)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
