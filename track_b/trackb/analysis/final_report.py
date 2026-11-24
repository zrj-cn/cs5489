"""Test-set figures and the summary table for the report.

    python -m trackb.analysis.final_report --probe-feature lm_last+ctx

Reads what the experiment commands left behind (nothing here selects settings):
  runs/exp/rec_main/{vj,qwen}/recognition_test_*.jsonl     zero-shot recognition
  results/trackb/tables/probe_recognition_*.json           recognition heads
  results/trackb/tables/probe_detection_main.json          detection (zero-shot + heads)
  results/trackb/detections/*.json / *.npz                 test detections, head probabilities
  runs/exp/det_dev/span4/scores/...                        zero-shot window scores
"""
from __future__ import annotations

import argparse

import numpy as np

from ..config import load_config, resolve_path
from ..data import build_dataset
from ..evaluation import recognition_metrics, topk_accuracy
from ..io_utils import load_scores, read_json, read_jsonl, write_json
from . import style
from .error_analysis import TYPES, fp_breakdown, length_bins
from .style import INK2, MUTED, SEQ_BLUE, SERIES, TAB_DIR, plt

DET = style.RESULTS / "detections"


def rec_rows(run: str, split: str, backend: str) -> list[dict]:
    d = resolve_path(run)
    return [r for f in sorted(d.glob(f"recognition_{split}_{backend}*.jsonl")) for r in read_jsonl(f)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    ap.add_argument("--scores-dir", default=None, help="zero-shot window-score cache of the selected design")
    ap.add_argument("--probe-feature", default="lm_last+ctx")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    names = ds.class_names
    style.setup()
    summary: dict = {}

    # ---------------- recognition (test) ----------------
    for name, run, be in (("visual_jev", "runs/exp/rec_main/vj", "visual_jev_local"),
                          ("qwen_base", "runs/exp/rec_main/qwen", "qwen3vl_base_local")):
        rows = rec_rows(run, "test", be)
        if not rows:
            continue
        y = np.array([r["label_index"] for r in rows])
        P = np.array([r["p_yes"] for r in rows])
        m = recognition_metrics(y, P.argmax(1), names)
        summary[f"recognition_test_{name}"] = {"n": m["n"], "accuracy": m["accuracy"],
                                                "mean_class_accuracy": m["mean_class_accuracy"],
                                                "top3": topk_accuracy(y, P, 3)}
        if name == "visual_jev":
            cm = np.array(m["confusion"], float)
            cmn = cm / cm.sum(1, keepdims=True)
            fig, ax = plt.subplots(figsize=(7.4, 6.4))
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list("seq", [style.SURFACE] + SEQ_BLUE)
            im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
            for i in range(len(names)):
                for j in range(len(names)):
                    if cmn[i, j] >= 0.08:
                        ax.text(j, i, f"{cmn[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=6,
                                color="white" if cmn[i, j] > 0.55 else "#0b0b0b")
            ax.set_xticks(range(len(names)), names, rotation=70, ha="right", fontsize=7)
            ax.set_yticks(range(len(names)), names, fontsize=7)
            ax.grid(False)
            ax.set_xlabel("predicted (argmax P(yes))")
            ax.set_ylabel("true class")
            ax.set_title(f"Zero-shot Visual Jev recognition on test: accuracy {m['accuracy']:.3f}", fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.04, label="row-normalised rate")
            style.save(fig, "recognition_confusion_test")
            summary["recognition_test_visual_jev"]["per_class"] = {k: v["accuracy"]
                                                                   for k, v in m["per_class"].items()}
    for tag in ("vj", "qwen"):
        p = TAB_DIR / f"probe_recognition_{tag}.json"
        if p.exists():
            r = read_json(p)
            summary[f"recognition_probe_{tag}"] = {"zero_shot": r["zero_shot"], "selected_by_cv": r["selected_by_cv"]}

    # ---------------- detection (test) ----------------
    pd = TAB_DIR / f"probe_detection_{a.tag}.json"
    if pd.exists():
        res = read_json(pd)
        summary["detection_test"] = {"zero_shot": {k: res["zero_shot"][k] for k in
                                                   ("cv_average_mAP", "test_mAP", "test_average_mAP",
                                                    "test_frame_mAP")},
                                     "heads": {f: {k: r[k] for k in ("cv_average_mAP", "test_mAP",
                                                                     "test_average_mAP", "test_frame_mAP",
                                                                     "oof_frame_mAP", "C", "pca")}
                                               for f, r in res["features"].items()}}
        best_f = max(res["features"], key=lambda f: res["features"][f]["cv_average_mAP"])
        summary["detection_test"]["head_selected_by_cv"] = best_f
        vids = ds.split("test")
        gt = ds.ground_truth(vids)
        zs = read_json(DET / f"zeroshot_test_{a.tag}.json")["results"]
        pf = a.probe_feature if (DET / f"probe_{a.probe_feature}_test_{a.tag}.json").exists() else best_f
        pr = read_json(DET / f"probe_{pf}_test_{a.tag}.json")["results"]
        systems = {"zero-shot P(yes)": zs, f"learned head ({pf})": pr}

        # false-positive breakdown and recall by length
        fpb = {k: fp_breakdown(gt, v, names) for k, v in systems.items()}
        lb = {k: length_bins(gt, v, names) for k, v in systems.items()}
        summary["detection_error_analysis"] = {"fp_breakdown": fpb, "recall_by_length": lb}
        fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
        ax = axs[0]
        cols = [SERIES[2], MUTED, SERIES[3], SERIES[4], SERIES[1]]
        for i, (k, r) in enumerate(fpb.items()):
            left = 0.0
            for t, c in zip(TYPES, cols):
                w = r["fractions"].get(t, 0)
                ax.barh(i, w, left=left, color=c, edgecolor=style.SURFACE, lw=2, label=t if i == 0 else None)
                if w > 0.06:
                    ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=8, color="#0b0b0b")
                left += w
        ax.set_yticks(range(len(fpb)), list(fpb))
        ax.set_xlim(0, 1)
        ax.set_xlabel("share of the top-G detections per class (G = # ground truth), tIoU 0.5")
        ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
        ax.grid(False)
        ax = axs[1]
        x = np.arange(len(next(iter(lb.values()))["bins"]))
        for i, (k, r) in enumerate(lb.items()):
            ax.bar(x + (i - 0.5) * 0.38, r["recall"], 0.36, color=SERIES[i], label=k)
        ax.set_xticks(x, [f"{b}\n(n={n})" for b, n in zip(r["bins"], r["n"])], fontsize=8)
        ax.set_ylabel("recall@tIoU 0.5 (top-2G)")
        ax.set_title("Short actions are rarely localised", fontsize=10)
        ax.legend(fontsize=8)
        fig.suptitle("Test detection errors", fontweight="bold", y=1.08)
        style.save(fig, "detection_errors_test")

        # per-class AP vs median action length
        med = {n: np.median([i.end - i.start for v in ds.split("trainval") for i in ds.videos[v].instances
                             if i.label == n]) for n in names}
        order = sorted(names, key=lambda n: med[n])
        fig, ax = plt.subplots(figsize=(11, 3.8))
        x = np.arange(len(order))
        z_ap = res["zero_shot"]["test_per_class_AP"]
        h_ap = res["features"][pf]["test_per_class_AP"]
        avg = lambda d, n: float(np.mean(list(d[n].values()))) if n in d else 0.0  # noqa: E731
        ax.bar(x - 0.2, [avg(z_ap, n) for n in order], 0.38, color=SERIES[0], label="zero-shot P(yes)")
        ax.bar(x + 0.2, [avg(h_ap, n) for n in order], 0.38, color=SERIES[1], label=f"learned head ({pf})")
        ax.set_xticks(x, [f"{n}\n{med[n]:.1f}s" for n in order], rotation=60, ha="right", fontsize=7.5)
        ax.set_ylabel("test AP (avg tIoU 0.3:0.7)")
        ax.set_title("Per-class detection AP, classes ordered by median action length (train pool)")
        ax.legend()
        style.save(fig, "detection_per_class_test")

        # timelines of three test videos
        sdir = resolve_path(a.scores_dir) if a.scores_dir else None
        probs = dict(np.load(DET / f"probe_{pf}_test_probs_{a.tag}.npz"))
        if sdir is not None:
            per_vid = {}
            for v in vids:
                apv = []
                for c in {x["label"] for x in gt[v]}:
                    from ..evaluation import average_precision_class
                    g = [(v, *x["segment"]) for x in gt[v] if x["label"] == c]
                    p = [(v, *d["segment"], d["score"]) for d in zs.get(v, []) if d["label"] == c]
                    apv.append(float(np.mean(average_precision_class(g, p, [0.5]))))
                if apv and 60 < ds.videos[v].instances[-1].end < 400:
                    per_vid[v] = float(np.mean(apv))
            ranked = sorted(per_vid, key=per_vid.get)
            picks = [ranked[-2], ranked[len(ranked) // 2], ranked[1]]
            fig, axs = plt.subplots(len(picks), 1, figsize=(12, 3.0 * len(picks)))
            fig.subplots_adjust(hspace=0.75)
            for ax, v in zip(axs, picks):
                z = load_scores(sdir / f"{v}.npz")
                cls = sorted({x["label"] for x in gt[v]})
                t = z["centers"]
                for j, c in enumerate(cls[:2]):
                    ci = names.index(c)
                    ax.plot(t, z["probs"][:, ci], color=SERIES[0], lw=1.4, ls="-" if j == 0 else ":",
                            label="zero-shot P(yes), true class" + (" 2" if j else ""))
                    ax.plot(t, probs[v][:, ci], color=SERIES[1], lw=1.4, ls="-" if j == 0 else ":",
                            label=f"learned head ({pf}), true class" + (" 2" if j else ""))
                for x in gt[v]:
                    ax.axvspan(*x["segment"], ymin=0, ymax=1, color="#cde2fb", alpha=0.6, lw=0)
                for k, (sysname, dd) in enumerate(((("zero-shot", zs), ("head", pr)))):
                    top = [d for d in dd.get(v, []) if d["label"] in cls][: 2 * len(gt[v])]
                    for d in top:
                        ax.plot(d["segment"], [1.06 + 0.07 * k] * 2, color=SERIES[k], lw=3,
                                solid_capstyle="butt", alpha=min(1, 0.3 + d["score"]))
                ax.set_ylim(-0.02, 1.2)
                ax.set_xlim(0, t[-1])
                ax.set_title(f"{v}  ({', '.join(cls)}; zero-shot AP@0.5 {per_vid[v]:.2f})", fontsize=9.5,
                             loc="left")
                ax.set_yticks([0, 0.5, 1.0])
            axs[-1].set_xlabel("time (s)   shaded: ground truth   bars at top: detections (zero-shot, head)")
            axs[0].legend(ncol=4, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.12))
            style.save(fig, "detection_timelines_test")

    write_json(TAB_DIR / "summary_test.json", summary)
    print(f"  summary -> {TAB_DIR / 'summary_test.json'}")


if __name__ == "__main__":
    main()
