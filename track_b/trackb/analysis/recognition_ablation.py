"""Zero-shot recognition ablations on dev segments (boundaries supplied).

    python -m trackb.analysis.recognition_ablation --root runs/exp/rec_dev --baseline vj_s0_f9

Every sub-folder of --root is one setting (see runs/exp/jobs_rec_dev.txt).
All settings score the same 538 dev segments, so differences are paired:
  * accuracy, mean-class accuracy and top-3 accuracy
  * a 95% bootstrap CI that resamples whole videos (segments of one video are
    correlated, so resampling segments would understate the uncertainty)
  * an exact McNemar test against the baseline on the discordant segments
Outputs results/trackb/tables/recognition_ablation_dev.{json,md} and figures.
"""
from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np

from ..config import resolve_path
from ..evaluation import recognition_metrics, topk_accuracy
from ..io_utils import read_json, read_jsonl, write_json
from . import style
from .style import INK2, MUTED, SERIES, TAB_DIR, plt

LABELS = {
    "vj_s0_f9": "Visual Jev seed 0, 9 frames, full res. (baseline)",
    "vj_s1_f9": "Visual Jev seed 1",
    "vj_s2_f9": "Visual Jev seed 2",
    "qwen_f9": "Qwen3-VL-4B, no adapter",
    "vj_f1": "1 frame (middle)",
    "vj_f4": "4 frames (2x2)",
    "vj_f16": "16 frames (4x4)",
    "vj_budget200k": "9 frames at 200k px (180 tokens)",
    "vj_budget100k": "9 frames at 100k px (~90 tokens)",
    "vj_f16_budget200k": "16 frames at 200k px",
    "vj_shuffled": "frames shuffled",
    "vj_reversed": "frames reversed",
    "vj_names_only": "bare class names in questions",
    "vj_debias": "option order debiased (2x cost)",
}
GROUPS = [("Model", ["vj_s0_f9", "vj_s1_f9", "vj_s2_f9", "qwen_f9"]),
          ("Frames / resolution", ["vj_f1", "vj_f4", "vj_s0_f9", "vj_f16", "vj_budget200k", "vj_budget100k",
                                   "vj_f16_budget200k"]),
          ("Temporal order", ["vj_s0_f9", "vj_shuffled", "vj_reversed"]),
          ("Question / readout", ["vj_s0_f9", "vj_names_only", "vj_debias"])]


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Two-sided exact McNemar p-value for paired correctness vectors."""
    n01 = int(np.sum(a & ~b))
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def video_bootstrap(correct: np.ndarray, vids: np.ndarray, n_boot: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    uv = np.unique(vids)
    idx = {v: np.where(vids == v)[0] for v in uv}
    accs = []
    for _ in range(n_boot):
        pick = rng.choice(uv, len(uv), replace=True)
        sel = np.concatenate([idx[v] for v in pick])
        accs.append(correct[sel].mean())
    return float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def paired_bootstrap(diff: np.ndarray, vids: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """95% CI of the mean paired difference, resampling whole videos."""
    rng = np.random.default_rng(seed)
    uv = np.unique(vids)
    idx = {v: np.where(vids == v)[0] for v in uv}
    m = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[v] for v in rng.choice(uv, len(uv), replace=True)])
        m.append(diff[sel].mean())
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def load_setting(d: Path):
    files = sorted(d.glob("recognition_*.jsonl"))
    if not files:
        return None
    rows = {r["sample_id"]: r for r in read_jsonl(files[0])}
    mfiles = sorted(d.glob("recognition_*_metrics.json"))
    stats = read_json(mfiles[0]).get("backend_stats", {}) if mfiles else {}
    return rows, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/exp/rec_dev")
    ap.add_argument("--baseline", default="vj_s0_f9")
    ap.add_argument("--tag", default="dev")
    a = ap.parse_args()
    root = resolve_path(a.root)
    style.setup()
    settings = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        s = load_setting(d)
        if s is not None:
            settings[d.name] = s
    base_rows, _ = settings[a.baseline]
    ids = sorted(base_rows)
    names = None
    table = {}
    for name, (rows, stats) in settings.items():
        if set(rows) != set(ids):
            print(f"  skip {name}: {len(rows)} of {len(ids)} segments scored")
            continue
        rr = [rows[i] for i in ids]
        y = np.array([r["label_index"] for r in rr])
        pr = np.array([r["pred_index"] for r in rr])
        P = np.array([r["p_yes"] for r in rr])
        vids = np.array([r["video_id"] for r in rr])
        if names is None:
            names = [None] * P.shape[1]
        corr = y == pr
        bcorr = np.array([base_rows[i]["label_index"] == base_rows[i]["pred_index"] for i in ids])
        m = recognition_metrics(y, pr, list(range(P.shape[1])))
        n01, n10, p = mcnemar_exact(bcorr, corr)
        lo, hi = video_bootstrap(corr, vids)
        dlo, dhi = paired_bootstrap(corr.astype(float) - bcorr.astype(float), vids)
        # how often the model answers "yes" to several classes at once
        multi_yes = float(np.mean((P >= 0.5).sum(1) >= 2))
        none_yes = float(np.mean((P >= 0.5).sum(1) == 0))
        lat = np.array([r["latency_s"] for r in rr])
        table[name] = {"label": LABELS.get(name, name), "n": int(len(ids)), "accuracy": float(corr.mean()),
                       "ci95": [lo, hi], "mean_class_accuracy": m["mean_class_accuracy"],
                       "top3": topk_accuracy(y, P, 3), "delta_vs_baseline": float(corr.mean() - bcorr.mean()),
                       "delta_ci95": [dlo, dhi], "vs_baseline": {
                           "baseline_right_this_wrong": n01, "baseline_wrong_this_right": n10,
                           "mcnemar_p": p},
                       "frac_multi_yes": multi_yes, "frac_no_yes": none_yes,
                       "median_latency_s": float(np.median(lat)),
                       "peak_gpu_mem_gib": stats.get("peak_gpu_mem_gib")}
    out = write_json(TAB_DIR / f"recognition_ablation_{a.tag}.json", table)
    print(f"  table -> {out}")

    # markdown table for the report
    lines = ["| Setting | Acc. | 95% CI (video bootstrap) | Mean-class acc. | Top-3 | McNemar p vs baseline |",
             "|---|---|---|---|---|---|"]
    for gname, keys in GROUPS:
        lines.append(f"| **{gname}** | | | | | |")
        for k in keys:
            if k not in table:
                continue
            t = table[k]
            pv = "-" if k == a.baseline else f"{t['vs_baseline']['mcnemar_p']:.3g}"
            lines.append(f"| {t['label']} | {t['accuracy']:.3f} | [{t['ci95'][0]:.3f}, {t['ci95'][1]:.3f}] | "
                         f"{t['mean_class_accuracy']:.3f} | {t['top3']:.3f} | {pv} |")
    (TAB_DIR / f"recognition_ablation_{a.tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: paired difference to the baseline, one row per setting
    base_acc = table[a.baseline]["accuracy"]
    rows = []
    for gname, keys in GROUPS:
        ks = [k for k in keys if k in table and k != a.baseline]
        if ks:
            rows.append((gname, None))
            rows += [(gname, k) for k in ks]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.2))
    yt, yl = [], []
    for r, (gname, k) in enumerate(rows):
        y = len(rows) - r
        if k is None:
            ax.text(-0.215, y, gname, fontweight="bold", fontsize=9, va="center", ha="left")
            continue
        t = table[k]
        sig = t["vs_baseline"]["mcnemar_p"] < 0.05
        col = SERIES[1] if sig and t["delta_vs_baseline"] < 0 else (SERIES[2] if sig else MUTED)
        ax.plot(t["delta_ci95"], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(t["delta_vs_baseline"], y, "o", ms=7, color=col, mec=style.SURFACE, mew=1.5)
        ax.text(0.115, y, f"{t['accuracy']:.3f}  (p={t['vs_baseline']['mcnemar_p']:.2g})", va="center",
                fontsize=8, color=INK2)
        yt.append(y)
        yl.append(LABELS.get(k, k))
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(yt, yl, fontsize=8.5)
    ax.set_xlim(-0.22, 0.11)
    ax.set_ylim(0.3, len(rows) + 0.7)
    ax.text(0.115, len(rows) + 0.45, "accuracy (McNemar p)", fontsize=8, color=INK2, fontweight="bold")
    ax.set_xlabel(f"accuracy change vs baseline ({base_acc:.3f}); bars = 95% paired video-bootstrap CI")
    ax.set_title("Zero-shot recognition ablations on 538 dev segments", loc="left")
    style.save(fig, f"recognition_ablation_{a.tag}")


if __name__ == "__main__":
    main()
