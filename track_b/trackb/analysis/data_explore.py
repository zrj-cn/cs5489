"""THUMOS14 data exploration for Track B (report section "Data").

    python -m trackb.analysis.data_explore --config track_b/configs/thumos14_visual_jev.yaml

Questions that matter for a sliding-window detector:
  * how long are actions compared with the window stride (1 s) and span (2-16 s)?
  * how much of each video is background?
  * how close together are repeated instances of one class (a long window
    covers several of them, and aggregation can merge them)?
  * how balanced are the classes, and are train-pool and test distributions alike?
Outputs: results/trackb/figures/data_*.png and results/trackb/tables/data_stats.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

import numpy as np

from ..config import load_config
from ..data import build_dataset
from ..io_utils import read_json, write_json
from ..video import ffprobe
from . import style
from .style import INK2, MUTED, SERIES, TAB_DIR, plt


def video_durations(ds, cache_path) -> dict[str, float]:
    cache = read_json(cache_path) if cache_path.exists() else {}
    for v, rec in ds.videos.items():
        if v not in cache and rec.path is not None and rec.path.exists():
            cache[v] = ffprobe(rec.path).duration
    write_json(cache_path, cache)
    return cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = build_dataset(cfg)
    style.setup()
    dur = video_durations(ds, TAB_DIR / "video_durations.json")
    names = ds.class_names
    pools = {"train pool (200 val. videos)": ds.split("trainval"), "test (213 videos)": ds.split("test")}

    stats: dict = {"classes": names}
    inst = {k: [i for v in vids for i in ds.videos[v].instances] for k, vids in pools.items()}

    # 1. instances per class
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(len(names))
    for j, (k, ii) in enumerate(inst.items()):
        c = Counter(i.label for i in ii)
        ax.bar(x + (j - 0.5) * 0.4, [c[n] for n in names], 0.38, color=SERIES[j], label=k)
        stats.setdefault("instances_per_class", {})[k] = {n: c[n] for n in names}
    ax.set_xticks(x, names, rotation=55, ha="right")
    ax.set_ylabel("action instances")
    ax.set_title("Instances per class: imbalanced, and shifted between train pool and test (PoleVault x3.3)")
    ax.legend()
    style.save(fig, "data_class_counts")

    # 2. instance durations per class vs window settings
    fig, ax = plt.subplots(figsize=(10, 4))
    tr = inst["train pool (200 val. videos)"]
    d_by = [[i.end - i.start for i in tr if i.label == n] for n in names]
    order = np.argsort([np.median(d) for d in d_by])
    bp = ax.boxplot([d_by[i] for i in order], patch_artist=True, widths=0.55,
                    showfliers=False, medianprops=dict(color="#0b0b0b", lw=1.5))
    for b in bp["boxes"]:
        b.set(facecolor="#9ec5f4", edgecolor="#256abf", lw=1)
    for w in bp["whiskers"] + bp["caps"]:
        w.set(color="#256abf", lw=1)
    ax.set_yscale("log")
    for s, lab in [(1, "stride 1 s"), (4, "span 4 s"), (8, "span 8 s")]:
        ax.axhline(s, color=MUTED, ls="--", lw=1)
        ax.text(len(names) + 0.6, s, lab, va="center", fontsize=8, color=INK2)
    ax.set_xticks(np.arange(1, len(names) + 1), [names[i] for i in order], rotation=55, ha="right")
    ax.set_ylabel("instance duration (s, log)")
    ax.set_title("Most actions last 1-10 s; an 8 s window often spans a whole action plus background")
    style.save(fig, "data_durations_by_class")
    alld = np.array([i.end - i.start for i in tr])
    stats["duration_train_pool"] = {
        "n": int(alld.size), "median": float(np.median(alld)), "mean": float(alld.mean()),
        "p10": float(np.percentile(alld, 10)), "p90": float(np.percentile(alld, 90)),
        "frac_lt_1s": float((alld < 1).mean()), "frac_lt_2s": float((alld < 2).mean()),
        "frac_lt_4s": float((alld < 4).mean()), "frac_gt_8s": float((alld > 8).mean()),
        "median_by_class": {n: float(np.median(d)) for n, d in zip(names, d_by)}}

    # 3. per-video structure: background fraction, instances per video, gaps
    per_video = {}
    gaps = []
    for k, vids in pools.items():
        rows = []
        for v in vids:
            rec = ds.videos[v]
            D = dur.get(v)
            if not D:
                continue
            grid = np.zeros(int(np.ceil(D * 10)), bool)        # 0.1 s cells
            for i in rec.instances:
                grid[int(max(0, i.start) * 10):int(min(D, i.end) * 10)] = True
            by_cls = defaultdict(list)
            for i in rec.instances:
                by_cls[i.label].append((i.start, i.end))
            if k.startswith("train"):
                for segs in by_cls.values():
                    segs.sort()
                    gaps += [b[0] - a[1] for a, b in zip(segs, segs[1:])]
            rows.append({"video": v, "duration": D, "fg_frac": float(grid.mean()),
                         "n_inst": len(rec.instances), "n_classes": len(by_cls),
                         "beyond_end": sum(i.start >= D for i in rec.instances)})
        per_video[k] = rows
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for j, (k, rows) in enumerate(per_video.items()):
        axs[0].hist([r["fg_frac"] for r in rows], bins=np.linspace(0, 1, 21), color=SERIES[j],
                    histtype="step", lw=2, label=k)
        axs[1].hist([r["duration"] / 60 for r in rows], bins=np.linspace(0, 30, 31), color=SERIES[j],
                    histtype="step", lw=2, label=k)
    axs[0].set_xlabel("fraction of video covered by actions")
    axs[0].set_ylabel("videos")
    axs[0].set_title("Background dominates many videos")
    axs[1].set_xlabel("video length (min)")
    axs[1].set_title("Untrimmed lengths")
    axs[0].legend(fontsize=7.5)
    g = np.array(gaps)
    axs[2].hist(np.clip(g, -1, 30), bins=np.linspace(-1, 30, 32), color=SERIES[0], edgecolor="white", lw=0.8)
    for s in (2, 4, 8):
        axs[2].axvline(s, color=MUTED, ls="--", lw=1)
    axs[2].set_xlabel("gap to next same-class instance (s; last bin = 30+)")
    axs[2].set_title("Repeated instances are close")
    style.save(fig, "data_video_structure")

    stats["videos"] = {k: {"n": len(r), "total_hours": float(sum(x["duration"] for x in r) / 3600),
                           "median_fg_frac": float(np.median([x["fg_frac"] for x in r])),
                           "mean_fg_frac": float(np.mean([x["fg_frac"] for x in r])),
                           "median_instances": float(np.median([x["n_inst"] for x in r])),
                           "multi_class_videos": int(sum(x["n_classes"] > 1 for x in r)),
                           "instances_starting_after_video_end": int(sum(x["beyond_end"] for x in r))}
                       for k, r in per_video.items()}
    stats["same_class_gap_train_pool"] = {
        "n": int(g.size), "median": float(np.median(g)), "frac_lt_2s": float((g < 2).mean()),
        "frac_lt_4s": float((g < 4).mean()), "frac_lt_8s": float((g < 8).mean()),
        "frac_overlapping": float((g < 0).mean())}

    # co-occurring class pairs within videos (e.g. CliffDiving + Diving)
    pair = Counter()
    for v in ds.split("trainval") + ds.split("test"):
        cl = sorted({i.label for i in ds.videos[v].instances})
        for p in range(len(cl)):
            for q in range(p + 1, len(cl)):
                pair[(cl[p], cl[q])] += 1
    stats["cooccurring_class_pairs"] = {f"{a}+{b}": n for (a, b), n in pair.most_common(8)}

    # 4. example timelines (train pool only; test is not looked at in detail)
    ex = sorted(per_video["train pool (200 val. videos)"], key=lambda r: r["n_inst"])
    multi = [r for r in ex if r["n_classes"] > 1]
    picks = [ex[len(ex) // 5], ex[len(ex) // 2], multi[len(multi) // 2], ex[(4 * len(ex)) // 5]]
    fig, axs = plt.subplots(len(picks), 1, figsize=(11, 1.25 * len(picks) + 0.6), sharex=False)
    fig.subplots_adjust(hspace=0.9)
    for ax, r in zip(axs, picks):
        rec = ds.videos[r["video"]]
        labs = sorted({i.label for i in rec.instances})
        for i in rec.instances:
            c = SERIES[labs.index(i.label) % len(SERIES)]
            ax.broken_barh([(i.start, max(i.end - i.start, 0.3))], (0, 1), facecolor=c,
                           edgecolor=style.SURFACE, lw=1)
        ax.set_xlim(0, r["duration"])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_ylabel(r["video"].replace("video_validation_", "val_"), rotation=0, ha="right", va="center",
                      fontsize=8)
        ax.text(1.005, 0.5, ", ".join(labs), transform=ax.transAxes, fontsize=8, va="center", color=INK2)
    axs[-1].set_xlabel("time (s)")
    axs[0].set_title("Example ground-truth timelines (train pool): short, repeated instances amid background")
    style.save(fig, "data_timelines")

    p = write_json(TAB_DIR / "data_stats.json", stats)
    print(f"  stats -> {p}")
    s = stats["duration_train_pool"]
    print(f"median duration {s['median']:.2f}s, <2s {s['frac_lt_2s']:.2%}, >8s {s['frac_gt_8s']:.2%}; "
          f"fg fraction {stats['videos']}")


if __name__ == "__main__":
    main()
