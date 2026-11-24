"""VideoJev-4B next to the contact-sheet systems (reads caches only; CPU).

  dev    per-window mAP, 5-fold video-grouped CV detection mAP and in-sample tuned
         mAP on the 40 dev videos, with the shared 72-setting aggregation grid and
         with VideoJev's own grid; dev recognition and McNemar vs Visual Jev
  test   every system with aggregation selected on dev: full test (VideoJev,
         Visual Jev, Qwen3-VL) and the 54-video API subset (+ Jev API); paired
         video bootstrap of the average-mAP difference (300 resamples, seed 0, as
         in api_compare); recognition with McNemar exact tests and paired video-
         bootstrap CIs; a sensitivity check with the shared 72-setting grid

  figures  test comparison, background answers vs mAP, per-class AP, and timelines
         with the class gate (figures/videojev_*.png)

    python -m trackb.analysis.videojev_study dev
    python -m trackb.analysis.videojev_study test
    python -m trackb.analysis.videojev_study figures

Outputs: results/trackb/tables/videojev_{dev,test}.json, figures/videojev_*.png.
The class-gated system (track_b/configs/thumos14_videojev_gate.yaml) is included when its
dev-selected setting and gate caches exist.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

from ..aggregation import AggregationParams
from ..config import load_config, resolve_path
from ..data import build_dataset
from ..evaluation import detection_map, recognition_metrics, topk_accuracy
from ..io_utils import read_json, read_jsonl, write_json
from ..aggregation import apply_gate
from ..tuning import attach_gates, cv_grid_search, detections_from_scores, grid_search
from .detection_study import TIOUS, frame_ap, load_videos
from .recognition_ablation import mcnemar_exact, paired_bootstrap
from .style import TAB_DIR

RUN = "runs/thumos14_videojev"
GATE_RUN = "runs/thumos14_videojev_gate"
VJEV, VJ, QWEN, API = "VideoJev-4B (local)", "Visual Jev 4B (local)", "Qwen3-VL-4B, no adapter", "Jev API (jev-1.13.0)"
GATED = "VideoJev-4B + class gate"
ORDER = [API, VJ, QWEN, VJEV, GATED]          # fixed colour order in every figure
CACHES = {VJEV: "runs/thumos14_videojev/scores/videojev_4b_local_*",
          VJ: "runs/exp/det_dev/span4/scores/visual_jev_local_*",
          QWEN: "runs/exp/det_dev/qwen_best/scores/qwen3vl_base_local_*",
          API: "runs/exp/api/det/scores/jev_api_*"}
REC = {VJEV: "runs/thumos14_videojev/recognition_{split}_videojev_4b_local*.jsonl",
       VJ: "runs/exp/{d}/vj*/recognition_{split}_visual_jev_local*.jsonl",
       QWEN: "runs/exp/{d}/qwen*/recognition_{split}_qwen3vl_base_local*.jsonl",
       API: "runs/exp/api/rec/recognition_{split}_jev_api.jsonl"}


def cache(name: str) -> Path:
    c = [Path(p) for p in glob.glob(str(resolve_path(CACHES[name]))) if Path(p).is_dir()]
    if len(c) != 1:
        raise RuntimeError(f"{name}: expected one score cache matching {CACHES[name]}, found {c}")
    return c[0]


def gate_params() -> dict | None:
    p = resolve_path(f"{GATE_RUN}/tuned_aggregation_frozen_for_test.json")
    return read_json(p)["params"] if p.exists() else None


def load_sys(name: str, vids: list[str]) -> list[dict]:
    """Score caches of one system; the gated system also gets its class-gate scores."""
    v = load_videos(cache(VJEV if name == GATED else name), vids, features=False)
    if name == GATED:
        attach_gates(v, next(p for p in cache(VJEV).glob("gate_*") if p.is_dir()))
    return v


def gated_view(videos: list[dict], spec: str) -> list[dict]:
    """Copies whose probs are the gated scores (for per-window AP / background answers)."""
    return [{**v, "probs": apply_gate(v["probs"].astype(np.float64), spec, v["gate_chunk"], v["gate_video"])}
            for v in videos]


def rec_rows(name: str, split: str) -> dict:
    d = "rec_dev" if split == "dev" else "rec_main"
    pat = REC[name].format(split=split, d=d)
    if name == VJ and split == "dev":
        pat = "runs/exp/rec_dev/vj_s0_f9/recognition_dev_visual_jev_local.jsonl"
    if name == QWEN and split == "dev":
        pat = "runs/exp/rec_dev/qwen_f9/recognition_dev_qwen3vl_base_local.jsonl"
    out = {}
    for f in sorted(glob.glob(str(resolve_path(pat)))):
        for r in read_jsonl(Path(f)):
            out[r["sample_id"]] = r
    return out


def rec_compare(rows: dict, names: list[str], ref: str = VJEV) -> dict:
    ids = sorted(rows[ref])
    res = {}
    for name, rr in rows.items():
        if set(rr) != set(ids):
            raise RuntimeError(f"{name}: {len(rr)} segments, expected the same {len(ids)} as {ref}")
        y = [rr[i]["label_index"] for i in ids]
        m = recognition_metrics(y, [rr[i]["pred_index"] for i in ids], names)
        o = {"n": m["n"], "accuracy": m["accuracy"], "mean_class_accuracy": m["mean_class_accuracy"],
             "top3_accuracy": topk_accuracy(y, np.array([rr[i]["p_yes"] for i in ids]), 3),
             "per_class": {k: v["accuracy"] for k, v in m["per_class"].items()}}
        if name != ref:
            a = np.array([rows[ref][i]["pred_index"] == rows[ref][i]["label_index"] for i in ids])
            b = np.array([rr[i]["pred_index"] == rr[i]["label_index"] for i in ids])
            n01, n10, p = mcnemar_exact(a, b)
            o["ref_minus_this"] = {"delta": float(a.mean() - b.mean()), "mcnemar_p": p,
                                   "only_ref_right": n01, "only_this_right": n10,
                                   "ci95_video_bootstrap": paired_bootstrap(
                                       a.astype(float) - b.astype(float),
                                       np.array([rr[i]["video_id"] for i in ids]))}
        res[name] = o
        print(f"[recognition] {name:26s} acc {o['accuracy']:.4f} mean-class {o['mean_class_accuracy']:.4f} "
              f"top3 {o['top3_accuracy']:.4f} {o.get('ref_minus_this', '')}", flush=True)
    return res


def boot(vids, gt, dets, a, b, names, n_boot=300):
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(len(vids), len(vids), replace=True)
        g = {f"{vids[i]}#{j}": gt[vids[i]] for j, i in enumerate(pick)}   # copies count separately
        m = [detection_map(g, {f"{vids[i]}#{j}": dets[n][vids[i]] for j, i in enumerate(pick)}, names,
                           TIOUS)["average_mAP"] for n in (a, b)]
        diffs.append(m[0] - m[1])
    d = np.array(diffs)
    return {"diff": f"{a} minus {b}", "n_boot": n_boot, "mean": float(d.mean()),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "frac_positive": float((d > 0).mean())}


def cmd_dev(cfg, ds, grid72) -> None:
    names, vids = ds.class_names, ds.split("dev")
    gt = ds.ground_truth(vids)
    videos = load_videos(cache(VJEV), vids, features=False)
    fa = frame_ap(videos, gt, names)
    out = {"frame_mAP": fa["frame_mAP"], "bg_false_yes_rate": fa["bg_false_yes_rate"], "n_windows": fa["n_windows"]}
    print(f"[dev] per-window mAP {fa['frame_mAP']:.3f}  bg-yes {fa['bg_false_yes_rate']:.3f}", flush=True)
    for tag, grid in (("grid72", grid72), ("videojev_grid", cfg["tuning"]["grid"])):
        cvr = cv_grid_search(videos, gt, names, cfg["aggregation"], grid, TIOUS, k=5)
        best, tab = grid_search(videos, gt, names, cfg["aggregation"], grid, TIOUS)
        out[tag] = {"n_settings": len(tab), "cv_oof_average_mAP": cvr["oof"]["average_mAP"],
                    "cv_oof_mAP": cvr["oof"]["mAP"], "cv_fold_mean": cvr["fold_mean"], "cv_fold_std": cvr["fold_std"],
                    "in_sample_average_mAP": tab[0]["average_mAP"], "best_params": best}
        print(f"[dev] {tag} ({len(tab)} settings): CV mAP {cvr['oof']['average_mAP']:.4f}  "
              f"in-sample {tab[0]['average_mAP']:.4f}", flush=True)
    cvp, tp = resolve_path(f"{GATE_RUN}/tuning_cv5_dev.json"), resolve_path(f"{GATE_RUN}/tuned_aggregation.json")
    if cvp.exists() and tp.exists():
        cv, tu = read_json(cvp), read_json(tp)
        gv = gated_view(load_sys(GATED, vids), tu["params"]["gate"])
        out["gated"] = {"n_settings": cv["n_settings"], "cv_oof_average_mAP": cv["oof"]["average_mAP"],
                        "cv_oof_mAP": cv["oof"]["mAP"], "cv_fold_mean": cv["fold_mean"], "cv_fold_std": cv["fold_std"],
                        "cv_chosen_gates": [f["chosen"].get("gate") for f in cv["folds"]],
                        "in_sample_average_mAP": tu["top"][0]["average_mAP"], "best_params": tu["params"],
                        "bg_false_yes_rate": frame_ap(gv, gt, names)["bg_false_yes_rate"],
                        "frame_mAP": frame_ap(gv, gt, names)["frame_mAP"]}
        print(f"[dev] gated ({cv['n_settings']} settings): CV mAP {cv['oof']['average_mAP']:.4f}, gates chosen "
              f"per fold {out['gated']['cv_chosen_gates']}, selected {tu['params']['gate']}", flush=True)
    out["gpu_s"] = float(np.concatenate([v["latency"] for v in videos]).sum())
    out["video_s"] = float(sum(v["duration"] for v in videos))
    out["recognition"] = rec_compare({n: rec_rows(n, "dev") for n in (VJEV, VJ, QWEN, API)}, names)
    write_json(TAB_DIR / "videojev_dev.json", out)


def cmd_test(cfg, ds, grid72) -> None:
    names, test = ds.class_names, ds.split("test")
    sub = read_json(resolve_path("data/splits/api_test_subset.json"))["videos"]
    gt, gsub = ds.ground_truth(test), ds.ground_truth(sub)
    ts = read_json(TAB_DIR / "test_systems.json")
    ac = read_json(TAB_DIR / "api_compare.json")
    params = {VJEV: read_json(resolve_path(f"{RUN}/tuned_aggregation_frozen_for_test.json"))["params"],
              VJ: ts["Visual Jev 4B (adapter)"]["aggregation_tuned_on_dev"],
              QWEN: ts["Qwen3-VL-4B (no adapter)"]["aggregation_tuned_on_dev"],
              API: ac["detection"][API]["aggregation_tuned_on_dev"]}
    if gate_params():
        params[GATED] = gate_params()
    out = {"note": "aggregation selected on the 40 dev videos for every system",
           "detection_full": {}, "detection_subset": {}}
    full, part = {}, {}
    for name, p in params.items():
        p = AggregationParams.from_dict(p)
        if name != API:
            v = load_sys(name, test)
            full[name] = detections_from_scores(v, p)
            m = detection_map(gt, full[name], names, TIOUS)
            fa = frame_ap(gated_view(v, p.gate) if name == GATED else v, gt, names)
            out["detection_full"][name] = {"mAP": m["mAP"], "average_mAP": m["average_mAP"], "frame_mAP": fa["frame_mAP"],
                                           "bg_false_yes_rate": fa["bg_false_yes_rate"],
                                           "per_class_AP": m["per_class_AP"]}
            print(f"[test] {name:26s} {m['average_mAP']:.4f} {m['mAP']}", flush=True)
        vs = load_sys(name, sub)
        part[name] = detections_from_scores(vs, p)
        m = detection_map(gsub, part[name], names, TIOUS)
        out["detection_subset"][name] = {"mAP": m["mAP"], "average_mAP": m["average_mAP"]}
        print(f"[API subset] {name:26s} {m['average_mAP']:.4f}", flush=True)
    out["detection_bootstrap"] = [{"set": "full test (213)", **boot(test, gt, full, VJEV, VJ, names)},
                                  {"set": "full test (213)", **boot(test, gt, full, VJEV, QWEN, names)},
                                  {"set": "API subset (54)", **boot(sub, gsub, part, VJEV, API, names)}]
    if GATED in params:
        out["detection_bootstrap"] += [{"set": "full test (213)", **boot(test, gt, full, GATED, VJEV, names)},
                                       {"set": "full test (213)", **boot(test, gt, full, GATED, QWEN, names)},
                                       {"set": "API subset (54)", **boot(sub, gsub, part, GATED, API, names)}]
        out["gate_params"] = params[GATED]
    for b in out["detection_bootstrap"]:
        print("[bootstrap]", b, flush=True)
    # sensitivity: VideoJev with a setting from the grid the other systems used
    sd = cache(VJEV)
    best, tab = grid_search(load_videos(sd, ds.split("dev"), False), ds.ground_truth(ds.split("dev")), names,
                            cfg["aggregation"], grid72, TIOUS)
    m = detection_map(gt, detections_from_scores(load_videos(sd, test, False), AggregationParams.from_dict(best)),
                      names, TIOUS)
    out["sensitivity_grid72"] = {"params": best, "dev_average_mAP": tab[0]["average_mAP"],
                                 "test_mAP": m["mAP"], "test_average_mAP": m["average_mAP"]}
    print(f"[test] VideoJev, 72-setting grid: {m['average_mAP']:.4f}", flush=True)
    out["recognition"] = rec_compare({n: rec_rows(n, "test") for n in (VJEV, VJ, QWEN, API)}, names)
    write_json(TAB_DIR / "videojev_test.json", out)


def cmd_figures(cfg, ds, grid72) -> None:
    from . import style
    from .style import INK2, MUTED, SERIES, plt

    style.setup()
    t = read_json(TAB_DIR / "videojev_test.json")
    col = {n: SERIES[i] for i, n in enumerate(ORDER)}
    mk = {API: "s", VJ: "o", QWEN: "D", VJEV: "^", GATED: "v"}
    short = {API: "Jev API", VJ: "Visual Jev", QWEN: "Qwen3-VL (no adapter)", VJEV: "VideoJev", GATED: "VideoJev + gate"}
    tl = [str(x) for x in TIOUS]

    # 1. system comparison on test: detection (full test, API subset) and recognition
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for ax, key, title in ((axs[0], "detection_full", "Detection, full test (213 videos)"),
                           (axs[1], "detection_subset", "Detection, API subset (54 videos)")):
        for n in ORDER:
            if n in t[key]:
                y = [t[key][n]["mAP"][k] for k in tl]
                ax.plot(TIOUS, y, "-", marker=mk[n], ms=6, color=col[n], mec=style.SURFACE, mew=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("tIoU threshold")
        ax.set_ylabel("mAP")
        ax.set_xticks(TIOUS)
        ax.set_ylim(0, None)
        avg = sorted(((t[key][n]["average_mAP"], n) for n in ORDER if n in t[key]), reverse=True)
        ax.text(0.97, 0.97, "average mAP\n" + "\n".join(f"{short[n]}  {v:.3f}" for v, n in avg),
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="top", ha="right", linespacing=1.4)
    handles = [plt.Line2D([], [], color=col[n], marker=mk[n], ms=6, mec=style.SURFACE, mew=1.5, label=short[n])
               for n in ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(ORDER), bbox_to_anchor=(0.5, -0.04))
    ax = axs[2]
    rec = t["recognition"]
    ns = [n for n in ORDER if n in rec]
    acc = [rec[n]["accuracy"] for n in ns]
    ax.barh(range(len(ns)), acc, height=0.5, color=[col[n] for n in ns])
    for i, a in enumerate(acc):
        ax.text(a + 0.005, i, f"{a:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(ns)), [short[n] for n in ns])
    ax.invert_yaxis()
    ax.set_xlim(0.6, 0.85)
    ax.set_xlabel("accuracy  (the class gate applies to detection only)")
    ax.set_title("Recognition, test (3,358 segments)", loc="left")

    ax.grid(axis="y", visible=False)
    fig.suptitle("Zero-shot decision models on THUMOS14 test; aggregation selected on dev for each "
                 "", x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    style.save(fig, "videojev_systems_test")

    # 2. background "yes" answers vs detection mAP (full test)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    det = t["detection_full"]
    for n in ORDER:
        if n in det:
            x, y = det[n]["bg_false_yes_rate"], det[n]["average_mAP"]
            ax.scatter(x, y, s=70, marker=mk[n], color=col[n], edgecolor=style.SURFACE, linewidth=2, zorder=3,
                       label=short[n])
            ax.annotate(short[n], (x, y), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_xlabel("background windows where some class gets P ≥ 0.5")
    ax.set_ylabel("test average mAP (tIoU 0.3–0.7)")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0, None)
    ax.set_title("Fewer background \"yes\" answers, higher detection mAP", loc="left")
    ax.legend(loc="upper right")
    style.save(fig, "videojev_background_vs_map")

    # 3. per-class AP, classes ordered by median action length (train pool)
    med = read_json(TAB_DIR / "data_stats.json")["duration_train_pool"]["median_by_class"]
    cls = sorted(ds.class_names, key=lambda c: med[c])
    ns = [n for n in (VJ, QWEN, VJEV, GATED) if n in det]
    fig, ax = plt.subplots(figsize=(13, 4.0))
    x = np.arange(len(cls))
    w = 0.8 / len(ns)
    for j, n in enumerate(ns):
        ap = [np.mean(list(det[n]["per_class_AP"][c].values())) for c in cls]
        ax.bar(x + (j - (len(ns) - 1) / 2) * w, ap, w * 0.92, color=col[n], label=short[n])
    ax.set_xticks(x, [f"{c}\n{med[c]:.1f} s" for c in cls], rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("AP (avg over tIoU 0.3–0.7)")
    ax.set_title("Per-class test AP; classes ordered by median action length", loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncol=len(ns))
    style.save(fig, "videojev_per_class_test")

    # 4. what the class gate does: the test video where it suppresses an absent class most,
    #    and the one where it suppresses the present class most (a confusion it repeats)
    if GATED not in det:
        return
    spec = t["gate_params"]["gate"]
    test = ds.split("test")
    gt = ds.ground_truth(test)
    names = ds.class_names
    rows = []
    for v in load_sys(GATED, test):
        present = {a["label"] for a in gt[v["video_id"]]}
        if not present:
            continue
        g = apply_gate(v["probs"].astype(np.float64), spec, v["gate_chunk"], v["gate_video"])
        pi = [names.index(c) for c in present]
        ai = [i for i in range(len(names)) if i not in pi]
        drop = v["probs"] - g                                  # how much the gate removed
        rows.append((v, g, pi, ai, float(drop[:, ai].mean(0).max()), float(drop[:, pi].mean(0).max())))
    helps = max(rows, key=lambda r: r[4])
    hurts = max(rows, key=lambda r: r[5])
    PRESENT, ABSENT = INK2, SERIES[7]          # class roles here, not systems
    fig, axs = plt.subplots(2, 1, figsize=(12, 5.6))
    for ax, (v, g, pi, ai, _, _), kind in ((axs[0], helps, "helps"), (axs[1], hurts, "hurts")):
        drop = v["probs"] - g
        if kind == "helps":           # the present class, and the absent class the gate removed most
            c = max(pi, key=lambda i: v["probs"][:, i].mean())
            a = max(ai, key=lambda i: drop[:, i].mean())
            what = f"gate helps: absent {names[a]} is suppressed"
        else:                         # the present class it removed most, and the class the gate favoured
            c = max(pi, key=lambda i: drop[:, i].mean())
            a = max((i for i in range(len(names)) if i != c), key=lambda i: v["gate_video"][i])
            what = (f"gate hurts: one choice per chunk favours {names[a]}, so co-occurring {names[c]} is suppressed"
                    if a in pi else f"gate hurts: the choice question favours absent {names[a]}, "
                                    f"so present {names[c]} is suppressed")
        for seg in gt[v["video_id"]]:
            ax.axvspan(*seg["segment"], color=style.SEQ_BLUE[0], lw=0)
        ax.plot(v["centers"], v["probs"][:, c], color=PRESENT, lw=1.6, label=f"{names[c]} (present), raw")
        ax.plot(v["centers"], g[:, c], color=PRESENT, lw=1.6, ls=":", label=f"{names[c]}, after gate")
        role = "present" if a in pi else "absent"
        ax.plot(v["centers"], v["probs"][:, a], color=ABSENT, lw=1.6, label=f"{names[a]} ({role}), raw")
        same = " (≈ raw, hidden under it)" if np.abs(g[:, a] - v["probs"][:, a]).mean() < 0.02 else ""
        ax.plot(v["centers"], g[:, a], color=ABSENT, lw=1.6, ls=":", label=f"{names[a]}, after gate{same}")
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlim(0, v["duration"])
        ax.set_ylabel("P")
        ax.set_title(f"{what}  ·  {v['video_id']} (shaded: ground truth)", loc="left", fontsize=9.5)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    axs[-1].set_xlabel("time (s)")
    fig.suptitle(f"VideoJev class gate ({spec}): per-candidate probabilities before (solid) and after (dotted)",
                 x=0.01, ha="left", fontsize=10, color=INK2)
    fig.tight_layout()
    style.save(fig, "videojev_gate_timelines_test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["dev", "test", "figures"])
    a = ap.parse_args()
    cfg = load_config("track_b/configs/thumos14_videojev.yaml")
    grid72 = load_config("track_b/configs/thumos14_visual_jev.yaml")["tuning"]["grid"]
    ds = build_dataset(cfg)
    {"dev": cmd_dev, "test": cmd_test, "figures": cmd_figures}[a.stage](cfg, ds, grid72)


if __name__ == "__main__":
    main()
