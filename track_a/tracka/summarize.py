"""Aggregate Track A eval JSONs over seeds.

    python -m tracka.summarize                       # dev, last epoch of every run
    python -m tracka.summarize --split test
    python -m tracka.summarize --curves              # dev mAP vs epoch (from --eval-every runs)

A "setting" is a run directory runs/tracka/<config>[_<tag>]; its seeds are the
seed*/ subdirectories. Writes results/tracka/summary_<split>.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .paths import RESULTS, RUNS


def collect(runs: Path, split: str, epoch: int | None = None):
    if not runs.is_dir():
        raise SystemExit(f"{runs} does not exist: train and evaluate some runs first (python -m tracka.run ...)")
    out = {}
    for setting in sorted(p for p in runs.iterdir() if p.is_dir()):
        evals = []
        for sd in sorted(setting.glob("seed*")):
            files = sorted(sd.glob(f"eval_{split}_ep*.json"))
            if epoch is not None:
                files = [f for f in files if f.stem.endswith(f"ep{epoch:03d}")]
            if files:
                evals.append(json.loads(files[-1].read_text()))
        if evals:
            out[setting.name] = evals
    return out


def summarize(runs=RUNS, split="dev", epoch=None, out=RESULTS):
    data = collect(Path(runs), split, epoch)
    rows = []
    for name, ev in data.items():
        m = np.array([e["mAP"] for e in ev]) * 100
        avg = np.array([e["avg_mAP"] for e in ev]) * 100
        rows.append({
            "setting": name, "n_seeds": len(ev), "seeds": [e.get("seed") for e in ev],
            "epochs": sorted({e.get("epoch") for e in ev}),
            "avg_mAP_mean": float(avg.mean()), "avg_mAP_std": float(avg.std(ddof=1)) if len(ev) > 1 else 0.0,
            "mAP_mean": m.mean(0).tolist(), "mAP_std": (m.std(0, ddof=1) if len(ev) > 1 else 0 * m[0]).tolist(),
            "tiou": ev[0]["tiou_thresholds"], "params": ev[0]["params"],
            "aux_branch": ev[0].get("aux_branch"),
            "per_class_AP_avg": {c: float(np.mean([np.mean(e["per_class_AP"][c]) for e in ev]) * 100)
                                 for c in ev[0]["per_class_AP"]},
        })
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{split}.json").write_text(json.dumps(rows, indent=1))
    lines = [f"| setting | seeds | params | " + " | ".join(f"mAP@{t:.1f}" for t in rows[0]["tiou"]) +
             " | avg mAP |", "|---|---|---|" + "---|" * (len(rows[0]["tiou"]) + 1)] if rows else []
    for r in rows:
        lines.append(f"| {r['setting']} | {r['n_seeds']} | {r['params']['total'] / 1e6:.2f}M | " +
                     " | ".join(f"{a:.2f}±{s:.2f}" for a, s in zip(r["mAP_mean"], r["mAP_std"])) +
                     f" | **{r['avg_mAP_mean']:.2f}±{r['avg_mAP_std']:.2f}** |")
    (out / f"summary_{split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rows


def curves(runs=RUNS):
    for setting in sorted(p for p in Path(runs).iterdir() if p.is_dir()):
        per_seed = []
        for sd in sorted(setting.glob("seed*")):
            log = sd / "train_log.jsonl"
            if log.exists():
                recs = [json.loads(l) for l in log.read_text().splitlines()]
                per_seed.append({r["epoch"]: r["dev_avg_mAP"] for r in recs if "dev_avg_mAP" in r})
        if not per_seed or not per_seed[0]:
            continue
        eps = sorted(set.intersection(*(set(d) for d in per_seed)))
        print(f"{setting.name:28s} " + "  ".join(
            f"ep{e}:{100 * np.mean([d[e] for d in per_seed]):.2f}" for e in eps))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--curves", action="store_true")
    a = ap.parse_args(argv)
    if a.curves:
        curves(a.runs)
    else:
        summarize(a.runs, a.split, a.epoch)


if __name__ == "__main__":
    main()
