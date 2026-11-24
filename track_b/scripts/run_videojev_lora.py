#!/usr/bin/env python
"""Unattended LoRA pipeline for VideoJev on THUMOS14 (restartable; every step skips finished work).

  1. train      torchrun over the free GPUs -> runs/videojev_lora/<name>/epoch{n}/lora.pt
  2. dev grid   for every epoch x chunk length: score the 40 dev videos, tune the aggregation on dev
                (5-fold video-grouped CV mAP is the selection criterion, as for the other systems)
  3. select     the (epoch, chunk) with the best dev CV mAP
  4. test       the selected model is scored on the 213 test videos ONCE and evaluated with the
                dev-selected aggregation. Test is never used for a choice.

    nohup .venv-videojev/bin/python track_b/scripts/run_videojev_lora.py --name r16 > runs/logs/lora_r16.log 2>&1 &

Progress: <out>/PIPELINE.log (one line per step). Finished: <out>/PIPELINE_DONE (or PIPELINE_FAILED).
Result: <out>/FINAL.json. Training loss: <out>/train_log.jsonl.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]   # repository root (this file: track_b/scripts/)
# child processes run `python -m trackb...` from ROOT
os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "track_b"), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)
PY = str(ROOT / ".venv-videojev" / "bin" / "python")
CFG = "track_b/configs/thumos14_videojev_lora.yaml"
BASELINES = {"VideoJev, zero-shot": 0.158, "VideoJev + class gate, zero-shot": 0.235,
             "Visual Jev + heads": 0.194}


def sh(cmd: list[str], log: Path, env: dict | None = None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as fh:
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})})
    if r.returncode:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd[:6])} ... see {log}")


class Pipe:
    def __init__(self, a):
        self.a = a
        self.out = ROOT / "runs" / "videojev_lora" / a.name
        self.out.mkdir(parents=True, exist_ok=True)
        self.gpus = [g for g in a.gpus.split(",") if g]
        self.t0 = time.time()

    def say(self, msg: str) -> None:
        line = f"[{(time.time() - self.t0) / 60:7.1f} min] {msg}"
        print(line, flush=True)
        with (self.out / "PIPELINE.log").open("a") as f:
            f.write(line + "\n")

    # ------------------------------------------------------------------ #
    def train(self) -> None:
        if (self.out / "TRAINING_DONE").exists():
            return self.say("training already done")
        a = self.a
        self.say(f"training: {a.epochs} epochs, clip {a.clip_s}s, rank {a.rank}, lr {a.lr}, GPUs {','.join(self.gpus)}")
        cmd = [str(ROOT / ".venv-videojev" / "bin" / "torchrun"), "--standalone", f"--nproc-per-node={len(self.gpus)}",
               "-m", "trackb.finetune.videojev_lora", "train", "--out", str(self.out), "--epochs", str(a.epochs),
               "--clip-s", str(a.clip_s), "--rank", str(a.rank), "--alpha", str(2 * a.rank), "--lr", str(a.lr),
               "--head-lr", str(a.head_lr), "--accum", str(a.accum), "--seed", str(a.seed)]
        sh(cmd, self.out / "train.log", {"CUDA_VISIBLE_DEVICES": ",".join(self.gpus), "OMP_NUM_THREADS": "4"})
        if not (self.out / "TRAINING_DONE").exists():
            raise RuntimeError("training finished without TRAINING_DONE")
        self.say("training done")

    # ------------------------------------------------------------------ #
    def ev_dir(self, epoch: int, chunk: int) -> Path:
        return self.out / "eval" / f"e{epoch}_c{chunk}"

    def overrides(self, epoch: int, chunk: int) -> list[str]:
        ck = self.out / f"epoch{epoch}" / "lora.pt"
        return ["--set", f"videojev.lora_path={ck}", "--set", f"videojev.chunk_s={chunk}",
                "--set", f"run.out_dir={self.ev_dir(epoch, chunk)}"]

    def score(self, epoch: int, chunk: int, split: str) -> None:
        d = self.ev_dir(epoch, chunk)
        n = len(self.gpus)
        flag = ["--allow-test"] if split == "test" else []
        jobs = d / f"jobs_{split}.txt"
        d.mkdir(parents=True, exist_ok=True)
        jobs.write_text("\n".join(
            " ".join([PY, "-m", "trackb", "score-videos", "--config", CFG, "--split", split, *flag,
                      "--shard", f"{k}/{n}", "--set", "videojev.device={device}", *self.overrides(epoch, chunk)])
            for k in range(n)) + "\n")
        sh([sys.executable, "scripts/gpu_queue.py", str(jobs), "--slots", ",".join(self.gpus),
            "--log-dir", str(d / f"logs_{split}")], d / f"queue_{split}.log")

    def link_gate(self, epoch: int, chunk: int) -> Path:
        sd = [p for p in (self.ev_dir(epoch, chunk) / "scores").iterdir() if p.is_dir()]
        if len(sd) != 1:
            raise RuntimeError(f"expected one score cache in {self.ev_dir(epoch, chunk)}/scores, found {sd}")
        base = sorted(glob.glob(str(ROOT / "runs/thumos14_videojev/scores/videojev_4b_local_*/gate_*")))
        if len(base) != 1:
            raise RuntimeError(f"expected one base gate cache, found {base}")
        link = sd[0] / Path(base[0]).name
        if not link.exists():
            link.symlink_to(base[0])
        return sd[0]

    def dev_eval(self, epoch: int, chunk: int) -> dict:
        d = self.ev_dir(epoch, chunk)
        res = d / "dev_result.json"
        if res.exists():
            return json.loads(res.read_text())
        t = time.time()
        self.score(epoch, chunk, "dev")
        sdir = self.link_gate(epoch, chunk)
        base = [PY, "-m", "trackb"]
        common = ["--config", CFG, "--split", "dev", "--scores-dir", str(sdir), *self.overrides(epoch, chunk)]
        sh([*base, "tune", *common, "--cv", "5"], d / "tune.log")
        cv = json.loads((d / "tuning_cv5_dev.json").read_text())
        tuned = json.loads((d / "tuned_aggregation.json").read_text())
        out = {"epoch": epoch, "chunk_s": chunk, "dev_cv_average_mAP": cv["oof"]["average_mAP"],
               "dev_cv_mAP": cv["oof"]["mAP"], "dev_in_sample_best": tuned["top"][0]["average_mAP"],
               "aggregation": tuned["params"], "minutes": round((time.time() - t) / 60, 1)}
        res.write_text(json.dumps(out, indent=1))
        self.say(f"dev epoch {epoch} chunk {chunk}s: CV mAP {out['dev_cv_average_mAP']:.4f} ({out['minutes']} min)")
        return out

    def test_eval(self, best: dict) -> dict:
        e, c = best["epoch"], best["chunk_s"]
        d = self.ev_dir(e, c)
        res = d / "test_result.json"
        if res.exists():
            return json.loads(res.read_text())
        self.say(f"test (once): epoch {e}, chunk {c}s, aggregation selected on dev")
        self.score(e, c, "test")
        sdir = self.link_gate(e, c)
        sh([PY, "-m", "trackb", "detect", "--config", CFG, "--split", "test", "--allow-test",
            "--scores-dir", str(sdir), *self.overrides(e, c)], d / "detect_test.log")
        m = json.loads(next(d.glob("detection_test_*_metrics.json")).read_text())
        out = {"epoch": e, "chunk_s": c, "test_mAP": m["mAP"], "test_average_mAP": m["average_mAP"],
               "aggregation": m["aggregation"], "per_class_AP": m["per_class_AP"]}
        res.write_text(json.dumps(out, indent=1))
        return out

    def run(self) -> None:
        a = self.a
        self.train()
        epochs = sorted(int(p.name[5:]) for p in self.out.glob("epoch*") if (p / "lora.pt").exists())
        grid = [self.dev_eval(e, c) for e in epochs for c in a.chunks]
        (self.out / "dev_grid.json").write_text(json.dumps(grid, indent=1))
        best = max(grid, key=lambda r: r["dev_cv_average_mAP"])
        (self.out / "selected.json").write_text(json.dumps(best, indent=1))
        self.say(f"selected on dev: epoch {best['epoch']}, chunk {best['chunk_s']}s "
                 f"(CV mAP {best['dev_cv_average_mAP']:.4f})")
        test = self.test_eval(best)
        final = {"name": a.name, "settings": vars(a), "selected": best, "dev_grid": grid, "test": test,
                 "published_zero_shot_reference": BASELINES,
                 "total_minutes": round((time.time() - self.t0) / 60, 1)}
        (self.out / "FINAL.json").write_text(json.dumps(final, indent=1))
        self.say(f"TEST average mAP {test['test_average_mAP']:.4f}  {test['test_mAP']}")
        (self.out / "PIPELINE_DONE").write_text("ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--gpus", default="1,2,3,4,5,6")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--clip-s", type=float, default=40.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunks", type=int, nargs="+", default=[120, 60])
    a = ap.parse_args()
    p = Pipe(a)
    try:
        p.run()
    except Exception:
        (p.out / "PIPELINE_FAILED").write_text(traceback.format_exc())
        p.say("FAILED: " + traceback.format_exc().strip().splitlines()[-1])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
