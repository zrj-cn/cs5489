#!/usr/bin/env python
"""Run a list of shell commands over GPU slots, one command per free slot.

    python scripts/gpu_queue.py jobs.txt --slots 1,1,2,2,3,3 --log-dir runs/logs/q1

Each non-empty, non-# line of the jobs file is one command; `{device}` in it
is replaced by `cuda:0`, and the job runs with CUDA_VISIBLE_DEVICES set to
the slot's GPU. A GPU may appear several times in
--slots to run that many processes on it (one Visual Jev process peaks at
~10.4 GiB, so two fit on a 24 GiB card). Every job's output goes to its own
log file; a summary with exit codes and wall times is printed at the end.
Uses only the standard library.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--slots", required=True, help="comma-separated GPU ids, repeated for >1 job per GPU")
    ap.add_argument("--log-dir", default="runs/logs/queue")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) // 16),
                    help="CPU threads per job (OMP/MKL/OpenBLAS), unless already set")
    a = ap.parse_args()

    jobs = [ln.strip() for ln in Path(a.jobs).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    slots = [s.strip() for s in a.slots.split(",") if s.strip()]
    log_dir = Path(a.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if a.dry_run:
        for j in jobs:
            print(j)
        return 0

    free = list(range(len(slots)))
    running: dict[int, tuple[subprocess.Popen, int, float, object]] = {}
    results = []
    queue = list(enumerate(jobs))
    t_start = time.time()
    while queue or running:
        while queue and free:
            ji, cmd = queue.pop(0)
            si = free.pop(0)
            dev = f"cuda:{slots[si]}"
            # each job sees only its own GPU (as cuda:0); otherwise every process
            # also creates a CUDA context on all other GPUs and they run out of memory
            full = cmd.replace("{device}", "cuda:0")
            fh = open(log_dir / f"job{ji:03d}.log", "w")
            fh.write(f"# slot {si} {dev}\n# {full}\n")
            fh.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=slots[si])
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            # torch/BLAS default to one thread per core in every process; with
            # many processes that oversubscribes the CPU and starves the GPUs
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env.setdefault(var, str(a.threads))
            p = subprocess.Popen(full, shell=True, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running[ji] = (p, si, time.time(), fh)
            print(f"[queue] start job{ji:03d} on {dev}: {full[:160]}", flush=True)
        time.sleep(2)
        for ji in list(running):
            p, si, t0, fh = running[ji]
            if p.poll() is not None:
                fh.close()
                dt = time.time() - t0
                results.append((ji, p.returncode, dt))
                print(f"[queue] done  job{ji:03d} rc={p.returncode} {dt / 60:.1f} min", flush=True)
                free.append(si)
                del running[ji]
    print(f"[queue] all {len(jobs)} jobs finished in {(time.time() - t_start) / 60:.1f} min")
    bad = [r for r in results if r[1] != 0]
    for ji, rc, _ in sorted(bad):
        print(f"[queue] FAILED job{ji:03d} rc={rc}: see {log_dir / f'job{ji:03d}.log'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
