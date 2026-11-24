"""Clean per-sheet cost of each design, one process on an otherwise idle GPU.

    CUDA_VISIBLE_DEVICES=1 python -m trackb.analysis.cost_bench --n 30

Throughput numbers logged during the experiments were measured with two
processes per GPU and so are not comparable between runs; this benchmark is.
For each design it builds `n` real dev sheets, warms up, and times
`backend.score` (20 questions, shared-prefix batch), reporting the visual
token count, seconds per sheet and peak GPU memory.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from ..backends import build_backend
from ..config import load_config
from ..data import build_dataset
from ..io_utils import write_json
from ..pipeline import TrackBPipeline
from .style import TAB_DIR

DESIGNS = {
    "rec 9 frames (3x3), full res.": ["recognition.n_frames=9"],
    "rec 1 frame": ["recognition.n_frames=1", "recognition.contact_sheet.rows=1", "recognition.contact_sheet.cols=1"],
    "rec 4 frames (2x2)": ["recognition.n_frames=4", "recognition.contact_sheet.rows=2",
                           "recognition.contact_sheet.cols=2"],
    "rec 16 frames (4x4)": ["recognition.n_frames=16", "recognition.contact_sheet.rows=4",
                            "recognition.contact_sheet.cols=4"],
    "rec 9 frames at 200k px": ["visual_jev.enforce_max_pixels=true", "visual_jev.max_pixels=200704"],
    "rec 9 frames at 100k px": ["visual_jev.enforce_max_pixels=true", "visual_jev.max_pixels=100352"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    out = {}
    for name, sets in DESIGNS.items():
        cfg = load_config(a.config, [f"visual_jev.device={a.device}"] + sets)
        ds = build_dataset(cfg)
        be = build_backend(cfg)
        pipe = TrackBPipeline(cfg, be, ds)
        samples = ds.segments(ds.split("dev"))[:: max(1, 538 // a.n)][: a.n]
        reqs = []
        for s in samples:
            r = ds.open(s.video_id, cfg["video"])
            reqs.append(pipe.recognition_requests(s, r))
            r.close()
        torch = be.torch
        be.score(reqs[0])
        torch.cuda.reset_peak_memory_stats(be.device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lat = [be.score(q).latency_s for q in reqs]
        wall = time.perf_counter() - t0
        g = be.model.prepare_group(reqs[0].image.convert("RGB"),
                                   [{"qtype": "choice", "instruction": "x", "candidates": ["yes", "no"]}],
                                   shared_context=reqs[0].shared_context)
        n_vis = int((g.prefix_ids == g.image_token_id).sum())
        out[name] = {"sheet_px": list(reqs[0].image.size), "visual_tokens": n_vis,
                     "s_per_sheet": float(np.median(lat)), "sheets_per_s": len(reqs) / wall,
                     "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated(be.device) / 2 ** 30, 2)}
        print(name, out[name], flush=True)
        del be, pipe
        torch.cuda.empty_cache()
    out["_note"] = ("one process, otherwise idle RTX 3090, bf16, 20 class questions per sheet, "
                    "prefix-shared batch; detection sheets have the 3x3 layout of 'rec 9 frames'")
    write_json(TAB_DIR / "cost_bench.json", out)


if __name__ == "__main__":
    main()
