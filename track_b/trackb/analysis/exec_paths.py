"""Shared-question execution check (needs the GPU model environment).

    python -m trackb.analysis.exec_paths --n 40 --device cuda:0

The 20 class questions about one contact sheet share the image and context.
Upstream Visual Jev offers several execution paths that should give the same
P(yes) and differ only in cost:
  prefix_share_batch  image + context prefilled once, 20 suffixes in one batch (used)
  vision_cache_batch  vision encoded once, full sequences batched
  independent_batch   nothing shared, 20 full sequences batched
  independent         nothing shared, one question at a time
This measures latency per sheet and the largest P(yes) difference to the
`independent` reference on real dev detection sheets.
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
from ..windows import make_windows
from ..contact_sheet import build_contact_sheet
from ..backends.base import DecisionRequest
from .style import TAB_DIR

PATHS = ["prefix_share_batch", "vision_cache_batch", "independent_batch", "independent"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="track_b/configs/thumos14_visual_jev.yaml")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--span", type=float, default=8.0)
    a = ap.parse_args()
    cfg = load_config(a.config, [f"visual_jev.device={a.device}", f"detection.span_s={a.span}"])
    ds = build_dataset(cfg)
    be = build_backend(cfg)
    pipe = TrackBPipeline(cfg, be, ds)
    d = cfg["detection"]
    reqs = []
    rng = np.random.default_rng(0)
    for vid in ds.split("dev")[:8]:
        reader = ds.open(vid, cfg["video"])
        ws = make_windows(reader.info.duration, 1.0, a.span, int(d["n_frames"]))
        for w in [ws[i] for i in rng.choice(len(ws), a.n // 8, replace=False)]:
            fr, at = reader.get_frames(w.frame_times)
            sheet, meta = build_contact_sheet(fr, at, pipe.sheet_det, w.center_frame, time_origin=w.center)
            ctx = pipe.qset.context("detection", n_frames=len(fr), rows=meta.rows, cols=meta.cols, span=a.span,
                                    center_index=w.center_frame + 1, center_time=w.center)
            reqs.append(DecisionRequest(f"{vid}@{w.center}", sheet, ctx, pipe.qset.questions("detection"),
                                        {"sheet": meta}))
        reader.close()
    torch = be.torch
    out = {}
    ref = None
    for path in reversed(PATHS):            # reference (independent) first
        be._run = getattr(be.model, {"prefix_share_batch": "run_prefix_share_batch",
                                     "vision_cache_batch": "run_vision_cache_batch",
                                     "independent_batch": "run_independent_batch",
                                     "independent": "run_independent"}[path])
        be.score(reqs[0])                   # warm-up
        torch.cuda.reset_peak_memory_stats(be.device)
        P, lat = [], []
        for r in reqs:
            res = be.score(r)
            P.append(res.p_yes)
            lat.append(res.latency_s)
        P = np.array(P)
        if ref is None:
            ref = P
        out[path] = {"median_s_per_sheet": float(np.median(lat)), "mean_s_per_sheet": float(np.mean(lat)),
                     "ms_per_question": float(np.median(lat) / P.shape[1] * 1000),
                     "max_abs_diff_vs_independent": float(np.abs(P - ref).max()),
                     "argmax_agreement_vs_independent": float((P.argmax(1) == ref.argmax(1)).mean()),
                     "peak_gpu_mem_gib": round(torch.cuda.max_memory_allocated(be.device) / 2 ** 30, 2)}
        print(path, out[path], flush=True)
    out["n_sheets"] = len(reqs)
    out["n_questions"] = int(ref.shape[1])
    write_json(TAB_DIR / "exec_paths.json", out)


if __name__ == "__main__":
    main()
