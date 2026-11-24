"""Command-line entry point:  python -m trackb <command> [options]

  smoke                synthetic end-to-end check with the MOCK backend (no weights, no data)
  check-assets         report which models / data / credentials / packages are available
  make-splits          write the video-level train/dev split of the THUMOS14 train pool
  recognize            classify annotated segments (boundaries supplied) -> accuracy
  score-videos         slide windows over full videos and cache per-window class scores
  score-gate           VideoJev: cache a per-chunk "which action?" class gate (optional, for aggregation)
  tune                 grid-search aggregation settings on dev-video score caches
  detect               aggregate cached scores into detections (+ mAP when GT exists)
  evaluate-recognition / evaluate-detection   score existing prediction files
  api-dry-run          build one Jev API request from a synthetic sheet; nothing is sent
  api-test             send ONE small request to the Jev API (uses credits; needs a key)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .config import TRACK_ROOT, load_config, resolve_path


def _cfg(args) -> dict:
    return load_config(args.config, args.set)


def _guard_split(split: str, allow_test: bool) -> None:
    if split == "test" and not allow_test:
        sys.exit("Refusing to run on the held-out test split without --allow-test. "
                 "Select settings on `dev` first; use test only for the final evaluation.")


def _out_dir(cfg: dict) -> Path:
    d = resolve_path(cfg["run"]["out_dir"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _banner(cfg: dict, backend) -> None:
    if getattr(backend, "is_mock", False):
        print("=" * 78)
        print(" MOCK BACKEND - synthetic verification only. Scores come from a colour")
        print(" oracle, not from Visual Jev or the Jev API. Not a benchmark result.")
        print("=" * 78, flush=True)


def _select_videos(ds, split: str, limit: int | None, videos: list[str] | None,
                   shard: str | None = None) -> list[str]:
    ids = ds.split(split)
    if videos:
        unknown = set(videos) - set(ids)
        if unknown:
            sys.exit(f"videos not in split {split}: {sorted(unknown)[:5]}")
        ids = [v for v in ids if v in set(videos)]
    ids = ids[:limit] if limit else ids
    if shard:                       # "k/n": every n-th video starting at k (for one process per GPU)
        k, n = (int(x) for x in shard.split("/"))
        if not 0 <= k < n:
            sys.exit(f"--shard must be k/n with 0 <= k < n, got {shard}")
        ids = ids[k::n]
    return ids


# --------------------------------------------------------------------------- #
def cmd_recognize(args) -> None:
    from .backends import build_backend
    from .data import build_dataset
    from .evaluation import recognition_metrics, topk_accuracy
    from .io_utils import write_json
    from .pipeline import TrackBPipeline

    cfg = _cfg(args)
    _guard_split(args.split, args.allow_test)
    ds = build_dataset(cfg)
    vids = _select_videos(ds, args.split, None, args.videos, args.shard)
    samples = ds.segments(vids)
    if args.per_class:
        seen: dict[str, int] = {}
        keep = []
        for smp in samples:                      # deterministic: first N per class in video order
            if seen.get(smp.label, 0) < args.per_class:
                seen[smp.label] = seen.get(smp.label, 0) + 1
                keep.append(smp)
        samples = keep
    if args.limit:
        samples = samples[: args.limit]
    backend = build_backend(cfg)
    _banner(cfg, backend)
    pipe = TrackBPipeline(cfg, backend, ds)
    out = _out_dir(cfg)
    t0 = time.perf_counter()
    tag = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
    rows = pipe.run_recognition(samples, out / f"recognition_{args.split}_{backend.name}{tag}.jsonl")
    wanted = {s.sample_id for s in samples}
    rows = [r for r in rows if r["sample_id"] in wanted]
    m = recognition_metrics([r["label_index"] for r in rows], [r["pred_index"] for r in rows],
                            ds.class_names)
    m["top3_accuracy"] = topk_accuracy([r["label_index"] for r in rows],
                                       np.array([r["p_yes"] for r in rows]), 3) if rows else float("nan")
    m.update({"split": args.split, "backend": backend.name, "backend_settings": backend.describe(),
              "backend_stats": backend.stats(), "wall_s": round(time.perf_counter() - t0, 1),
              "mock": bool(getattr(backend, "is_mock", False))})
    path = write_json(out / f"recognition_{args.split}_{backend.name}{tag}_metrics.json", m)
    print(f"[recognition] {m['n']} segments  accuracy={m['accuracy']:.4f}  "
          f"mean-class-acc={m.get('mean_class_accuracy', float('nan')):.4f}  -> {path}")
    backend.close()


def cmd_score_videos(args) -> None:
    from .backends import build_backend
    from .data import build_dataset
    from .io_utils import write_json
    from .pipeline import TrackBPipeline

    cfg = _cfg(args)
    _guard_split(args.split, args.allow_test)
    ds = build_dataset(cfg)
    vids = _select_videos(ds, args.split, args.limit, args.videos, args.shard)
    backend = build_backend(cfg)
    _banner(cfg, backend)
    pipe = TrackBPipeline(cfg, backend, ds)
    t0 = time.perf_counter()
    pipe.score_videos(vids, overwrite=args.overwrite)
    summ = {"split": args.split, "n_videos": len(vids), "scores_dir": str(pipe.scores_dir()),
            "backend": backend.name, "backend_settings": backend.describe(),
            "backend_stats": backend.stats(), "wall_s": round(time.perf_counter() - t0, 1)}
    tag = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
    write_json(_out_dir(cfg) / f"score_videos_{args.split}_{backend.name}{tag}_summary.json", summ)
    print(json.dumps(summ, indent=1, default=str))
    backend.close()


def cmd_score_gate(args) -> None:
    from .backends import build_backend
    from .data import build_dataset
    from .io_utils import write_json
    from .pipeline import TrackBPipeline

    cfg = _cfg(args)
    _guard_split(args.split, args.allow_test)
    ds = build_dataset(cfg)
    vids = _select_videos(ds, args.split, args.limit, args.videos, args.shard)
    backend = build_backend(cfg)
    if not hasattr(backend, "score_video_gate"):
        sys.exit(f"backend {backend.name} has no class gate (score_video_gate)")
    pipe = TrackBPipeline(cfg, backend, ds)
    t0 = time.perf_counter()
    print(f"[gate] {len(vids)} videos -> {pipe.gate_dir()}", flush=True)
    for v in vids:
        pipe.score_gate(v, overwrite=args.overwrite)
    summ = {"split": args.split, "n_videos": len(vids), "gate_dir": str(pipe.gate_dir()),
            "backend": backend.name, "backend_settings": backend.describe(),
            "backend_stats": backend.stats(), "wall_s": round(time.perf_counter() - t0, 1)}
    tag = f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""
    write_json(_out_dir(cfg) / f"score_gate_{args.split}_{backend.name}{tag}_summary.json", summ)
    print(json.dumps(summ, indent=1, default=str))
    backend.close()


def _scores_dir_for(cfg: dict, args) -> Path:
    if getattr(args, "scores_dir", None):
        return resolve_path(args.scores_dir)
    return _cache_pipeline(cfg).scores_dir()


def _gate_dir_for(cfg: dict, args) -> Path:
    if getattr(args, "scores_dir", None):
        sdir = resolve_path(args.scores_dir)
        cands = sorted(p for p in sdir.glob("gate_*") if p.is_dir())
        if len(cands) != 1:
            sys.exit(f"expected one gate_* cache under {sdir}, found {[c.name for c in cands]}")
        return cands[0]
    return _cache_pipeline(cfg).gate_dir()


def _uses_gate(params: list[dict]) -> bool:
    return any(p.get("gate", "none") != "none" for p in params)


def _cache_pipeline(cfg: dict):
    # the cache key depends on backend settings; derive it without loading models
    from .pipeline import TrackBPipeline

    class _Desc:   # stand-in exposing only what the cache key needs
        def __init__(self, cfg):
            self.cfg = cfg
            t = cfg["backend"]["type"]
            if t == "mock":
                from .backends.mock import MockColorBackend
                b = MockColorBackend(**cfg["backend"].get("mock", {}))
                self.name, self._d = b.name, b.describe()
            elif t == "jev_api":
                from .backends.jev_api import JevAPIBackend
                b = JevAPIBackend(cfg.get("api", {}), require_key=False)
                self.name, self._d = b.name, b.describe()
            elif t == "videojev":
                from .backends.videojev import check_local_assets, describe_settings
                vc = cfg.get("videojev", {})
                self._d = describe_settings(vc, check_local_assets(vc))
                self.name = self._d["name"]
            else:
                from .backends.visual_jev import check_local_assets, describe_settings
                vj = dict(cfg.get("visual_jev", {}))
                if t == "qwen_base":
                    vj["adapter_path"] = None
                self._d = describe_settings(vj, check_local_assets(vj))
                self.name = self._d["name"]

        def describe(self):
            return self._d

    from .data import build_dataset
    return TrackBPipeline(cfg, _Desc(cfg), build_dataset(cfg))


def cmd_tune(args) -> None:
    from .data import build_dataset
    from .io_utils import write_json
    from .tuning import grid_search, load_scores_for

    cfg = _cfg(args)
    if args.split == "test":
        sys.exit("Tuning on the test split is not allowed.")
    ds = build_dataset(cfg)
    vids = ds.split(args.split)
    sdir = _scores_dir_for(cfg, args)
    scores = load_scores_for(vids, sdir)
    tcfg = cfg.get("tuning", {})
    if _uses_gate([{"gate": g} for g in tcfg.get("grid", {}).get("gate", [])] + [cfg.get("aggregation", {})]):
        from .tuning import attach_gates
        attach_gates(scores, _gate_dir_for(cfg, args))
    tious = cfg.get("evaluation", {}).get("tious", [0.3, 0.4, 0.5, 0.6, 0.7])
    if args.cv:
        from .tuning import cv_grid_search
        res = cv_grid_search(scores, ds.ground_truth(vids), ds.class_names, cfg.get("aggregation", {}),
                             tcfg.get("grid", {}), tious, tcfg.get("objective", "average_mAP"), k=args.cv)
        res.update({"split": args.split, "scores_dir": str(sdir)})
        p = write_json(_out_dir(cfg) / f"tuning_cv{args.cv}_{args.split}.json", res)
        print(f"[tune] {args.cv}-fold video-grouped CV on {len(vids)} {args.split} videos: out-of-fold "
              f"average mAP {res['oof']['average_mAP']:.4f} (fold mean {res['fold_mean']:.4f} "
              f"+- {res['fold_std']:.4f}) -> {p}")
    best, table = grid_search(scores, ds.ground_truth(vids), ds.class_names, cfg.get("aggregation", {}),
                              tcfg.get("grid", {}), cfg.get("evaluation", {}).get("tious", [0.3, 0.4, 0.5, 0.6, 0.7]),
                              tcfg.get("objective", "average_mAP"))
    out = _out_dir(cfg)
    write_json(out / "tuning_table.json", table)
    path = write_json(out / "tuned_aggregation.json", {"selected_on": args.split, "scores_dir": str(sdir),
                                                       "params": best, "top": table[:5]})
    print(f"[tune] {len(table)} settings on {len(vids)} {args.split} videos; best "
          f"{table[0][tcfg.get('objective', 'average_mAP')]:.4f} with {table[0]['params']} -> {path}")


def cmd_detect(args) -> None:
    from .aggregation import AggregationParams
    from .data import build_dataset
    from .evaluation import detection_map
    from .io_utils import detections_file, read_json, write_detections_csv, write_json
    from .tuning import detections_from_scores, load_scores_for

    cfg = _cfg(args)
    _guard_split(args.split, args.allow_test)
    ds = build_dataset(cfg)
    vids = _select_videos(ds, args.split, args.limit, args.videos)
    out = _out_dir(cfg)
    if args.params:
        pdict, src = read_json(resolve_path(args.params))["params"], args.params
    elif (out / "tuned_aggregation.json").exists() and not args.config_params:
        pdict, src = read_json(out / "tuned_aggregation.json")["params"], str(out / "tuned_aggregation.json")
    else:
        pdict, src = cfg.get("aggregation", {}), "config:aggregation"
    print(f"[detect] aggregation settings from {src}")
    params = AggregationParams.from_dict(pdict)
    sdir = _scores_dir_for(cfg, args)
    scores = load_scores_for(vids, sdir)
    if params.gate != "none":
        from .tuning import attach_gates
        attach_gates(scores, _gate_dir_for(cfg, args))
    results = detections_from_scores(scores, params)
    backend = scores[0]["backend"] if scores else "unknown"
    meta = {"split": args.split, "scores_dir": str(sdir), "aggregation": params.to_dict(),
            "aggregation_source": src, "backend": backend,
            "note": "detections use full-video sliding windows only; no ground-truth boundaries"}
    p = write_json(out / f"detections_{args.split}_{backend}.json", detections_file(results, meta))
    write_detections_csv(out / f"detections_{args.split}_{backend}.csv", results)
    n = sum(len(v) for v in results.values())
    print(f"[detect] {n} detections over {len(vids)} videos -> {p}")
    gt = ds.ground_truth(vids)
    if any(gt.values()):
        m = detection_map(gt, results, ds.class_names, cfg.get("evaluation", {}).get("tious", [0.3, 0.4, 0.5, 0.6, 0.7]))
        m.update(meta)
        mp = write_json(out / f"detection_{args.split}_{backend}_metrics.json", m)
        print("[detect] mAP@tIoU " + "  ".join(f"{k}:{v:.4f}" for k, v in m["mAP"].items())
              + f"  avg:{m['average_mAP']:.4f}  -> {mp}")


def cmd_evaluate_recognition(args) -> None:
    from .evaluation import recognition_metrics
    from .io_utils import read_jsonl

    cfg = _cfg(args)
    rows = read_jsonl(Path(args.pred))
    names = list(cfg["questions"]["classes"])
    m = recognition_metrics([r["label_index"] for r in rows], [r["pred_index"] for r in rows], names)
    print(json.dumps({k: m[k] for k in ("n", "accuracy", "mean_class_accuracy")}, indent=1))


def cmd_evaluate_detection(args) -> None:
    from .data import build_dataset
    from .evaluation import detection_map
    from .io_utils import read_json

    cfg = _cfg(args)
    _guard_split(args.split, args.allow_test)
    ds = build_dataset(cfg)
    vids = ds.split(args.split)
    pred = read_json(Path(args.pred))["results"]
    m = detection_map(ds.ground_truth(vids), pred, ds.class_names,
                      cfg.get("evaluation", {}).get("tious", [0.3, 0.4, 0.5, 0.6, 0.7]))
    print(json.dumps({k: m[k] for k in ("mAP", "average_mAP", "n_videos", "n_gt", "n_pred")}, indent=1))


def cmd_make_splits(args) -> None:
    from .data import build_dataset

    cfg = _cfg(args)
    ds = build_dataset(cfg)
    if not hasattr(ds, "write_splits"):
        sys.exit("make-splits applies to THUMOS14 only")
    p = ds.write_splits()
    print(f"wrote {p}: " + ", ".join(f"{k}={len(v)}" for k, v in ds.splits.items()))


def cmd_check_assets(args) -> None:
    from .assets import check_assets
    ok = check_assets(_cfg(args))
    sys.exit(0 if ok else 1)


def _synthetic_request(cfg: dict):
    """One detection-style request built from a synthetic video (no data needed)."""
    from .backends.base import DecisionRequest
    from .contact_sheet import SheetSpec, build_contact_sheet
    from .data.synthetic import synthetic_palette
    from .questions import QuestionSet
    from .video import SyntheticVideo
    from .windows import make_windows

    qs = QuestionSet(cfg["questions"])
    names = qs.class_names[:10]
    sv = SyntheticVideo("api_probe", 30.0, [(names[0], 10.0, 20.0)], synthetic_palette(names))
    d = cfg.get("detection", {})
    w = [w for w in make_windows(30.0, 1.0, float(d.get("span_s", 8.0)), int(d.get("n_frames", 9)))
         if w.center > 15][0]
    frames, ts = sv.get_frames(w.frame_times)
    sheet, meta = build_contact_sheet(frames, ts, SheetSpec.from_dict(d.get("contact_sheet")), w.center_frame)
    ctx = qs.context("detection", n_frames=len(frames), rows=meta.rows, cols=meta.cols,
                     span=float(d.get("span_s", 8.0)), center_index=w.center_frame + 1, center_time=w.center)
    return DecisionRequest("api_probe", sheet, ctx, qs.questions("detection"), {"sheet": meta})


def cmd_api_dry_run(args) -> None:
    from .backends.jev_api import JevAPIBackend
    from .io_utils import write_json

    cfg = _cfg(args)
    be = JevAPIBackend(cfg.get("api", {}), require_key=False)
    req = _synthetic_request(cfg)
    img, fmt = be.encode_image(req.image)
    body, ref = be.build_body(req, img, fmt)
    out = _out_dir(cfg) / "api_dry_run"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"contact_sheet.{fmt}").write_bytes(img)
    preview = json.loads(json.dumps(body))
    for a in preview["assets"].values():
        if "data_base64" in a:
            a["data_base64"] = a["data_base64"][:40] + f"...<{len(a['data_base64'])} chars>"
    write_json(out / "request_body.json", preview)
    hdrs = {k: ("Bearer <hidden>" if k == "Authorization" else v) for k, v in be.headers().items()}
    write_json(out / "request_headers.json", hdrs)
    print(f"[api-dry-run] NOT sent. {len(body['questions'])} noul questions, image {req.image.size} "
          f"{fmt} {len(img) / 1024:.0f} KiB, transport={be.transport}, model={be.model} -> {out}")


def cmd_api_test(args) -> None:
    from .backends.jev_api import JevAPIBackend

    cfg = _cfg(args)
    be = JevAPIBackend(cfg.get("api", {}))
    print(f"[api-test] key loaded from {be._key.source.split(':')[0]}; sending one request to {be.endpoint}")
    req = _synthetic_request(cfg)
    res = be.score(req)
    top = np.argsort(-res.p_yes)[:5]
    for i in top:
        print(f"  {req.questions[i].qid:28s} P(yes)={res.p_yes[i]:.3f}")
    print(f"  latency {res.latency_s:.2f}s  model={res.extra.get('model')}  usage={res.extra.get('usage')}")
    print("  (synthetic colour-coded probe image: these numbers only show the API path works)")


def cmd_smoke(args) -> None:
    from .smoke import run_smoke
    ok = run_smoke(args)
    sys.exit(0 if ok else 1)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m trackb", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, split=True):
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set detection.stride_s=0.5")
        if split:
            p.add_argument("--split", default="dev", help="train | dev | trainval | test")
            p.add_argument("--allow-test", action="store_true", help="permit the held-out test split")
        return p

    p = sub.add_parser("smoke", help="synthetic end-to-end verification with the mock backend")
    p.add_argument("--config", default=str(TRACK_ROOT / "configs" / "smoke_mock.yaml"))
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--no-mp4", action="store_true", help="skip the ffmpeg encode/decode round trip")
    p.set_defaults(fn=cmd_smoke)

    p = common(sub.add_parser("check-assets"), split=False); p.set_defaults(fn=cmd_check_assets)
    p = common(sub.add_parser("make-splits"), split=False); p.set_defaults(fn=cmd_make_splits)

    p = common(sub.add_parser("recognize"))
    p.add_argument("--limit", type=int); p.add_argument("--videos", nargs="*")
    p.add_argument("--per-class", type=int, help="keep the first N segments of each class (quick checks)")
    p.add_argument("--shard", help="k/n: only every n-th video starting at k; writes *_shard{k}of{n} files")
    p.set_defaults(fn=cmd_recognize)

    p = common(sub.add_parser("score-videos"))
    p.add_argument("--limit", type=int); p.add_argument("--videos", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--shard", help="k/n: score only every n-th video starting at k (parallel GPUs)")
    p.set_defaults(fn=cmd_score_videos)

    p = common(sub.add_parser("score-gate"))
    p.add_argument("--limit", type=int); p.add_argument("--videos", nargs="*")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--shard", help="k/n: only every n-th video starting at k (parallel GPUs)")
    p.set_defaults(fn=cmd_score_gate)

    p = common(sub.add_parser("tune")); p.add_argument("--scores-dir")
    p.add_argument("--cv", type=int, default=0,
                   help="also report K-fold video-grouped cross-validated mAP of the selection procedure")
    p.set_defaults(fn=cmd_tune)

    p = common(sub.add_parser("detect"))
    p.add_argument("--limit", type=int); p.add_argument("--videos", nargs="*")
    p.add_argument("--scores-dir"); p.add_argument("--params", help="JSON with {'params': {...}}")
    p.add_argument("--config-params", action="store_true",
                   help="use config `aggregation` even if tuned_aggregation.json exists")
    p.set_defaults(fn=cmd_detect)

    p = common(sub.add_parser("evaluate-recognition"), split=False)
    p.add_argument("--pred", required=True); p.set_defaults(fn=cmd_evaluate_recognition)
    p = common(sub.add_parser("evaluate-detection")); p.add_argument("--pred", required=True)
    p.set_defaults(fn=cmd_evaluate_detection)

    p = common(sub.add_parser("api-dry-run"), split=False); p.set_defaults(fn=cmd_api_dry_run)
    p = common(sub.add_parser("api-test"), split=False); p.set_defaults(fn=cmd_api_test)
    return ap


def main(argv: list[str] | None = None) -> None:
    from .credentials import MissingCredentialError
    from .offline import MissingAssetError

    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except (MissingAssetError, MissingCredentialError, FileNotFoundError) as e:
        sys.exit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
