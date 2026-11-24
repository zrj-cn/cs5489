"""`python -m trackb smoke`: verification with synthetic inputs and the MOCK backend.

1. runs the unit tests in tests/ (windows, frame order, sheets, backends,
   background rejection, interval aggregation, evaluation, output format)
2. runs the real CLI pipeline end to end on synthetic colour-coded videos:
   recognition -> window scoring -> dev tuning -> test detection + mAP
3. optionally repeats detection through real mp4 files decoded by ffmpeg
4. checks that no heavyweight module (torch, transformers, peft) was imported

Nothing here measures Visual Jev or the Jev API.
"""
from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

from .config import TRACK_ROOT, load_config, resolve_path

HEAVY = ("torch", "transformers", "peft", "accelerate", "torchvision")


def _say(ok: bool, what: str) -> bool:
    print(f"  [{'PASS' if ok else 'FAIL'}] {what}", flush=True)
    return ok


def run_smoke(args) -> bool:
    print("=" * 78)
    print(" SMOKE TEST - synthetic inputs + MOCK backend. Verifies plumbing only;")
    print(" no model inference, no dataset, no API call. Numbers are not results.")
    print("=" * 78, flush=True)
    results = []

    print("\n[1/4] unit tests (track_b/tests_trackb/)")
    suite = unittest.defaultTestLoader.discover(str(TRACK_ROOT / "tests_trackb"), top_level_dir=str(TRACK_ROOT))
    res = unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite)
    results.append(_say(res.wasSuccessful(), f"{res.testsRun} unit tests "
                                             f"({len(res.failures)} failures, {len(res.errors)} errors, "
                                             f"{len(res.skipped)} skipped)"))

    print("\n[2/4] end-to-end synthetic pipeline via the CLI (in-memory frames)")
    results.append(_e2e(args.config, args.set, "runs/smoke"))

    print("\n[3/4] end-to-end with real mp4 files decoded by ffmpeg")
    if args.no_mp4:
        print("  [SKIP] --no-mp4")
    elif shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("  [SKIP] ffmpeg/ffprobe not on PATH")
    else:
        results.append(_e2e(args.config, args.set + ["data.mp4_dir=runs/smoke_mp4/videos",
                                                     "data.n_videos=4"], "runs/smoke_mp4"))

    print("\n[4/4] import hygiene")
    loaded = [m for m in HEAVY if m in sys.modules]
    results.append(_say(not loaded, f"no heavyweight imports on the mock path (loaded: {loaded or 'none'})"))

    ok = all(results)
    print("\nSMOKE TEST " + ("PASSED" if ok else "FAILED") + " (synthetic/mock; not a benchmark)")
    return ok


def _e2e(config: str, overrides: list[str], out_dir: str) -> bool:
    from .cli import main
    from .io_utils import read_json

    ov = overrides + [f"run.out_dir={out_dir}"]
    out = resolve_path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    sets = sum((["--set", o] for o in ov), [])
    base = ["--config", config, *sets]
    ok = True
    try:
        main(["recognize", *base, "--split", "dev"])
        main(["recognize", *base, "--split", "test", "--allow-test"])
        main(["score-videos", *base, "--split", "dev"])
        main(["score-videos", *base, "--split", "test", "--allow-test"])
        main(["tune", *base, "--split", "dev"])
        main(["detect", *base, "--split", "test", "--allow-test"])
    except SystemExit as e:
        if e.code not in (0, None):
            return _say(False, f"CLI exited with {e.code}")
    cfg = load_config(config, ov)
    names = list(cfg["questions"]["classes"])
    rec = read_json(out / "recognition_test_mock_color_metrics.json")
    ok &= _say(rec["n"] > 0 and rec["accuracy"] >= 0.9,
               f"recognition on synthetic segments: n={rec['n']} accuracy={rec['accuracy']:.3f} (mock oracle)")
    det = read_json(out / "detections_test_mock_color.json")
    m = read_json(out / "detection_test_mock_color_metrics.json")
    ok &= _say(_valid_detection_file(det, names, cfg), "detection output format "
               "(results{video:[{label,label_id,segment[s<e],score}]}, within video bounds)")
    ok &= _say(m["mAP"]["0.5"] >= 0.8, "synthetic detection mAP@0.5="
               f"{m['mAP']['0.5']:.3f}, avg={m['average_mAP']:.3f} (mock oracle; checks aggregation)")
    ok &= _say((out / "tuned_aggregation.json").exists(), "aggregation selected on dev, applied to test")
    sheets = list((out / "sheets").glob("*.jpg"))
    ok &= _say(len(sheets) > 0, f"{len(sheets)} example contact sheets written to {out / 'sheets'}")
    return bool(ok)


def _valid_detection_file(det: dict, names: list[str], cfg: dict) -> bool:
    from .data import build_dataset
    ds = build_dataset(cfg)
    try:
        assert set(det) >= {"version", "results", "meta"}
        for vid, dets in det["results"].items():
            dur = ds.videos[vid].duration
            for d in dets:
                assert set(d) == {"label", "label_id", "segment", "score"}
                assert d["label"] in names and names[d["label_id"]] == d["label"]
                s, e = d["segment"]
                assert 0.0 <= s < e <= dur + 1e-6
                assert 0.0 <= d["score"] <= 1.0
        return True
    except AssertionError:
        return False
