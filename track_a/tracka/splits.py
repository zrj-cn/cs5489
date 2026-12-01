"""Write the Track A annotation JSON with video-level train / dev / test subsets.

ActionFormer selects videos by the `subset` field of its annotation JSON. The
released `thumos14.json` uses `Validation` (training pool) and `Test`. We
rewrite `subset` from the split file shared with Track B
(`data/splits/thumos14_trackb.json`), so both tracks select settings on the
same 40 dev videos and report on the same 213 test videos:

    train  160 validation videos   (model development)
    dev     40 validation videos   (setting selection)
    test   213 test videos         (final evaluation only)

ActionFormer's json omits video_test_0001292, whose only annotations are
`Ambiguous` (212 test videos). Track B keeps it as a test video with zero
instances (213, so detections on it are false positives). To evaluate both
tracks on the same 213 videos, such videos are added here with no annotations
and fps / duration from ffprobe; the AP code already counts detections on a
video without ground truth as false positives. `track_a/configs/af_reproduce.yaml`
keeps the original json (212) for comparison with published numbers.

Final models are trained on `train_split: [train, dev]` (all 200) and evaluated
on `val_split: [test]`; development runs train on `[train]` and evaluate on
`[dev]`. Annotations are copied unchanged.

    python -m tracka.splits            # writes annotations/thumos14_tracka.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from .paths import AF_JSON, FEATS, ROOT, SPLITS, TRACKA_JSON

VIDEOS = ROOT / "data" / "thumos14" / "videos"


# ffprobe values of the videos missing from ActionFormer's json, used when the
# mp4 is not present (Track A needs only the I3D features).
KNOWN_META = {"video_test_0001292": {"fps": 30.0, "duration": 232.5}}


def probe(vid: str, videos: Path = VIDEOS) -> dict:
    sub = "validation" if "validation" in vid else "test"
    f = Path(videos) / sub / f"{vid}.mp4"
    if not f.exists() and vid in KNOWN_META:
        return dict(KNOWN_META[vid])
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,duration", "-of", "json", str(f)],
                         capture_output=True, text=True, check=True)
    st = json.loads(out.stdout)["streams"][0]
    return {"fps": float(Fraction(st["r_frame_rate"])), "duration": float(st["duration"])}


def build(af_json: Path = AF_JSON, splits: Path = SPLITS, feats: Path | None = FEATS,
          add_missing: bool = True, videos: Path = VIDEOS) -> tuple[dict, dict]:
    db = json.loads(Path(af_json).read_text())
    sp = json.loads(Path(splits).read_text())["splits"]
    subset_of = {}
    for name in ("train", "dev", "test"):
        for vid in sp[name]:
            if vid in subset_of:
                raise ValueError(f"{vid} in both {subset_of[vid]} and {name}")
            subset_of[vid] = name

    out = {k: v for k, v in db.items() if k != "database"}
    out["database"] = {}
    report = {"counts": {}, "missing_from_json": [], "not_in_splits": [], "missing_features": []}
    for vid, rec in db["database"].items():
        if vid not in subset_of:
            report["not_in_splits"].append(vid)
            continue
        orig = rec["subset"].lower()
        want = "validation" if subset_of[vid] in ("train", "dev") else "test"
        if orig != want:
            raise ValueError(f"{vid}: json subset {rec['subset']} but split {subset_of[vid]}")
        rec = dict(rec, subset=subset_of[vid])
        out["database"][vid] = rec
        if feats is not None and not (Path(feats) / f"{vid}.npy").exists():
            report["missing_features"].append(vid)
    report["missing_from_json"] = sorted(set(subset_of) - set(out["database"]))
    report["added_without_annotations"] = []
    if add_missing and feats is not None:
        for vid in report["missing_from_json"]:
            if (Path(feats) / f"{vid}.npy").exists():
                out["database"][vid] = {"subset": subset_of[vid], **probe(vid, videos),
                                        "annotations": []}
                report["added_without_annotations"].append(vid)
        report["missing_from_json"] = sorted(set(subset_of) - set(out["database"]))
    for name in ("train", "dev", "test"):
        report["counts"][name] = sum(r["subset"] == name for r in out["database"].values())
    return out, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--af-json", type=Path, default=AF_JSON)
    ap.add_argument("--splits", type=Path, default=SPLITS)
    ap.add_argument("--feats", type=Path, default=FEATS)
    ap.add_argument("--out", type=Path, default=TRACKA_JSON)
    a = ap.parse_args(argv)
    out, report = build(a.af_json, a.splits, a.feats)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out))
    print(json.dumps({"written": str(a.out), **report}, indent=1))


if __name__ == "__main__":
    main()
