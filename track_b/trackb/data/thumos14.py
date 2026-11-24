"""THUMOS14, standard 20-class temporal detection setting.

Protocol (as in ActionFormer): the 200 annotated videos of the original
validation split are the training pool; the 213 annotated test videos are
held out for final evaluation. Track B has no trained parameters, so the
training pool is only used to select settings: it is split at video level into
`train` and `dev`, and prompts, sampling and thresholds are chosen on `dev`.

Two annotation sources are supported:
  official_txt       TH14_Temporal_annotations_{validation,test}: one
                     `<Class>_{val,test}.txt` per class, lines
                     `<video_id> <start> <end>` (seconds)
  actionformer_json  ActionFormer's thumos14.json ({"database": {vid:
                     {"subset", "duration", "annotations": [{"label", "segment"}]}}})
`Ambiguous_*` segments are not one of the 20 classes. They are kept on each
record (`ambiguous`) but not used as ground truth. A video whose only
annotations are ambiguous (video_test_0001292) is still a test video with zero
action instances, which gives the standard 200 / 213 counts; detections on it
are false positives.
"""
from __future__ import annotations

import json
import random
import warnings
from collections import Counter
from pathlib import Path

from ..config import resolve_path
from . import Dataset, Instance, VideoRecord, load_splits, save_splits

THUMOS14_CLASSES = [
    "BaseballPitch", "BasketballDunk", "Billiards", "CleanAndJerk", "CliffDiving",
    "CricketBowling", "CricketShot", "Diving", "FrisbeeCatch", "GolfSwing",
    "HammerThrow", "HighJump", "JavelinThrow", "LongJump", "PoleVault",
    "Shotput", "SoccerPenalty", "TennisSwing", "ThrowDiscus", "VolleyballSpiking",
]


class Thumos14(Dataset):
    name = "thumos14"

    def __init__(self, dcfg: dict, class_names: list[str]):
        super().__init__(class_names)
        self.dcfg = dcfg
        fmt = dcfg.get("annotation_format", "official_txt")
        if fmt == "official_txt":
            self._load_official(dcfg["official_txt"])
        elif fmt == "actionformer_json":
            self._load_json(resolve_path(dcfg["actionformer_json"]))
        else:
            raise ValueError(f"unknown annotation_format {fmt!r}")
        for v in dcfg.get("exclude_videos", []) or []:
            self.videos.pop(v, None)
        self._attach_paths()
        self._check_counts()
        self._build_splits()

    # ------------------------------------------------------------------ #
    def _load_official(self, ocfg: dict) -> None:
        for subset, key, suffix in (("validation", "validation_dir", "_val.txt"),
                                    ("test", "test_dir", "_test.txt")):
            d = resolve_path(ocfg.get(key))
            if d is None or not d.is_dir():
                raise FileNotFoundError(
                    f"THUMOS14 {subset} annotation directory not found: {d}. "
                    "See DOWNLOADS.md (TH14_Temporal_annotations_*).")
            found = 0
            for f in sorted(d.rglob(f"*{suffix}")):   # any depth below the extracted folder
                label = f.name[: -len(suffix)]
                ambiguous = label == "Ambiguous"
                if label not in self.class_names and not ambiguous:
                    continue          # anything outside the 20 classes
                found += 0 if ambiguous else 1
                for line in f.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    vid, s, e = parts[0], float(parts[1]), float(parts[2])
                    rec = self.videos.setdefault(vid, VideoRecord(vid, subset))
                    (rec.ambiguous if ambiguous else rec.instances).append(
                        (min(s, e), max(s, e)) if ambiguous else Instance(label, s, e))
            if found != len(self.class_names):
                warnings.warn(f"{subset}: found annotation files for {found} of "
                              f"{len(self.class_names)} classes in {d}")

    def _load_json(self, path: Path | None) -> None:
        if path is None or not path.is_file():
            raise FileNotFoundError(f"ActionFormer annotation JSON not found: {path}")
        with open(path, encoding="utf-8") as fh:
            db = json.load(fh)["database"]
        for vid, item in db.items():
            subset = item.get("subset", "").lower()
            subset = "validation" if subset.startswith("val") or subset == "training" else subset
            rec = VideoRecord(vid, subset, duration=item.get("duration"))
            for a in item.get("annotations", []):
                if a["label"] in self.class_names:
                    rec.instances.append(Instance(a["label"], float(a["segment"][0]), float(a["segment"][1])))
            if rec.instances:
                self.videos[vid] = rec

    def _attach_paths(self) -> None:
        dirs = self.dcfg.get("video_dirs", {})
        exts = self.dcfg.get("video_ext", [".mp4"])
        for rec in self.videos.values():
            d = resolve_path(dirs.get(rec.subset))
            if d is None:
                continue
            rec.path = d / f"{rec.video_id}{exts[0]}"
            for ext in exts:
                cand = d / f"{rec.video_id}{ext}"
                if cand.exists():
                    rec.path = cand
                    break
            for i in rec.instances:
                i.start, i.end = (min(i.start, i.end), max(i.start, i.end))

    def _check_counts(self) -> None:
        want = self.dcfg.get("expected_counts", {}) or {}
        have = Counter(r.subset for r in self.videos.values())
        for subset, n in want.items():
            if have.get(subset, 0) != n:
                warnings.warn(f"THUMOS14 {subset}: {have.get(subset, 0)} annotated videos "
                              f"loaded, expected {n}. Check annotations / exclude_videos.")

    # ------------------------------------------------------------------ #
    def _build_splits(self) -> None:
        val = sorted(v for v, r in self.videos.items() if r.subset == "validation")
        test = sorted(v for v, r in self.videos.items() if r.subset == "test")
        saved = load_splits(self.dcfg.get("splits_file")) if self.dcfg.get("splits_file") else None
        if saved is not None:
            dev = [v for v in saved.get("dev", []) if v in self.videos]
        else:
            dev = make_dev_split(val, self.videos, **(self.dcfg.get("dev") or {}))
        dev_set = set(dev)
        self.splits = {
            "trainval": val,
            "dev": sorted(dev),
            "train": [v for v in val if v not in dev_set],
            "test": test,
        }

    def write_splits(self) -> Path:
        meta = {"dataset": "thumos14", "protocol": "train pool = 200 validation videos; "
                "test = 213 test videos; dev is a video-level subset of the train pool",
                "dev": self.dcfg.get("dev")}
        return save_splits(self.dcfg["splits_file"], self.splits, meta)


def make_dev_split(video_ids: list[str], videos: dict[str, VideoRecord],
                   fraction: float = 0.2, seed: int = 0) -> list[str]:
    """Video-level dev subset, stratified by each video's dominant class so that
    every class appears in dev where possible. Segments of one video never
    cross the split."""
    rng = random.Random(seed)
    by_cls: dict[str, list[str]] = {}
    for v in video_ids:
        labels = Counter(i.label for i in videos[v].instances)
        dom = labels.most_common(1)[0][0] if labels else "_none"
        by_cls.setdefault(dom, []).append(v)
    n_target = max(1, int(round(fraction * len(video_ids))))
    dev: list[str] = []
    pools = {c: rng.sample(vs, len(vs)) for c, vs in sorted(by_cls.items())}
    # round-robin across classes until the target size is reached
    while len(dev) < n_target and any(pools.values()):
        for c in sorted(pools):
            if pools[c] and len(dev) < n_target and len(pools[c]) > (1 if len(by_cls[c]) > 1 else 0):
                dev.append(pools[c].pop())
        if all(len(p) <= (1 if len(by_cls[c]) > 1 else 0) for c, p in pools.items()):
            break
    return sorted(dev)
