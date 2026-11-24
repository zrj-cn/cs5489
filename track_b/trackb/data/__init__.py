"""Datasets: video records, annotations, splits and recognition samples."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..config import resolve_path
from ..video import VideoReader, open_video


@dataclass
class Instance:
    label: str
    start: float
    end: float


@dataclass
class VideoRecord:
    video_id: str
    subset: str                       # validation | test | synthetic
    instances: list[Instance] = field(default_factory=list)
    duration: float | None = None     # from annotations if known; else probed from the file
    path: Path | None = None
    ambiguous: list[tuple[float, float]] = field(default_factory=list)   # THUMOS "Ambiguous" spans


@dataclass
class SegmentSample:
    """One annotated action segment, for recognition (boundaries supplied)."""
    sample_id: str
    video_id: str
    start: float
    end: float
    label: str
    label_index: int


class Dataset:
    name = "base"

    def __init__(self, class_names: list[str]):
        self.class_names = class_names
        self.videos: dict[str, VideoRecord] = {}
        self.splits: dict[str, list[str]] = {}

    def open(self, video_id: str, video_cfg: dict) -> VideoReader:
        rec = self.videos[video_id]
        if rec.path is None or not rec.path.exists():
            raise FileNotFoundError(f"video file for {video_id} not found (looked for {rec.path}); "
                                    "check data.video_dirs and DOWNLOADS.md")
        return open_video(rec.path, video_cfg.get("reader", "auto"), video_cfg.get("short_side", 256))

    def split(self, name: str) -> list[str]:
        if name not in self.splits:
            raise KeyError(f"unknown split {name!r}; available: {sorted(self.splits)}")
        return list(self.splits[name])

    def segments(self, video_ids: list[str]) -> list[SegmentSample]:
        idx = {n: i for i, n in enumerate(self.class_names)}
        out = []
        for v in video_ids:
            for k, ins in enumerate(self.videos[v].instances):
                if ins.label in idx and ins.end > ins.start:
                    out.append(SegmentSample(f"{v}#{k:03d}", v, ins.start, ins.end, ins.label, idx[ins.label]))
        return out

    def ground_truth(self, video_ids: list[str]) -> dict[str, list[dict]]:
        return {v: [{"label": i.label, "segment": [i.start, i.end]}
                    for i in self.videos[v].instances if i.label in self.class_names]
                for v in video_ids}


def save_splits(path: str | Path, splits: dict[str, list[str]], meta: dict) -> Path:
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "splits": splits}, fh, indent=1)
    return p


def load_splits(path: str | Path) -> dict[str, list[str]] | None:
    p = resolve_path(path)
    if p is None or not p.exists():
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)["splits"]


def build_dataset(cfg: dict) -> Dataset:
    name = cfg["data"]["name"]
    class_names = list(cfg["questions"]["classes"].keys())
    if name == "thumos14":
        from .thumos14 import Thumos14
        return Thumos14(cfg["data"], class_names)
    if name == "synthetic":
        from .synthetic import SyntheticDataset
        return SyntheticDataset(cfg["data"], class_names)
    raise ValueError(f"unknown dataset {name!r}")
