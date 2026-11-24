"""Synthetic dataset for verification: colour-coded actions on a grey
background (see video.SyntheticVideo). Used only with the MOCK backend; it
exercises sampling, sheets, aggregation and evaluation end to end, and its
numbers are not benchmark results."""
from __future__ import annotations

import random
from pathlib import Path

from ..config import resolve_path
from ..video import SyntheticVideo, VideoReader, open_video
from . import Dataset, Instance, VideoRecord

DEFAULT_PALETTE = [
    (230, 40, 40), (40, 200, 60), (50, 90, 230), (240, 210, 40), (200, 60, 220),
    (40, 210, 220), (250, 140, 30), (140, 80, 30), (250, 250, 250), (20, 20, 20),
]


def synthetic_palette(class_names: list[str]) -> dict[str, list[int]]:
    if len(class_names) > len(DEFAULT_PALETTE):
        raise ValueError(f"synthetic data supports at most {len(DEFAULT_PALETTE)} classes")
    return {n: list(DEFAULT_PALETTE[i]) for i, n in enumerate(class_names)}


class SyntheticDataset(Dataset):
    name = "synthetic"

    def __init__(self, dcfg: dict, class_names: list[str]):
        super().__init__(class_names)
        self.dcfg = dcfg
        self.palette = synthetic_palette(class_names)
        self.fps = float(dcfg.get("fps", 10))
        self.mp4_dir = resolve_path(dcfg.get("mp4_dir")) if dcfg.get("mp4_dir") else None
        rng = random.Random(dcfg.get("seed", 0))
        n = int(dcfg.get("n_videos", 6))
        dmin, dmax = dcfg.get("duration_range", [40, 80])
        lmin, lmax = dcfg.get("action_len_range", [2.0, 8.0])
        self._synth: dict[str, SyntheticVideo] = {}
        for k in range(n):
            vid = f"synthetic_{k:03d}"
            dur = rng.uniform(dmin, dmax)
            t, timeline = rng.uniform(1.0, 6.0), []
            while True:
                length = rng.uniform(lmin, lmax)
                if t + length > dur - 1.0:
                    break
                timeline.append((rng.choice(class_names), round(t, 2), round(t + length, 2)))
                t += length + rng.uniform(2.0, 10.0)     # background gap between actions
            sv = SyntheticVideo(vid, dur, timeline, self.palette, fps=self.fps)
            self._synth[vid] = sv
            rec = VideoRecord(vid, "synthetic", [Instance(c, s, e) for c, s, e in timeline],
                              duration=sv.info.duration)
            self.videos[vid] = rec
        ids = sorted(self.videos)
        half = max(1, len(ids) // 2)
        self.splits = {"dev": ids[:half], "test": ids[half:], "trainval": ids[:half],
                       "train": ids[:half]}

    def synthetic(self, video_id: str) -> SyntheticVideo:
        return self._synth[video_id]

    def open(self, video_id: str, video_cfg: dict) -> VideoReader:
        """In-memory frames, or a real encoded mp4 when data.mp4_dir is set."""
        sv = self._synth[video_id]
        if self.mp4_dir is None:
            return sv
        path = self.mp4_dir / f"{video_id}.mp4"
        if not path.exists():
            sv.write_mp4(path)
        self.videos[video_id].path = path
        return open_video(path, video_cfg.get("reader", "ffmpeg"), video_cfg.get("short_side", 256))
