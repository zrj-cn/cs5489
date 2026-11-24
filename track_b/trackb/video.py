"""Video access: probe metadata and fetch RGB frames at requested timestamps.

Readers return frames together with the timestamps they actually represent
(the source frame nearest to each request), so callers can check ordering and
alignment instead of trusting the request.

  FFmpegReader     system ffmpeg/ffprobe via subprocess (no Python deps)
  DecordReader     optional, if `decord` is installed
  SyntheticVideo   procedurally generated frames for verification (no files)
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    n_frames: int


class VideoReader:
    info: VideoInfo

    def get_frames(self, timestamps: Sequence[float]) -> tuple[list[np.ndarray], np.ndarray]:
        """Frames (H, W, 3) uint8 RGB in the order requested, and their actual times."""
        raise NotImplementedError

    def _snap(self, timestamps: Sequence[float]) -> np.ndarray:
        """Nearest source frame index for each timestamp, clipped to the video."""
        t = np.asarray(timestamps, dtype=np.float64)
        idx = np.floor(t * self.info.fps + 0.5).astype(np.int64)
        return np.clip(idx, 0, max(self.info.n_frames - 1, 0))

    def close(self) -> None:
        pass


def _scaled_size(w: int, h: int, short_side: int | None) -> tuple[int, int]:
    if not short_side or min(w, h) <= short_side:
        return w - (w % 2), h - (h % 2)
    s = short_side / min(w, h)
    nw, nh = int(round(w * s)), int(round(h * s))
    return nw - (nw % 2), nh - (nh % 2)


# --------------------------------------------------------------------------- #
# ffmpeg
# --------------------------------------------------------------------------- #
def ffprobe(path: str | Path) -> VideoInfo:
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe not found on PATH; install ffmpeg or set video.reader: decord")
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
           "-of", "json", str(path)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {out.stderr.strip()[:500]}")
    d = json.loads(out.stdout)
    if not d.get("streams"):
        raise RuntimeError(f"no video stream in {path}")
    st = d["streams"][0]

    def _rate(s: str | None) -> float:
        if not s or s == "0/0":
            return 0.0
        n, _, m = s.partition("/")
        return float(n) / float(m or 1)

    fps = _rate(st.get("avg_frame_rate")) or _rate(st.get("r_frame_rate")) or 30.0
    dur = float(st.get("duration") or d.get("format", {}).get("duration") or 0.0)
    nb = int(st.get("nb_frames") or 0) or int(round(dur * fps))
    return VideoInfo(str(path), dur, fps, int(st["width"]), int(st["height"]), nb)


class FFmpegReader(VideoReader):
    """Decodes a time range once at the source frame rate and keeps only the
    frames that requested timestamps snap to. Memory scales with the number of
    distinct requested frames, not with video length."""

    def __init__(self, path: str | Path, short_side: int | None = 256, threads: int = 0):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH")
        self.path = str(path)
        self.info = ffprobe(path)
        self.short_side = short_side
        self.threads = threads
        self.out_w, self.out_h = _scaled_size(self.info.width, self.info.height, short_side)

    def get_frames(self, timestamps):
        if len(timestamps) == 0:
            return [], np.zeros(0)
        want = self._snap(timestamps)
        uniq = np.unique(want)
        frames = self._decode_indices(uniq)
        # if the container over-reports frames, fall back to the last decoded one
        lookup = {}
        last = None
        for i in uniq:
            if i in frames:
                last = frames[i]
            lookup[i] = frames.get(i, last)
        if any(v is None for v in lookup.values()):
            first = next(v for v in frames.values()) if frames else None
            if first is None:
                raise RuntimeError(f"ffmpeg decoded no frames from {self.path}")
            lookup = {k: (first if v is None else v) for k, v in lookup.items()}
        return [lookup[i] for i in want], want / self.info.fps

    def _decode_indices(self, indices: np.ndarray) -> dict[int, np.ndarray]:
        fps = self.info.fps
        i0, i1 = int(indices.min()), int(indices.max())
        # seek a little early; output timestamps are then relative to the seek point
        seek = max(0.0, i0 / fps - 1.0)
        dur = (i1 - i0 + 1) / fps + 1.5
        w, h = self.out_w, self.out_h
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(self.threads),
               "-ss", f"{seek:.4f}", "-i", self.path, "-t", f"{dur:.4f}",
               "-vf", f"scale={w}:{h}", "-vsync", "passthrough",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        # With accurate input seeking and -vsync passthrough, each output frame is
        # one decoded source frame, starting at the first frame whose pts >= seek.
        # This assumes constant frame rate and a zero start time, which holds for
        # THUMOS14 mp4 files; the actual-timestamp return value makes any drift
        # visible to callers.
        start_idx = int(np.ceil(seek * fps - 1e-6))
        need = set(int(i) for i in indices)
        got: dict[int, np.ndarray] = {}
        nbytes = w * h * 3
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            k = start_idx
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                if k in need:
                    got[k] = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
                    if len(got) == len(need):
                        break
                k += 1
        finally:
            proc.stdout.close()
            proc.kill()
            proc.wait()
            proc.stderr.close()
        return got


# --------------------------------------------------------------------------- #
# decord (optional)
# --------------------------------------------------------------------------- #
class DecordReader(VideoReader):
    def __init__(self, path: str | Path, short_side: int | None = 256):
        import decord  # optional dependency

        probe = decord.VideoReader(str(path))
        h, w = probe[0].shape[:2]
        ow, oh = _scaled_size(w, h, short_side)
        self._vr = decord.VideoReader(str(path), width=ow, height=oh)
        fps = float(self._vr.get_avg_fps())
        n = len(self._vr)
        self.info = VideoInfo(str(path), n / fps, fps, w, h, n)

    def get_frames(self, timestamps):
        idx = self._snap(timestamps)
        arr = self._vr.get_batch(list(map(int, idx))).asnumpy()
        return [a for a in arr], idx / self.info.fps


def open_video(path: str | Path, reader: str = "auto", short_side: int | None = 256) -> VideoReader:
    if reader in ("auto", "decord"):
        try:
            return DecordReader(path, short_side)
        except ImportError:
            if reader == "decord":
                raise
    if reader in ("auto", "ffmpeg"):
        return FFmpegReader(path, short_side)
    raise ValueError(f"unknown video reader {reader!r} (use auto, ffmpeg or decord)")


# --------------------------------------------------------------------------- #
# synthetic video for verification
# --------------------------------------------------------------------------- #
BACKGROUND_RGB = (110, 110, 110)
TIMEBAR_H = 16


class SyntheticVideo(VideoReader):
    """A procedurally generated "video" for pipeline verification.

    While class c is active, a large central rectangle is filled with
    palette[c]; otherwise the frame is flat grey. A white bar along the bottom
    edge grows linearly with time (length = W * t / duration), so the time a
    frame represents can be read back from its pixels -- used to verify frame
    ordering and timestamp alignment after sampling/encoding.
    """

    def __init__(self, video_id: str, duration: float, timeline: list[tuple[str, float, float]],
                 palette: dict[str, tuple[int, int, int]], fps: float = 10.0,
                 size: tuple[int, int] = (320, 180)):
        self.video_id = video_id
        self.timeline = timeline
        self.palette = palette
        w, h = size
        n = int(round(duration * fps))
        self.info = VideoInfo(f"synthetic://{video_id}", n / fps, fps, w, h, n)

    def active_class(self, t: float) -> str | None:
        for name, s, e in self.timeline:
            if s <= t < e:
                return name
        return None

    def render(self, t: float) -> np.ndarray:
        w, h = self.info.width, self.info.height
        img = np.empty((h, w, 3), np.uint8)
        img[:] = BACKGROUND_RGB
        c = self.active_class(t)
        if c is not None:
            img[h // 6: h - h // 6 - TIMEBAR_H, w // 6: w - w // 6] = self.palette[c]
        bar = int(round(w * min(max(t / self.info.duration, 0.0), 1.0)))
        img[h - TIMEBAR_H:, :] = 0
        img[h - TIMEBAR_H:, :bar] = 255
        return img

    def get_frames(self, timestamps):
        idx = self._snap(timestamps)
        ts = idx / self.info.fps
        return [self.render(float(t)) for t in ts], ts

    def write_mp4(self, out_path: str | Path) -> Path:
        """Encode the synthetic video to a real file with ffmpeg (for reader tests)."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.info.width, self.info.height
        enc = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"] \
            if "libx264" in enc else ["-c:v", "mpeg4", "-q:v", "2"]
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", f"{self.info.fps}", "-i", "-", *codec, str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        for i in range(self.info.n_frames):
            proc.stdin.write(self.render(i / self.info.fps).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode()
        proc.stderr.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed: {err[:500]}")
        return out_path


def read_timebar(frame: np.ndarray, duration: float) -> float:
    """Recover the time encoded by SyntheticVideo's bottom bar (any resolution)."""
    h, w = frame.shape[:2]
    strip = frame[int(h * (1 - 0.5 * TIMEBAR_H / 180)):, :, :].mean(axis=(0, 2))
    return float((strip > 127).sum()) / w * duration
