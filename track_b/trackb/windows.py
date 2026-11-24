"""Temporal windows for detection and frame-time sampling for segments."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Window:
    index: int
    center: float           # the time the questions ask about
    start: float            # nominal span [center - span/2, center + span/2] (before clamping)
    end: float
    frame_times: np.ndarray = field(repr=False)   # requested frame times, non-decreasing
    center_frame: int = 0   # index into frame_times of the frame at `center`


def window_centers(duration: float, stride: float, offset: float | None = None) -> np.ndarray:
    """Centers t_k = offset + k * stride inside [0, duration).

    The default offset stride/2 makes each center represent the cell
    [t_k - stride/2, t_k + stride/2], and the cells tile [0, duration).
    """
    if stride <= 0:
        raise ValueError("stride must be positive")
    if duration <= 0:
        return np.zeros(0)
    off = stride / 2 if offset is None else offset
    n = int(np.floor((duration - off) / stride + 1e-9)) + 1
    c = off + stride * np.arange(max(n, 0))
    return c[c < duration]


def make_windows(duration: float, stride: float, span: float, n_frames: int,
                 offset: float | None = None, edge_mode: str = "clamp") -> list[Window]:
    """Sliding windows over a full video. No annotation information is used.

    Frames are evenly spaced over `span` around each center. With odd
    `n_frames` the middle frame is exactly at the center.

    edge_mode
      clamp  frames that fall outside [0, duration) are clamped to the edge
             (repeated edge frames); the center frame stays the middle tile.
      shift  the whole window is shifted inside the video; the center frame is
             whichever sampled frame is closest to the center time.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if edge_mode not in ("clamp", "shift"):
        raise ValueError(f"edge_mode must be clamp or shift, got {edge_mode!r}")
    rel = np.zeros(1) if n_frames == 1 else np.linspace(-span / 2, span / 2, n_frames)
    last = max(duration - 1e-3, 0.0)
    out = []
    for k, c in enumerate(window_centers(duration, stride, offset)):
        t = c + rel
        if edge_mode == "clamp":
            t = np.clip(t, 0.0, last)
            mid = n_frames // 2
        else:
            if t[0] < 0:
                t = t - t[0]
            if t[-1] > last:
                t = t - (t[-1] - last)
            t = np.clip(t, 0.0, last)
            mid = int(np.argmin(np.abs(t - c)))
        out.append(Window(k, float(c), float(c - span / 2), float(c + span / 2), t, mid))
    return out


def segment_frame_times(start: float, end: float, n_frames: int, mode: str = "centered",
                        min_span: float = 0.0, duration: float | None = None) -> np.ndarray:
    """Evenly spaced frame times covering a supplied segment (recognition).

    centered   t_i = s + (i + 0.5) * (e - s) / n   (one frame per equal sub-interval)
    endpoints  t_i = linspace(s, e, n)
    Very short segments are widened symmetrically to `min_span`.
    """
    s, e = float(start), float(end)
    if e < s:
        s, e = e, s
    if e - s < min_span:
        c = (s + e) / 2
        s, e = c - min_span / 2, c + min_span / 2
    if mode == "centered":
        t = s + (np.arange(n_frames) + 0.5) * (e - s) / n_frames
    elif mode == "endpoints":
        t = np.linspace(s, e, n_frames)
    else:
        raise ValueError(f"unknown segment sampling mode {mode!r}")
    lo = 0.0
    hi = (duration - 1e-3) if duration else None
    return np.clip(t, lo, hi) if hi is not None else np.maximum(t, lo)
