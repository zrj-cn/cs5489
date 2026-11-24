"""Arrange chronologically ordered frames into one contact-sheet image.

Tiles are filled row-major (left to right, top to bottom) in time order. The
same PIL image is given to every backend, so the local model and the API see
matched visual input.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass
class SheetSpec:
    rows: int | None = None          # None: chosen automatically (near-square)
    cols: int | None = None
    tile_width: int = 288
    tile_height: int = 162
    padding: int = 6
    background: tuple[int, int, int] = (0, 0, 0)
    label: str = "index"             # none | index | time | relative_time
    label_size: int = 14
    highlight_center: bool = False   # draw a border around the center frame (detection)
    highlight_color: tuple[int, int, int] = (255, 32, 32)
    highlight_width: int = 4
    min_side: int = 280              # TypeSafe image limits: 280..1568 px per side
    max_side: int = 1568

    @classmethod
    def from_dict(cls, d: dict | None) -> "SheetSpec":
        d = dict(d or {})
        for k in ("background", "highlight_color"):
            if k in d and d[k] is not None:
                d[k] = tuple(d[k])
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown contact_sheet keys: {sorted(unknown)}")
        return cls(**d)


@dataclass
class SheetMeta:
    size: tuple[int, int]
    rows: int
    cols: int
    tile_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)  # (x0, y0, x1, y1) per frame
    frame_times: list[float] = field(default_factory=list)
    center_index: int | None = None


def grid_shape(n: int, rows: int | None, cols: int | None) -> tuple[int, int]:
    if rows and cols:
        if rows * cols < n:
            raise ValueError(f"grid {rows}x{cols} too small for {n} frames")
        return rows, cols
    if cols:
        return math.ceil(n / cols), cols
    if rows:
        return rows, math.ceil(n / rows)
    c = math.ceil(math.sqrt(n))
    return math.ceil(n / c), c


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:            # Pillow < 10.1
        return ImageFont.load_default()


def _fit(frame: np.ndarray | Image.Image, w: int, h: int, bg) -> Image.Image:
    im = frame if isinstance(frame, Image.Image) else Image.fromarray(np.asarray(frame, np.uint8))
    im = im.convert("RGB")
    s = min(w / im.width, h / im.height)
    nw, nh = max(1, round(im.width * s)), max(1, round(im.height * s))
    im = im.resize((nw, nh), Image.BICUBIC)
    tile = Image.new("RGB", (w, h), bg)
    tile.paste(im, ((w - nw) // 2, (h - nh) // 2))
    return tile


def build_contact_sheet(frames: Sequence, frame_times: Sequence[float], spec: SheetSpec,
                        center_index: int | None = None, time_origin: float = 0.0,
                        check_order: bool = True) -> tuple[Image.Image, SheetMeta]:
    """`check_order=False` is only for the deliberate temporal-order ablations
    (shuffled / reversed tiles); every normal sheet must be chronological."""
    n = len(frames)
    if n == 0:
        raise ValueError("no frames")
    if len(frame_times) != n:
        raise ValueError("frames and frame_times differ in length")
    ft = [float(t) for t in frame_times]
    if check_order and any(b < a - 1e-6 for a, b in zip(ft, ft[1:])):
        raise ValueError(f"frames are not in chronological order: {ft}")
    rows, cols = grid_shape(n, spec.rows, spec.cols)
    p, tw, th = spec.padding, spec.tile_width, spec.tile_height
    W, H = cols * tw + (cols + 1) * p, rows * th + (rows + 1) * p
    sheet = Image.new("RGB", (W, H), spec.background)
    draw = ImageDraw.Draw(sheet)
    font = _font(spec.label_size) if spec.label != "none" else None
    boxes = []
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        x0, y0 = p + c * (tw + p), p + r * (th + p)
        sheet.paste(_fit(fr, tw, th, spec.background), (x0, y0))
        boxes.append((x0, y0, x0 + tw, y0 + th))
    if spec.highlight_center and center_index is not None:
        # the border lives in the padding ring, so it never covers image content
        x0, y0, x1, y1 = boxes[center_index]
        hw = min(spec.highlight_width, p)
        if hw > 0:
            draw.rectangle([x0 - hw, y0 - hw, x1 + hw - 1, y1 + hw - 1],
                           outline=spec.highlight_color, width=hw)
    if font is not None:
        for i, ((x0, y0, _, _), t) in enumerate(zip(boxes, ft)):
            text = {"index": f"{i + 1}", "time": f"{t:.1f}s",
                    "relative_time": f"{t - time_origin:+.1f}s"}[spec.label]
            tb = draw.textbbox((0, 0), text, font=font)
            bw, bh = tb[2] - tb[0] + 6, tb[3] - tb[1] + 6
            draw.rectangle([x0, y0, x0 + bw, y0 + bh], fill=(0, 0, 0))
            draw.text((x0 + 3 - tb[0], y0 + 3 - tb[1]), text, fill=(255, 255, 255), font=font)
    sheet, boxes = _enforce_limits(sheet, boxes, spec)
    meta = SheetMeta(sheet.size, rows, cols, boxes, ft, center_index)
    return sheet, meta


def _enforce_limits(sheet: Image.Image, boxes, spec: SheetSpec):
    """Pad up to min_side, scale down to max_side (keeps tile boxes consistent)."""
    W, H = sheet.size
    if max(W, H) > spec.max_side:
        s = spec.max_side / max(W, H)
        sheet = sheet.resize((max(1, int(W * s)), max(1, int(H * s))), Image.BICUBIC)
        boxes = [tuple(int(round(v * s)) for v in b) for b in boxes]
        W, H = sheet.size
    if min(W, H) < spec.min_side:
        nW, nH = max(W, spec.min_side), max(H, spec.min_side)
        canvas = Image.new("RGB", (nW, nH), spec.background)
        dx, dy = (nW - W) // 2, (nH - H) // 2
        canvas.paste(sheet, (dx, dy))
        sheet = canvas
        boxes = [(b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy) for b in boxes]
    return sheet, boxes
