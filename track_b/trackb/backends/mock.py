"""MOCK backend for synthetic verification only. Not a model.

It never reads question text. It looks up each question's class in a colour
palette and measures how much of the relevant contact-sheet tiles has that
colour (the synthetic videos paint the active action's colour). Outputs are
therefore "oracle-like" scores on synthetic data and say nothing about Visual
Jev or the Jev API. Imports only numpy and Pillow.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .base import DecisionBackend, DecisionRequest, DecisionResult


class MockColorBackend(DecisionBackend):
    name = "mock_color"
    is_mock = True

    def __init__(self, palette: dict[str, list[int]], focus: str = "auto",
                 sigma: float = 40.0, floor: float = 0.03, noise: float = 0.05,
                 seed: int = 0):
        self.palette = {k: np.asarray(v, np.float32) for k, v in palette.items()}
        self.focus = focus
        self.sigma = sigma
        self.floor = floor
        self.noise = noise
        self.seed = seed
        self.n_requests = 0

    def describe(self) -> dict:
        return {"name": self.name, "focus": self.focus, "sigma": self.sigma,
                "floor": self.floor, "noise": self.noise, "seed": self.seed}

    def stats(self) -> dict:
        return {"requests": self.n_requests}

    def _tiles(self, req: DecisionRequest) -> list[np.ndarray]:
        img = np.asarray(req.image.convert("RGB"), np.float32)
        sheet = req.meta.get("sheet")
        if sheet is None:
            return [img]
        boxes = sheet.tile_boxes
        focus = self.focus
        if focus == "auto":
            focus = "center" if req.meta.get("task") == "detection" else "all"
        if focus == "center" and sheet.center_index is not None:
            boxes = [boxes[sheet.center_index]]
        tiles = []
        for x0, y0, x1, y1 in boxes:
            # inner region only: skips labels, borders and the synthetic time bar
            w, h = x1 - x0, y1 - y0
            tiles.append(img[y0 + h // 4: y1 - h // 3, x0 + w // 4: x1 - w // 4])
        return tiles

    def _jitter(self, request_id: str, qid: str) -> float:
        h = hashlib.sha1(f"{self.seed}|{request_id}|{qid}".encode()).digest()
        u = int.from_bytes(h[:4], "little") / 2 ** 32
        return (u - 0.5) * 2 * self.noise

    def score(self, req: DecisionRequest) -> DecisionResult:
        self.n_requests += 1
        tiles = self._tiles(req)
        out = np.zeros(len(req.questions), np.float32)
        cls_probs = []
        for i, q in enumerate(req.questions):
            if q.class_index < 0:
                continue
            col = self.palette.get(q.class_name)
            if col is None:
                p = self.floor
            else:
                # fraction of pixels close to the class colour, averaged over tiles
                frac = np.mean([float((np.linalg.norm(t - col, axis=-1) < self.sigma).mean())
                                for t in tiles])
                p = self.floor + (1 - 2 * self.floor) * min(1.0, frac / 0.5)
            p = float(np.clip(p + self._jitter(req.request_id, q.qid), 0.0, 1.0))
            out[i] = p
            cls_probs.append(p)
        for i, q in enumerate(req.questions):
            if q.class_index < 0:   # auxiliary "is this background?" question
                out[i] = 1.0 - max(cls_probs) if cls_probs else 0.5
        return DecisionResult(req.request_id, out, extra={"mock": True})
