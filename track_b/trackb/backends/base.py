"""Backend interface: one image + shared context + N binary questions -> N P(yes)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ..questions import Question


@dataclass
class DecisionRequest:
    request_id: str
    image: Any                       # PIL.Image.Image (RGB)
    shared_context: str
    questions: list[Question]
    meta: dict = field(default_factory=dict)   # e.g. {"sheet": SheetMeta, "task": "detection"}


@dataclass
class DecisionResult:
    request_id: str
    p_yes: np.ndarray                # [n_questions], probability of "yes" per question
    latency_s: float = 0.0
    extra: dict = field(default_factory=dict)  # usage tokens, model id, ...


class DecisionBackend:
    name = "base"
    is_mock = False

    def score(self, req: DecisionRequest) -> DecisionResult:
        raise NotImplementedError

    def score_many(self, reqs: Sequence[DecisionRequest]) -> list[DecisionResult]:
        out = []
        for r in reqs:
            t0 = time.perf_counter()
            res = self.score(r)
            if not res.latency_s:
                res.latency_s = time.perf_counter() - t0
            out.append(res)
        return out

    def describe(self) -> dict:
        """Settings that affect scores; part of the score-cache key."""
        return {"name": self.name}

    def stats(self) -> dict:
        """Running totals for cost reporting (tokens, GPU memory, ...)."""
        return {}

    def close(self) -> None:
        pass
