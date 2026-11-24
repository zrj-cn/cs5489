"""Backend registry. Heavy backends are imported only when selected."""
from __future__ import annotations

from .base import DecisionBackend, DecisionRequest, DecisionResult

BACKENDS = ("mock", "visual_jev", "qwen_base", "jev_api", "videojev")


def build_backend(cfg: dict, **kwargs) -> DecisionBackend:
    kind = cfg.get("backend", {}).get("type")
    if kind == "mock":
        from .mock import MockColorBackend
        return MockColorBackend(**cfg["backend"].get("mock", {}))
    if kind in ("visual_jev", "qwen_base"):
        from .visual_jev import LocalVisualJevBackend
        vj = dict(cfg.get("visual_jev", {}))
        if kind == "qwen_base":
            vj["adapter_path"] = None       # unadapted backbone control
        return LocalVisualJevBackend(vj)
    if kind == "jev_api":
        from .jev_api import JevAPIBackend
        return JevAPIBackend(cfg.get("api", {}), **kwargs)
    if kind == "videojev":
        from .videojev import LocalVideoJevBackend
        return LocalVideoJevBackend(cfg.get("videojev", {}))
    raise ValueError(f"backend.type must be one of {BACKENDS}, got {kind!r}")


__all__ = ["DecisionBackend", "DecisionRequest", "DecisionResult", "build_backend", "BACKENDS"]
