"""ActionFormer with an auxiliary input branch (proposal Section 3.1).

The original content features x (B, C, T) are kept. A small branch maps a
source signal to `dim` channels, and its output is concatenated to x before the
unchanged ActionFormer backbone:

    type: diff     source = temporal difference of x  (the proposed model)
    type: content  source = x itself                  (capacity-matched control:
                                                        identical parameters, no
                                                        explicit change signal)
    type: none     original ActionFormer               (no branch)

`diff` and `content` have exactly the same parameter count, so a gain of
`diff` over `content` is attributable to the difference signal rather than
to the extra capacity.

Differences respect the padding mask: a difference is defined only where both
time steps are valid and is zero elsewhere (sequence start/end, padding).

An optional auxiliary head (`aux_boundary.weight > 0`) predicts start / end
heatmaps on the stride-1 FPN level and adds a Gaussian focal loss during
training only; inference is unchanged (proposal: "auxiliary supervision on
action starts and ends").

Config (under `model:`):

    model_name: LocPointTransformerDiff
    model:
      aux_branch:
        type: diff          # diff | content | none
        dim: 128            # branch output channels
        diff_type: backward # backward: x[t]-x[t-k]; central: (x[t+k]-x[t-k])/2;
                            # both: [backward, forward] stacked (2C input)
        lag: 1              # k, in feature steps (1 step = 4 frames ~ 0.13 s)
        kernel_size: 1      # temporal kernel of the branch projection (odd)
        norm: true          # channel LayerNorm after the projection
        streams: joint      # joint: one projection over all C channels;
                            # split: separate projections per stream (RGB/flow
                            # halves), dim/2 each
"""
from __future__ import annotations

import copy

import torch
from torch import nn

from .paths import use_repo

use_repo("actionformer")
from libs.modeling.blocks import LayerNorm, MaskedConv1D  # noqa: E402
from libs.modeling.meta_archs import PtTransformer  # noqa: E402
from libs.modeling.models import meta_archs, register_meta_arch  # noqa: E402

BRANCH_DEFAULTS = {
    "type": "none",
    "dim": 128,
    "diff_type": "backward",
    "lag": 1,
    "kernel_size": 1,
    "norm": True,
    "streams": "joint",
    # concat: backbone sees [x, branch] (input_dim + dim channels)
    # gated_add: backbone sees x + W·branch with W (dim -> input_dim) zero-initialised,
    #            so training starts from exactly the original ActionFormer function
    "fusion": "concat",
    # dropout on the branch output (training only); 0 disables
    "dropout": 0.0,
}


def _shift(x: torch.Tensor, k: int) -> torch.Tensor:
    """y[..., t] = x[..., t - k] (zero fill). Positive k looks into the past."""
    if k == 0:
        return x
    y = torch.zeros_like(x)
    if k > 0:
        y[..., k:] = x[..., :-k]
    else:
        y[..., :k] = x[..., -k:]
    return y


def temporal_difference(x: torch.Tensor, mask: torch.Tensor, diff_type: str = "backward",
                        lag: int = 1) -> torch.Tensor:
    """Masked temporal difference of x (B, C, T); mask (B, 1, T) bool.

    Returns (B, C, T), or (B, 2C, T) for diff_type='both'. Entries whose
    difference would involve an invalid step are zero.
    """
    if lag < 1:
        raise ValueError("lag must be >= 1")
    m = mask.to(x.dtype)
    if diff_type == "backward":
        valid = m * _shift(m, lag)
        return (x - _shift(x, lag)) * valid
    if diff_type == "central":
        valid = _shift(m, lag) * _shift(m, -lag)
        return 0.5 * (_shift(x, -lag) - _shift(x, lag)) * valid
    if diff_type == "box":
        return box_difference(x, mask, lag)
    if diff_type == "both":
        back = (x - _shift(x, lag)) * (m * _shift(m, lag))
        fwd = (_shift(x, -lag) - x) * (m * _shift(m, -lag))
        return torch.cat([back, fwd], dim=1)
    raise ValueError(f"unknown diff_type {diff_type!r}")


def box_difference(x: torch.Tensor, mask: torch.Tensor, w: int) -> torch.Tensor:
    """mean(x[t : t+w]) - mean(x[t-w : t]) on (B, C, T): a step detector of width 2w
    centred between t-1 and t. Zero where any of the 2w steps is invalid."""
    if w < 1:
        raise ValueError("box width must be >= 1")
    m = mask.to(x.dtype)
    after = sum(_shift(x, -k) for k in range(w)) / w
    before = sum(_shift(x, k) for k in range(1, w + 1)) / w
    valid = m
    for k in range(1, w):
        valid = valid * _shift(m, -k)
    for k in range(1, w + 1):
        valid = valid * _shift(m, k)
    return (after - before) * valid


class _Proj(nn.Module):
    def __init__(self, n_in: int, n_out: int, kernel_size: int, norm: bool):
        super().__init__()
        self.conv = MaskedConv1D(n_in, n_out, kernel_size, padding=kernel_size // 2)
        self.norm = LayerNorm(n_out) if norm else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, mask):
        h, _ = self.conv(x, mask)
        return self.act(self.norm(h)) * mask.to(h.dtype)


class AuxBranch(nn.Module):
    """Maps content features (B, C, T) to `dim` auxiliary channels."""

    def __init__(self, in_dim: int, type: str, dim: int, diff_type: str, lag: int,
                 kernel_size: int, norm: bool, streams: str, dropout: float = 0.0):
        super().__init__()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if type not in ("diff", "content"):
            raise ValueError(f"AuxBranch type must be diff|content, got {type!r}")
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.type, self.diff_type, self.lag = type, diff_type, lag
        # 'both' stacks backward+forward differences; the content control gets the
        # same input width by stacking x with itself, so parameters stay matched
        self.mult = 2 if diff_type == "both" else 1
        self.in_dim = in_dim
        if streams == "joint":
            self.splits = [in_dim]
            dims = [dim]
        elif streams == "split":
            if in_dim % 2 or dim % 2:
                raise ValueError("streams=split needs even in_dim and dim")
            self.splits = [in_dim // 2, in_dim // 2]
            dims = [dim // 2, dim // 2]
        else:
            raise ValueError(f"unknown streams {streams!r}")
        self.projs = nn.ModuleList(
            _Proj(c * self.mult, d, kernel_size, norm) for c, d in zip(self.splits, dims))

    def source(self, x: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        parts = x.split(self.splits, dim=1)
        out = []
        for p in parts:
            if self.type == "diff":
                out.append(temporal_difference(p, mask, self.diff_type, self.lag))
            else:
                p = p * mask.to(p.dtype)
                out.append(torch.cat([p] * self.mult, dim=1) if self.mult > 1 else p)
        return out

    def forward(self, x, mask):
        out = torch.cat([proj(s, mask) for proj, s in zip(self.projs, self.source(x, mask))], dim=1)
        return self.drop(out)


class BranchInputBackbone(nn.Module):
    """Concatenates the branch output to the content features, then runs the backbone."""

    def __init__(self, branch: AuxBranch, backbone: nn.Module, fusion: str = "concat",
                 dim: int = 0, in_dim: int = 0):
        super().__init__()
        self.aux = branch  # not `branch`: upstream backbones already use that name
        self.backbone = backbone
        self.fusion = fusion
        if fusion == "gated_add":
            self.fuse = MaskedConv1D(dim, in_dim, 1)
            nn.init.zeros_(self.fuse.conv.weight)
            nn.init.zeros_(self.fuse.conv.bias)
        elif fusion != "concat":
            raise ValueError(f"fusion must be concat|gated_add, got {fusion!r}")

    def forward(self, x, mask):
        if self.fusion == "concat":
            return self.backbone(torch.cat([x, self.aux(x, mask)], dim=1), mask)
        delta, _ = self.fuse(self.aux(x, mask), mask)
        return self.backbone(x + delta, mask)


def resolve_branch_cfg(aux_branch: dict | None) -> dict:
    cfg = copy.deepcopy(BRANCH_DEFAULTS)
    unknown = set(aux_branch or {}) - set(cfg)
    if unknown:
        raise ValueError(f"unknown aux_branch keys: {sorted(unknown)}")
    cfg.update(aux_branch or {})
    return cfg


REG_DEFAULTS = {
    # none | diff | content. diff: reg_head sees f + W*boxdiff(f) on every FPN level;
    # content: f + W*f (same parameters). cls_head always sees f. W zero-initialised.
    "type": "none",
    "window": 2,
    "kernel_size": 3,
}


def resolve_reg_cfg(aux_reg: dict | None) -> dict:
    cfg = copy.deepcopy(REG_DEFAULTS)
    unknown = set(aux_reg or {}) - set(cfg)
    if unknown:
        raise ValueError(f"unknown aux_reg keys: {sorted(unknown)}")
    cfg.update(aux_reg or {})
    if cfg["type"] not in ("none", "diff", "content"):
        raise ValueError(f"aux_reg type must be none|diff|content, got {cfg['type']!r}")
    return cfg


class RegAdapter(nn.Module):
    """Adds a zero-initialised projection of a per-level signal to the FPN features
    that feed the regression head only (shared across levels, like the heads)."""

    def __init__(self, dim: int, type: str, window: int, kernel_size: int):
        super().__init__()
        self.type, self.window = type, window
        self.proj = MaskedConv1D(dim, dim, kernel_size, padding=kernel_size // 2)
        nn.init.zeros_(self.proj.conv.weight)
        nn.init.zeros_(self.proj.conv.bias)

    def forward(self, feats, masks):
        out = []
        for f, m in zip(feats, masks):
            src = box_difference(f, m, self.window) if self.type == "diff" else f * m.to(f.dtype)
            d, _ = self.proj(src, m)
            out.append(f + d)
        return out


BOUNDARY_DEFAULTS = {
    "weight": 0.0,   # 0 disables the head entirely (no extra parameters)
    "sigma": 2.0,    # Gaussian width of the start/end heatmaps, in feature steps
    "hidden": 256,   # head width
    "edge_margin": 1.0,  # ignore boundaries this close to a crop edge (artificial cuts)
}


def resolve_boundary_cfg(aux_boundary: dict | None) -> dict:
    cfg = copy.deepcopy(BOUNDARY_DEFAULTS)
    unknown = set(aux_boundary or {}) - set(cfg)
    if unknown:
        raise ValueError(f"unknown aux_boundary keys: {sorted(unknown)}")
    cfg.update(aux_boundary or {})
    return cfg


class BoundaryHead(nn.Module):
    """Two-channel (start, end) logits on the stride-1 FPN level."""

    def __init__(self, n_in: int, hidden: int, prior: float = 0.01):
        super().__init__()
        self.c1 = MaskedConv1D(n_in, hidden, 3, padding=1)
        self.n1 = LayerNorm(hidden)
        self.c2 = MaskedConv1D(hidden, 2, 3, padding=1)
        nn.init.constant_(self.c2.conv.bias, -torch.log(torch.tensor((1 - prior) / prior)).item())

    def forward(self, x, mask):
        h, _ = self.c1(x, mask)
        h = torch.relu(self.n1(h))
        out, _ = self.c2(h, mask)
        return out


def boundary_targets(segments: list[torch.Tensor], lengths: torch.Tensor, T: int, sigma: float,
                     edge_margin: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Gaussian start/end heatmaps (B, 2, T) and a (B, 2, T) bool map of peak steps.

    Segment coordinates are in feature-grid units (as produced by the upstream
    dataset). Boundaries within `edge_margin` steps of a sequence/crop edge are
    skipped: after random cropping they are cuts, not action boundaries."""
    B = len(segments)
    device = lengths.device
    t = torch.arange(T, device=device, dtype=torch.float32)
    heat = torch.zeros(B, 2, T, device=device)
    peak = torch.zeros(B, 2, T, dtype=torch.bool, device=device)
    for b, seg in enumerate(segments):
        L = float(lengths[b])
        for k in range(2):
            pts = seg[:, k].float()
            pts = pts[(pts >= edge_margin) & (pts <= L - 1 - edge_margin)]
            if pts.numel() == 0:
                continue
            g = torch.exp(-(t[None] - pts[:, None]) ** 2 / (2 * sigma ** 2)).amax(0)
            heat[b, k] = torch.maximum(heat[b, k], g)
            idx = pts.round().long().clamp(0, T - 1)
            heat[b, k, idx] = 1.0
            peak[b, k, idx] = True
    return heat, peak


def gaussian_focal_loss(logits, heat, peak, valid, alpha: float = 2.0, beta: float = 4.0):
    """CornerNet / CenterNet penalty-reduced focal loss, normalised by #peaks."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = -((1 - p) ** alpha) * torch.log(p) * peak
    neg = -((1 - heat) ** beta) * (p ** alpha) * torch.log(1 - p) * (~peak)
    v = valid.to(p.dtype)
    return ((pos + neg) * v).sum() / peak.sum().clamp(min=1)


if "LocPointTransformerDiff" not in meta_archs:
    @register_meta_arch("LocPointTransformerDiff")
    class LocPointTransformerDiff(PtTransformer):
        """PtTransformer whose backbone input is [content, AuxBranch(content)], optionally
        with an auxiliary start/end heatmap head trained alongside the detector."""

        def __init__(self, aux_branch: dict | None = None, aux_boundary: dict | None = None,
                     aux_reg: dict | None = None, **kwargs):
            cfg = resolve_branch_cfg(aux_branch)
            rcfg = resolve_reg_cfg(aux_reg)
            bcfg = resolve_boundary_cfg(aux_boundary)
            in_dim = kwargs["input_dim"]
            if cfg["type"] != "none" and cfg["fusion"] == "concat":
                kwargs = dict(kwargs, input_dim=in_dim + cfg["dim"])
            super().__init__(**kwargs)
            if cfg["type"] != "none":
                branch_kw = {k: cfg[k] for k in ("type", "dim", "diff_type", "lag", "kernel_size",
                                                  "norm", "streams", "dropout")}
                self.backbone = BranchInputBackbone(AuxBranch(in_dim, **branch_kw), self.backbone,
                                                    cfg["fusion"], cfg["dim"], in_dim)
            self.aux_branch_cfg = cfg
            self.aux_boundary_cfg = bcfg
            self.aux_reg_cfg = rcfg
            self.reg_adapter = (RegAdapter(kwargs["fpn_dim"], rcfg["type"], rcfg["window"],
                                           rcfg["kernel_size"])
                                if rcfg["type"] != "none" else None)
            if bcfg["weight"] > 0:
                if self.fpn_strides[0] != 1:
                    raise ValueError("aux_boundary needs fpn_start_level 0 (stride-1 level)")
                self.boundary_head = BoundaryHead(kwargs["fpn_dim"], bcfg["hidden"])
            else:
                self.boundary_head = None

        def forward(self, video_list):
            # identical to PtTransformer.forward, plus the optional boundary loss
            batched_inputs, batched_masks = self.preprocessing(video_list)
            feats, masks = self.backbone(batched_inputs, batched_masks)
            fpn_feats, fpn_masks = self.neck(feats, masks)
            points = self.point_generator(fpn_feats)
            out_cls_logits = self.cls_head(fpn_feats, fpn_masks)
            reg_feats = (self.reg_adapter(fpn_feats, fpn_masks) if self.reg_adapter is not None
                         else fpn_feats)
            out_offsets = self.reg_head(reg_feats, fpn_masks)
            out_cls_logits = [x.permute(0, 2, 1) for x in out_cls_logits]
            out_offsets = [x.permute(0, 2, 1) for x in out_offsets]
            level0_mask = fpn_masks[0]
            fpn_masks = [x.squeeze(1) for x in fpn_masks]

            if self.training:
                gt_segments = [x["segments"].to(self.device) for x in video_list]
                gt_labels = [x["labels"].to(self.device) for x in video_list]
                gt_cls_labels, gt_offsets = self.label_points(points, gt_segments, gt_labels)
                losses = self.losses(fpn_masks, out_cls_logits, out_offsets, gt_cls_labels, gt_offsets)
                if self.boundary_head is not None:
                    logits = self.boundary_head(fpn_feats[0], level0_mask)
                    lengths = level0_mask.squeeze(1).sum(-1)
                    heat, peak = boundary_targets(gt_segments, lengths, logits.shape[-1],
                                                  self.aux_boundary_cfg["sigma"],
                                                  self.aux_boundary_cfg["edge_margin"])
                    bl = gaussian_focal_loss(logits, heat, peak, level0_mask.expand_as(logits))
                    losses["boundary_loss"] = bl
                    losses["final_loss"] = losses["final_loss"] + self.aux_boundary_cfg["weight"] * bl
                return losses
            return self.inference(video_list, points, fpn_masks, out_cls_logits, out_offsets)
else:  # module re-imported under another name; reuse the registered class
    LocPointTransformerDiff = meta_archs["LocPointTransformerDiff"]
