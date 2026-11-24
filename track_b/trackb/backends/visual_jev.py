"""Local Visual Jev backend (frozen Qwen3-VL-4B + released answer-SFT LoRA).

Inference reuses the upstream implementation (guanxuyu-sv/Visual-Jev,
code/vdm/models/vdm_model.py) unchanged, so prompt layout, readout position
and candidate tokenisation match the released adapter, as its model card
requires. Each class question is a two-option `choice` question with
candidates ["yes", "no"]; the score is softmax over the " A"/" B" LM-head
logits at the "Answer:" position, i.e. P(yes) normalised over {yes, no}.

All questions about one contact sheet share the image + context prefix and run
as one batch (upstream `run_prefix_share_batch`).

Everything is loaded from local directories with Hugging Face offline mode
forced on; nothing is downloaded. Setting `adapter_path: null` gives the
unadapted Qwen3-VL control from the proposal.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np

from ..config import resolve_path
from ..offline import MissingAssetError, enforce_offline, require_local_dir
from .base import DecisionBackend, DecisionRequest, DecisionResult

UPSTREAM_REPO = "https://github.com/guanxuyu-sv/Visual-Jev"
TESTED_VERSIONS = {"transformers": "5.17.0", "peft": "0.21.0"}

PATHS = {
    "prefix_share_batch": "run_prefix_share_batch",
    "prefix_share": "run_prefix_share",
    "vision_cache_batch": "run_vision_cache_batch",
    "vision_cache": "run_vision_cache",
    "independent_batch": "run_independent_batch",
    "independent": "run_independent",
}


def asset_specs(cfg: dict) -> list[tuple[str, str, Path | None, dict]]:
    """(key, description, resolved path, require_local_dir kwargs) for each local asset."""
    specs = [
        ("upstream_code_dir", "Visual Jev upstream code", resolve_path(cfg.get("upstream_code_dir")),
         dict(must_contain=["vdm/models/vdm_model.py", "vdm/models/prompts.py"],
              how=f"GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 {UPSTREAM_REPO} third_party/Visual-Jev")),
        ("base_model_path", "Qwen3-VL-4B-Instruct base model", resolve_path(cfg.get("base_model_path")),
         dict(must_contain=["config.json", "preprocessor_config.json", "*.safetensors"],
              any_of=[["tokenizer.json", "vocab.json"]],
              how="bash scripts/download_assets.sh qwen  (about 8.9 GB)")),
    ]
    if cfg.get("adapter_path"):
        adapter_dir = resolve_path(cfg["adapter_path"])
        if cfg.get("adapter_subfolder"):
            adapter_dir = adapter_dir / cfg["adapter_subfolder"]
        specs.append(("adapter_path", "Visual Jev 4B answer-SFT LoRA adapter", adapter_dir,
                      dict(must_contain=["adapter_config.json", "adapter_model.safetensors"],
                           how="bash scripts/download_assets.sh adapter  (about 132 MB per seed)")))
    return specs


def check_local_assets(cfg: dict) -> dict[str, Path | None]:
    """Validate configured paths without importing torch. Raises MissingAssetError."""
    out: dict[str, Path | None] = {"adapter_path": None}
    for key, what, path, kw in asset_specs(cfg):
        out[key] = require_local_dir(path, what, **kw)
    return out


def describe_settings(cfg: dict, paths: dict) -> dict:
    """Score-affecting settings (the score-cache key); needs no torch."""
    return {"name": "visual_jev_local" if paths["adapter_path"] else "qwen3vl_base_local",
            "base": str(paths["base_model_path"]), "adapter": str(paths["adapter_path"]),
            "dtype": cfg.get("dtype", "bfloat16"), "max_pixels": cfg.get("max_pixels"),
            "min_pixels": cfg.get("min_pixels"),
            "debias_option_order": bool(cfg.get("debias_option_order", False)),
            "labels": [cfg.get("yes_label", "yes"), cfg.get("no_label", "no")],
            "execution_path": cfg.get("execution_path", "prefix_share_batch"),
            # only present when set, so caches written before the flag existed keep their keys
            **({"enforce_max_pixels": True} if cfg.get("enforce_max_pixels") else {})}


class LocalVisualJevBackend(DecisionBackend):
    name = "visual_jev_local"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        paths = check_local_assets(cfg)
        enforce_offline()
        try:
            import torch
        except ImportError as e:
            raise MissingAssetError(
                "PyTorch is not installed in this environment. Install the model "
                "dependencies (README: 'Model environment') before using the local backend.") from e
        self.torch = torch
        self._check_versions()

        code_dir = str(paths["upstream_code_dir"])
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        vdm_model = importlib.import_module("vdm.models.vdm_model")

        device = cfg.get("device", "cuda")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("visual_jev.device is CUDA but torch.cuda.is_available() is False")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                 "float32": torch.float32}[cfg.get("dtype", "bfloat16")]
        self.device = device
        t0 = time.perf_counter()
        self.model = vdm_model.VDM(str(paths["base_model_path"]), dtype=dtype, device=device,
                                   attn_implementation=cfg.get("attn_implementation", "sdpa"),
                                   with_heads=False)
        self._set_pixel_budget(cfg.get("max_pixels"), cfg.get("min_pixels"))
        if paths["adapter_path"] is not None:
            from peft import PeftModel
            self.model.backbone = PeftModel.from_pretrained(
                self.model.backbone, str(paths["adapter_path"]), is_trainable=False).eval()
            self.name = "visual_jev_local"
        else:
            self.name = "qwen3vl_base_local"
        self.model.backbone.eval()
        self.load_time_s = time.perf_counter() - t0

        path = cfg.get("execution_path", "prefix_share_batch")
        if path not in PATHS:
            raise ValueError(f"visual_jev.execution_path must be one of {sorted(PATHS)}")
        self._run = getattr(self.model, PATHS[path])
        self.max_q = int(cfg.get("max_questions_per_pass", 32))
        self.debias = bool(cfg.get("debias_option_order", False))
        # frozen representations for the learned-probe experiments; scores are
        # unchanged, so this is deliberately not part of the score-cache key
        self.want_features = bool(cfg.get("return_features", False))
        self.yes, self.no = cfg.get("yes_label", "yes"), cfg.get("no_label", "no")
        self.paths = paths
        self._n_requests = 0
        self._n_questions = 0
        self._compute_s = 0.0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)

    # ------------------------------------------------------------------ #
    def _check_versions(self) -> None:
        import warnings
        for mod, want in TESTED_VERSIONS.items():
            try:
                have = importlib.import_module(mod).__version__
            except ImportError as e:
                raise MissingAssetError(f"python package {mod!r} is not installed "
                                        f"(upstream tested {mod}=={want}).") from e
            if have != want:
                warnings.warn(f"{mod} {have} installed; upstream Visual Jev was run with {want}. "
                              "The upstream code uses Qwen3-VL internals (get_rope_index, "
                              "DynamicCache layers) that can change between versions.")

    def _set_pixel_budget(self, max_pixels, min_pixels) -> None:
        ip = self.model.processor.image_processor
        if self.cfg.get("enforce_max_pixels"):
            # transformers 5.17 keeps the budget in `size`, a SizeDict (not a
            # dict), so the branch below never reached it: without this flag
            # sheets are encoded at their full size (888x510 -> 448 visual tokens)
            if max_pixels:
                ip.size["longest_edge"] = int(max_pixels)
            if min_pixels:
                ip.size["shortest_edge"] = int(min_pixels)
            return
        if max_pixels:
            ip.max_pixels = int(max_pixels)          # what upstream quickstart sets
            size = getattr(ip, "size", None)
            if isinstance(size, dict) and "longest_edge" in size:
                size["longest_edge"] = int(max_pixels)
        if min_pixels:
            ip.min_pixels = int(min_pixels)
            size = getattr(ip, "size", None)
            if isinstance(size, dict) and "shortest_edge" in size:
                size["shortest_edge"] = int(min_pixels)

    def describe(self) -> dict:
        return describe_settings(self.cfg, self.paths)

    def stats(self) -> dict:
        s = {"requests": self._n_requests, "questions": self._n_questions,
             "compute_s": round(self._compute_s, 3), "load_s": round(self.load_time_s, 1)}
        if self.device.startswith("cuda"):
            s["peak_gpu_mem_gib"] = round(self.torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2)
        return s

    # ------------------------------------------------------------------ #
    def _p_first(self, image, texts: list[str], context: str, first: str, second: str) -> np.ndarray:
        """P(first option) for each question text, options [first, second]."""
        torch = self.torch
        out = np.zeros(len(texts), np.float32)
        for s in range(0, len(texts), self.max_q):
            chunk = texts[s:s + self.max_q]
            qs = [{"qtype": "choice", "instruction": t, "candidates": [first, second]} for t in chunk]
            with torch.inference_mode():
                g = self.model.prepare_group(image, qs, shared_context=context)
                run = self.model.run_independent if len(qs) == 1 else self._run
                o = run(g)
            logits = o["lm_option_logits"][:, :2].float()
            out[s:s + len(chunk)] = torch.softmax(logits, dim=-1)[:, 0].cpu().numpy()
        return out

    def _p_first_with_features(self, image, texts: list[str], context: str, first: str, second: str,
                               tile_boxes) -> tuple[np.ndarray, dict]:
        """Same computation as upstream `run_prefix_share_batch`, but the prefix
        forward pass is kept so frozen representations can be read off it:

          vis_tiles  [n_tiles, H]  vision-tower tokens (after the merger, i.e. the
                                   LM's visual input) mean-pooled inside each tile
          lm_img     [H]           last LM layer, mean over all image tokens
          lm_last    [H]           last LM layer at the final prefix token (the
                                   summary of image + shared context)
          margin     [n_q]         yes-minus-no LM logit per question

        The adapter excludes the vision tower, so `vis_tiles` is identical with
        and without LoRA; the two LM features are not.
        """
        torch = self.torch
        m = self.model
        dev = self.device
        qs = [{"qtype": "choice", "instruction": t, "candidates": [first, second]} for t in texts]
        with torch.inference_mode():
            g = m.prepare_group(image, qs, shared_context=context)
            image_embeds, deepstack = m.encode_vision(g.pixel_values, g.image_grid_thw)
            ids = g.prefix_ids.to(dev)
            emb, vmask = m._embed(ids, image_embeds)
            base = self._dyn_cache()
            pos = g.position_ids[0][:, :g.prefix_len][:, None].to(dev)
            pre = m.vl_model.language_model(inputs_embeds=emb[None], position_ids=pos, past_key_values=base,
                                            visual_pos_masks=vmask[None], deepstack_visual_embeds=deepstack,
                                            use_cache=True)
            h_pre = pre.last_hidden_state[0]
            feats = {"lm_img": h_pre[vmask].float().mean(0).cpu().numpy(),
                     "lm_last": h_pre[-1].float().cpu().numpy(),
                     "vis_tiles": self._tile_pool(image_embeds.float(), g.image_grid_thw[0], image.size,
                                                  tile_boxes)}
            P = g.prefix_len
            pad_id = m.tokenizer.pad_token_id or m.tokenizer.eos_token_id
            out = np.zeros(len(texts), np.float32)
            margin = np.zeros(len(texts), np.float32)
            for s in range(0, len(texts), self.max_q):
                suf = g.suffix_ids[s:s + self.max_q]
                posl = g.position_ids[s:s + self.max_q]
                n = len(suf)
                lens = [int(x.shape[0]) for x in suf]
                S = max(lens)
                sid = torch.full((n, S), pad_id, dtype=torch.long)
                spos = torch.zeros(3, n, S, dtype=torch.long)
                attn = torch.zeros(n, P + S, dtype=torch.long)
                attn[:, :P] = 1
                for i, L in enumerate(lens):
                    sid[i, S - L:] = suf[i]
                    spos[:, i, S - L:] = posl[i][:, P:]
                    attn[i, P + S - L:] = 1
                cache = m._fork(base, n)
                semb, _ = m._embed(sid.to(dev), None)
                o = m.vl_model.language_model(inputs_embeds=semb, position_ids=spos.to(dev),
                                              attention_mask=attn.to(dev), past_key_values=cache, use_cache=True)
                r = m._readout(o.last_hidden_state[:, -1], g.qtypes[s:s + n], g.n_options[s:s + n])
                lg = r["lm_option_logits"][:, :2].float()
                out[s:s + n] = torch.softmax(lg, dim=-1)[:, 0].cpu().numpy()
                margin[s:s + n] = (lg[:, 0] - lg[:, 1]).cpu().numpy()
        feats["margin"] = margin
        return out, feats

    def _dyn_cache(self):
        mod = sys.modules[type(self.model).__module__]
        return mod.DynamicCache()

    def _tile_pool(self, image_embeds, grid_thw, sheet_size, tile_boxes) -> np.ndarray:
        """Mean visual token per contact-sheet tile.

        The processor resizes the sheet to a (h*ps, w*ps) patch grid and the
        merger joins merge x merge patches into one token, so token (r, c)
        covers a known rectangle of the sheet; each token goes to the tile that
        contains its centre (tokens on the padding between tiles are dropped).
        """
        vc = self.model.config.vision_config
        merge = int(getattr(vc, "spatial_merge_size", 2))
        _, h, w = (int(x) for x in grid_thw.tolist())
        gh, gw = h // merge, w // merge
        if image_embeds.shape[0] != gh * gw:
            raise RuntimeError(f"unexpected visual token count {image_embeds.shape[0]} for grid {gh}x{gw}")
        W, H = sheet_size
        cy = (np.arange(gh) + 0.5) * H / gh
        cx = (np.arange(gw) + 0.5) * W / gw
        yy, xx = np.meshgrid(cy, cx, indexing="ij")
        yy, xx = yy.ravel(), xx.ravel()
        emb = image_embeds
        out = np.zeros((len(tile_boxes), emb.shape[1]), np.float32)
        for k, (x0, y0, x1, y1) in enumerate(tile_boxes):
            sel = np.where((xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1))[0]
            if sel.size == 0:      # tiny tile at a very low pixel budget: nearest token
                sel = np.array([int(np.argmin((xx - (x0 + x1) / 2) ** 2 + (yy - (y0 + y1) / 2) ** 2))])
            out[k] = emb[self.torch.as_tensor(sel, device=emb.device)].mean(0).cpu().numpy()
        return out

    def score(self, req: DecisionRequest) -> DecisionResult:
        texts = [q.text for q in req.questions]
        image = req.image.convert("RGB")
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        feats = None
        if self.want_features:
            sheet = req.meta.get("sheet")
            boxes = sheet.tile_boxes if sheet is not None else [(0, 0, image.width, image.height)]
            p, feats = self._p_first_with_features(image, texts, req.shared_context, self.yes, self.no, boxes)
        else:
            p = self._p_first(image, texts, req.shared_context, self.yes, self.no)
        if self.debias:
            p_rev = 1.0 - self._p_first(image, texts, req.shared_context, self.no, self.yes)
            p = 0.5 * (p + p_rev)
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - t0
        self._n_requests += 1
        self._n_questions += len(texts)
        self._compute_s += dt
        return DecisionResult(req.request_id, p, latency_s=dt,
                              extra={"features": feats} if feats is not None else {})
