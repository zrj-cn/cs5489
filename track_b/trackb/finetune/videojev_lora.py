"""LoRA fine-tuning of VideoJev-4B for THUMOS14 grounding (needs .venv-videojev + peft).

What is trained: LoRA adapters on the language model's linear layers and the cosine
decision head. The vision tower and all base weights stay frozen. Training clips are
random `--clip-s` second crops of the TRAIN videos only (dev and test videos are never
read); every clip carries the same 20 grounding questions and the same input format as
inference (`LocalVideoJevBackend._clip_inputs` + upstream `prepare_query_groups`), and
the label of a candidate (0.5 s frame pair) for class c is 1 when its centre lies inside
an annotated instance of c, as in `analysis.features.window_labels`.

    # one GPU, timing and memory of a few steps
    CUDA_VISIBLE_DEVICES=1 .venv-videojev/bin/python -m trackb.finetune.videojev_lora smoke --clip-s 40
    # all free GPUs
    CUDA_VISIBLE_DEVICES=1,2,3,4,5,6 .venv-videojev/bin/torchrun --standalone --nproc-per-node=6 \
        -m trackb.finetune.videojev_lora train --out runs/videojev_lora/r16

Checkpoints: <out>/epoch{n}/lora.pt (LoRA + head tensors). The backend loads one with
`--set videojev.lora_path=<file>` (`apply_lora_checkpoint`, merged into the weights).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

PAD_TO = 256
LORA_REGEX = (r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)"
              r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate_proj|up_proj|down_proj))")


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def inject_lora(model, r: int, alpha: int, dropout: float = 0.0) -> None:
    from peft import LoraConfig, inject_adapter_in_model
    inject_adapter_in_model(LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=LORA_REGEX), model)
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()


def lora_state(model) -> dict:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if "lora_" in k or k.startswith("head.")}


def apply_lora_checkpoint(model, path: str | Path, merge: bool = True) -> None:
    """Inject the adapters, load a checkpoint written by `train`, and merge them into the weights."""
    import torch
    ck = torch.load(str(path), map_location="cpu")
    inject_lora(model, ck["r"], ck["alpha"])
    missing = model.load_state_dict(ck["state"], strict=False)
    if any("lora_" in k or k.startswith("head.") for k in missing.missing_keys):
        raise RuntimeError(f"checkpoint {path} does not match the model: {missing.missing_keys[:3]}")
    if merge:
        from peft.tuners.lora import LoraLayer
        for m in model.modules():
            if isinstance(m, LoraLayer):
                m.merge()


def build_for_training(cfg_path: str, device: str, r: int, alpha: int, dropout: float, checkpointing: bool = True):
    from ..backends import build_backend
    from ..config import load_config
    from ..data import build_dataset
    from ..pipeline import TrackBPipeline

    cfg = load_config(cfg_path)
    cfg["videojev"]["device"] = device
    ds = build_dataset(cfg)
    be = build_backend(cfg)
    queries = [q.text for q in TrackBPipeline(cfg, be, ds).qset.questions("detection")]
    model = be.model
    model.requires_grad_(False)
    inject_lora(model, r, alpha, dropout)
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n or n.startswith("head."))
    model.train()
    model.backbone.visual.eval()
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return cfg, ds, be, model, queries


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def video_clips(n_frames: int, clip_frames: int, rng: random.Random, min_frames: int = 40) -> list[tuple[int, int]]:
    """Non-overlapping clips on the 0.5 s grid (even frame indices) with a random offset."""
    off = 2 * rng.randrange(0, max(1, clip_frames // 2))
    out, s = [], off
    if off >= min_frames:
        out.append((0, off))
    while s < n_frames:
        e = min(s + clip_frames, n_frames)
        if e - s >= min_frames:
            out.append((s, e))
        s = e
    return out


def clip_groups(be, model, torch, video, fps: float, s: int, e: int, queries: list[str], gt: list[dict],
                class_names: list[str]):
    """[(model inputs, visual features, labels [Q,K], mask)] for frames s:e of a decoded video."""
    frames = video[s:e]
    pixels, record = be._clip_inputs(frames, fps, (e - s) / fps, be.context)
    with torch.inference_mode():
        feats = model.encode_video(pixels, torch.tensor([record["grid_thw"]]))
    feats = feats.clone()
    t = s / fps + np.asarray(record["score_times"])
    y = np.zeros((len(class_names), len(t)), np.float32)
    idx = {c: i for i, c in enumerate(class_names)}
    for a in gt:
        lo, hi = a["segment"]
        y[idx[a["label"]], (t >= lo) & (t <= hi)] = 1.0
    qs = [{"id": f"q{j}", "task": "grounding", "query": q} for j, q in enumerate(queries)]
    out = []
    for batch, rows in be.up_proc.prepare_query_groups(be.processor, record, qs, be.context):
        ids = [int(r["id"][1:]) for r in rows]
        k = batch["pair_indices"].shape[1]
        lab = torch.zeros((len(ids), k))
        lab[:, : y.shape[1]] = torch.from_numpy(y[ids])
        # Pad the end to a multiple of PAD_TO tokens. Attention is causal, so tokens appended
        # after every readout position cannot change any score; it only limits how many distinct
        # sequence lengths the Triton kernels must be compiled for.
        n = batch["input_ids"].shape[1]
        pad = (-n) % PAD_TO
        if pad:
            pid = be.processor.tokenizer.pad_token_id
            pid = be.processor.tokenizer.eos_token_id if pid is None else pid
            batch["input_ids"] = torch.cat([batch["input_ids"], torch.full((1, pad), pid, dtype=torch.long)], 1)
            batch["mm_token_type_ids"] = torch.cat(
                [batch["mm_token_type_ids"], torch.zeros((1, pad), dtype=batch["mm_token_type_ids"].dtype)], 1)
        out.append((batch, feats, lab, batch["score_mask"]))
    return out, int(batch["input_ids"].shape[1])


def clip_loss(model, torch, groups, device) -> "torch.Tensor":
    import torch.nn.functional as F
    total, n = 0.0, 0
    for batch, feats, lab, mask in groups:
        out = model(**batch, visual_features=feats)
        m = mask.to(device)
        bce = F.binary_cross_entropy_with_logits(out.logits.float(), lab.to(device), reduction="none")
        per_q = (bce * m).sum(1) / m.sum(1).clamp_min(1)
        total = total + per_q.sum()
        n += per_q.numel()
    return total / n


# --------------------------------------------------------------------------- #
def cmd_smoke(a) -> None:
    import torch
    cfg, ds, be, model, queries = build_for_training(a.config, "cuda:0", a.rank, a.alpha, 0.0, not a.no_ckpt)
    print(f"trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M "
          f"(of {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M)", flush=True)
    vids = ds.split("train")[: a.videos]
    gt = ds.ground_truth(vids)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    fps = be.det_fps
    for vid in vids:
        sample = be._decode(Path(ds.videos[vid].path), fps)
        video = sample["video"]
        s, e = 0, min(len(video), int(a.clip_s * fps))
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        groups, ntok = clip_groups(be, model, torch, video, fps, s, e, queries, gt[vid], ds.class_names)
        t1 = time.perf_counter()
        loss = clip_loss(model, torch, groups, "cuda:0")
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        print(f"{vid}: {(e - s) / fps:.0f} s clip, {ntok} tokens, loss {loss.item():.4f}, prep {t1 - t0:.1f}s, "
              f"fwd+bwd {t2 - t1:.1f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def cmd_train(a) -> None:
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg, ds, be, model, queries = build_for_training(a.config, f"cuda:{local}", a.rank, a.alpha, a.dropout)
    vids = ds.split("train")                       # TRAIN only: dev is for selection, test is untouched
    if a.max_videos:
        vids = vids[: a.max_videos]                # smoke runs
    gt = ds.ground_truth(vids)
    fps = be.det_fps
    clip_frames = int(a.clip_s * fps) // 2 * 2
    lora_p = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]
    opt = torch.optim.AdamW([{"params": lora_p, "lr": a.lr}, {"params": head_p, "lr": a.head_lr}],
                            weight_decay=a.wd, betas=(0.9, 0.99))
    base_lrs = [a.lr, a.head_lr]
    # per-video clip counts are known from the decoded length; decode once to plan
    t0 = time.perf_counter()
    lengths = {}
    for v in vids[rank::world]:
        lengths[v] = len(be._decode(Path(ds.videos[v].path), fps)["video"])
    all_len = [None] * world
    if world > 1:
        dist.all_gather_object(all_len, lengths)
    else:
        all_len = [lengths]
    lengths = {k: v for d in all_len for k, v in d.items()}
    resume = max((int(p.name[5:]) for p in out.glob("epoch*") if (p / "lora.pt").exists()), default=0)
    if resume:
        ck = torch.load(str(out / f"epoch{resume}" / "lora.pt"), map_location="cpu")
        model.load_state_dict(ck["state"], strict=False)
    steps_per_epoch = None
    log = (out / "train_log.jsonl").open("a") if rank == 0 else None
    step = 0
    for ep in range(1, a.epochs + 1):
        rng = random.Random(a.seed * 1000 + ep)       # same plan on every rank
        plan = []
        for v in sorted(lengths):
            for (s, e) in video_clips(lengths[v], clip_frames, rng):
                plan.append((v, s, e))
        # balance by clip count: deal clips of each video to the rank that owns the video
        owner = {v: i % world for i, v in enumerate(sorted(vids, key=lambda x: -lengths.get(x, 0)))}
        mine = [c for c in plan if owner[c[0]] == rank]
        counts = [sum(1 for c in plan if owner[c[0]] == r) for r in range(world)]
        n_mine = min(counts) // a.accum * a.accum
        by_video: dict[str, list] = {}
        for c in mine:
            by_video.setdefault(c[0], []).append(c)
        order = list(by_video)
        random.Random(a.seed * 7919 + ep * 31 + rank).shuffle(order)
        seq = [c for v in order for c in by_video[v]][:n_mine]
        n_opt = n_mine // a.accum
        if steps_per_epoch is None:
            steps_per_epoch = n_opt
        total = steps_per_epoch * a.epochs
        if ep <= resume:
            step += n_opt
            continue
        if rank == 0:
            print(f"epoch {ep}: {len(plan)} clips, {n_mine} per rank, {n_opt} optimizer steps "
                  f"(planning {time.perf_counter() - t0:.0f}s)", flush=True)
        t_ep, run_loss, k_loss = time.perf_counter(), 0.0, 0
        for i, (v, s, e) in enumerate(seq):
            try:
                sample = be._decode(Path(ds.videos[v].path), fps)
                groups, _ = clip_groups(be, model, torch, sample["video"], fps, s, e, queries, gt[v],
                                        ds.class_names)
                loss = clip_loss(model, torch, groups, f"cuda:{local}")
                (loss / a.accum).backward()
                run_loss += float(loss.detach())
                k_loss += 1
            except torch.cuda.OutOfMemoryError:       # skip the clip, keep ranks in step
                groups = loss = None
                torch.cuda.empty_cache()
                print(f"[rank {rank}] OOM on {v} {s}:{e}, clip skipped", flush=True)
            if (i + 1) % a.accum:
                continue
            params = lora_p + head_p
            if world > 1:
                for p in params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
                    p.grad /= world
            torch.nn.utils.clip_grad_norm_(params, a.clip_grad)
            step += 1
            warm = max(1, int(0.05 * total))
            f = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total - warm))))
            for g, b in zip(opt.param_groups, base_lrs):
                g["lr"] = b * f
            opt.step()
            opt.zero_grad(set_to_none=True)
            if rank == 0 and step % a.log_every == 0:
                rec = {"epoch": ep, "step": step, "loss": run_loss / k_loss, "lr": base_lrs[0] * f,
                       "elapsed_s": round(time.perf_counter() - t_ep), "peak_gib":
                       round(torch.cuda.max_memory_allocated() / 2**30, 1)}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                run_loss, k_loss = 0.0, 0
        if rank == 0:
            d = out / f"epoch{ep}"
            d.mkdir(exist_ok=True)
            torch.save({"state": lora_state(model), "r": a.rank, "alpha": a.alpha, "epoch": ep,
                        "args": vars(a)}, d / "lora.pt")
            (out / "done_epochs.txt").write_text(str(ep))
            print(f"epoch {ep} saved ({time.perf_counter() - t_ep:.0f}s)", flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        (out / "TRAINING_DONE").write_text("ok")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "train"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="track_b/configs/thumos14_videojev.yaml")
        p.add_argument("--clip-s", type=float, default=40.0)
        p.add_argument("--rank", type=int, default=16, help="LoRA rank")
        p.add_argument("--alpha", type=int, default=32)
    s = sub.choices["smoke"]
    s.add_argument("--videos", type=int, default=3)
    s.add_argument("--no-ckpt", action="store_true")
    t = sub.choices["train"]
    t.add_argument("--out", required=True)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--accum", type=int, default=2)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--head-lr", type=float, default=1e-4)
    t.add_argument("--wd", type=float, default=0.0)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--clip-grad", type=float, default=1.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--max-videos", type=int, default=0, help="train on the first N train videos (smoke test)")
    t.add_argument("--log-every", type=int, default=1)
    a = ap.parse_args()
    {"smoke": cmd_smoke, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
