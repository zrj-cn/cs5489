"""Train / evaluate ActionFormer-family detectors under the Track A protocol.

    python -m tracka.run train track_a/configs/af_dev_diff.yaml --seed 1 --gpu 0
    python -m tracka.run eval  runs/tracka/af_dev_diff/seed1            # last epoch, config's val_split
    python -m tracka.run eval  path/to/epoch_034.pth.tar --config track_a/configs/af_reproduce.yaml

Why not the upstream train.py scripts:
  * TemporalMaxer's train.py evaluates on `val_split` (the test set in its
    released config) every epoch, keeps the best epoch and early-stops on it.
    That selects on test data. Here every model trains for a fixed number of
    epochs; per-epoch evaluation (--eval-every) is refused unless the split
    is `dev`.
  * One loop for both repos keeps seeds, checkpoints and logs identical.
The loop itself only calls upstream functions (dataset, model, optimizer,
scheduler, EMA, train_one_epoch), so the optimisation is unchanged.

Configs may inherit with `_base_: other.yaml` (path relative to the config,
deep-merged, child wins). `repo: actionformer | temporalmaxer` selects the
upstream code (default actionformer). Relative data paths are resolved
against the project root, so commands work from any directory.

Outputs per run (runs/tracka/<config stem>[_<tag>]/seed<seed>/):
  config.yaml            fully resolved config (defaults merged)
  epoch_XXX.pth.tar      checkpoints (every --ckpt-freq epochs and the last)
  train_log.jsonl        per-epoch wall time (+ dev mAP if --eval-every)
  eval_<split>_epXXX.json   mAP@tIoU 0.3:0.7, per-class AP, recall, timing, params
  preds_<split>_epXXX.pkl   raw detections (for timelines / error analysis)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time
from pathlib import Path

import yaml

from .paths import ROOT, RUNS

PATH_KEYS = (("dataset", "json_file"), ("dataset", "feat_folder"))


# --------------------------------------------------------------------------- config
def _deep_merge(base: dict, child: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in child.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def read_config(path: str | Path) -> dict:
    """Read a YAML config, following `_base_` inheritance."""
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text()) or {}
    bases = cfg.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for b in bases:
        merged = _deep_merge(merged, read_config(path.parent / b))
    return _deep_merge(merged, cfg)


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    """`--set a.b.c=value` (value parsed as YAML)."""
    for s in sets or []:
        if "=" not in s:
            raise ValueError(f"--set expects key=value, got {s!r}")
        key, val = s.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(val)
    return cfg


def finalize_config(cfg: dict) -> dict:
    """Resolve paths, merge upstream defaults, fill derived fields (needs repo on path)."""
    from libs.core.config import DEFAULTS, _merge, _update_config

    cfg = copy.deepcopy(cfg)
    for sec, key in PATH_KEYS:
        v = cfg.get(sec, {}).get(key)
        if v and not os.path.isabs(v):
            cfg[sec][key] = str((ROOT / v).resolve())
    if cfg.get("test_cfg", {}).get("ext_score_file"):
        raise ValueError("external classification scores are not used in Track A")
    if cfg.get("model_name") != "LocPointTransformerDiff":
        aux = cfg.get("model", {}).pop("aux_branch", None)
        if aux and aux.get("type", "none") != "none":
            raise ValueError(f"aux_branch needs model_name LocPointTransformerDiff, got {cfg.get('model_name')}")
        reg = cfg.get("model", {}).pop("aux_reg", None)
        if reg and reg.get("type", "none") != "none":
            raise ValueError(f"aux_reg needs model_name LocPointTransformerDiff, got {cfg.get('model_name')}")
        bnd = cfg.get("model", {}).pop("aux_boundary", None)
        if bnd and bnd.get("weight", 0) > 0:
            raise ValueError(f"aux_boundary needs model_name LocPointTransformerDiff, got {cfg.get('model_name')}")
    _merge(copy.deepcopy(DEFAULTS), cfg)
    for k in ("train_split", "val_split"):
        cfg[k] = [s.lower() for s in cfg[k]]
    return _update_config(cfg)


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "tolist"):
        return o.tolist()
    return o


def _setup(repo: str, gpu: str | None):
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from .paths import use_repo

    use_repo(repo)
    if repo == "actionformer":
        from . import diff_model  # noqa: F401  (registers LocPointTransformerDiff)


def count_parameters(model) -> dict:
    """Total and auxiliary-branch trainable parameters (works for any upstream model)."""
    m = model.module if hasattr(model, "module") else model
    total = sum(p.numel() for p in m.parameters() if p.requires_grad)
    bb = getattr(m, "backbone", None)
    aux = bb.aux if type(bb).__name__ == "BranchInputBackbone" else None
    nb = sum(p.numel() for p in aux.parameters() if p.requires_grad) if aux is not None else 0
    head = getattr(m, "boundary_head", None)
    nh = sum(p.numel() for p in head.parameters() if p.requires_grad) if head is not None else 0
    ra = getattr(m, "reg_adapter", None)
    nr = sum(p.numel() for p in ra.parameters() if p.requires_grad) if ra is not None else 0
    return {"total": total, "aux_branch": nb, "boundary_head": nh, "reg_adapter": nr,
            "inference": total - nh}  # the boundary head is training-only


def _ckpts(run_dir: Path) -> dict[int, Path]:
    return {int(p.stem.split("_")[1].split(".")[0]): p for p in run_dir.glob("epoch_*.pth.tar")}


# --------------------------------------------------------------------------- eval
def evaluate(cfg: dict, ckpt_file: Path, split: str, out_dir: Path, tag: str,
             print_freq: int = 50) -> dict:
    import numpy as np
    import torch
    from torch import nn
    from libs.datasets import make_data_loader, make_dataset
    from libs.modeling import make_meta_arch
    from libs.utils import ANETdetection


    cfg = copy.deepcopy(cfg)
    cfg["val_split"] = [split]
    ds = make_dataset(cfg["dataset_name"], False, cfg["val_split"], **cfg["dataset"])
    loader = make_data_loader(ds, False, None, 1, cfg["loader"]["num_workers"])
    model = make_meta_arch(cfg["model_name"], **cfg["model"])
    model = nn.DataParallel(model, device_ids=cfg["devices"])
    ck = torch.load(ckpt_file, map_location=cfg["devices"][0], weights_only=False)
    model.load_state_dict(ck["state_dict_ema"])
    epoch = ck.get("epoch")
    del ck
    model.eval()

    res = {k: [] for k in ("video-id", "t-start", "t-end", "label", "score")}
    torch.cuda.reset_peak_memory_stats()
    fwd_time, n_steps = 0.0, 0
    for i, video_list in enumerate(loader):
        n_steps += sum(v["feats"].shape[-1] for v in video_list)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(video_list)
        torch.cuda.synchronize()
        fwd_time += time.perf_counter() - t0
        for o in out:
            n = o["segments"].shape[0]
            if n:
                res["video-id"].extend([o["video_id"]] * n)
                res["t-start"].append(o["segments"][:, 0])
                res["t-end"].append(o["segments"][:, 1])
                res["label"].append(o["labels"])
                res["score"].append(o["scores"])
        if print_freq and i and i % print_freq == 0:
            print(f"  eval {i}/{len(loader)}", flush=True)
    for k in ("t-start", "t-end", "label", "score"):
        res[k] = torch.cat(res[k]).numpy() if res[k] else np.zeros(0)

    attrs = ds.get_attributes()
    det = ANETdetection(ds.json_file, split, tiou_thresholds=attrs["tiou_thresholds"])
    import joblib
    with joblib.parallel_backend("threading"):  # workers share the np.float alias (tracka.paths)
        mAP, avg_mAP, mRecall = det.evaluate(res, verbose=True)

    db = json.loads(Path(ds.json_file).read_text())["database"]
    id2name = {}
    for v in db.values():
        for a in v["annotations"]:
            id2name[a["label_id"]] = a["label"]
    inv = {col: lab for lab, col in det.activity_index.items()}
    per_class = {id2name[inv[c]]: det.ap[:, c].tolist() for c in range(det.ap.shape[1])}

    report = {
        "checkpoint": str(ckpt_file), "epoch": epoch, "split": split, "num_videos": len(ds),
        "model_name": cfg["model_name"], "aux_branch": cfg["model"].get("aux_branch"),
        "aux_boundary": cfg["model"].get("aux_boundary"),
        "aux_reg": cfg["model"].get("aux_reg"),
        "seed": cfg.get("init_rand_seed"),
        "tiou_thresholds": list(map(float, attrs["tiou_thresholds"])),
        "mAP": list(map(float, mAP)), "avg_mAP": float(avg_mAP),
        "recall_at_1x_5x": _jsonable(mRecall),
        "per_class_AP": per_class,
        "params": count_parameters(model),
        "timing": {
            "model_forward_s": fwd_time, "feature_steps": int(n_steps),
            "ms_per_video": 1000 * fwd_time / max(len(ds), 1),
            "note": "feature-only: excludes I3D extraction and data loading",
        },
        "peak_gpu_mem_MB": torch.cuda.max_memory_allocated() / 2**20,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(report, indent=1))
    with open(out_dir / f"preds_{tag}.pkl", "wb") as f:
        pickle.dump({k: (v if k == "video-id" else np.asarray(v)) for k, v in res.items()}, f)
    print(f"[{tag}] avg mAP {100 * avg_mAP:.2f}  " +
          "  ".join(f"{t:.1f}:{100 * m:.2f}" for t, m in zip(attrs["tiou_thresholds"], mAP)))
    return report


# --------------------------------------------------------------------------- train
def train(cfg: dict, run_dir: Path, ckpt_freq: int, eval_every: int, print_freq: int,
          resume: bool) -> Path:
    import torch
    from torch import nn
    from torch.utils.tensorboard import SummaryWriter
    from libs.datasets import make_data_loader, make_dataset
    from libs.modeling import make_meta_arch
    from libs.utils import (ModelEma, fix_random_seed, make_optimizer, make_scheduler,
                            save_checkpoint, train_one_epoch)


    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(_jsonable(cfg), sort_keys=False))
    rng = fix_random_seed(cfg["init_rand_seed"], include_cuda=True)
    cfg["opt"]["learning_rate"] *= len(cfg["devices"])

    ds = make_dataset(cfg["dataset_name"], True, cfg["train_split"], **cfg["dataset"])
    cfg["model"]["train_cfg"]["head_empty_cls"] = ds.get_attributes()["empty_label_ids"]
    loader = make_data_loader(ds, True, rng, **cfg["loader"])
    print(f"train videos: {len(ds)} ({cfg['train_split']})")

    model = nn.DataParallel(make_meta_arch(cfg["model_name"], **cfg["model"]), device_ids=cfg["devices"])
    optimizer = make_optimizer(model, cfg["opt"])
    scheduler = make_scheduler(optimizer, cfg["opt"], len(loader))
    model_ema = ModelEma(model)
    params = count_parameters(model)
    print(f"params: {params}")

    start = 0
    ck = _ckpts(run_dir)
    if ck and resume:
        last = ck[max(ck)]
        state = torch.load(last, map_location=cfg["devices"][0], weights_only=False)
        model.load_state_dict(state["state_dict"])
        model_ema.module.load_state_dict(state["state_dict_ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"]
        print(f"resumed from {last} (epoch {start})")
    elif ck:
        raise FileExistsError(f"{run_dir} already has checkpoints; pass --resume or a new --tag")

    max_epochs = cfg["opt"].get("early_stop_epochs", cfg["opt"]["epochs"] + cfg["opt"]["warmup_epochs"])
    tb = SummaryWriter(str(run_dir / "logs"))
    log = open(run_dir / "train_log.jsonl", "a")
    for epoch in range(start, max_epochs):
        t0 = time.time()
        train_one_epoch(loader, model, optimizer, scheduler, epoch, model_ema=model_ema,
                        clip_grad_l2norm=cfg["train_cfg"]["clip_grad_l2norm"], tb_writer=tb,
                        print_freq=print_freq if print_freq > 0 else 10**9)
        rec = {"epoch": epoch + 1, "train_s": time.time() - t0, "params": params}
        last = (epoch + 1) == max_epochs
        if last or (ckpt_freq > 0 and (epoch + 1) % ckpt_freq == 0) or (
                eval_every > 0 and (epoch + 1) % eval_every == 0):
            save_checkpoint({
                "epoch": epoch + 1, "state_dict": model.state_dict(),
                "state_dict_ema": model_ema.module.state_dict(),
                "scheduler": scheduler.state_dict(), "optimizer": optimizer.state_dict(),
            }, False, file_folder=str(run_dir), file_name=f"epoch_{epoch + 1:03d}.pth.tar")
        if eval_every > 0 and ((epoch + 1) % eval_every == 0 or last):
            r = evaluate(cfg, run_dir / f"epoch_{epoch + 1:03d}.pth.tar", "dev", run_dir,
                         f"dev_ep{epoch + 1:03d}", print_freq=0)
            rec["dev_avg_mAP"] = r["avg_mAP"]
            rec["dev_mAP"] = r["mAP"]
            tb.add_scalar("dev/avg_mAP", r["avg_mAP"], epoch + 1)
        log.write(json.dumps(rec) + "\n")
        log.flush()
    tb.close()
    log.close()
    return run_dir / f"epoch_{max_epochs:03d}.pth.tar"


# --------------------------------------------------------------------------- CLI
def _load(config: str, sets, seed, gpu) -> tuple[dict, str]:
    raw = apply_overrides(read_config(config), sets)
    repo = raw.pop("repo", "actionformer")
    if seed is not None:
        raw["init_rand_seed"] = seed
    _setup(repo, gpu)
    cfg = finalize_config(raw)
    cfg["repo"] = repo
    return cfg, repo


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("config")
    t.add_argument("--seed", type=int, default=None, help="init_rand_seed (default: config's)")
    t.add_argument("--tag", default="", help="suffix for the run directory")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    t.add_argument("--gpu", default=None, help="sets CUDA_VISIBLE_DEVICES")
    t.add_argument("--ckpt-freq", type=int, default=5)
    t.add_argument("--eval-every", type=int, default=0,
                   help="evaluate on dev every N epochs (only allowed when val_split is dev)")
    t.add_argument("--no-final-eval", action="store_true")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--print-freq", type=int, default=50)
    t.add_argument("--runs", type=Path, default=RUNS)

    e = sub.add_parser("eval")
    e.add_argument("target", help="run directory or a .pth.tar checkpoint")
    e.add_argument("--config", default=None, help="needed when target is a bare checkpoint")
    e.add_argument("--epoch", type=int, default=None, help="default: last checkpoint")
    e.add_argument("--split", default=None, help="dev | test (default: config's val_split)")
    e.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    e.add_argument("--gpu", default=None)
    e.add_argument("--out", type=Path, default=None, help="default: next to the checkpoint")

    a = ap.parse_args(argv)
    if a.cmd == "train":
        cfg, _ = _load(a.config, a.set, a.seed, a.gpu)
        if a.eval_every and cfg["val_split"] != ["dev"]:
            sys.exit("--eval-every needs val_split: [dev]; per-epoch evaluation on test would "
                     "select on held-out data")
        if "dev" in cfg["train_split"] and cfg["val_split"] == ["dev"]:
            sys.exit("dev is both a training and an evaluation split")
        name = Path(a.config).stem + (f"_{a.tag}" if a.tag else "")
        run_dir = a.runs / name / f"seed{cfg['init_rand_seed']}"
        last = train(cfg, run_dir, a.ckpt_freq, a.eval_every, a.print_freq, a.resume)
        if not a.no_final_eval and not a.eval_every:
            split = cfg["val_split"][0]
            evaluate(cfg, last, split, run_dir, f"{split}_ep{int(last.stem[6:9]):03d}")
        return

    target = Path(a.target)
    if target.is_dir():
        cfg_file = a.config or target / "config.yaml"
        ck = _ckpts(target)
        if not ck:
            sys.exit(f"no checkpoints in {target}")
        ckpt = ck[a.epoch if a.epoch is not None else max(ck)]
        out_dir = a.out or target
    else:
        if not a.config:
            sys.exit("--config is required for a bare checkpoint")
        cfg_file, ckpt, out_dir = a.config, target, a.out or target.parent
    cfg, _ = _load(str(cfg_file), a.set, None, a.gpu)
    split = (a.split or cfg["val_split"][0]).lower()
    ep = int(ckpt.name[6:9]) if ckpt.name.startswith("epoch_") else 0
    evaluate(cfg, ckpt, split, Path(out_dir), f"{split}_ep{ep:03d}")


if __name__ == "__main__":
    main()
