"""`check-assets`: what is present, what is missing, and how to get it.
Never prints credential values and never downloads anything."""
from __future__ import annotations

import importlib.metadata as md
import shutil
import subprocess
import sys

from .config import resolve_path
from .offline import MissingAssetError

CORE = ["numpy", "pillow", "pyyaml", "requests"]
MODEL = ["torch", "torchvision", "transformers", "peft", "accelerate", "safetensors", "tokenizers"]
VIDEOJEV = ["torch", "torchvision", "transformers", "accelerate", "safetensors", "av", "flash-attn",
            "flash-linear-attention", "fla-core", "causal-conv1d"]   # .venv-videojev


def _ver(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def check_assets(cfg: dict) -> bool:
    kind = cfg.get("backend", {}).get("type")
    rows: list[tuple[str, str, str]] = []
    need_ok = True

    def add(name, ok, detail, required):
        nonlocal need_ok
        rows.append((("OK " if ok else ("MISSING" if required else "absent")), name, detail))
        if required and not ok:
            need_ok = False

    add("python", sys.version_info >= (3, 10), sys.version.split()[0], True)
    for p in CORE:
        v = _ver(p)
        add(f"pkg {p}", v is not None, v or "pip install " + p, p != "requests" or kind == "jev_api")
    local = kind in ("visual_jev", "qwen_base")
    for p in (VIDEOJEV if kind == "videojev" else MODEL):
        v = _ver(p)
        add(f"pkg {p}", v is not None, v or "see README 'Model environment'", local or kind == "videojev")
    if (local or kind == "videojev") and _ver("torch"):
        r = subprocess.run([sys.executable, "-c", "import torch;print(torch.cuda.is_available(), "
                            "torch.version.cuda, torch.cuda.device_count())"],
                           capture_output=True, text=True)
        add("torch CUDA", r.stdout.startswith("True"), r.stdout.strip() or r.stderr.strip()[-200:], True)
    for tool in ("ffmpeg", "ffprobe"):
        add(tool, shutil.which(tool) is not None, shutil.which(tool) or "apt install ffmpeg",
            kind != "mock")

    # models
    if local or "visual_jev" in cfg:
        from .backends.visual_jev import asset_specs
        from .offline import require_local_dir
        vj = dict(cfg.get("visual_jev", {}))
        if kind == "qwen_base":
            vj["adapter_path"] = None
        for key, what, path, kw in asset_specs(vj):
            try:
                require_local_dir(path, what, **kw)
                add(what, True, str(path), local)
            except MissingAssetError as e:
                add(what, False, str(e).splitlines()[0] + " | " + kw.get("how", ""), local)

    if kind == "videojev":
        from .backends.videojev import asset_specs as vj_specs
        from .offline import require_local_dir
        for key, what, path, kw in vj_specs(cfg.get("videojev", {})):
            try:
                require_local_dir(path, what, **kw)
                add(what, True, str(path), True)
            except MissingAssetError as e:
                add(what, False, str(e).splitlines()[0] + " | " + kw.get("how", ""), True)

    # credentials (presence only)
    if kind == "jev_api" or "api" in cfg:
        from .credentials import MissingCredentialError, load_api_key
        a = cfg.get("api", {})
        try:
            k = load_api_key(a.get("env_var", "TYPESAFE_API_KEY"), a.get("key_file"))
            add("Jev API key", True, f"found ({k.source.split(':')[0]})", kind == "jev_api")
        except MissingCredentialError as e:
            add("Jev API key", False, str(e)[:160], kind == "jev_api")

    # data
    d = cfg.get("data", {})
    if d.get("name") == "thumos14":
        fmt = d.get("annotation_format", "official_txt")
        if fmt == "official_txt":
            for k in ("validation_dir", "test_dir"):
                p = resolve_path(d.get("official_txt", {}).get(k))
                suffix = "_val.txt" if k == "validation_dir" else "_test.txt"
                n = len([f for f in p.rglob(f"*{suffix}") if not f.name.startswith("Ambiguous")]) \
                    if p and p.is_dir() else 0
                add(f"annotations {k}", n == 20, f"{p} ({n}/20 class files)", True)
        else:
            p = resolve_path(d.get("actionformer_json"))
            add("annotations json", bool(p and p.is_file()), str(p), True)
        for subset, p in (d.get("video_dirs") or {}).items():
            p = resolve_path(p)
            n = len([f for f in p.iterdir() if f.suffix in tuple(d.get("video_ext", [".mp4"]))]) \
                if p and p.is_dir() else 0
            add(f"videos {subset}", n > 0, f"{p} ({n} files)", True)

    w = max(len(r[1]) for r in rows)
    print(f"check-assets for backend={kind!r}, data={d.get('name')!r}  (MISSING = required for this config)")
    for status, name, detail in rows:
        print(f"  [{status:7s}] {name:<{w}}  {detail}")
    print("All required assets present." if need_ok else
          "Some required assets are missing; see DOWNLOADS.md and README.md.")
    return need_ok
