"""Symlink the 200 + 213 annotated THUMOS14 videos from extracted archives into
data.video_dirs, so the full 1010/1574-video archives can stay elsewhere.

  python track_b/scripts/link_thumos_videos.py --config track_b/configs/thumos14_visual_jev.yaml --src /path/to/extracted
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trackb.config import load_config, resolve_path  # noqa: E402
from trackb.data.thumos14 import Thumos14  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--src", required=True, nargs="+", help="folder(s) searched recursively for *.mp4")
    ap.add_argument("--copy", action="store_true", help="copy instead of symlink")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = Thumos14(cfg["data"], list(cfg["questions"]["classes"]))
    index = {p.stem: p for s in args.src for p in Path(s).rglob("*.mp4")}
    missing = 0
    for vid, rec in ds.videos.items():
        dst_dir = resolve_path(cfg["data"]["video_dirs"][rec.subset])
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / f"{vid}.mp4"
        if dst.exists():
            continue
        src = index.get(vid)
        if src is None:
            missing += 1
            continue
        if args.copy:
            import shutil
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src.resolve())
    print(f"{len(ds.videos) - missing}/{len(ds.videos)} annotated videos available; {missing} not found")


if __name__ == "__main__":
    main()
