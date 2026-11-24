"""Download files from a Hugging Face repo with only the Python standard library.

* lists the repo via the public API (paginated)
* downloads with resume (HTTP Range) into a .part file
* verifies SHA-256 of LFS files against the hash published by the Hub
* skips files that already exist with the right size

  python scripts/hf_fetch.py model Qwen/Qwen3-VL-4B-Instruct models/Qwen3-VL-4B-Instruct
  python scripts/hf_fetch.py model guanxuyu/visual-jev-4b-answer-sft models/visual-jev-4b-answer-sft \
      --include adapter_config.json adapter_model.safetensors README.md
  python scripts/hf_fetch.py dataset athar0315/Thumos14 data/thumos14/hf_mirror --include 'videos/video_test_0000004.mp4'
  python scripts/hf_fetch.py dataset athar0315/Thumos14 out --include-file list.txt   # one path per line

Respects HTTPS_PROXY. Set HF_TOKEN for gated/private repos (never printed).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import fnmatch
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"


def _req(url: str, headers: dict | None = None):
    h = {"User-Agent": "trackb-hf-fetch/0.1"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    h.update(headers or {})
    return urllib.request.Request(url, headers=h)


def list_files(kind: str, repo: str, revision: str) -> list[dict]:
    api = "models" if kind == "model" else "datasets"
    url = f"{HUB}/api/{api}/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    out = []
    while url:
        with urllib.request.urlopen(_req(url), timeout=60) as r:
            out += json.load(r)
            m = re.search(r'<([^>]+)>;\s*rel="next"', r.headers.get("Link", "") or "")
            url = m.group(1) if m else None
    return [f for f in out if f.get("type") == "file"]


def resolve_url(kind: str, repo: str, revision: str, path: str) -> str:
    pre = "" if kind == "model" else "datasets/"
    return f"{HUB}/{pre}{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(path)}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(kind: str, repo: str, revision: str, f: dict, dest: Path, verify: bool, retries: int = 8) -> str:
    size = f.get("lfs", {}).get("size", f.get("size", 0))
    oid = f.get("lfs", {}).get("oid")
    out = dest / f["path"]
    if out.exists() and out.stat().st_size == size:
        return "exists"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    url = resolve_url(kind, repo, revision, f["path"])
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with urllib.request.urlopen(_req(url, hdr), timeout=120) as r:
                if have and r.status != 206:          # server ignored Range: start over
                    have = 0
                with open(part, "ab" if have else "wb") as fh:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
            if part.stat().st_size == size:
                break
        except Exception as e:  # network hiccup: back off and resume
            print(f"  retry {attempt + 1}/{retries} {f['path']}: {type(e).__name__}: {e}", flush=True)
            time.sleep(min(60, 2 ** attempt))
    if not part.exists() or part.stat().st_size != size:
        raise RuntimeError(f"incomplete download: {f['path']}")
    if verify and oid and sha256(part) != oid:
        part.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {f['path']} (deleted; rerun to retry)")
    part.replace(out)
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["model", "dataset"])
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--include", nargs="*", default=None, help="glob patterns (default: all files)")
    ap.add_argument("--include-file", help="file with one exact repo path per line")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    args = ap.parse_args()

    files = list_files(args.kind, args.repo, args.revision)
    exact = None
    if args.include_file:
        exact = {l.strip() for l in open(args.include_file) if l.strip()}
    sel = [f for f in files
           if (exact is None or f["path"] in exact)
           and (args.include is None or any(fnmatch.fnmatch(f["path"], p) for p in args.include))
           and not any(fnmatch.fnmatch(f["path"], p) for p in args.exclude)]
    if exact is not None:
        missing = exact - {f["path"] for f in sel}
        if missing:
            print(f"WARNING: {len(missing)} requested paths not in repo, e.g. {sorted(missing)[:3]}")
    total = sum(f.get("lfs", {}).get("size", f.get("size", 0)) for f in sel)
    print(f"{args.repo}@{args.revision}: {len(sel)} files, {total / 1e9:.2f} GB -> {args.dest}", flush=True)
    if args.dry_run:
        for f in sel[:50]:
            print("  ", f["path"])
        return
    dest = Path(args.dest)
    done = 0
    t0 = time.time()
    failures = []
    with cf.ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(fetch, args.kind, args.repo, args.revision, f, dest, not args.no_verify): f for f in sel}
        for fu in cf.as_completed(futs):
            f = futs[fu]
            try:
                status = fu.result()
            except Exception as e:
                failures.append(f["path"])
                print(f"  FAILED {f['path']}: {e}", flush=True)
                continue
            done += f.get("lfs", {}).get("size", f.get("size", 0))
            print(f"  [{status}] {f['path']}  ({done / 1e9:.2f}/{total / 1e9:.2f} GB, "
                  f"{done / 1e6 / max(time.time() - t0, 1e-6):.1f} MB/s)", flush=True)
    if failures:
        sys.exit(f"{len(failures)} files failed; rerun the same command to resume")
    print("done")


if __name__ == "__main__":
    main()
