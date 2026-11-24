"""5-fold video-level cross-validation splits of the 200-video training pool (no test data).

    python -m tracka.cv_folds        # writes annotations/thumos14_tracka_cv{1..4}.json

Fold 0 is the existing dev split (thumos14_tracka.json, 40 videos). The remaining 160
train videos are split into folds 1-4 (40 videos each), stratified by each video's
dominant class (round-robin within class after a seeded shuffle), like the dev split.
In fold k's json the fold's videos have subset "dev" and the other 160 training-pool
videos "train"; test videos are unchanged. Every training-pool video is in exactly one fold.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .paths import TRACKA_JSON

N_FOLDS = 5


def dominant(rec):
    c = Counter(a["label"] for a in rec["annotations"])
    return c.most_common(1)[0][0] if c else "none"


def build(json_file=TRACKA_JSON, seed=0):
    db = json.loads(Path(json_file).read_text())
    data = db["database"]
    train = sorted(v for v, r in data.items() if r["subset"] == "train")
    by = defaultdict(list)
    for v in train:
        by[dominant(data[v])].append(v)
    rng = np.random.RandomState(seed)
    folds = [[] for _ in range(N_FOLDS - 1)]
    k = 0
    for c in sorted(by):
        vs = list(by[c])
        rng.shuffle(vs)
        for v in vs:
            folds[k % (N_FOLDS - 1)].append(v)
            k += 1
    sizes = [len(f) for f in folds]
    assert sum(sizes) == len(train) and max(sizes) - min(sizes) <= 1, sizes
    dev0 = sorted(v for v, r in data.items() if r["subset"] == "dev")
    out = {}
    for i, f in enumerate(folds, start=1):
        fs = set(f)
        new = json.loads(json.dumps(db))
        for v, r in new["database"].items():
            if r["subset"] in ("train", "dev"):
                r["subset"] = "dev" if v in fs else "train"
        p = Path(json_file).with_name(f"thumos14_tracka_cv{i}.json")
        p.write_text(json.dumps(new))
        out[i] = {"file": str(p), "videos": sorted(f)}
    allv = set(dev0).union(*[set(f) for f in folds])
    assert len(allv) == 200 and not set(dev0) & set().union(*map(set, folds))
    return out


if __name__ == "__main__":
    o = build()
    for i, r in o.items():
        print(i, len(r["videos"]), r["file"])
