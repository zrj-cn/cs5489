"""Open-vocabulary check for VideoJev recognition (GPU for `run`, CPU for `aggregate`).

No retraining: only the option texts of the 20-way choice question change. Dev segments only.

  A  original   the 20 descriptive class phrases (baseline)
  B  paraphrase the same 20 classes, every description re-worded
  C  names      bare class names ("hammer throw"), no description
  D  +6 classes the 20 original options followed by 6 actions that are not THUMOS14 classes
                (the choice question allows at most 26 lettered options)

    CUDA_VISIBLE_DEVICES=1 .venv-videojev/bin/python -m trackb.analysis.open_vocab run --shard 0/6
    .venv/bin/python -m trackb.analysis.open_vocab aggregate

Output: results/trackb/tables/open_vocab_dev.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

PARAPHRASE = {
    "BaseballPitch": "a pitcher on a mound hurling a baseball to the catcher",
    "BasketballDunk": "a player leaping to slam a basketball into the rim",
    "Billiards": "someone playing pool, hitting balls with a cue stick",
    "CleanAndJerk": "a weightlifter hoisting a loaded barbell to the chest and then pressing it over the head",
    "CliffDiving": "a person leaping off a high rocky ledge into the water below",
    "CricketBowling": "a bowler sprinting in and delivering a cricket ball to the batter",
    "CricketShot": "a batter striking a cricket ball with the bat",
    "Diving": "a diver springing from a diving board into a swimming pool",
    "FrisbeeCatch": "someone grabbing a flying plastic disc out of the air",
    "GolfSwing": "a golfer hitting a ball with a golf club",
    "HammerThrow": "an athlete whirling round and flinging a heavy metal ball attached to a cable",
    "HighJump": "an athlete clearing a raised bar by arching backward over it and landing on a mat",
    "JavelinThrow": "an athlete sprinting and hurling a long spear-like javelin",
    "LongJump": "an athlete running down a track and jumping as far as possible into a sand pit",
    "PoleVault": "an athlete bending a flexible pole to propel over a high crossbar",
    "Shotput": "an athlete putting a heavy metal ball from the neck with one hand",
    "SoccerPenalty": "a footballer taking a penalty, kicking the ball at the goalkeeper from the spot",
    "TennisSwing": "a tennis player hitting a ball with a racquet",
    "ThrowDiscus": "an athlete spinning around and hurling a flat round disc",
    "VolleyballSpiking": "a volleyball player leaping and smashing the ball across the net",
}
EXTRA = ["a tennis serve", "a basketball free throw", "a soccer corner kick", "a swimming race",
         "an archery shot", "a bowling strike"]
OUT = Path("runs/open_vocab")


def spaced(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", " ", name).lower()


def variants(names, base):
    return {"original": list(base),
            "paraphrase": [PARAPHRASE[n] for n in names],
            "names": [spaced(n) for n in names],
            "plus6": list(base) + EXTRA}


def cmd_run(a) -> None:
    from ..backends import build_backend
    from ..config import load_config
    from ..data import build_dataset
    from ..pipeline import TrackBPipeline

    cfg = load_config(a.config)
    cfg["videojev"]["device"] = "cuda:0"
    ds = build_dataset(cfg)
    k, n = (int(x) for x in a.shard.split("/"))
    vids = sorted(ds.split("dev"))[k::n]
    backend = build_backend(cfg)
    pipe = TrackBPipeline(cfg, backend, ds)
    names, base = pipe.qset.class_names, pipe.qset.descriptions()
    V = variants(names, base)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"dev_shard{k}of{n}.jsonl"
    out.write_text("")
    samples = ds.segments(vids)
    by_vid: dict[str, list] = {}
    for s in samples:
        by_vid.setdefault(s.video_id, []).append(s)
    for vid, ss in by_vid.items():
        path = Path(ds.videos[vid].path)
        rows = [{"sample_id": s.sample_id, "video_id": vid, "label_index": s.label_index} for s in ss]
        for vname, desc in V.items():
            res = backend.score_segments(path, [(s.start, s.end) for s in ss], desc)
            for row, r in zip(rows, res):
                row[vname] = np.round(r["logits"], 4).tolist()
        with out.open("a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{vid}: {len(ss)} segments", flush=True)
    backend.close()


def cmd_aggregate(a) -> None:
    from ..io_utils import write_json
    from .style import TAB_DIR

    rows = [json.loads(l) for f in sorted(OUT.glob("dev_shard*.jsonl")) for l in f.read_text().splitlines() if l]
    y = np.array([r["label_index"] for r in rows])
    res = {"n_segments": len(rows), "variants": {}}
    for v in ("original", "paraphrase", "names", "plus6"):
        L = np.array([r[v] for r in rows])
        pred = L.argmax(1)
        d = {"accuracy": float((pred == y).mean())}
        if v == "plus6":
            d["accuracy_over_first_20_options"] = float((L[:, :20].argmax(1) == y).mean())
            d["share_predicted_on_new_classes"] = float((pred >= 20).mean())
        res["variants"][v] = d
        print(v, d, flush=True)
    # does the paraphrase change which class is chosen, apart from accuracy?
    p0 = np.array([r["original"] for r in rows]).argmax(1)
    p1 = np.array([r["paraphrase"] for r in rows]).argmax(1)
    res["paraphrase_same_prediction_as_original"] = float((p0 == p1).mean())
    print("same prediction original vs paraphrase:", res["paraphrase_same_prediction_as_original"])
    write_json(TAB_DIR / "open_vocab_dev.json", res)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="track_b/configs/thumos14_videojev.yaml")
    r.add_argument("--shard", required=True)
    sub.add_parser("aggregate")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
