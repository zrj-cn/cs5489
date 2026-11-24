#!/usr/bin/env python
"""Write the job list for the main Track B runs (after the dev ablations).

    python track_b/scripts/make_main_jobs.py --span 4 > runs/exp/jobs_main.txt

  * detection: the selected window design scored on the train split and on the
    test split, with frozen features, into the same cache as its dev ablation
    run (runs/exp/det_dev/span<S>) so the train pool = train + dev is complete
  * recognition: Visual Jev and unadapted Qwen3-VL on train and test segments,
    with features (dev segments were scored in the recognition ablation)
  * second-round dev detection ablations at the selected span: unadapted
    Qwen3-VL, and shuffled context frames
Jobs are interleaved so long detection shards start first.
"""
import argparse

PY = ".venv/bin/python -m trackb"
VJ = "track_b/configs/thumos14_visual_jev.yaml"
QW = "track_b/configs/thumos14_qwen_base.yaml"
F = "--set visual_jev.device={device} --set visual_jev.return_features=true"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--span", type=float, required=True)
    ap.add_argument("--det-dir", required=True, help="dev ablation run folder of the selected design")
    ap.add_argument("--det-extra", default="", help="extra --set flags of the selected design")
    ap.add_argument("--det-config", default=VJ)
    a = ap.parse_args()
    det = f"{PY} score-videos --config {a.det_config} {F} --set run.out_dir={a.det_dir} {a.det_extra}"
    jobs = []
    for k in range(30):
        jobs.append(f"{det} --split test --allow-test --shard {k}/30")
    for k in range(24):
        jobs.append(f"{det} --split train --shard {k}/24")
    for name, cfg in (("vj", VJ), ("qwen", QW)):
        for split, n in (("train", 3), ("test", 4)):
            allow = " --allow-test" if split == "test" else ""
            for k in range(n):
                jobs.append(f"{PY} recognize --config {cfg} {F} --set run.out_dir=runs/exp/rec_main/{name} "
                            f"--split {split}{allow} --shard {k}/{n}")
    s = f"{a.span:g}"
    for k in range(13):
        jobs.append(f"{PY} score-videos --config {QW} {F} --set run.out_dir=runs/exp/det_dev/qwen_best "
                    f"--split dev --shard {k}/13 {a.det_extra}")
        jobs.append(f"{PY} score-videos --config {a.det_config} {F} --set run.out_dir=runs/exp/det_dev/best_shuffled "
                    f"--split dev --shard {k}/13 {a.det_extra} --set detection.context_order=shuffled")
    print(f"# main runs, selected detection design: span {s} s ({a.det_dir})")
    print("\n".join(jobs))


if __name__ == "__main__":
    main()
