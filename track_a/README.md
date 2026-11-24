# Track A: temporal modeling with ActionFormer and feature differences

> Part of the [CS5489 project repository](../README.md). Run every command below from the
> **repository root** after `source env.sh` (it puts `track_a/` and `track_b/` on `PYTHONPATH`).

This is CS5489 project Track A (proposal Section 3.1). An ActionFormer detector
runs on THUMOS14 two-stream I3D feature sequences. The question is whether an
explicit representation of the change between neighbouring features helps
locate action starts and ends.

```
I3D features x (T × 2048) ──┬──────────────────────────────┐
                            │                              ├─ concat ─► ActionFormer backbone/neck/heads (unchanged)
                            └─► Δx (masked) ─► 1×1 conv ─► LN ─► ReLU (dim ch) ─┘
                                                                     ▼
                                               (class, start, end, score) per action
```

Results and conclusions: [`results/tracka/REPORT.md`](../results/tracka/REPORT.md).

Three variants share the same code path (`model_name: LocPointTransformerDiff`):

| `aux_branch.type` | branch input | role |
|---|---|---|
| `none` | no branch | original ActionFormer (same weights layout as upstream) |
| `content` | x | capacity control with exactly the same parameter count as `diff` |
| `diff` | x[t] − x[t−k] (or central / both) | proposed |

Comparing `diff` with `content` tells you whether a gain comes from the
difference signal or just from extra parameters. A unit test checks that the
two have equal parameter counts in every configuration.

## Layout

```
track_a/
  tracka/            Python package (python -m tracka.<module>)
    diff_model.py    branch + registered meta-arch (no upstream file is modified)
    run.py           train / eval CLI; config inheritance; seeds; metrics JSON
    splits.py        writes thumos14_tracka.json (train 160 / dev 40 / test 213, same as Track B)
    cv_folds.py      5-fold video-grouped CV splits of the 200-video training pool
    svm_baseline.py  linear / RBF SVMs on pooled I3D features (recognition)
    analysis.py      Δ-feature vs boundary study; PCA of pooled features
    refine.py        training-free boundary snapping to Δ peaks (tuned on dev)
    error_analysis.py  DETAD-style error breakdown, boundary MAE, recall by length, timelines
    summarize.py     seed aggregation -> results/tracka/summary_{dev,test}.md
    confirm.py       5-fold CV + multi-seed statistics (t-tests, bootstrap) -> results/tracka/TRACKA_CONFIRMATION.md
  configs/           af_base → af_dev{,_diff,_content} → af_final{,_diff,_content};
                     af_reproduce (published protocol); tm_dev / tm_final (TemporalMaxer)
  scripts/           tracka_experiments.sh (stage runner), tracka_round3.sh, tracka_confirm.sh (5-fold CV + extra seeds)
  tests_tracka/      synthetic-data tests (25), incl. end-to-end train→eval for both repos
  requirements.txt   pinned .venv-tracka environment
third_party/actionformer_release  @61ea7eb   upstream, unmodified
third_party/TemporalMaxer         @ce3fee0   upstream, unmodified
```

## Setup

The environment is `.venv-tracka` (Python 3.11, torch 2.14 cu126). See
`track_a/requirements.txt` for how to rebuild it, including the 1-D NMS C++
extension. Data and weights are listed in [`DOWNLOADS.md`](../DOWNLOADS.md) (Track A section).

```bash
.venv-tracka/bin/python -m pytest track_a/tests_tracka -q
```

## Protocol

* **Splits.** Data comes from `data/splits/thumos14_trackb.json`, which is shared
  with Track B. Development runs train on `train` (160 videos) and evaluate on
  `dev` (40). Final runs train on `train+dev` (200) and evaluate once on
  `test` (213).
* **No selection on test.** `tracka.run` trains for the fixed upstream epoch
  count and evaluates the last checkpoint. `--eval-every` (per-epoch mAP
  curves) is refused unless the evaluation split is `dev`. Upstream
  TemporalMaxer picks its best epoch on the test set with early stopping;
  that is *not* reproduced here. Its published numbers are therefore an
  optimistic reference, and our TemporalMaxer runs use the same fixed-epoch
  rule as ActionFormer.
* **Metric.** mAP at tIoU 0.3:0.1:0.7 and the average, using the upstream
  evaluator. Each eval JSON also has per-class AP, recall@1x/5x, parameter
  counts, feature-only forward time and peak GPU memory. Raw detections are
  saved for timeline and error analysis.
* **Seeds.** Use 3 seeds per setting (`SEEDS="0 1 2"`) and report mean ± std.
  Single-seed ActionFormer runs on THUMOS vary by roughly ±0.5 avg mAP.

## Running

```bash
bash track_a/scripts/tracka_experiments.sh prepare      # thumos14_tracka.json
bash track_a/scripts/tracka_experiments.sh explore      # results/tracka/analysis/
bash track_a/scripts/tracka_experiments.sh svm          # results/tracka/svm/svm_results.json
bash track_a/scripts/tracka_experiments.sh pretrained   # released checkpoint on test (setup check)
bash track_a/scripts/tracka_experiments.sh dev          # 3 variants × 3 seeds on dev
bash track_a/scripts/tracka_experiments.sh ablate       # lag / diff type / dim / stream split, diff vs content
bash track_a/scripts/tracka_experiments.sh final        # chosen setting, train+dev → test
bash track_a/scripts/tracka_experiments.sh tm           # TemporalMaxer
```

Single runs:

```bash
.venv-tracka/bin/python -m tracka.run train track_a/configs/af_dev_diff.yaml --seed 0 --gpu 1 --eval-every 5
.venv-tracka/bin/python -m tracka.run train track_a/configs/af_dev_diff.yaml --seed 0 --tag lag2 --set model.aux_branch.lag=2
.venv-tracka/bin/python -m tracka.run eval runs/tracka/af_dev_diff/seed0 --split dev
```

Outputs go to `runs/tracka/<config>[_<tag>]/seed<N>/`. That directory holds
`config.yaml`, `epoch_XXX.pth.tar`, `train_log.jsonl`, `eval_<split>_epXXX.json`
and `preds_<split>_epXXX.pkl`.

## Compatibility notes

* Upstream `metrics.py` uses `np.float`, which numpy removed in 1.24.
  `tracka.paths.use_repo` restores the alias (`np.float = float`, exactly the
  old meaning), and AP computation runs on joblib's threading backend so the
  workers see it.
* With torch ≥ 2.6, `storage.cuda('cuda:0')` no longer accepts a string, which
  breaks upstream `eval.py`. Use `tracka.run eval` instead; it loads
  checkpoints with `map_location='cuda:0'`.
* ActionFormer and TemporalMaxer both ship a top-level `libs` package, so a
  process can use only one of them (`use_repo` enforces this).
