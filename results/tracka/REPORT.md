# Track A report: does an explicit feature-difference signal help temporal action detection?

CS5489 project, Track A (proposal Section 3.1). ActionFormer on THUMOS14 two-stream I3D features,
with and without a feature-difference branch. Generated 2026-11-23. Code: `track_a/tracka/`. Configs:
`track_a/configs/`. Run directories: `runs/tracka/`.

## TL;DR

* **No form of explicit feature difference beat plain ActionFormer.** That covers input branch,
  gated fusion, regression-head-only branch, windowed differences, dropout, auxiliary boundary
  supervision and post-hoc boundary snapping. Each variant was compared with a capacity-matched
  *content* control on 3 seeds.
* First-round test set (213 videos, 3 seeds, avg mAP over tIoU 0.3:0.7; the final 7-seed numbers are in the confirmation below):
  * ActionFormer **65.81 ± 0.26**
  * + content branch 65.55 ± 0.33
  * + diff branch **62.00 ± 0.15**
  * TemporalMaxer 64.28 ± 0.12
* Best diff variant: diff fed only to the regression head reached 66.03 ± 0.33 on test. Its
  matched content control reached 66.40 ± 0.35, so the small gain over the baseline comes from
  the extra regression-head capacity, not from the difference signal.
* **Confirmation (Section 6b): no candidate beats plain ActionFormer.** The two hopeful signals
  (regression-head content adapter +0.59 on test with 3 seeds; 50 epochs +1.03 on dev) were
  re-checked with 5-fold video-level CV of the training pool and 7 test seeds. They shrank to
  CV +0.06 / test +0.26 (p = 0.20) and CV +0.28 / test −0.77. With 7 seeds the baseline is
  65.96 ± 0.29.
* Why: neighbouring I3D features carry only a weak boundary signal (start/end ROC-AUC 0.63–0.67,
  vs 0.62 for the plain feature norm). The difference branch learns faster early (+2 to +4 dev
  mAP at epoch 15), then over-fits and plateaus below the baseline. Errors move from true
  positives into localisation errors and missed short actions.

## 1. Protocol

| | |
|---|---|
| Features | I3D two-stream, 2048-d (1024 RGB + 1024 flow), stride 4 frames, 16-frame clips (ActionFormer release) |
| Splits | shared with Track B (`data/splits/thumos14_trackb.json`): train 160 / dev 40 validation videos; test 213 test videos |
| Development | train on `train`, select on `dev`. Every setting is 3 seeds (0, 1, 2), reported as mean ± sd |
| Final | train on train+dev (200), evaluate **once** on test, 3 seeds. No epoch or setting is chosen on test |
| Schedule | upstream thumos_i3d: 30 + 5 warm-up epochs, AdamW 1e-4, EMA; last epoch evaluated. TemporalMaxer: its upstream 65-epoch schedule, last epoch (upstream early-stops on test; we do not) |
| Metric | upstream ANET-style mAP at tIoU {0.3, 0.4, 0.5, 0.6, 0.7} and their mean |

Sanity check: the released ActionFormer checkpoint scores 66.84 avg mAP on the 212-video json
(upstream log: 66.83) and 66.82 on our 213-video set. `video_test_0001292` has only `Ambiguous`
labels; it is kept with no ground truth, so detections on it count as false positives. Our own
200-video baseline gets 65.81 ± 0.26.

**Variants.** Every variant is a `LocPointTransformerDiff` (`track_a/tracka/diff_model.py`); upstream
code is unmodified.

* `none`: identical to ActionFormer (same state dict).
* `diff`: x[t] − x[t−k] → 1×1 conv → LN → ReLU (128 ch), concatenated to x at the backbone input.
* `content`: the same branch applied to x itself (same parameter count, unit-tested). This
  separates "difference signal" from "more parameters".
* Other options: `central`/`both`/`box` differences, `split` RGB/flow streams, `gated_add`
  fusion (zero-initialised residual), dropout, `aux_reg` (box difference of each FPN level,
  zero-init conv, added only to the regression-head input), and an auxiliary start/end heatmap
  head (`aux_boundary`, training only).

## 2. Is there a boundary signal in the differences? (training pool only)

`results/tracka/analysis/diff_boundary.json`, `diff_boundary_profile.png`. Change score =
‖x[t] − x[t−k]‖ normalised by the per-video median, over the 200 training-pool videos:

* The score does peak near boundaries: about 1.3–1.4× background, with the start peak 0.1–0.2 s
  before the GT start and the end peak about 0.3 s after the GT end.
* As a step-level boundary detector it is weak. ROC-AUC is 0.63–0.67 (best with lag 2–4),
  against 0.62 for the plain content norm. AP is about 0.11 against a 0.07 prior.
* Confound: scores are about 20% higher *inside* actions than in background (e.g. RGB, lag 1: 1.35 vs 1.11), so a large
  difference also says "action is happening", not only "boundary is here".

## 3. Development results (dev, 40 videos, 3 seeds)

Full table: `results/tracka/summary_dev.md`; curves: `fig_dev_curves.png`.

| Setting | params | avg mAP | Δ vs ActionFormer |
|---|---|---|---|
| **ActionFormer (none)** | 29.25M | **61.23 ± 0.99** | — |
| + content branch (128) | 29.71M | 59.48 ± 0.51 | −1.75 |
| + diff branch, backward lag 1 (128) | 29.71M | 57.72 ± 0.80 | −3.51 |
| diff lag 2 / lag 4 | 29.71M | 58.74 ± 0.60 / 58.58 ± 1.44 | |
| diff central / both | 29.71M / 29.97M | 58.26 ± 0.60 / 57.82 ± 1.00 | |
| content "both" (matched to diff both) | 29.97M | 59.68 ± 0.85 | |
| diff dim 64 / 256 | | 58.34 ± 1.23 / 58.15 ± 0.66 | |
| content dim 64 / 256 | | 59.95 ± 0.77 / 59.32 ± 0.61 | |
| diff, RGB/flow split streams | 29.58M | 58.89 ± 1.15 | |
| diff box (window 2 / 4) | 29.71M | 58.52 ± 0.72 / 59.18 ± 1.00 | |
| diff + dropout 0.3 / box2 + dropout 0.3 | 29.71M | 59.17 ± 0.74 / 59.88 ± 1.48 | |
| content + dropout 0.3 | 29.71M | 60.09 ± 0.78 | |
| diff, gated_add (zero-init residual) | 29.78M | 57.96 ± 0.60 | |
| content, gated_add | 29.78M | 59.62 ± 0.69 | |
| diff → regression head only, w 2 / w 4 | 30.04M | 59.45 ± 1.16 / 59.96 ± 0.71 | |
| content → regression head only | 30.04M | 60.23 ± 0.15 | |
| boundary aux head, weight 0.5 / 1.0 / 1.0 σ=1 | 29.65M (train) | 59.74 ± 1.06 / 57.40 ± 1.98 / 57.86 ± 0.76 | |
| diff + boundary aux, weight 0.5 / 1.0 | 30.11M (train) | 53.81 ± 1.58 / 52.48 ± 0.68 | |
| 50-epoch schedule: none / content / diff / diff gated | | 62.26 ± 0.91 / 60.71 ± 1.23 / 56.10 ± 1.72 / 55.17 ± 0.68 | |
| TemporalMaxer (65 ep, last) | 7.12M | 62.29 | |

Notes:

* The content control for `central` and for `box` differences is the same model as plain
  `content`, because the content branch ignores the difference type. Those runs reproduce
  59.48 exactly and are not listed separately.
* The boundary head is training-only; its parameters are not used at inference.

**Observations**

1. **Every diff setting is below its content control, and every control is below plain
   ActionFormer.** Changing where the signal enters (input, gated residual, regression head
   only), its form (lag, central, both, box windows, split streams), its width, regularisation
   (dropout) or schedule (50 epochs) never reverses either gap.
2. **Fast start, early plateau** (`fig_dev_curves.png`). At epoch 15, diff (lag 4) is at 49.2
   against 45.2 for the baseline. By epoch 25 they are level, and the baseline keeps improving to
   epoch 35 (and 62.3 at epoch 50) while diff stays flat. Dropout on the branch recovers about
   1.5–2 points. This is the signature of an easy-to-fit but poorly generalising cue, on only 160
   training videos.
3. **Explicit boundary supervision hurts too**, and more so together with the diff branch.
   Peak-shaped start/end targets at feature stride 4 seem to compete with ActionFormer's
   centre-sampling regression rather than help it.
4. **Post-hoc snapping** of predicted starts and ends to the nearest windowed-difference peak
   (`track_a/tracka/refine.py`; 54-config grid on dev) gains at most +0.16 (baseline) and +0.38 (diff) on
   dev, which is within noise. The config chosen on dev (w 4, radius 0.25 s, α 0.25) changes test
   by −0.19 (baseline), −0.20 (content) and −0.03 (diff).

## 4. Test results (213 videos, train+dev → test, 3 seeds)

`results/tracka/summary_test.md`, `fig_test_bars.png`. The core comparison (none, content, diff)
and TemporalMaxer were fixed in advance. The other four rows are the two best diff variants on
dev (regression-head w4, box2 + dropout), each run on test with its matched control.

| Setting | inference params | mAP@0.3 | @0.4 | @0.5 | @0.6 | @0.7 | **avg mAP** |
|---|---|---|---|---|---|---|---|
| ActionFormer, released checkpoint (reference) | 29.25M | | | | | | 66.82 |
| **ActionFormer** | 29.25M | 81.35 | 77.24 | 70.36 | 57.44 | 42.68 | **65.81 ± 0.26** |
| + content branch | 29.71M | 81.26 | 77.12 | 69.74 | 57.06 | 42.55 | 65.55 ± 0.33 |
| + diff branch | 29.71M | 78.72 | 73.52 | 65.59 | 53.53 | 38.66 | 62.00 ± 0.15 |
| + diff, split streams | 29.58M | 80.40 | 75.94 | 67.64 | 55.95 | 40.49 | 64.08 ± 0.13 |
| + box diff + dropout | 29.71M | 79.78 | 74.99 | 66.45 | 54.55 | 40.05 | 63.16 ± 0.72 |
| + content + dropout | 29.71M | 81.40 | 77.13 | 69.56 | 57.18 | 42.43 | 65.54 ± 0.65 |
| + diff → regression head (w4) | 30.04M | 81.12 | 77.14 | 70.01 | 58.46 | 43.44 | 66.03 ± 0.33 |
| + content → regression head | 30.04M | 81.80 | 77.72 | 70.78 | 58.72 | 43.00 | **66.40 ± 0.35** |
| TemporalMaxer | 7.12M | 79.68 | 75.74 | 67.57 | 56.55 | 41.85 | 64.28 ± 0.12 |

(Means over 3 seeds; per-threshold standard deviations are in `summary_test.md`.)

* Test reproduces the dev ranking. diff vs content: −3.55 (input branch), −2.38 (box +
  dropout) and −0.37 (regression head). The split-stream variant halves the loss but is still
  −1.7 below the baseline.
* The regression-head adapter helps a little, **with or without** the difference
  (+0.22 / +0.59). The extra regression capacity matters, not the difference cue.
* **Update with 7 seeds (Section 6b):** ActionFormer 65.96 ± 0.29, diff → regression head
  66.01 ± 0.24, content → regression head 66.21 ± 0.40. The +0.59 above was seed noise.
* TemporalMaxer, run under the same no-test-selection rule, is 1.5 below ActionFormer at a quarter
  of the parameters. Its dev curve peaks at epoch 40 (63.8) and then decays. Its published number
  depends on early stopping on test.

## 5. Error analysis

`results/tracka/errors_{test,dev}.json`, `fig_errors_test.png`, `timelines_test.png`.

The breakdown follows DETAD at tIoU 0.5, over the top-G detections per class (G = number of GT
instances). Boundary error is measured on true positives; recall by GT duration uses the top 1×
detections per video. Test, mean of 3 seeds:

| Setting | TP | localisation | confusion | background | start MAE | end MAE | R@0.5 <3 s | 3–6 s | >6 s |
|---|---|---|---|---|---|---|---|---|---|
| ActionFormer | **.774** | .111 | .034 | .075 | .66 s | .46 s | .708 | .828 | .850 |
| + content | .768 | .115 | .040 | .070 | .64 | .47 | .703 | .818 | .847 |
| + diff | .743 | .127 | .047 | .076 | .68 | .50 | .658 | .796 | .837 |
| + diff split | .756 | .124 | .041 | .072 | .65 | .49 | .682 | .806 | .850 |
| + diff → reg | .769 | .120 | .033 | .072 | .64 | .46 | .711 | .818 | .845 |
| + content → reg | .773 | .113 | .034 | .072 | .63 | .46 | .713 | .823 | .850 |
| TemporalMaxer | .767 | .116 | .041 | .069 | **.62** | **.45** | .696 | .821 | .838 |

* Localisation errors are the dominant failure for every model (11–13% of top detections),
  followed by background false positives (7%). Confusions are rare (3–5%).
* **The diff branch makes localisation worse, not better.** It has +1.6 points of localisation
  error, larger start and end MAE, and its biggest recall drop is on short actions (<3 s: 0.708
  → 0.658). Short actions are exactly the case the difference was meant to help.
* Starts are harder than ends for all models (MAE 0.62–0.68 s vs 0.45–0.50 s), matching the
  wider start profile in Section 2. TemporalMaxer has the tightest boundaries but slightly lower
  recall.
* `timelines_test.png` shows GT and the predictions of each setting (score ≥ 0.2) for 6 random
  test videos.

## 6. Cost

Feature-only forward pass on the 213 test videos (337k feature steps), batch 1, one
24 GB GPU. Timings were taken **while other jobs shared the GPU and CPU**, so they are only
indicative. A clean measurement of the released ActionFormer gave 90 ms/video and 0.59 GB.

| Setting | inference params | ms / video | peak GPU memory |
|---|---|---|---|
| ActionFormer | 29.25M | 147 | 0.65 GB |
| + content / + diff branch | 29.71M | 157 / 178 | 0.76 GB |
| + diff split | 29.58M | 211 | 0.75 GB |
| + diff / content → reg head | 30.04M | 135 / 160 | 0.65 GB |
| TemporalMaxer | 7.12M | 163 | 0.43 GB |

Training: about 20 s per epoch, so roughly 12–15 min per 35-epoch ActionFormer run on one GPU
with two jobs per GPU. In total about 150 training runs were used for this report.

## 7. Recognition baseline: SVM on pooled I3D features

`track_a/tracka/svm_baseline.py`, `results/tracka/svm/svm_results.json`. This is trimmed-segment
classification over the 20 classes. Segment features are pooled from the steps inside each GT
interval. Hyper-parameters (normaliser, PCA width, C, γ) are chosen by 5-fold GroupKFold
(grouped by video) on the 200-video training pool; the model is refit and evaluated once on the
test segments. CliffDiving/Diving duplicates are dropped.

| Pooling | Stream | Model | CV acc | Test acc | Test macro-F1 | PCA chosen |
|---|---|---|---|---|---|---|
| mean | RGB | linear | 84.0 ± 4.1 | 88.4 | 84.9 | none |
| mean | RGB | RBF | 85.3 ± 3.1 | 88.6 | 86.1 | none |
| mean | flow | linear | 77.2 ± 7.0 | 87.4 | 81.8 | 256 |
| mean | flow | RBF | 79.3 ± 4.1 | 87.0 | 81.9 | none |
| mean | RGB+flow | linear | 87.6 ± 4.1 | 91.5 | 88.7 | none |
| mean | RGB+flow | RBF | 87.9 ± 2.0 | 91.1 | 88.9 | none |
| max | RGB | linear | 85.6 ± 4.4 | 89.6 | 86.6 | none |
| max | RGB | RBF | 87.3 ± 2.4 | 89.5 | 86.3 | none |
| max | flow | linear | 79.2 ± 7.0 | 87.7 | 82.3 | 256 |
| max | flow | RBF | 80.7 ± 3.9 | 88.5 | 84.1 | none |
| max | RGB+flow | linear | 89.2 ± 3.3 | 92.7 | 90.5 | none |
| max | RGB+flow | RBF | 90.3 ± 1.9 | **93.0** | 91.3 | none |
| meanmax | RGB | linear | 86.2 ± 3.6 | 89.7 | 86.7 | none |
| meanmax | RGB | RBF | 87.6 ± 2.2 | 89.8 | 86.6 | 256 |
| meanmax | flow | linear | 79.7 ± 6.7 | 87.9 | 82.5 | none |
| meanmax | flow | RBF | 81.2 ± 3.5 | 88.5 | 84.1 | none |
| meanmax | RGB+flow | linear | 89.1 ± 3.3 | 92.8 | 90.7 | none |
| meanmax | RGB+flow | RBF | 90.0 ± 2.0 | 92.9 | 91.2 | none |
| meanstd | RGB | linear | 86.1 ± 3.5 | 89.1 | 85.8 | 256 |
| meanstd | RGB | RBF | 86.8 ± 2.2 | 89.2 | 85.7 | none |
| meanstd | flow | linear | 78.9 ± 6.7 | 88.4 | 83.1 | none |
| meanstd | flow | RBF | 81.1 ± 4.1 | 88.0 | 83.5 | none |
| meanstd | RGB+flow | linear | 89.0 ± 3.5 | 92.0 | 89.5 | none |
| meanstd | RGB+flow | RBF | 89.3 ± 2.2 | 92.0 | 90.0 | none |

All 24 combinations finished. The setting with the best CV accuracy is **max pooling, RGB+flow,
RBF SVM: CV 90.3, test 93.0%** (best linear: max, RGB+flow, test
92.7%). RGB+flow > RGB > flow for every pooling; max-type pooling
(max, mean+max) beats mean by about 1 point; RBF and linear differ by < 0.5 point with both
streams. PCA (64 / 256) was chosen by CV in only 4 of 24 cases, so dimensionality reduction
does not help here. The largest confusion is CricketBowling vs CricketShot. Given ground-truth
segments, recognition is about 93% accurate. Together with the low confusion rate in Section 5,
this says THUMOS detection is limited by **where** actions are, not **what** they are.

## 6b. Confirmation of the candidate improvements

`track_a/scripts/tracka_confirm.sh` (47 runs), `python -m tracka.confirm`,
[`TRACKA_CONFIRMATION.md`](TRACKA_CONFIRMATION.md).

* CV: 5 video-level folds of the 200 training-pool videos (fold 0 = the dev split; folds 1–4
  from `track_a/tracka/cv_folds.py`, stratified by dominant class), seeds 0 and 1, no test data.
* Test: baseline and both regression-head adapters at 7 seeds (0–6, settings unchanged);
  the 50-epoch schedule (selected on dev) at 3 seeds.

| candidate − ActionFormer | CV mean Δ | folds Δ>0 | paired t p (n=5) | test Δ | Welch p | bootstrap 95% CI |
|---|---|---|---|---|---|---|
| content → regression head | +0.06 | 2/5 | 0.91 | +0.26 | 0.20 | [−0.08, +0.60] |
| diff → regression head | −0.03 | 3/5 | 0.92 | +0.06 | 0.69 | [−0.20, +0.31] |
| 50 epochs | +0.28 | 3/5 | 0.26 | −0.77 | 0.15 | [−1.30, −0.16] |

* None of the candidates is confirmed. The baseline itself ranges from 61.2 to 68.7 dev mAP across
  folds, with a seed sd of ≈0.3, so a single 40-video dev split cannot resolve differences below
  about 0.5–1 mAP.
* diff and content adapters do not differ on CV or test, which confirms again that the difference
  carries no extra information.

## 8. Conclusions

1. On THUMOS14 I3D features, an explicit temporal-difference input does not improve ActionFormer.
   Across 20+ variants and 3 seeds each, diff never beats its capacity-matched content control
   on dev or test. The best test configuration, a content adapter on the regression head
   (66.21 with 7 seeds), contains no difference at all, and its +0.26 over the baseline is not
   significant and not supported by 5-fold CV (Section 6b). No variant we tried beats plain
   ActionFormer.
2. The change signal between neighbouring 16-frame I3D clips is a weak and confounded boundary
   cue (AUC ≈ 0.65). ActionFormer's local-window transformer can already compute such contrasts
   from x, so an explicit copy mostly adds an easy-to-overfit shortcut. Learning is faster early,
   but generalisation is worse with 160–200 training videos.
3. The remaining error is localisation, especially at starts and for short actions. The
   difference cue, used as input, as supervision or as post-hoc snapping, made these slightly
   worse. Better boundary precision probably needs finer temporal features (smaller stride) or
   stronger boundary modelling than a first-order difference of stride-4 clip features.

## 9. Reproduction

```bash
bash track_a/scripts/tracka_experiments.sh prepare|explore|svm|pretrained|dev|ablate|boundary|fusion|final|tm
bash track_a/scripts/tracka_round3.sh                                       # reg-head / box / dropout (dev)
python -m tracka.refine tune --settings af_dev af_dev_diff          # post-hoc snapping, dev
python -m tracka.refine apply --settings af_final af_final_content af_final_diff
python -m tracka.summarize --split dev --epoch 35 ; python -m tracka.summarize --split test
python -m tracka.error_analysis --split test --settings af_final ... --timelines 6
python -m tracka.confirm                                             # 5-fold CV + multi-seed statistics
.venv-tracka/bin/python -m pytest track_a/tests_tracka -q                    # 25 tests
```

The dev-selected test variants were launched by hand. Their commands are `tracka.run train
track_a/configs/af_final{,_diff,_content}.yaml --seed S --tag T --set …`, with the exact `--set`
values recorded in each run's `config.yaml`.
