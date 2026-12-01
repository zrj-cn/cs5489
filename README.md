# Action Recognition and Detection: Temporal Modeling vs. Structured Decision Making

**English** | [中文](README_zh.md)

CS5489 course project · Rui XU · Yiwen ZHANG · Rujie ZHENG

We study temporal action recognition and detection on **THUMOS14** (20 sports classes; 200 training videos, 213 test videos) along two tracks:

| | **Track A — temporal modeling** ([`track_a/`](track_a/)) | **Track B — structured visual decisions** ([`track_b/`](track_b/)) |
|---|---|---|
| Input | pre-extracted two-stream I3D features | video frames (contact sheets) or the raw video |
| Method | ActionFormer + a feature-**difference** branch, each variant paired with a parameter-matched *content* control; TemporalMaxer; SVM baselines | a vision-language model answers one yes/no question per class per window; scores are aggregated into intervals; class gate, logistic-regression heads, LoRA |
| Question | Does an explicit difference signal help locate action boundaries? | Can a decision model detect actions? At what accuracy and cost? |

## Main results (test set, 213 videos, average mAP over tIoU 0.3–0.7)

| System | avg mAP (%) |
|---|---|
| ActionFormer (7 seeds) | **65.96 ± 0.29** |
| ActionFormer + content control / + difference branch | 65.55 / 62.00 |
| TemporalMaxer | 64.28 |
| Track B: Visual Jev zero-shot → VideoJev + class gate → + logit head → **LoRA** | 8.55 → 23.46 → 32.59 → **40.61** |
| Recognition with GT boundaries: RBF SVM on pooled I3D / VideoJev zero-shot | 93.0% / 79.4% accuracy |

- **Track A is a negative result.** No difference variant (30+ settings) beats its capacity-matched control. The two candidate improvements that looked promising were checked with 5-fold grouped CV and 7 seeds, and neither holds up.
- **Track B can detect actions but stays far behind.** Its inference cost is 2–3 orders of magnitude higher.
- **The shared bottleneck is localisation, not recognition.**

All hyper-parameters were chosen by **video-grouped 5-fold cross-validation** inside the 200 training videos. Each test number comes from a single evaluation of a setting fixed beforehand. Full experiment records: [`results/tracka/REPORT.md`](results/tracka/REPORT.md) (Track A), [`results/trackb/RESULTS.md`](results/trackb/RESULTS.md) (Track B). CV and multi-seed confirmation: [`results/tracka/TRACKA_CONFIRMATION.md`](results/tracka/TRACKA_CONFIRMATION.md).

## Repository layout

```
env.sh               source this first: puts track_a/ and track_b/ on PYTHONPATH
DOWNLOADS.md         every external asset: source, size, checksum, destination
scripts/             shared helpers: download_assets.sh, hf_fetch.py, gpu_queue.py
track_a/             Track A — see track_a/README.md
  tracka/            package: diff_model, run (train/eval), splits, cv_folds, svm_baseline, analysis, ...
  configs/           ActionFormer / TemporalMaxer configs (dev → final)
  scripts/           tracka_experiments.sh (stage runner), tracka_round3.sh, tracka_confirm.sh
  tests_tracka/      25 tests (synthetic data, incl. end-to-end train → eval)
  requirements.txt   .venv-tracka (Python 3.11, torch 2.14 cu126)
track_b/             Track B — see track_b/README.md
  trackb/            package: python -m trackb <command>; backends/, analysis/, finetune/
  configs/           Visual Jev / Qwen3-VL / Jev API / VideoJev configs, ablations/
  scripts/           setup_env.sh, reproduce_experiments.sh, run_videojev_lora.py, ...
  tests_trackb/      unit tests (run by `python -m trackb smoke`)
  tests_glue/        glue tests for the local model backend (needs torch)
  requirements-*.txt core / model / analysis (.venv), videojev (.venv-videojev)
results/             experiment results of both tracks (summary tables, records, detections)
```

The following are **not in git** and are created locally: `data/` (except `data/splits/`), `models/`, `runs/`, `third_party/`, `api/` (API key), and the `.venv*` environments.

## Data

**Dataset: THUMOS14** (temporal action detection, 20 sports classes). Official page: <https://www.crcv.ucf.edu/THUMOS14/>. We use only the videos that have temporal annotations: the 200 validation videos (our training pool) and the 213 test videos. **No data is included in this repository** except our split file `data/splits/thumos14_trackb.json` (train 160 / dev 40 / test 213, video IDs only).

### Where to download it

| What | Needed by | Source (exact URL) | Size |
|---|---|---|---|
| Temporal annotations (validation, test) | Track B | <https://www.crcv.ucf.edu/THUMOS14/Validation_set/TH14_Temporal_annotations_validation.zip>, <https://www.crcv.ucf.edu/THUMOS14/test_set/TH14_Temporal_annotations_test.zip> | 0.2 MB each |
| Videos (the 413 annotated mp4 files) | Track B | official archives `https://storage.googleapis.com/thumos14_files/TH14_{validation,Test}_set_mp4.zip` returned HTTP 403, so we use the Hugging Face mirror of the original files: <https://huggingface.co/datasets/athar0315/Thumos14> | 34.8 GB |
| Two-stream I3D features + annotation json (released by ActionFormer) | Track A | Google Drive <https://drive.google.com/file/d/1zt2eoldshf99vJMDuu8jqxda55dCyhZP> (linked from the [ActionFormer README](https://github.com/happyharrycn/actionformer_release)); md5 `375f76ffbf7447af1035e694971ec9b2` | 4.74 GB |
| Released ActionFormer checkpoint (optional setup check) | Track A | Google Drive <https://drive.google.com/file/d/1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY> | 433 MB |

Pretrained models (not data) for Track B: [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), [guanxuyu/visual-jev-4b-answer-sft](https://huggingface.co/guanxuyu/visual-jev-4b-answer-sft), [ZhuYuhan/VideoJev-4B](https://huggingface.co/ZhuYuhan/VideoJev-4B). Sizes, revisions and checksums of every asset are in [`DOWNLOADS.md`](DOWNLOADS.md).

### How to download and preprocess it

`scripts/download_assets.sh` downloads each item, checks it and puts it in place. Run from the repository root:

```bash
source env.sh
# Track A
bash scripts/download_assets.sh tracka-features      # download + md5 check + unpack the I3D features
bash scripts/download_assets.sh tracka-pretrained    # optional
bash track_a/scripts/tracka_experiments.sh prepare   # writes thumos14_tracka.json with our train/dev/test split
# Track B
bash scripts/download_assets.sh thumos-annotations   # download + unzip the official annotations
bash scripts/download_assets.sh thumos-videos        # fetch the 413 annotated videos, link them into videos/{validation,test}
bash scripts/download_assets.sh qwen && bash scripts/download_assets.sh adapter && bash scripts/download_assets.sh videojev
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml   # verifies every path
```

No other preprocessing is needed. Track B decodes frames from the mp4 files on the fly; Track A reads the `.npy` features directly. If you download by hand, place the files exactly as below.

### Where to place it

```
<repository root>/
├── data/
│   ├── splits/thumos14_trackb.json                      (in git) train 160 / dev 40 / test 213
│   └── thumos14/
│       ├── annotations/                                 Track B
│       │   ├── TH14_Temporal_annotations_validation/annotation/<Class>_val.txt
│       │   └── TH14_Temporal_annotations_test/TH14_Temporal_Annotations_Test/annotations/<Class>_test.txt
│       ├── videos/                                      Track B
│       │   ├── validation/video_validation_XXXXXXX.mp4  (200 files)
│       │   └── test/video_test_XXXXXXX.mp4              (213 files)
│       └── actionformer/                                Track A
│           ├── i3d_features/video_*.npy                 (413 files, T × 2048)
│           ├── annotations/thumos14.json                (from the archive)
│           ├── annotations/thumos14_tracka.json         (written by `prepare`)
│           └── pretrained/thumos_i3d_reproduce/         (optional checkpoint)
├── models/                                              Track B
│   ├── Qwen3-VL-4B-Instruct/
│   ├── visual-jev-4b-answer-sft/
│   └── VideoJev-4B/
└── third_party/                                         upstream code (`download_assets.sh third-party`)
```

Run outputs go to `runs/` (created automatically).

## Quick Start

Run every command from the repository root. The commands were tested on Linux with RTX 3090 GPUs (CUDA driver ≥ 550).

### 0. Get the code and set up the environments

Download and unzip this repository (or `git clone https://github.com/zrj-cn/cs5489.git`), then `cd` into it.

```bash
source env.sh                                   # PYTHONPATH for tracka / trackb
bash scripts/download_assets.sh third-party     # ActionFormer, TemporalMaxer, Visual-Jev, VideoJev at pinned commits
```

There are three environments. Create only the ones you need.

```bash
# Track B core + local models + analysis  (.venv, Python 3.11)
bash track_b/scripts/setup_env.sh model
.venv/bin/pip install -r track_b/requirements-analysis.txt

# Track A  (.venv-tracka, Python 3.11)
python3.11 -m venv .venv-tracka
.venv-tracka/bin/pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126
.venv-tracka/bin/pip install -r track_a/requirements.txt
.venv-tracka/bin/pip install --no-build-isolation third_party/actionformer_release/libs/utils   # 1-D NMS

# VideoJev (.venv-videojev, Python 3.12): follow the steps at the top of track_b/requirements-videojev.txt
```

### 1. Sanity checks: no data or weights needed, only the upstream code from step 0 (~3 min)

```bash
.venv/bin/python -m trackb smoke                                          # Track B unit tests + mock end-to-end pipeline
.venv-tracka/bin/python -m pytest track_a/tests_tracka -q                 # Track A: 25 tests, synthetic train → eval
.venv/bin/python -m unittest discover -s track_b/tests_glue -t track_b    # Track B local-backend glue (torch)
```

Expected output: `SMOKE TEST PASSED`, `25 passed`, `OK`.

### 2. Reproduce Track A (I3D features, 5.4 GB; one GPU)

```bash
bash scripts/download_assets.sh tracka-features      # I3D features + annotations (md5-checked)
bash scripts/download_assets.sh tracka-pretrained    # optional: released ActionFormer checkpoint
bash track_a/scripts/tracka_experiments.sh prepare   # writes the train 160 / dev 40 / test 213 split
```

- **Setup check (~5 min):** evaluate the released checkpoint. Expected avg mAP **66.84** (paper: 66.8).

  ```bash
  .venv-tracka/bin/python -m tracka.run eval data/thumos14/actionformer/pretrained/thumos_i3d_reproduce/epoch_034.pth.tar --config track_a/configs/af_reproduce.yaml --gpu 0
  ```

- **Headline result (~25 min per run on an RTX 3090):** ActionFormer, the content control and the difference branch. Train on train+dev, then evaluate once on test.

  ```bash
  for c in af_final af_final_content af_final_diff; do
    .venv-tracka/bin/python -m tracka.run train track_a/configs/$c.yaml --seed 0 --gpu 0
    .venv-tracka/bin/python -m tracka.run eval runs/tracka/$c/seed0 --split test --gpu 0
  done
  .venv-tracka/bin/python -m tracka.summarize --split test       # table of all finished runs
  ```

  Expected: about 66 / 65.5 / 62. Seed-to-seed variation is about ±0.5.

- **Recognition baseline (CPU):** SVM with hyper-parameters selected by grouped 5-fold CV. Expected test accuracy 92.7% (linear) and 93.0% (RBF). The full grid takes 1–2 h on 16 cores. A quick check (linear only, no PCA, 2 folds, ~4 min) is `--models linear --pca 0 --folds 2`; it also gives 92.7%.

  ```bash
  .venv-tracka/bin/python -m tracka.svm_baseline --pool max --stream both
  ```

- **Every experiment, stage by stage:** `bash track_a/scripts/tracka_experiments.sh <stage>`. The stages are prepare, explore, svm, pretrained, dev, ablate, boundary, fusion, final and tm. The CV and multi-seed confirmation runs are in `bash track_a/scripts/tracka_confirm.sh`.

### 3. Reproduce Track B (THUMOS14 videos 35 GB + model weights; GPUs)

```bash
bash scripts/download_assets.sh thumos-annotations
bash scripts/download_assets.sh thumos-videos         # 413 annotated videos (34.8 GB)
bash scripts/download_assets.sh qwen && bash scripts/download_assets.sh adapter    # Visual Jev (Qwen3-VL-4B + LoRA)
bash scripts/download_assets.sh videojev              # VideoJev-4B
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml
```

- **Quick try (a few minutes):** two segments per class, and detection on 3 dev videos.

  ```bash
  C=track_b/configs/thumos14_visual_jev.yaml
  .venv/bin/python -m trackb recognize    --config $C --split dev --per-class 2
  .venv/bin/python -m trackb score-videos --config $C --split dev --limit 3
  .venv/bin/python -m trackb detect       --config $C --split dev --limit 3 --config-params
  ```

- **Full protocol:**
  1. Score on dev, tune the aggregation by grouped CV (`tune`), then run `detect`.
  2. Repeat on test with `--allow-test`.
  3. Run the same commands with `thumos14_qwen_base.yaml`, `thumos14_jev_api.yaml` (paid API, needs a key in `api/jev-api.txt`) or `thumos14_videojev.yaml` (with `.venv-videojev/bin/python`).

  All stages, in the order we ran them, are in `bash track_b/scripts/reproduce_experiments.sh <stage>`. The full command reference is in [`track_b/README.md`](track_b/README.md).

- **Best system, VideoJev LoRA (~6 GPUs, several hours):** trains, selects the epoch and chunk length on dev by CV, and then evaluates on test once.

  ```bash
  .venv-videojev/bin/python track_b/scripts/run_videojev_lora.py --name r16
  ```

## Acknowledgements

This project builds on [ActionFormer](https://github.com/happyharrycn/actionformer_release), [TemporalMaxer](https://github.com/TuanTNG/TemporalMaxer), [Visual-Jev](https://github.com/guanxuyu-sv/Visual-Jev), [VideoJev](https://github.com/MCG-NJU/VideoJev) and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct). All upstream code is used unmodified, from `third_party/`.
