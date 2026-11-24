# Track B: structured visual decisions for action recognition and detection

> Part of the [CS5489 project repository](../README.md). Run every command below from the
> **repository root** after `source env.sh` (it puts `track_a/` and `track_b/` on `PYTHONPATH`).

This is CS5489 project Track B. It turns video into action classes and
temporal intervals by asking a decision model one binary question per action
class about a contact sheet of ordered frames.

```
untrimmed video ──► sliding windows (center t, span W) ──► ordered frames ──► contact sheet
                                                                                   │
              20 class questions sharing one visual context  ◄─────────────────────┘
                                   │
          backend: local Visual Jev │ unadapted Qwen3-VL │ TypeSafe Jev API │ MOCK
                                   ▼
              P(yes) per class per window ──► smoothing ──► background rejection
                                   ──► intervals ──► NMS ──► (class, start, end, confidence)
```

* **Recognition.** Classify a supplied annotated segment: frames are sampled
  across the segment and the predicted class is the argmax of P(yes).
  Reported as accuracy.
* **Detection.** Process the full untrimmed video. Windows run every
  `stride_s` seconds, and each window asks whether an action is happening at
  its **central moment** (the red-outlined frame), with the other frames as
  context. Score sequences are aggregated into intervals. Ground-truth
  boundaries are never used. Reported as mAP at tIoU 0.3:0.1:0.7.
* **Backends** take the same image, shared context and question texts:
  * `visual_jev`: frozen Qwen3-VL-4B-Instruct plus the released answer-SFT
    LoRA. It runs upstream's own code (`third_party/Visual-Jev`), so the
    prompt layout and LM-head readout match the model card. P(yes) is the
    softmax over the " A"/" B" logits for options [yes, no]. Questions share
    the image prefix and run as one batch.
  * `qwen_base`: the same backbone and readout without the adapter. This is
    the proposal's supporting control.
  * `jev_api`: TypeSafe `POST /v1/systemone`. The sheet is sent as an image
    asset in `state`, with one `noul` question per class.
  * `videojev`: VideoJev-4B (MCG-NJU/VideoJev), which reads the **video
    itself** instead of a contact sheet. Detection asks one `grounding`
    question per class after a shared video prefix; each candidate (one frame
    pair, 0.5 s at 4 fps) gets an independent sigmoid probability, and those
    form the same [T × 20] score cache the other backends write. Upstream's
    one-interval-per-query decoder is not used. Recognition asks one 20-option
    `choice` question per segment. Runs in its own venv (see below).
  * `mock`: a colour oracle for synthetic verification only.

## Status: what has and has not been run

| Item | Status |
|---|---|
| Unit tests (49): API spending cap and ledger, frame reordering, CV aggregation tuning, sharding, window timestamps, frame order after sampling and after real ffmpeg decoding, contact-sheet layout and size limits, mock and API backend interfaces, credential handling, missing-asset errors, background rejection, interval aggregation, NMS, mAP/accuracy, THUMOS14 parsing and splits | **pass** on synthetic inputs |
| `python -m trackb smoke`: unit tests, then the CLI pipeline end to end on synthetic colour-coded videos with the **mock** backend (recognize → score-videos → tune on dev → detect on test), in memory and via real mp4 files decoded by ffmpeg, plus a check that torch/transformers were never imported | **pass**. Its 1.0 accuracy and mAP are mock-oracle numbers that only show the plumbing is correct. **They are not results.** |
| Local-backend glue (`track_b/tests_glue/`): P(yes) readout, question chunking, option-order debiasing, adapter versus no-adapter, offline env, all against a fake upstream `VDM` on CPU torch | **pass** |
| Jev API request construction (`api-dry-run`), and response parsing and retries against a fake HTTP session | **pass** |
| Model checkpoints (Qwen3-VL-4B, Visual Jev adapter seeds 0–2) and THUMOS14 (official annotations, 200 + 213 annotated videos) | **downloaded**, SHA-256 checked; see [`DOWNLOADS.md`](../DOWNLOADS.md) |
| GPU model environment (`.venv`: torch 2.14.0+cu126, transformers 5.17.0, peft 0.21.0) | **installed**; CUDA works on driver 550 |
| Upstream quickstart with the local weights, offline | **matches the model card**: `incorrect_question` 0.965 (card: 0.966) |
| Real Visual Jev pipeline, small check (`runs/check_visual_jev/`) | **run** on 40 dev segments (2 per class) and 2 short dev videos. This is a feasibility check, not a result. About 0.55 s per 20-question sheet on one RTX 3090, peak 10.4 GiB |
| Jev API inference | **run** within a $3 cap: dev+test recognition, dev detection, detection on a 54-video test subset; $2.06 spent (`runs/api_spend.json`) |
| THUMOS14 experiments (recognition and detection, dev ablations, test, learned heads) | **run** 2026-10-18; see [`results/trackb/RESULTS.md`](../results/trackb/RESULTS.md) |
| VideoJev-4B backend (`.venv-videojev`, `track_b/configs/thumos14_videojev.yaml`) | **run** 2026-10-20 zero-shot on dev and test: 0.158 test detection mAP (0.235 with the zero-shot class gate, `track_b/configs/thumos14_videojev_gate.yaml`), 0.794 test recognition accuracy; RESULTS.md §9 |

## Layout

```
track_b/
  trackb/               framework package (python -m trackb ...)
    video.py            ffprobe/ffmpeg reader (decord optional), synthetic video
    windows.py          window centers/spans, frame times for windows and segments
    contact_sheet.py    chronological row-major grid, labels, center highlight, API size limits
    questions.py        per-class question templates and shared context
    backends/           base interface, mock, visual_jev (local), jev_api, videojev (local, whole video)
    pipeline.py         recognition runner, per-window scoring with resumable caches
    aggregation.py      smoothing, background rejection, intervals, NMS
    evaluation.py       accuracy, ActivityNet-style mAP at tIoU thresholds
    tuning.py           grid search of aggregation settings on dev caches
    data/               THUMOS14 (official txt or ActionFormer json), synthetic data
    analysis/           experiment analyses and figures (results/trackb/)
    finetune/           VideoJev LoRA fine-tuning
    offline.py, credentials.py, assets.py, smoke.py, cli.py
  configs/              base.yaml, thumos14_*.yaml, smoke_mock.yaml, ablations/
  scripts/              setup_env.sh, reproduce_experiments.sh, make_main_jobs.py, run_videojev_lora.py, link_thumos_videos.py
  tests_trackb/         unit tests (run by `python -m trackb smoke`)
  tests_glue/           glue tests needing torch
  requirements-*.txt    core / model / analysis / videojev environments
  docs/                 Track B architecture page (EN / ZH)
scripts/                shared download helpers (download_assets.sh, hf_fetch.py, gpu_queue.py)
third_party/Visual-Jev  upstream code @ a392eae (source only; no weights)
third_party/VideoJev    upstream code @ 7f8b38a (reference; the checkpoint ships the same inference code)
DOWNLOADS.md            large-asset manifest with sizes and commands
```

## Setup

Core dependencies cover the smoke test, the API backend and evaluation:
numpy, Pillow, PyYAML and requests, plus system ffmpeg, which is already
installed. Create the project venv with:

```bash
bash track_b/scripts/setup_env.sh core
```

The local model backend needs the model environment (torch 2.14.0 cu126 plus
the upstream-pinned transformers 5.17.0 and peft 0.21.0, several GB). See
`track_b/requirements-model.txt` and [`DOWNLOADS.md`](../DOWNLOADS.md):

```bash
bash track_b/scripts/setup_env.sh model
```

The models and data listed in [`DOWNLOADS.md`](../DOWNLOADS.md) are already downloaded (`bash scripts/download_assets.sh <target>` re-fetches or resumes them). Check everything with:

```bash
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml
```

## Smoke test (no weights, data or network)

```bash
.venv/bin/python -m trackb smoke
```

It writes example contact sheets to `runs/smoke/sheets/` and prints `SMOKE TEST
PASSED (synthetic/mock; not a benchmark)`. The torch-based glue tests run
separately:

```bash
.venv/bin/python -m unittest discover -s track_b/tests_glue -t track_b
```

## Real runs, once the assets are in place

The commands below use `PY=.venv/bin/python` (or any env with the model
dependencies). The protocol is: settings are selected on `dev` (a video-level
subset of the 200-video training pool, `data.dev`), and the 213 test videos
are touched only by the final runs. Test runs require `--allow-test`, and
`tune` refuses the test split.

```bash
$PY -m trackb make-splits --config track_b/configs/thumos14_visual_jev.yaml
```

Local Visual Jev, development phase:

```bash
$PY -m trackb recognize --config track_b/configs/thumos14_visual_jev.yaml --split dev
```

```bash
$PY -m trackb score-videos --config track_b/configs/thumos14_visual_jev.yaml --split dev
```

```bash
$PY -m trackb tune --config track_b/configs/thumos14_visual_jev.yaml --split dev
```

```bash
$PY -m trackb detect --config track_b/configs/thumos14_visual_jev.yaml --split dev
```

Final evaluation, once settings are frozen:

```bash
$PY -m trackb recognize --config track_b/configs/thumos14_visual_jev.yaml --split test --allow-test
```

```bash
$PY -m trackb score-videos --config track_b/configs/thumos14_visual_jev.yaml --split test --allow-test
```

```bash
$PY -m trackb detect --config track_b/configs/thumos14_visual_jev.yaml --split test --allow-test
```

`detect` uses `runs/<name>/tuned_aggregation.json` when it exists (selected on
dev). `--config-params` uses the config's `aggregation` block instead, and
`--params file.json` uses a given file. For a quick first try, add
`--limit 3` to `score-videos` / `detect`, or `--per-class 2` to `recognize`.

**Speed and multiple GPUs:** one window costs about 0.55 s on an RTX 3090,
so the 46k test windows at a 1 s stride take ≈7 GPU-hours. Score caches are
per video, so you can shard across GPUs by running `score-videos` in parallel
with disjoint `--videos` lists and different `--set visual_jev.device=cuda:N`.
Run `detect` once all of them finish.

**Unadapted Qwen3-VL control:** run the same commands with
`track_b/configs/thumos14_qwen_base.yaml`.

**TypeSafe Jev API comparator:** same commands with
`track_b/configs/thumos14_jev_api.yaml`. First inspect a request without sending it,
then send exactly one small request to confirm the key and endpoint work:

```bash
$PY -m trackb api-dry-run --config track_b/configs/thumos14_jev_api.yaml
```

```bash
$PY -m trackb api-test --config track_b/configs/thumos14_jev_api.yaml
```

API runs log input tokens and an estimated cost (`price_per_mtok`) in
`runs/<name>/score_videos_*_summary.json`. If the budget requires a subset,
pass the same `--videos ...` (or `--limit`) to every system in the
comparison. Window scoring is resumable: per-video score caches are keyed by
backend and settings, so changing prompts or sampling starts a fresh cache
and never reuses stale scores.

**VideoJev backend:** separate environment `.venv-videojev` (Python 3.12,
torch 2.8.0+cu128, transformers 5.14.1, flash-attn, flash-linear-attention,
causal-conv1d; `track_b/requirements-videojev.txt` has the exact steps), checkpoint
`models/VideoJev-4B` (`bash scripts/download_assets.sh videojev`). Same
commands with `track_b/configs/thumos14_videojev.yaml` and `PY=.venv-videojev/bin/python`.
Videos longer than 120 s are scored in overlapping 120 s chunks whose
candidates share one 0.5 s grid. Every grounding question lists all candidate
timestamps, so the 20 questions make up ~70% of the sequence. A 120 s chunk is
about 60k tokens and peaks at 16.7 GiB on an RTX 3090; 240 s chunks run out of
memory there. Feasibility check (`runs/check_videojev/`, 3 dev videos; not a result): about 15 s of GPU
time per 120 s chunk once warm, i.e. ≈0.15 GPU-s per video second (test set
≈2 GPU-hours, vs ≈7 for Visual Jev), plus ≈0.035 s of CPU frame decoding per
video second. The fla Triton kernels compile once per new sequence length
(up to ~15 s, cached in `~/.triton`). Recognition: ≈0.24 s per segment on the
full test run.

**VideoJev class gate (zero-shot):** `score-gate` asks VideoJev one 20-option
"which action?" question per detection chunk and caches the class
probabilities next to the detection scores. The aggregation option `gate`
(`none`, `video|chunk:soft<alpha>`, `video|chunk:top<k>`) reweights or removes
classes with them before intervals are formed. `track_b/configs/thumos14_videojev_gate.yaml`
reuses the ungated scores and puts the gate options in the dev tuning grid.

**Overrides without editing files:** for example

```bash
$PY -m trackb score-videos --config track_b/configs/thumos14_visual_jev.yaml --split dev --set detection.stride_s=0.5 --set detection.span_s=6 --set visual_jev.device=cuda:1
```

## Outputs (`runs/<name>/`)

* `recognition_<split>_<backend>.jsonl`: per segment, P(yes) for all classes,
  the prediction and the sampled frame times. `..._metrics.json` holds
  accuracy, mean-class accuracy, top-3, per-class results, the confusion
  matrix and backend cost statistics.
* `scores/<backend>_<hash>/<video>.npz`: window centers, P(yes) [T×20],
  duration, stride and per-window latency.
* `detections_<split>_<backend>.json`: ActivityNet-style
  `{"results": {video_id: [{"label", "label_id", "segment": [start, end], "score"}]}}`,
  with a `.csv` copy. `detection_<split>_<backend>_metrics.json` holds mAP per
  tIoU, their average and per-class AP.
* `tuned_aggregation.json`, `tuning_table.json`: dev grid-search results.
* `sheets/`: example contact sheets, exactly as each backend received them.

## Key settings (`track_b/configs/base.yaml`)

* `detection`: `stride_s` (1.0), `span_s` (8.0), `n_frames` (9, odd so the
  middle tile is the center), `edge_mode` (clamp/shift), and the detection
  sheet layout (3×3, centre outlined in red).
* `recognition`: `n_frames`, `sampling` (centered/endpoints) and `min_span_s`.
* `questions`: shared-context and question templates. The class descriptions
  are in `track_b/configs/thumos14_classes.yaml`, with optional per-class full-text
  overrides. An optional `background_question` enables the `background`
  rejection rule.
* `aggregation`: `smooth_kernel_s`, `thresholds` (several thresholds give
  multi-scale candidates), `rejection` (threshold / relative / background),
  `merge_gap_s`, `min_duration_s`, `score_type` (mean / max / contrast) and
  NMS (`hard` / `soft`).
* `visual_jev`: local paths, `device`, `dtype`, `max_pixels` /
  `enforce_max_pixels`, `execution_path`, `debias_option_order` and
  `return_features`.
  * **Pixel budget.** `max_pixels` only takes effect with
    `enforce_max_pixels: true`. With transformers 5.17 the image processor
    keeps its budget in a `SizeDict`, which the original setter missed, so
    every sheet was (and by default still is) encoded at full size: an
    888×510 3×3 sheet becomes 448 visual tokens. Enforcing the adapter's
    training budget (200704 px, 180 tokens) lowered dev recognition accuracy
    from 0.736 to 0.684, so full size is the selected setting. The flag keeps
    the score-cache keys of earlier runs valid.
  * `return_features: true` also saves frozen representations (per-tile
    vision-tower tokens, LM summaries, yes/no logit margins) next to the
    scores, for the learned-head experiments. P(yes) is bit-identical either way.
* `recognition.frame_order` / `detection.context_order`: `ordered`
  (default), `shuffled` or `reversed`, for the temporal-order ablations
  (detection keeps the outlined centre frame in place).
* `api`: `model` is pinned to `jev-1.13.0` (the `jev-latest` alias moves), and
  also sets the transport, JPEG quality and concurrency. `budget_usd` is a
  hard spending cap checked before every request against the cumulative
  ledger `spend_ledger` (`runs/api_spend.json`), shared safely across threads
  and processes.

## Notes on the comparison

* **Matched inputs:** the same sheet image, shared context and question
  texts. The API's question text gets one extra sentence pointing at the
  `contact_sheet` state field, as the TypeSafe docs recommend. The readouts
  differ by design: Visual Jev gives P(yes) normalised over {yes, no} from its
  LM head, while Jev gives a calibrated `noul` probability. Thresholds are
  therefore tuned per backend on dev.
* The released adapter was trained on single images with 2–4 options (GQA and
  SNLI-VE). Contact sheets, temporal questions and the 20-question fan-out are
  outside its tested coverage, which is exactly what this study measures.
* The TypeSafe docs label image input as "dreamer-ready": the format and
  accuracy can change between releases. Log the `models_answered` field in
  run summaries.
* **Later extensions (not implemented):** fine-tuning the local model itself
  (the experiments only train light heads on its frozen features), and
  streaming / online detection.

## Experiments (2026-10-18)

Results, figures, tables and the full account of what was run are in
[`results/trackb/RESULTS.md`](../results/trackb/RESULTS.md).
`bash track_b/scripts/reproduce_experiments.sh <stage>` re-runs every stage in order
(`data`, `rec-ablation`, `det-ablation`, `main`, `api`, `analysis`).
Additions to the framework for these experiments:

* `--shard k/n` on `recognize` and `score-videos` (one process per GPU slot),
  and `scripts/gpu_queue.py`, which runs a job list over GPU slots with
  `CUDA_VISIBLE_DEVICES` pinning and capped CPU threads per job.
* `tune --cv K`: K-fold video-grouped cross-validated mAP of the
  aggregation grid search (`tuning.cv_grid_search`).
* `trackb/analysis/`: data exploration, ablation summaries, learned heads on
  frozen features (scikit-learn), API comparison, error analysis, cost
  benchmark and report figures (`track_b/requirements-analysis.txt`; no torch needed
  except `exec_paths` and `cost_bench`).
