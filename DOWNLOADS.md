# Manual download manifest (Track A and Track B)

Nothing in this framework downloads anything. Model loading uses local paths
only, with Hugging Face offline mode forced on. Every large asset below must
be fetched by you; `scripts/download_assets.sh <target>` wraps the commands,
but no part of the framework runs it.

Status as of 2026-10-18 (VideoJev rows: 2026-10-20): everything below except the optional rows has been
**downloaded** with the commands in this file. Sizes come from the Hub's file
listings, and every LFS file was checked against its SHA-256.

| Asset | Source | Size | Local destination (config key) |
|---|---|---|---|
| `Qwen/Qwen3-VL-4B-Instruct` | Hugging Face | 8.89 GB | `models/Qwen3-VL-4B-Instruct` (`visual_jev.base_model_path`) |
| `guanxuyu/visual-jev-4b-answer-sft`: root (seed 0), `seed1/`, `seed2/` | Hugging Face (Apache-2.0) | 3 × 132 MB | `models/visual-jev-4b-answer-sft` (`visual_jev.adapter_path`, `adapter_subfolder`) |
| Visual-Jev source code | GitHub, commit `a392eae` | ~6 MB | `third_party/Visual-Jev` (`visual_jev.upstream_code_dir`) |
| THUMOS14 temporal annotations (validation + test) | official, crcv.ucf.edu | 0.2 MB each | `data/thumos14/annotations/TH14_Temporal_annotations_{validation,test}` |
| THUMOS14 videos: the 200 validation + 213 test videos with temporal annotations | HF mirror `athar0315/Thumos14` (original mp4 files) | 34.8 GB | `data/thumos14/hf_mirror/videos`, symlinked into `data/thumos14/videos/{validation,test}` |
| `ZhuYuhan/VideoJev-4B` @ `1c1a253` (complete HF package: weights, processor, remote code) | Hugging Face (Apache-2.0) | 8.96 GB | `models/VideoJev-4B` (`videojev.model_path`) |
| VideoJev source code | GitHub `MCG-NJU/VideoJev`, commit `7f8b38a` | ~9 MB | `third_party/VideoJev` (reference; the backend runs the checkpoint's own copy, byte-identical to `videojev_hf/`) |
| Optional: PyTorch 2.14.0 + torchvision 0.29.0 (cu126) plus the HF stack | PyTorch index / PyPI | torch wheel 869 MB + NVIDIA wheels (several GB) | project venv. **Not installed** (see below) |

Source notes:

* The official THUMOS14 **video** archives (`storage.googleapis.com/thumos14_files/TH14_{validation,Test}_set_mp4.zip`)
  returned HTTP 403, so the videos come from the Hugging Face mirror. Only the
  annotated videos are fetched, not all 2584. The mirror's validation
  annotation files are byte-identical to the official ones.
* `crcv.ucf.edu` serves an incomplete TLS certificate chain, so the
  annotations are fetched with `curl -k`.
* Probed after download: all 413 videos are 320×180 at 30, 29.97 or 25 fps.
  The training pool totals 11.6 h, and the test set totals 12.8 h (≈46k
  detection windows at a 1 s stride).
* Known annotation errors: 30 instances **start after their video ends**.
  These are 22 of 29 in `video_test_0000270`, 3 in `video_test_0000814`, 1 in
  `video_test_0001081`, and 2 each in `video_validation_0000856` and
  `video_validation_0000364`. They are kept by default (the standard
  protocol). Use `data.exclude_videos` if you decide otherwise, and report it.
* The official test annotations list 212 videos with instances of the 20
  classes. `video_test_0001292` has only `Ambiguous` segments; it is kept as a
  zero-instance test video, giving the standard 200 / 213 counts.

## Commands

Set up the environment first. Neither command has been run.

```bash
bash track_b/scripts/setup_env.sh core
```

```bash
bash track_b/scripts/setup_env.sh model
```

The `model` step installs torch from `https://download.pytorch.org/whl/cu126`.
Upstream used the cu130 build, which needs a newer driver than this machine's
550 / CUDA 12.4. cu126 builds rely on CUDA 12.x minor-version compatibility
with driver 550. Check `torch.cuda.is_available()` afterwards.

Assets. `scripts/hf_fetch.py` needs only the Python standard library:

```bash
bash scripts/download_assets.sh qwen
```

```bash
bash scripts/download_assets.sh adapter
```

```bash
bash scripts/download_assets.sh adapter-seeds
```

```bash
bash scripts/download_assets.sh thumos-annotations
```

```bash
bash scripts/download_assets.sh thumos-videos
```

For exact reproducibility, pin `QWEN_REV` / `ADAPTER_REV` to commit hashes.

VideoJev (downloaded 2026-10-20, SHA-256 checked; revisions are pinned in the script):

```bash
bash scripts/download_assets.sh videojev
```

```bash
bash scripts/download_assets.sh videojev-code
```

Its environment is a separate venv, `.venv-videojev`; see `track_b/requirements-videojev.txt`.

Then confirm that everything is in place:

```bash
.venv/bin/python -m trackb check-assets --config track_b/configs/thumos14_visual_jev.yaml
```

## Jev API credential

This is not a download. The key is read from `$TYPESAFE_API_KEY` or, failing
that, from `api.key_file`, which defaults to
`api/jev-api.txt` (relative to the repository root). You can
override that path with `$TYPESAFE_API_KEY_FILE`. The key is never printed or
logged, and `api/` is listed in `.gitignore`.

# Track A (ActionFormer / TemporalMaxer), downloaded 2026-11-23

| Asset | Source | Size | Local destination |
|---|---|---|---|
| ActionFormer code | GitHub `happyharrycn/actionformer_release` @ `61ea7eb` | small | `third_party/actionformer_release` (unmodified; NMS extension built) |
| TemporalMaxer code | GitHub `TuanTNG/TemporalMaxer` @ `ce3fee0` | small | `third_party/TemporalMaxer` (unmodified) |
| `thumos.tar.gz`: two-stream I3D features (413 × `T×2048` `.npy`, stride 4 frames, 16-frame clips) + `thumos14.json` + `thumos14_cls_scores.pkl` | ActionFormer README, Google Drive `1zt2eoldshf99vJMDuu8jqxda55dCyhZP` | 4.74 GB (5.4 GB unpacked) | `data/thumos14/actionformer/{i3d_features,annotations}` |
| Released ActionFormer THUMOS14 checkpoint (`thumos_i3d_reproduce`, epoch 34, logs, config) | ActionFormer README, Google Drive `1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY` | 433 MB (a zip, despite the `.tar.gz` name upstream) | `data/thumos14/actionformer/pretrained/thumos_i3d_reproduce` |

Checks:

* `md5sum thumos.tar.gz` = `375f76ffbf7447af1035e694971ec9b2`, matching the
  ActionFormer README. The checkpoint zip has md5 `bc248625e4d72c0ef5b5f508e17aff8a`
  (no upstream md5 is published). The original archives are kept in
  `data/thumos14/actionformer_dl/`; delete them to free 5.2 GB.
* Features exist for all 200 validation and 213 test videos. ActionFormer's
  json lists 212 test videos; it omits `video_test_0001292`, which has only
  Ambiguous segments. `python -m tracka.splits` adds that video back with no
  annotations, so Track A is evaluated on the same 213 test videos as Track B.
* Released checkpoint, evaluated with `tracka.run eval`:
  avg mAP **66.84** on the original 212 videos (upstream log: 66.83) and
  66.82 on our 213. mAP@0.3/0.4/0.5/0.6/0.7 = 82.13 / 77.81 / 70.96 / 59.40 / 43.88.
  29.25 M parameters; feature-only forward pass 90 ms/video on an RTX 3090,
  peak 0.59 GB. Outputs are in `runs/tracka/pretrained_actionformer/`.

Environment: `.venv-tracka`; see `track_a/requirements.txt` and `track_a/README.md`.

```bash
bash track_a/scripts/tracka_experiments.sh prepare
```

```bash
bash track_a/scripts/tracka_experiments.sh pretrained
```
