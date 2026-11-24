# Track B results: structured visual decisions on THUMOS14

All numbers below come from runs made on 2026-10-18 with the code in this
repository, except §9 (VideoJev), which was run on 2026-10-20. Tables are in `tables/`, figures in `figures/`, test detections in
`detections/`, and the raw caches in `runs/exp/` (not versioned; large).
Re-running: `bash track_b/scripts/reproduce_experiments.sh <stage>` (see the end).

**Protocol.** THUMOS14, 20 classes. Train pool = the 200 annotated validation
videos, split at video level into *train* (160) and *dev* (40, stratified by
dominant class). Test = 213 videos, used only by final runs (`--allow-test`).
Every choice (prompts, sheet design, window span, aggregation, classifier
hyper-parameters) was made on dev or by cross-validation inside the train pool.
Cross-validation is always **grouped by video** (segments or windows of one
video never sit on both sides of a split). Recognition = classify a supplied
ground-truth segment (accuracy). Detection = full untrimmed video, no
ground-truth boundaries, ActivityNet-style mAP at tIoU 0.3:0.1:0.7.

**Systems.**
* **Visual Jev 4B** (local): frozen Qwen3-VL-4B-Instruct + released answer-SFT
  LoRA, P(yes) from the LM head over options [yes, no], 20 class questions
  sharing one contact-sheet prefix.
* **Qwen3-VL-4B without the adapter**: same everything, no LoRA (control).
* **TypeSafe Jev API** (`jev-1.13.0`): the same contact sheet, context and
  question texts as `noul` questions. Spending cap $3 (owner's decision);
  **$2.06 spent** (19,514 requests, 49.1 M input tokens, ledger
  `runs/api_spend.json`).
* **Learned heads** (new): light classifiers trained on frozen Visual Jev
  representations, the "action-specific adaptation" the proposal left open.
* **VideoJev-4B** (local, added 2026-10-20, §9): a Jev-style decision model
  that reads the video itself (native video tokens with timestamps) instead
  of a contact sheet. One grounding question per class gives a probability
  every 0.5 s; one 20-option choice question per segment gives the class.
  **VideoJev + class gate** (§9) adds a zero-shot "which action is this?"
  question per 120 s chunk that reweights the classes before aggregation.

---

## 1. Data (figures `data_*.png`, table `tables/data_stats.json`)

* 3,007 train-pool / 3,358 test instances, 11.6 h / 12.8 h of video.
  Classes are imbalanced and the mix shifts between pools (PoleVault 120 → 400,
  BasketballDunk 303 → 488 instances).
* Actions are short: median 2.9 s, 34% shorter than 2 s, 10% shorter than 1 s,
  10% longer than 8 s. Median length varies 9× across classes (CricketBowling
  1.1 s, CleanAndJerk 9.7 s).
* Videos are mostly background: median 23% (train pool) / 25% (test) of a
  video's time is covered by actions.
* Repeated instances are close: the median gap to the next instance of the
  same class is 3.2 s; 38% of gaps are under 2 s. An 8 s window therefore
  often contains several instances and background at once.
* 27 train-pool / 34 test videos contain two classes, almost always the
  co-annotated pairs CricketBowling+CricketShot and CliffDiving+Diving.
* 30 annotated instances start after their video ends (26 of them in test,
  mostly `video_test_0000270`); kept, as in the standard protocol.

These numbers motivated the detection design questions below: the window span
must be compared with 1–10 s actions separated by ~3 s gaps.

## 2. Zero-shot recognition ablations (dev, 538 segments)

Figure `recognition_ablation_dev.png`, table `tables/recognition_ablation_dev.md`.
Paired comparisons against the baseline (Visual Jev seed 0, 9 frames in a 3×3
sheet, full resolution, descriptive class phrases): McNemar exact test on
segments, and a 95% CI of the accuracy change from a bootstrap that resamples
whole videos (more conservative, since segments of a video are correlated).

| Setting | Dev accuracy | Δ vs baseline | McNemar p |
|---|---|---|---|
| **Visual Jev seed 0, 9 frames, full res. (baseline)** | **0.736** | – | – |
| Visual Jev seed 1 / seed 2 (other released adapter seeds) | 0.714 / 0.719 | −0.022 / −0.017 | 0.036 / 0.049 |
| Qwen3-VL-4B without adapter | 0.736 | 0.000 | 1.0 |
| 1 frame (middle of segment) | 0.615 | −0.121 | 2e-13 |
| 4 frames (2×2) | 0.719 | −0.017 | 0.20 |
| 16 frames (4×4) | 0.743 | +0.007 | 0.58 |
| 9 frames at the adapter's 200k-pixel budget (180 visual tokens) | 0.684 | −0.052 | 4e-6 |
| 9 frames at 100k pixels (~90 tokens) | 0.634 | −0.102 | 1e-12 |
| 16 frames at 200k pixels | 0.645 | −0.091 | 3e-10 |
| frames shuffled / reversed | 0.732 / 0.730 | −0.004 / −0.006 | 0.82 / 0.58 |
| bare class names instead of descriptive phrases | 0.682 | −0.054 | 0.007 |
| option-order debiasing (ask [yes,no] and [no,yes], 2× cost) | 0.732 | −0.004 | 0.62 |

Findings:
* **Several frames matter, their order does not.** One frame loses 12 points;
  4–16 frames are within noise of each other. Shuffling or reversing the tiles
  changes nothing, so the model uses the sheet as a *bag of views*, not as a
  sequence. Learned heads (section 4) agree: temporal-difference and
  order-preserving features do not beat order-free pooling.
* **Resolution per frame matters.** Shrinking the sheet to the adapter's
  training budget costs 5 points, and halving it again another 5. Packing 16
  frames into the same budget is worse than 9 (0.645), i.e. detail beats
  coverage. (Finding this required fixing a bug: `max_pixels` was silently
  ignored under transformers 5.17, so every run, including the earlier
  feasibility check, used full-size sheets. See README "Pixel budget".)
* **Language matters.** Descriptive phrases ("a hammer throw, with an athlete
  spinning and releasing a heavy ball on a wire") beat bare names by 5 points.
* **The released adapter does not help this task.** Seed 0 ties the
  unadapted backbone (and seeds 1–2 are slightly worse); its main effect is
  sharper, more confident answers (top-3 0.948 vs 0.898 on dev).
* Option-order bias is not a problem here (debiasing gains nothing at 2× cost).

Selected for the main runs: the baseline (9 frames, full resolution, seed 0).

## 3. Zero-shot recognition on test (3,358 segments)

| System | Test accuracy | Mean-class acc. | Top-3 |
|---|---|---|---|
| Visual Jev 4B (local) | 0.750 | 0.771 | 0.955 |
| Qwen3-VL-4B without adapter | 0.753 | 0.778 | 0.929 |
| TypeSafe Jev API | **0.761** | – | – |
| Average of API and Visual Jev probabilities | 0.770 | – | – |
| Oracle of the two (either is right) | 0.841 | – | – |

API vs Visual Jev: +0.010, McNemar p = 0.16, 95% video-bootstrap CI
[−0.031, +0.056]; on dev +0.030 (p = 0.105). The two systems disagree on 22%
of segments and are right on different ones (269 vs 304 segments where only one
is right), so their errors are partly complementary. Their probabilities
differ in kind: Visual Jev is near-binary (median P(yes) 0.99 for its top class,
0.026 for the runner-up) while the API is graded (0.90 / 0.38).
Confusions (`recognition_confusion_test.png`) are concentrated in visually
similar pairs: HammerThrow → ThrowDiscus (0.43) / Shotput (0.29),
HighJump → PoleVault (0.73), Diving → CliffDiving (0.55),
CricketShot → CricketBowling (0.32).

## 4. Learned recognition heads on frozen features (new method)

Figures `probe_recognition_vj.png`, `probe_recognition_pca_vj.png`,
`probe_recognition_tsne_vj.png`; tables `tables/probe_recognition_{vj,qwen}.md`.
One forward pass per sheet also yields frozen representations (bit-identical
P(yes); +1% time). Classifiers: multinomial logistic regression, linear SVM,
RBF SVM, cosine k-NN, each after standardisation and optional PCA. Hyper-
parameters (C, PCA dimension, k) by 5-fold video-grouped CV on the 3,007
train-pool segments; the chosen setting is refit on the whole pool and scored
once on test. Cells: CV accuracy ± fold std (test accuracy).

| Representation (Visual Jev) | dim | Logistic reg. | Linear SVM | RBF SVM | k-NN |
|---|---|---|---|---|---|
| zero-shot margins (yes−no logits) | 20 | 0.766 ± 0.072 (0.784) | 0.762 ± 0.097 (0.730) | 0.762 ± 0.058 (0.784) | 0.732 ± 0.077 (0.759) |
| vision tower, tile mean | 2560 | 0.768 ± 0.037 (0.818) | 0.759 ± 0.049 (0.805) | 0.747 ± 0.050 (0.802) | 0.681 ± 0.079 (0.699) |
| vision, mean + std over tiles | 5120 | **0.800 ± 0.059 (0.829)** | 0.783 ± 0.056 (0.811) | 0.749 ± 0.056 (0.811) | 0.642 ± 0.108 (0.709) |
| vision, mean + mean \|temporal difference\| | 5120 | 0.776 ± 0.047 (0.814) | 0.770 ± 0.048 (0.795) | 0.731 ± 0.049 (0.795) | 0.630 ± 0.094 (0.677) |
| vision, 9 tiles concatenated in order | 23040 | 0.780 ± 0.050 (0.825) | 0.762 ± 0.060 (0.804) | 0.768 ± 0.051 (0.817) | 0.678 ± 0.086 (0.711) |
| LM, mean over image tokens | 2560 | 0.792 ± 0.031 (0.827) | 0.793 ± 0.030 (0.829) | 0.773 ± 0.036 (0.820) | 0.752 ± 0.036 (0.734) |
| LM, last prefix token | 2560 | 0.769 ± 0.039 (0.812) | 0.774 ± 0.048 (0.805) | 0.741 ± 0.041 (0.800) | 0.669 ± 0.064 (0.688) |
| LM last token + margins | 2580 | 0.773 ± 0.039 (0.815) | 0.779 ± 0.042 (0.810) | 0.747 ± 0.040 (0.804) | 0.674 ± 0.061 (0.693) |
| *zero-shot argmax, no training* | – | 0.730 ± 0.081 (0.750) | | | |

* **Selected by CV: vision mean+std + logistic regression, test 0.829**
  (zero-shot 0.750, API 0.761). With the unadapted backbone's LM features the
  best head reaches 0.831 (LM image-token mean, logistic regression), so the
  adapter does not give better features either.
* Even a 20-number head on the zero-shot margins gains 3 points: it learns the
  systematic confusions and per-class biases of the yes/no answers.
* Linear models win; k-NN is worst (high-dimensional, anisotropic features).
  Test accuracy is above CV because CV folds train on 160 videos and some
  classes have only ~6 training videos per fold.
* **Dimensionality reduction:** with logistic regression, 64 PCA components
  keep 96–99% of the full-dimensional CV accuracy (vision 99%, LM image tokens
  98%, LM last token 96%) while explaining 82–88% of the variance; 2–8
  components are far from enough (0.33–0.66).
* **Clustering:** k-means (k = 20) on the 20-d zero-shot margins aligns best with
  the classes (NMI 0.79, ARI 0.60), then LM image tokens (0.74), LM last token
  (0.65), vision mean (0.64), vision+temporal difference (0.59). The t-SNE
  maps show the same confusable groups as the confusion matrix: the throwing
  events and the jumping events form overlapping regions.

## 5. Detection: window design on dev (40 videos)

Figures `detection_ablation_dev.png`, `detection_boundary_profile_dev.png`;
table `tables/detection_ablation_dev.md`. All designs use 1 s stride, the
same aggregation grid (72 settings: smoothing, threshold sets, rejection rule,
merge gap, interval score) and soft-NMS. "Per-window mAP" scores each window
centre as present / absent per class (no aggregation). "CV detection mAP":
5-fold video-grouped CV of "grid-search aggregation, then detect".

| Window design | per-window mAP | CV detection mAP | background windows answered "yes" |
|---|---|---|---|
| single frame (no context) | 0.430 | 0.146 | 0.35 |
| 9 frames over 2 s | 0.494 | 0.154 | 0.32 |
| **9 frames over 4 s (selected)** | 0.497 | **0.170** | 0.39 |
| 9 frames over 8 s | 0.495 | 0.119 | 0.46 |
| 8 s, question about the whole window instead of the outlined centre | 0.422 | 0.056 | 0.57 |
| 4 s, context frames shuffled (centre fixed) | 0.505 | 0.175 | 0.38 |
| 4 s, Qwen3-VL without adapter | 0.473 | 0.216 | 0.21 |
| 4 s, TypeSafe Jev API | 0.434 | 0.194 | 0.43 |

* **Context helps, too much context blurs boundaries.** Surrounding frames
  raise per-window AP from 0.43 to ~0.50, but 2, 4 and 8 s give the same
  per-window AP; what changes is *where* "yes" is said. The boundary profiles
  show the true-class P(yes) rising up to ~4 s before an action starts and
  staying high after it ends for long windows, so intervals get too wide and
  fail the tIoU tests. 4 s was selected (best CV mAP).
* **Asking about the outlined central moment is essential**: the whole-window
  question loses two thirds of the mAP.
* Temporal order of the context does not matter (shuffled ≈ ordered).
* The unadapted backbone detects better on dev: it answers "yes" on half as
  many background windows (21% vs 39%). The adapter, trained on 2–4-option
  image questions, makes the model more willing to say yes. Confirmed on the
  full test set in §7 (0.129 vs 0.086 mAP).
* Caveat: dev mAP is optimistic. The same aggregation scores 0.189 on dev,
  0.104 on the train split and 0.086 on test; the 40 dev videos are easier
  (per-window mAP 0.50 vs 0.45 train / 0.43 test).

## 6. Detection on test: zero-shot vs learned window heads (new method)

Table `tables/probe_detection_main.md`; figures `detection_errors_test.png`,
`detection_per_class_test.png`, `detection_timelines_test.png`.
Window heads: one logistic regression per class (multi-label) on frozen window
representations, optionally with **temporal context** (features of the windows
±1, ±2 s and the forward/backward differences). C and PCA by 5-fold
video-grouped CV on the 200 train-pool videos (≈42k windows); the aggregation
grid is then searched on the heads' *out-of-fold* probabilities, so no
train-pool video is scored by a head that saw it.

| Window scores | dim | test per-window mAP | test mAP@0.3 | @0.5 | @0.7 | **test avg mAP** | CV mAP |
|---|---|---|---|---|---|---|---|
| zero-shot P(yes) (aggregation tuned on train pool) | – | 0.432 | 0.187 | 0.068 | 0.013 | 0.085 | 0.102 |
| head on 20 margins | 20 | 0.488 | 0.324 | 0.141 | 0.035 | 0.159 | 0.140 |
| **margins + temporal context (selected by CV)** | 140 | 0.519 | 0.362 | 0.180 | 0.052 | **0.194** | 0.194 |
| centre-frame vision features | 2560 | 0.492 | 0.298 | 0.157 | 0.050 | 0.166 | 0.163 |
| centre-frame vision + context | 17920 | 0.484 | 0.331 | 0.190 | 0.062 | 0.191 | 0.180 |
| LM last token | 2560 | 0.471 | 0.267 | 0.134 | 0.050 | 0.146 | 0.147 |
| LM last token + context | 17920 | 0.444 | 0.261 | 0.140 | 0.045 | 0.145 | 0.121 |
| LM image-token mean + context | 17920 | 0.496 | 0.312 | 0.162 | 0.058 | 0.174 | 0.152 |

* The learned head on the zero-shot margins plus temporal context **more than
  doubles test mAP (0.085 → 0.194)**. Temporal context is where most of the
  gain comes from (0.159 → 0.194), which is the Track B counterpart of Track A's
  question: differences between neighbouring windows do help localisation once
  a model is trained to use them. (17,920-d context features are compressed to
  128 PCA components, which limits the high-dimensional variants.)
* **Error analysis** (top-G detections per class, tIoU 0.5): true positives
  15% → 31%, class confusions 19% → 7%, background false positives 30% → 19%;
  mis-localised detections remain the largest group (36% → 43%).
* **Short actions are the main failure**: recall@0.5 for instances under 2 s
  is 0.08 zero-shot and 0.32 with the head, vs 0.31 / 0.52 for actions over
  8 s. Per-class AP broadly rises with median action length (head: LongJump 0.53,
  CleanAndJerk 0.48, JavelinThrow 0.34 best; FrisbeeCatch 0.05, Billiards
  0.05, VolleyballSpiking 0.06 worst).
* The timelines show the two typical zero-shot failures: scene priors
  (on a golf course P(yes | GolfSwing) ≈ 1 for the whole video, also between
  swings) and repeated instances merged into one long interval.
* For scale: feature-based detectors such as ActionFormer report ~0.67 average
  mAP on THUMOS14 with supervised training; this frozen-VLM, question-based
  route is far from that, even with the trained heads.

## 7. Hosted API vs local model, and the adapter control, on test

API detection was run on a predefined quarter of the test set (every 4th test
video, 54 videos, `data/splits/api_test_subset.json`) to stay within budget;
both systems use 4 s windows and aggregation grid-searched on the 40 dev videos.

| System (54-video test subset) | per-window mAP | mAP@0.3 | @0.5 | @0.7 | avg mAP |
|---|---|---|---|---|---|
| TypeSafe Jev API | 0.447 | 0.362 | 0.203 | 0.047 | **0.208** |
| Visual Jev 4B (local) | 0.451 | 0.285 | 0.174 | 0.060 | 0.174 |

API − local: +0.034 (paired video bootstrap 95% CI [−0.008, +0.113]; positive
in 95% of resamples). The API has the same per-window AP on this subset
(0.447 vs 0.451; lower on dev, 0.434 vs 0.497) but higher detection mAP: its
graded probabilities rank intervals better than Visual Jev's near-binary
answers, which tie at ≈1.0 (our interpretation; consistent with the
calibration numbers in §3). A head trained on the local model's logit margins
addresses this and reaches 0.194 mAP on the full test set (§6).

**Adapter control on the full test set** (`tables/test_systems.json`; 213
videos, 4 s windows, aggregation grid-searched on dev for each model):

| System | per-window mAP | background windows answered "yes" | mAP@0.3 | @0.5 | @0.7 | avg mAP |
|---|---|---|---|---|---|---|
| Visual Jev 4B (adapter) | 0.432 | 0.46 | 0.185 | 0.069 | 0.018 | 0.086 |
| Qwen3-VL-4B, no adapter | 0.420 | 0.24 | 0.264 | 0.109 | 0.027 | **0.129** |

Visual Jev − Qwen3-VL: −0.044 mAP, paired video bootstrap 95% CI
[−0.057, −0.028] (200 resamples): the dev finding holds on test. The released
answer-SFT adapter makes the model answer "yes" on twice as many background
windows; per-window ranking is similar (0.432 vs 0.420), so the loss arises
in aggregation, where more background windows pass the thresholds. For recognition (a forced choice among 20 classes, where
a yes-bias costs nothing) the two models tie (0.750 vs 0.753). Whether a
decision model is *calibrated for background* matters more for detection than
its recognition accuracy.

## 8. Cost

`tables/cost_bench.json` (one process on an idle RTX 3090, 20 questions per
sheet, bf16) and `tables/exec_paths.json`.

| Sheet | visual tokens | s / sheet | peak GPU memory |
|---|---|---|---|
| 1 frame | 81 | 0.43 | 9.2 GiB |
| 4 frames (2×2) | 209 | 0.46 | 9.6 GiB |
| **9 frames (3×3), full size (used)** | 448 | **0.54** | 10.4 GiB |
| 16 frames (4×4) | 777 | 0.72 | 11.4 GiB |
| 9 frames at 200k / 100k px | 180 / 91 | 0.49 / 0.44 | 9.5 / 9.3 GiB |

* Cost is dominated by the 20 question suffixes, not the image: full
  resolution costs only ~10–20% more than the shrunken sheets that lose 5–10
  accuracy points.
* **Shared-question execution:** prefilling the image + context once and
  batching the 20 suffixes is 5.5× faster than asking the questions
  independently (1.16 vs 6.41 s per sheet in a shared-GPU measurement), with
  the same answers up to bf16 noise (max |ΔP| 0.06; 39 of 40 sheets same argmax).
* Full test set: 46k windows ≈ 6.9 GPU-hours locally (we ran 13 processes on
  7 GPUs); the API costs $0.000107 per sheet (≈2,530 input tokens; output is
  free), i.e. ≈$4.9 for the full test detection run, at ~1.8 s latency per
  request (16 in flight).
* Learned heads add negligible cost at inference (one logistic regression on
  ≤140 numbers per window for the selected head).

## 9. VideoJev-4B: a decision model that reads the video (added 2026-10-20)

Tables `tables/videojev_dev.json` and `tables/videojev_test.json`
(`python -m trackb.analysis.videojev_study dev|test`). Raw caches, detections and
logs are in `runs/thumos14_videojev/`.

**Why.** §2 and §5 found that the contact sheet is used as a bag of views:
frame order does not matter, and context blurs boundaries. VideoJev (MCG-NJU,
arXiv 2610.18615, October 2026) applies the same Jev-style candidate scoring
to native video tokens with timestamps: a Qwen3.5-4B backbone plus a trained
cosine decision head, with no text generation. It was trained on temporal
grounding (TimeLens-100K, TimeLens2-93K) and multiple-choice video QA. Here
it is used zero-shot, as the other systems are.

**How it is used** (backend `videojev`, config `track_b/configs/thumos14_videojev.yaml`).
* **Detection.** Each video is sampled at 4 fps. One `grounding` question per
  class, whose query is the class description used by the other systems, follows
  one shared video prefix. Each candidate is a frame pair (0.5 s) with an
  independent sigmoid probability. These probabilities go through the same
  aggregation, tuning and mAP code as the other systems. Upstream's decoder,
  which returns one interval per query, is not used, because classes repeat
  within a video.
* **Long videos** are scored in 120 s chunks overlapping by 20 s. Chunk starts
  lie on the 0.5 s grid, and each candidate is taken from the chunk whose
  centre is nearer.
* **Recognition.** One `choice` question per segment, with options "A. A
  baseball pitch, …" through "T. …". The segment is widened to at least 2 s
  and sampled at 4 fps; the softmax over options gives the class.
* **What was chosen when.**
  * Fixed before any dev results: fps, query wording, and an aggregation grid
    extended to 192 settings. The chunk length was set by memory, after a 240 s
    chunk ran out of memory. The
    extension adds upstream's default threshold 0.25 and 1 s smoothing for the
    finer grid.
  * Selected on dev: the aggregation setting.
  * Test: one run with frozen settings, plus one disclosed sensitivity check
    (below).
* **Checks.**
  * Checkpoint `ZhuYuhan/VideoJev-4B` is pinned at `1c1a253`.
  * The upstream demo reproduces offline on an RTX 3090: same interval, choice
    probabilities within 7e-7, grounding probabilities within 0.016.

**Dev (40 videos, 538 segments).** The other rows are repeated from §5 and §2.
CV = 5-fold video-grouped cross-validated detection mAP (avg 0.3:0.7).

| System | per-window mAP | background windows answered "yes" | CV detection mAP | recognition acc. |
|---|---|---|---|---|
| Visual Jev 4B, 4 s sheets | 0.497 | 0.39 | 0.170 | 0.736 |
| Qwen3-VL-4B without adapter, 4 s sheets | 0.473 | 0.21 | 0.216 | 0.736 |
| Jev API, 4 s sheets | 0.434 | 0.43 | 0.194 | 0.766 |
| **VideoJev-4B**, shared 72-setting grid | 0.429 | **0.12** | 0.200 | 0.764 |
| **VideoJev-4B**, its 192-setting grid | 0.429 | 0.12 | **0.230** | |

* Dev recognition: VideoJev vs Visual Jev is +0.028 (59 vs 44 segments where
  only one is right), McNemar p = 0.17. Its mean-class accuracy is lower
  (0.790 vs 0.813).
* Dev differences are within noise. As noted in §5, dev overstates test.

**Test detection (213 videos).** Aggregation was selected on dev for every
system. Bold marks the best zero-shot value.

| System | per-window mAP | background "yes" | mAP@0.3 | @0.5 | @0.7 | **avg mAP** |
|---|---|---|---|---|---|---|
| Visual Jev 4B (zero-shot) | 0.432 | 0.46 | 0.185 | 0.069 | 0.018 | 0.086 |
| Qwen3-VL-4B without adapter (zero-shot) | 0.420 | 0.24 | 0.264 | 0.109 | 0.027 | 0.129 |
| VideoJev-4B (zero-shot) | 0.416 | 0.15 | 0.257 | 0.152 | 0.064 | 0.158 |
| **VideoJev-4B + class gate (zero-shot)** | **0.575** | **0.13** | **0.379** | **0.226** | **0.094** | **0.235** |
| *Learned head, Visual Jev margins + context (trained, §6)* | 0.519 | – | 0.362 | 0.180 | 0.052 | *0.194* |

Paired video bootstrap of the average-mAP difference (300 resamples):

| Comparison | Δ avg mAP | 95% CI | Resamples where Δ > 0 |
|---|---|---|---|
| VideoJev − Visual Jev | +0.076 | [+0.052, +0.098] | 100% |
| VideoJev − Qwen3-VL | +0.032 | [+0.012, +0.053] | 100% |
| VideoJev + gate − VideoJev | +0.078 | [+0.063, +0.093] | 100% |
| VideoJev + gate − Qwen3-VL | +0.110 | [+0.084, +0.136] | 100% |

On the API's 54-video test subset (§7):

| System | mAP@0.3 | @0.5 | @0.7 | avg mAP |
|---|---|---|---|---|
| Jev API | 0.362 | 0.203 | 0.047 | 0.208 |
| Visual Jev 4B | 0.285 | 0.174 | 0.060 | 0.174 |
| Qwen3-VL without adapter | 0.345 | 0.211 | 0.101 | 0.219 |
| VideoJev-4B | 0.368 | 0.254 | 0.157 | 0.268 |
| **VideoJev-4B + class gate** | **0.466** | **0.326** | **0.186** | **0.338** |

VideoJev − API on the subset: +0.064, 95% CI [+0.006, +0.126], positive in 98%
of resamples. With the class gate: +0.118, 95% CI [+0.058, +0.181], positive in
100% of resamples.

**Test recognition (3,358 segments).** Δ is VideoJev minus the system in that
row. "Only VJev / only other" counts segments where exactly one of the two is
right.

| System | accuracy | mean-class acc. | top-3 | Δ | McNemar p (only VJev / only other) | 95% CI of Δ (video bootstrap) |
|---|---|---|---|---|---|---|
| **VideoJev-4B** | **0.794** | 0.787 | **0.964** | | | |
| Visual Jev 4B | 0.750 | 0.771 | 0.955 | +0.044 | 2e-9 (375 / 228) | [−0.003, +0.104] |
| Qwen3-VL without adapter | 0.753 | 0.778 | 0.929 | +0.042 | 1e-8 (366 / 226) | [−0.002, +0.098] |
| Jev API | 0.761 | 0.758 | 0.934 | +0.033 | 5e-7 (300 / 188) | [+0.007, +0.065] |
| *Learned head on Visual Jev features (trained, §4)* | *0.829* | | | | | |

On segments, all three accuracy differences are clear. Resampling whole
videos is more conservative, and its CIs against the two local models just
include 0.

**Findings.**
* **VideoJev is the best zero-shot system on both tasks, before the class gate
  below.**
  * Detection: 0.158 vs 0.086 for Visual Jev and 0.129 for Qwen3-VL on the
    full test set, and 0.268 vs 0.208 for the API on its subset.
  * Recognition: 0.794 vs 0.750–0.761.
  * It does not reach the trained heads on Visual Jev features (0.194 mAP,
    0.829 accuracy). No heads were trained on VideoJev (§10).
* **The gain is in boundaries and background, not in ranking per time point.**
  * Its per-window mAP is the lowest of the three (0.416). It is measured on its
    own 0.5 s grid rather than the 1 s window grid.
  * It answers "yes" on far fewer background windows: 15%, vs 46% (Visual Jev)
    and 24% (Qwen3-VL).
  * The advantage grows with tIoU: at 0.7 it is 0.064 vs 0.018 / 0.027, a 2.4–3.6×
    gain.
  * This fits two earlier findings: calibration for background matters more
    for detection than recognition accuracy (§7), and contact sheets blur
    boundaries (§5). A video-native model with timestamps does better on both.
* **Per-class test AP (average over tIoU).**
  * Largest gains over Visual Jev: LongJump 0.43 vs 0.12, GolfSwing 0.32 vs 0.06,
    JavelinThrow 0.28 vs 0.11, HammerThrow 0.26 vs 0.05, Shotput 0.16 vs 0.02.
  * GolfSwing was the scene-prior failure of §6, where the golf course alone
    made P(yes) ≈ 1 for the whole video. VideoJev's AP on it is 5× higher.
  * Losses: CleanAndJerk (0.19 vs 0.35, the longest class, median 9.7 s) and
    BaseballPitch (0.18 vs 0.28).
* **Recognition errors stay inside the same confusable groups, but change
  direction.**
  * Visual Jev almost never predicts HammerThrow (accuracy 0.03); VideoJev
    gets 0.82.
  * VideoJev instead sends ThrowDiscus (0.83 of segments) and Shotput (0.51)
    to HammerThrow, so their accuracy drops to 0.11 and 0.29.
  * HighJump rises from 0.12 to 0.84.
  * Diving → CliffDiving (0.55) and CricketShot → CricketBowling (0.47) remain.
  * Answers are near-binary (median top probability 0.997, runner-up 0.002), as
    with Visual Jev.
* **Sensitivity check (the second and last use of test for VideoJev).** With a
  setting selected on dev from the shared 72-setting grid instead of its own
  grid, test mAP is 0.1585 vs 0.1580. The conclusion does not depend on the
  extended grid.

**Zero-shot class gate** (added 2026-10-20; config
`track_b/configs/thumos14_videojev_gate.yaml`, command `score-gate`, figures
`videojev_gate_timelines_test.png`, `videojev_background_vs_map.png`).
* **Motivation.** Detection mAP followed how often a system answers "yes" on
  background (§7 and above). Most videos contain one class, so the remaining
  19 grounding questions mostly produce false positives.
* **Method.**
  * For each 120 s detection chunk, VideoJev answers one 20-option `choice`
    question ("Which sports action is performed in this video?", the same
    options as recognition) in its own forward pass. The grounding scores are
    unchanged.
  * Its softmax gives class weights per chunk and, averaged over the video,
    per video.
  * Before aggregation the gate either multiplies each class's grounding
    probabilities by weight^α (`soft`) or keeps only the k most likely classes
    (`top`).
  * No labels and no training are involved.
* **Selection on dev.** Eight gate variants ({video, chunk} × {soft α = 0.25, 1;
  top 1, 2}) plus "none" were crossed with the 192 aggregation settings, giving
  1,728 settings.
  * The gate's top-1 class is present in 38 of the 40 dev videos, and its top 2
    cover every present class.
  * All five CV folds chose the same setting: `chunk:soft0.25`, threshold
    rejection, contrast score, 1 s smoothing. The frozen copy is
    `runs/thumos14_videojev_gate/tuned_aggregation_frozen_for_test.json`.
  * CV detection mAP rises from 0.230 (no gate) to **0.369**. Every gate variant
    beats "none" in-sample (0.30–0.37 vs 0.23).

| VideoJev on dev (40 videos) | per-window mAP | background "yes" | CV mAP@0.3 | @0.5 | @0.7 | CV avg mAP |
|---|---|---|---|---|---|---|
| no gate (192 settings) | 0.429 | 0.12 | 0.335 | 0.248 | 0.117 | 0.230 |
| class gate (1,728 settings; chosen `chunk:soft0.25`) | 0.630 | 0.10 | 0.516 | 0.389 | 0.205 | **0.369** |

* **Test**, with the gate setting frozen on dev; the test tables above include
  it.
  * Average mAP 0.158 → **0.235**: +0.078 [+0.063, +0.093] over ungated
    VideoJev, +0.110 [+0.084, +0.136] over Qwen3-VL.
  * API subset: 0.338 vs 0.208 for the API.
  * The gain holds at every tIoU (0.7: 0.064 → 0.094).
  * It is the best zero-shot detector in this study. The trained head on
    Visual Jev (0.194, §6) uses labels and belongs to the supervised group, so
    the two are not ranked against each other.
* **Why it works.**
  * The gate barely changes background answers inside a video (13% vs 15%).
  * It does raise per-window mAP from 0.416 to 0.575. AP is computed per class
    across all videos, and the gate pushes the false-positive runs of absent
    classes below the true ones.
  * The timelines figure shows a CricketShot video whose BaseballPitch scores
    (≈0.85 raw) drop to ≈0.03.
* **Per-class.**
  * 19 of 20 classes improve. The largest gains are HighJump (0.11 → 0.32),
    BaseballPitch (0.18 → 0.38), LongJump (0.43 → 0.60), JavelinThrow (0.28 →
    0.43) and CleanAndJerk (0.19 → 0.32).
  * Diving drops (0.063 → 0.026). A single-choice question picks one class per
    chunk, and Diving co-occurs with, and is confused with, CliffDiving
    (Diving → CliffDiving 0.55 in recognition). The second panel of the
    timelines figure is such a video.
  * The soft gate (α = 0.25) limits this damage; hard top-1 was worse on dev.
* **Cost.**
  * 1,638 GPU-s on test (+24% over grounding), since each chunk needs only the
    video prefix plus one question (≤17k tokens, 11.2 GiB peak).
  * 10.8 min wall-clock on 7 GPUs.
  * The gate re-decodes the frames (≈1,800 CPU-s). Running it in the same
    process as `score-videos` would avoid that.

**Cost** (RTX 3090, bf16, flash-attention 2).
* **Sequence length.** Every grounding question lists all candidate timestamps.
  The 20 questions therefore cost about 360 tokens per video second on top of
  about 135 for the video itself.
* **Memory.** A 120 s chunk is ≈60.8k tokens, peaking at 16.7 GiB. A 240 s
  chunk runs out of memory on 24 GiB.
* **Test detection.**
  * 6,945 GPU-s (1.9 GPU-hours) for 12.8 h of video, vs ≈6.9 GPU-hours for
    Visual Jev's 46k sheets.
  * Plus 1,809 s of CPU frame decoding.
  * 31.9 min wall-clock on 7 GPUs, including recognition.
* **Dev detection.** 1,289 GPU-s for 2.07 h of video (6.2 min wall-clock
  together with dev recognition).
* **Recognition.** 810 GPU-s for 3,358 segments (0.24 s each), plus decoding.
* **Kernel compiles.** The flash-linear-attention Triton kernels compile once
  per new sequence length (up to ~15 s, cached in `~/.triton`).

**Caveats.**
* **Training data.** VideoJev's QA set is internal: about 240K questions over
  19K videos, including sports. Its grounding data come from the TimeLens
  sets. The paper does not mention THUMOS or UCF101, and the TimeLens source
  lists were not checked, so overlap with THUMOS14 test videos cannot be ruled
  out. Pre-training overlap is equally unknown for Qwen3-VL and the API.
* **System-level comparison.** VideoJev sees native 320×180 frames at 4 fps;
  the others see 9-frame sheets. Prompts were not tuned for any system.
* **Calibration.** Probabilities are uncalibrated (the paper reports ECE ≈ 8.7
  points). Thresholds are therefore tuned on dev, as for the others.
* **Software stack.** VideoJev runs in its own environment, `.venv-videojev`:
  torch 2.8.0+cu128, transformers 5.14.1, flash-attn, flash-linear-attention.
  The other local models use `.venv` (torch 2.14, transformers 5.17).
* **Recency.** The model is very recent (paper of 13 Oct 2026; repository
  commit `7f8b38a` of 18 Oct). It is not independently replicated beyond the
  demo check above.

## 9b. Learned heads on VideoJev scores (added 2026-11-18)

Table `tables/videojev_heads.json` (`python -m trackb.analysis.videojev_heads`).
The 160 train videos were scored by VideoJev (grounding + class gate; ≈3.3 GPU-hours
of process time, 41 min wall-clock on 6 RTX 3090s), so the whole 200-video train
pool has caches. Protocol as in §6: one logistic regression per class per 0.5 s
candidate, C by 5-fold video-grouped CV (out-of-fold per-window mAP), aggregation
(VideoJev's 192 settings × gate {none, chunk:soft0.25}) tuned on out-of-fold
probabilities, test once per variant; the variant is chosen by CV mAP.

| Features per candidate | dim | C | CV mAP | test mAP@0.3 | @0.5 | @0.7 | **test avg mAP** |
|---|---|---|---|---|---|---|---|
| zero-shot VideoJev + class gate (reference, §9) | – | – | – | 0.379 | 0.226 | 0.094 | 0.235 |
| 20 grounding logits | 20 | 0.1 | 0.202 | 0.357 | 0.214 | 0.087 | 0.219 |
| + temporal context (±1, ±2 s, differences) | 140 | 0.01 | 0.234 | 0.373 | 0.222 | 0.090 | 0.228 |
| **+ log class-gate probabilities (chunk, video) — selected by CV** | 180 | 0.01 | **0.313** | **0.510** | **0.327** | **0.143** | **0.326** |

* Selected head − zero-shot gate: +0.091, paired video bootstrap 95% CI
  [+0.069, +0.109], positive in 300/300 resamples. Test per-window mAP 0.664
  (zero-shot gate 0.575). Best detector of the study (Visual Jev heads: 0.194).
* The gate as a feature gives most of the gain (0.228 → 0.326); the two
  gate-free heads still chose `chunk:soft0.25` in aggregation.
* Temporal context adds little here (+0.009, vs +0.035 for Visual Jev in §6).

### Recognition heads on VideoJev logits (added 2026-11-18)

Table `tables/videojev_rec_heads.json` (`python -m trackb.analysis.videojev_rec_heads`).
Train-pool segments scored by VideoJev (`recognize --split train`, ≈10 min on 6 GPUs);
classifiers on the 20 choice logits, 5-fold video-grouped CV, test once.

| Classifier on 20 VideoJev logits | CV acc. | test acc. |
|---|---|---|
| zero-shot argmax | 0.791 | 0.794 |
| **logistic regression (CV-selected, C = 10, edge of grid)** | **0.815 ± 0.044** | **0.812** |
| linear SVM | 0.810 ± 0.043 | 0.815 |
| RBF SVM | 0.803 ± 0.040 | 0.808 |
| k-NN | 0.779 ± 0.041 | 0.792 |

Small gain (+0.018): the logits hold no visual information beyond the zero-shot
decision. The Visual Jev vision-feature head (§4, 0.829) stays the best recognition result.

### Changing the class text without retraining (added 2026-11-18)

`python -m trackb.analysis.open_vocab run|aggregate`; table `tables/open_vocab_dev.json`.
VideoJev recognition on the 538 dev segments; only the option texts of the 20-way
choice question change (no training, no test data).

| Option texts | dev acc. |
|---|---|
| original descriptive phrases | 0.764 |
| all 20 descriptions re-worded | 0.745 |
| bare class names | 0.788 |
| 20 original + 6 non-THUMOS14 actions (26-option limit) | 0.755 (0.764 over the first 20; 2.2% predicted on new classes) |

Differences are within noise (SE ≈ 0.018); 14% of predictions change after
re-wording. Limits: paraphrases written by us, 6 distractors only, no videos of
genuinely new actions.

## 9c. LoRA fine-tuning of VideoJev-4B (added 2026-11-18)

Run `runs/videojev_lora/r16` (driver `track_b/scripts/run_videojev_lora.py`, trainer
`track_b/trackb/finetune/videojev_lora.py`). LoRA (rank 16, alpha 32, ~32.5 M trainable
parameters = 0.7 %) on all LM linear layers plus the decision head; vision tower
and base weights frozen. Trained on the 160 TRAIN videos only: random 40 s clips,
masked BCE on the 0.5 s grounding candidates (label = candidate centre inside a
GT instance), AdamW lr 1e-4, 3 epochs (215 optimiser steps), 6 x RTX 3090,
~18.8 GiB peak, 133 min. Selection on dev only (5-fold video-grouped CV mAP of the
tuned aggregation); the test split was scored once.

| epoch | chunk 120 s | chunk 60 s |
|---|---|---|
| 1 | 0.403 | 0.397 |
| 2 | 0.433 | **0.469** |
| 3 | 0.464 | 0.463 |

Selected on dev: epoch 2, 60 s chunks, `video:soft0.25` gate.

Test (213 videos, once): mAP@0.3/0.4/0.5/0.6/0.7 = 0.577 / 0.501 / 0.413 / 0.306 / 0.189,
seed 0 average 0.397; with seed 1 (below) the **two-seed mean is 0.406** (zero-shot 0.158, + class gate 0.235, logit heads 0.326, Visual Jev
heads 0.194). Total wall time of the pipeline 222 min (train 133, dev grid 56, test 33).
Published supervised detectors remain far ahead (ActionFormer 66.8, TriDet 69.3 average
mAP, different protocol), so fine-tuning narrows but does not close the gap.
Second seed (run `r16_seed1`, seed 1, all else identical): selected epoch 3 / 60 s (dev CV 0.450; epoch 2 only 0.370), test average **0.415** (0.590/0.525/0.436/0.321/0.202). Two seeds: mean 0.406, spread 0.018; the best epoch is seed-dependent. Caveat: two seeds only; the dev differences between the grid cells
(0.46-0.47) are within what a different seed could change.

## 10. What was not done, and why

* **Fine-tuning the VLM itself on contact sheets** (Visual Jev): not done.
  VideoJev-4B was LoRA fine-tuned (§9c); one run, one seed, no hyper-parameter search.
* **API on the full test set for detection**: limited to a predefined
  quarter of the test videos by the $3 budget (full set ≈ $4.9).
* **Qwen3-VL detection heads / Qwen train-split scoring**: the adapter control
  was evaluated zero-shot only (dev and full test). The main detection runs
  had already used Visual Jev (selected design before the control was run);
  heads on Qwen features might do better still.
* **Background question rejection rule** (`background_question`): not run;
  the threshold/relative rules plus learned heads were explored instead.
* **VideoJev hidden-state features for recognition.** Recognition heads use only
  VideoJev's 20 choice logits (§9b); its hidden states are not saved.
* **VideoJev-35B-A3B, a background grounding question, and prompt variants**:
  not run.
* **Class gate variants**: a multi-label gate (one yes/no question per class
  over the chunk, which would allow co-occurring classes such as Diving and
  CliffDiving), and computing the gate inside `score-videos` to avoid a second
  decoding pass, were not tried.
* Rubric items that belong to Track A (I3D features, ActionFormer,
  TemporalMaxer) are not part of Track B.

## 11. How Track B maps onto the rubric

| Criterion | Track B evidence |
|---|---|
| Methods | Zero-shot structured decisions with 4 decision models: Visual Jev, unadapted Qwen3-VL and the TypeSafe Jev API on contact sheets, and VideoJev-4B on native video (§9), plus a zero-shot class gate from VideoJev's own choice answers; 4 classifier families on frozen features (logistic regression, linear SVM, RBF SVM, k-NN); per-class window heads for detection; rule-based aggregation with a 72-setting grid. |
| Experiment setup | Video-level train/dev split for design choices; 5-fold video-grouped CV for every classifier hyper-parameter and for the aggregation search (CV mAP reported alongside test); heads' aggregation tuned on out-of-fold probabilities; test touched once per system (VideoJev: once with frozen settings, plus one disclosed sensitivity check); paired video bootstrap and McNemar tests for system comparisons. |
| Features | 8 recognition representations (decision margins, vision-tower pooling: mean, mean+std, temporal differences, ordered concatenation; LM image-token mean, LM last token, combination) and 7 window representations (with/without neighbour + difference context); sheet design variants (1–16 frames, resolution, order); native video tokens with per-candidate grounding scores on a 0.5 s grid (VideoJev). |
| DimRed / clustering | PCA inside every pipeline (dimension chosen by CV), PCA dimension sweep and explained variance, k-means (NMI/ARI/purity) per representation, t-SNE maps. |
| Extra – data | Class balance and shift, duration distributions vs window settings, background coverage, same-class gaps, co-occurrence, annotation errors, example timelines. |
| Extra – methods | Vision-language models as zero-shot yes/no deciders over contact sheets; hosted decision API; a video-native candidate-scoring model (one grounding question per class over a shared video prefix, chunked inference on overlapping windows); a zero-shot class gate that combines the model's grounding and multiple-choice answers (selected on dev, 0.158 → 0.235 test mAP); learned heads on frozen VLM representations; soft-NMS interval aggregation. |
| Extra – features | Contact sheets as a video representation; frozen VLM hidden states and decision margins as features; temporal-context window features. |
| Justification | Each step followed from a measured problem: boundary blur (profiles) → span choice; near-binary scores and scene priors (calibration, timelines) → learned heads; short actions (data) → recall-by-length analysis; bag-of-views sheets, boundary blur and background "yes" answers → a video-native decision model (§9); absent-class false positives across videos → the class gate (§9). |
| Report / figures | 20 figures in `figures/`, tables in `tables/`, this document. |

Items that are Track A's (I3D features, ActionFormer, TemporalMaxer) are not
repeated here.

## 12. Figure index (for the report and slides)

| Figure | Shows |
|---|---|
| `data_class_counts.png` | instances per class, train pool vs test |
| `data_durations_by_class.png` | action length per class against stride / window spans |
| `data_video_structure.png` | background share, video lengths, gaps between same-class instances |
| `data_timelines.png` | example ground-truth timelines |
| `recognition_ablation_dev.png` | paired accuracy changes of 13 sheet/model/prompt variants |
| `recognition_confusion_test.png` | zero-shot confusion matrix on test |
| `probe_recognition_vj.png`, `probe_recognition_qwen.png` | 8 (4) representations × 4 classifiers: CV and test accuracy |
| `probe_recognition_pca_vj.png` | accuracy vs PCA dimension, explained variance |
| `probe_recognition_tsne_vj.png` | t-SNE of two representations, confusable groups highlighted |
| `detection_ablation_dev.png` | per-window AP vs CV detection mAP for 8 window designs |
| `detection_boundary_profile_dev.png` | P(yes) of the true class around action starts / ends by window span |
| `api_vs_local.png` | API vs local: recognition accuracy, detection mAP vs tIoU |
| `detection_errors_test.png` | false-positive breakdown and recall by action length, zero-shot vs head |
| `detection_per_class_test.png` | per-class test AP ordered by action length |
| `detection_timelines_test.png` | three test videos: scores, heads and detections over time |
| `videojev_systems_test.png` | all zero-shot systems on test: detection mAP vs tIoU (full test and API subset), recognition accuracy |
| `videojev_background_vs_map.png` | background windows answered "yes" vs test detection mAP, per system |
| `videojev_per_class_test.png` | per-class test AP of Visual Jev, Qwen3-VL, VideoJev and VideoJev + gate, by action length |
| `videojev_gate_timelines_test.png` | class gate before/after on two test videos: one where it helps, one where it hurts |

## 13. Reproduce

```bash
bash track_b/scripts/reproduce_experiments.sh data          # statistics + data figures (CPU)
bash track_b/scripts/reproduce_experiments.sh rec-ablation  # dev recognition ablations (GPU)
bash track_b/scripts/reproduce_experiments.sh det-ablation  # dev window designs (GPU)
bash track_b/scripts/reproduce_experiments.sh main          # train+test scoring, recognition, round-2 ablations (GPU)
bash track_b/scripts/reproduce_experiments.sh api           # TypeSafe API runs (spent $2.06)
bash track_b/scripts/reproduce_experiments.sh analysis      # all tables and figures (CPU)
```

The `main` stage also contains the Qwen3-VL full-test run and the cost
benchmark, which were added after the dev results. GPU stages took about
7.5 h on 7 RTX 3090s in total; the analysis stage about 1.5 h on CPU.
Analysis modules need `track_b/requirements-analysis.txt` (scikit-learn, matplotlib).

VideoJev (§9; added 2026-10-20) is not part of the script's stages. It needs
`.venv-videojev` and `models/VideoJev-4B` (see `DOWNLOADS.md`). The runs were 7
shards per command over 7 GPUs (`runs/thumos14_videojev/jobs_{dev,test}.txt`
through `scripts/gpu_queue.py`); single-process equivalents:

```bash
PY=.venv-videojev/bin/python; C="--config track_b/configs/thumos14_videojev.yaml"
$PY -m trackb score-videos $C --split dev && $PY -m trackb recognize $C --split dev
$PY -m trackb tune $C --split dev        # tuned_aggregation.json, frozen before test
$PY -m trackb score-videos $C --split test --allow-test && $PY -m trackb recognize $C --split test --allow-test
$PY -m trackb detect $C --split test --allow-test
G="--config track_b/configs/thumos14_videojev_gate.yaml"       # class gate (reuses the scores above)
$PY -m trackb score-gate $G --split dev && $PY -m trackb tune $G --split dev --cv 5
$PY -m trackb score-gate $G --split test --allow-test && $PY -m trackb detect $G --split test --allow-test
.venv/bin/python -m trackb.analysis.videojev_study dev
.venv/bin/python -m trackb.analysis.videojev_study test
.venv/bin/python -m trackb.analysis.videojev_study figures
```
