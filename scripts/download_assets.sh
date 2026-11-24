#!/usr/bin/env bash
# Download helper for the large assets of both tracks. The framework never runs
# this itself. Targets (run one at a time; every step resumes if interrupted):
#
#   bash scripts/download_assets.sh third-party         # upstream code, pinned commits ~20 MB
#   bash scripts/download_assets.sh tracka-features     # Track A: I3D features + json 4.74 GB
#   bash scripts/download_assets.sh tracka-pretrained   # Track A: released AF ckpt  433 MB
#   bash scripts/download_assets.sh qwen                # Qwen3-VL-4B-Instruct       8.89 GB
#   bash scripts/download_assets.sh adapter             # Visual Jev LoRA, seed 0    132 MB
#   bash scripts/download_assets.sh adapter-seeds       # + seed1, seed2             264 MB
#   bash scripts/download_assets.sh thumos-annotations  # official TH14 annotations  ~0.4 MB
#   bash scripts/download_assets.sh thumos-videos       # 413 annotated videos       34.8 GB
#   bash scripts/download_assets.sh videojev            # VideoJev-4B checkpoint     ~9.4 GB
#   bash scripts/download_assets.sh videojev-code       # VideoJev source @ 7f8b38a  ~9 MB
#
# Uses scripts/hf_fetch.py (Python standard library only; resumes and checks
# SHA-256 against the Hub). PY selects the interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
. ./env.sh

PY=${PY:-python3}
MODELS=${TRACKB_MODELS_DIR:-models}
THUMOS=${TRACKB_THUMOS_DIR:-data/thumos14}
QWEN_REV=${QWEN_REV:-main}          # pin a commit hash here for exact reproducibility
ADAPTER_REV=${ADAPTER_REV:-main}
MIRROR=${THUMOS_HF_MIRROR:-athar0315/Thumos14}
VIDEOJEV_REV=${VIDEOJEV_REV:-1c1a253bf90dfa66176124d25a48ffb791d517d5}     # Hub commit, 2026-10-17
VIDEOJEV_CODE_REV=${VIDEOJEV_CODE_REV:-7f8b38aa7df67721303cdc61f06d8435f3c7db89}  # GitHub, 2026-10-18

clone_at() {  # clone_at <url> <dir> <commit>
  [ -d "$2/.git" ] || git clone "$1" "$2"
  git -C "$2" checkout -q "$3"
}

case "${1:-}" in
  third-party)
    clone_at https://github.com/happyharrycn/actionformer_release.git third_party/actionformer_release 61ea7eb
    clone_at https://github.com/TuanTNG/TemporalMaxer.git             third_party/TemporalMaxer       ce3fee0
    clone_at https://github.com/guanxuyu-sv/Visual-Jev.git            third_party/Visual-Jev          a392eae
    clone_at https://github.com/MCG-NJU/VideoJev                      third_party/VideoJev            "$VIDEOJEV_CODE_REV"
    ;;
  tracka-features)
    # ActionFormer's THUMOS14 package (Google Drive id from the ActionFormer README); needs gdown
    # (in track_a/requirements.txt). md5 published upstream: 375f76ffbf7447af1035e694971ec9b2.
    mkdir -p "$THUMOS/actionformer_dl" "$THUMOS/actionformer"
    f="$THUMOS/actionformer_dl/thumos.tar.gz"
    [ -s "$f" ] || "$PY" -m gdown 1zt2eoldshf99vJMDuu8jqxda55dCyhZP -O "$f"
    echo "375f76ffbf7447af1035e694971ec9b2  $f" | md5sum -c -
    tar xzf "$f" -C "$THUMOS/actionformer" --strip-components=1
    ;;
  tracka-pretrained)
    mkdir -p "$THUMOS/actionformer_dl" "$THUMOS/actionformer/pretrained"
    f="$THUMOS/actionformer_dl/thumos_i3d_pretrained.zip"
    [ -s "$f" ] || "$PY" -m gdown 1isG3bc1dG5-llBRFCivJwz_7c_b0XDcY -O "$f"
    unzip -oq "$f" -d "$THUMOS/actionformer/pretrained"
    ;;
  qwen)
    "$PY" scripts/hf_fetch.py model Qwen/Qwen3-VL-4B-Instruct "$MODELS/Qwen3-VL-4B-Instruct" \
      --revision "$QWEN_REV"
    ;;
  adapter)
    "$PY" scripts/hf_fetch.py model guanxuyu/visual-jev-4b-answer-sft "$MODELS/visual-jev-4b-answer-sft" \
      --revision "$ADAPTER_REV" --include adapter_config.json adapter_model.safetensors README.md
    ;;
  adapter-seeds)
    "$PY" scripts/hf_fetch.py model guanxuyu/visual-jev-4b-answer-sft "$MODELS/visual-jev-4b-answer-sft" \
      --revision "$ADAPTER_REV" --include 'seed1/*' 'seed2/*'
    ;;
  thumos-annotations)
    # Official source. crcv.ucf.edu serves an incomplete TLS certificate chain
    # (curl: "unable to get local issuer certificate"), hence -k. The
    # validation files were checked byte-identical to the HF mirror's copy.
    mkdir -p "$THUMOS/annotations" && cd "$THUMOS/annotations"
    for z in Validation_set/TH14_Temporal_annotations_validation.zip test_set/TH14_Temporal_annotations_test.zip; do
      curl -fSk -L -C - -o "$(basename "$z")" "https://www.crcv.ucf.edu/THUMOS14/$z"
      unzip -oq "$(basename "$z")" -d "$(basename "$z" .zip)"
    done
    ;;
  thumos-videos)
    # The official video archives (storage.googleapis.com/thumos14_files/...)
    # returned HTTP 403 on 2026-10-18. Instead, fetch only the 200 validation +
    # 213 test videos that have temporal annotations, from a Hugging Face mirror
    # holding the original mp4 files (SHA-256 checked against the Hub), then
    # link them where the configs expect them.
    "$PY" - <<'EOF'
import sys; sys.path.insert(0, ".")
from trackb.config import load_config
from trackb.data.thumos14 import Thumos14
cfg = load_config("track_b/configs/thumos14_visual_jev.yaml")
ds = Thumos14(cfg["data"], list(cfg["questions"]["classes"]))
open("data/thumos14/needed_videos.txt", "w").write("".join(f"videos/{v}.mp4\n" for v in sorted(ds.videos)))
print(len(ds.videos), "annotated videos listed in data/thumos14/needed_videos.txt")
EOF
    "$PY" scripts/hf_fetch.py dataset "$MIRROR" "$THUMOS/hf_mirror" \
      --include-file "$THUMOS/needed_videos.txt" --workers 4
    "$PY" track_b/scripts/link_thumos_videos.py --config track_b/configs/thumos14_visual_jev.yaml --src "$THUMOS/hf_mirror/videos"
    ;;
  videojev)
    # Complete HF package (weights, processor, remote code); no separate base model needed.
    "$PY" scripts/hf_fetch.py model ZhuYuhan/VideoJev-4B "$MODELS/VideoJev-4B" --revision "$VIDEOJEV_REV"
    ;;
  videojev-code)
    clone_at https://github.com/MCG-NJU/VideoJev third_party/VideoJev "$VIDEOJEV_CODE_REV"
    ;;
  *)
    sed -n '2,18p' "$0"; exit 1 ;;
esac
