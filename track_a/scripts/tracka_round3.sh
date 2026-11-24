#!/usr/bin/env bash
# Track A round 3 (dev only): where and how to use the difference signal.
#   reg   : difference of FPN features -> regression head only (zero-init), + content control
#   box   : input branch with box (windowed-mean) difference, + content control, + branch dropout
# Kept separate from tracka_experiments.sh so editing never touches a running stage script.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
. ./env.sh
PY=.venv-tracka/bin/python
LOGS=runs/tracka/logs
GPUS=(${GPUS:-1 2 3 4 5 6})
SEEDS=(${SEEDS:-0 1 2})
declare -a PIDS=()
slot=0
run() {
  local name=$1; shift
  local gpu=${GPUS[$((slot % ${#GPUS[@]}))]}
  if (( ${#PIDS[@]} >= ${#GPUS[@]} )); then wait "${PIDS[0]}" || echo "  (a job failed: ${name})"; PIDS=("${PIDS[@]:1}"); fi
  echo "[gpu $gpu] $name"
  "$@" --gpu "$gpu" --eval-every 5 > "$LOGS/$name.log" 2>&1 &
  PIDS+=($!)
  slot=$((slot + 1))
}
T="$PY -m tracka.run train"
for s in "${SEEDS[@]}"; do
  run reg_diff_w2_s$s    $T track_a/configs/af_dev.yaml --seed $s --tag reg_diff_w2 --set model.aux_reg.type=diff --set model.aux_reg.window=2
  run reg_content_s$s    $T track_a/configs/af_dev.yaml --seed $s --tag reg_content --set model.aux_reg.type=content
  run reg_diff_w4_s$s    $T track_a/configs/af_dev.yaml --seed $s --tag reg_diff_w4 --set model.aux_reg.type=diff --set model.aux_reg.window=4
  run diff_box2_s$s      $T track_a/configs/af_dev_diff.yaml --seed $s --tag box2 --set model.aux_branch.diff_type=box --set model.aux_branch.lag=2
  run content_box2_s$s   $T track_a/configs/af_dev_content.yaml --seed $s --tag box2 --set model.aux_branch.diff_type=box --set model.aux_branch.lag=2
  run diff_box4_s$s      $T track_a/configs/af_dev_diff.yaml --seed $s --tag box4 --set model.aux_branch.diff_type=box --set model.aux_branch.lag=4
  run diff_box2_drop_s$s $T track_a/configs/af_dev_diff.yaml --seed $s --tag box2_drop03 --set model.aux_branch.diff_type=box --set model.aux_branch.lag=2 --set model.aux_branch.dropout=0.3
  run content_drop_s$s   $T track_a/configs/af_dev_content.yaml --seed $s --tag drop03 --set model.aux_branch.dropout=0.3
  run diff_drop_s$s      $T track_a/configs/af_dev_diff.yaml --seed $s --tag drop03 --set model.aux_branch.dropout=0.3
done
for p in "${PIDS[@]}"; do wait "$p" || echo "  (a job failed)"; done
echo done
