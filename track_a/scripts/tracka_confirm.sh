#!/usr/bin/env bash
# Track A confirmation runs for the two candidate improvements over plain ActionFormer:
#   (a) a small content adapter on the regression head (aux_reg: content), seen on test (+0.59, p≈0.08)
#       but not on dev (−1.00); and the diff version of it (aux_reg: diff, window 4)
#   (b) a longer schedule (45 + 5 epochs), better than 35 epochs on dev (+1.03)
# 1. 5-fold CV over the 200 training-pool videos (fold 0 = existing dev runs; folds 1-4 here), seeds 0 1
# 2. extra test seeds 3-6 for baseline / reg_content / reg_diff_w4 (same fixed settings: replication only)
# 3. 50-epoch baseline on test, seeds 0-2
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
. ./env.sh
PY=.venv-tracka/bin/python
LOGS=runs/tracka/logs
GPUS=(${GPUS:-0 1 2 3 4 5 6 0 1 2 3 4 5 6})
declare -a PIDS=()
slot=0
run() {
  local name=$1; shift
  local gpu=${GPUS[$((slot % ${#GPUS[@]}))]}
  if (( ${#PIDS[@]} >= ${#GPUS[@]} )); then wait "${PIDS[0]}" || echo "  (a job failed: see $LOGS)"; PIDS=("${PIDS[@]:1}"); fi
  echo "[gpu $gpu] $name"
  "$@" --gpu "$gpu" > "$LOGS/$name.log" 2>&1 &
  PIDS+=($!)
  slot=$((slot + 1))
}
T="$PY -m tracka.run train"
ANN=data/thumos14/actionformer/annotations
for s in 0 1; do
  for k in 1 2 3 4; do
    J="--set dataset.json_file=$ANN/thumos14_tracka_cv$k.json"
    run cv${k}_base_s$s        $T track_a/configs/af_dev.yaml --seed $s --tag cv$k $J
    run cv${k}_regc_s$s        $T track_a/configs/af_dev.yaml --seed $s --tag reg_content_cv$k $J --set model.aux_reg.type=content
    run cv${k}_regd_s$s        $T track_a/configs/af_dev.yaml --seed $s --tag reg_diff_w4_cv$k $J --set model.aux_reg.type=diff --set model.aux_reg.window=4
    run cv${k}_ep50_s$s        $T track_a/configs/af_dev.yaml --seed $s --tag ep50_cv$k $J --set opt.epochs=45
  done
done
for s in 3 4 5 6; do
  run final_base_s$s  $T track_a/configs/af_final.yaml --seed $s
  run final_regc_s$s  $T track_a/configs/af_final.yaml --seed $s --tag reg_content --set model.aux_reg.type=content
  run final_regd_s$s  $T track_a/configs/af_final.yaml --seed $s --tag reg_diff_w4 --set model.aux_reg.type=diff --set model.aux_reg.window=4
done
for s in 0 1 2; do
  run final_ep50_s$s  $T track_a/configs/af_final.yaml --seed $s --tag ep50 --set opt.epochs=45
done
for p in "${PIDS[@]}"; do wait "$p" || echo "  (a job failed)"; done
echo done
