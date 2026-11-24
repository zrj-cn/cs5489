#!/usr/bin/env bash
# Track A experiment sequence. Run stages one at a time, in order:
#
#   bash track_a/scripts/tracka_experiments.sh prepare     # splits json, md5 + counts check
#   bash track_a/scripts/tracka_experiments.sh explore     # diff-vs-boundary study, PCA (training pool only)
#   bash track_a/scripts/tracka_experiments.sh svm         # recognition baselines
#   bash track_a/scripts/tracka_experiments.sh pretrained  # released ActionFormer checkpoint on test (setup check)
#   bash track_a/scripts/tracka_experiments.sh dev         # none / content / diff x 3 seeds, train -> dev
#   bash track_a/scripts/tracka_experiments.sh ablate      # diff branch variants on dev (lag, type, dim, streams)
#   bash track_a/scripts/tracka_experiments.sh boundary    # auxiliary start/end supervision, with and without diff
#   bash track_a/scripts/tracka_experiments.sh fusion      # zero-init gated residual fusion; 50-epoch schedule
#   bash track_a/scripts/tracka_experiments.sh final       # chosen settings, train+dev -> test, 3 seeds
#   bash track_a/scripts/tracka_experiments.sh tm          # TemporalMaxer dev + final
#
# GPUS="1 2 3" restricts which GPUs are used (one job per GPU at a time).
# ActionFormer needs ~4.5 GB to train and up to ~10 GB at inference.
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
. ./env.sh
PY=.venv-tracka/bin/python
GPUS=(${GPUS:-1 2 3 4 5 6})
SEEDS=(${SEEDS:-0 1 2})
LOGS=runs/tracka/logs
mkdir -p "$LOGS"

# run "name" cmd... : queue a job on the next free GPU slot
declare -a PIDS=()
slot=0
run() {
  local name=$1; shift
  local gpu=${GPUS[$((slot % ${#GPUS[@]}))]}
  if (( ${#PIDS[@]} >= ${#GPUS[@]} )); then wait "${PIDS[0]}" || echo "  (a job failed, see $LOGS)"; PIDS=("${PIDS[@]:1}"); fi
  echo "[gpu $gpu] $name"
  "$@" --gpu "$gpu" > "$LOGS/$name.log" 2>&1 &
  PIDS+=($!)
  slot=$((slot + 1))
}
finish() { for p in "${PIDS[@]}"; do wait "$p" || echo "  (a job failed, see $LOGS)"; done; PIDS=(); }

case "${1:-}" in
prepare)
  $PY -m tracka.splits
  ;;
explore)
  $PY -m tracka.analysis boundary
  $PY -m tracka.analysis pca
  ;;
svm)
  $PY -m tracka.svm_baseline
  ;;
pretrained)
  ck=data/thumos14/actionformer/pretrained/thumos_i3d_reproduce/epoch_034.pth.tar
  $PY -m tracka.run eval "$ck" --config track_a/configs/af_reproduce.yaml --split test \
      --out runs/tracka/pretrained_actionformer --gpu "${GPUS[0]}"
  ;;
dev)
  for s in "${SEEDS[@]}"; do
    for v in af_dev af_dev_content af_dev_diff; do
      run "${v}_s$s" $PY -m tracka.run train track_a/configs/$v.yaml --seed "$s" --eval-every 5
    done
  done
  finish
  ;;
ablate)
  for s in "${SEEDS[@]}"; do
    for lag in 2 4; do
      run "diff_lag${lag}_s$s" $PY -m tracka.run train track_a/configs/af_dev_diff.yaml --seed "$s" \
          --tag lag$lag --set model.aux_branch.lag=$lag --eval-every 5
    done
    for t in central both; do
      run "diff_${t}_s$s" $PY -m tracka.run train track_a/configs/af_dev_diff.yaml --seed "$s" \
          --tag $t --set model.aux_branch.diff_type=$t --eval-every 5
      run "content_${t}_s$s" $PY -m tracka.run train track_a/configs/af_dev_content.yaml --seed "$s" \
          --tag $t --set model.aux_branch.diff_type=$t --eval-every 5
    done
    for d in 64 256; do
      for v in diff content; do
        run "${v}_dim${d}_s$s" $PY -m tracka.run train track_a/configs/af_dev_$v.yaml --seed "$s" \
            --tag dim$d --set model.aux_branch.dim=$d --eval-every 5
      done
    done
    run "diff_split_s$s" $PY -m tracka.run train track_a/configs/af_dev_diff.yaml --seed "$s" \
        --tag split --set model.aux_branch.streams=split --eval-every 5
  done
  finish
  ;;
boundary)
  for s in "${SEEDS[@]}"; do
    for w in 0.5 1.0; do
      run "bnd_w${w}_s$s" $PY -m tracka.run train track_a/configs/af_dev.yaml --seed "$s" \
          --tag bnd_w$w --set model.aux_boundary.weight=$w --eval-every 5
      run "diff_bnd_w${w}_s$s" $PY -m tracka.run train track_a/configs/af_dev_diff.yaml --seed "$s" \
          --tag bnd_w$w --set model.aux_boundary.weight=$w --eval-every 5
    done
    run "bnd_w1.0_sig1_s$s" $PY -m tracka.run train track_a/configs/af_dev.yaml --seed "$s" \
        --tag bnd_w1.0_sig1 --set model.aux_boundary.weight=1.0 --set model.aux_boundary.sigma=1.0 --eval-every 5
  done
  finish
  ;;
fusion)
  # Round 2 after dev/ablate: concat branches trail the baseline at epoch 35.
  # (a) gated_add starts from the original function; (b) longer schedule (45+5 epochs)
  for s in "${SEEDS[@]}"; do
    for v in diff content; do
      run "${v}_gated_s$s" $PY -m tracka.run train track_a/configs/af_dev_$v.yaml --seed "$s" \
          --tag gated --set model.aux_branch.fusion=gated_add --eval-every 5
    done
    for v in af_dev af_dev_diff af_dev_content; do
      run "${v}_ep50_s$s" $PY -m tracka.run train track_a/configs/$v.yaml --seed "$s" \
          --tag ep50 --set opt.epochs=45 --eval-every 5
    done
    run "diff_gated_ep50_s$s" $PY -m tracka.run train track_a/configs/af_dev_diff.yaml --seed "$s" \
        --tag gated_ep50 --set model.aux_branch.fusion=gated_add --set opt.epochs=45 --eval-every 5
  done
  finish
  ;;
final)
  # Edit the af_final_* configs (or pass --set) to the settings chosen on dev first.
  for s in "${SEEDS[@]}"; do
    for v in af_final af_final_content af_final_diff; do
      run "${v}_s$s" $PY -m tracka.run train track_a/configs/$v.yaml --seed "$s"
    done
  done
  finish
  ;;
tm)
  for s in "${SEEDS[@]}"; do
    run "tm_dev_s$s" $PY -m tracka.run train track_a/configs/tm_dev.yaml --seed "$s" --eval-every 5
  done
  finish
  for s in "${SEEDS[@]}"; do
    run "tm_final_s$s" $PY -m tracka.run train track_a/configs/tm_final.yaml --seed "$s"
  done
  finish
  ;;
*)
  sed -n '2,15p' "$0"; exit 1
  ;;
esac
