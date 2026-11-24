#!/bin/bash
# Track B experiments, in the order they were run (2026-10-18). Each stage
# can be run on its own; GPU stages use scripts/gpu_queue.py over 7 RTX 3090s
# (two Visual Jev processes per GPU). Stages marked API spend money (the
# ledger in runs/api_spend.json and api.budget_usd cap it).
#
#   bash track_b/scripts/reproduce_experiments.sh <stage>
#
# Stages: data | rec-ablation | det-ablation | main | api | analysis
set -euo pipefail
cd "$(dirname "$0")/../.."   # repository root
. ./env.sh
PY=.venv/bin/python
SLOTS=0,1,1,2,2,3,3,4,4,5,5,6,6

case "${1:-}" in
data)
  # THUMOS14 statistics and figures (no GPU)
  $PY -m trackb.analysis.data_explore
  ;;
rec-ablation)
  # 15 zero-shot recognition settings on the 538 dev segments (runs/exp/rec_dev/<setting>)
  $PY scripts/gpu_queue.py runs/exp/jobs_rec_dev.txt --slots $SLOTS --log-dir runs/logs/rec_dev
  $PY scripts/gpu_queue.py runs/exp/jobs_rec_budget.txt --slots 5 --log-dir runs/logs/rec_budget
  $PY -m trackb.analysis.exec_paths --n 40 --device cuda:0          # shared-question execution check
  ;;
det-ablation)
  # window designs on the 40 dev videos (runs/exp/det_dev/<design>)
  $PY scripts/gpu_queue.py runs/exp/jobs_det_dev1.txt --slots $SLOTS --log-dir runs/logs/det_dev1
  ;;
main)
  # selected design (9 frames / 4 s) on train + test, recognition on train + test,
  # and the second-round dev ablations (Qwen3-VL without adapter, shuffled context)
  $PY track_b/scripts/make_main_jobs.py --span 4 --det-dir runs/exp/det_dev/span4 \
      --det-extra "--set detection.span_s=4" > runs/exp/jobs_main.txt
  $PY scripts/gpu_queue.py runs/exp/jobs_main.txt --slots $SLOTS --log-dir runs/logs/main
  # adapter control on the full test set (added after the dev result)
  $PY scripts/gpu_queue.py runs/exp/jobs_qwen_test.txt --slots $SLOTS --log-dir runs/logs/qwen_test
  CUDA_VISIBLE_DEVICES=1 $PY -m trackb.analysis.cost_bench --n 30   # clean timing, idle GPU
  ;;
api)
  # TypeSafe Jev API on matched inputs ($2.06 spent on 2026-10-18 at $0.042 / Mtok)
  A="--config track_b/configs/thumos14_jev_api.yaml --set api.max_concurrency=16"
  D="$A --set detection.span_s=4 --set detection.batch_requests=16 --set run.out_dir=runs/exp/api/det"
  $PY -m trackb api-test --config track_b/configs/thumos14_jev_api.yaml
  $PY -m trackb recognize $A --split dev --set run.out_dir=runs/exp/api/rec --set recognition.batch_requests=16
  $PY -m trackb recognize $A --split test --allow-test --set run.out_dir=runs/exp/api/rec \
      --set recognition.batch_requests=16
  $PY -m trackb score-videos $D --split dev
  # predefined test subset: every 4th test video (data/splits/api_test_subset.json)
  $PY -m trackb score-videos $D --split test --allow-test \
      --videos $($PY -c "import json; print(' '.join(json.load(open('data/splits/api_test_subset.json'))['videos']))")
  ;;
analysis)
  # everything below reads caches only (CPU); outputs go to results/trackb/
  $PY -m trackb.analysis.recognition_ablation --root runs/exp/rec_dev --baseline vj_s0_f9
  $PY -m trackb.analysis.detection_study ablation --root runs/exp/det_dev --split dev
  $PY -m trackb.analysis.probe_recognition --run runs/exp/rec_main/vj --backend visual_jev_local --tag vj
  $PY -m trackb.analysis.probe_recognition --run runs/exp/rec_main/qwen --backend qwen3vl_base_local \
      --tag qwen --features lm_img lm_last lm_last+pyes pyes --skip-analysis
  SD=$(ls -d runs/exp/det_dev/span4/scores/visual_jev_local_*)
  $PY -m trackb.analysis.detection_study probe --scores-dirs "$SD" --tag main   # or --part / merge in parallel
  $PY -m trackb.analysis.test_systems
  $PY -m trackb.analysis.api_compare
  $PY -m trackb.analysis.final_report --scores-dir "$SD" --probe-feature pyes+ctx
  ;;
*)
  sed -n 2,12p "$0"; exit 1 ;;
esac
