#!/bin/bash
set -u
REPO=/home/diversity_project/codemmlu; cd "$REPO" || exit 1
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
LOG=results/lto_q/logs/queue_capture.out; exec >> "$LOG" 2>&1
echo "== $(date '+%F %T') START capture"; sha256sum results/lto_q/capture_test/RULE.json lto_q/lq_capture.py lto_q/lq_scale_analysis.py
python lto_q/lq_capture.py || { echo "== CAPTURE_EXIT=10"; exit 10; }
echo "== $(date '+%F %T') START analysis"
python lto_q/lq_scale_analysis.py --capture_dir results/lto_q/capture_test/qwen15_pool_e || { echo "== CAPTURE_EXIT=20"; exit 20; }
echo "== $(date '+%F %T') START control"
python lto_q/lq_scale_analysis.py --capture_dir results/lto_q/capture_test/qwen15_pool_e --control shuffle --control_seed 0 --out results/lto_q/capture_test/control_shuffle0 || { echo "== CAPTURE_EXIT=30"; exit 30; }
echo "== $(date '+%F %T') CAPTURE_EXIT=0"
