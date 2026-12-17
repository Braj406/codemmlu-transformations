#!/bin/bash
# P1 DEV test (results/lto_q/LTO_PREREG_P1.json). Strict order: (a) train + save + freeze the classifiers on TRAIN
# lrm_train (CPU), (b) DEV generation (GPU), (c) DEV capture (GPU), (d) one-shot DEV evaluation (CPU).
# Never touches TEST (no --part test anywhere; gold_test.json is guarded in every script).
set -u
REPO=/home/diversity_project/codemmlu; cd "$REPO" || exit 1
mkdir -p results/lto_q/logs
LOG=results/lto_q/logs/queue_dev.out; exec >> "$LOG" 2>&1
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu \
  || { echo "conda activate failed"; echo "== DEV_EXIT=10"; exit 10; }
[ "${CONDA_DEFAULT_ENV:-}" = codemmlu ] || { echo "wrong env ${CONDA_DEFAULT_ENV:-none}"; echo "== DEV_EXIT=10"; exit 10; }
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "== $(date '+%F %T') START dev test"
sha256sum results/lto_q/LTO_PREREG_P1.json results/lto_q/plan.json lto_q/lq_train_classifiers.py lto_q/lq_dev_eval.py \
  lto_q/lq_generate.py lto_q/lq_capture.py lto_q/lq_scale_analysis.py lto_q/lq_common.py lto_q/queue_dev.sh
python -c "import torch; print('torch', torch.__version__); assert torch.__version__.startswith('2.5.1')" || { echo "== DEV_EXIT=10"; exit 10; }

echo "== $(date '+%F %T') (a) train + save + freeze classifiers (CPU)"
CUDA_VISIBLE_DEVICES="" python lto_q/lq_train_classifiers.py || { echo "== DEV_EXIT=10"; exit 10; }
test -f results/lto_q/classifiers/FROZEN_DEV_P1.json || { echo "no FROZEN_DEV_P1.json"; echo "== DEV_EXIT=10"; exit 10; }
sha256sum results/lto_q/classifiers/FROZEN_DEV_P1.json

echo "== $(date '+%F %T') (b) DEV generation"
python lto_q/lq_generate.py --model qwen15 --part dev --k 4 --max_new 768 --prompt_variant e --min_free_gb 30 \
  || { echo "== DEV_EXIT=20"; exit 20; }

echo "== $(date '+%F %T') (c) DEV capture"
python lto_q/lq_capture.py --run_dir results/lto_q/gen/qwen15/dev_e_m768_k4 \
  --out results/lto_q/dev_test/capture_qwen15_dev_e || { echo "== DEV_EXIT=30"; exit 30; }

echo "== $(date '+%F %T') (d) DEV evaluation (one shot)"
CUDA_VISIBLE_DEVICES="" python lto_q/lq_dev_eval.py || { echo "== DEV_EXIT=40"; exit 40; }
echo "== $(date '+%F %T') done"
echo "== DEV_EXIT=0"
