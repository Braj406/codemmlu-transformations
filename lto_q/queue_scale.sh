#!/bin/bash
# LTO scale test: qwen15 x lrm_train (1,500 TRAIN items) x k=4, variant e, max_new 768. TRAIN only.
set -u
REPO=/home/diversity_project/codemmlu; cd "$REPO" || exit 1
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
LOG=results/lto_q/logs/queue_scale.out; exec >> "$LOG" 2>&1
echo "== $(date '+%F %T') START scale gen"; sha256sum results/lto_q/scale_test/RULE.json lto_q/*.py
python lto_q/lq_generate.py --model qwen15 --part pool --pool_set lrm_train --k 4 --max_new 768 --prompt_variant e --min_free_gb 30
rc=$?; echo "== $(date '+%F %T') SCALE_EXIT=$rc"
