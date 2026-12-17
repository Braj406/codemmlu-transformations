#!/bin/bash
# LTO step 1 GPU queue (reports/14_lto_plan.md section 7, steps 2-3). Sequential, one GPU job at a time.
# POOL (TRAIN) items only: lq_check per model, then the cap/prompt pilot (180 PILOT items, max_new 1024, k=2,
# both prompt variants) for qwen15, qwen05, qwen3 (qwen3 on 10 items per subset to stay near 3 GPU-h),
# then the CPU pilot report. Nothing touches DEV or TEST.
# Launch (detached):  nohup bash lto_q/queue_step1.sh > /dev/null 2>&1 &
# Log: results/lto_q/logs/queue_step1.out, last line STEP1_EXIT=<code>.
#   exit codes: 0 ok | 3 disk guard | 9 plan missing | 10 CPU tests | 11 lq_check | 20 generation | 30 report
set -u
REPO=/home/diversity_project/codemmlu
cd "$REPO" || exit 1
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p results/lto_q/logs
LOG=results/lto_q/logs/queue_step1.out
exec >> "$LOG" 2>&1
MIN_FREE_GB=30
QWEN3_NPS=10

finish() { echo "== $(date '+%F %T') STEP1_EXIT=$1"; exit "$1"; }
guard() {
  local free
  free=$(df -BG --output=avail "$REPO/results" | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "DISK GUARD: ${free} GB free < ${MIN_FREE_GB} GB"; finish 3; fi
}
run() { echo "== $(date '+%F %T') START $*"; local t0=$SECONDS; "$@"; local rc=$?;
        echo "== $(date '+%F %T') END rc=$rc ($((SECONDS - t0)) s) $*"; return $rc; }

echo "== $(date '+%F %T') queue_step1 start, host $(hostname), $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
[ -f results/lto_q/plan.json ] || { echo "results/lto_q/plan.json missing (run lq_make_plan.py)"; finish 9; }
sha256sum results/lto_q/plan.json lto_q/*.py

guard
CUDA_VISIBLE_DEVICES="" run python lto_q/lq_check.py --cpu_tests || finish 10
for m in qwen05 qwen15 qwen3; do
  guard
  run python lto_q/lq_check.py --model "$m" || finish 11
done
for m in qwen15 qwen05 qwen3; do
  nps=()
  [ "$m" = qwen3 ] && nps=(--n_per_subset "$QWEN3_NPS")
  for v in a b; do
    guard
    run python lto_q/lq_generate.py --model "$m" --part pilot --k 2 --max_new 1024 --prompt_variant "$v" \
        --min_free_gb "$MIN_FREE_GB" ${nps[@]+"${nps[@]}"}
    rc=$?; [ $rc -eq 3 ] && finish 3; [ $rc -ne 0 ] && finish 20
  done
done
CUDA_VISIBLE_DEVICES="" run python lto_q/lq_pilot_report.py || finish 30
finish 0
