#!/bin/bash
# LTO step 1b GPU queue: re-pilot that forces short real reasoning (user-approved). Sequential, one GPU job at a time.
# POOL (TRAIN) pilot items only (--part pilot --n_per_subset 10 = the same 90 uids as the step-1 qwen3 pilot), k=4
# (plan["demos"][uid][:4]), max_new 768. Nothing touches DEV or TEST; step-1 result dirs are not touched (new tags
# pilot_<v>_m768_k4_nps10).
#   Stage A  qwen15: variants b (control), c, d, e
#            -> repilot_analysis.py select (CPU) writes results/lto_q/pilot/repilot/choice.json with the PRE-SET rule:
#               eligible iff real-reasoning share >= 60% (cot_len > 16 and not answer-only: <= 3 words before
#               "answer is"), cap-hit <= 5%, loop <= 5%, stage-2 acc >= acc(b) - 3 pts (same items); among eligible
#               the highest fraction of questions with mixed correctness over the 4 samples; tie -> higher accuracy;
#               none eligible -> b, flagged NONE_ELIGIBLE.
#   Stage B  qwen05, qwen3: the chosen variant and b (control); only b if b was chosen
#            -> repilot_analysis.py report (CPU): results/lto_q/pilot/repilot/report.{md,json}
# Launch (detached):  nohup bash lto_q/queue_step1b.sh > /dev/null 2>&1 &
# Log: results/lto_q/logs/queue_step1b.out, last line STEP1B_EXIT=<code>.
#   exit codes: 0 ok | 3 disk guard | 9 plan missing | 10 CPU tests | 20 generation | 25 select | 30 report
set -u
REPO=/home/diversity_project/codemmlu
cd "$REPO" || exit 1
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mkdir -p results/lto_q/logs
LOG=results/lto_q/logs/queue_step1b.out
exec >> "$LOG" 2>&1
MIN_FREE_GB=30
NPS=10; K=4; MAXNEW=768
ANA=results/lto_q/pilot/analysis/repilot_analysis.py
CHOICE=results/lto_q/pilot/repilot/choice.json

finish() { echo "== $(date '+%F %T') STEP1B_EXIT=$1"; exit "$1"; }
guard() {
  local free
  free=$(df -BG --output=avail "$REPO/results" | tail -1 | tr -dc 0-9)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "DISK GUARD: ${free} GB free < ${MIN_FREE_GB} GB"; finish 3; fi
}
run() { echo "== $(date '+%F %T') START $*"; local t0=$SECONDS; "$@"; local rc=$?;
        echo "== $(date '+%F %T') END rc=$rc ($((SECONDS - t0)) s) $*"; return $rc; }
gen() {  # gen <model> <variant>
  guard
  run python lto_q/lq_generate.py --model "$1" --part pilot --n_per_subset "$NPS" --k "$K" --max_new "$MAXNEW" \
      --prompt_variant "$2" --min_free_gb "$MIN_FREE_GB"
  local rc=$?; [ $rc -eq 3 ] && finish 3; [ $rc -ne 0 ] && finish 20; return 0
}

echo "== $(date '+%F %T') queue_step1b start, host $(hostname), $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
[ -f results/lto_q/plan.json ] || { echo "results/lto_q/plan.json missing"; finish 9; }
sha256sum results/lto_q/plan.json lto_q/*.py "$ANA" lto_q/ab_prompt_ids_expected.json

guard
CUDA_VISIBLE_DEVICES="" run python lto_q/lq_check.py --cpu_tests --out results/lto_q/checks/step1b || finish 10

# ---- Stage A: qwen15, b (control) + c, d, e
for v in b c d e; do gen qwen15 "$v"; done
CUDA_VISIBLE_DEVICES="" run python "$ANA" select || finish 25
CH=$(python -c "import json; print(json.load(open('$CHOICE'))['choice'])") || finish 25
FLAG=$(python -c "import json; print(json.load(open('$CHOICE'))['flag'])") || finish 25
case "$CH" in b|c|d|e) ;; *) echo "invalid choice '$CH' in $CHOICE"; finish 25;; esac
echo "== chosen variant: $CH ($FLAG)"

# ---- Stage B: qwen05, qwen3: b (control) + the chosen variant
VS=(b); [ "$CH" != b ] && VS+=("$CH")
for m in qwen05 qwen3; do
  for v in "${VS[@]}"; do gen "$m" "$v"; done
done
CUDA_VISIBLE_DEVICES="" run python "$ANA" report || finish 30
finish 0
