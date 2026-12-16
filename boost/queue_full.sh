#!/usr/bin/env bash
# boost/queue_full.sh -- step 2 (approved 2026-12-15): LoRA + controls (P1), lora_noexec + seeds (P4/P6),
# then the CPU preds that need only these outputs. Does NOT run VIEWS, m3, m4 or EVAL. TEST gold is never opened.
set -uo pipefail
ROOT=/home/diversity_project/codemmlu; cd "$ROOT"
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh; conda activate codemmlu
export HF_DATASETS_OFFLINE=1
RES=results/boost; LOG=$RES/logs; Q=$LOG/queue_full.out
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$Q"; }
say "queue_full start"
LORA=1 LATE=1 LORA_DRY=0 DIRECT=1 CPU_METHODS=0 VIEWS=0 EXTRA=0 EVAL=0 bash boost/run_full.sh >> "$Q" 2>&1
rc=$?; say "GPU stage RUN_FULL_EXIT=$rc"
[ $rc -ne 0 ] && { say "QUEUE_FULL_EXIT=$rc"; exit $rc; }
cpu(){ local n=$1; shift; say "START $n"; if env CUDA_VISIBLE_DEVICES="" "$@" > "$LOG/$n.out" 2>&1; then say "DONE $n"; else say "FAIL $n (see $LOG/$n.out)"; fail=1; fi; }
fail=0
for m in qwen05 qwen15 qwen3; do
  cpu "${m}_m5"       python boost/methods/m5_lora.py --model $m
  cpu "${m}_m5_noaug" python boost/methods/m5_lora_noaug.py --model $m
  cpu "${m}_m5_lm"    python boost/methods/m5_lora_lm.py --model $m
done
[ -e $RES/qwen05/lora_noexec_s0/direct_test.pt ] && cpu qwen05_m5_noexec python boost/methods/m5_lora_noexec.py --model qwen05
for s in 1 2; do
  [ -e $RES/qwen05/lora_s$s/direct_test.pt ] && cpu qwen05_m5_s$s python boost/methods/m5_lora.py --model qwen05 --tag lora_s$s --method m5_lora_s$s
done
for m in qwen05 qwen15 qwen3; do
  [ -e $RES/$m/preds/m1_probe_ans.npz ] || cpu "${m}_m1" env OMP_NUM_THREADS=1 python boost/methods/m1_probe_ans.py --model $m --jobs 8
  [ -e $RES/$m/preds/m2_probe_opt.npz ] || cpu "${m}_m2" python boost/methods/m2_probe_opt.py --model $m
done
say "QUEUE_FULL_EXIT=$fail"
