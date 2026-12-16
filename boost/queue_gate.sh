#!/usr/bin/env bash
# Unattended queue (no Claude needed): 1) wait for the DIRECT GPU stage, 2) wait until the leakage audit has
# signed off (Claude creates results/boost/gate_ready after the audit re-check passes), 3) run the train-only
# gate (CPU; never reads gold_test.json), 4) stop. LoRA / test scoring are NOT queued (need the user's OK).
set -uo pipefail
ROOT=/home/diversity_project/codemmlu; cd "$ROOT"
LOG=results/boost/logs/queue_gate.out
log(){ echo "[$(date '+%F %T')] $*" >> "$LOG"; }
log "queue started; waiting for DIRECT stage"
until grep -q "EXIT=" results/boost/logs/run_direct.out 2>/dev/null; do sleep 120; done
if ! grep -q "EXIT=0" results/boost/logs/run_direct.out; then log "DIRECT stage failed -- stop"; exit 1; fi
log "DIRECT done; waiting for audit sign-off (results/boost/gate_ready)"
until [ -e results/boost/gate_ready ]; do sleep 120; done
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1
log "START gate (CPU)"
if CUDA_VISIBLE_DEVICES="" python boost/evaluate.py --gate --jobs 24 > results/boost/logs/gate.out 2>&1; then
  log "DONE gate -> results/boost/gate/"; echo GATE_EXIT=0 >> "$LOG"
else
  log "FAIL gate (see results/boost/logs/gate.out)"; echo GATE_EXIT=1 >> "$LOG"
fi
