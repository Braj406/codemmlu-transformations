#!/usr/bin/env bash
# boost/run_full.sh -- the full pre-registered pipeline (reports/09_boost_protocol.md, sections 1-7).
# GPU jobs run strictly SEQUENTIALLY on the single P6000; CPU method jobs follow; then evaluate.py (the only
# reader of gold_test.json) and report.py. Every step logs to results/boost/logs/<step>.out; the script stops at
# the first failure.
#
# Resumable: a step whose final output already exists is SKIPPED (extract.py merged .pt files, LoRA tag dirs with
# dev_acc.json + direct_test.pt + direct_mmlu_cs.pt, method preds .npz). Inside a step, extract.py resumes from
# finished shards. A LoRA run that crashed mid-training restarts that run from scratch (no optimiser checkpoint);
# if training finished (dev_acc.json + adapter/best exist) but scoring did not, only the scoring is re-run.
# Set FORCE=1 to disable the skip logic (not recommended).
#
# DO NOT RUN until the PI says the protocol is frozen. Run it in the background:
#   nohup bash boost/run_full.sh > results/boost/logs/run_full.out 2>&1 &
#
# Stage switches (env vars): SPLIT, LORA_DRY, DIRECT, CPU_METHODS default 1; LORA, VIEWS, LATE, EXTRA, EVAL default 0
# (audit 2026-12-15, D-GATE). Each must be switched on explicitly (e.g. LORA=1), and:
#   LORA / VIEWS / LATE / EXTRA abort unless results/boost/gate/gate.md exists AND results/boost/GATE_REVIEWED
#     (a file the user writes after reviewing the D-GATE report);
#   EVAL (opens TEST gold once) additionally needs results/boost/PROTOCOL_FROZEN.json (user sign-off) and
#     I_AM_SCORING_TEST_ONCE=1; it calls evaluate.py --final_test, which re-checks all of this itself.
# Order follows protocol section 7 priorities: P0 direct -> P1 LoRA + controls -> P0/P1/P2/P3/P5 views ->
# LATE = P4 (lora_noexec) and P6 (seeds 1-2), the items the cut rule drops first, run last.
# NOT included (protocol P4, cut-rule item 3): the Llama-3.2-1B replication.
set -euo pipefail

ROOT=/home/diversity_project/codemmlu
cd "$ROOT"
# shellcheck disable=SC1091
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh
conda activate codemmlu
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}

RES=results/boost
LOG=$RES/logs
mkdir -p "$LOG"
MODELS=${MODELS:-"qwen05 qwen15 qwen3"}
FROZEN_SPLIT_SHA=197ab9c3fa8ef81c5f193692f2c4a35a2c9e754bb4abadbb5ca6442490932ca4
FORCE=${FORCE:-0}
MIN_FREE_GB=${MIN_FREE_GB:-30}

step() {   # step <name> <command...>   (GPU or CPU; output to $LOG/<name>.out)
  local name=$1; shift
  local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "[$(date '+%F %T')] STOP  $name: only ${free} GB free (< ${MIN_FREE_GB} GB)"; exit 1
  fi
  echo "[$(date '+%F %T')] START $name: $*"
  if "$@" > "$LOG/$name.out" 2>&1; then
    echo "[$(date '+%F %T')] DONE  $name"
  else
    echo "[$(date '+%F %T')] FAIL  $name (see $LOG/$name.out)"; exit 1
  fi
}
have() {   # have <file...>: true if every file exists (and FORCE != 1)
  [ "$FORCE" = 1 ] && return 1
  local f; for f in "$@"; do [ -e "$f" ] || return 1; done; return 0
}
skip() { echo "[$(date '+%F %T')] SKIP  $1 (output exists)"; }
cpu() { CUDA_VISIBLE_DEVICES="" "$@"; }

need_gate() {   # need_gate <stage>: D-GATE must have run and been reviewed by the user
  if [ ! -s "$RES/gate/gate.md" ] || [ ! -e "$RES/GATE_REVIEWED" ]; then
    echo "[$(date '+%F %T')] STOP  stage $1 needs $RES/gate/gate.md and $RES/GATE_REVIEWED (D-GATE review)"; exit 1
  fi
}

# guard: torch must stay 2.5.1+cu121 with CUDA
python -c "import torch,sys; assert torch.__version__=='2.5.1+cu121', torch.__version__; assert torch.cuda.is_available()"

# ---------------------------------------------------------------- 1. split: VERIFY ONLY (never regenerate)
# make_split.py stamps split_v1.json with a 'created' time, so re-running it changes the sha256 even when the
# split is identical (the old script would have overwritten the frozen file and then aborted). We only verify.
if [ "${SPLIT:-1}" = 1 ]; then
  sha=$(sha256sum $RES/split_v1.json | cut -d' ' -f1)
  if [ "$sha" != "$FROZEN_SPLIT_SHA" ]; then
    echo "split_v1.json sha256 $sha != frozen $FROZEN_SPLIT_SHA -- STOP (log a deviation before going on)"; exit 1
  fi
  for f in gold_test.json gold_train.json test_leak.json; do
    [ -s "$RES/$f" ] || { echo "missing $RES/$f -- STOP"; exit 1; }
  done
  echo "[$(date '+%F %T')] split_v1.json verified ($sha)"
fi

# ---------------------------------------------------------------- 1b. LoRA dry runs (protocol P0; budget re-projection)
# 50 steps per model, logs step time / peak memory to <tag>/dry_run.jsonl. Re-project the budget from these BEFORE
# letting the LORA stage run on qwen3 (protocol section 7 cut rule; decided on throughput only, never accuracy).
if [ "${LORA_DRY:-1}" = 1 ]; then
  for m in $MODELS; do
    if have "$RES/$m/lora_s0/dry_run.jsonl"; then skip "${m}_lora_dry"; continue; fi
    step "${m}_lora_dry" python boost/lora_train.py --model "$m" --variant aug --dry_steps 50
  done
fi

# ---------------------------------------------------------------- 2. GPU: direct view (P0), ~2.0 GPU-h
if [ "${DIRECT:-1}" = 1 ]; then
  for m in $MODELS; do
    for part in trainx test; do
      if have "$RES/$m/base/direct_$part.pt"; then skip "${m}_direct_$part"; continue; fi
      step "${m}_direct_$part" python boost/extract.py --model "$m" --view direct --part "$part"
    done
  done
fi

lora() {   # lora <model> <stepname> <tag> <lora_train.py args...>
  local m=$1 name=$2 tag=$3; shift 3
  local d=$RES/$m/$tag
  if have "$d/dev_acc.json" "$d/direct_test.pt" "$d/direct_mmlu_cs.pt"; then skip "$name"; return; fi
  if have "$d/dev_acc.json" "$d/adapter/best"; then   # training finished; only scoring is missing
    for part in test mmlu_cs; do
      have "$d/direct_$part.pt" && continue
      step "${name}_score_$part" python boost/extract.py --model "$m" --adapter "$d/adapter/best" \
           --view direct --part "$part" --no_hidden --tag "$tag"
    done
    return
  fi
  step "$name" python boost/lora_train.py --model "$m" "$@" --run_test
}

# ---------------------------------------------------------------- 3. GPU: M5 LoRA + controls (P1)
if [ "${LORA:-0}" = 1 ]; then
  need_gate LORA
  for m in $MODELS; do
    lora "$m" "${m}_lora_aug"   lora_s0       --variant aug
    lora "$m" "${m}_lora_noaug" lora_noaug_s0 --variant noaug
    lora "$m" "${m}_lora_lm"    lora_lm_s0    --variant lm
  done
fi

# ---------------------------------------------------------------- 4. GPU: other views (P0 cf, P1 mmlu_cs, P2, P3, P5)
if [ "${VIEWS:-0}" = 1 ]; then
  need_gate VIEWS
  # the demo files must come from the CURRENT knn_build.py (post-D-WS); files built by an older version stop here
  for f in knn_demos.json knn_rand_demos.json kshot_demos.json; do
    [ -e "$RES/$f" ] || continue
    if ! python -c "import json,hashlib,sys; m=json.load(open('$RES/$f')).get('meta',{}); \
h=hashlib.sha256(open('boost/knn_build.py','rb').read()).hexdigest(); sys.exit(m.get('knn_build_sha256')!=h)"; then
      echo "[$(date '+%F %T')] STOP  $RES/$f was built by an older knn_build.py (pre-D-WS?): move it aside and rebuild"; exit 1
    fi
  done
  if have $RES/knn_demos.json $RES/knn_rand_demos.json $RES/kshot_demos.json; then skip knn_build_test
  else step knn_build_test cpu python boost/knn_build.py --part test; fi
  for m in $MODELS; do
    B=$RES/$m/base
    have "$B/cf_all.pt"           && skip "${m}_cf"            || step "${m}_cf"            python boost/extract.py --model "$m" --view cf --part test
    have "$B/direct_mmlu_cs.pt"   && skip "${m}_direct_mmlucs" || step "${m}_direct_mmlucs" python boost/extract.py --model "$m" --view direct --part mmlu_cs --no_hidden
    have "$B/rot_rotsub.pt"       && skip "${m}_rot_rotsub"    || step "${m}_rot_rotsub"    python boost/extract.py --model "$m" --view rot --part rotsub
    have "$B/rot_test.pt"         && skip "${m}_rot_test"      || step "${m}_rot_test"      python boost/extract.py --model "$m" --view rot --part test
    for v in official cloze choicesonly knnrand kshot; do
      have "$B/${v}_testsub.pt"   && skip "${m}_${v}_testsub"  || step "${m}_${v}_testsub"  python boost/extract.py --model "$m" --view "$v" --part testsub
    done
    have "$B/knn_test.pt"         && skip "${m}_knn_test"      || step "${m}_knn_test"      python boost/extract.py --model "$m" --view knn --part test
  done
fi

# ---------------------------------------------------------------- 5. GPU, cut first: P4 lora_noexec (qwen05), P6 seeds 1-2
if [ "${LATE:-0}" = 1 ] && [[ " $MODELS " == *" qwen05 "* ]]; then
  need_gate LATE
  lora qwen05 qwen05_lora_noexec lora_noexec_s0 --variant aug --exclude_subset execution_prediction
  for s in 1 2; do
    lora qwen05 "qwen05_lora_aug_s$s" "lora_s$s" --variant aug --seed "$s"
  done
fi

# ---------------------------------------------------------------- 6. extra GPU scripts (boost/extra_*.py)
# Only scripts that opt in with a line "# RUN_FULL: gpu" are run here (the current extra_m4_knn_icl.py is a
# CPU dev-only wrapper that refuses full parts, so it is skipped). Each is called with --model <m>.
if [ "${EXTRA:-0}" = 1 ]; then
  need_gate EXTRA
  for f in boost/extra_*.py; do
    [ -e "$f" ] || continue
    if grep -q '^# RUN_FULL: gpu' "$f"; then
      for m in $MODELS; do step "$(basename "$f" .py)_$m" python "$f" --model "$m"; done
    else
      echo "[$(date '+%F %T')] SKIP  $f (no '# RUN_FULL: gpu' marker)"
    fi
  done
fi

# ---------------------------------------------------------------- 7. CPU methods (write results/boost/<m>/preds/)
if [ "${CPU_METHODS:-1}" = 1 ]; then
  for m in $MODELS; do
    P=$RES/$m/preds
    have "$P/m1_probe_ans.npz" && skip "${m}_m1" || \
      step "${m}_m1"  env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python boost/methods/m1_probe_ans.py --model "$m" --jobs 8
    have "$P/m2_probe_opt.npz" && skip "${m}_m2" || step "${m}_m2"  cpu python boost/methods/m2_probe_opt.py --model "$m"
    have "$P/m4_knn_icl.npz"   && skip "${m}_m4" || step "${m}_m4"  cpu python boost/methods/m4_knn_icl.py --model "$m" --mode test
    # m5 CPU modules are cheap (seconds): always re-run so they pick up a re-scored adapter. A LoRA run that was
    # cut (protocol section 7) is reported missing, not fatal: M5 then cannot be claimed for that model.
    for v in "m5_lora:lora_s0" "m5_lora_noaug:lora_noaug_s0" "m5_lora_lm:lora_lm_s0"; do
      mod=${v%%:*}; tag=${v##*:}
      if [ -e "$RES/$m/$tag/direct_test.pt" ]; then step "${m}_${mod}" cpu python "boost/methods/$mod.py" --model "$m"
      else echo "[$(date '+%F %T')] MISSING $RES/$m/$tag/direct_test.pt -> no $mod for $m"; fi
    done
    # last: needs M1/M2 preds + rot views (M3 writes m3_stack or the registered fallback m3_stack_norot)
    if have "$P/m3_stack.npz" || have "$P/m3_stack_norot.npz"; then skip "${m}_m3"
    else step "${m}_m3"  cpu python boost/methods/m3_stack.py --model "$m"; fi
  done
  if [[ " $MODELS " == *" qwen05 "* ]]; then
    [ -e $RES/qwen05/lora_noexec_s0/direct_test.pt ] && step qwen05_m5_noexec cpu python boost/methods/m5_lora_noexec.py --model qwen05
    for s in 1 2; do   # seed spread (protocol 6.3); evaluate.py treats m5_lora_* as controls, not methods
      [ -e $RES/qwen05/lora_s$s/direct_test.pt ] && \
        step "qwen05_m5_s$s" cpu python boost/methods/m5_lora.py --model qwen05 --tag "lora_s$s" --method "m5_lora_s$s"
    done
  fi
fi

# ---------------------------------------------------------------- 8. evaluation (CPU; opens gold_test.json once)
if [ "${EVAL:-0}" = 1 ]; then
  need_gate EVAL
  if [ "${I_AM_SCORING_TEST_ONCE:-0}" != 1 ] || [ ! -s "$RES/PROTOCOL_FROZEN.json" ]; then
    echo "[$(date '+%F %T')] STOP  EVAL needs I_AM_SCORING_TEST_ONCE=1 and $RES/PROTOCOL_FROZEN.json (user sign-off)"; exit 1
  fi
  if grep -qsE '"event": "(gold_opened|test_scored)"' $RES/eval_log.jsonl $ROOT/.boost_eval_log_mirror.jsonl; then
    echo "[$(date '+%F %T')] TEST gold was already opened (see $RES/eval_log.jsonl). evaluate.py refuses a re-run;"
    echo "  re-score only for a bug verified on TRAIN/synthetic data: python boost/evaluate.py --final_test --rerun_reason '...'"
  else
    step evaluate cpu python boost/evaluate.py --final_test --models $MODELS
  fi
  step report   cpu python boost/report.py
fi
echo "[$(date '+%F %T')] ALL DONE"
