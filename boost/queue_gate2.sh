#!/usr/bin/env bash
# boost/queue_gate2.sh -- gate 2 (TRAIN only, user-approved 2026-12-15): M4 kNN 1-shot + control knnrand and M5
# LoRA-aug on the common held-out set E = lora_dev (TRAIN_X fold 0), then boost/gate2_compare.py (CPU).
# Nothing here reads TEST features, TEST labels or gold_test.json; evaluate.py --final_test is never called.
#
# Launch (detached):  tmux new -d -s gate2 'bash boost/queue_gate2.sh'
# Progress:           tail -f results/boost/logs/queue_gate2.out      (step logs: results/boost/logs/gate2_*.out)
#
# Order: demos (CPU) -> for m in qwen05 qwen15 qwen3: knn E, knnrand E, LoRA aug train + score E, interim compare
# -> final compare -> GATE2_EXIT=0|1 appended to results/boost/logs/queue_gate2.out.
# GPU steps are strictly sequential. Resumable: a step whose final output exists is skipped; extract.py resumes
# from its shards; a LoRA run that did not finish is moved aside (renamed, never deleted) and restarted.
# Stops at the first failure. Disk guard: every step needs >= MIN_FREE_GB (default 30) GB free.
set -uo pipefail
ROOT=/home/diversity_project/codemmlu
cd "$ROOT" || exit 1
# shellcheck disable=SC1091
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
export HF_DATASETS_OFFLINE=1
RES=results/boost
G2=${G2:-$RES/gate2}
LOGD=${LOGD:-$RES/logs}
# SMOKE=1 (code test only; use with G2=/LOGD= pointing to a scratch dir and MODELS=qwen05): 4 E items per subset,
# LoRA on the first 48 items of lora_train_E.json, 1000 bootstrap resamples.
SMOKE=${SMOKE:-0}
EX_ARGS=(); PN=dev; LORA_ARGS=(); CMP_ARGS=(--root "$G2")
if [ "$SMOKE" = 1 ]; then
  EX_ARGS=(--n_per_subset 4); PN=dev_nps4; CMP_ARGS=(--root "$G2" --part_name "$PN" --allow_partial --boot 1000)
fi
QLOG=$LOGD/queue_gate2.out
MODELS=${MODELS:-"qwen05 qwen15 qwen3"}
MIN_FREE_GB=${MIN_FREE_GB:-30}
mkdir -p "$G2" "$LOGD"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$QLOG"; }
fail(){ log "FAIL $1 (see $LOGD/gate2_$1.out)"; echo "GATE2_EXIT=1" >> "$QLOG"; exit 1; }
step(){   # step <name> <cmd...>
  local name=$1; shift
  local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    log "STOP $name: only ${free} GB free (< ${MIN_FREE_GB} GB)"; echo "GATE2_EXIT=1" >> "$QLOG"; exit 1
  fi
  log "START $name: $*"
  local t0=$SECONDS
  if "$@" > "$LOGD/gate2_$name.out" 2>&1; then log "DONE  $name ($(( (SECONDS - t0) / 60 )) min)"; else fail "$name"; fi
}
have(){ local f; for f in "$@"; do [ -e "$f" ] || return 1; done; return 0; }
skip(){ log "SKIP  $1 (output exists)"; }

log "queue_gate2 started (models: $MODELS); GPU: $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader 2>/dev/null)"
python -c "import torch; assert torch.__version__.startswith('2.5.1'), torch.__version__" || { log "torch is not 2.5.1"; echo "GATE2_EXIT=1" >> "$QLOG"; exit 1; }

# 1) demo files + LoRA training list for E (CPU, ~30 s)
if have "$G2/knn_demos_E.json" "$G2/knn_rand_demos_E.json" "$G2/lora_train_E.json"; then skip knn_build
else step knn_build env CUDA_VISIBLE_DEVICES="" python boost/knn_build.py --part E --outdir "$G2"; fi

done_models=""
for m in $MODELS; do
  if [ "$SMOKE" = 1 ]; then
    python - "$G2" "$ROOT/$RES/split_v1.json" <<'PY' || exit 1
import json, sys
g2, sp = sys.argv[1], sys.argv[2]
it = json.load(open(sp))["items"]
json.dump(json.load(open(f"{g2}/lora_train_E.json"))[:48], open(f"{g2}/smoke_tr.json", "w"))
cnt, dv = {}, []
for u, d in it.items():
    if d["lora_dev"] and cnt.get(d["subset"], 0) < 4:
        dv.append(u); cnt[d["subset"]] = cnt.get(d["subset"], 0) + 1
json.dump(dv, open(f"{g2}/smoke_dev.json", "w"))
PY
    LORA_ARGS=(--train_uids "$G2/smoke_tr.json" --dev_uids "$G2/smoke_dev.json")
  else
    LORA_ARGS=(--train_uids "$G2/lora_train_E.json")
  fi
  # 2) M4 kNN 1-shot on E, 3) control: random same-subset demo on E
  for v in knn knnrand; do
    f=knn_demos_E.json; [ "$v" = knnrand ] && f=knn_rand_demos_E.json
    if have "$G2/$m/base/${v}_${PN}.pt"; then skip "${v}_$m"
    else step "${v}_$m" python boost/extract.py --model "$m" --view "$v" --part dev "${EX_ARGS[@]}" \
           --demos "$G2/$f" --out "$G2" --tag base; fi
  done
  # 4) M5 LoRA aug: train on lora_train_E (folds 1-4), fixed final checkpoint, letter log-probs on E
  L=$G2/$m/lora_aug_s0
  if have "$L/dev_acc.json" "$L/dev_logp_ckpt_100.npz"; then skip "lora_$m"
  else
    if [ -e "$L" ]; then mv "$L" "${L}_incomplete_$(date +%Y%m%d_%H%M%S)"; log "moved unfinished $L aside"; fi
    step "lora_$m" python boost/lora_train.py --model "$m" --variant aug --seed 0 "${LORA_ARGS[@]}" \
      --out "$L" --eval_init --fixed_ckpt ckpt_100
  fi
  done_models="$done_models $m"
  # interim comparison (CPU, < 1 min) so partial results arrive early
  # shellcheck disable=SC2086
  step "compare_after_$m" env CUDA_VISIBLE_DEVICES="" python boost/gate2_compare.py --models $done_models "${CMP_ARGS[@]}"
done

# shellcheck disable=SC2086
step compare_final env CUDA_VISIBLE_DEVICES="" python boost/gate2_compare.py --models $MODELS "${CMP_ARGS[@]}"
log "DONE gate 2 -> $G2/gate2.md"
echo "GATE2_EXIT=0" >> "$QLOG"
