#!/bin/bash
# P2 DEV tests (results/lto_q/LTO_PREREG_P2.json): the P1 recipe on qwen05, then qwen3. Strict per-model order:
#   (a) lrm_train generation (GPU)  (b) TRAIN capture (GPU)  (c) train + save + freeze classifiers (CPU)
#   (d) DEV generation (GPU)        (e) DEV capture (GPU)    (f) one-shot DEV evaluation (CPU)
# then the across-model summary (lq_cross_model.py). If qwen05 fails at any stage the queue STOPS (qwen3 is not tried).
# Resumable: generation / capture skip finished shards; the trainer only re-verifies once frozen; a DEV report that
# already exists is never re-scored. Never touches TEST (no --part test anywhere; gold_test.json guarded in every script).
# Exit codes: 9 setup; qwen05 11..16 = stage a..f; qwen3 21..26 = stage a..f; 31 summary; 0 done.
set -u
REPO=/home/diversity_project/codemmlu; cd "$REPO" || exit 1
mkdir -p results/lto_q/logs
LOG=results/lto_q/logs/queue_p2.out; exec >> "$LOG" 2>&1
fail() { echo "== $(date '+%F %T') FAILED: $2"; echo "== P2_EXIT=$1"; exit "$1"; }
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu \
  || fail 9 "conda activate"
[ "${CONDA_DEFAULT_ENV:-}" = codemmlu ] || fail 9 "wrong env ${CONDA_DEFAULT_ENV:-none}"
export HF_DATASETS_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "== $(date '+%F %T') START P2 (qwen05 then qwen3)"
test -f results/lto_q/LTO_PREREG_P2.json || fail 9 "no results/lto_q/LTO_PREREG_P2.json"
sha256sum results/lto_q/LTO_PREREG_P2.json results/lto_q/LTO_PREREG_P1.json results/lto_q/plan.json \
  lto_q/lq_models.py lto_q/lq_train_classifiers.py lto_q/lq_dev_eval.py lto_q/lq_generate.py lto_q/lq_capture.py \
  lto_q/lq_scale_analysis.py lto_q/lq_common.py lto_q/lq_cross_model.py lto/lto_analyze.py lto_q/queue_p2.sh \
  || fail 9 "sha256sum"
python -c "import torch; print('torch', torch.__version__); assert torch.__version__.startswith('2.5.1')" || fail 9 "torch"
CUDA_VISIBLE_DEVICES="" python lto_q/lq_train_classifiers.py --verify_only || fail 9 "P1 frozen classifiers do not verify"

for M in qwen05 qwen3; do
  if [ "$M" = qwen05 ]; then B=10; else B=20; fi
  GEN=results/lto_q/gen/$M
  DEVD=results/lto_q/dev_test_$M
  FZ=results/lto_q/classifiers/FROZEN_DEV_P2_$M.json

  if [ -f "$FZ" ]; then   # resume: frozen => TRAIN data complete; re-running (a)/(b) would rewrite their meta.json
    echo "== $(date '+%F %T') [$M] (a)+(b) skipped: $FZ exists (training data already frozen)"
  else
  echo "== $(date '+%F %T') [$M] (a) lrm_train generation (1500 q x 4)"
  python lto_q/lq_generate.py --model $M --part pool --pool_set lrm_train --k 4 --max_new 768 --prompt_variant e \
    --min_free_gb 30 || fail $((B+1)) "$M lrm_train generation"

  echo "== $(date '+%F %T') [$M] (b) TRAIN capture"
  python lto_q/lq_capture.py --model $M --prereg P2 --run_dir $GEN/pool_e_m768_k4 \
    --out results/lto_q/capture_test/${M}_pool_e || fail $((B+2)) "$M TRAIN capture"
  fi

  echo "== $(date '+%F %T') [$M] (c) train + save + freeze classifiers (CPU)"
  CUDA_VISIBLE_DEVICES="" python lto_q/lq_train_classifiers.py --model $M --prereg P2 || fail $((B+3)) "$M train/freeze"
  test -f "$FZ" || fail $((B+3)) "no $FZ"
  CUDA_VISIBLE_DEVICES="" python lto_q/lq_train_classifiers.py --model $M --prereg P2 --verify_only \
    || fail $((B+3)) "$M frozen verify"
  sha256sum "$FZ"
  # the training files recorded in the primary's manifest are still byte-identical (labels stay true)
  python - "$M" <<'PY' || fail $((B+3)) "$M training data changed since the freeze"
import json, sys, hashlib, os
m = sys.argv[1]; R = "/home/diversity_project/codemmlu"
man = json.load(open(f"{R}/results/lto_q/classifiers/{m}_e_readout_lrm_lrmtrain1500_v1/manifest.json"))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
ref = man["training_data"]["input_files_sha256"]
bad = [k for k, v in ref.items() if not os.path.exists(os.path.join(R, k)) or sha(os.path.join(R, k)) != v]
print(f"[{m}] training data files vs manifest: {len(ref)} checked, {len(bad)} changed {bad[:5]}")
sys.exit(1 if bad else 0)
PY

  test -f results/lto_q/LTO_PREREG_P2.json || fail $((B+4)) "LTO_PREREG_P2.json vanished before DEV"
  if [ -f $DEVD/report.json ]; then   # resume: already scored once; leave the scored DEV data untouched
    echo "== $(date '+%F %T') [$M] (d)+(e) skipped: $DEVD/report.json exists"
  else
  echo "== $(date '+%F %T') [$M] (d) DEV generation (953 q x 4)"
  python lto_q/lq_generate.py --model $M --part dev --k 4 --max_new 768 --prompt_variant e --min_free_gb 30 \
    || fail $((B+4)) "$M DEV generation"

  echo "== $(date '+%F %T') [$M] (e) DEV capture"
  python lto_q/lq_capture.py --model $M --prereg P2 --run_dir $GEN/dev_e_m768_k4 --out $DEVD/capture_${M}_dev_e \
    || fail $((B+5)) "$M DEV capture"
  fi

  echo "== $(date '+%F %T') [$M] (f) DEV evaluation (one shot)"
  if [ -f $DEVD/report.json ]; then
    echo "$DEVD/report.json exists: already scored once, not re-scored"
  else
    CUDA_VISIBLE_DEVICES="" python lto_q/lq_dev_eval.py --model $M --prereg P2 || fail $((B+6)) "$M DEV evaluation"
  fi
  python -c "import json, sys; r = json.load(open('$DEVD/report.json')); print('[$M] VERDICT', r['verdict'], '-', r['verdict_reason']); sys.exit(r['verdict'] == 'STOPPED' or not r['official'])" \
    || fail $((B+6)) "$M report unreadable / STOPPED / not official"
done

echo "== $(date '+%F %T') across-model summary"
python lto_q/lq_cross_model.py || fail 31 "lq_cross_model"
echo "== $(date '+%F %T') done"
echo "== P2_EXIT=0"
