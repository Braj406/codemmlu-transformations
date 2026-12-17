# LTO on CodeMMLU: frozen latent classifiers, DEV tests (Qwen2.5-Coder 0.5B and 1.5B; 3B running)

The LLM is frozen and never fine-tuned. For each question it samples 4 chain-of-thought answers (prompt variant e). A latent reward model (LRM), a small transformer over the per-layer hidden states, scores each answer, and the top-scored answer is selected.

**Change from the paper:** latents are read at the answer-readout token (the `(` just before the answer letter), not averaged over the CoT. The paper's mean-over-CoT latent ("full_mean") is trained and reported alongside as a comparison.

## Results

| Stage | Data | Verdict | Within-question AUC | Selection minus majority vote |
|---|---|---|---|---|
| Scale test | TRAIN CV, full_mean latent | NO_GO | 0.536 | |
| Capture comparison | TRAIN CV, 5 read positions | WEAK | 0.601 | +1.3 [-0.6, +3.0] pts |
| **DEV test** | frozen readout classifier, 953 unseen DEV questions | **GO** | **0.642** | **+4.2 [+1.8, +6.8] pts** |

- **DEV accuracy:** classifier pick 53.5%, majority vote 49.3%, direct answer (B0) 49.8%, oracle 76.0%.
- **Negative control:** labels shuffled within question gives within-question AUC 0.595 and +0.5 pts over majority vote. It keeps the between-question difficulty information, so it should be read as a between-question-only reference, not as a 0.5 null.
- **Original LTO latent (full_mean):** within-question AUC 0.517, -1.3 pts vs majority vote.
- **TEST:** still sealed and not used.

## Results across models (DEV, 953 unseen questions, frozen readout classifier)

| Model | Prereg | Verdict | Within-question AUC | Selection minus majority vote | Classifier pick | Majority vote | Direct (B0) | Oracle |
|---|---|---|---|---|---|---|---|---|
| 0.5B (qwen05) | P2 | **GO** | 0.569 [0.541, 0.597] | +3.8 [+1.0, +6.7] pts | 34.9% | 31.1% | 29.9% | 72.6% |
| 1.5B (qwen15) | P1 | **GO** | 0.642 [0.611, 0.675] | +4.2 [+1.8, +6.8] pts | 53.5% | 49.3% | 49.8% | 76.0% |
| 3B (qwen3) | P2 | running | | | | | | |

- **0.5B, original LTO latent (full_mean):** within-question AUC 0.517, -1.0 pts vs majority vote.
- **0.5B, primary vs shuffled-label reference:** +2.9 [+0.0, +5.9] pts.
- **P2 files:**
  - Pre-registration: `results/lto_q/LTO_PREREG_P2.json`, written before any 0.5B/3B data existed.
  - 0.5B classifiers: `results/lto_q/classifiers/qwen05_*`, with hashes in `FROZEN_DEV_P2_qwen05.json`.
  - 0.5B report: `results/lto_q/dev_test_qwen05/report.md`.
- **Code:** the scripts take `--model` / `--prereg` and default to the P1 (qwen15) behaviour.
  - `lto_q/archive_p1/` holds the exact scripts that produced P1.
  - `queue_p2.sh` runs 0.5B then 3B.
  - `lq_cross_model.py` builds the cross-model summary.

## Where things are

- **Pre-registration:** `results/lto_q/LTO_PREREG_P1.json`, written before any DEV data existed.
- **Frozen classifiers (weights):** `results/lto_q/classifiers/<name>/`
  - Each folder has `model_seed{0-4}.pt`, `standardiser.npz`, `config.json`, `manifest.json` and `README.md`.
  - `FROZEN_DEV_P1.json` holds the sha256 of every file.
- **Reports:** `results/lto_q/dev_test/report.md`, `capture_test/report.md` (figures in `capture_test/figs/`) and `scale_test/report.md`.
- **Generations:** `results/lto_q/gen/qwen15/*/shard_*.jsonl` hold the CoT texts and per-sample fields. The latents (`.lat.npy`) and position captures (`.npz`, several GB) stay local.
- **Code and order of steps:**

| Step | Script |
|---|---|
| Generate | `lq_generate.py` |
| Capture hidden states | `lq_capture.py` |
| Train, save and freeze | `lq_train_classifiers.py` |
| Score DEV once | `lq_dev_eval.py` |
| Full DEV run | `queue_dev.sh` |
| TRAIN-CV analysis | `lq_scale_analysis.py` |
