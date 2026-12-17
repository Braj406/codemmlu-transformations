# LTO on CodeMMLU: Qwen2.5-Coder-1.5B (P1)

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
