# Protocol frozen — 2026-12-15

Approved by the project lead in the Claude Code session after gate 1 and gate 2. TEST gold has never been opened.
The machine-readable record (with sha256 of every script, the split and the protocol) is
`results/boost/PROTOCOL_FROZEN.json`.

- Primary method: **M5 LoRA readout-SFT with option-permutation augmentation** (pre-registered config, unchanged
  after gate 2). M3 stays primary as pre-registered; gate 1 predicts it fails the B12 bar.
- Success (protocol 09, section 6.2), on each of Qwen2.5-Coder 0.5B / 1.5B / 3B: Δ vs B0 ≥ 4.0 with CI > 0
  (Holm), CI > 0 vs CB*, the balanced-letter check, and **CI lower bound of Δ vs B12 > 0** (D-B12).
- "AI-venue strength": Δ vs B0 ≥ 5.0 and CI lower bound ≥ 2.0 on all three models.
- Controls: no-augmentation LoRA, plain LM-loss LoRA, LoRA without execution_prediction (0.5B),
  seeds 1-2 (0.5B).
- The full run trains on `lora_train` minus TEST near-duplicates (≈3,650 items), the same data budget as gate 2;
  the checkpoint (50% vs 100% of the epoch) is chosen on lora_dev by the pre-registered rule.
- Step 2 is run by `boost/queue_full.sh` (LoRA + controls + CPU preds). VIEWS (TESTSUB baselines, rotation, kNN on
  TEST), M3 and M4 are not run yet. TEST scoring (EVAL, `I_AM_SCORING_TEST_ONCE=1`) needs a separate sign-off.
