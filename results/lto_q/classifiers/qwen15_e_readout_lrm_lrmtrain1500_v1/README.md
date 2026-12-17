# qwen15_e_readout_lrm_lrmtrain1500_v1

**Role:** primary  
**Pre-registration:** `results/lto_q/LTO_PREREG_P1.json` (sha256 `d27182131e0f9f3b...`)  
**Created:** 2026-12-17 09:31:54 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen15 (Qwen2.5-Coder-1.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..28] (all 28); input [28, 1536] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen15/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen15_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5160 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `005e14f816e55316...`, labels-used sha256 `7186654c22e05008...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.8726 (vs labels used 0.8726), pooled AUC 0.9334, selection 70.07% vs MV 54.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen15_e_readout_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 28, 1536]
```

## Files (sha256)

- `config.json` `691e31cbded7ea9f2e6e2cc4e157c5b4dbd38071d3529f4388c1d740d1d96625`
- `model_seed0.pt` `886109cbca449f3d5ccfaf01da04f48e0b58e12a9636f7381d46ca3707612985`
- `model_seed1.pt` `d9d09c3b06c75b418a52291a530b426c13cb151d0400f47956f54cfee1a83b59`
- `model_seed2.pt` `f6ac14cbb43126f3290518e43fec2bab99199d9ae139cd89ecb8a69d1228e07c`
- `model_seed3.pt` `304494a078f34558eb079c338503f2a7f03c2a58de7a6ad20b019e82efd2ef34`
- `model_seed4.pt` `9ecc22becd81d8193e8bfa072a3c82e8f36ac6bfa5996d28918a3d3c7495adb9`
- `standardiser.npz` `bb3d6aa69e38c4caa7a22b9b83124605d3678a80f1edf1ffc16dd38da82f8a8f`
- `train_scores.npz` `5831f15913f36624d618aa995f1f9c834adf920d5289f38242cd2d9da7a1985a`

Integrity: every file is also listed in `../FROZEN_DEV_P1.json`; lq_dev_eval.py verifies them before scoring.
