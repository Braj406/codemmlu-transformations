# qwen05_e_full_mean_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 15:12:20 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen05 (Qwen2.5-Coder-0.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `full_mean` - mean over all CoT tokens (the original LTO latent; reproduces the saved generation latents), lq_capture.py
- layers: hidden_states[1..24] (all 24); input [24, 896] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 896 -> 128, sinusoidal positions over the 24 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen05/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen05_pool_e (position 'full_mean'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.2967 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `4d931adec3970ee3...`, labels-used sha256 `cc5b16df77daf332...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.9595 (vs labels used 0.9595), pooled AUC 0.9538, selection 68.40% vs MV 32.55%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen05_e_full_mean_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 24, 896]
```

## Files (sha256)

- `config.json` `fdc051dca0d120b352ce4c7de4c4c9e3691bb8296bdde864cc12c003df62f71c`
- `model_seed0.pt` `1a25c55948419cfb8401342d4662574a7e1e541c306f6abcd81264ab6e23cab0`
- `model_seed1.pt` `07e463de025983358ea472483c2d36a6e202e77ba2a452ed23916417f40e17e8`
- `model_seed2.pt` `3e2c0c7ff3687bed34c4859985e93209a8faccd9aa8885f345d939235c16efd6`
- `model_seed3.pt` `71a96fd4a1e8e96500ec8bdab1f645a7cf9803907d5f3ec01e2d2cb892e51b31`
- `model_seed4.pt` `a9693a8c766855ee52560daf77d3c1a9ffbd9ac629852e719a7e847920399c71`
- `standardiser.npz` `9d49d1a3854771b477d23a5f16f247817d5045c4d7ecc230e04961bd85aab1cd`
- `train_scores.npz` `90b5255f107a9ff473853d756d390146150f7f3c4a2bd22b3fdd77c57f5abf39`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen05.json`; lq_dev_eval.py verifies them before scoring.
