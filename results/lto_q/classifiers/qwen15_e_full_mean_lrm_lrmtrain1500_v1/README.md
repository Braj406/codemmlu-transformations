# qwen15_e_full_mean_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P1.json` (sha256 `d27182131e0f9f3b...`)  
**Created:** 2026-12-17 09:31:54 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen15 (Qwen2.5-Coder-1.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `full_mean` - mean over all CoT tokens (the original LTO latent; reproduces the saved generation latents), lq_capture.py
- layers: hidden_states[1..28] (all 28); input [28, 1536] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen15/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen15_pool_e (position 'full_mean'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5160 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `c399cebbd27086c6...`, labels-used sha256 `7186654c22e05008...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.9819 (vs labels used 0.9819), pooled AUC 0.9914, selection 77.07% vs MV 54.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen15_e_full_mean_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 28, 1536]
```

## Files (sha256)

- `config.json` `773d51130e1f03a5df47b0dba0efbd420a445b66f83fbb85571f3669ba250810`
- `model_seed0.pt` `e5a76af698087994942db5a07d2883d608e8c572fb084aaed7967aa8b1c91eb7`
- `model_seed1.pt` `cd58aa764625099afdf0dd031ad20d1b570c3401b5d0b3411bee1e1876bee273`
- `model_seed2.pt` `250d04e948577c47fa023937b46b3abeaebb96ac2c52bdf15b973a3e84148449`
- `model_seed3.pt` `119cdbc71323b34565f57232b7746463b02933929049695765830615769097c8`
- `model_seed4.pt` `57c52a3b9db49fb9f7ac60cf69c2034a21946562edb839ea0a29e5a960c3a21e`
- `standardiser.npz` `76871380ce6ce17d92944abe3945b4a8153e1755b1d3db2b1e143119394a2218`
- `train_scores.npz` `8966e90cb91328f3b9e6ca6c4c965b9649803fec14e07e15701889a49778976f`

Integrity: every file is also listed in `../FROZEN_DEV_P1.json`; lq_dev_eval.py verifies them before scoring.
