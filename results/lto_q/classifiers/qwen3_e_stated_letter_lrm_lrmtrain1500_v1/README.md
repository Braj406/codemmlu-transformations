# qwen3_e_stated_letter_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 20:51:03 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen3 (Qwen2.5-Coder-3B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `stated_letter` - hidden state at the CoT token holding the stated answer letter (last answer-pattern match whose letter == row 'stated'; last CoT token if none), lq_capture.py
- layers: hidden_states[1..36] (all 36); input [36, 2048] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 2048 -> 128, sinusoidal positions over the 36 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen3/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen3_pool_e (position 'stated_letter'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5932 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `f8f14226b54b0f1c...`, labels-used sha256 `3f4b0f3c26a8912a...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.9235 (vs labels used 0.9235), pooled AUC 0.9716, selection 77.67% vs MV 62.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen3_e_stated_letter_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 36, 2048]
```

## Files (sha256)

- `config.json` `1c47a6120624f4382e12f3c126d3e4d412f5e9584607e049d214445278b86f80`
- `model_seed0.pt` `683eceb4224a5c795b5a086b578ac975c203643f7e5bda13443a9c9369667017`
- `model_seed1.pt` `93c5e940005e500def61501e101486ae27b4de42e15e06c15c28beb406aea379`
- `model_seed2.pt` `b83697e20c0c1e2739127828bf3e9d2ba426f8c256699e1351b664ecd24dc4ea`
- `model_seed3.pt` `3f7326c6a37cba1888e11b3a6f45e7acf05496ea754b07049ca879aa60240d97`
- `model_seed4.pt` `5d750cad96cda38da65ef6444a6a241b876d36b11f15c6d46f744e8003349674`
- `standardiser.npz` `6e579f00169463cd817d49b2e5951b68bf770f29066945a0b910c04adc4d8427`
- `train_scores.npz` `39096a5495a72cc783a298d99b475dd3124e66372ecd9e5bbb802ff2f6f04598`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen3.json`; lq_dev_eval.py verifies them before scoring.
