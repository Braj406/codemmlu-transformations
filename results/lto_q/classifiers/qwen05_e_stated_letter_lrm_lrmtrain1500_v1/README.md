# qwen05_e_stated_letter_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 15:12:20 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen05 (Qwen2.5-Coder-0.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `stated_letter` - hidden state at the CoT token holding the stated answer letter (last answer-pattern match whose letter == row 'stated'; last CoT token if none), lq_capture.py
- layers: hidden_states[1..24] (all 24); input [24, 896] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 896 -> 128, sinusoidal positions over the 24 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen05/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen05_pool_e (position 'stated_letter'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.2967 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `aaf0a5046d4aa59a...`, labels-used sha256 `cc5b16df77daf332...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.7317 (vs labels used 0.7317), pooled AUC 0.7429, selection 47.67% vs MV 32.55%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen05_e_stated_letter_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 24, 896]
```

## Files (sha256)

- `config.json` `a74af831c6a186a876fee3a73f548959b56de35c8d73482d581b99812e705998`
- `model_seed0.pt` `ac34257088fe5a5a0be36080d5d1d3173a212a15d6d1caca3d77d4c7a811880e`
- `model_seed1.pt` `108e976c05de81be57b7d7811a887f621f0e0cc223f42e624ad482b9c07c564d`
- `model_seed2.pt` `4f40c9bab77c51f45246fa646b14540e1f5712cb075b7cb02c8590244cd3f1de`
- `model_seed3.pt` `2db2317c7f781303ceb8bfb584930ffd7e78e904bdf2458ec3a144c66b4b0aaf`
- `model_seed4.pt` `8c93f18e2a7958ed02e341b59eaf6e6df8da67ddc73985058cfca7ee5ed75d0a`
- `standardiser.npz` `f1d7ad229f39d6981e75055a8a66413035ec7f201ea3ce3b8a2d957ed0215c13`
- `train_scores.npz` `8f7c0e0b79ba485032dc9b1fabecef36b26c72ea9af7ab4a62cb5d22fe3945b3`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen05.json`; lq_dev_eval.py verifies them before scoring.
