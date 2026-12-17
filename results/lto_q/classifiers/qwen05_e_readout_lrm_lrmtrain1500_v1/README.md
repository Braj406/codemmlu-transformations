# qwen05_e_readout_lrm_lrmtrain1500_v1

**Role:** primary  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 15:12:20 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen05 (Qwen2.5-Coder-0.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..24] (all 24); input [24, 896] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 896 -> 128, sinusoidal positions over the 24 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen05/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen05_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.2967 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `a7f4086b3b846c12...`, labels-used sha256 `cc5b16df77daf332...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.6836 (vs labels used 0.6836), pooled AUC 0.7124, selection 43.87% vs MV 32.55%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen05_e_readout_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 24, 896]
```

## Files (sha256)

- `config.json` `4911e6fa719543e06a47498b559fffd2062d008ac92531db5955d0591e52f550`
- `model_seed0.pt` `b299d5d4c9acbccd5e45d41b48b8482c682f2218d1ec4fe0e712e96076d49e56`
- `model_seed1.pt` `02d13ac14c286f43355a8966a7bd98c283532f86bdd5079507af4920a80406a5`
- `model_seed2.pt` `11b2c552e30245f3259e2f20fed3dcf9aac6940e29a609e60684a57350be6767`
- `model_seed3.pt` `014cad2d4ac38c5534e00774d12f4e3ce8a39ffd86c81f8c7025b8b4746a7b19`
- `model_seed4.pt` `13d3cb22fe601321d6a46a1e854d92257ee914ab1e2c6ba851960ecd78b8716f`
- `standardiser.npz` `01fdb71960265f7769573beaf096a7307a8c74d8cad6e5d0c78e7f90dd3945c3`
- `train_scores.npz` `b25e49a1e64d26513ebf99ec175b8780ca2dd474ca40a3c4b7eb5ea9d47ab3ad`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen05.json`; lq_dev_eval.py verifies them before scoring.
