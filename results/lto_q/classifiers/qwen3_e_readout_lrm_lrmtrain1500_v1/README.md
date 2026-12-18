# qwen3_e_readout_lrm_lrmtrain1500_v1

**Role:** primary  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 20:51:03 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen3 (Qwen2.5-Coder-3B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..36] (all 36); input [36, 2048] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 2048 -> 128, sinusoidal positions over the 36 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen3/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen3_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5932 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `eacc62e8c0ea448c...`, labels-used sha256 `3f4b0f3c26a8912a...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.9215 (vs labels used 0.9215), pooled AUC 0.9806, selection 76.80% vs MV 62.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen3_e_readout_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 36, 2048]
```

## Files (sha256)

- `config.json` `8c5d516686aefd7721675e9d7ce099ca5e81a03d79374d0877226726ec5b2c12`
- `model_seed0.pt` `5f4072ce6cb18e9ee454a44fa9ce89c3cf72f950bc01d2fbcc850923041d0efa`
- `model_seed1.pt` `c281712160ad320b2446ff59b09bbd607414ebfa4d2764a8c99a99533611d86b`
- `model_seed2.pt` `a2538b70e3d54bf717be0f6709904247aae0f611bcb655a350ab60fedaff7ea7`
- `model_seed3.pt` `043170633fc163e812f601e40f24d7c1b2000a2ce7e0925f912dc21092913b4a`
- `model_seed4.pt` `ae818c7540385e0adee74eb61292086246139e6ec24d09c0f5a1c35ff86ef1cf`
- `standardiser.npz` `b1670a01013035cd083db4ab6b44200da9dbefab2c581caa49d0099131a7b941`
- `train_scores.npz` `cebdbf22fd7f5af58a42b6307687fea907a59d40ec3554e94786e7393a56210b`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen3.json`; lq_dev_eval.py verifies them before scoring.
