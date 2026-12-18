# qwen3_e_full_mean_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 20:51:03 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen3 (Qwen2.5-Coder-3B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `full_mean` - mean over all CoT tokens (the original LTO latent; reproduces the saved generation latents), lq_capture.py
- layers: hidden_states[1..36] (all 36); input [36, 2048] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 2048 -> 128, sinusoidal positions over the 36 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen3/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen3_pool_e (position 'full_mean'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5932 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `586dde5db6108e44...`, labels-used sha256 `3f4b0f3c26a8912a...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.9900 (vs labels used 0.9900), pooled AUC 0.9971, selection 80.87% vs MV 62.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen3_e_full_mean_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 36, 2048]
```

## Files (sha256)

- `config.json` `5f0cdda78ee41d8d1cafd5ce70be66930d527d1cf51051c4724354d11d8b902e`
- `model_seed0.pt` `e81bb0bbd644f8342a66d4812c5c9f86a6530f3edc665598fd224da2df266611`
- `model_seed1.pt` `961f78673af575c2964bdaf41570d21f6e987554beef69d6729c9eabe95e497d`
- `model_seed2.pt` `a8b7f45f06752f3afc1a18d6621aab5a79cccc67985621c984252a8e5b8abf86`
- `model_seed3.pt` `fb617e7907d792dd7c21da6b871e821a41a0184e3721eb70ee9b2e307d6d572c`
- `model_seed4.pt` `9e662ab9b26f64ce67d83b1e8876a2e28e799ef9b4c749ed0e6eef76abb15b99`
- `standardiser.npz` `b44a8404ee00c8158019c45fb5fe2d6fccaadcf84da2097e53ea12ae178ccaf3`
- `train_scores.npz` `4ce79c941c3c0c67f39b0e78fab843002a826018c23b6b81a8e94426b854d377`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen3.json`; lq_dev_eval.py verifies them before scoring.
