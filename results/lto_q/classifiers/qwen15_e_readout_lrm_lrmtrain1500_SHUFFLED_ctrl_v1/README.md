# qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1

**Role:** negative_control  
**Pre-registration:** `results/lto_q/LTO_PREREG_P1.json` (sha256 `d27182131e0f9f3b...`)  
**Created:** 2026-12-17 09:31:54 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen15 (Qwen2.5-Coder-1.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..28] (all 28); input [28, 1536] per sample
- labels: NEGATIVE CONTROL: true correctness labels shuffled WITHIN each question (shuffle seed 0): y_ctrl = y[argsort(pi)], pi = concat_i(i*4 + default_rng(10000+0).permutation(4)) (same (latent, label) pairs as capture_test control_shuffle0); fraction of labels changed 0.2030
- model: lq_scale_analysis.make_lrm: linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen15/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen15_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5160 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `005e14f816e55316...`, labels-used sha256 `a57cdac68c0cdf35...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.5601 (vs labels used 0.7584), pooled AUC 0.8378, selection 53.67% vs MV 54.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 28, 1536]
```

## Files (sha256)

- `config.json` `6d939bae992793d3b46cc642604b03553794300953b6200bdd6329c91701dbf4`
- `model_seed0.pt` `807049073c7574b42306757b50e35060727664c80d2c865df4447191436de6da`
- `model_seed1.pt` `ebbe8910ecbb0a7b0185ab99ff7bd598aaf45eea79ca2fbf5613661a2cf440c4`
- `model_seed2.pt` `f1de2dc777ca6b685980083a880f7a2543c86464df577fa84818018a93832b9a`
- `model_seed3.pt` `306301285d8c522804f763326f0d71bfc043d3d64fd970f13ac6f0ce19a36014`
- `model_seed4.pt` `1b1774c13cbd7e14eba538fe14e2e02be4199eee7a520c17924d66a04bdc59bf`
- `standardiser.npz` `bb3d6aa69e38c4caa7a22b9b83124605d3678a80f1edf1ffc16dd38da82f8a8f`
- `train_scores.npz` `6e7259d0fcbb251f720edfd98da9bda749e228d6ae231a1545056e4ede68fd96`

Integrity: every file is also listed in `../FROZEN_DEV_P1.json`; lq_dev_eval.py verifies them before scoring.
