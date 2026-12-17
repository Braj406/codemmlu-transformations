# qwen05_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1

**Role:** negative_control  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 15:12:20 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen05 (Qwen2.5-Coder-0.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..24] (all 24); input [24, 896] per sample
- labels: NEGATIVE CONTROL: true correctness labels shuffled WITHIN each question (shuffle seed 0): y_ctrl = y[argsort(pi)], pi = concat_i(i*4 + default_rng(10000+0).permutation(4)) (same (latent, label) pairs as capture_test control_shuffle0); fraction of labels changed 0.3010
- model: lq_scale_analysis.make_lrm: linear 896 -> 128, sinusoidal positions over the 24 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen05/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen05_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.2967 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `a7f4086b3b846c12...`, labels-used sha256 `f91347be2b44b6e5...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.5161 (vs labels used 0.6495), pooled AUC 0.6005, selection 31.07% vs MV 32.55%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen05_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 24, 896]
```

## Files (sha256)

- `config.json` `5a2147a3395216280d13c3e50373c6a871da5aafb2e144b68bf55438cc9c7064`
- `model_seed0.pt` `7c62fba5dd4903d1b248967c489289b460e9f1594c2bd0b96f53352fce4e9545`
- `model_seed1.pt` `4e54c8b874d9aa86cf387e9e7cdbeea3fe72600693c90fdc7c8a3e3b6461c5f0`
- `model_seed2.pt` `c96755567ebcadc561a2fdba2ddab7c680909a899fb436108563f8b40c2045d3`
- `model_seed3.pt` `b02a390259f50fbab7db2c97eab97e1af1c894f2c06c0585474ae97876aa0fb1`
- `model_seed4.pt` `f03e7ed192d3fdaabe60edaf8e7e84eefe46c7f827397d3efb068107ac3e8700`
- `standardiser.npz` `01fdb71960265f7769573beaf096a7307a8c74d8cad6e5d0c78e7f90dd3945c3`
- `train_scores.npz` `1e1bb2dd132bca06371ca2b96191bdc220c444b34c2bc5e55aaeb4f0269d7912`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen05.json`; lq_dev_eval.py verifies them before scoring.
