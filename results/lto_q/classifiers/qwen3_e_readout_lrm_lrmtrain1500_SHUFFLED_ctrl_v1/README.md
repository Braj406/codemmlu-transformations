# qwen3_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1

**Role:** negative_control  
**Pre-registration:** `results/lto_q/LTO_PREREG_P2.json` (sha256 `adcb000d3ef06ebd...`)  
**Created:** 2026-12-17 20:51:03 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen3 (Qwen2.5-Coder-3B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `readout` - hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; the position that predicts the letter), lq_capture.py
- layers: hidden_states[1..36] (all 36); input [36, 2048] per sample
- labels: NEGATIVE CONTROL: true correctness labels shuffled WITHIN each question (shuffle seed 0): y_ctrl = y[argsort(pi)], pi = concat_i(i*4 + default_rng(10000+0).permutation(4)) (same (latent, label) pairs as capture_test control_shuffle0); fraction of labels changed 0.1887
- model: lq_scale_analysis.make_lrm: linear 2048 -> 128, sinusoidal positions over the 36 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen3/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen3_pool_e (position 'readout'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5932 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `eacc62e8c0ea448c...`, labels-used sha256 `6e5f60d09d78fdd5...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.5473 (vs labels used 0.7802), pooled AUC 0.8811, selection 60.93% vs MV 62.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen3_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 36, 2048]
```

## Files (sha256)

- `config.json` `ba5850669956a6ef1d352c66e5d298a75108b6cad33dacffc2f67baf579ef901`
- `model_seed0.pt` `741471d499bc5470bf61015d482e4f312247452a7390e6c23e78fe462a3ac764`
- `model_seed1.pt` `c4de027f7499ae11263d4be37629657a6dccaa8026e75d13617da15b12b7c315`
- `model_seed2.pt` `0e503c11237f684829b7c627c656897f603d3ea88b4cdfc942d37a8ce11b6353`
- `model_seed3.pt` `07c5890b7d234b8883b894fd2185abbe8785ee3fb22b4973a53f9365fbacd71a`
- `model_seed4.pt` `08e54eadef911a3e59c75450d5b62c186d941b5d010008ae2a6db46de30cd557`
- `standardiser.npz` `b1670a01013035cd083db4ab6b44200da9dbefab2c581caa49d0099131a7b941`
- `train_scores.npz` `89e4cf6cea76b8daa65c03d93d804066c659673f1c8328851482ca31e012f5b2`

Integrity: every file is also listed in `../FROZEN_DEV_P2_qwen3.json`; lq_dev_eval.py verifies them before scoring.
