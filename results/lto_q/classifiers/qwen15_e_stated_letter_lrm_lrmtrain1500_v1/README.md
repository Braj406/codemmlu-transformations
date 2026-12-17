# qwen15_e_stated_letter_lrm_lrmtrain1500_v1

**Role:** secondary_exploratory  
**Pre-registration:** `results/lto_q/LTO_PREREG_P1.json` (sha256 `d27182131e0f9f3b...`)  
**Created:** 2026-12-17 09:31:54 CST

## What it is

A 5-model ensemble (seeds [0, 1, 2, 3, 4]) of the CPU-sized LRM latent correctness classifier of the LTO capture test, trained on qwen15 (Qwen2.5-Coder-1.5B-Instruct) CoT samples, prompt variant e, k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.

- position: `stated_letter` - hidden state at the CoT token holding the stated answer letter (last answer-pattern match whose letter == row 'stated'; last CoT token if none), lq_capture.py
- layers: hidden_states[1..28] (all 28); input [28, 1536] per sample
- labels: true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the TRAIN dataset item, cross-checked with gold_train.json at generation)
- model: lq_scale_analysis.make_lrm: linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr 0.001 wd 0.01, batch 64, 10 epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)
- standardisation: x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; sd = std + 1e-5 (stored); stored in standardiser.npz
- ensemble rule: score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples (lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties -> expectation over tied samples

## Training data

- plan.json lrm_train (TRAIN POOL questions) generations results/lto_q/gen/qwen15/pool_e_m768_k4 + capture results/lto_q/capture_test/qwen15_pool_e (position 'stated_letter'); loaded with lq_scale_analysis.load_data / load_capture; canonical order (uid, k); ALL samples used (no CV split)
- 1500 questions / 6000 samples, positive rate 0.5160 (labels used)
- uids sha256 `53aa68f554947e7c...`, X sha256 `c39cf104fe258e27...`, labels-used sha256 `7186654c22e05008...`
- uses DEV or TEST: False

## In-sample (training-set) metrics - optimistic, not generalisation

- ensemble within-question AUC 0.8111 (vs labels used 0.8111), pooled AUC 0.8864, selection 67.27% vs MV 54.73%

## How to load

```python
import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T
man, cfg, mu, sd, models = T.load_classifier('results/lto_q/classifiers/qwen15_e_stated_letter_lrm_lrmtrain1500_v1')
scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, 28, 1536]
```

## Files (sha256)

- `config.json` `6e881415a6a2898b5282f464199ba9d1124784c1f5badebcaf3453c41270fa2d`
- `model_seed0.pt` `6744a78e3d47b9d04af605a8f75d1074a0a0c91b54177e0c637bb3d697a81aa9`
- `model_seed1.pt` `19093d101ebaf1913a14844ae8b20ce04e925f35c265f26d88c4584ee0fe7a64`
- `model_seed2.pt` `ab4130e6c788223a86aebeda55ca92a75e34eef1bd26b7c33a128fe97b6db043`
- `model_seed3.pt` `48349b501dff8786cf800a85db01a3446d75d4594b4be286a6b7cd0a1e26c0ea`
- `model_seed4.pt` `d271768c605a5258b026baba5b721f14ad839d6bda86cfd6509cd71c9c334fee`
- `standardiser.npz` `fa95cdedf01c27fc19e9b857c8bbc4f1cb6b417fdfef28552ea54a193ddabded`
- `train_scores.npz` `a3a88b6c52acbf021e848de4f6b3ffb1c7d8de469ab6eed9d5e2cbda58dc25e6`

Integrity: every file is also listed in `../FROZEN_DEV_P1.json`; lq_dev_eval.py verifies them before scoring.
