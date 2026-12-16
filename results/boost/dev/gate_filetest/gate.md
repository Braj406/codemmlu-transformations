# D-GATE: train-only gate on full TRAIN_X direct features (CODE TEST on --gate_file, not a gate result)

Created 2026-12-15 11:24:48 by `boost/evaluate.py --gate` --gate_file results/boost/dev/{model}/train/direct_trainx_nps40.pt. TEST features and gold_test.json were not read (open() of gold_test.json is blocked in this mode; every loaded uid is TRAIN_X and its label equals gold_train.json).

Nested CV: every baseline and method is re-fit inside each outer training set, with hyperparameters chosen by an inner grouped CV on that training set only. Deltas are accuracy points (method - reference) on the same items with a paired cluster bootstrap 95% CI (near-duplicate groups within subset strata, 10000 resamples). KNOW = the 5 knowledge subsets (api_frameworks, dbms_sql, others, programming_syntax, software_principles).

Methods: B0, B1, B2-i, B2-ii (B2-iii only if `cf_all.pt` exists), CB* (nested selection among those), B5, B7, B11, B12, M1 (nested), M2 (nested), M3 restricted to the direct view (`m3_stack_norot`), and the letter-bias stack `m3_stack__abl_f1f7inter` as an ablation. Not in the gate: B3/B4 and M3 f2-f4 (need the rot view), M4/B6 (knn views), M5 (LoRA), TESTSUB-only baselines.

M3 restricted to the direct view = the registered compute fallback m3_stack_norot: f1 (B0 letter log-prob), f5 (nested M1), f6 (nested M2), f7 (subset group x letter) and f1/f5/f6 x group interactions; f2/f3 (rotation mean/std) and f4 (PriDe) need the rot view and are absent. f5/f6 on the outer training rows are inner-OOF predictions and on the outer held-out rows the inner-fold-model average; L2 by inner grouped CV.

## qwen05 (n = 317, KNOW n = 200; outer = regroup_folds(k=5, seed=0), inner = regroup_folds(k=4, seed=1) [CODE TEST via --gate_file on a single-split-fold file]; 1.6 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 31.9 | +2.8 [-3.8, +9.5] | -4.7 [-11.2, +1.6] | -11.0 [-17.3, -4.7] | 26.0 | -8.0 [-16.5, +0.5] | -9.0 [-17.1, -1.0] | -8.5 [-16.5, -0.5] |
| m2_probe_opt | method | 42.6 | +13.6 [+6.9, +20.3] | +6.0 [-0.6, +12.6] | -0.3 [-6.8, +6.0] | 27.0 | -7.0 [-15.5, +1.6] | -8.0 [-16.0, -0.5] | -7.5 [-15.7, +0.5] |
| m3_stack_norot | method | 45.1 | +16.1 [+9.9, +22.2] | +8.5 [+2.7, +14.3] | +2.2 [-3.5, +8.0] | 29.5 | -4.5 [-12.1, +3.1] | -5.5 [-12.6, +1.1] | -5.0 [-12.4, +2.1] |
| m3_stack__abl_f1f7inter | ablation | 36.6 | +7.6 [+0.9, +14.2] | +0.0 [-1.6, +1.6] | -6.3 [-9.7, -2.9] | 35.5 | +1.5 [-6.9, +10.0] | +0.5 [+0.0, +1.5] | +1.0 [-2.6, +4.6] |
| b0_zeroshot | baseline | 29.0 |  | -7.6 [-14.2, -0.9] | -13.9 [-20.6, -7.1] | 34.0 |  | -1.0 [-9.5, +7.5] | -0.5 [-9.0, +7.9] |
| b11_textprior | baseline | 42.9 | +13.9 [+6.6, +21.1] | +6.3 [+2.2, +10.5] | +0.0 [-3.6, +3.5] | 35.0 | +1.0 [-8.3, +10.3] | +0.0 [-4.6, +4.5] | +0.5 [-3.6, +4.9] |
| b12_artifact_plus | baseline | 42.9 | +13.9 [+7.1, +20.6] | +6.3 [+2.8, +9.8] |  | 34.5 | +0.5 [-7.9, +9.0] | -0.5 [-4.1, +3.0] |  |
| b1_prior | baseline | 31.2 | +2.2 [-4.7, +9.3] | -5.4 [-9.4, -1.2] | -11.7 [-16.7, -6.6] | 27.0 | -7.0 [-15.8, +2.0] | -8.0 [-14.0, -2.0] | -7.5 [-13.8, -1.0] |
| b2i_batchcal | baseline | 30.6 | +1.6 [-3.2, +6.3] | -6.0 [-12.9, +0.9] | -12.3 [-18.9, -5.8] | 35.5 | +1.5 [-4.6, +7.7] | +0.5 [-8.0, +9.0] | +1.0 [-7.5, +9.4] |
| b2ii_biasvs | baseline | 36.6 | +7.6 [+0.9, +14.2] | +0.0 [+0.0, +0.0] | -6.3 [-9.8, -2.8] | 35.0 | +1.0 [-7.5, +9.5] | +0.0 [+0.0, +0.0] | +0.5 [-3.0, +4.1] |
| b5_choicesonly | baseline | 38.2 | +9.1 [+1.9, +16.3] | +1.6 [-2.8, +5.8] | -4.7 [-9.3, +0.0] | 34.5 | +0.5 [-8.9, +9.9] | -0.5 [-5.6, +4.5] | +0.0 [-4.8, +4.9] |
| b7_artifact | baseline | 35.3 | +6.3 [+0.0, +12.6] | -1.3 [-5.1, +2.6] | -7.6 [-12.1, -3.1] | 32.5 | -1.5 [-9.3, +6.4] | -2.5 [-6.8, +1.9] | -2.0 [-6.0, +2.0] |
| cbstar | baseline | 36.6 | +7.6 [+0.9, +14.2] |  | -6.3 [-9.8, -2.8] | 35.0 | +1.0 [-7.5, +9.5] |  | +0.5 [-3.0, +4.1] |

- CB* per outer fold: ['b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=p|S=L2|lam=0.1', 'logp+lens+hid|P=a|S=L1|lam=0.0001', 'logp+lens+hid|P=p|S=L3|lam=0.01', 'logp+lens+hid|P=p|S=all6|lam=0.0001', 'logp+lens+hid|P=a|S=L0|lam=0.1']; runtime_s=50.72641921043396
- m2_probe_opt: chosen_per_fold=['mlp_S0-1-2-3-4-5_wd1e-02', 'mlp_S0-1-2-3-4-5_wd1e-04', 'mlp_S3_wd1e-03', 'mlp_S1-2-3_wd1e-02', 'linear_S2_wd1e-02']; runtime_s=32.697941064834595
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[0.1, 0.01, 0.01, 1.0, 1.0]

## qwen15 (n = 317, KNOW n = 200; outer = regroup_folds(k=5, seed=0), inner = regroup_folds(k=4, seed=1) [CODE TEST via --gate_file on a single-split-fold file]; 1.7 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 45.4 | +1.3 [-4.0, +6.6] | -1.9 [-7.4, +3.7] | -8.2 [-14.2, -2.2] | 49.0 | -2.5 [-9.1, +4.0] | -2.0 [-8.8, +4.7] | +0.5 [-6.6, +7.5] |
| m2_probe_opt | method | 55.8 | +11.7 [+4.9, +18.4] | +8.5 [+1.9, +15.0] | +2.2 [-3.8, +8.2] | 43.5 | -8.0 [-16.5, +0.0] | -7.5 [-15.8, +0.5] | -5.0 [-12.9, +2.6] |
| m3_stack_norot | method | 57.1 | +12.9 [+7.5, +18.6] | +9.8 [+4.4, +15.1] | +3.5 [-1.6, +8.3] | 47.0 | -4.5 [-10.9, +2.0] | -4.0 [-9.6, +1.5] | -1.5 [-7.1, +4.3] |
| m3_stack__abl_f1f7inter | ablation | 45.7 | +1.6 [-3.5, +6.6] | -1.6 [-4.2, +1.0] | -7.9 [-12.1, -3.8] | 49.5 | -2.0 [-8.2, +4.0] | -1.5 [-3.9, +0.5] | +1.0 [-3.1, +5.2] |
| b0_zeroshot | baseline | 44.2 |  | -3.2 [-8.9, +2.5] | -9.5 [-15.1, -4.1] | 51.5 |  | +0.5 [-6.0, +7.1] | +3.0 [-3.5, +9.5] |
| b11_textprior | baseline | 42.9 | -1.3 [-9.5, +6.8] | -4.4 [-10.8, +1.9] | -10.7 [-17.1, -4.4] | 35.0 | -16.5 [-26.8, -5.9] | -16.0 [-24.3, -7.6] | -13.5 [-21.9, -5.0] |
| b12_artifact_plus | baseline | 53.6 | +9.5 [+4.1, +15.1] | +6.3 [+2.5, +10.3] |  | 48.5 | -3.0 [-9.5, +3.5] | -2.5 [-6.1, +1.0] |  |
| b1_prior | baseline | 31.2 | -12.9 [-20.4, -5.4] | -16.1 [-22.2, -9.8] | -22.4 [-28.8, -15.8] | 27.0 | -24.5 [-34.0, -14.9] | -24.0 [-32.5, -15.5] | -21.5 [-29.9, -13.0] |
| b2i_batchcal | baseline | 42.0 | -2.2 [-6.3, +1.6] | -5.4 [-10.3, -0.6] | -11.7 [-16.6, -6.9] | 49.5 | -2.0 [-7.3, +3.1] | -1.5 [-6.5, +3.5] | +1.0 [-4.1, +6.2] |
| b2ii_biasvs | baseline | 47.3 | +3.2 [-2.5, +8.9] | +0.0 [+0.0, +0.0] | -6.3 [-10.3, -2.5] | 51.0 | -0.5 [-7.1, +6.0] | +0.0 [+0.0, +0.0] | +2.5 [-1.0, +6.1] |
| b5_choicesonly | baseline | 38.2 | -6.0 [-14.1, +1.9] | -9.1 [-15.6, -2.6] | -15.5 [-22.3, -8.8] | 34.5 | -17.0 [-27.3, -6.5] | -16.5 [-25.0, -8.0] | -14.0 [-22.5, -5.5] |
| b7_artifact | baseline | 47.9 | +3.8 [-1.9, +9.6] | +0.6 [-3.3, +4.5] | -5.7 [-9.5, -1.9] | 47.0 | -4.5 [-11.6, +2.6] | -4.0 [-8.5, +0.5] | -1.5 [-5.0, +2.0] |
| cbstar | baseline | 47.3 | +3.2 [-2.5, +8.9] |  | -6.3 [-10.3, -2.5] | 51.0 | -0.5 [-7.1, +6.0] |  | +2.5 [-1.0, +6.1] |

- CB* per outer fold: ['b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=p|S=all6|lam=1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=a|S=L5|lam=0.1', 'logp+lens+hid|P=a|S=mid3|lam=1', 'logp+lens+hid|P=p|S=L2|lam=0.1']; runtime_s=54.86191129684448
- m2_probe_opt: chosen_per_fold=['mlp_S0-1-2-3-4-5_wd1e-01', 'mlp_S5_wd1e-01', 'mlp_S0_wd1e-01', 'mlp_S0_wd1e-01', 'mlp_S2_wd1e-01']; runtime_s=40.19421124458313
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[0.1, 0.01, 1.0, 0.1, 0.1]

## qwen3 (n = 317, KNOW n = 200; outer = regroup_folds(k=5, seed=0), inner = regroup_folds(k=4, seed=1) [CODE TEST via --gate_file on a single-split-fold file]; 2.2 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 54.3 | +2.5 [-2.3, +7.5] | +1.3 [-3.4, +6.0] | -4.4 [-9.4, +0.6] | 52.5 | -2.0 [-7.8, +3.9] | -0.5 [-6.3, +5.4] | -1.5 [-7.3, +4.1] |
| m2_probe_opt | method | 59.0 | +7.3 [+1.9, +12.5] | +6.0 [+0.9, +11.0] | +0.3 [-4.4, +5.1] | 46.5 | -8.0 [-15.0, -1.0] | -6.5 [-13.1, +0.0] | -7.5 [-13.8, -1.4] |
| m3_stack_norot | method | 62.5 | +10.7 [+6.5, +14.9] | +9.5 [+5.5, +13.5] | +3.8 [-0.3, +7.9] | 51.5 | -3.0 [-7.5, +1.5] | -1.5 [-5.1, +2.0] | -2.5 [-7.1, +2.0] |
| m3_stack__abl_f1f7inter | ablation | 55.2 | +3.5 [+0.3, +6.7] | +2.2 [+0.3, +4.4] | -3.5 [-7.1, +0.0] | 54.0 | -0.5 [-4.5, +3.5] | +1.0 [-1.0, +3.1] | +0.0 [-3.0, +3.1] |
| b0_zeroshot | baseline | 51.7 |  | -1.3 [-4.4, +1.9] | -6.9 [-11.0, -2.9] | 54.5 |  | +1.5 [-2.0, +5.0] | +0.5 [-4.5, +5.4] |
| b11_textprior | baseline | 42.9 | -8.8 [-16.3, -1.3] | -10.1 [-17.2, -2.8] | -15.8 [-22.4, -9.2] | 35.0 | -19.5 [-29.0, -9.7] | -18.0 [-27.0, -8.9] | -19.0 [-27.5, -10.4] |
| b12_artifact_plus | baseline | 58.7 | +6.9 [+2.9, +11.0] | +5.7 [+1.9, +9.6] |  | 54.0 | -0.5 [-5.4, +4.5] | +1.0 [-2.6, +4.7] |  |
| b1_prior | baseline | 31.2 | -20.5 [-27.5, -13.3] | -21.8 [-28.6, -14.8] | -27.4 [-34.1, -20.8] | 27.0 | -27.5 [-36.3, -18.6] | -26.0 [-34.7, -17.1] | -27.0 [-35.3, -18.8] |
| b2i_batchcal | baseline | 49.8 | -1.9 [-5.4, +1.6] | -3.2 [-7.0, +0.9] | -8.8 [-13.3, -4.4] | 50.5 | -4.0 [-9.2, +1.0] | -2.5 [-7.6, +2.5] | -3.5 [-9.2, +2.4] |
| b2ii_biasvs | baseline | 56.2 | +4.4 [+0.3, +8.6] | +3.2 [+0.3, +5.9] | -2.5 [-6.4, +1.3] | 55.0 | +0.5 [-3.8, +4.6] | +2.0 [+0.0, +4.5] | +1.0 [-2.0, +4.1] |
| b5_choicesonly | baseline | 38.2 | -13.6 [-21.0, -6.1] | -14.8 [-21.9, -7.8] | -20.5 [-27.5, -13.6] | 34.5 | -20.0 [-29.5, -10.4] | -18.5 [-27.4, -9.5] | -19.5 [-28.3, -10.8] |
| b7_artifact | baseline | 55.8 | +4.1 [+0.0, +8.3] | +2.8 [-0.3, +6.1] | -2.8 [-6.6, +0.9] | 55.5 | +1.0 [-3.6, +5.8] | +2.5 [-1.0, +6.2] | +1.5 [-1.0, +4.5] |
| cbstar | baseline | 53.0 | +1.3 [-1.9, +4.4] |  | -5.7 [-9.6, -1.9] | 53.0 | -1.5 [-5.0, +2.0] |  | -1.0 [-4.7, +2.6] |

- CB* per outer fold: ['b0_zeroshot', 'b2ii_biasvs', 'b2ii_biasvs', 'b0_zeroshot', 'b2ii_biasvs']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=p|S=L5|lam=0.1', 'logp+lens+hid|P=a|S=L1|lam=0.01', 'logp+lens+hid|P=p|S=all6|lam=0.1', 'logp+lens+hid|P=a|S=L5|lam=1', 'logp+lens+hid|P=a|S=L5|lam=0.1']; runtime_s=61.40795850753784
- m2_probe_opt: chosen_per_fold=['mlp_S1_wd1e-01', 'mlp_S2_wd1e-01', 'mlp_S0-1-2-3-4-5_wd1e-01', 'mlp_S0-1-2-3-4-5_wd1e-01', 'linear_S0-1-2-3-4-5_wd1e+00']; runtime_s=64.16433644294739
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[0.01, 0.01, 0.001, 0.01, 0.001]

## Success-rule preview on TRAIN (not the TEST rule; incl. D-B12)

| method | all models pass | per model: pt>=4 / CI>0&p_holm<.05 / CI_vs_CB*>0 / balanced_letter / CI_vs_B12>0 |
|---|---|---|
| m1_probe_ans | no | qwen05: n/n/n/Y/n; qwen15: n/n/n/n/n; qwen3: n/n/n/n/n |
| m2_probe_opt | no | qwen05: Y/Y/n/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: Y/Y/Y/Y/n |
| m3_stack_norot | no | qwen05: Y/Y/Y/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: Y/Y/Y/Y/n |

A model missing from the gate counts as n/a, so no method can pass the preview until all three models are in.
