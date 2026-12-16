# D-GATE: train-only gate on full TRAIN_X direct features

Created 2026-12-15 15:41:31 by `boost/evaluate.py --gate`. TEST features and gold_test.json were not read (open() of gold_test.json is blocked in this mode; every loaded uid is TRAIN_X and its label equals gold_train.json).

Nested CV: every baseline and method is re-fit inside each outer training set, with hyperparameters chosen by an inner grouped CV on that training set only. Deltas are accuracy points (method - reference) on the same items with a paired cluster bootstrap 95% CI (near-duplicate groups within subset strata, 10000 resamples). KNOW = the 5 knowledge subsets (api_frameworks, dbms_sql, others, programming_syntax, software_principles).

Methods: B0, B1, B2-i, B2-ii (B2-iii only if `cf_all.pt` exists), CB* (nested selection among those), B5, B7, B11, B12, M1 (nested), M2 (nested), M3 restricted to the direct view (`m3_stack_norot`), and the letter-bias stack `m3_stack__abl_f1f7inter` as an ablation. Not in the gate: B3/B4 and M3 f2-f4 (need the rot view), M4/B6 (knn views), M5 (LoRA), TESTSUB-only baselines.

M3 restricted to the direct view = the registered compute fallback m3_stack_norot: f1 (B0 letter log-prob), f5 (nested M1), f6 (nested M2), f7 (subset group x letter) and f1/f5/f6 x group interactions; f2/f3 (rotation mean/std) and f4 (PriDe) need the rot view and are absent. f5/f6 on the outer training rows are inner-OOF predictions and on the outer held-out rows the inner-fold-model average; L2 by inner grouped CV.

## qwen05 (n = 11245, KNOW n = 6968; outer = split_v1 folds 0-4; inner = the 4 split folds of each outer training set; 45.9 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 41.0 | +10.7 [+9.5, +12.0] | +7.9 [+6.8, +9.1] | -8.9 [-10.0, -7.7] | 37.4 | +3.8 [+2.3, +5.4] | +0.9 [-0.5, +2.4] | -0.4 [-1.9, +1.1] |
| m2_probe_opt | method | 48.1 | +17.9 [+16.7, +19.1] | +15.1 [+13.9, +16.3] | -1.7 [-2.8, -0.6] | 37.5 | +4.0 [+2.4, +5.5] | +1.1 [-0.5, +2.6] | -0.3 [-1.8, +1.2] |
| m3_stack_norot | method | 50.1 | +19.8 [+18.7, +21.0] | +17.0 [+16.0, +18.1] | +0.2 [-0.8, +1.2] | 40.1 | +6.5 [+5.1, +7.9] | +3.6 [+2.3, +4.9] | +2.3 [+0.9, +3.6] |
| m3_stack__abl_f1f7inter | ablation | 33.3 | +3.1 [+2.1, +4.0] | +0.3 [-0.1, +0.7] | -16.5 [-17.5, -15.6] | 36.6 | +3.0 [+1.9, +4.1] | +0.1 [-0.1, +0.3] | -1.2 [-2.4, -0.1] |
| b0_zeroshot | baseline | 30.3 |  | -2.8 [-3.7, -1.9] | -19.6 [-20.6, -18.5] | 33.6 |  | -2.9 [-4.0, -1.8] | -4.2 [-5.5, -2.9] |
| b11_textprior | baseline | 46.7 | +16.5 [+15.3, +17.8] | +13.7 [+12.5, +14.9] | -3.1 [-3.9, -2.3] | 32.7 | -0.9 [-2.6, +0.8] | -3.8 [-5.5, -2.1] | -5.1 [-6.4, -3.8] |
| b12_artifact_plus | baseline | 49.8 | +19.6 [+18.5, +20.6] | +16.8 [+15.8, +17.7] |  | 37.8 | +4.2 [+2.9, +5.5] | +1.3 [+0.2, +2.4] |  |
| b1_prior | baseline | 26.8 | -3.4 [-4.7, -2.1] | -6.2 [-7.4, -5.0] | -23.0 [-24.2, -21.8] | 27.3 | -6.3 [-8.0, -4.6] | -9.2 [-10.8, -7.6] | -10.5 [-12.2, -8.9] |
| b2i_batchcal | baseline | 31.7 | +1.5 [+0.6, +2.4] | -1.3 [-2.0, -0.6] | -18.1 [-19.1, -17.1] | 34.1 | +0.5 [-0.7, +1.7] | -2.4 [-3.4, -1.4] | -3.7 [-4.9, -2.5] |
| b2ii_biasvs | baseline | 33.0 | +2.8 [+1.9, +3.7] | +0.0 [+0.0, +0.0] | -16.8 [-17.7, -15.8] | 36.5 | +2.9 [+1.8, +4.0] | +0.0 [+0.0, +0.0] | -1.3 [-2.4, -0.2] |
| b5_choicesonly | baseline | 31.1 | +0.8 [-0.5, +2.1] | -2.0 [-3.2, -0.7] | -18.8 [-20.0, -17.5] | 25.9 | -7.7 [-9.3, -6.0] | -10.6 [-12.2, -9.0] | -11.9 [-13.6, -10.2] |
| b7_artifact | baseline | 36.9 | +6.6 [+5.6, +7.7] | +3.8 [+2.9, +4.7] | -13.0 [-14.0, -12.0] | 34.6 | +1.0 [-0.2, +2.3] | -1.9 [-2.9, -0.8] | -3.2 [-4.5, -1.8] |
| cbstar | baseline | 33.0 | +2.8 [+1.9, +3.7] |  | -16.8 [-17.7, -15.8] | 36.5 | +2.9 [+1.8, +4.0] |  | -1.3 [-2.4, -0.2] |

- CB* per outer fold: ['b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=p|S=all6|lam=1', 'logp+lens+hid|P=p|S=all6|lam=1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1']; runtime_s=786.2069642543793
- m2_probe_opt: chosen_per_fold=['mlp_S0-1-2-3-4-5_wd1e-01', 'mlp_S1-2-3_wd1e-01', 'mlp_S1-2-3_wd1e-02', 'linear_S1-2-3_wd1e+00', 'mlp_S0-1-2-3-4-5_wd1e-03']; runtime_s=1029.3825874328613
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[0.01, 0.01, 0.001, 0.001, 0.0001]

## qwen15 (n = 11245, KNOW n = 6968; outer = split_v1 folds 0-4; inner = the 4 split folds of each outer training set; 47.4 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 53.0 | +6.8 [+5.7, +7.9] | +5.5 [+4.5, +6.5] | -5.4 [-6.5, -4.4] | 49.8 | -1.4 [-2.7, -0.1] | -2.2 [-3.4, -0.9] | -1.5 [-2.8, -0.3] |
| m2_probe_opt | method | 57.0 | +10.7 [+9.6, +11.8] | +9.4 [+8.3, +10.5] | -1.5 [-2.5, -0.6] | 49.2 | -1.9 [-3.1, -0.7] | -2.7 [-3.9, -1.5] | -2.1 [-3.3, -0.9] |
| m3_stack_norot | method | 59.0 | +12.7 [+11.8, +13.8] | +11.4 [+10.5, +12.4] | +0.5 [-0.2, +1.3] | 51.8 | +0.7 [-0.3, +1.7] | -0.1 [-1.0, +0.8] | +0.5 [-0.4, +1.4] |
| m3_stack__abl_f1f7inter | ablation | 47.6 | +1.3 [+0.6, +2.1] | +0.0 [-0.1, +0.2] | -10.9 [-11.8, -9.9] | 52.0 | +0.8 [+0.0, +1.6] | +0.0 [-0.1, +0.1] | +0.7 [-0.0, +1.4] |
| b0_zeroshot | baseline | 46.3 |  | -1.3 [-2.0, -0.6] | -12.2 [-13.2, -11.2] | 51.1 |  | -0.8 [-1.6, +0.0] | -0.2 [-1.1, +0.8] |
| b11_textprior | baseline | 46.7 | +0.5 [-0.8, +1.8] | -0.8 [-2.2, +0.5] | -11.7 [-12.8, -10.7] | 32.7 | -18.4 [-20.1, -16.8] | -19.3 [-20.9, -17.6] | -18.6 [-20.2, -17.0] |
| b12_artifact_plus | baseline | 58.5 | +12.2 [+11.2, +13.2] | +10.9 [+10.0, +11.9] |  | 51.3 | +0.2 [-0.8, +1.1] | -0.6 [-1.3, +0.1] |  |
| b1_prior | baseline | 26.8 | -19.4 [-20.8, -18.1] | -20.7 [-22.0, -19.4] | -31.7 [-32.9, -30.4] | 27.3 | -23.9 [-25.6, -22.2] | -24.7 [-26.4, -23.0] | -24.1 [-25.7, -22.4] |
| b2i_batchcal | baseline | 47.0 | +0.8 [+0.0, +1.5] | -0.5 [-1.1, -0.0] | -11.5 [-12.4, -10.5] | 51.1 | +0.0 [-0.9, +0.9] | -0.8 [-1.6, -0.1] | -0.2 [-1.0, +0.7] |
| b2ii_biasvs | baseline | 47.6 | +1.3 [+0.6, +2.0] | +0.0 [+0.0, +0.0] | -10.9 [-11.9, -10.0] | 52.0 | +0.8 [+0.0, +1.6] | +0.0 [+0.0, +0.0] | +0.6 [-0.1, +1.3] |
| b5_choicesonly | baseline | 31.1 | -15.2 [-16.6, -13.8] | -16.5 [-17.8, -15.1] | -27.4 [-28.6, -26.2] | 25.9 | -25.2 [-27.0, -23.5] | -26.1 [-27.7, -24.4] | -25.4 [-27.1, -23.7] |
| b7_artifact | baseline | 49.0 | +2.7 [+1.8, +3.6] | +1.4 [+0.6, +2.2] | -9.5 [-10.4, -8.6] | 50.1 | -1.1 [-2.1, -0.1] | -1.9 [-2.8, -1.0] | -1.2 [-2.2, -0.3] |
| cbstar | baseline | 47.6 | +1.3 [+0.6, +2.0] |  | -10.9 [-11.9, -10.0] | 52.0 | +0.8 [+0.0, +1.6] |  | +0.6 [-0.1, +1.3] |

- CB* per outer fold: ['b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs', 'b2ii_biasvs']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=all6|lam=0.1', 'logp+lens+hid|P=p|S=all6|lam=0.1', 'logp+lens+hid|P=p|S=all6|lam=0.1', 'logp+lens+hid|P=p|S=all6|lam=0.1']; runtime_s=1060.7765488624573
- m2_probe_opt: chosen_per_fold=['mlp_S1-2-3_wd1e-01', 'linear_S1-2-3_wd1e+00', 'mlp_S1-2-3_wd1e-01', 'mlp_S1-2-3_wd1e-01', 'mlp_S1-2-3_wd1e-01']; runtime_s=918.8042154312134
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[0.001, 1e-05, 0.001, 0.001, 0.01]

## qwen3 (n = 11245, KNOW n = 6968; outer = split_v1 folds 0-4; inner = the 4 split folds of each outer training set; 47.4 min)

| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |
|---|---|---|---|---|---|---|---|---|---|
| m1_probe_ans | method | 59.3 | +3.0 [+2.2, +3.8] | +3.1 [+2.3, +3.9] | -3.7 [-4.5, -2.9] | 57.1 | -1.2 [-2.2, -0.2] | -1.1 [-2.1, -0.1] | -1.1 [-2.1, -0.1] |
| m2_probe_opt | method | 62.6 | +6.3 [+5.4, +7.2] | +6.3 [+5.5, +7.2] | -0.5 [-1.2, +0.3] | 57.1 | -1.2 [-2.2, -0.2] | -1.1 [-2.1, -0.1] | -1.1 [-2.1, -0.1] |
| m3_stack_norot | method | 64.1 | +7.8 [+7.0, +8.7] | +7.9 [+7.1, +8.7] | +1.1 [+0.4, +1.8] | 58.6 | +0.3 [-0.4, +1.1] | +0.4 [-0.3, +1.1] | +0.4 [-0.3, +1.1] |
| m3_stack__abl_f1f7inter | ablation | 56.1 | -0.2 [-0.5, +0.2] | -0.1 [-0.3, +0.1] | -6.9 [-7.6, -6.1] | 58.1 | -0.2 [-0.6, +0.3] | -0.1 [-0.3, +0.2] | -0.1 [-0.7, +0.5] |
| b0_zeroshot | baseline | 56.3 |  | +0.1 [-0.2, +0.4] | -6.7 [-7.4, -6.0] | 58.3 |  | +0.1 [-0.3, +0.5] | +0.1 [-0.5, +0.6] |
| b11_textprior | baseline | 46.7 | -9.6 [-10.9, -8.3] | -9.5 [-10.8, -8.2] | -16.3 [-17.4, -15.2] | 32.7 | -25.6 [-27.2, -23.9] | -25.5 [-27.2, -23.9] | -25.5 [-27.1, -23.9] |
| b12_artifact_plus | baseline | 63.0 | +6.7 [+6.0, +7.4] | +6.8 [+6.1, +7.5] |  | 58.2 | -0.1 [-0.6, +0.5] | +0.0 [-0.6, +0.6] |  |
| b1_prior | baseline | 26.8 | -29.5 [-30.8, -28.1] | -29.4 [-30.7, -28.1] | -36.2 [-37.5, -34.9] | 27.3 | -31.0 [-32.7, -29.3] | -30.9 [-32.7, -29.3] | -31.0 [-32.7, -29.3] |
| b2i_batchcal | baseline | 56.0 | -0.3 [-0.8, +0.1] | -0.3 [-0.8, +0.2] | -7.1 [-7.8, -6.3] | 57.6 | -0.7 [-1.3, -0.0] | -0.6 [-1.3, +0.1] | -0.6 [-1.3, +0.1] |
| b2ii_biasvs | baseline | 56.3 | +0.0 [-0.4, +0.5] | +0.1 [-0.2, +0.5] | -6.7 [-7.4, -5.9] | 58.3 | -0.0 [-0.6, +0.6] | +0.1 [-0.4, +0.5] | +0.0 [-0.5, +0.6] |
| b5_choicesonly | baseline | 31.1 | -25.3 [-26.6, -23.9] | -25.2 [-26.5, -23.8] | -32.0 [-33.2, -30.6] | 25.9 | -32.4 [-34.1, -30.7] | -32.3 [-34.0, -30.6] | -32.3 [-34.1, -30.6] |
| b7_artifact | baseline | 57.4 | +1.1 [+0.4, +1.8] | +1.2 [+0.5, +1.8] | -5.6 [-6.4, -4.9] | 57.4 | -0.9 [-1.8, -0.0] | -0.8 [-1.7, +0.0] | -0.8 [-1.7, +0.0] |
| cbstar | baseline | 56.2 | -0.1 [-0.4, +0.2] |  | -6.8 [-7.5, -6.1] | 58.2 | -0.1 [-0.5, +0.3] |  | -0.0 [-0.6, +0.6] |

- CB* per outer fold: ['b0_zeroshot', 'b2ii_biasvs', 'b0_zeroshot', 'b2ii_biasvs', 'b0_zeroshot']
- m1_probe_ans: chosen_per_fold=['logp+lens+hid|P=a|S=L4|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1', 'logp+lens+hid|P=p|S=mid3|lam=0.1']; runtime_s=1037.4666604995728
- m2_probe_opt: chosen_per_fold=['mlp_S1-2-3_wd1e-01', 'linear_S0-1-2-3-4-5_wd1e+00', 'linear_S0-1-2-3-4-5_wd1e+00', 'mlp_S1-2-3_wd1e-01', 'mlp_S1-2-3_wd1e-01']; runtime_s=1061.894851922989
- m3_stack_norot: features=['f1', 'f5', 'f6', 'f7', 'inter']; l2_per_fold=[1e-05, 0.001, 0.0001, 0.0001, 0.0001]

## Success-rule preview on TRAIN (not the TEST rule; incl. D-B12)

| method | all models pass | per model: pt>=4 / CI>0&p_holm<.05 / CI_vs_CB*>0 / balanced_letter / CI_vs_B12>0 |
|---|---|---|
| m1_probe_ans | no | qwen05: Y/Y/Y/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: n/Y/Y/Y/n |
| m2_probe_opt | no | qwen05: Y/Y/Y/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: Y/Y/Y/Y/n |
| m3_stack_norot | no | qwen05: Y/Y/Y/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: Y/Y/Y/Y/Y |

A model missing from the gate counts as n/a, so no method can pass the preview until all three models are in.
