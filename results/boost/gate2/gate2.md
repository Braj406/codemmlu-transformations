# Gate 2 (TRAIN only): M4 kNN 1-shot and M5 LoRA-aug vs the honest bar

Created 2026-12-15 18:30:08 by `boost/gate2_compare.py`. TEST features and gold_test.json were not read (open() of gold_test.json is blocked in this process).

E = lora_dev = TRAIN_X fold 0 (953 items). Everything fit / trained / retrieved uses TRAIN_X folds 1-4: B0/CB*/B11/B12/M1/M2/M3-norot are the fold-0 out-of-fold rows of the gate-1 nested CV (results/boost/gate/predictions.csv); M4 demos come from folds 1-4 (same subset, cos < 0.8); b6_knnrand = random same-subset demo from the same pool; M5 = LoRA aug trained on lora_train_E.json (folds 1-4, minus TEST near-dups, minus near-dups of E), fixed checkpoint ckpt_100 (no selection on E). No stacked M4/M5 + B12 variant: it would need a fit on E. Deltas in accuracy points with paired cluster-bootstrap 95% CIs (10000 resamples, clusters = near-dup groups within subset strata); each slice has its own bootstrap. KNOW = 5 knowledge subsets; nofim = fill_in_the_middle excluded.

With ~950 items (KNOW ~620) the paired CI half-width is about 2-4 points on all E and 3-5 points on KNOW (gate-1 rows vs B12: ~3.5 / ~5): gate 2 can detect gains of roughly +3 to +5, not +1.

## qwen05 (n = 953, KNOW n = 616, nofim n = 803)

| method | kind | acc | Δ vs B0 | Δ vs CB* | Δ vs B12 | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs B12 | nofim Δ vs B12 | Δ vs knnrand (KNOW) |
|---|---|---|---|---|---|---|---|---|---|---|
| m4_knn_icl | method | 29.4 | -0.5 [-3.4, +2.3] | -1.5 [-4.6, +1.7] | -20.5 [-24.2, -16.7] | 33.6 | -1.1 [-4.6, +2.3] | -3.2 [-8.2, +1.5] | -10.0 [-14.3, -5.6] | -0.1 [-2.2, +2.0] (-0.8 [-3.6, +1.9]) |
| b6_knnrand | control | 29.5 | -0.4 [-3.3, +2.4] | -1.4 [-4.4, +1.7] | -20.4 [-24.0, -16.7] | 34.4 | -0.3 [-3.9, +3.2] | -2.4 [-7.3, +2.3] | -9.1 [-13.4, -4.8] |  |
| m5_lora_aug | method | 55.0 | +25.1 [+21.1, +29.1] | +24.1 [+20.1, +28.2] | +5.1 [+1.7, +8.6] | 44.5 | +9.7 [+4.3, +15.1] | +7.6 [+2.7, +12.5] | +6.4 [+2.3, +10.4] |  |
| m3_stack_norot | method(gate1) | 52.0 | +22.1 [+18.3, +26.1] | +21.2 [+17.5, +24.9] | +2.2 [-1.6, +6.0] | 41.6 | +6.8 [+1.9, +11.6] | +4.7 [-0.5, +9.7] | +4.2 [-0.2, +8.7] |  |
| b12_artifact_plus | baseline | 49.8 | +19.9 [+16.4, +23.4] | +19.0 [+15.7, +22.3] |  | 36.9 | +2.1 [-2.4, +6.7] |  |  |  |
| b11_textprior | baseline | 45.5 | +15.6 [+11.4, +19.9] | +14.7 [+10.2, +19.0] | -4.3 [-7.3, -1.4] | 30.7 | -4.1 [-10.0, +1.8] | -6.2 [-10.7, -1.7] | -5.0 [-8.4, -1.5] |  |
| cbstar | baseline | 30.8 | +0.9 [-1.6, +3.7] |  | -19.0 [-22.3, -15.7] | 33.6 | -1.1 [-4.4, +2.2] | -3.2 [-7.2, +0.5] | -8.5 [-12.3, -4.8] |  |
| b0_zeroshot | baseline | 29.9 |  | -0.9 [-3.7, +1.6] | -19.9 [-23.4, -16.4] | 34.7 |  | -2.1 [-6.7, +2.4] | -9.0 [-13.0, -4.9] |  |
| m1_probe_ans | method(gate1) | 39.2 | +9.3 [+5.4, +13.2] | +8.4 [+4.7, +12.0] | -10.6 [-14.6, -6.6] | 34.1 | -0.6 [-5.5, +4.1] | -2.8 [-7.8, +2.3] | -4.0 [-8.5, +0.6] |  |
| m2_probe_opt | method(gate1) | 51.1 | +21.2 [+17.2, +25.3] | +20.3 [+16.0, +24.4] | +1.3 [-2.9, +5.3] | 40.7 | +6.0 [+0.5, +11.2] | +3.9 [-2.0, +9.7] | +2.9 [-1.9, +7.7] |  |

- gate1_predictions: {"src": "/home/diversity_project/codemmlu/results/boost/gate/predictions.csv", "n": 953, "rows": "fold 0 (fit on folds 1-4)"}
- m4_knn_icl: {"src": "results/boost/gate2/qwen05/base/knn_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": 0.4068000018596649, "truncated": 0}
- b6_knnrand: {"src": "results/boost/gate2/qwen05/base/knnrand_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": null, "truncated": 0}
- m5_lora_aug: {"src": "results/boost/gate2/qwen05/lora_aug_s0/dev_logp_ckpt_100.npz", "n": 953, "selection": "fixed:ckpt_100", "n_train": 3622, "best_link": "ckpt_100", "init_vs_b0_agreement": 1.0}

## qwen15 (n = 953, KNOW n = 616, nofim n = 803)

| method | kind | acc | Δ vs B0 | Δ vs CB* | Δ vs B12 | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs B12 | nofim Δ vs B12 | Δ vs knnrand (KNOW) |
|---|---|---|---|---|---|---|---|---|---|---|
| m4_knn_icl | method | 49.7 | -0.1 [-2.7, +2.5] | -1.0 [-4.1, +2.1] | -12.0 [-15.5, -8.3] | 57.5 | +0.8 [-2.0, +3.6] | +2.9 [-0.8, +7.0] | -2.0 [-5.9, +2.0] | -1.2 [-3.3, +1.1] (-0.6 [-3.2, +1.9]) |
| b6_knnrand | control | 50.9 | +1.0 [-1.4, +3.5] | +0.1 [-2.9, +3.1] | -10.8 [-14.2, -7.4] | 58.1 | +1.5 [-1.1, +3.9] | +3.6 [+0.0, +7.3] | -1.1 [-4.8, +2.7] |  |
| m5_lora_aug | method | 65.5 | +15.6 [+12.4, +18.8] | +14.7 [+11.2, +18.2] | +3.8 [+0.7, +6.8] | 59.3 | +2.6 [-0.8, +6.0] | +4.7 [+0.8, +8.7] | +4.4 [+0.9, +8.0] |  |
| m3_stack_norot | method(gate1) | 63.3 | +13.4 [+10.0, +16.8] | +12.5 [+9.4, +15.6] | +1.6 [-0.9, +4.1] | 57.0 | +0.3 [-3.3, +3.8] | +2.4 [-0.5, +5.5] | +2.2 [-0.6, +5.2] |  |
| b12_artifact_plus | baseline | 61.7 | +11.9 [+8.3, +15.2] | +10.9 [+7.8, +14.0] |  | 54.5 | -2.1 [-5.7, +1.2] |  |  |  |
| b11_textprior | baseline | 45.5 | -4.3 [-8.7, +0.2] | -5.2 [-10.1, -0.5] | -16.2 [-20.1, -12.2] | 30.7 | -26.0 [-31.6, -20.3] | -23.9 [-29.6, -18.0] | -19.2 [-23.8, -14.5] |  |
| cbstar | baseline | 50.8 | +0.9 [-1.6, +3.3] |  | -10.9 [-14.0, -7.8] | 56.2 | -0.5 [-3.5, +2.3] | +1.6 [-0.7, +4.2] | -3.6 [-7.0, -0.3] |  |
| b0_zeroshot | baseline | 49.8 |  | -0.9 [-3.3, +1.6] | -11.9 [-15.2, -8.3] | 56.7 |  | +2.1 [-1.2, +5.7] | -3.5 [-7.1, +0.2] |  |
| m1_probe_ans | method(gate1) | 57.0 | +7.1 [+3.6, +10.6] | +6.2 [+3.1, +9.4] | -4.7 [-7.7, -1.7] | 55.7 | -1.0 [-5.2, +3.3] | +1.1 [-2.3, +4.6] | -1.4 [-4.7, +2.0] |  |
| m2_probe_opt | method(gate1) | 60.8 | +10.9 [+7.3, +14.5] | +10.0 [+6.1, +13.9] | -0.9 [-4.1, +2.2] | 54.2 | -2.4 [-6.6, +1.5] | -0.3 [-4.7, +4.1] | -0.7 [-4.5, +3.0] |  |

- gate1_predictions: {"src": "/home/diversity_project/codemmlu/results/boost/gate/predictions.csv", "n": 953, "rows": "fold 0 (fit on folds 1-4)"}
- m4_knn_icl: {"src": "results/boost/gate2/qwen15/base/knn_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": 0.4068000018596649, "truncated": 0}
- b6_knnrand: {"src": "results/boost/gate2/qwen15/base/knnrand_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": null, "truncated": 0}
- m5_lora_aug: {"src": "results/boost/gate2/qwen15/lora_aug_s0/dev_logp_ckpt_100.npz", "n": 953, "selection": "fixed:ckpt_100", "n_train": 3622, "best_link": "ckpt_100", "init_vs_b0_agreement": 1.0}

## qwen3 (n = 953, KNOW n = 616, nofim n = 803)

| method | kind | acc | Δ vs B0 | Δ vs CB* | Δ vs B12 | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs B12 | nofim Δ vs B12 | Δ vs knnrand (KNOW) |
|---|---|---|---|---|---|---|---|---|---|---|
| m4_knn_icl | method | 63.3 | +3.4 [+0.9, +5.8] | +3.4 [+0.9, +5.8] | -2.4 [-5.3, +0.4] | 64.9 | +3.6 [+0.8, +6.4] | +3.6 [+0.5, +6.6] | +2.1 [-1.0, +5.4] | +4.2 [+2.0, +6.4] (+3.6 [+1.1, +6.1]) |
| b6_knnrand | control | 59.1 | -0.8 [-3.1, +1.5] | -0.8 [-3.1, +1.5] | -6.6 [-9.4, -3.9] | 61.4 | +0.0 [-2.4, +2.4] | +0.0 [-2.8, +2.9] | -1.9 [-4.9, +1.2] |  |
| m5_lora_aug | method | 70.0 | +10.1 [+7.1, +13.1] | +10.1 [+7.1, +13.1] | +4.3 [+1.3, +7.3] | 65.1 | +3.7 [+0.5, +7.0] | +3.7 [+0.2, +7.2] | +5.1 [+1.6, +8.7] |  |
| m3_stack_norot | method(gate1) | 66.7 | +6.8 [+4.2, +9.4] | +6.8 [+4.2, +9.4] | +1.0 [-1.1, +3.3] | 61.2 | -0.2 [-2.7, +2.3] | -0.2 [-2.7, +2.4] | +1.4 [-1.3, +3.9] |  |
| b12_artifact_plus | baseline | 65.7 | +5.8 [+3.7, +7.9] | +5.8 [+3.7, +7.9] |  | 61.4 | +0.0 [-1.8, +1.8] |  |  |  |
| b11_textprior | baseline | 45.5 | -14.4 [-18.8, -10.1] | -14.4 [-18.8, -10.1] | -20.1 [-24.0, -16.5] | 30.7 | -30.7 [-36.3, -25.0] | -30.7 [-36.2, -25.2] | -23.8 [-28.2, -19.3] |  |
| cbstar | baseline | 59.9 | +0.0 [+0.0, +0.0] |  | -5.8 [-7.9, -3.7] | 61.4 | +0.0 [+0.0, +0.0] | +0.0 [-1.8, +1.8] | -2.1 [-4.3, +0.1] |  |
| b0_zeroshot | baseline | 59.9 |  | +0.0 [+0.0, +0.0] | -5.8 [-7.9, -3.7] | 61.4 |  | +0.0 [-1.8, +1.8] | -2.1 [-4.3, +0.1] |  |
| m1_probe_ans | method(gate1) | 62.1 | +2.2 [+0.0, +4.4] | +2.2 [+0.0, +4.4] | -3.6 [-6.1, -1.0] | 61.7 | +0.3 [-2.5, +3.1] | +0.3 [-2.5, +3.2] | -0.5 [-3.2, +2.3] |  |
| m2_probe_opt | method(gate1) | 66.9 | +7.0 [+4.2, +9.9] | +7.0 [+4.2, +9.9] | +1.3 [-1.4, +3.9] | 62.0 | +0.6 [-2.6, +3.9] | +0.6 [-2.9, +4.1] | +1.6 [-1.5, +4.7] |  |

- gate1_predictions: {"src": "/home/diversity_project/codemmlu/results/boost/gate/predictions.csv", "n": 953, "rows": "fold 0 (fit on folds 1-4)"}
- m4_knn_icl: {"src": "results/boost/gate2/qwen3/base/knn_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": 0.4068000018596649, "truncated": 0}
- b6_knnrand: {"src": "results/boost/gate2/qwen3/base/knnrand_dev.pt", "n": 953, "demo_dropped": 0, "demo_cos_median": null, "truncated": 0}
- m5_lora_aug: {"src": "results/boost/gate2/qwen3/lora_aug_s0/dev_logp_ckpt_100.npz", "n": 953, "selection": "fixed:ckpt_100", "n_train": 3622, "best_link": "ckpt_100", "init_vs_b0_agreement": 1.0}

## Gate-2 flags (descriptive; the decision is the user's)

beat_B12 = CI lower bound of Δ vs B12 on all E > 0; KNOW_gain = KNOW Δ vs B0 CI lower bound > 0 AND KNOW Δ vs B12 point > 0; for M4 also KNOW/all Δ vs knnrand reported above.

| method | qwen05 | qwen15 | qwen3 |
|---|---|---|---|
| m4_knn_icl | beat_B12=n KNOW_gain=n | beat_B12=n KNOW_gain=n | beat_B12=n KNOW_gain=Y |
| m5_lora_aug | beat_B12=Y KNOW_gain=Y | beat_B12=Y KNOW_gain=n | beat_B12=Y KNOW_gain=Y |
| m3_stack_norot | beat_B12=n KNOW_gain=Y | beat_B12=n KNOW_gain=n | beat_B12=n KNOW_gain=n |

