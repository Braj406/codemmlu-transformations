# LTO scale test: latent correctness classifier (qwen15, variant e, k=4)

**VERDICT: NO_GO** - within-q AUC 0.5219 < 0.55 [NOT the official scale test: NEGATIVE CONTROL (latents shuffled within question)]

Rule (RULE.json, pre-registered): GO if within-question AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if within-question AUC >= 0.55 but selection - MV CI includes 0 -> report to user/Ravishka, no automatic go; NO_GO if within-question AUC < 0.55.

Data: `results/lto_q/gen/qwen15/pool_e_m768_k4`, 6000 samples / 1500 questions (items sha256 53aa68f55494), stage-2 accuracy 51.6 [49.6, 53.5]%, mixed-correctness questions 49.5% (743), all correct 28.5%, all wrong 22.0%; CoT median 112 tokens [p10 49, p90 297]; stop reasons answer 69.5%, cap 0.5%, eos 26.9%, loop 3.2%.

CV: GroupKFold(5) by near-duplicate group (each uid's samples always together; 1410 groups for 1500 uids) x 5 seeds; chosen scorer by GroupKFold(3) by near-duplicate group on outer-train only; metric within-question AUC; rank within outer test fold, mean over seeds. Bootstrap: 2000 question resamples. Wall time 10.8 min.

## Primary (chosen latent scorer pipeline)

- within-question AUC: **0.522 [0.497, 0.548]** over 743 mixed questions (threshold 0.55)
- selection accuracy: 52.7 [50.1, 55.1]%; selection - MV: **-2.0 [-3.8, -0.2] pts**; selection - random: +1.1 [-0.5, +2.8] pts; selection - conf-weighted vote: -1.7 [-3.7, +0.3] pts
- pooled AUC: 0.722 [0.704, 0.741]
- inner choice counts over the 25 outer folds: lrm 12, pca64_lr 13

## Baselines (question level, %)

| random pick | majority vote | conf-weighted vote | oracle | B0 direct | MV - random pts | CWV - MV pts |
|---|---|---|---|---|---|---|
| 51.6 [49.6, 53.5] | 54.7 [52.3, 57.1] | 54.4 [51.9, 56.9] | 78.0 [75.8, 80.1] | 54.9 [52.3, 57.4] | +3.1 [+2.1, +4.2] | -0.3 [-1.1, +0.4] |

## All scorers (secondary)

| scorer | pooled AUC [CI] | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] |
|---|---|---|---|---|---|
| chosen | 0.722 [0.704, 0.741] | 0.522 [0.497, 0.548] | 52.7 [50.1, 55.1] | -2.0 [-3.8, -0.2] | +1.1 [-0.5, +2.8] |
| pca64_lr | 0.721 [0.703, 0.739] | 0.506 [0.480, 0.532] | 52.2 [49.7, 54.7] | -2.5 [-4.3, -0.8] | +0.6 [-1.0, +2.2] |
| pca64_dm_lr | 0.490 [0.479, 0.501] | 0.469 [0.443, 0.494] | 49.9 [47.3, 52.4] | -4.8 [-6.6, -2.9] | -1.7 [-3.3, -0.0] |
| lrm | 0.702 [0.684, 0.721] | 0.522 [0.495, 0.549] | 52.3 [49.8, 54.7] | -2.5 [-4.4, -0.7] | +0.7 [-1.0, +2.2] |
| conf | 0.615 [0.598, 0.631] | 0.504 [0.477, 0.530] | 52.3 [49.7, 54.8] | -2.5 [-4.3, -0.5] | +0.7 [-1.0, +2.3] |
| mean_tok_lp | 0.444 [0.426, 0.462] | 0.476 [0.451, 0.503] | 50.9 [48.3, 53.5] | -3.8 [-5.8, -1.9] | -0.7 [-2.3, +1.0] |
| cot_len | 0.362 [0.345, 0.379] | 0.487 [0.461, 0.513] | 50.1 [47.6, 52.6] | -4.7 [-6.5, -2.7] | -1.5 [-3.1, +0.1] |
| b0_conf | 0.753 [0.734, 0.770] | 0.500 [0.500, 0.500] | 51.6 [49.6, 53.5] | -3.1 [-4.2, -2.1] | +0.0 [+0.0, +0.0] |

b0_conf is constant within a question: its within-q AUC is 0.5 and its selection equals random pick by construction.

## Seed robustness (no averaging over seeds; point estimates per seed)

| scorer | within-q AUC per seed | mean | min | select - MV pts per seed |
|---|---|---|---|---|
| chosen | 0.514, 0.491, 0.509, 0.492, 0.512 | 0.504 | 0.491 | -3.1, -3.5, -3.3, -3.3, -3.2 |
| pca64_lr | 0.504, 0.517, 0.500, 0.498, 0.515 | 0.507 | 0.498 | -3.0, -1.9, -2.5, -3.3, -2.2 |
| pca64_dm_lr | 0.486, 0.480, 0.464, 0.474, 0.472 | 0.475 | 0.464 | -4.2, -4.1, -5.1, -4.9, -4.5 |
| lrm | 0.503, 0.490, 0.515, 0.522, 0.507 | 0.508 | 0.490 | -3.8, -3.4, -3.2, -2.3, -3.4 |

## Learning curve (chosen pipeline re-run on nested subsamples of each outer-train fold)

| training questions | inner choice | chosen within-q AUC [CI] | chosen select - MV pts [CI] | pca64_lr wq-AUC | pca64_dm_lr wq-AUC | lrm wq-AUC |
|---|---|---|---|---|---|---|
| full(1200) | lrm 12, pca64_lr 13 | 0.522 [0.497, 0.548] | -2.0 [-3.8, -0.2] | 0.506 | 0.469 | 0.522 |

With 5-fold CV on all questions the largest training set is 4/5 of them; a 1,500-question training point is not reachable inside this CV.

## Within-question AUC per subset

| subset | n q | mixed q | chosen | pca64_lr | pca64_dm_lr | lrm | conf | mean_tok_lp |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 390 | 137 | 0.518 [0.450, 0.580] | 0.534 [0.473, 0.595] | 0.417 [0.362, 0.476] | 0.502 [0.440, 0.561] | 0.508 [0.442, 0.572] | 0.428 [0.364, 0.490] |
| code_completion | 77 | 52 | 0.562 [0.474, 0.655] | 0.501 [0.401, 0.595] | 0.495 [0.399, 0.595] | 0.575 [0.469, 0.683] | 0.521 [0.431, 0.611] | 0.423 [0.335, 0.512] |
| code_repair | 24 | 18 | 0.421 [0.265, 0.579] | 0.556 [0.395, 0.722] | 0.491 [0.356, 0.627] | 0.366 [0.230, 0.505] | 0.519 [0.338, 0.696] | 0.727 [0.557, 0.889] |
| dbms_sql | 199 | 77 | 0.563 [0.484, 0.639] | 0.474 [0.397, 0.550] | 0.511 [0.432, 0.593] | 0.616 [0.541, 0.687] | 0.510 [0.428, 0.590] | 0.407 [0.333, 0.484] |
| execution_prediction | 181 | 121 | 0.510 [0.446, 0.574] | 0.506 [0.446, 0.566] | 0.444 [0.384, 0.508] | 0.463 [0.403, 0.526] | 0.548 [0.490, 0.606] | 0.491 [0.431, 0.553] |
| fill_in_the_middle | 131 | 80 | 0.523 [0.441, 0.605] | 0.547 [0.464, 0.624] | 0.554 [0.473, 0.632] | 0.536 [0.454, 0.617] | 0.455 [0.372, 0.539] | 0.483 [0.405, 0.564] |
| others | 75 | 37 | 0.514 [0.410, 0.615] | 0.514 [0.388, 0.640] | 0.432 [0.312, 0.564] | 0.482 [0.362, 0.601] | 0.507 [0.383, 0.633] | 0.405 [0.300, 0.518] |
| programming_syntax | 250 | 122 | 0.495 [0.437, 0.557] | 0.459 [0.394, 0.525] | 0.482 [0.417, 0.551] | 0.563 [0.501, 0.624] | 0.497 [0.436, 0.565] | 0.534 [0.467, 0.600] |
| software_principles | 173 | 99 | 0.542 [0.469, 0.615] | 0.505 [0.436, 0.575] | 0.449 [0.375, 0.521] | 0.497 [0.422, 0.569] | 0.478 [0.404, 0.549] | 0.513 [0.441, 0.585] |

## Inner CV per outer fold (within-q AUC on outer-train inner out-of-fold scores)

| seed | fold | pca64_lr | pca64_dm_lr | lrm | chosen | sec |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.517 | 0.470 | 0.516 | pca64_lr | 286.1 |
| 0 | 1 | 0.518 | 0.454 | 0.520 | lrm | 323.6 |
| 0 | 2 | 0.505 | 0.482 | 0.527 | lrm | 324.6 |
| 0 | 3 | 0.513 | 0.459 | 0.504 | pca64_lr | 280.7 |
| 0 | 4 | 0.518 | 0.487 | 0.535 | lrm | 277.2 |
| 1 | 0 | 0.496 | 0.476 | 0.496 | pca64_lr | 278.6 |
| 1 | 1 | 0.529 | 0.501 | 0.505 | pca64_lr | 279.7 |
| 1 | 2 | 0.492 | 0.463 | 0.521 | lrm | 273.5 |
| 1 | 3 | 0.520 | 0.483 | 0.483 | pca64_lr | 326.7 |
| 1 | 4 | 0.502 | 0.485 | 0.520 | lrm | 323.8 |
| 2 | 0 | 0.511 | 0.504 | 0.529 | lrm | 323.6 |
| 2 | 1 | 0.500 | 0.491 | 0.509 | lrm | 320.7 |
| 2 | 2 | 0.488 | 0.477 | 0.486 | pca64_lr | 285.4 |
| 2 | 3 | 0.502 | 0.473 | 0.531 | lrm | 322.0 |
| 2 | 4 | 0.510 | 0.489 | 0.523 | lrm | 320.8 |
| 3 | 0 | 0.529 | 0.475 | 0.497 | pca64_lr | 322.2 |
| 3 | 1 | 0.498 | 0.485 | 0.512 | lrm | 267.0 |
| 3 | 2 | 0.532 | 0.489 | 0.517 | pca64_lr | 270.8 |
| 3 | 3 | 0.521 | 0.480 | 0.494 | pca64_lr | 271.7 |
| 3 | 4 | 0.501 | 0.465 | 0.500 | pca64_lr | 271.7 |
| 4 | 0 | 0.504 | 0.477 | 0.477 | pca64_lr | 271.7 |
| 4 | 1 | 0.507 | 0.462 | 0.518 | lrm | 268.7 |
| 4 | 2 | 0.515 | 0.483 | 0.492 | pca64_lr | 275.9 |
| 4 | 3 | 0.520 | 0.471 | 0.506 | pca64_lr | 218.3 |
| 4 | 4 | 0.497 | 0.486 | 0.522 | lrm | 217.6 |

## Notes

- LRM (CPU-sized deviation from lto/lto_analyze.py's paper config): standardise per (layer, dim) on the training fold, linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP, BCE; AdamW lr 0.001, wd 0.01, batch 64, 10 epochs.
- PCA probes: StandardScaler -> PCA-64 -> logistic regression (balanced; C by inner grouped 3-fold CV, pooled AUC); demeaned variant subtracts each question's mean latent over its 4 samples (no labels; available at test time).
- Selection = top-scored of the 4 samples (ties: expectation); MV / conf-weighted vote ties: expectation over tied letters; within-q AUC = pairwise AUC averaged over questions with mixed correctness.
- Out-of-fold scores are rank-normalised within each outer test fold (scorer choice can differ between folds) and averaged over seeds; per-seed results above show the effect of that averaging.
