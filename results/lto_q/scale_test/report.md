# LTO scale test: latent correctness classifier (qwen15, variant e, k=4)

**VERDICT: NO_GO** - within-q AUC 0.5365 < 0.55

Rule (RULE.json, pre-registered): GO if within-question AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if within-question AUC >= 0.55 but selection - MV CI includes 0 -> report to user/Ravishka, no automatic go; NO_GO if within-question AUC < 0.55.

Data: `results/lto_q/gen/qwen15/pool_e_m768_k4`, 6000 samples / 1500 questions (items sha256 53aa68f55494), stage-2 accuracy 51.6 [49.6, 53.5]%, mixed-correctness questions 49.5% (743), all correct 28.5%, all wrong 22.0%; CoT median 112 tokens [p10 49, p90 297]; stop reasons answer 69.5%, cap 0.5%, eos 26.9%, loop 3.2%.

CV: GroupKFold(5) by near-duplicate group (each uid's samples always together; 1410 groups for 1500 uids) x 5 seeds; chosen scorer by GroupKFold(3) by near-duplicate group on outer-train only; metric within-question AUC; rank within outer test fold, mean over seeds. Bootstrap: 2000 question resamples. Wall time 21.6 min.

## Primary (chosen latent scorer pipeline)

- within-question AUC: **0.536 [0.510, 0.565]** over 743 mixed questions (threshold 0.55)
- selection accuracy: 53.6 [51.1, 56.1]%; selection - MV: **-1.1 [-3.0, +0.8] pts**; selection - random: +2.0 [+0.5, +3.8] pts; selection - conf-weighted vote: -0.8 [-2.7, +1.2] pts
- pooled AUC: 0.721 [0.703, 0.739]
- inner choice counts over the 25 outer folds: lrm 11, pca64_dm_lr 1, pca64_lr 13

## Baselines (question level, %)

| random pick | majority vote | conf-weighted vote | oracle | B0 direct | MV - random pts | CWV - MV pts |
|---|---|---|---|---|---|---|
| 51.6 [49.6, 53.5] | 54.7 [52.3, 57.1] | 54.4 [51.9, 56.9] | 78.0 [75.8, 80.1] | 54.9 [52.3, 57.4] | +3.1 [+2.1, +4.2] | -0.3 [-1.1, +0.4] |

## All scorers (secondary)

| scorer | pooled AUC [CI] | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] |
|---|---|---|---|---|---|
| chosen | 0.721 [0.703, 0.739] | 0.536 [0.510, 0.565] | 53.6 [51.1, 56.1] | -1.1 [-3.0, +0.8] | +2.0 [+0.5, +3.8] |
| pca64_lr | 0.720 [0.702, 0.738] | 0.534 [0.508, 0.560] | 52.6 [50.0, 55.1] | -2.1 [-4.0, -0.4] | +1.0 [-0.6, +2.5] |
| pca64_dm_lr | 0.501 [0.489, 0.513] | 0.492 [0.466, 0.519] | 51.2 [48.7, 53.7] | -3.5 [-5.4, -1.6] | -0.4 [-1.9, +1.3] |
| lrm | 0.709 [0.691, 0.727] | 0.554 [0.526, 0.580] | 54.2 [51.7, 56.5] | -0.5 [-2.5, +1.4] | +2.6 [+0.9, +4.2] |
| conf | 0.615 [0.598, 0.631] | 0.504 [0.477, 0.530] | 52.3 [49.7, 54.8] | -2.5 [-4.3, -0.5] | +0.7 [-1.0, +2.3] |
| mean_tok_lp | 0.444 [0.426, 0.462] | 0.476 [0.451, 0.503] | 50.9 [48.3, 53.5] | -3.8 [-5.8, -1.9] | -0.7 [-2.3, +1.0] |
| cot_len | 0.362 [0.345, 0.379] | 0.487 [0.461, 0.513] | 50.1 [47.6, 52.6] | -4.7 [-6.5, -2.7] | -1.5 [-3.1, +0.1] |
| b0_conf | 0.753 [0.734, 0.770] | 0.500 [0.500, 0.500] | 51.6 [49.6, 53.5] | -3.1 [-4.2, -2.1] | +0.0 [+0.0, +0.0] |

b0_conf is constant within a question: its within-q AUC is 0.5 and its selection equals random pick by construction.

## Seed robustness (no averaging over seeds; point estimates per seed)

| scorer | within-q AUC per seed | mean | min | select - MV pts per seed |
|---|---|---|---|---|
| chosen | 0.545, 0.506, 0.519, 0.539, 0.522 | 0.526 | 0.506 | -0.7, -2.7, -2.2, -1.2, -1.8 |
| pca64_lr | 0.538, 0.524, 0.528, 0.525, 0.533 | 0.529 | 0.524 | -2.1, -2.4, -2.1, -1.9, -1.6 |
| pca64_dm_lr | 0.497, 0.508, 0.493, 0.489, 0.491 | 0.496 | 0.489 | -2.7, -2.6, -3.5, -3.8, -2.9 |
| lrm | 0.537, 0.529, 0.527, 0.542, 0.519 | 0.531 | 0.519 | -1.1, -1.1, -1.6, -1.0, -1.8 |

## Learning curve (chosen pipeline re-run on nested subsamples of each outer-train fold)

| training questions | inner choice | chosen within-q AUC [CI] | chosen select - MV pts [CI] | pca64_lr wq-AUC | pca64_dm_lr wq-AUC | lrm wq-AUC |
|---|---|---|---|---|---|---|
| 250 | lrm 7, pca64_dm_lr 2, pca64_lr 16 | 0.528 [0.501, 0.554] | -1.9 [-3.7, +0.1] | 0.529 | 0.510 | 0.538 |
| 500 | lrm 11, pca64_dm_lr 4, pca64_lr 10 | 0.539 [0.513, 0.565] | -0.5 [-2.4, +1.2] | 0.538 | 0.497 | 0.533 |
| 1000 | lrm 11, pca64_lr 14 | 0.539 [0.513, 0.564] | -1.4 [-3.3, +0.4] | 0.534 | 0.499 | 0.539 |
| full(1200) | lrm 11, pca64_dm_lr 1, pca64_lr 13 | 0.536 [0.510, 0.565] | -1.1 [-3.0, +0.8] | 0.534 | 0.492 | 0.554 |

With 5-fold CV on all questions the largest training set is 4/5 of them; a 1,500-question training point is not reachable inside this CV.

## Within-question AUC per subset

| subset | n q | mixed q | chosen | pca64_lr | pca64_dm_lr | lrm | conf | mean_tok_lp |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 390 | 137 | 0.536 [0.475, 0.598] | 0.507 [0.447, 0.570] | 0.482 [0.422, 0.539] | 0.622 [0.561, 0.678] | 0.508 [0.442, 0.572] | 0.428 [0.364, 0.490] |
| code_completion | 77 | 52 | 0.532 [0.425, 0.635] | 0.559 [0.448, 0.659] | 0.538 [0.436, 0.639] | 0.551 [0.445, 0.660] | 0.521 [0.431, 0.611] | 0.423 [0.335, 0.512] |
| code_repair | 24 | 18 | 0.468 [0.317, 0.621] | 0.519 [0.412, 0.630] | 0.449 [0.302, 0.607] | 0.542 [0.354, 0.731] | 0.519 [0.338, 0.696] | 0.727 [0.557, 0.889] |
| dbms_sql | 199 | 77 | 0.492 [0.414, 0.575] | 0.496 [0.417, 0.575] | 0.468 [0.388, 0.551] | 0.501 [0.423, 0.585] | 0.510 [0.428, 0.590] | 0.407 [0.333, 0.484] |
| execution_prediction | 181 | 121 | 0.514 [0.453, 0.575] | 0.468 [0.404, 0.527] | 0.441 [0.373, 0.505] | 0.548 [0.482, 0.618] | 0.548 [0.490, 0.606] | 0.491 [0.431, 0.553] |
| fill_in_the_middle | 131 | 80 | 0.575 [0.497, 0.653] | 0.550 [0.463, 0.639] | 0.547 [0.468, 0.625] | 0.614 [0.536, 0.690] | 0.455 [0.372, 0.539] | 0.483 [0.405, 0.564] |
| others | 75 | 37 | 0.617 [0.498, 0.729] | 0.604 [0.509, 0.694] | 0.466 [0.358, 0.574] | 0.491 [0.370, 0.605] | 0.507 [0.383, 0.633] | 0.405 [0.300, 0.518] |
| programming_syntax | 250 | 122 | 0.584 [0.519, 0.647] | 0.560 [0.495, 0.626] | 0.508 [0.440, 0.575] | 0.548 [0.488, 0.612] | 0.497 [0.436, 0.565] | 0.534 [0.467, 0.600] |
| software_principles | 173 | 99 | 0.494 [0.425, 0.564] | 0.599 [0.532, 0.668] | 0.518 [0.445, 0.590] | 0.493 [0.424, 0.565] | 0.478 [0.404, 0.549] | 0.513 [0.441, 0.585] |

## Inner CV per outer fold (within-q AUC on outer-train inner out-of-fold scores)

| seed | fold | pca64_lr | pca64_dm_lr | lrm | chosen | sec |
|---|---|---|---|---|---|---|
| 0 | 0 | 0.510 | 0.472 | 0.514 | lrm | 273.0 |
| 0 | 1 | 0.551 | 0.502 | 0.538 | pca64_lr | 286.9 |
| 0 | 2 | 0.535 | 0.513 | 0.536 | lrm | 338.8 |
| 0 | 3 | 0.542 | 0.512 | 0.535 | pca64_lr | 341.1 |
| 0 | 4 | 0.529 | 0.485 | 0.518 | pca64_lr | 270.3 |
| 1 | 0 | 0.510 | 0.486 | 0.539 | lrm | 276.7 |
| 1 | 1 | 0.507 | 0.509 | 0.497 | pca64_dm_lr | 336.5 |
| 1 | 2 | 0.536 | 0.503 | 0.532 | pca64_lr | 339.3 |
| 1 | 3 | 0.542 | 0.497 | 0.529 | pca64_lr | 268.8 |
| 1 | 4 | 0.529 | 0.475 | 0.555 | lrm | 273.7 |
| 2 | 0 | 0.509 | 0.477 | 0.524 | lrm | 337.8 |
| 2 | 1 | 0.537 | 0.494 | 0.492 | pca64_lr | 339.1 |
| 2 | 2 | 0.548 | 0.489 | 0.531 | pca64_lr | 336.5 |
| 2 | 3 | 0.523 | 0.523 | 0.544 | lrm | 335.3 |
| 2 | 4 | 0.524 | 0.509 | 0.513 | pca64_lr | 335.2 |
| 3 | 0 | 0.526 | 0.512 | 0.530 | lrm | 336.8 |
| 3 | 1 | 0.542 | 0.509 | 0.544 | lrm | 265.0 |
| 3 | 2 | 0.525 | 0.491 | 0.530 | lrm | 266.6 |
| 3 | 3 | 0.521 | 0.529 | 0.548 | lrm | 266.5 |
| 3 | 4 | 0.545 | 0.503 | 0.522 | pca64_lr | 265.2 |
| 4 | 0 | 0.530 | 0.505 | 0.519 | pca64_lr | 272.0 |
| 4 | 1 | 0.522 | 0.493 | 0.519 | pca64_lr | 282.5 |
| 4 | 2 | 0.520 | 0.497 | 0.526 | lrm | 327.8 |
| 4 | 3 | 0.548 | 0.483 | 0.525 | pca64_lr | 327.5 |
| 4 | 4 | 0.544 | 0.503 | 0.524 | pca64_lr | 326.0 |

## Notes

- LRM (CPU-sized deviation from lto/lto_analyze.py's paper config): standardise per (layer, dim) on the training fold, linear 1536 -> 128, sinusoidal positions over the 28 layers, 2-layer Transformer encoder (4 heads, FF 256, dropout 0.1), mean pool, 2-layer ReLU MLP, BCE; AdamW lr 0.001, wd 0.01, batch 64, 10 epochs.
- PCA probes: StandardScaler -> PCA-64 -> logistic regression (balanced; C by inner grouped 3-fold CV, pooled AUC); demeaned variant subtracts each question's mean latent over its 4 samples (no labels; available at test time).
- Selection = top-scored of the 4 samples (ties: expectation); MV / conf-weighted vote ties: expectation over tied letters; within-q AUC = pairwise AUC averaged over questions with mixed correctness.
- Out-of-fold scores are rank-normalised within each outer test fold (scorer choice can differ between folds) and averaged over seeds; per-seed results above show the effect of that averaging.
