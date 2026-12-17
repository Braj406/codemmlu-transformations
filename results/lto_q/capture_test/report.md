# LTO capture comparison: where to read the latent (qwen15, variant e, k=4)

**VERDICT: WEAK** - within-q AUC 0.6009 >= 0.55 but selection - MV CI [-0.0060, +0.0303] does not exclude 0 from below

Rule (capture_test/RULE.json, pre-registered): GO if within-question AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if within-question AUC >= 0.55 but selection - MV CI includes 0; NO_GO if within-question AUC < 0.55. Controls: shuffled-within-question negative control on the primary pipeline; secondary positions are exploratory (multiple comparisons, 5 positions x 3 scorers) and cannot by themselves turn NO_GO into GO

Data: `results/lto_q/gen/qwen15/pool_e_m768_k4` + capture `results/lto_q/capture_test/qwen15_pool_e`, 6000 samples / 1500 questions (743 mixed), accuracy 51.6%. Capture parity re-check (full_mean vs saved latents): median cos 1.000000, min 0.9955, min-layer cos > 0.99 for 100.0% of samples. Stated-letter flags: {'ok': 4167, 'no_stated': 1833} (non-'ok' = last CoT token used).

CV: GroupKFold(5) by near-duplicate group x 5 seeds; GroupKFold(3) by near-duplicate group on outer-train only; metric within-question AUC; choice over the 15 (position x scorer) pairs (ties: position order ['full_mean', 'last_tok', 'last32_mean', 'stated_letter', 'readout'], then ['pca64_lr', 'pca64_dm_lr', 'lrm']); rank within outer test fold, mean over seeds. Bootstrap 2000. Wall time 44.8 min.

## Primary (inner-CV choice over position x scorer)

- within-question AUC: **0.601 [0.572, 0.629]** over 743 mixed questions (threshold 0.55)
- selection accuracy 56.0 [53.3, 58.5]%; selection - MV **+1.3 [-0.6, +3.0] pts**; selection - random +4.4 [+2.8, +5.9] pts; selection - CWV +1.6 [-0.5, +3.5] pts
- pooled AUC 0.763 [0.746, 0.780]
- inner choice counts (25 outer folds): full_mean/lrm 1, readout/lrm 10, stated_letter/lrm 13, stated_letter/pca64_lr 1

Reference, scale test (saved full_mean latents): NO_GO, within-q AUC 0.536 [0.510, 0.565], selection - MV -1.1 [-3.0, +0.8] pts.

## Baselines (question level, %)

| random | MV | CWV | oracle | B0 direct |
|---|---|---|---|---|
| 51.6 [49.6, 53.5] | 54.7 [52.3, 57.1] | 54.4 [51.9, 56.9] | 78.0 [75.8, 80.1] | 54.9 [52.3, 57.4] |

## Per position (secondary, exploratory: 5 positions x 3 scorers, no multiplicity correction)

| position / scorer | within-q AUC [CI] | select - MV pts [CI] | pooled AUC [CI] | inner scorer choice |
|---|---|---|---|---|
| full_mean / chosen | 0.526 [0.498, 0.552] | -2.2 [-4.0, -0.4] | 0.720 [0.701, 0.738] | lrm 10, pca64_dm_lr 1, pca64_lr 14 |
| full_mean / pca64_lr | 0.534 [0.508, 0.560] | -2.3 [-4.1, -0.5] | 0.720 [0.702, 0.738] |  |
| full_mean / pca64_dm_lr | 0.491 [0.465, 0.519] | -3.6 [-5.6, -1.8] | 0.501 [0.489, 0.513] |  |
| full_mean / lrm | 0.551 [0.525, 0.577] | -0.8 [-2.6, +1.0] | 0.711 [0.693, 0.730] |  |
| last_tok / chosen | 0.518 [0.492, 0.544] | -2.4 [-4.2, -0.6] | 0.702 [0.685, 0.720] | lrm 19, pca64_dm_lr 2, pca64_lr 4 |
| last_tok / pca64_lr | 0.519 [0.493, 0.546] | -1.7 [-3.4, +0.2] | 0.713 [0.695, 0.730] |  |
| last_tok / pca64_dm_lr | 0.498 [0.472, 0.524] | -3.6 [-5.4, -1.9] | 0.502 [0.490, 0.514] |  |
| last_tok / lrm | 0.538 [0.512, 0.564] | -2.0 [-3.9, -0.1] | 0.707 [0.689, 0.725] |  |
| last32_mean / chosen | 0.519 [0.493, 0.543] | -2.2 [-3.9, -0.5] | 0.709 [0.693, 0.726] | lrm 18, pca64_dm_lr 1, pca64_lr 6 |
| last32_mean / pca64_lr | 0.506 [0.480, 0.533] | -3.3 [-5.1, -1.5] | 0.715 [0.696, 0.733] |  |
| last32_mean / pca64_dm_lr | 0.495 [0.470, 0.520] | -3.9 [-5.7, -2.1] | 0.496 [0.485, 0.507] |  |
| last32_mean / lrm | 0.526 [0.500, 0.552] | -1.8 [-3.5, -0.0] | 0.701 [0.684, 0.718] |  |
| stated_letter / chosen | 0.578 [0.551, 0.605] | +0.1 [-1.7, +1.9] | 0.746 [0.729, 0.763] | lrm 22, pca64_lr 3 |
| stated_letter / pca64_lr | 0.536 [0.509, 0.563] | -1.6 [-3.5, +0.2] | 0.724 [0.705, 0.741] |  |
| stated_letter / pca64_dm_lr | 0.525 [0.500, 0.553] | -2.5 [-4.4, -0.6] | 0.511 [0.499, 0.524] |  |
| stated_letter / lrm | 0.586 [0.559, 0.613] | +0.6 [-1.3, +2.4] | 0.746 [0.729, 0.763] |  |
| readout / chosen | 0.597 [0.568, 0.625] | +1.3 [-0.4, +3.2] | 0.750 [0.733, 0.767] | lrm 23, pca64_dm_lr 2 |
| readout / pca64_lr | 0.536 [0.509, 0.563] | -2.1 [-3.9, -0.2] | 0.728 [0.710, 0.746] |  |
| readout / pca64_dm_lr | 0.535 [0.507, 0.563] | -2.2 [-4.0, -0.2] | 0.520 [0.507, 0.534] |  |
| readout / lrm | 0.605 [0.575, 0.633] | +1.3 [-0.6, +3.1] | 0.757 [0.739, 0.774] |  |

## Non-latent scorers

| scorer | within-q AUC [CI] | select - MV pts [CI] | pooled AUC [CI] |
|---|---|---|---|
| conf | 0.504 [0.477, 0.530] | -2.5 [-4.3, -0.5] | 0.615 [0.598, 0.631] |
| mean_tok_lp | 0.476 [0.451, 0.503] | -3.8 [-5.8, -1.9] | 0.444 [0.426, 0.462] |
| cot_len | 0.487 [0.461, 0.513] | -4.7 [-6.5, -2.7] | 0.362 [0.345, 0.379] |
| b0_conf | 0.500 [0.500, 0.500] | -3.1 [-4.2, -2.1] | 0.753 [0.734, 0.770] |

## Seed robustness (within-q AUC per seed)

| pipeline | per seed | mean | min |
|---|---|---|---|
| chosen | 0.571, 0.582, 0.558, 0.565, 0.553 | 0.566 | 0.553 |
| full_mean/chosen | 0.535, 0.514, 0.521, 0.521, 0.521 | 0.522 | 0.514 |
| last_tok/chosen | 0.529, 0.513, 0.538, 0.504, 0.527 | 0.522 | 0.504 |
| last32_mean/chosen | 0.519, 0.523, 0.522, 0.484, 0.518 | 0.513 | 0.484 |
| stated_letter/chosen | 0.560, 0.552, 0.558, 0.565, 0.579 | 0.563 | 0.552 |
| readout/chosen | 0.582, 0.580, 0.583, 0.567, 0.559 | 0.574 | 0.559 |

## Within-question AUC per subset

| subset | n q | chosen | full_mean/chosen | last_tok/chosen | last32_mean/chosen | stated_letter/chosen | readout/chosen | conf |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 390 | 0.615 [0.548, 0.680] | 0.540 [0.478, 0.602] | 0.532 [0.468, 0.597] | 0.564 [0.501, 0.623] | 0.602 [0.538, 0.667] | 0.577 [0.509, 0.641] | 0.508 [0.442, 0.572] |
| code_completion | 77 | 0.508 [0.391, 0.616] | 0.535 [0.429, 0.628] | 0.579 [0.475, 0.679] | 0.466 [0.373, 0.554] | 0.524 [0.420, 0.633] | 0.497 [0.398, 0.597] | 0.521 [0.431, 0.611] |
| code_repair | 24 | 0.657 [0.513, 0.789] | 0.377 [0.256, 0.502] | 0.625 [0.481, 0.767] | 0.444 [0.250, 0.656] | 0.574 [0.444, 0.706] | 0.644 [0.479, 0.798] | 0.519 [0.338, 0.696] |
| dbms_sql | 199 | 0.562 [0.478, 0.644] | 0.487 [0.409, 0.572] | 0.497 [0.415, 0.582] | 0.494 [0.409, 0.576] | 0.531 [0.447, 0.610] | 0.606 [0.518, 0.691] | 0.510 [0.428, 0.590] |
| execution_prediction | 181 | 0.620 [0.552, 0.685] | 0.470 [0.412, 0.529] | 0.517 [0.449, 0.585] | 0.504 [0.445, 0.568] | 0.636 [0.572, 0.697] | 0.610 [0.541, 0.676] | 0.548 [0.490, 0.606] |
| fill_in_the_middle | 131 | 0.840 [0.775, 0.898] | 0.553 [0.470, 0.633] | 0.536 [0.452, 0.620] | 0.585 [0.510, 0.658] | 0.718 [0.649, 0.787] | 0.881 [0.821, 0.935] | 0.455 [0.372, 0.539] |
| others | 75 | 0.437 [0.302, 0.568] | 0.561 [0.449, 0.673] | 0.502 [0.382, 0.619] | 0.565 [0.440, 0.685] | 0.498 [0.374, 0.620] | 0.374 [0.252, 0.500] | 0.507 [0.383, 0.633] |
| programming_syntax | 250 | 0.570 [0.501, 0.638] | 0.557 [0.494, 0.620] | 0.498 [0.427, 0.563] | 0.523 [0.457, 0.586] | 0.548 [0.477, 0.618] | 0.571 [0.503, 0.637] | 0.497 [0.436, 0.565] |
| software_principles | 173 | 0.535 [0.467, 0.610] | 0.556 [0.480, 0.633] | 0.481 [0.411, 0.555] | 0.462 [0.397, 0.528] | 0.494 [0.422, 0.572] | 0.535 [0.456, 0.610] | 0.478 [0.404, 0.549] |

## Inner CV per outer fold (best inner within-q AUC per position)

| seed | fold | full_mean | last_tok | last32_mean | stated_letter | readout | chosen | sec |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.533 | 0.532 | 0.511 | 0.597 | 0.570 | stated_letter/lrm | 1415.6 |
| 0 | 1 | 0.551 | 0.538 | 0.540 | 0.548 | 0.558 | readout/lrm | 1662.3 |
| 0 | 2 | 0.534 | 0.545 | 0.525 | 0.555 | 0.569 | readout/lrm | 1604.6 |
| 0 | 3 | 0.540 | 0.520 | 0.534 | 0.544 | 0.548 | readout/lrm | 1438.1 |
| 0 | 4 | 0.528 | 0.515 | 0.514 | 0.571 | 0.554 | stated_letter/lrm | 1526.2 |
| 1 | 0 | 0.526 | 0.543 | 0.539 | 0.553 | 0.567 | readout/lrm | 1620.5 |
| 1 | 1 | 0.509 | 0.545 | 0.500 | 0.586 | 0.554 | stated_letter/lrm | 1467.8 |
| 1 | 2 | 0.536 | 0.522 | 0.535 | 0.559 | 0.579 | readout/lrm | 1484.5 |
| 1 | 3 | 0.542 | 0.527 | 0.532 | 0.550 | 0.570 | readout/lrm | 1601.6 |
| 1 | 4 | 0.529 | 0.521 | 0.547 | 0.572 | 0.537 | stated_letter/lrm | 1521.3 |
| 2 | 0 | 0.532 | 0.524 | 0.520 | 0.569 | 0.549 | stated_letter/lrm | 1438.2 |
| 2 | 1 | 0.538 | 0.531 | 0.537 | 0.560 | 0.558 | stated_letter/lrm | 1608.3 |
| 2 | 2 | 0.548 | 0.543 | 0.537 | 0.571 | 0.568 | stated_letter/lrm | 1567.7 |
| 2 | 3 | 0.524 | 0.527 | 0.530 | 0.565 | 0.578 | readout/lrm | 1376.6 |
| 2 | 4 | 0.523 | 0.537 | 0.535 | 0.553 | 0.568 | readout/lrm | 1603.5 |
| 3 | 0 | 0.537 | 0.521 | 0.542 | 0.585 | 0.557 | stated_letter/lrm | 1616.3 |
| 3 | 1 | 0.541 | 0.519 | 0.537 | 0.565 | 0.563 | stated_letter/lrm | 1370.6 |
| 3 | 2 | 0.525 | 0.525 | 0.510 | 0.554 | 0.537 | stated_letter/lrm | 1537.2 |
| 3 | 3 | 0.551 | 0.540 | 0.515 | 0.563 | 0.557 | stated_letter/pca64_lr | 1553.0 |
| 3 | 4 | 0.545 | 0.532 | 0.525 | 0.563 | 0.558 | stated_letter/lrm | 1450.3 |
| 4 | 0 | 0.549 | 0.510 | 0.512 | 0.539 | 0.548 | full_mean/lrm | 1474.3 |
| 4 | 1 | 0.522 | 0.535 | 0.527 | 0.585 | 0.572 | stated_letter/lrm | 1497.3 |
| 4 | 2 | 0.523 | 0.520 | 0.526 | 0.543 | 0.571 | readout/lrm | 1537.4 |
| 4 | 3 | 0.547 | 0.551 | 0.515 | 0.565 | 0.608 | readout/lrm | 1352.1 |
| 4 | 4 | 0.544 | 0.528 | 0.525 | 0.564 | 0.549 | stated_letter/lrm | 1224.9 |

## Notes

- Positions (lq_capture.py): full_mean = mean over CoT tokens (reproduces the saved latents), last_tok = last CoT token, last32_mean = mean of the last 32 CoT tokens, stated_letter = token of the stated answer letter (last CoT token when there is none), readout = the forced ' (' position after the Kojima trigger.
- Scorers, CV, metrics, verdict thresholds: identical to lq_scale_analysis.py default mode (scale test). No learning curve in capture mode.
