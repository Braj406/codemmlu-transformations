# LTO capture comparison: where to read the latent (qwen15, variant e, k=4)

**VERDICT: NO_GO** - within-q AUC 0.4755 < 0.55 [NOT the official capture test: NEGATIVE CONTROL (latents shuffled within question)]

Rule (capture_test/RULE.json, pre-registered): GO if within-question AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if within-question AUC >= 0.55 but selection - MV CI includes 0; NO_GO if within-question AUC < 0.55. Controls: shuffled-within-question negative control on the primary pipeline; secondary positions are exploratory (multiple comparisons, 5 positions x 3 scorers) and cannot by themselves turn NO_GO into GO

Data: `results/lto_q/gen/qwen15/pool_e_m768_k4` + capture `results/lto_q/capture_test/qwen15_pool_e`, 6000 samples / 1500 questions (743 mixed), accuracy 51.6%. Capture parity re-check (full_mean vs saved latents): median cos 1.000000, min 0.9955, min-layer cos > 0.99 for 100.0% of samples. Stated-letter flags: {'ok': 4167, 'no_stated': 1833} (non-'ok' = last CoT token used).

CV: GroupKFold(5) by near-duplicate group x 5 seeds; GroupKFold(3) by near-duplicate group on outer-train only; metric within-question AUC; choice over the 15 (position x scorer) pairs (ties: position order ['full_mean', 'last_tok', 'last32_mean', 'stated_letter', 'readout'], then ['pca64_lr', 'pca64_dm_lr', 'lrm']); rank within outer test fold, mean over seeds. Bootstrap 2000. Wall time 44.4 min.

**Negative control**: chosen within-q AUC 0.476 [0.449, 0.501]; CI contains 0.5: True

## Primary (inner-CV choice over position x scorer)

- within-question AUC: **0.476 [0.449, 0.501]** over 743 mixed questions (threshold 0.55)
- selection accuracy 51.1 [48.5, 53.6]%; selection - MV **-3.6 [-5.5, -1.8] pts**; selection - random -0.5 [-2.1, +1.0] pts; selection - CWV -3.3 [-5.3, -1.3] pts
- pooled AUC 0.724 [0.706, 0.742]
- inner choice counts (25 outer folds): full_mean/lrm 9, full_mean/pca64_lr 4, last32_mean/lrm 1, last_tok/lrm 4, last_tok/pca64_lr 2, readout/lrm 2, readout/pca64_lr 1, stated_letter/pca64_lr 2

Reference, scale test (saved full_mean latents): NO_GO, within-q AUC 0.536 [0.510, 0.565], selection - MV -1.1 [-3.0, +0.8] pts.

## Baselines (question level, %)

| random | MV | CWV | oracle | B0 direct |
|---|---|---|---|---|
| 51.6 [49.6, 53.5] | 54.7 [52.3, 57.1] | 54.4 [51.9, 56.9] | 78.0 [75.8, 80.1] | 54.9 [52.3, 57.4] |

## Per position (secondary, exploratory: 5 positions x 3 scorers, no multiplicity correction)

| position / scorer | within-q AUC [CI] | select - MV pts [CI] | pooled AUC [CI] | inner scorer choice |
|---|---|---|---|---|
| full_mean / chosen | 0.505 [0.479, 0.532] | -3.2 [-5.1, -1.2] | 0.718 [0.700, 0.737] | lrm 14, pca64_lr 11 |
| full_mean / pca64_lr | 0.505 [0.479, 0.532] | -2.5 [-4.3, -0.8] | 0.721 [0.703, 0.739] |  |
| full_mean / pca64_dm_lr | 0.469 [0.443, 0.494] | -4.8 [-6.6, -2.9] | 0.490 [0.479, 0.501] |  |
| full_mean / lrm | 0.498 [0.471, 0.524] | -3.1 [-5.0, -1.2] | 0.702 [0.684, 0.721] |  |
| last_tok / chosen | 0.484 [0.458, 0.510] | -3.9 [-5.8, -1.8] | 0.703 [0.684, 0.721] | lrm 13, pca64_dm_lr 2, pca64_lr 10 |
| last_tok / pca64_lr | 0.505 [0.477, 0.531] | -2.8 [-4.7, -0.7] | 0.708 [0.690, 0.726] |  |
| last_tok / pca64_dm_lr | 0.478 [0.452, 0.504] | -4.0 [-5.9, -2.0] | 0.478 [0.467, 0.490] |  |
| last_tok / lrm | 0.496 [0.471, 0.523] | -3.0 [-5.0, -1.1] | 0.702 [0.684, 0.720] |  |
| last32_mean / chosen | 0.489 [0.462, 0.513] | -3.3 [-5.4, -1.4] | 0.686 [0.669, 0.703] | lrm 15, pca64_dm_lr 4, pca64_lr 6 |
| last32_mean / pca64_lr | 0.494 [0.468, 0.520] | -4.4 [-6.2, -2.4] | 0.714 [0.696, 0.732] |  |
| last32_mean / pca64_dm_lr | 0.466 [0.440, 0.492] | -4.2 [-6.2, -2.1] | 0.493 [0.482, 0.504] |  |
| last32_mean / lrm | 0.486 [0.461, 0.513] | -4.1 [-6.1, -2.2] | 0.691 [0.673, 0.709] |  |
| stated_letter / chosen | 0.496 [0.470, 0.523] | -3.5 [-5.4, -1.4] | 0.713 [0.696, 0.732] | lrm 5, pca64_dm_lr 2, pca64_lr 18 |
| stated_letter / pca64_lr | 0.505 [0.479, 0.532] | -2.9 [-4.9, -1.0] | 0.716 [0.698, 0.734] |  |
| stated_letter / pca64_dm_lr | 0.477 [0.451, 0.505] | -3.5 [-5.3, -1.4] | 0.486 [0.474, 0.497] |  |
| stated_letter / lrm | 0.468 [0.442, 0.494] | -5.0 [-7.0, -2.9] | 0.711 [0.693, 0.730] |  |
| readout / chosen | 0.502 [0.474, 0.528] | -2.8 [-4.8, -0.8] | 0.711 [0.694, 0.729] | lrm 11, pca64_dm_lr 5, pca64_lr 9 |
| readout / pca64_lr | 0.500 [0.474, 0.526] | -2.3 [-4.3, -0.5] | 0.723 [0.705, 0.741] |  |
| readout / pca64_dm_lr | 0.504 [0.479, 0.529] | -3.9 [-5.9, -2.0] | 0.500 [0.489, 0.511] |  |
| readout / lrm | 0.502 [0.477, 0.528] | -3.0 [-4.9, -1.1] | 0.727 [0.709, 0.746] |  |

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
| chosen | 0.507, 0.474, 0.492, 0.478, 0.501 | 0.491 | 0.474 |
| full_mean/chosen | 0.514, 0.481, 0.508, 0.488, 0.515 | 0.501 | 0.481 |
| last_tok/chosen | 0.502, 0.492, 0.484, 0.515, 0.488 | 0.497 | 0.484 |
| last32_mean/chosen | 0.490, 0.470, 0.488, 0.501, 0.485 | 0.487 | 0.470 |
| stated_letter/chosen | 0.497, 0.501, 0.501, 0.491, 0.496 | 0.497 | 0.491 |
| readout/chosen | 0.498, 0.491, 0.507, 0.507, 0.495 | 0.500 | 0.491 |

## Within-question AUC per subset

| subset | n q | chosen | full_mean/chosen | last_tok/chosen | last32_mean/chosen | stated_letter/chosen | readout/chosen | conf |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 390 | 0.454 [0.394, 0.515] | 0.479 [0.419, 0.536] | 0.495 [0.429, 0.558] | 0.480 [0.418, 0.539] | 0.467 [0.410, 0.526] | 0.499 [0.438, 0.562] | 0.508 [0.442, 0.572] |
| code_completion | 77 | 0.561 [0.469, 0.659] | 0.582 [0.489, 0.678] | 0.462 [0.359, 0.570] | 0.494 [0.394, 0.590] | 0.482 [0.377, 0.585] | 0.465 [0.365, 0.562] | 0.521 [0.431, 0.611] |
| code_repair | 24 | 0.384 [0.240, 0.525] | 0.407 [0.263, 0.554] | 0.389 [0.215, 0.566] | 0.597 [0.434, 0.746] | 0.495 [0.338, 0.655] | 0.426 [0.289, 0.560] | 0.519 [0.338, 0.696] |
| dbms_sql | 199 | 0.460 [0.377, 0.548] | 0.523 [0.440, 0.607] | 0.456 [0.376, 0.539] | 0.502 [0.429, 0.583] | 0.516 [0.434, 0.608] | 0.551 [0.477, 0.628] | 0.510 [0.428, 0.590] |
| execution_prediction | 181 | 0.417 [0.359, 0.477] | 0.501 [0.433, 0.569] | 0.472 [0.409, 0.537] | 0.503 [0.439, 0.569] | 0.488 [0.422, 0.556] | 0.451 [0.389, 0.512] | 0.548 [0.490, 0.606] |
| fill_in_the_middle | 131 | 0.551 [0.477, 0.624] | 0.571 [0.489, 0.650] | 0.523 [0.442, 0.605] | 0.528 [0.446, 0.618] | 0.485 [0.406, 0.568] | 0.535 [0.459, 0.617] | 0.455 [0.372, 0.539] |
| others | 75 | 0.480 [0.362, 0.596] | 0.507 [0.392, 0.627] | 0.435 [0.329, 0.547] | 0.507 [0.376, 0.632] | 0.464 [0.361, 0.571] | 0.527 [0.406, 0.653] | 0.507 [0.383, 0.633] |
| programming_syntax | 250 | 0.485 [0.425, 0.545] | 0.462 [0.405, 0.522] | 0.498 [0.435, 0.565] | 0.474 [0.409, 0.537] | 0.514 [0.448, 0.575] | 0.506 [0.443, 0.572] | 0.497 [0.436, 0.565] |
| software_principles | 173 | 0.487 [0.416, 0.557] | 0.511 [0.439, 0.580] | 0.504 [0.438, 0.573] | 0.429 [0.369, 0.493] | 0.533 [0.465, 0.604] | 0.526 [0.450, 0.600] | 0.478 [0.404, 0.549] |

## Inner CV per outer fold (best inner within-q AUC per position)

| seed | fold | full_mean | last_tok | last32_mean | stated_letter | readout | chosen | sec |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.517 | 0.528 | 0.515 | 0.518 | 0.519 | last_tok/pca64_lr | 1563.0 |
| 0 | 1 | 0.520 | 0.513 | 0.513 | 0.501 | 0.498 | full_mean/lrm | 1594.2 |
| 0 | 2 | 0.513 | 0.514 | 0.509 | 0.521 | 0.515 | stated_letter/pca64_lr | 1502.2 |
| 0 | 3 | 0.513 | 0.503 | 0.495 | 0.505 | 0.518 | readout/lrm | 1423.3 |
| 0 | 4 | 0.521 | 0.513 | 0.503 | 0.505 | 0.519 | full_mean/lrm | 1518.2 |
| 1 | 0 | 0.506 | 0.505 | 0.491 | 0.495 | 0.503 | full_mean/lrm | 1609.7 |
| 1 | 1 | 0.528 | 0.512 | 0.501 | 0.521 | 0.516 | full_mean/pca64_lr | 1492.5 |
| 1 | 2 | 0.505 | 0.508 | 0.511 | 0.499 | 0.480 | last32_mean/lrm | 1434.7 |
| 1 | 3 | 0.520 | 0.510 | 0.497 | 0.510 | 0.506 | full_mean/pca64_lr | 1566.6 |
| 1 | 4 | 0.529 | 0.499 | 0.502 | 0.505 | 0.505 | full_mean/lrm | 1524.3 |
| 2 | 0 | 0.511 | 0.516 | 0.509 | 0.507 | 0.509 | last_tok/lrm | 1398.6 |
| 2 | 1 | 0.509 | 0.519 | 0.502 | 0.503 | 0.491 | last_tok/lrm | 1570.8 |
| 2 | 2 | 0.509 | 0.533 | 0.507 | 0.518 | 0.527 | last_tok/pca64_lr | 1558.2 |
| 2 | 3 | 0.514 | 0.485 | 0.506 | 0.501 | 0.511 | full_mean/lrm | 1397.9 |
| 2 | 4 | 0.514 | 0.494 | 0.503 | 0.503 | 0.504 | full_mean/lrm | 1536.6 |
| 3 | 0 | 0.529 | 0.520 | 0.482 | 0.492 | 0.518 | full_mean/pca64_lr | 1578.6 |
| 3 | 1 | 0.531 | 0.502 | 0.516 | 0.517 | 0.504 | full_mean/lrm | 1401.2 |
| 3 | 2 | 0.532 | 0.544 | 0.518 | 0.504 | 0.519 | last_tok/lrm | 1494.7 |
| 3 | 3 | 0.521 | 0.503 | 0.490 | 0.495 | 0.509 | full_mean/pca64_lr | 1593.6 |
| 3 | 4 | 0.501 | 0.505 | 0.506 | 0.514 | 0.520 | readout/lrm | 1447.6 |
| 4 | 0 | 0.504 | 0.517 | 0.509 | 0.495 | 0.511 | last_tok/lrm | 1461.9 |
| 4 | 1 | 0.519 | 0.510 | 0.487 | 0.505 | 0.515 | full_mean/lrm | 1498.0 |
| 4 | 2 | 0.516 | 0.520 | 0.515 | 0.508 | 0.529 | readout/pca64_lr | 1461.8 |
| 4 | 3 | 0.521 | 0.514 | 0.509 | 0.521 | 0.506 | stated_letter/pca64_lr | 1425.1 |
| 4 | 4 | 0.529 | 0.501 | 0.491 | 0.504 | 0.495 | full_mean/lrm | 1218.5 |

## Notes

- Positions (lq_capture.py): full_mean = mean over CoT tokens (reproduces the saved latents), last_tok = last CoT token, last32_mean = mean of the last 32 CoT tokens, stated_letter = token of the stated answer letter (last CoT token when there is none), readout = the forced ' (' position after the Kojima trigger.
- Scorers, CV, metrics, verdict thresholds: identical to lq_scale_analysis.py default mode (scale test). No learning curve in capture mode.
