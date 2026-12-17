# Step-1b re-pilot: forced short real reasoning (TRAIN pilot items only)

**Choice (pre-set rule, decided on qwen15 Stage A): variant (e), flag OK.**

Rule: (fixed in this docstring and in lto_q/queue_step1b.sh before any step-1b data existed; copied verbatim into choice.json). Applied to the qwen15 Stage-A runs b, c, d, e (same 90 items, k=4, max_new 768): real reasoning (per sample) = cot_len > 16 tokens AND not "answer_only" under the profile analyst's split rule (reasoning_analysis.classify: <= 3 words before the first "(the) (correct) answer is"; a text without that phrase is judged on all its words) eligible iff real-reasoning share >= 60% AND cap-hit rate (stop_reason == cap at 768) <= 5% AND loop rate (stop_reason == loop) <= 5% AND stage-2 accuracy (forced readout, mean over samples) >= stage-2 accuracy of variant b - 3 points (same items) choice among eligible variants: the highest fraction of questions with mixed correctness across their 4 samples; tie -> higher stage-2 accuracy; remaining tie -> alphabetical order. If none is eligible: b, flagged NONE_ELIGIBLE. (b itself is a candidate if it meets the rule.) Thresholds compared with a 1e-9 float tolerance.

| variant | real reasoning % | cap-hit % | loop % | stage-2 acc % | vs b (pts) | mixed q % | eligible |
|---|---|---|---|---|---|---|---|
| b | 27.8 | 0.0 | 1.9 | 36.9 | +0.0 | 48.9 | no ['real_reasoning'] |
| c | 99.7 | 0.3 | 11.9 | 38.9 | +1.9 | 56.7 | no ['loop'] |
| d | 90.6 | 0.3 | 2.8 | 43.1 | +6.1 | 45.6 | yes  |
| e | 100.0 | 1.1 | 5.0 | 39.7 | +2.8 | 57.8 | yes  |

90 items; new runs k=4, max_new 768 (unless the run tag says otherwise); `*_old` = step-1 runs (k=2, max_new 1024) on the same items, for reference (their cap-hit is at 1024).

## Reasoning and accuracy

| model/variant | n | real % | answer-only % | early commit % | CoT median [p10, p90] | cap % | loop % | stated % | stage-2 acc % [CI] | B0 % | acc - B0 pts [CI] | acc - b pts [CI] | MV % | oracle % | mixed q % | answers differ q % | fix / break vs B0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen15/b | 360 | 27.8 | 71.4 | 1.1 | 6 [6, 309] | 0.0 | 1.9 | 95.3 | 36.9 [30.3, 43.9] | 42.2 | -5.3 [-13.9, 3.6] | - | 38.6 | 64.4 | 48.9 | 76.7 | 43 / 62 |
| qwen15/c | 360 | 99.7 | 0.3 | 0.6 | 161 [86, 264] | 0.3 | 11.9 | 86.1 | 38.9 [31.9, 46.4] | 42.2 | -3.3 [-12.5, 5.3] | 1.9 [-5.6, 8.6] | 44.2 | 67.8 | 56.7 | 83.3 | 50 / 62 |
| qwen15/d | 360 | 90.6 | 8.3 | 5.0 | 174 [17, 406] | 0.3 | 2.8 | 85.3 | 43.1 [35.6, 51.1] | 42.2 | 0.8 [-7.2, 8.9] | 6.1 [-0.3, 12.2] | 45.8 | 68.9 | 45.6 | 70.0 | 47 / 44 |
| qwen15/e | 360 | 100.0 | 0.0 | 9.7 | 140 [62, 343] | 1.1 | 5.0 | 74.4 | 39.7 [32.5, 46.9] | 42.2 | -2.5 [-10.6, 5.6] | 2.8 [-3.1, 8.3] | 38.9 | 72.2 | 57.8 | 82.2 | 45 / 54 |
| qwen15/a_old | 180 | 52.2 | 47.8 | 9.4 | 87 [6, 514] | 0.0 | 5.0 | 78.3 | 38.9 [30.0, 47.8] | 42.2 | -3.3 [-12.8, 6.1] | - | 38.9 | 51.1 | 24.4 | 53.3 | 20 / 26 |
| qwen15/b_old | 180 | 30.6 | 69.4 | 0.6 | 6 [6, 318] | 0.6 | 1.7 | 96.7 | 38.3 [30.5, 47.2] | 42.2 | -3.9 [-13.3, 6.1] | - | 38.3 | 51.1 | 25.6 | 51.1 | 22 / 29 |
| qwen05/b | 360 | 59.2 | 40.6 | 2.8 | 126 [6, 434] | 1.9 | 6.4 | 85.6 | 33.1 [28.3, 38.3] | 38.9 | -5.8 [-17.0, 5.0] | - | 41.9 | 77.8 | 76.7 | 97.8 | 74 / 95 |
| qwen05/e | 360 | 100.0 | 0.0 | 15.3 | 196 [62, 410] | 0.6 | 8.6 | 68.6 | 28.3 [23.1, 33.9] | 38.9 | -10.6 [-21.1, 0.0] | -4.7 [-10.6, 1.4] | 31.1 | 65.6 | 64.4 | 96.7 | 55 / 93 |
| qwen05/a_old | 180 | 62.8 | 37.2 | 15.6 | 162 [6, 485] | 1.7 | 5.6 | 71.7 | 33.3 [27.2, 41.1] | 38.9 | -5.6 [-17.2, 5.6] | - | 33.3 | 54.4 | 42.2 | 73.3 | 33 / 43 |
| qwen05/b_old | 180 | 53.3 | 46.7 | 5.0 | 102 [6, 391] | 0.0 | 3.3 | 90.0 | 31.1 [23.9, 38.9] | 38.9 | -7.8 [-21.1, 3.9] | - | 31.1 | 48.9 | 35.6 | 65.6 | 32 / 46 |
| qwen3/b | 360 | 58.1 | 37.8 | 3.3 | 32 [6, 131] | 0.0 | 1.1 | 96.7 | 51.9 [44.4, 60.0] | 56.7 | -4.7 [-12.8, 2.8] | - | 52.5 | 77.8 | 50.0 | 65.6 | 34 / 51 |
| qwen3/e | 360 | 100.0 | 0.0 | 2.8 | 78 [44, 161] | 0.0 | 1.9 | 95.8 | 53.3 [45.6, 61.1] | 56.7 | -3.3 [-10.0, 3.9] | 1.4 [-5.3, 7.8] | 59.7 | 80.0 | 51.1 | 67.8 | 34 / 46 |
| qwen3/a_old | 180 | 33.3 | 66.1 | 17.8 | 7 [6, 408] | 0.0 | 2.8 | 87.2 | 47.8 [38.9, 57.2] | 56.7 | -8.9 [-16.1, -1.1] | - | 47.8 | 60.0 | 24.4 | 44.4 | 9 / 25 |
| qwen3/b_old | 180 | 57.8 | 36.7 | 2.2 | 28 [6, 163] | 0.0 | 1.7 | 96.7 | 54.4 [45.6, 62.8] | 56.7 | -2.2 [-10.0, 5.0] | - | 54.4 | 70.0 | 31.1 | 46.7 | 17 / 21 |

## Classifier: correct vs incorrect sample (grouped-by-uid 5-fold CV x 5 seeds; 95% question-bootstrap CIs)

### qwen15/b (n=360, 90 q, acc 36.9%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.666 [0.575, 0.751] | 0.521 [0.400, 0.646] (44) | 38.9 [28.9, 50.0] | 36.9 | 38.6 | 64.4 | 1.9 [-5.8, 9.7] | 0.3 [-9.4, 10.0] |
| pca64_lr | 0.671 [0.585, 0.754] | 0.557 [0.433, 0.686] (44) | 41.1 [31.1, 51.1] | 36.9 | 38.6 | 64.4 | 4.2 [-3.9, 12.2] | 2.5 [-7.0, 12.2] |
| pca64_demeaned_lr | 0.486 [0.414, 0.559] | 0.451 [0.333, 0.583] (44) | 34.4 [25.6, 44.4] | 36.9 | 38.6 | 64.4 | -2.5 [-9.7, 5.3] | -4.2 [-13.3, 4.5] |
| conf | 0.635 [0.551, 0.716] | 0.597 [0.480, 0.714] (44) | 38.9 [30.0, 48.9] | 36.9 | 38.6 | 64.4 | 1.9 [-5.3, 9.7] | 0.3 [-8.6, 9.4] |
| b0_conf | 0.776 [0.704, 0.837] | 0.500 [0.500, 0.500] (44) | 36.9 [29.7, 44.2] | 36.9 | 38.6 | 64.4 | 0.0 [0.0, 0.0] | -1.7 [-5.6, 2.2] |
| mean_tok_lp | 0.653 [0.575, 0.727] | 0.602 [0.488, 0.700] (44) | 45.6 [35.6, 56.7] | 36.9 | 38.6 | 64.4 | 8.6 [2.8, 15.3] | 6.9 [1.1, 13.3] |
| cot_len | 0.473 [0.423, 0.524] | 0.528 [0.465, 0.597] (44) | 39.7 [30.6, 48.6] | 36.9 | 38.6 | 64.4 | 2.8 [-2.2, 8.1] | 1.1 [-4.7, 8.1] |
- dAUC(pca32_lr - conf) = 0.031 [-0.079, 0.133]; seed sd 0.027
- dAUC(pca64_lr - conf) = 0.036 [-0.063, 0.144]; seed sd 0.017
- dAUC(pca64_demeaned_lr - conf) = -0.148 [-0.243, -0.057]; seed sd 0.015

### qwen15/c (n=360, 90 q, acc 38.9%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.622 [0.543, 0.705] | 0.516 [0.430, 0.611] (51) | 39.4 [30.0, 49.4] | 38.9 | 44.2 | 67.8 | 0.6 [-5.8, 7.5] | -4.7 [-13.9, 3.3] |
| pca64_lr | 0.597 [0.516, 0.675] | 0.480 [0.393, 0.571] (51) | 38.3 [28.3, 48.9] | 38.9 | 44.2 | 67.8 | -0.6 [-6.7, 6.9] | -5.8 [-15.0, 1.7] |
| pca64_demeaned_lr | 0.516 [0.454, 0.576] | 0.541 [0.427, 0.648] (51) | 40.0 [30.0, 51.1] | 38.9 | 44.2 | 67.8 | 1.1 [-5.8, 8.3] | -4.2 [-12.5, 3.9] |
| conf | 0.621 [0.543, 0.697] | 0.469 [0.374, 0.569] (51) | 32.2 [23.3, 42.2] | 38.9 | 44.2 | 67.8 | -6.7 [-14.2, 0.8] | -11.9 [-21.7, -1.9] |
| b0_conf | 0.708 [0.634, 0.776] | 0.500 [0.500, 0.500] (51) | 38.9 [31.4, 45.8] | 38.9 | 44.2 | 67.8 | 0.0 [0.0, 0.0] | -5.3 [-9.4, -0.8] |
| mean_tok_lp | 0.506 [0.432, 0.584] | 0.536 [0.443, 0.626] (51) | 37.8 [27.8, 47.8] | 38.9 | 44.2 | 67.8 | -1.1 [-8.1, 6.4] | -6.4 [-14.7, 1.4] |
| cot_len | 0.445 [0.377, 0.514] | 0.537 [0.441, 0.624] (51) | 40.6 [30.0, 51.1] | 38.9 | 44.2 | 67.8 | 1.7 [-4.4, 8.3] | -3.6 [-9.7, 2.8] |
- dAUC(pca32_lr - conf) = 0.001 [-0.090, 0.091]; seed sd 0.013
- dAUC(pca64_lr - conf) = -0.024 [-0.115, 0.068]; seed sd 0.025
- dAUC(pca64_demeaned_lr - conf) = -0.105 [-0.204, -0.006]; seed sd 0.022

### qwen15/d (n=360, 90 q, acc 43.1%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.671 [0.580, 0.754] | 0.461 [0.348, 0.583] (41) | 42.2 [31.1, 52.2] | 43.1 | 45.8 | 68.9 | -0.8 [-7.2, 5.8] | -3.6 [-12.8, 4.4] |
| pca64_lr | 0.640 [0.556, 0.723] | 0.453 [0.348, 0.573] (41) | 43.3 [32.2, 54.4] | 43.1 | 45.8 | 68.9 | 0.3 [-5.8, 6.4] | -2.5 [-10.6, 5.0] |
| pca64_demeaned_lr | 0.423 [0.373, 0.470] | 0.348 [0.236, 0.455] (41) | 34.4 [25.6, 44.4] | 43.1 | 45.8 | 68.9 | -8.6 [-13.9, -2.8] | -11.4 [-19.4, -3.6] |
| conf | 0.641 [0.560, 0.715] | 0.547 [0.455, 0.653] (41) | 45.6 [35.6, 55.6] | 43.1 | 45.8 | 68.9 | 2.5 [-3.3, 8.6] | -0.3 [-6.7, 6.4] |
| b0_conf | 0.759 [0.680, 0.825] | 0.500 [0.500, 0.500] (41) | 43.1 [35.0, 50.8] | 43.1 | 45.8 | 68.9 | 0.0 [0.0, 0.0] | -2.8 [-7.2, 1.1] |
| mean_tok_lp | 0.534 [0.458, 0.604] | 0.541 [0.440, 0.645] (41) | 46.7 [36.7, 56.7] | 43.1 | 45.8 | 68.9 | 3.6 [-2.5, 9.5] | 0.8 [-5.8, 6.9] |
| cot_len | 0.382 [0.312, 0.458] | 0.460 [0.348, 0.579] (41) | 38.9 [28.9, 48.9] | 43.1 | 45.8 | 68.9 | -4.2 [-10.0, 1.7] | -6.9 [-14.2, 0.0] |
- dAUC(pca32_lr - conf) = 0.030 [-0.044, 0.102]; seed sd 0.015
- dAUC(pca64_lr - conf) = -0.001 [-0.075, 0.079]; seed sd 0.013
- dAUC(pca64_demeaned_lr - conf) = -0.218 [-0.300, -0.129]; seed sd 0.010

### qwen15/e (n=360, 90 q, acc 39.7%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.659 [0.588, 0.727] | 0.497 [0.396, 0.594] (52) | 38.9 [28.9, 48.9] | 39.7 | 38.9 | 72.2 | -0.8 [-7.8, 5.6] | 0.0 [-7.8, 7.5] |
| pca64_lr | 0.631 [0.557, 0.707] | 0.498 [0.404, 0.592] (52) | 41.7 [31.7, 51.7] | 39.7 | 38.9 | 72.2 | 1.9 [-3.6, 8.1] | 2.8 [-3.6, 8.6] |
| pca64_demeaned_lr | 0.524 [0.474, 0.574] | 0.575 [0.476, 0.684] (52) | 44.4 [34.4, 54.4] | 39.7 | 38.9 | 72.2 | 4.7 [-1.4, 11.1] | 5.6 [-2.5, 13.9] |
| conf | 0.620 [0.540, 0.691] | 0.489 [0.396, 0.590] (52) | 40.0 [28.9, 50.0] | 39.7 | 38.9 | 72.2 | 0.3 [-5.3, 5.8] | 1.1 [-4.2, 5.8] |
| b0_conf | 0.760 [0.686, 0.822] | 0.500 [0.500, 0.500] (52) | 39.7 [32.2, 46.9] | 39.7 | 38.9 | 72.2 | 0.0 [0.0, 0.0] | 0.8 [-3.6, 4.4] |
| mean_tok_lp | 0.447 [0.378, 0.520] | 0.562 [0.465, 0.649] (52) | 46.7 [36.6, 56.7] | 39.7 | 38.9 | 72.2 | 6.9 [-0.8, 14.4] | 7.8 [-0.6, 16.7] |
| cot_len | 0.370 [0.308, 0.448] | 0.556 [0.457, 0.647] (52) | 45.0 [35.0, 55.0] | 39.7 | 38.9 | 72.2 | 5.3 [-2.2, 12.5] | 6.1 [-3.1, 15.0] |
- dAUC(pca32_lr - conf) = 0.039 [-0.035, 0.115]; seed sd 0.031
- dAUC(pca64_lr - conf) = 0.012 [-0.059, 0.094]; seed sd 0.021
- dAUC(pca64_demeaned_lr - conf) = -0.096 [-0.189, 0.004]; seed sd 0.010

### qwen15/a_old (n=180, 90 q, acc 38.9%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.546 [0.447, 0.641] | 0.591 [0.375, 0.789] (22) | 41.1 [31.1, 52.2] | 38.9 | 38.9 | 51.1 | 2.2 [-2.2, 7.2] | 2.2 [-2.2, 7.8] |
| pca64_lr | 0.580 [0.490, 0.681] | 0.432 [0.235, 0.636] (22) | 37.2 [27.8, 47.2] | 38.9 | 38.9 | 51.1 | -1.7 [-6.7, 3.9] | -1.7 [-6.7, 3.3] |
| pca64_demeaned_lr | 0.522 [0.449, 0.596] | 0.545 [0.348, 0.765] (22) | 40.0 [30.0, 50.0] | 38.9 | 38.9 | 51.1 | 1.1 [-3.9, 6.1] | 1.1 [-3.9, 6.1] |
| conf | 0.548 [0.445, 0.650] | 0.545 [0.333, 0.762] (22) | 40.0 [30.0, 50.0] | 38.9 | 38.9 | 51.1 | 1.1 [-3.9, 6.1] | 1.1 [-3.9, 5.6] |
| b0_conf | 0.696 [0.590, 0.789] | 0.500 [0.500, 0.500] (22) | 38.9 [30.6, 47.8] | 38.9 | 38.9 | 51.1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.596 [0.505, 0.683] | 0.636 [0.429, 0.833] (22) | 42.2 [32.2, 52.2] | 38.9 | 38.9 | 51.1 | 3.3 [-1.7, 7.8] | 3.3 [-1.7, 8.3] |
| cot_len | 0.456 [0.371, 0.548] | 0.614 [0.429, 0.778] (22) | 41.7 [32.2, 51.7] | 38.9 | 38.9 | 51.1 | 2.8 [-1.7, 7.2] | 2.8 [-1.7, 7.8] |
- dAUC(pca32_lr - conf) = -0.002 [-0.135, 0.138]; seed sd 0.054
- dAUC(pca64_lr - conf) = 0.033 [-0.104, 0.166]; seed sd 0.057
- dAUC(pca64_demeaned_lr - conf) = -0.025 [-0.154, 0.108]; seed sd 0.004

### qwen15/b_old (n=180, 90 q, acc 38.3%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.570 [0.458, 0.677] | 0.304 [0.125, 0.484] (23) | 33.3 [23.3, 43.3] | 38.3 | 38.3 | 51.1 | -5.0 [-10.0, 0.6] | -5.0 [-10.0, 0.0] |
| pca64_lr | 0.565 [0.460, 0.673] | 0.391 [0.200, 0.583] (23) | 35.6 [25.6, 45.6] | 38.3 | 38.3 | 51.1 | -2.8 [-7.8, 2.8] | -2.8 [-7.8, 2.2] |
| pca64_demeaned_lr | 0.476 [0.405, 0.546] | 0.478 [0.273, 0.700] (23) | 37.8 [27.8, 47.8] | 38.3 | 38.3 | 51.1 | -0.6 [-5.6, 4.4] | -0.6 [-6.1, 5.0] |
| conf | 0.553 [0.449, 0.650] | 0.522 [0.333, 0.727] (23) | 38.9 [28.9, 48.9] | 38.3 | 38.3 | 51.1 | 0.6 [-5.0, 5.6] | 0.6 [-5.0, 6.1] |
| b0_conf | 0.725 [0.627, 0.819] | 0.500 [0.500, 0.500] (23) | 38.3 [30.5, 46.7] | 38.3 | 38.3 | 51.1 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.664 [0.575, 0.750] | 0.609 [0.400, 0.800] (23) | 41.1 [31.1, 51.1] | 38.3 | 38.3 | 51.1 | 2.8 [-2.8, 7.8] | 2.8 [-2.8, 7.8] |
| cot_len | 0.509 [0.440, 0.581] | 0.522 [0.357, 0.675] (23) | 38.9 [30.6, 48.3] | 38.3 | 38.3 | 51.1 | 0.6 [-3.3, 4.4] | 0.6 [-3.3, 4.4] |
- dAUC(pca32_lr - conf) = 0.017 [-0.105, 0.155]; seed sd 0.026
- dAUC(pca64_lr - conf) = 0.013 [-0.113, 0.134]; seed sd 0.017
- dAUC(pca64_demeaned_lr - conf) = -0.076 [-0.208, 0.053]; seed sd 0.018

### qwen05/b (n=360, 90 q, acc 33.1%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.559 [0.492, 0.623] | 0.565 [0.489, 0.641] (69) | 37.8 [27.8, 47.8] | 33.1 | 41.9 | 77.8 | 4.7 [-2.2, 12.5] | -4.2 [-14.7, 5.0] |
| pca64_lr | 0.531 [0.472, 0.598] | 0.553 [0.465, 0.629] (69) | 34.4 [25.6, 44.5] | 33.1 | 41.9 | 77.8 | 1.4 [-6.7, 8.9] | -7.5 [-18.1, 2.2] |
| pca64_demeaned_lr | 0.625 [0.569, 0.680] | 0.691 [0.621, 0.759] (69) | 50.0 [40.0, 60.0] | 33.1 | 41.9 | 77.8 | 16.9 [8.6, 25.3] | 8.1 [-2.8, 19.2] |
| conf | 0.576 [0.506, 0.640] | 0.508 [0.424, 0.588] (69) | 32.2 [23.3, 42.2] | 33.1 | 41.9 | 77.8 | -0.8 [-8.3, 7.5] | -9.7 [-20.6, 0.8] |
| b0_conf | 0.589 [0.518, 0.652] | 0.500 [0.500, 0.500] (69) | 33.1 [28.1, 37.8] | 33.1 | 41.9 | 77.8 | 0.0 [0.0, 0.0] | -8.9 [-15.0, -3.3] |
| mean_tok_lp | 0.458 [0.394, 0.514] | 0.443 [0.366, 0.523] (69) | 30.0 [21.1, 40.0] | 33.1 | 41.9 | 77.8 | -3.1 [-10.8, 5.0] | -11.9 [-21.7, -3.3] |
| cot_len | 0.569 [0.506, 0.634] | 0.562 [0.487, 0.642] (69) | 36.7 [27.2, 46.7] | 33.1 | 41.9 | 77.8 | 3.6 [-4.7, 12.2] | -5.3 [-15.6, 4.4] |
- dAUC(pca32_lr - conf) = -0.017 [-0.085, 0.051]; seed sd 0.016
- dAUC(pca64_lr - conf) = -0.045 [-0.115, 0.032]; seed sd 0.017
- dAUC(pca64_demeaned_lr - conf) = 0.049 [-0.038, 0.138]; seed sd 0.011

### qwen05/e (n=360, 90 q, acc 28.3%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.485 [0.415, 0.550] | 0.432 [0.348, 0.519] (58) | 20.0 [11.1, 28.9] | 28.3 | 31.1 | 65.6 | -8.3 [-16.1, -1.7] | -11.1 [-20.0, -2.8] |
| pca64_lr | 0.486 [0.419, 0.553] | 0.514 [0.411, 0.613] (58) | 30.0 [20.0, 40.0] | 28.3 | 31.1 | 65.6 | 1.7 [-6.1, 10.0] | -1.1 [-10.8, 8.9] |
| pca64_demeaned_lr | 0.483 [0.416, 0.550] | 0.514 [0.429, 0.599] (58) | 27.8 [17.8, 35.6] | 28.3 | 31.1 | 65.6 | -0.6 [-7.5, 7.0] | -3.3 [-12.8, 5.6] |
| conf | 0.544 [0.475, 0.616] | 0.476 [0.382, 0.568] (58) | 25.6 [16.7, 35.6] | 28.3 | 31.1 | 65.6 | -2.8 [-9.7, 5.0] | -5.6 [-14.4, 3.6] |
| b0_conf | 0.527 [0.440, 0.609] | 0.500 [0.500, 0.500] (58) | 28.3 [22.8, 33.6] | 28.3 | 31.1 | 65.6 | 0.0 [0.0, 0.0] | -2.8 [-7.5, 2.2] |
| mean_tok_lp | 0.467 [0.400, 0.536] | 0.500 [0.411, 0.594] (58) | 28.9 [18.9, 38.9] | 28.3 | 31.1 | 65.6 | 0.6 [-7.2, 7.8] | -2.2 [-10.8, 6.9] |
| cot_len | 0.452 [0.387, 0.520] | 0.420 [0.326, 0.516] (58) | 25.6 [16.7, 34.5] | 28.3 | 31.1 | 65.6 | -2.8 [-10.6, 5.0] | -5.6 [-14.7, 4.2] |
- dAUC(pca32_lr - conf) = -0.059 [-0.154, 0.026]; seed sd 0.014
- dAUC(pca64_lr - conf) = -0.057 [-0.154, 0.041]; seed sd 0.023
- dAUC(pca64_demeaned_lr - conf) = -0.061 [-0.162, 0.045]; seed sd 0.026

### qwen05/a_old (n=180, 90 q, acc 33.3%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.573 [0.479, 0.662] | 0.605 [0.442, 0.758] (38) | 37.8 [27.8, 47.8] | 33.3 | 33.3 | 54.4 | 4.4 [-2.2, 11.1] | 4.4 [-2.2, 11.1] |
| pca64_lr | 0.554 [0.469, 0.635] | 0.474 [0.308, 0.639] (38) | 32.2 [22.2, 42.2] | 33.3 | 33.3 | 54.4 | -1.1 [-7.8, 5.6] | -1.1 [-7.8, 5.6] |
| pca64_demeaned_lr | 0.575 [0.478, 0.660] | 0.579 [0.415, 0.743] (38) | 36.7 [26.7, 46.7] | 33.3 | 33.3 | 54.4 | 3.3 [-3.9, 9.4] | 3.3 [-2.8, 9.4] |
| conf | 0.526 [0.425, 0.640] | 0.474 [0.324, 0.633] (38) | 32.2 [22.2, 42.2] | 33.3 | 33.3 | 54.4 | -1.1 [-7.8, 5.0] | -1.1 [-7.8, 5.0] |
| b0_conf | 0.538 [0.448, 0.628] | 0.500 [0.500, 0.500] (38) | 33.3 [26.7, 40.6] | 33.3 | 33.3 | 54.4 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.454 [0.368, 0.542] | 0.605 [0.441, 0.760] (38) | 37.8 [28.9, 47.8] | 33.3 | 33.3 | 54.4 | 4.4 [-1.7, 11.1] | 4.4 [-1.7, 11.1] |
| cot_len | 0.483 [0.397, 0.573] | 0.579 [0.428, 0.724] (38) | 36.7 [27.8, 46.7] | 33.3 | 33.3 | 54.4 | 3.3 [-2.8, 9.4] | 3.3 [-2.8, 9.4] |
- dAUC(pca32_lr - conf) = 0.047 [-0.103, 0.191]; seed sd 0.035
- dAUC(pca64_lr - conf) = 0.028 [-0.120, 0.167]; seed sd 0.033
- dAUC(pca64_demeaned_lr - conf) = 0.048 [-0.090, 0.212]; seed sd 0.018

### qwen05/b_old (n=180, 90 q, acc 31.1%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.344 [0.243, 0.443] | 0.344 [0.192, 0.512] (32) | 25.6 [16.7, 34.5] | 31.1 | 31.1 | 48.9 | -5.6 [-11.7, 0.6] | -5.6 [-11.7, 0.6] |
| pca64_lr | 0.340 [0.247, 0.433] | 0.344 [0.182, 0.500] (32) | 25.6 [16.7, 34.4] | 31.1 | 31.1 | 48.9 | -5.6 [-11.7, 0.0] | -5.6 [-11.7, 0.6] |
| pca64_demeaned_lr | 0.452 [0.376, 0.530] | 0.344 [0.176, 0.516] (32) | 25.6 [16.7, 35.6] | 31.1 | 31.1 | 48.9 | -5.6 [-11.1, 0.6] | -5.6 [-11.7, 1.1] |
| conf | 0.532 [0.425, 0.628] | 0.562 [0.395, 0.739] (32) | 33.3 [23.3, 42.2] | 31.1 | 31.1 | 48.9 | 2.2 [-3.9, 8.3] | 2.2 [-3.3, 8.3] |
| b0_conf | 0.546 [0.435, 0.656] | 0.500 [0.500, 0.500] (32) | 31.1 [23.9, 38.3] | 31.1 | 31.1 | 48.9 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.506 [0.406, 0.616] | 0.438 [0.267, 0.610] (32) | 28.9 [20.0, 38.9] | 31.1 | 31.1 | 48.9 | -2.2 [-8.3, 3.3] | -2.2 [-8.3, 3.9] |
| cot_len | 0.516 [0.421, 0.607] | 0.484 [0.333, 0.641] (32) | 30.6 [21.7, 40.6] | 31.1 | 31.1 | 48.9 | -0.6 [-5.6, 5.0] | -0.6 [-6.1, 4.4] |
- dAUC(pca32_lr - conf) = -0.188 [-0.337, -0.050]; seed sd 0.046
- dAUC(pca64_lr - conf) = -0.192 [-0.333, -0.040]; seed sd 0.050
- dAUC(pca64_demeaned_lr - conf) = -0.081 [-0.213, 0.050]; seed sd 0.035

### qwen3/b (n=360, 90 q, acc 51.9%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.682 [0.604, 0.761] | 0.509 [0.376, 0.620] (45) | 52.2 [41.1, 62.2] | 51.9 | 52.5 | 77.8 | 0.3 [-6.7, 7.8] | -0.3 [-8.6, 7.5] |
| pca64_lr | 0.610 [0.529, 0.691] | 0.431 [0.317, 0.539] (45) | 45.6 [35.6, 56.7] | 51.9 | 52.5 | 77.8 | -6.4 [-13.1, 0.0] | -6.9 [-15.0, 1.1] |
| pca64_demeaned_lr | 0.512 [0.455, 0.568] | 0.569 [0.455, 0.676] (45) | 56.7 [46.7, 66.7] | 51.9 | 52.5 | 77.8 | 4.7 [-2.8, 12.5] | 4.2 [-4.7, 13.1] |
| conf | 0.620 [0.541, 0.699] | 0.472 [0.348, 0.597] (45) | 50.0 [40.0, 61.1] | 51.9 | 52.5 | 77.8 | -1.9 [-8.3, 4.4] | -2.5 [-10.0, 3.9] |
| b0_conf | 0.760 [0.684, 0.826] | 0.500 [0.500, 0.500] (45) | 51.9 [43.3, 60.6] | 51.9 | 52.5 | 77.8 | 0.0 [0.0, 0.0] | -0.6 [-3.9, 2.8] |
| mean_tok_lp | 0.631 [0.558, 0.702] | 0.691 [0.591, 0.795] (45) | 60.0 [50.0, 70.0] | 51.9 | 52.5 | 77.8 | 8.1 [1.4, 15.0] | 7.5 [0.6, 15.3] |
| cot_len | 0.555 [0.479, 0.623] | 0.540 [0.421, 0.656] (45) | 50.6 [40.0, 61.1] | 51.9 | 52.5 | 77.8 | -1.4 [-8.9, 7.2] | -1.9 [-11.7, 7.5] |
- dAUC(pca32_lr - conf) = 0.062 [-0.031, 0.157]; seed sd 0.024
- dAUC(pca64_lr - conf) = -0.010 [-0.110, 0.096]; seed sd 0.021
- dAUC(pca64_demeaned_lr - conf) = -0.108 [-0.202, 0.000]; seed sd 0.014

### qwen3/e (n=360, 90 q, acc 53.3%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.643 [0.568, 0.723] | 0.495 [0.385, 0.604] (46) | 50.0 [40.0, 61.1] | 53.3 | 59.7 | 80.0 | -3.3 [-9.7, 2.5] | -9.7 [-17.2, -2.2] |
| pca64_lr | 0.604 [0.519, 0.685] | 0.467 [0.367, 0.576] (46) | 50.0 [40.0, 61.1] | 53.3 | 59.7 | 80.0 | -3.3 [-8.9, 2.8] | -9.7 [-17.0, -2.8] |
| pca64_demeaned_lr | 0.526 [0.474, 0.575] | 0.533 [0.422, 0.644] (46) | 57.8 [47.8, 67.8] | 53.3 | 59.7 | 80.0 | 4.4 [-2.2, 11.1] | -1.9 [-9.2, 5.6] |
| conf | 0.692 [0.614, 0.762] | 0.601 [0.491, 0.710] (46) | 57.8 [46.7, 67.8] | 53.3 | 59.7 | 80.0 | 4.4 [-1.7, 11.1] | -1.9 [-8.9, 4.5] |
| b0_conf | 0.743 [0.659, 0.817] | 0.500 [0.500, 0.500] (46) | 53.3 [45.8, 61.4] | 53.3 | 59.7 | 80.0 | 0.0 [0.0, 0.0] | -6.4 [-10.8, -2.5] |
| mean_tok_lp | 0.527 [0.451, 0.599] | 0.496 [0.394, 0.599] (46) | 53.3 [43.3, 63.3] | 53.3 | 59.7 | 80.0 | 0.0 [-5.8, 6.1] | -6.4 [-13.3, -0.5] |
| cot_len | 0.413 [0.339, 0.485] | 0.554 [0.450, 0.657] (46) | 55.6 [45.6, 65.6] | 53.3 | 59.7 | 80.0 | 2.2 [-5.6, 9.7] | -4.2 [-14.2, 4.7] |
- dAUC(pca32_lr - conf) = -0.049 [-0.143, 0.042]; seed sd 0.030
- dAUC(pca64_lr - conf) = -0.088 [-0.181, 0.002]; seed sd 0.023
- dAUC(pca64_demeaned_lr - conf) = -0.166 [-0.249, -0.078]; seed sd 0.025

### qwen3/a_old (n=180, 90 q, acc 47.8%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.673 [0.592, 0.760] | 0.591 [0.375, 0.800] (22) | 50.0 [40.0, 61.1] | 47.8 | 47.8 | 60.0 | 2.2 [-2.8, 7.2] | 2.2 [-2.8, 7.2] |
| pca64_lr | 0.643 [0.556, 0.734] | 0.591 [0.389, 0.810] (22) | 50.0 [40.0, 60.0] | 47.8 | 47.8 | 60.0 | 2.2 [-2.8, 7.2] | 2.2 [-2.8, 7.2] |
| pca64_demeaned_lr | 0.519 [0.461, 0.582] | 0.500 [0.286, 0.714] (22) | 47.8 [37.8, 57.8] | 47.8 | 47.8 | 60.0 | 0.0 [-5.0, 5.0] | 0.0 [-5.0, 5.0] |
| conf | 0.654 [0.560, 0.739] | 0.409 [0.214, 0.619] (22) | 45.6 [35.6, 55.6] | 47.8 | 47.8 | 60.0 | -2.2 [-7.2, 3.3] | -2.2 [-7.2, 2.8] |
| b0_conf | 0.791 [0.707, 0.860] | 0.500 [0.500, 0.500] (22) | 47.8 [38.9, 57.2] | 47.8 | 47.8 | 60.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.573 [0.490, 0.654] | 0.591 [0.375, 0.800] (22) | 50.0 [40.0, 60.0] | 47.8 | 47.8 | 60.0 | 2.2 [-2.8, 7.8] | 2.2 [-3.3, 7.2] |
| cot_len | 0.490 [0.412, 0.569] | 0.568 [0.396, 0.727] (22) | 49.4 [39.4, 59.5] | 47.8 | 47.8 | 60.0 | 1.7 [-2.2, 5.6] | 1.7 [-1.7, 5.6] |
- dAUC(pca32_lr - conf) = 0.019 [-0.084, 0.123]; seed sd 0.023
- dAUC(pca64_lr - conf) = -0.011 [-0.109, 0.089]; seed sd 0.020
- dAUC(pca64_demeaned_lr - conf) = -0.134 [-0.245, -0.021]; seed sd 0.022

### qwen3/b_old (n=180, 90 q, acc 54.4%)

| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | select - random pts [CI] | select - MV pts [CI] |
|---|---|---|---|---|---|---|---|---|
| pca32_lr | 0.636 [0.549, 0.721] | 0.536 [0.357, 0.714] (28) | 55.6 [45.6, 65.6] | 54.4 | 54.4 | 70.0 | 1.1 [-4.4, 7.2] | 1.1 [-4.4, 7.2] |
| pca64_lr | 0.609 [0.517, 0.694] | 0.643 [0.462, 0.808] (28) | 58.9 [48.9, 68.9] | 54.4 | 54.4 | 70.0 | 4.4 [-1.7, 10.0] | 4.4 [-1.1, 10.0] |
| pca64_demeaned_lr | 0.544 [0.467, 0.617] | 0.500 [0.318, 0.688] (28) | 54.4 [45.6, 64.4] | 54.4 | 54.4 | 70.0 | 0.0 [-6.1, 6.1] | 0.0 [-6.1, 5.6] |
| conf | 0.684 [0.598, 0.768] | 0.571 [0.385, 0.750] (28) | 56.7 [46.7, 66.7] | 54.4 | 54.4 | 70.0 | 2.2 [-3.3, 7.8] | 2.2 [-3.9, 7.8] |
| b0_conf | 0.778 [0.700, 0.853] | 0.500 [0.500, 0.500] (28) | 54.4 [46.1, 62.8] | 54.4 | 54.4 | 70.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] |
| mean_tok_lp | 0.601 [0.515, 0.687] | 0.429 [0.261, 0.615] (28) | 52.2 [42.2, 62.2] | 54.4 | 54.4 | 70.0 | -2.2 [-7.2, 3.3] | -2.2 [-8.3, 3.3] |
| cot_len | 0.461 [0.372, 0.547] | 0.536 [0.365, 0.712] (28) | 55.6 [45.6, 65.0] | 54.4 | 54.4 | 70.0 | 1.1 [-3.9, 6.1] | 1.1 [-4.4, 6.7] |
- dAUC(pca32_lr - conf) = -0.048 [-0.148, 0.064]; seed sd 0.025
- dAUC(pca64_lr - conf) = -0.075 [-0.173, 0.022]; seed sd 0.036
- dAUC(pca64_demeaned_lr - conf) = -0.140 [-0.246, -0.028]; seed sd 0.014

## Examples (first 240 chars, 3 random samples per run)

**qwen15/b**
- [6 tok, answer, correct] `The answer is (A).`
- [6 tok, answer, wrong] `The answer is (B).`
- [6 tok, answer, correct] `The answer is (C).`

**qwen15/c**
- [138 tok, answer, wrong] `(A) We can't do this because it modifies the original dictionary in-place, which is not allowed in this case. (B) This option is incorrect because it only decrements the count of characters that are greater than 1. It doesn't handle charac`
- [171 tok, answer, wrong] `Option (A) "Memory Limit Exceeded" is not likely because the problem does not involve using more memory than allowed. Option (B) "Time Limit Exceeded" is also not likely because the problem does not seem to take a prohibitive amount of time`
- [125 tok, loop, wrong] `1. The output should be 7 7 because obj1 and obj2 are different instances of the static_out class, and each instance has its own x and y variables. 2. The output is not 6 6 because obj1 and obj2 are different instances of the static_out cla`

**qwen15/d**
- [179 tok, answer, wrong] `The incomplete solution is missing a part to correctly update the dictionary `count` based on the characters that have been used in the current iteration. The correct option to complete the solution is (D). Explanation: - The `for k in lis`
- [444 tok, answer, wrong] `The given code snippet is a Python script that processes two strings, `S` and `AE`, based on some conditions. Let's analyze each stage of the execution to determine the most likely behavior: 1. **Reading Input**: The script reads four inte`
- [506 tok, answer, correct] `To determine the output, we need to understand how static variables work in Java and how methods like `add` are called within the `static_use` class. Here's a step-by-step breakdown: 1. **Initialization of Static Variables**: - The `sta`

**qwen15/e**
- [242 tok, answer, wrong] `To solve this problem, we need to iterate through the characters in the input string and decrease the count of each character. If a character's count becomes zero, we should remove it from the dictionary. The correct way to do this is to us`
- [295 tok, answer, wrong] `The code snippet is checking if a string contains certain patterns based on the input values. It splits the input string into variables N, A, B, C, and D, and then extracts substrings based on these variables. It checks for the presence of`
- [305 tok, answer, wrong] `The output of the program will be 6 6. Here's the step-by-step reasoning: 1. We have two classes `static_out` and `static_use`. 2. In `static_out`, we have two static variables `x` and `y`. 3. In `static_use`, we create two objects `obj1` a`

**qwen15/a_old**
- [337 tok, eos, wrong] `To solve this problem, we need to reorder the string by first removing the characters that appear only once, then by sorting the remaining characters in ascending order, and finally appending the sorted characters to the result. Here's a st`
- [432 tok, answer, wrong] `To grasp the behavior of the given code snippet, we need to analyze each part and see how it interacts with the input parameters. The code snippet reads four integers `N`, `A`, `B`, and `D` from the standard input, and then reads a string`
- [426 tok, eos, correct] `The given C++ code performs several operations on two vectors `a` and `b`. Here's a breakdown of what happens for each step: 1. **Initialization**: - `vector<int> a;` and `vector<int> b;` are declared and initialized as empty vectors.`

**qwen15/b_old**
- [318 tok, answer, wrong] `To solve this problem, we need to reorder the characters in the string `s` such that the smallest and largest characters appear as many times as they do in the original string. The key is to use a dictionary to count the occurrences of each`
- [6 tok, answer, wrong] `The answer is (D).`
- [6 tok, answer, correct] `The answer is (D).`

**qwen05/b**
- [6 tok, answer, correct] `The answer is (A).`
- [208 tok, answer, wrong] `Let's break it down: The code snippet is designed to check if two conditions are met: 1. The string `AE` (from index `A` to `E+1`) contains the character `"##"`. 2. The string `BD` (from index `B-2` to `D+1`) contains the character `"..."``
- [427 tok, answer, wrong] `Let's start by understanding the given code: ```java class static_out { static int x; static int y; static void add(int a, int b) { x = a + b; y = x + b; } } class static_use { public static void main(`

**qwen05/e**
- [583 tok, answer, wrong] `Here's a step-by-step breakdown of the process: 1. The function `sortString` takes a string `s` as input. 2. It creates a dictionary `count` to count the occurrences of each character in the string. 3. It enters a loop that continues as lo`
- [154 tok, answer, correct] `The code snippet calculates the sum of the first half of the digits in a given string (S) and the sum of the second half of the digits in a given string (BD). It then checks if the sum of the first half is equal to the sum of the second hal`
- [184 tok, eos, correct] `The correct output is (C) 7 6. Explanation: The Java program consists of two classes: `static_out` and `static_use`. In `static_out`, there are two static variables `x` and `y`, which are initialized to 0. The method `add` adds two integers`

**qwen05/a_old**
- [6 tok, answer, wrong] `The answer is (C).`
- [556 tok, eos, wrong] `To solve this problem, we need to identify and fix the logic errors in the code. Here's a step-by-step breakdown of the code: 1. **Initialization and Parsing**: - The function `N,A,B,C,D = map(int,input().split())` reads the input value`
- [342 tok, eos, correct] `The code snippet provided defines a function `op_increase` that takes an integer `i` as an argument and returns `i + 1`. The function is then used in the main function to create two vectors `a` and `b`. 1. **Vector `a`**: The loop iterate`

**qwen05/b_old**
- [6 tok, answer, correct] `The answer is (A).`
- [6 tok, answer, wrong] `The answer is (B)`
- [5 tok, answer, wrong] `(Answer is B):`

**qwen3/b**
- [7 tok, answer, wrong] `The correct answer is (B).`
- [112 tok, answer, correct] `There are three errors in the code: 1. The `break` statement is outside the `if` condition, which is not valid. 2. The `if` condition `check == 0` is a logical error because `check` is initialized to 0 and is never set to 1, so this conditi`
- [6 tok, answer, correct] `The answer is (C)`

**qwen3/e**
- [135 tok, answer, wrong] `The provided solution is missing a part that ensures the characters with more than one occurrence are removed from the count dictionary after being added to the result. Option (A) would remove any occurrence of the character from the coun`
- [132 tok, answer, correct] `The code snippet checks if a specific pattern is present in a string. If the pattern "##" is found in the substring from index A to E, it sets a flag to 1. If not and C is greater than D, it checks if the substring from index B-2 to D conta`
- [64 tok, answer, correct] `The static variables x and y are shared across all instances of the class. When obj1 and obj2 call the add method, they modify the same x and y variables. After the methods are called, the final values of x and y are 7 and 10, respectively.`

**qwen3/a_old**
- [467 tok, answer, wrong] `To solve the problem of reordering the string using the specified algorithm, we need to ensure that each time the smallest or largest character appears more than once, we append it to the result and then reduce the count of those characters`
- [7 tok, answer, correct] `The correct answer is (C)`
- [6 tok, answer, wrong] `The answer is (C).`

**qwen3/b_old**
- [56 tok, answer, correct] `To complete the solution, the line should decrement the count of the character we added to the result, ensuring that we only add each character once. Option (A) is correct because it decreases the count of the character we added to the re`
- [45 tok, answer, correct] `The code snippet has a logical error in the if statement. The condition `if check == 0` is missing a colon. This will cause a syntax error, leading to a Runtime Error. The answer is (C).`
- [7 tok, answer, correct] `The correct answer is (D)`

Definitions: real = cot_len > 16 and not answer-only (<= 3 words before 'answer is'); early commit = <= 3 words before 'the correct/right/best option/choice/answer/solution is'; stage-2 acc = forced letter readout after the CoT; MV ties = expectation over tied letters; within-q AUC averaged over questions with mixed correctness (b0_conf is constant within a question, so its within-q AUC is 0.5 by construction).
