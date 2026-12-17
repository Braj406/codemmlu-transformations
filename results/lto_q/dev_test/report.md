# P1 DEV test: frozen readout classifier on unseen DEV questions (qwen15, variant e, k=4)

**VERDICT: GO** - within-q AUC 0.6424 >= 0.55 and selection - MV CI lower bound +0.0184 > 0

Rule (`results/lto_q/LTO_PREREG_P1.json`, sha256 `d27182131e0f9f3b...`, written before any DEV generation): GO if primary within-q AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if primary within-q AUC >= 0.55 but (selection - MV) CI includes 0 or is below 0; NO_GO if primary within-q AUC < 0.55. secondary classifiers and per-subset results are exploratory and cannot change the verdict.

Data: `results/lto_q/gen/qwen15/dev_e_m768_k4` + capture `results/lto_q/dev_test/capture_qwen15_dev_e`; 3812 samples / 953 DEV questions (523 with mixed correctness); stage-2 accuracy 46.4 [44.1, 48.7]%; all correct 21.1%, all wrong 24.0%; CoT median 125 tokens; stop reasons answer 72.6%, cap 0.3%, eos 23.2%, loop 3.9%.

Integrity: 40 classifier files re-hashed against `FROZEN_DEV_P1.json` (frozen 2026-12-17 09:36:10 CST): OK; frozen before DEV generation started (2026-12-17 09:36:25): True; prereg unchanged since freeze: True; classifier code unchanged since freeze: True {'lto_q/lq_train_classifiers.py': True, 'lto_q/lq_scale_analysis.py': True, 'lto_q/lq_common.py': True, 'lto/lto_analyze.py': True}. Capture parity (full_mean vs saved latents): median cos 1.000000, min-layer cos > 0.99 for 100.0% -> OK. Gold: lq_common.load_gold_train() (results/boost/gold_train.json), agrees with B0 gold: True, dataset items mismatches: 0.

## Primary: qwen15_e_readout_lrm_lrmtrain1500_v1 (5-seed rank-mean ensemble, frozen)

- within-question AUC: **0.642 [0.611, 0.675]** over 523 mixed questions (threshold 0.55)
- selection accuracy 53.5 [50.4, 56.9]%; selection - MV **+4.2 [+1.8, +6.8] pts**; selection - random +7.1 [+4.9, +9.4] pts; selection - CWV +4.2 [+1.4, +6.9] pts
- pooled AUC 0.756 [0.734, 0.777]
- TRAIN-CV reference (capture test, readout/lrm): within-q AUC 0.605 [0.575, 0.633], selection - MV +1.3 [-0.6, +3.1] pts

## Baselines (question level, %)

| random | MV | CWV | oracle | B0 direct | MV - random pts | CWV - MV pts |
|---|---|---|---|---|---|---|
| 46.4 [44.1, 48.7] | 49.3 [46.4, 52.3] | 49.3 [46.2, 52.5] | 76.0 [73.3, 78.8] | 49.8 [46.9, 53.2] | +2.9 [+1.7, +4.2] | +0.0 [-1.0, +1.1] |

## All scorers (primary, secondaries / control / non-latent are exploratory)

| scorer | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] | pooled AUC [CI] |
|---|---|---|---|---|---|
| readout/lrm (PRIMARY) | 0.642 [0.611, 0.675] | 53.5 [50.4, 56.9] | +4.2 [+1.8, +6.8] | +7.1 [+4.9, +9.4] | 0.756 [0.734, 0.777] |
| stated_letter/lrm (secondary) | 0.628 [0.595, 0.661] | 52.7 [49.6, 55.9] | +3.4 [+0.8, +5.9] | +6.3 [+4.1, +8.5] | 0.731 [0.710, 0.754] |
| full_mean/lrm (secondary) | 0.517 [0.486, 0.548] | 48.0 [44.7, 51.2] | -1.3 [-3.9, +1.1] | +1.6 [-0.6, +3.6] | 0.647 [0.622, 0.669] |
| readout/lrm SHUFFLED labels (neg. control) | 0.595 [0.563, 0.627] | 49.8 [46.5, 53.0] | +0.5 [-2.2, +3.0] | +3.4 [+1.2, +5.6] | 0.720 [0.697, 0.742] |
| conf | 0.508 [0.476, 0.538] | 45.6 [42.6, 48.8] | -3.6 [-6.2, -1.2] | -0.7 [-2.8, +1.3] | 0.577 [0.555, 0.598] |
| mean_tok_lp | 0.508 [0.478, 0.538] | 46.5 [43.4, 49.5] | -2.8 [-5.4, -0.3] | +0.1 [-2.0, +2.2] | 0.481 [0.461, 0.502] |
| cot_len | 0.480 [0.450, 0.511] | 43.4 [40.2, 46.6] | -5.8 [-8.5, -3.4] | -2.9 [-5.1, -0.8] | 0.392 [0.371, 0.414] |
| b0_conf | 0.500 [0.500, 0.500] | 46.4 [44.1, 48.7] | -2.9 [-4.2, -1.7] | +0.0 [+0.0, +0.0] | 0.715 [0.691, 0.739] |

**Negative control** (labels shuffled within question at training): within-q AUC 0.595 [0.563, 0.627]; CI contains 0.5: False **(control deviates from 0.5 - interpret the primary with care)**

b0_conf is constant within a question (within-q AUC 0.5, selection = random by construction).

## Leak check

| check | count |
|---|---|
| n_dev_q | 953 |
| n_dev_groups | 824 |
| dev_uids_in_lrm_train | 0 |
| dev_groups_in_lrm_train_groups | 0 |
| n_demo_uids_in_dev_prompts | 3016 |
| dev_uids_in_dev_prompt_demos | 0 |
| dev_groups_in_dev_prompt_demo_groups | 0 |
| n_demo_uids_in_lrm_train_prompts | 3517 |
| dev_uids_in_lrm_train_prompt_demos | 0 |
| dev_groups_in_lrm_train_prompt_demo_groups | 0 |
| dev_uids_in_test_or_testsub | 0 |
| dev_q_sharing_a_group_with_lrm_train_or_demos | 0 |
| info_dev_prompt_demos_that_are_lrm_train_questions | 637 |

Leak free: **True**; DEV prompt demos match plan: True. demos are TRAIN questions shown with their gold in the prompt; a DEV-prompt demo that is also an lrm_train question is not a DEV leak (no DEV question / group is involved).

Sensitivity row: no DEV question shares a near-duplicate group with lrm_train or any demo: no sensitivity row needed.

## Seed robustness (each seed's rank alone; point estimates)

| classifier | within-q AUC per seed | select - MV pts per seed |
|---|---|---|
| readout/lrm (PRIMARY) | 0.626, 0.626, 0.618, 0.595, 0.613 | +3.4, +1.9, +1.9, +2.4, +3.7 |
| stated_letter/lrm (secondary) | 0.616, 0.589, 0.618, 0.593, 0.602 | +2.3, +1.5, +3.6, +1.7, +1.0 |
| full_mean/lrm (secondary) | 0.497, 0.548, 0.529, 0.509, 0.520 | -3.9, +1.4, -0.2, -1.0, -2.5 |
| readout/lrm SHUFFLED labels (neg. control) | 0.586, 0.563, 0.582, 0.570, 0.583 | +0.3, -0.1, -0.1, -0.3, +0.8 |

## Per subset (exploratory)

| subset | n q | mixed q | readout/lrm (PRIMARY) wq-AUC | stated_letter/lrm (secondary) wq-AUC | full_mean/lrm (secondary) wq-AUC | readout/lrm SHUFFLED labels (neg. control) wq-AUC | conf wq-AUC | primary select - MV pts |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 106 | 46 | 0.611 [0.496, 0.720] | 0.639 [0.515, 0.754] | 0.587 [0.482, 0.680] | 0.572 [0.456, 0.690] | 0.589 [0.478, 0.698] | -3.3 [-8.0, +1.4] |
| code_completion | 25 | 16 | 0.578 [0.385, 0.759] | 0.599 [0.400, 0.778] | 0.531 [0.358, 0.693] | 0.646 [0.462, 0.819] | 0.432 [0.244, 0.616] | +10.0 [-4.0, +25.0] |
| code_repair | 12 | 7 | 0.619 [0.333, 0.905] | 0.583 [0.259, 0.917] | 0.476 [0.179, 0.792] | 0.440 [0.177, 0.704] | 0.369 [0.135, 0.633] | +8.3 [-8.3, +27.1] |
| dbms_sql | 59 | 25 | 0.690 [0.530, 0.838] | 0.530 [0.368, 0.682] | 0.490 [0.337, 0.633] | 0.543 [0.385, 0.701] | 0.550 [0.402, 0.702] | +3.0 [-7.6, +12.7] |
| execution_prediction | 150 | 111 | 0.687 [0.617, 0.754] | 0.680 [0.605, 0.753] | 0.524 [0.454, 0.594] | 0.650 [0.583, 0.717] | 0.535 [0.466, 0.602] | +14.2 [+6.7, +21.8] |
| fill_in_the_middle | 150 | 90 | 0.844 [0.777, 0.904] | 0.787 [0.722, 0.846] | 0.452 [0.384, 0.522] | 0.711 [0.640, 0.782] | 0.521 [0.449, 0.598] | +17.2 [+10.5, +23.7] |
| others | 146 | 74 | 0.489 [0.402, 0.574] | 0.511 [0.429, 0.593] | 0.547 [0.457, 0.637] | 0.463 [0.375, 0.555] | 0.470 [0.391, 0.549] | -5.3 [-11.0, +0.2] |
| programming_syntax | 153 | 70 | 0.650 [0.562, 0.734] | 0.583 [0.508, 0.662] | 0.480 [0.390, 0.564] | 0.596 [0.507, 0.685] | 0.511 [0.430, 0.589] | +1.0 [-5.4, +7.4] |
| software_principles | 152 | 84 | 0.514 [0.428, 0.594] | 0.563 [0.486, 0.645] | 0.551 [0.475, 0.624] | 0.543 [0.474, 0.613] | 0.460 [0.386, 0.536] | -1.5 [-6.7, +4.1] |

## Notes

- Scores: per classifier and seed, the frozen model's logit on every DEV sample is ranked among all DEV samples; the ensemble score is the mean rank over seeds (prereg). Selection = top-scored of the 4 samples (ties: expectation). MV / CWV ties: expectation over tied letters. Within-q AUC = pairwise AUC averaged over questions with mixed correctness. CIs: question-level bootstrap (lq_scale_analysis.Ctx, B = 2000, rng 12345; per-subset rng 7).
- Correctness = forced-readout letter == gold (gold from gold_train.json; DEV = lora_dev subset of TRAIN).
- Wall time 1.8 min.
