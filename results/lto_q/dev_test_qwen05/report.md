# P2 DEV test: frozen readout classifier on unseen DEV questions (qwen05 = Qwen2.5-Coder-0.5B-Instruct, variant e, k=4)

**VERDICT: GO** - within-q AUC 0.5693 >= 0.55 and selection - MV CI lower bound +0.0100 > 0

Rule (`results/lto_q/LTO_PREREG_P2.json`, sha256 `adcb000d3ef06ebd...`, written before any DEV generation): GO if primary within-q AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if primary within-q AUC >= 0.55 but (selection - MV) CI includes 0 or is below 0; NO_GO if primary within-q AUC < 0.55. per model; across models: report all three models (qwen15 from P1) side by side; the method is said to 'hold across models' only if all three are GO; otherwise report exactly which sizes pass. No re-runs or recipe changes to rescue a model..

Data: `results/lto_q/gen/qwen05/dev_e_m768_k4` + capture `results/lto_q/dev_test_qwen05/capture_qwen05_dev_e`; 3812 samples / 953 DEV questions (678 with mixed correctness); stage-2 accuracy 29.4 [27.8, 30.9]%; all correct 1.5%, all wrong 27.4%; CoT median 160 tokens; stop reasons answer 65.8%, cap 1.4%, eos 24.5%, loop 8.4%.

Integrity: 40 classifier files re-hashed against `FROZEN_DEV_P2_qwen05.json` (frozen 2026-12-17 15:15:08 CST): OK; frozen before DEV generation started (2026-12-17 15:15:27): True; prereg unchanged since freeze: True; classifier code unchanged since freeze: True {'lto_q/lq_train_classifiers.py': True, 'lto_q/lq_scale_analysis.py': True, 'lto_q/lq_common.py': True, 'lto/lto_analyze.py': True, 'lto_q/lq_models.py': True}. Capture parity (full_mean vs saved latents): median cos 1.000000, min-layer cos > 0.99 for 100.0% -> OK. Gold: lq_common.load_gold_train() (results/boost/gold_train.json), agrees with B0 gold: True, dataset items mismatches: 0.

## Primary: qwen05_e_readout_lrm_lrmtrain1500_v1 (5-seed rank-mean ensemble, frozen)

- within-question AUC: **0.569 [0.541, 0.597]** over 678 mixed questions (threshold 0.55)
- selection accuracy 34.9 [32.0, 37.9]%; selection - MV **+3.8 [+1.0, +6.7] pts**; selection - random +5.6 [+3.1, +7.9] pts; selection - CWV +3.8 [+0.7, +7.0] pts
- pooled AUC 0.566 [0.544, 0.589]
- TRAIN-CV reference: none for P2 models (no capture-test CV was run; not part of the P2 prereg)
- B0 direct baseline from `results/boost/qwen05/base/direct_trainx.pt` (reported alongside; the prereg's known risk: a GO for selection vs MV does not imply beating B0 direct)

## Baselines (question level, %)

| random | MV | CWV | oracle | B0 direct | MV - random pts | CWV - MV pts |
|---|---|---|---|---|---|---|
| 29.4 [27.8, 30.9] | 31.1 [28.4, 33.8] | 31.2 [28.2, 34.1] | 72.6 [69.7, 75.2] | 29.9 [27.2, 32.9] | +1.8 [+0.1, +3.4] | +0.0 [-1.2, +1.2] |

## All scorers (primary, secondaries / control / non-latent are exploratory)

| scorer | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] | pooled AUC [CI] |
|---|---|---|---|---|---|
| readout/lrm (PRIMARY) | 0.569 [0.541, 0.597] | 34.9 [32.0, 37.9] | +3.8 [+1.0, +6.7] | +5.6 [+3.1, +7.9] | 0.566 [0.544, 0.589] |
| stated_letter/lrm (secondary) | 0.534 [0.508, 0.561] | 32.6 [29.7, 35.7] | +1.5 [-1.3, +4.4] | +3.3 [+0.8, +5.7] | 0.548 [0.527, 0.570] |
| full_mean/lrm (secondary) | 0.517 [0.490, 0.545] | 30.1 [27.2, 33.2] | -1.0 [-4.2, +2.0] | +0.8 [-1.8, +3.3] | 0.509 [0.490, 0.530] |
| readout/lrm SHUFFLED labels (neg. control) | 0.534 [0.506, 0.562] | 32.0 [29.1, 34.8] | +0.9 [-2.2, +3.8] | +2.6 [+0.1, +5.1] | 0.544 [0.522, 0.565] |
| conf | 0.499 [0.470, 0.527] | 28.6 [25.8, 31.6] | -2.5 [-5.4, +0.5] | -0.7 [-3.1, +1.8] | 0.512 [0.492, 0.534] |
| mean_tok_lp | 0.497 [0.469, 0.524] | 29.3 [26.4, 32.2] | -1.9 [-5.0, +1.2] | -0.1 [-2.6, +2.4] | 0.494 [0.473, 0.515] |
| cot_len | 0.484 [0.456, 0.511] | 29.2 [26.4, 32.2] | -1.9 [-4.9, +0.9] | -0.1 [-2.6, +2.3] | 0.477 [0.456, 0.497] |
| b0_conf | 0.500 [0.500, 0.500] | 29.4 [27.8, 30.9] | -1.8 [-3.4, -0.1] | +0.0 [+0.0, +0.0] | 0.534 [0.510, 0.557] |

**Between-question-only reference** (readout/lrm trained with labels shuffled within question; P2 control_interpretation_note: it keeps between-question / difficulty information, so it is NOT expected at 0.5 - P1 qwen15 gave 0.595 - and it does not change the verdict): within-q AUC 0.534 [0.506, 0.562]. Primary - control (paired question bootstrap): within-q AUC 0.035 [0.004, 0.066], selection +2.9 [+0.0, +5.9] pts.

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
| readout/lrm (PRIMARY) | 0.544, 0.568, 0.540, 0.545, 0.560 | +1.0, +2.5, +0.2, +0.8, +2.6 |
| stated_letter/lrm (secondary) | 0.534, 0.522, 0.531, 0.503, 0.537 | -0.1, -0.6, +0.6, -2.3, -0.1 |
| full_mean/lrm (secondary) | 0.516, 0.515, 0.495, 0.517, 0.493 | +0.0, -0.7, -2.2, -1.1, -3.5 |
| readout/lrm SHUFFLED labels (neg. control) | 0.520, 0.524, 0.511, 0.536, 0.528 | -0.1, -0.5, -1.3, +1.1, +0.1 |

## Per subset (exploratory)

| subset | n q | mixed q | readout/lrm (PRIMARY) wq-AUC | stated_letter/lrm (secondary) wq-AUC | full_mean/lrm (secondary) wq-AUC | readout/lrm SHUFFLED labels (neg. control) wq-AUC | conf wq-AUC | primary select - MV pts |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 106 | 75 | 0.571 [0.498, 0.648] | 0.607 [0.532, 0.680] | 0.533 [0.455, 0.610] | 0.510 [0.420, 0.598] | 0.448 [0.360, 0.532] | -1.4 [-9.0, +5.9] |
| code_completion | 25 | 12 | 0.653 [0.467, 0.823] | 0.542 [0.348, 0.741] | 0.611 [0.433, 0.783] | 0.500 [0.319, 0.694] | 0.340 [0.185, 0.508] | -3.0 [-18.0, +10.0] |
| code_repair | 12 | 8 | 0.677 [0.444, 0.889] | 0.354 [0.114, 0.608] | 0.604 [0.342, 0.833] | 0.479 [0.167, 0.778] | 0.427 [0.167, 0.679] | +8.3 [-16.7, +33.3] |
| dbms_sql | 59 | 38 | 0.682 [0.566, 0.793] | 0.621 [0.509, 0.739] | 0.414 [0.299, 0.541] | 0.614 [0.502, 0.726] | 0.542 [0.419, 0.657] | +15.7 [+4.2, +27.1] |
| execution_prediction | 150 | 108 | 0.492 [0.421, 0.563] | 0.451 [0.381, 0.521] | 0.452 [0.382, 0.523] | 0.510 [0.436, 0.580] | 0.425 [0.365, 0.485] | +2.7 [-4.7, +9.7] |
| fill_in_the_middle | 150 | 108 | 0.580 [0.513, 0.646] | 0.547 [0.480, 0.611] | 0.511 [0.445, 0.573] | 0.505 [0.432, 0.574] | 0.485 [0.413, 0.552] | +2.0 [-6.5, +10.7] |
| others | 146 | 101 | 0.567 [0.501, 0.633] | 0.524 [0.452, 0.593] | 0.540 [0.472, 0.607] | 0.470 [0.399, 0.543] | 0.476 [0.410, 0.538] | -1.2 [-8.2, +5.3] |
| programming_syntax | 153 | 115 | 0.608 [0.537, 0.680] | 0.557 [0.494, 0.624] | 0.549 [0.484, 0.614] | 0.592 [0.522, 0.663] | 0.548 [0.482, 0.614] | +12.3 [+4.7, +20.1] |
| software_principles | 152 | 113 | 0.541 [0.465, 0.614] | 0.524 [0.456, 0.589] | 0.540 [0.477, 0.604] | 0.581 [0.509, 0.649] | 0.594 [0.521, 0.665] | +2.8 [-4.6, +9.7] |

## Notes

- Scores: per classifier and seed, the frozen model's logit on every DEV sample is ranked among all DEV samples; the ensemble score is the mean rank over seeds (prereg). Selection = top-scored of the 4 samples (ties: expectation). MV / CWV ties: expectation over tied letters. Within-q AUC = pairwise AUC averaged over questions with mixed correctness. CIs: question-level bootstrap (lq_scale_analysis.Ctx, B = 2000, rng 12345; per-subset rng 7).
- Correctness = forced-readout letter == gold (gold from gold_train.json; DEV = lora_dev subset of TRAIN).
- Wall time 1.4 min.
