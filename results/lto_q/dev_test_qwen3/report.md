# P2 DEV test: frozen readout classifier on unseen DEV questions (qwen3 = Qwen2.5-Coder-3B-Instruct, variant e, k=4)

**VERDICT: GO** - within-q AUC 0.6569 >= 0.55 and selection - MV CI lower bound +0.0121 > 0

Rule (`results/lto_q/LTO_PREREG_P2.json`, sha256 `adcb000d3ef06ebd...`, written before any DEV generation): GO if primary within-q AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0; WEAK if primary within-q AUC >= 0.55 but (selection - MV) CI includes 0 or is below 0; NO_GO if primary within-q AUC < 0.55. per model; across models: report all three models (qwen15 from P1) side by side; the method is said to 'hold across models' only if all three are GO; otherwise report exactly which sizes pass. No re-runs or recipe changes to rescue a model..

Data: `results/lto_q/gen/qwen3/dev_e_m768_k4` + capture `results/lto_q/dev_test_qwen3/capture_qwen3_dev_e`; 3812 samples / 953 DEV questions (469 with mixed correctness); stage-2 accuracy 55.8 [53.5, 58.2]%; all correct 31.5%, all wrong 19.3%; CoT median 76 tokens; stop reasons answer 96.0%, cap 0.1%, eos 3.0%, loop 1.0%.

Integrity: 40 classifier files re-hashed against `FROZEN_DEV_P2_qwen3.json` (frozen 2026-12-17 20:57:53 CST): OK; frozen before DEV generation started (2026-12-17 20:58:27): True; prereg unchanged since freeze: True; classifier code unchanged since freeze: True {'lto_q/lq_train_classifiers.py': True, 'lto_q/lq_scale_analysis.py': True, 'lto_q/lq_common.py': True, 'lto/lto_analyze.py': True, 'lto_q/lq_models.py': True}. Capture parity (full_mean vs saved latents): median cos 1.000000, min-layer cos > 0.99 for 100.0% -> OK. Gold: lq_common.load_gold_train() (results/boost/gold_train.json), agrees with B0 gold: True, dataset items mismatches: 0.

## Primary: qwen3_e_readout_lrm_lrmtrain1500_v1 (5-seed rank-mean ensemble, frozen)

- within-question AUC: **0.657 [0.620, 0.693]** over 469 mixed questions (threshold 0.55)
- selection accuracy 62.4 [59.4, 65.5]%; selection - MV **+3.5 [+1.2, +5.7] pts**; selection - random +6.6 [+4.5, +8.5] pts; selection - CWV +3.4 [+0.9, +5.6] pts
- pooled AUC 0.804 [0.784, 0.824]
- TRAIN-CV reference: none for P2 models (no capture-test CV was run; not part of the P2 prereg)
- B0 direct baseline from `results/boost/qwen3/base/direct_trainx.pt` (reported alongside; the prereg's known risk: a GO for selection vs MV does not imply beating B0 direct)

## Baselines (question level, %)

| random | MV | CWV | oracle | B0 direct | MV - random pts | CWV - MV pts |
|---|---|---|---|---|---|---|
| 55.8 [53.5, 58.2] | 58.9 [56.0, 61.8] | 59.1 [56.0, 62.2] | 80.7 [78.2, 83.2] | 59.9 [56.9, 63.1] | +3.1 [+1.9, +4.3] | +0.2 [-0.8, +1.2] |

## All scorers (primary, secondaries / control / non-latent are exploratory)

| scorer | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] | pooled AUC [CI] |
|---|---|---|---|---|---|
| readout/lrm (PRIMARY) | 0.657 [0.620, 0.693] | 62.4 [59.4, 65.5] | +3.5 [+1.2, +5.7] | +6.6 [+4.5, +8.5] | 0.804 [0.784, 0.824] |
| stated_letter/lrm (secondary) | 0.646 [0.610, 0.681] | 61.6 [58.4, 64.6] | +2.7 [+0.3, +5.1] | +5.7 [+3.6, +7.7] | 0.800 [0.779, 0.820] |
| full_mean/lrm (secondary) | 0.543 [0.509, 0.576] | 58.0 [54.8, 61.1] | -0.9 [-3.1, +1.3] | +2.2 [+0.2, +4.1] | 0.684 [0.661, 0.707] |
| readout/lrm SHUFFLED labels (neg. control) | 0.559 [0.526, 0.592] | 58.2 [55.1, 61.3] | -0.7 [-2.9, +1.5] | +2.4 [+0.4, +4.4] | 0.755 [0.733, 0.776] |
| conf | 0.568 [0.533, 0.603] | 58.0 [55.1, 61.2] | -0.9 [-3.1, +1.5] | +2.2 [+0.2, +4.3] | 0.688 [0.665, 0.709] |
| mean_tok_lp | 0.520 [0.487, 0.552] | 56.6 [53.5, 59.8] | -2.4 [-4.6, -0.1] | +0.7 [-1.2, +2.7] | 0.515 [0.493, 0.538] |
| cot_len | 0.499 [0.466, 0.532] | 55.9 [52.7, 59.0] | -3.0 [-5.5, -0.4] | +0.0 [-2.1, +2.2] | 0.394 [0.372, 0.416] |
| b0_conf | 0.500 [0.500, 0.500] | 55.8 [53.5, 58.2] | -3.1 [-4.3, -1.9] | +0.0 [+0.0, +0.0] | 0.750 [0.728, 0.772] |

**Between-question-only reference** (readout/lrm trained with labels shuffled within question; P2 control_interpretation_note: it keeps between-question / difficulty information, so it is NOT expected at 0.5 - P1 qwen15 gave 0.595 - and it does not change the verdict): within-q AUC 0.559 [0.526, 0.592]. Primary - control (paired question bootstrap): within-q AUC 0.098 [0.062, 0.137], selection +4.2 [+2.0, +6.5] pts.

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
| readout/lrm (PRIMARY) | 0.631, 0.631, 0.658, 0.619, 0.628 | +1.9, +1.6, +3.8, +1.8, +1.9 |
| stated_letter/lrm (secondary) | 0.617, 0.606, 0.630, 0.626, 0.623 | +1.2, +0.9, +1.8, +1.4, +1.6 |
| full_mean/lrm (secondary) | 0.539, 0.523, 0.531, 0.532, 0.542 | -0.3, -1.6, -1.3, -1.2, -1.7 |
| readout/lrm SHUFFLED labels (neg. control) | 0.531, 0.556, 0.537, 0.556, 0.521 | -1.8, -0.3, -2.3, +0.7, -2.9 |

## Per subset (exploratory)

| subset | n q | mixed q | readout/lrm (PRIMARY) wq-AUC | stated_letter/lrm (secondary) wq-AUC | full_mean/lrm (secondary) wq-AUC | readout/lrm SHUFFLED labels (neg. control) wq-AUC | conf wq-AUC | primary select - MV pts |
|---|---|---|---|---|---|---|---|---|
| api_frameworks | 106 | 24 | 0.663 [0.483, 0.831] | 0.632 [0.462, 0.783] | 0.608 [0.460, 0.747] | 0.705 [0.562, 0.826] | 0.639 [0.491, 0.780] | -2.8 [-6.6, +0.5] |
| code_completion | 25 | 11 | 0.652 [0.416, 0.870] | 0.636 [0.379, 0.869] | 0.371 [0.167, 0.591] | 0.409 [0.167, 0.667] | 0.553 [0.346, 0.750] | +8.0 [-10.0, +24.0] |
| code_repair | 12 | 6 | 0.639 [0.416, 0.889] | 0.639 [0.333, 0.854] | 0.694 [0.500, 0.889] | 0.458 [0.100, 0.844] | 0.708 [0.433, 1.000] | +2.1 [-14.6, +25.0] |
| dbms_sql | 59 | 25 | 0.463 [0.326, 0.604] | 0.550 [0.387, 0.711] | 0.443 [0.289, 0.606] | 0.477 [0.326, 0.625] | 0.563 [0.424, 0.708] | +1.3 [-6.8, +9.3] |
| execution_prediction | 150 | 103 | 0.663 [0.585, 0.737] | 0.645 [0.566, 0.721] | 0.458 [0.382, 0.539] | 0.494 [0.424, 0.565] | 0.566 [0.497, 0.632] | +5.0 [-1.5, +11.3] |
| fill_in_the_middle | 150 | 85 | 0.886 [0.828, 0.939] | 0.947 [0.910, 0.977] | 0.602 [0.534, 0.670] | 0.697 [0.619, 0.779] | 0.518 [0.436, 0.597] | +15.5 [+9.3, +21.8] |
| others | 146 | 61 | 0.657 [0.562, 0.743] | 0.559 [0.463, 0.657] | 0.585 [0.493, 0.671] | 0.571 [0.477, 0.668] | 0.542 [0.448, 0.635] | +1.5 [-3.6, +6.7] |
| programming_syntax | 153 | 79 | 0.584 [0.498, 0.670] | 0.572 [0.482, 0.662] | 0.563 [0.482, 0.639] | 0.571 [0.487, 0.654] | 0.553 [0.466, 0.637] | +2.3 [-3.4, +8.0] |
| software_principles | 152 | 75 | 0.529 [0.433, 0.625] | 0.494 [0.402, 0.586] | 0.564 [0.478, 0.649] | 0.482 [0.394, 0.569] | 0.634 [0.551, 0.716] | -2.0 [-8.9, +4.4] |

## Notes

- Scores: per classifier and seed, the frozen model's logit on every DEV sample is ranked among all DEV samples; the ensemble score is the mean rank over seeds (prereg). Selection = top-scored of the 4 samples (ties: expectation). MV / CWV ties: expectation over tied letters. Within-q AUC = pairwise AUC averaged over questions with mixed correctness. CIs: question-level bootstrap (lq_scale_analysis.Ctx, B = 2000, rng 12345; per-subset rng 7).
- Correctness = forced-readout letter == gold (gold from gold_train.json; DEV = lora_dev subset of TRAIN).
- Wall time 2.6 min.
