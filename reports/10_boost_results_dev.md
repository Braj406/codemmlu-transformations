# 10 (DEV) - CodeMMLU boosting: train-only development numbers

**These are NOT test results.** All numbers come from `boost/evaluate.py --dev`: 317 TRAIN_X fold-0 items
(40 per subset; code_repair 12, code_completion 25, fill_in_the_middle 40), outer 5-fold grouped CV with
every hyperparameter chosen by an inner 4-fold grouped CV on the outer training fold (nested). TEST and
gold_test.json were not touched. n is small: a 95% CI is roughly ±5-7 points, so these numbers only rank
methods and flag problems; they cannot show the pre-registered +4 bar.

Source: `results/boost/dev/eval_dev/eval_results.json` (created 2026-12-15 11:30:35, split sha256 197ab9c3fa8e).

## Gains per method across the three models

![gain vs B0](../results/boost/dev/eval_dev/figs/gain_vs_b0.png)

![gain vs CB*](../results/boost/dev/eval_dev/figs/gain_vs_cbstar.png)

![gain vs B12](../results/boost/dev/eval_dev/figs/gain_vs_b12.png)

## Results table

| model | method | kind | items | n | cost | acc | macro | bal-letter | Δ vs B0 (95% CI) | p perm (Holm) | McNemar p | Δ macro vs B0 | Δ vs CB* (95% CI) | Δ vs B7 | Δ vs B12 (95% CI) | subsets Δ>0 | conc. flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen05 | m5_lora | method | ALL | 317 | 1 | 37.9 | 36.3 | 36.0 | +8.8 (+3.1 to +14.5) | 0.0050 (0.0200) | 0.0026 | +7.3 (+1.5 to +12.9) | +1.3 (-6.3 to +8.8) | +2.5 | -5.0 (-12.2 to +2.2) | 7 |  |
| qwen05 | m3_stack | method | ALL | 317 | n | 36.6 | 36.3 | 31.6 | +7.6 (+0.9 to +14.2) | 0.0410 (0.1230) | 0.0338 | +7.3 (+0.5 to +14.2) | +0.0 (-1.6 to +1.6) | +1.3 | -6.3 (-9.7 to -2.9) | 6 |  |
| qwen05 | m1_probe_ans | method | ALL | 317 | 1 | 31.9 | 34.6 | 29.9 | +2.8 (-3.8 to +9.5) | 0.4909 | 0.4847 | +5.6 (-1.5 to +12.6) | -4.7 (-11.2 to +1.6) | -3.5 | -11.0 (-17.3 to -4.7) | 4 | YES |
| qwen05 | m2_probe_opt | method | ALL | 317 | 1 | 42.6 | 47.3 | 41.3 | +13.6 (+6.9 to +20.3) | 0.0007 | 0.0003 | +18.3 (+11.6 to +24.9) | +6.0 (-0.6 to +12.6) | +7.3 | -0.3 (-6.8 to +6.0) | 5 |  |
| qwen05 | m4_knn_icl | method | ALL | 317 | 1 (long) | 34.1 | 33.1 | 31.3 | +5.0 (+0.0 to +10.0) | 0.0707 | 0.0722 | +4.1 (-1.8 to +10.1) | -2.5 (-9.0 to +3.9) | -1.3 | -8.8 (-15.4 to -2.2) | 4 |  |
| qwen05 | m5_lora_noaug | control | ALL | 317 | 1 | 40.4 | 39.6 | 38.2 | +11.4 (+5.2 to +17.5) | 0.0007 | 0.0004 | +10.6 (+3.3 to +17.9) | +3.8 (-3.2 to +10.9) | +5.0 | -2.5 (-9.2 to +4.1) | 6 |  |
| qwen05 | m5_lora_lm | control | ALL | 317 | 1 | 29.3 | 28.3 | 28.0 | +0.3 (-5.4 to +6.1) | 1.0000 | 1.0000 | -0.7 (-6.8 to +5.6) | -7.3 (-13.3 to -1.0) | -6.0 | -13.6 (-19.5 to -7.5) | 5 | YES |
| qwen05 | cbstar | baseline | ALL | 317 | 1 | 36.6 | 35.8 | 31.4 | +7.6 (+0.9 to +14.2) | 0.0407 | 0.0338 | +6.8 (+0.2 to +13.6) |  | +1.3 | -6.3 (-9.8 to -2.8) | 6 |  |
| qwen05 | b12_artifact_plus | baseline | ALL | 317 | 1 | 42.9 | 45.9 | 37.6 | +13.9 (+7.1 to +20.6) | 0.0004 | 0.0003 | +16.9 (+9.4 to +24.3) | +6.3 (+2.8 to +9.8) | +7.6 |  | 7 |  |
| qwen05 | b11_textprior | baseline | ALL | 317 | 0 | 42.9 | 45.3 | 36.8 | +13.9 (+6.6 to +21.1) | 0.0006 | 0.0005 | +16.3 (+8.4 to +24.0) | +6.3 (+2.2 to +10.5) | +7.6 | +0.0 (-3.6 to +3.5) | 7 |  |
| qwen05 | b7_artifact | baseline | ALL | 317 | 1 | 35.3 | 33.9 | 29.7 | +6.3 (+0.0 to +12.6) | 0.0820 | 0.0670 | +4.9 (-1.6 to +11.3) | -1.3 (-5.1 to +2.6) |  | -7.6 (-12.1 to -3.1) | 4 |  |
| qwen05 | b5_choicesonly | baseline | ALL | 317 | 0 | 38.2 | 37.4 | 31.8 | +9.1 (+1.9 to +16.3) | 0.0266 | 0.0197 | +8.4 (+0.6 to +16.0) | +1.6 (-2.8 to +5.8) | +2.8 | -4.7 (-9.3 to +0.0) | 5 |  |
| qwen05 | b2ii_biasvs | baseline | ALL | 317 | 1 | 36.6 | 35.8 | 31.4 | +7.6 (+0.9 to +14.2) | 0.0407 | 0.0338 | +6.8 (+0.2 to +13.6) | +0.0 (+0.0 to +0.0) | +1.3 | -6.3 (-9.8 to -2.8) | 6 |  |
| qwen05 | b2i_batchcal | baseline | ALL | 317 | 1 | 30.6 | 29.2 | 30.0 | +1.6 (-3.2 to +6.3) | 0.6221 | 0.6147 | +0.2 (-4.8 to +5.3) | -6.0 (-12.9 to +0.9) | -4.7 | -12.3 (-18.9 to -5.8) | 4 | YES |
| qwen05 | b2iii_contextual | baseline | ALL | 317 | 1 | 25.6 | 25.6 | 25.6 | -3.5 (-7.4 to +0.3) | 0.1188 | 0.0989 | -3.4 (-6.9 to +0.1) | -11.0 (-18.2 to -3.8) | -9.8 | -17.4 (-24.5 to -10.1) | 1 |  |
| qwen05 | b1_prior | baseline | ALL | 317 | 0 | 31.2 | 31.1 | 27.6 | +2.2 (-4.7 to +9.3) | 0.6140 | 0.6057 | +2.1 (-5.4 to +9.8) | -5.4 (-9.4 to -1.2) | -4.1 | -11.7 (-16.7 to -6.6) | 5 | YES |
| qwen05 | b6_randdemo | baseline | ALL | 317 | 1 (long) | 31.2 | 30.8 | 29.1 | +2.2 (-3.5 to +7.7) | 0.5136 | 0.5052 | +1.8 (-4.5 to +8.1) | -5.4 (-11.9 to +1.3) | -4.1 | -11.7 (-18.2 to -5.3) | 5 |  |
| qwen05 | b0_zeroshot | baseline | ALL | 317 | 1 | 29.0 | 29.0 | 27.8 |  |  |  |  | -7.6 (-14.2 to -0.9) | -6.3 | -13.9 (-20.6 to -7.1) |  |  |
| qwen15 | m3_stack | method | ALL | 317 | n | 45.7 | 43.4 | 43.8 | +1.6 (-3.5 to +6.6) | 0.6127 (0.6127) | 0.6201 | +1.2 (-4.3 to +7.0) | -1.6 (-4.2 to +1.0) | -2.2 | -7.9 (-12.1 to -3.8) | 4 | YES |
| qwen15 | m1_probe_ans | method | ALL | 317 | 1 | 45.4 | 43.4 | 43.2 | +1.3 (-4.0 to +6.6) | 0.7221 | 0.7275 | +1.3 (-4.3 to +6.9) | -1.9 (-7.4 to +3.7) | -2.5 | -8.2 (-14.2 to -2.2) | 3 | YES |
| qwen15 | m2_probe_opt | method | ALL | 317 | 1 | 55.8 | 59.9 | 54.9 | +11.7 (+4.9 to +18.4) | 0.0026 | 0.0017 | +17.8 (+11.0 to +24.7) | +8.5 (+1.9 to +15.0) | +7.9 | +2.2 (-3.8 to +8.2) | 4 |  |
| qwen15 | m4_knn_icl | method | ALL | 317 | 1 (long) | 46.7 | 43.6 | 48.3 | +2.5 (-2.2 to +7.0) | 0.3639 | 0.3497 | +1.4 (-3.8 to +6.3) | -0.6 (-7.5 to +6.1) | -1.3 | -6.9 (-13.4 to -0.6) | 4 | YES |
| qwen15 | cbstar | baseline | ALL | 317 | 1 | 47.3 | 45.9 | 44.5 | +3.2 (-2.5 to +8.9) | 0.3225 | 0.3082 | +3.8 (-2.7 to +10.5) |  | -0.6 | -6.3 (-10.3 to -2.5) | 5 | YES |
| qwen15 | b12_artifact_plus | baseline | ALL | 317 | 1 | 53.6 | 55.5 | 51.3 | +9.5 (+4.1 to +15.1) | 0.0036 | 0.0026 | +13.4 (+7.4 to +19.6) | +6.3 (+2.5 to +10.3) | +5.7 |  | 5 | YES |
| qwen15 | b11_textprior | baseline | ALL | 317 | 0 | 42.9 | 45.3 | 36.8 | -1.3 (-9.5 to +6.8) | 0.8328 | 0.8241 | +3.1 (-5.4 to +11.6) | -4.4 (-10.8 to +1.9) | -5.0 | -10.7 (-17.1 to -4.4) | 4 |  |
| qwen15 | b7_artifact | baseline | ALL | 317 | 1 | 47.9 | 46.8 | 45.7 | +3.8 (-1.9 to +9.6) | 0.2499 | 0.2354 | +4.6 (-1.9 to +11.3) | +0.6 (-3.3 to +4.5) |  | -5.7 (-9.5 to -1.9) | 5 | YES |
| qwen15 | b5_choicesonly | baseline | ALL | 317 | 0 | 38.2 | 37.4 | 31.8 | -6.0 (-14.1 to +1.9) | 0.1977 | 0.1759 | -4.8 (-13.6 to +4.0) | -9.1 (-15.6 to -2.6) | -9.8 | -15.5 (-22.3 to -8.8) | 5 |  |
| qwen15 | b2ii_biasvs | baseline | ALL | 317 | 1 | 47.3 | 45.9 | 44.5 | +3.2 (-2.5 to +8.9) | 0.3225 | 0.3082 | +3.8 (-2.7 to +10.5) | +0.0 (+0.0 to +0.0) | -0.6 | -6.3 (-10.3 to -2.5) | 5 | YES |
| qwen15 | b2i_batchcal | baseline | ALL | 317 | 1 | 42.0 | 39.1 | 41.6 | -2.2 (-6.3 to +1.6) | 0.3504 | 0.3240 | -3.1 (-7.1 to +0.7) | -5.4 (-10.3 to -0.6) | -6.0 | -11.7 (-16.6 to -6.9) | 2 |  |
| qwen15 | b1_prior | baseline | ALL | 317 | 0 | 31.2 | 31.1 | 27.6 | -12.9 (-20.4 to -5.4) | 0.0037 | 0.0018 | -11.1 (-18.8 to -3.1) | -16.1 (-22.2 to -9.8) | -16.7 | -22.4 (-28.8 to -15.8) | 4 |  |
| qwen15 | b6_randdemo | baseline | ALL | 317 | 1 (long) | 46.4 | 43.1 | 47.6 | +2.2 (-1.9 to +6.1) | 0.3789 | 0.3713 | +1.0 (-3.7 to +5.6) | -0.9 (-7.3 to +5.4) | -1.6 | -7.3 (-13.3 to -1.3) | 3 | YES |
| qwen15 | b0_zeroshot | baseline | ALL | 317 | 1 | 44.2 | 42.2 | 45.6 |  |  |  |  | -3.2 (-8.9 to +2.5) | -3.8 | -9.5 (-15.1 to -4.1) |  |  |
| qwen3 | m3_stack | method | ALL | 317 | n | 55.2 | 55.3 | 53.6 | +3.5 (+0.3 to +6.7) | 0.0569 (0.1230) | 0.0522 | +3.9 (+0.7 to +7.3) | +2.2 (+0.3 to +4.4) | -0.6 | -3.5 (-7.1 to +0.0) | 5 | YES |
| qwen3 | m1_probe_ans | method | ALL | 317 | 1 | 54.3 | 52.9 | 52.3 | +2.5 (-2.3 to +7.5) | 0.3967 | 0.3742 | +1.4 (-4.4 to +7.2) | +1.3 (-3.4 to +6.0) | -1.6 | -4.4 (-9.4 to +0.6) | 3 | YES |
| qwen3 | m2_probe_opt | method | ALL | 317 | 1 | 59.0 | 61.4 | 57.0 | +7.3 (+1.9 to +12.5) | 0.0223 | 0.0165 | +10.0 (+4.6 to +15.5) | +6.0 (+0.9 to +11.0) | +3.2 | +0.3 (-4.4 to +5.1) | 4 | YES |
| qwen3 | m4_knn_icl | method | ALL | 317 | 1 (long) | 60.3 | 59.3 | 58.9 | +8.5 (+4.6 to +12.4) | 0.0003 | 0.0001 | +7.8 (+4.0 to +11.6) | +7.3 (+3.0 to +11.6) | +4.4 | +1.6 (-3.4 to +6.5) | 6 |  |
| qwen3 | cbstar | baseline | ALL | 317 | 1 | 53.0 | 51.7 | 51.5 | +1.3 (-1.9 to +4.4) | 0.5757 | 0.5716 | +0.3 (-3.8 to +4.4) |  | -2.8 | -5.7 (-9.6 to -1.9) | 2 | YES |
| qwen3 | b12_artifact_plus | baseline | ALL | 317 | 1 | 58.7 | 58.7 | 57.1 | +6.9 (+2.9 to +11.0) | 0.0036 | 0.0032 | +7.3 (+3.2 to +11.5) | +5.7 (+1.9 to +9.6) | +2.8 |  | 5 | YES |
| qwen3 | b11_textprior | baseline | ALL | 317 | 0 | 42.9 | 45.3 | 36.8 | -8.8 (-16.3 to -1.3) | 0.0463 | 0.0336 | -6.2 (-14.3 to +2.1) | -10.1 (-17.2 to -2.8) | -12.9 | -15.8 (-22.4 to -9.2) | 2 |  |
| qwen3 | b7_artifact | baseline | ALL | 317 | 1 | 55.8 | 53.1 | 54.0 | +4.1 (+0.0 to +8.3) | 0.0886 | 0.0854 | +1.7 (-3.9 to +7.6) | +2.8 (-0.3 to +6.1) |  | -2.8 (-6.6 to +0.9) | 3 | YES |
| qwen3 | b5_choicesonly | baseline | ALL | 317 | 0 | 38.2 | 37.4 | 31.8 | -13.6 (-21.0 to -6.1) | 0.0010 | 0.0008 | -14.1 (-22.5 to -5.5) | -14.8 (-21.9 to -7.8) | -17.7 | -20.5 (-27.5 to -13.6) | 1 |  |
| qwen3 | b2ii_biasvs | baseline | ALL | 317 | 1 | 56.2 | 54.1 | 54.0 | +4.4 (+0.3 to +8.6) | 0.0680 | 0.0649 | +2.6 (-2.7 to +8.0) | +3.2 (+0.3 to +5.9) | +0.3 | -2.5 (-6.4 to +1.3) | 3 | YES |
| qwen3 | b2i_batchcal | baseline | ALL | 317 | 1 | 49.8 | 49.1 | 50.7 | -1.9 (-5.4 to +1.6) | 0.3932 | 0.3616 | -2.3 (-5.9 to +1.1) | -3.2 (-7.0 to +0.9) | -6.0 | -8.8 (-13.3 to -4.4) | 2 |  |
| qwen3 | b1_prior | baseline | ALL | 317 | 0 | 31.2 | 31.1 | 27.6 | -20.5 (-27.5 to -13.3) | 0.0001 | 0.0000 | -20.3 (-27.9 to -12.8) | -21.8 (-28.6 to -14.8) | -24.6 | -27.4 (-34.1 to -20.8) | 1 |  |
| qwen3 | b6_randdemo | baseline | ALL | 317 | 1 (long) | 55.2 | 54.8 | 54.4 | +3.5 (-0.3 to +7.1) | 0.1055 | 0.0989 | +3.4 (-0.1 to +6.8) | +2.2 (-2.0 to +6.5) | -0.6 | -3.5 (-8.2 to +1.0) | 5 | YES |
| qwen3 | b0_zeroshot | baseline | ALL | 317 | 1 | 51.7 | 51.4 | 51.2 |  |  |  |  | -1.3 (-4.4 to +1.9) | -4.1 | -6.9 (-11.0 to -2.9) |  |  |

Columns: acc = micro accuracy; macro = mean of the 9 subset accuracies; bal-letter = mean per-gold-letter
accuracy over A-D; cost = forward passes per item (n = number of options); conc. flag = more than 70% of
the net gain over B0 comes from one subset.

## CB* selection (train only)

- qwen05: {"candidates": ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs", "b2iii_contextual"], "chosen_per_fold": ["b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs"]}
- qwen15: {"candidates": ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs"], "chosen_per_fold": ["b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs", "b2ii_biasvs"]}
- qwen3: {"candidates": ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs"], "chosen_per_fold": ["b0_zeroshot", "b2ii_biasvs", "b2ii_biasvs", "b0_zeroshot", "b2ii_biasvs"]}

## Pre-registered success rule (section 6.2, with the D-B12 co-primary condition of 2026-12-15)

| method | label | success on all 3 models | AI-venue strength | per model: pt>=4 / CI>0 & Holm p<.05 / CI vs CB*>0 / balanced-letter / CI vs B12>0 |
|---|---|---|---|---|
| m5_lora | primary | no | no | qwen05: Y/Y/n/Y/n; qwen15: n/a; qwen3: n/a |
| m3_stack | primary | no | no | qwen05: Y/n/n/n/n; qwen15: n/n/n/n/n; qwen3: n/n/Y/Y/n |
| m1_probe_ans | secondary | no | no | qwen05: n/n/n/Y/n; qwen15: n/n/n/n/n; qwen3: n/n/n/n/n |
| m2_probe_opt | secondary | no | no | qwen05: Y/Y/n/Y/n; qwen15: Y/Y/Y/Y/n; qwen3: Y/Y/Y/Y/n |
| m4_knn_icl | secondary | no | no | qwen05: Y/n/n/Y/n; qwen15: n/n/n/Y/n; qwen3: Y/Y/Y/Y/n |

A method missing on any model (n/a) cannot pass. D-B12: on every model the 95% CI lower bound of
Delta vs B12 (B0 + B11 artifact features) must also be > 0. In dev mode the rule is shown only as a preview.

## D-KNOW secondary endpoint: knowledge subsets only (artifact-free slice)

Subsets: api_frameworks, dbms_sql, others, programming_syntax, software_principles. Pre-registered 2026-12-15, not part of the success rule.

| model | method | n | acc | Δ vs B0 (95% CI) | Δ vs CB* (95% CI) | Δ vs B12 (95% CI) |
|---|---|---|---|---|---|---|
| qwen05 | m5_lora | 200 | 39.0 | +5.0 (-1.5 to +11.6) | +4.0 (-5.0 to +12.8) | +4.5 (-4.1 to +13.2) |
| qwen05 | m3_stack | 200 | 35.5 | +1.5 (-6.9 to +10.0) | +0.5 (+0.0 to +1.5) | +1.0 (-2.6 to +4.6) |
| qwen05 | m1_probe_ans | 200 | 26.0 | -8.0 (-16.5 to +0.5) | -9.0 (-17.1 to -1.0) | -8.5 (-16.5 to -0.5) |
| qwen05 | m2_probe_opt | 200 | 27.0 | -7.0 (-15.5 to +1.6) | -8.0 (-16.0 to -0.5) | -7.5 (-15.7 to +0.5) |
| qwen05 | m4_knn_icl | 200 | 38.5 | +4.5 (-1.0 to +10.2) | +3.5 (-4.1 to +11.1) | +4.0 (-3.9 to +11.7) |
| qwen05 | m5_lora_noaug | 200 | 38.5 | +4.5 (-2.6 to +11.9) | +3.5 (-4.6 to +11.6) | +4.0 (-4.0 to +12.0) |
| qwen05 | m5_lora_lm | 200 | 35.5 | +1.5 (-6.0 to +9.5) | +0.5 (-6.6 to +7.7) | +1.0 (-6.4 to +8.4) |
| qwen05 | cbstar | 200 | 35.0 | +1.0 (-7.5 to +9.5) |  | +0.5 (-3.0 to +4.1) |
| qwen05 | b12_artifact_plus | 200 | 34.5 | +0.5 (-7.9 to +9.0) | -0.5 (-4.1 to +3.0) |  |
| qwen05 | b11_textprior | 200 | 35.0 | +1.0 (-8.3 to +10.3) | +0.0 (-4.6 to +4.5) | +0.5 (-3.6 to +4.9) |
| qwen05 | b7_artifact | 200 | 32.5 | -1.5 (-9.3 to +6.4) | -2.5 (-6.8 to +1.9) | -2.0 (-6.0 to +2.0) |
| qwen05 | b5_choicesonly | 200 | 34.5 | +0.5 (-8.9 to +9.9) | -0.5 (-5.6 to +4.5) | +0.0 (-4.8 to +4.9) |
| qwen05 | b2ii_biasvs | 200 | 35.0 | +1.0 (-7.5 to +9.5) | +0.0 (+0.0 to +0.0) | +0.5 (-3.0 to +4.1) |
| qwen05 | b2i_batchcal | 200 | 35.5 | +1.5 (-4.6 to +7.7) | +0.5 (-8.0 to +9.0) | +1.0 (-7.5 to +9.4) |
| qwen05 | b2iii_contextual | 200 | 30.5 | -3.5 (-8.7 to +1.5) | -4.5 (-13.9 to +4.7) | -4.0 (-13.5 to +5.2) |
| qwen05 | b1_prior | 200 | 27.0 | -7.0 (-15.8 to +2.0) | -8.0 (-14.0 to -2.0) | -7.5 (-13.8 to -1.0) |
| qwen05 | b6_randdemo | 200 | 34.0 | +0.0 (-6.9 to +6.8) | -1.0 (-8.9 to +6.7) | -0.5 (-8.3 to +7.3) |
| qwen05 | b0_zeroshot | 200 | 34.0 |  | -1.0 (-9.5 to +7.5) | -0.5 (-9.0 to +7.9) |
| qwen15 | m3_stack | 200 | 49.5 | -2.0 (-8.2 to +4.0) | -1.5 (-3.9 to +0.5) | +1.0 (-3.1 to +5.2) |
| qwen15 | m1_probe_ans | 200 | 49.0 | -2.5 (-9.1 to +4.0) | -2.0 (-8.8 to +4.7) | +0.5 (-6.6 to +7.5) |
| qwen15 | m2_probe_opt | 200 | 43.5 | -8.0 (-16.5 to +0.0) | -7.5 (-15.8 to +0.5) | -5.0 (-12.9 to +2.6) |
| qwen15 | m4_knn_icl | 200 | 53.5 | +2.0 (-3.5 to +7.5) | +2.5 (-5.2 to +10.1) | +5.0 (-2.9 to +12.6) |
| qwen15 | cbstar | 200 | 51.0 | -0.5 (-7.1 to +6.0) |  | +2.5 (-1.0 to +6.1) |
| qwen15 | b12_artifact_plus | 200 | 48.5 | -3.0 (-9.5 to +3.5) | -2.5 (-6.1 to +1.0) |  |
| qwen15 | b11_textprior | 200 | 35.0 | -16.5 (-26.8 to -5.9) | -16.0 (-24.3 to -7.6) | -13.5 (-21.9 to -5.0) |
| qwen15 | b7_artifact | 200 | 47.0 | -4.5 (-11.6 to +2.6) | -4.0 (-8.5 to +0.5) | -1.5 (-5.0 to +2.0) |
| qwen15 | b5_choicesonly | 200 | 34.5 | -17.0 (-27.3 to -6.5) | -16.5 (-25.0 to -8.0) | -14.0 (-22.5 to -5.5) |
| qwen15 | b2ii_biasvs | 200 | 51.0 | -0.5 (-7.1 to +6.0) | +0.0 (+0.0 to +0.0) | +2.5 (-1.0 to +6.1) |
| qwen15 | b2i_batchcal | 200 | 49.5 | -2.0 (-7.3 to +3.1) | -1.5 (-6.5 to +3.5) | +1.0 (-4.1 to +6.2) |
| qwen15 | b1_prior | 200 | 27.0 | -24.5 (-34.0 to -14.9) | -24.0 (-32.5 to -15.5) | -21.5 (-29.9 to -13.0) |
| qwen15 | b6_randdemo | 200 | 53.0 | +1.5 (-2.6 to +5.7) | +2.0 (-4.9 to +8.8) | +4.5 (-2.5 to +11.3) |
| qwen15 | b0_zeroshot | 200 | 51.5 |  | +0.5 (-6.0 to +7.1) | +3.0 (-3.5 to +9.5) |
| qwen3 | m3_stack | 200 | 54.0 | -0.5 (-4.5 to +3.5) | +1.0 (-1.0 to +3.1) | +0.0 (-3.0 to +3.1) |
| qwen3 | m1_probe_ans | 200 | 52.5 | -2.0 (-7.8 to +3.9) | -0.5 (-6.3 to +5.4) | -1.5 (-7.3 to +4.1) |
| qwen3 | m2_probe_opt | 200 | 46.5 | -8.0 (-15.0 to -1.0) | -6.5 (-13.1 to +0.0) | -7.5 (-13.8 to -1.4) |
| qwen3 | m4_knn_icl | 200 | 59.5 | +5.0 (+0.5 to +9.7) | +6.5 (+2.0 to +11.3) | +5.5 (+0.0 to +11.3) |
| qwen3 | cbstar | 200 | 53.0 | -1.5 (-5.0 to +2.0) |  | -1.0 (-4.7 to +2.6) |
| qwen3 | b12_artifact_plus | 200 | 54.0 | -0.5 (-5.4 to +4.5) | +1.0 (-2.6 to +4.7) |  |
| qwen3 | b11_textprior | 200 | 35.0 | -19.5 (-29.0 to -9.7) | -18.0 (-27.0 to -8.9) | -19.0 (-27.5 to -10.4) |
| qwen3 | b7_artifact | 200 | 55.5 | +1.0 (-3.6 to +5.8) | +2.5 (-1.0 to +6.2) | +1.5 (-1.0 to +4.5) |
| qwen3 | b5_choicesonly | 200 | 34.5 | -20.0 (-29.5 to -10.4) | -18.5 (-27.4 to -9.5) | -19.5 (-28.3 to -10.8) |
| qwen3 | b2ii_biasvs | 200 | 55.0 | +0.5 (-3.8 to +4.6) | +2.0 (+0.0 to +4.5) | +1.0 (-2.0 to +4.1) |
| qwen3 | b2i_batchcal | 200 | 50.5 | -4.0 (-9.2 to +1.0) | -2.5 (-7.6 to +2.5) | -3.5 (-9.2 to +2.4) |
| qwen3 | b1_prior | 200 | 27.0 | -27.5 (-36.3 to -18.6) | -26.0 (-34.7 to -17.1) | -27.0 (-35.3 to -18.8) |
| qwen3 | b6_randdemo | 200 | 56.0 | +1.5 (-2.5 to +5.4) | +3.0 (-2.0 to +7.8) | +2.0 (-2.6 to +6.8) |
| qwen3 | b0_zeroshot | 200 | 54.5 |  | +1.5 (-2.0 to +5.0) | +0.5 (-4.5 to +5.4) |

## Per-subset accuracy (Δ vs B0 in brackets; small subsets are descriptive only)

| model | method | api_frameworks | code_completion | code_repair | dbms_sql | execution_prediction | fill_in_the_middle | others | programming_syntax | software_principles |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen05 | b0_zeroshot | 47.5 (n=40) | 36.0 (n=25) | 25.0 (n=12) | 42.5 (n=40) | 10.0 (n=40) | 20.0 (n=40) | 17.5 (n=40) | 30.0 (n=40) | 32.5 (n=40) |
| qwen05 | cbstar | 32.5 (-15.0) | 40.0 (+4.0) | 25.0 (+0.0) | 32.5 (-10.0) | 42.5 (+32.5) | 40.0 (+20.0) | 35.0 (+17.5) | 35.0 (+5.0) | 40.0 (+7.5) |
| qwen05 | m5_lora | 45.0 (-2.5) | 40.0 (+4.0) | 16.7 (-8.3) | 57.5 (+15.0) | 30.0 (+20.0) | 45.0 (+25.0) | 25.0 (+7.5) | 32.5 (+2.5) | 35.0 (+2.5) |
| qwen05 | m3_stack | 32.5 (-15.0) | 36.0 (+0.0) | 33.3 (+8.3) | 32.5 (-10.0) | 40.0 (+30.0) | 40.0 (+20.0) | 35.0 (+17.5) | 35.0 (+5.0) | 42.5 (+10.0) |
| qwen05 | m1_probe_ans | 27.5 (-20.0) | 32.0 (-4.0) | 66.7 (+41.7) | 30.0 (-12.5) | 50.0 (+40.0) | 32.5 (+12.5) | 27.5 (+10.0) | 30.0 (+0.0) | 15.0 (-17.5) |
| qwen05 | m2_probe_opt | 42.5 (-5.0) | 64.0 (+28.0) | 91.7 (+66.7) | 35.0 (-7.5) | 70.0 (+60.0) | 65.0 (+45.0) | 22.5 (+5.0) | 20.0 (-10.0) | 15.0 (-17.5) |
| qwen05 | m4_knn_icl | 45.0 (-2.5) | 28.0 (-8.0) | 25.0 (+0.0) | 42.5 (+0.0) | 22.5 (+12.5) | 30.0 (+10.0) | 32.5 (+15.0) | 30.0 (+0.0) | 42.5 (+10.0) |
| qwen15 | b0_zeroshot | 75.0 (n=40) | 32.0 (n=25) | 25.0 (n=12) | 70.0 (n=40) | 20.0 (n=40) | 45.0 (n=40) | 37.5 (n=40) | 37.5 (n=40) | 37.5 (n=40) |
| qwen15 | cbstar | 75.0 (+0.0) | 40.0 (+8.0) | 33.3 (+8.3) | 60.0 (-10.0) | 40.0 (+20.0) | 45.0 (+0.0) | 42.5 (+5.0) | 35.0 (-2.5) | 42.5 (+5.0) |
| qwen15 | m3_stack | 75.0 (+0.0) | 44.0 (+12.0) | 16.7 (-8.3) | 60.0 (-10.0) | 37.5 (+17.5) | 45.0 (+0.0) | 40.0 (+2.5) | 32.5 (-5.0) | 40.0 (+2.5) |
| qwen15 | m1_probe_ans | 70.0 (-5.0) | 36.0 (+4.0) | 25.0 (+0.0) | 70.0 (+0.0) | 40.0 (+20.0) | 45.0 (+0.0) | 40.0 (+2.5) | 35.0 (-2.5) | 30.0 (-7.5) |
| qwen15 | m2_probe_opt | 75.0 (+0.0) | 72.0 (+40.0) | 100.0 (+75.0) | 62.5 (-7.5) | 72.5 (+52.5) | 77.5 (+32.5) | 30.0 (-7.5) | 20.0 (-17.5) | 30.0 (-7.5) |
| qwen15 | m4_knn_icl | 82.5 (+7.5) | 28.0 (-4.0) | 16.7 (-8.3) | 65.0 (-5.0) | 50.0 (+30.0) | 30.0 (-15.0) | 47.5 (+10.0) | 27.5 (-10.0) | 45.0 (+7.5) |
| qwen3 | b0_zeroshot | 77.5 (n=40) | 48.0 (n=25) | 50.0 (n=12) | 52.5 (n=40) | 22.5 (n=40) | 70.0 (n=40) | 55.0 (n=40) | 45.0 (n=40) | 42.5 (n=40) |
| qwen3 | cbstar | 77.5 (+0.0) | 44.0 (-4.0) | 41.7 (-8.3) | 45.0 (-7.5) | 45.0 (+22.5) | 70.0 (+0.0) | 50.0 (-5.0) | 45.0 (+0.0) | 47.5 (+5.0) |
| qwen3 | m3_stack | 77.5 (+0.0) | 52.0 (+4.0) | 58.3 (+8.3) | 47.5 (-5.0) | 45.0 (+22.5) | 72.5 (+2.5) | 50.0 (-5.0) | 45.0 (+0.0) | 50.0 (+7.5) |
| qwen3 | m1_probe_ans | 77.5 (+0.0) | 60.0 (+12.0) | 33.3 (-16.7) | 60.0 (+7.5) | 52.5 (+30.0) | 67.5 (-2.5) | 52.5 (-2.5) | 35.0 (-10.0) | 37.5 (-5.0) |
| qwen3 | m2_probe_opt | 77.5 (+0.0) | 72.0 (+24.0) | 83.3 (+33.3) | 45.0 (-7.5) | 77.5 (+55.0) | 87.5 (+17.5) | 52.5 (-2.5) | 35.0 (-10.0) | 22.5 (-20.0) |
| qwen3 | m4_knn_icl | 82.5 (+5.0) | 56.0 (+8.0) | 50.0 (+0.0) | 62.5 (+10.0) | 62.5 (+40.0) | 67.5 (-2.5) | 52.5 (-2.5) | 47.5 (+2.5) | 52.5 (+10.0) |

## Dev method notes

- qwen05 b11_textprior: {"features": ["len_z", "len_rank", "is_shortest", "is_longest", "jacc3", "has_digit", "leading_ws", "double_space", "empty", "ends_punct", "has_newline", "tprior"]}
- qwen05 m3_stack: {"note": "f1 + f7 + f1 x group (letter-bias stack, no M1/M2/rot inputs)", "runtime_s": 1.139488935470581}
- qwen05 m1_probe_ans: {"chosen_per_fold": ["logp+lens+hid|P=p|S=L2|lam=0.1", "logp+lens+hid|P=a|S=L1|lam=0.0001", "logp+lens+hid|P=p|S=L3|lam=0.01", "logp+lens+hid|P=p|S=all6|lam=0.0001", "logp+lens+hid|P=a|S=L0|lam=0.1"], "runtime_s": 56.60783338546753}
- qwen05 m2_probe_opt: {"chosen_per_fold": ["mlp_S0-1-2-3-4-5_wd1e-02", "mlp_S0-1-2-3-4-5_wd1e-04", "mlp_S3_wd1e-03", "mlp_S1-2-3_wd1e-02", "linear_S2_wd1e-02"], "pca": "per outer fold, outer-training option rows only", "runtime_s": 32.52442288398743}
- qwen05 m4_knn_icl: {"src": "knn_trainx_nps40.pt", "note": "no trainable parameters"}
- qwen05 b6_randdemo: {"src": "knnrand_trainx_nps40.pt", "note": "no trainable parameters"}
- qwen05 m5_lora: {"src": "/home/diversity_project/codemmlu/results/boost/dev/qwen05/m5_cpu/n1024/aug/dev_logp_ckpt_100.npz", "n_train": 1024}
- qwen05 m5_lora_noaug: {"src": "/home/diversity_project/codemmlu/results/boost/dev/qwen05/m5_cpu/n1024/noaug/dev_logp_ckpt_100.npz", "n_train": 1024}
- qwen05 m5_lora_lm: {"src": "/home/diversity_project/codemmlu/results/boost/dev/qwen05/m5_cpu/lm/dev_logp_ckpt_100.npz", "n_train": 512}
- qwen15 b11_textprior: {"features": ["len_z", "len_rank", "is_shortest", "is_longest", "jacc3", "has_digit", "leading_ws", "double_space", "empty", "ends_punct", "has_newline", "tprior"]}
- qwen15 m3_stack: {"note": "f1 + f7 + f1 x group (letter-bias stack, no M1/M2/rot inputs)", "runtime_s": 0.5013504028320312}
- qwen15 m1_probe_ans: {"chosen_per_fold": ["logp+lens+hid|P=p|S=all6|lam=1", "logp+lens+hid|P=p|S=mid3|lam=0.1", "logp+lens+hid|P=a|S=L5|lam=0.1", "logp+lens+hid|P=a|S=mid3|lam=1", "logp+lens+hid|P=p|S=L2|lam=0.1"], "runtime_s": 55.22267127037048}
- qwen15 m2_probe_opt: {"chosen_per_fold": ["mlp_S0-1-2-3-4-5_wd1e-01", "mlp_S5_wd1e-01", "mlp_S0_wd1e-01", "mlp_S0_wd1e-01", "mlp_S2_wd1e-01"], "pca": "per outer fold, outer-training option rows only", "runtime_s": 39.835017681121826}
- qwen15 m4_knn_icl: {"src": "knn_trainx_nps40.pt", "note": "no trainable parameters"}
- qwen15 b6_randdemo: {"src": "knnrand_trainx_nps40.pt", "note": "no trainable parameters"}
- qwen3 b11_textprior: {"features": ["len_z", "len_rank", "is_shortest", "is_longest", "jacc3", "has_digit", "leading_ws", "double_space", "empty", "ends_punct", "has_newline", "tprior"]}
- qwen3 m3_stack: {"note": "f1 + f7 + f1 x group (letter-bias stack, no M1/M2/rot inputs)", "runtime_s": 0.39525794982910156}
- qwen3 m1_probe_ans: {"chosen_per_fold": ["logp+lens+hid|P=p|S=L5|lam=0.1", "logp+lens+hid|P=a|S=L1|lam=0.01", "logp+lens+hid|P=p|S=all6|lam=0.1", "logp+lens+hid|P=a|S=L5|lam=1", "logp+lens+hid|P=a|S=L5|lam=0.1"], "runtime_s": 57.23840069770813}
- qwen3 m2_probe_opt: {"chosen_per_fold": ["mlp_S1_wd1e-01", "mlp_S2_wd1e-01", "mlp_S0-1-2-3-4-5_wd1e-01", "mlp_S0-1-2-3-4-5_wd1e-01", "linear_S0-1-2-3-4-5_wd1e+00"], "pca": "per outer fold, outer-training option rows only", "runtime_s": 62.98280882835388}
- qwen3 m4_knn_icl: {"src": "knn_trainx_nps40.pt", "note": "no trainable parameters"}
- qwen3 b6_randdemo: {"src": "knnrand_trainx_nps40.pt", "note": "no trainable parameters"}
