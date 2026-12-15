# LTO on CodeMMLU: meta-llama/Llama-3.2-1B-Instruct
Run: 32 questions x 9 subsets, 12 sampled CoT trajectories each, max 384 new tokens, T=0.7, fp32, Quadro P6000. Started 2026-12-14 20:33:14, finished 2026-12-14 22:00:46.

## 1. Can every sample be compared with the label?
Every sample gets a letter from the Kojima stage-2 readout (a forced choice over the item's own labels), so accuracy is defined for all samples, including the ones cut off by the token cap. `acc_uncapped` is accuracy over samples that ended on their own; `letter_mass` is how much probability the model put on the letters at the readout (1.0 = fully committed).

| subset | samples | accuracy | hit_cap | acc_uncapped | letter_mass_median |
|---|---|---|---|---|---|
| api_frameworks | 384 | 58.1% | 0.5% | 58.1% | 0.712 |
| code_completion | 384 | 24.7% | 38.5% | 27.1% | 0.581 |
| code_repair | 384 | 30.7% | 48.7% | 30.5% | 0.636 |
| dbms_sql | 384 | 47.9% | 5.5% | 48.5% | 0.705 |
| execution_prediction | 384 | 28.6% | 49.7% | 28.5% | 0.648 |
| fill_in_the_middle | 384 | 36.5% | 45.3% | 35.7% | 0.597 |
| others | 384 | 46.4% | 3.9% | 47.2% | 0.720 |
| programming_syntax | 384 | 37.5% | 7.0% | 38.9% | 0.719 |
| software_principles | 384 | 35.9% | 17.4% | 36.3% | 0.696 |
| ALL | 3456 | 38.5% | 24.1% | 41.2% | 0.675 |

## 2. Do the latent thoughts encode correctness? (LRM, out-of-fold)
ROC-AUC on questions the classifier never saw (5-fold, split by question). 95% CIs from a question-level bootstrap. 0.5 = no signal.

| subset | auc_r_probe | auc_r_probe_lo | auc_r_probe_hi | auc_r_lrm | auc_r_lrm_lo | auc_r_lrm_hi |
|---|---|---|---|---|---|---|
| api_frameworks | 0.646 | 0.556 | 0.731 | 0.621 | 0.526 | 0.714 |
| code_completion | 0.520 | 0.430 | 0.603 | 0.574 | 0.482 | 0.657 |
| code_repair | 0.495 | 0.426 | 0.565 | 0.467 | 0.392 | 0.543 |
| dbms_sql | 0.615 | 0.503 | 0.707 | 0.523 | 0.405 | 0.646 |
| execution_prediction | 0.496 | 0.413 | 0.577 | 0.495 | 0.417 | 0.569 |
| fill_in_the_middle | 0.455 | 0.387 | 0.519 | 0.558 | 0.492 | 0.623 |
| others | 0.580 | 0.496 | 0.664 | 0.538 | 0.444 | 0.625 |
| programming_syntax | 0.550 | 0.416 | 0.673 | 0.645 | 0.517 | 0.763 |
| software_principles | 0.622 | 0.479 | 0.764 | 0.605 | 0.467 | 0.745 |
| ALL | 0.614 | 0.578 | 0.649 | 0.599 | 0.562 | 0.631 |

![AUC by depth](fig_auc_by_depth.png)

## 3. Does LTO pick better answers? (reward = `r_lrm`, beta = 0.01)
`base` = expected accuracy of one sampled CoT; `lto_minus_mv` = LTO minus majority vote, with a 95% bootstrap CI over questions. `mixed_frac` = share of questions whose samples disagree in correctness: LTO can only help there. `within_q_auc` = how well the reward ranks a question's own samples (what selection actually needs).

| subset | questions | mixed_frac | within_q_auc | direct | base | majority_vote | weighted_vote_lrm | lto_b0.01 | lto_sim_primary | oracle | lto_minus_mv | lto_minus_mv_lo | lto_minus_mv_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| api_frameworks | 32 | 0.844 | 0.598 | 0.719 | 0.581 | 0.688 | 0.719 | 0.674 | 0.674 | 0.969 | -0.013 | -0.082 | 0.075 |
| code_completion | 32 | 0.875 | 0.516 | 0.344 | 0.247 | 0.250 | 0.281 | 0.294 | 0.293 | 0.875 | 0.044 | -0.120 | 0.211 |
| code_repair | 32 | 0.938 | 0.523 | 0.531 | 0.307 | 0.344 | 0.406 | 0.311 | 0.316 | 0.938 | -0.033 | -0.248 | 0.167 |
| dbms_sql | 32 | 0.938 | 0.499 | 0.500 | 0.479 | 0.531 | 0.531 | 0.398 | 0.399 | 0.938 | -0.133 | -0.304 | 0.023 |
| execution_prediction | 32 | 0.875 | 0.548 | 0.281 | 0.286 | 0.344 | 0.344 | 0.313 | 0.315 | 0.875 | -0.031 | -0.242 | 0.180 |
| fill_in_the_middle | 32 | 0.969 | 0.532 | 0.500 | 0.365 | 0.500 | 0.469 | 0.534 | 0.533 | 0.969 | 0.034 | -0.175 | 0.238 |
| others | 32 | 0.969 | 0.559 | 0.344 | 0.464 | 0.531 | 0.594 | 0.514 | 0.517 | 1.000 | -0.018 | -0.177 | 0.131 |
| programming_syntax | 32 | 0.812 | 0.594 | 0.250 | 0.375 | 0.469 | 0.469 | 0.451 | 0.445 | 0.875 | -0.018 | -0.179 | 0.149 |
| software_principles | 32 | 0.812 | 0.424 | 0.469 | 0.359 | 0.375 | 0.406 | 0.325 | 0.324 | 0.875 | -0.050 | -0.223 | 0.125 |
| ALL | 288 | 0.892 | 0.533 | 0.438 | 0.385 | 0.448 | 0.469 | 0.424 | 0.424 | 0.924 | -0.024 | -0.083 | 0.033 |

![Selection](fig_selection.png)

## 4. Which CodeMMLU tasks fit the approach?
Pre-registered rule: **fits** = the LRM's AUC CI lies above 0.5 AND LTO beats majority voting (CI of the gain above 0).

| subset | auc | auc_ci | mixed_frac | base | majority_vote | lto | lto_minus_mv | ci | verdict |
|---|---|---|---|---|---|---|---|---|---|
| api_frameworks | 0.621 | [0.53, 0.71] | 0.844 | 0.581 | 0.688 | 0.674 | -0.013 | [-0.082, +0.075] | latent signal, no selection gain yet |
| code_completion | 0.574 | [0.48, 0.66] | 0.875 | 0.247 | 0.250 | 0.294 | 0.044 | [-0.120, +0.211] | no evidence |
| code_repair | 0.467 | [0.39, 0.54] | 0.938 | 0.307 | 0.344 | 0.311 | -0.033 | [-0.248, +0.167] | no evidence |
| dbms_sql | 0.523 | [0.41, 0.65] | 0.938 | 0.479 | 0.531 | 0.398 | -0.133 | [-0.304, +0.023] | no evidence |
| execution_prediction | 0.495 | [0.42, 0.57] | 0.875 | 0.286 | 0.344 | 0.313 | -0.031 | [-0.242, +0.180] | no evidence |
| fill_in_the_middle | 0.558 | [0.49, 0.62] | 0.969 | 0.365 | 0.500 | 0.534 | 0.034 | [-0.175, +0.238] | no evidence |
| others | 0.538 | [0.44, 0.63] | 0.969 | 0.464 | 0.531 | 0.514 | -0.018 | [-0.177, +0.131] | no evidence |
| programming_syntax | 0.645 | [0.52, 0.76] | 0.812 | 0.375 | 0.469 | 0.451 | -0.018 | [-0.179, +0.149] | latent signal, no selection gain yet |
| software_principles | 0.605 | [0.47, 0.75] | 0.812 | 0.359 | 0.375 | 0.325 | -0.050 | [-0.223, +0.125] | no evidence |
