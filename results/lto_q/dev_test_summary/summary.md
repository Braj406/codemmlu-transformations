# LTO DEV tests across model sizes (variant e, k=4, frozen readout/lrm classifiers)

**The method HOLDS ACROSS MODELS: all three sizes (0.5B, 1.5B, 3B) are GO.**

Rule (`results/lto_q/LTO_PREREG_P2.json`, across_models_summary_rule): report all three models (qwen15 from P1) side by side; the method is said to 'hold across models' only if all three are GO; otherwise report exactly which sizes pass. No re-runs or recipe changes to rescue a model.

| | qwen05 (Qwen2.5-Coder-0.5B-Instruct) | qwen15 (Qwen2.5-Coder-1.5B-Instruct) | qwen3 (Qwen2.5-Coder-3B-Instruct) |
|---|---|---|---|
| status / prereg | OK / P2 | OK / P1 | OK / P2 |
| **verdict** | **GO** | **GO** | **GO** |
| DEV questions (mixed) | 953 (678) | 953 (523) | 953 (469) |
| sample accuracy % | 29.4 [27.8, 30.9] | 46.4 [44.1, 48.7] | 55.8 [53.5, 58.2] |
| **primary within-q AUC** | 0.569 [0.541, 0.597] | 0.642 [0.611, 0.675] | 0.657 [0.620, 0.693] |
| **selection - MV pts** | +3.8 [+1.0, +6.7] | +4.2 [+1.8, +6.8] | +3.5 [+1.2, +5.7] |
| selection % | 34.9 [32.0, 37.9] | 53.5 [50.4, 56.9] | 62.4 [59.4, 65.5] |
| majority vote % | 31.1 [28.4, 33.8] | 49.3 [46.4, 52.3] | 58.9 [56.0, 61.8] |
| random pick % | 29.4 [27.8, 30.9] | 46.4 [44.1, 48.7] | 55.8 [53.5, 58.2] |
| oracle % | 72.6 [69.7, 75.2] | 76.0 [73.3, 78.8] | 80.7 [78.2, 83.2] |
| B0 direct % | 29.9 [27.2, 32.9] | 49.8 [46.9, 53.2] | 59.9 [56.9, 63.1] |
| selection - B0 direct pts (point) | +5.0 | +3.7 | +2.5 |
| shuffled-label reference within-q AUC | 0.534 [0.506, 0.562] | 0.595 [0.563, 0.627] | 0.559 [0.526, 0.592] |
| primary - reference within-q AUC | +0.035 [+0.004, +0.066] | +0.048 (point) | +0.098 [+0.062, +0.137] |
| full_mean/lrm (original LTO latent) within-q AUC | 0.517 [0.490, 0.545] | 0.517 [0.486, 0.548] | 0.543 [0.509, 0.576] |
| full_mean/lrm selection - MV pts | -1.0 [-4.2, +2.0] | -1.3 [-3.9, +1.1] | -0.9 [-3.1, +1.3] |
| conf (no latent) within-q AUC | 0.499 [0.470, 0.527] | 0.508 [0.476, 0.538] | 0.568 [0.533, 0.603] |
| leak free | True | True | True |

Brackets: 95% question-level bootstrap CI (B = 2000) from each model's report. Only the primary (readout/lrm) row and the selection - MV row decide a model's verdict; everything else is exploratory. The shuffled-label model is a between-question-only reference (P2 control_interpretation_note), not a 0.5 control. qwen15 is the P1 result (unchanged); qwen05 / qwen3 are P2.

Reports:
- qwen05: `results/lto_q/dev_test_qwen05/report.json` sha256 `7d3606302d5e8142...` - within-q AUC 0.5693 >= 0.55 and selection - MV CI lower bound +0.0100 > 0
- qwen15: `results/lto_q/dev_test/report.json` sha256 `e6252998a16b51fe...` - within-q AUC 0.6424 >= 0.55 and selection - MV CI lower bound +0.0184 > 0
- qwen3: `results/lto_q/dev_test_qwen3/report.json` sha256 `fb566c7c4414f551...` - within-q AUC 0.6569 >= 0.55 and selection - MV CI lower bound +0.0121 > 0

Generated 2026-12-17 23:55:40 CST by lto_q/lq_cross_model.py.
