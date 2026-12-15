# Audit bundle: LTO on CodeMMLU (Llama-3.2-1B-Instruct, P6000), 2026-12-14

For an independent (third) audit. Everything needed to check the numbers is in this folder, except the latent tensors (`*.latents.pt`, 224 MB, kept on the server in `results/lto/llama32_1b__n32_k12/`).

## What ran
| Step | Command | Output |
|---|---|---|
| Equivalence audit (before any run) | `python lto/check_equivalence.py` | `check_equivalence.log`: FAILURES none |
| Generation | `python lto/lto_generate.py --n_eval 32 --k 12 --max_new 384` | `llama32_1b__n32_k12/<subset>.samples.jsonl` (one row per sampled trajectory, including the full generated text), `meta.json`, `generate.log` |
| Analysis | `python lto/lto_analyze.py results/lto/llama32_1b__n32_k12` | `analysis/*.csv`, `analyze.log` |
| Report | `python lto/lto_report.py results/lto/llama32_1b__n32_k12` | `analysis/report.md`, `analysis/fig_*.png` |

Environment: torch 2.5.1+cu121 (pinned: newer wheels do not run on this driver), transformers 4.57.6, Python 3.11, Quadro P6000 (CUDA 12.2 driver), fp32. Repo commit 16829bf plus the new, uncommitted `lto/` folder. Seeds are fixed (sampling seeds are CRC32 of run/subset/batch).

## Data
288 CodeMMLU questions: 32 per subset × 9 subsets, the same seeded order as the notebook. 12 sampled CoT trajectories each, 3,456 in total. Each sample has a random 1-shot demonstration from a held-out pool of 64 unscored questions per subset.

## Key numbers (all subsets)
| Method | Accuracy |
|---|---|
| Direct zero-shot (letter scoring, no generation) | 43.8% |
| One sampled CoT trajectory (expected) | 38.5% |
| Majority vote over 12 | 44.8% |
| LRM-weighted vote | 46.9% |
| LTO, Algorithm 1, β = 0.01, paper's Transformer LRM | 42.4% (literal simulation 42.4%) |
| Oracle (some sample correct) | 92.4% |

- LRM out-of-fold ROC-AUC 0.599 [0.562, 0.631]; linear probe 0.614 [0.578, 0.649].
- Within-question AUC is about 0.53. The signal mostly separates easy from hard questions, not good from bad samples of the same question.
- LTO minus majority vote: −2.4 points, 95% CI [−8.3, +3.3].
- No subset meets the pre-registered "fits" rule. api_frameworks and programming_syntax show a latent signal (AUC CI above 0.5) but no selection gain.

## Things to check (suggested)
1. Sample rows: `pred` is the forced stage-2 letter and `correct = (pred == gold)`. `text` is the raw output, so the letter can be re-derived by reading it.
2. CodeMMLU's own parser (`pred_codemmlu`) agrees with the forced letter only 28–55% of the time on code subsets. Its fallback takes the first capital A–E anywhere in the text, including inside code. See the parser-audit table in the summary.
3. Folds are split by question (`StratifiedGroupKFold`): no question is in both train and test (`oof_scores.csv` has `uid`).
4. The LTO expected accuracy (`lto_b0.01`) equals the literal Algorithm 1 simulation (`lto_sim_primary`), which checks the paper's Theorem 2 as implemented.
5. Deviations from the LTO paper are listed in `lto/README.md` (D1–D7). β = 0.01 and the fit rule were fixed before the results were seen.

## Notebook (v4) audit findings, from the same session
- Step-Back rewrites were rejected for all 25 smoke-run questions (`too_long`: Llama keeps writing past the principles and goes over 600 characters), so `llm_stepback` was never applied. A fix is needed before the pilot.
- README advice "force fp16": correct for numerics, but fp16 is no faster on Pascal. fp32 at batch 8 is 1.5× faster than fp16.
- The runner decodes at batch 1 with all-layer hidden states at every step and two extra full forward passes per sample. This is the main speed cost (see `lto/README.md`, Speed).
- `requirements.txt` needs `torch==2.5.1` pinned. Otherwise `accelerate>=1.16` pulls in torch 2.15/cu132, which fails on the CUDA 12.2 driver.
- Every cited arXiv ID (14 in the notebook, 90 in the new survey) was checked against the arXiv API.
