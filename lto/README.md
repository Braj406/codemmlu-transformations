# LTO on CodeMMLU

Tests whether **Latent Thinking Optimization** (Du, Dong & Ning, ICLR 2026, [arXiv 2509.26314](https://arxiv.org/abs/2509.26314)) fits CodeMMLU ([arXiv 2410.01999](https://arxiv.org/abs/2410.01999)) with a small, fast general LLM (Llama-3.2-1B-Instruct). The question is about the *task*, not the model. On which CodeMMLU subsets do the model's latent thoughts carry a correctness signal, and does selecting answers with that signal beat majority voting?

| File | Stage |
|---|---|
| `lto_generate.py` | Samples k chain-of-thought trajectories per question (batched, fp32). For each one, records the latent thought (all layers, mean-pooled over the output tokens), a forced letter answer and the CodeMMLU-parser answer. Also records the direct zero-shot answer. |
| `lto_analyze.py` | Latent Reward Model (the paper's 2-layer Transformer) plus a linear probe, 5-fold cross-fitted by question. Then LTO (Algorithm 1), majority vote, LRM-weighted vote, best-of-N and oracle, with bootstrap CIs and a per-subset verdict. |
| `lto_report.py` | Figures and `report.md`. |
| `check_equivalence.py` | Audit: the batched code must reproduce the notebook's reference functions (passes: letter probs within 6e-6, pooled latents within 3e-4 relative, identical padded greedy generation). |

Prompts, the verbatim CodeMMLU templates (commit 2999a6a), the CodeMMLU `parse_answer`, and the stage-2 trigger are loaded from `src_v4/`, so the notebook and this pipeline cannot drift apart.

## Run

```bash
conda activate codemmlu
python lto/check_equivalence.py                                   # audit first (~1 min)
python lto/lto_generate.py --n_eval 32 --k 12 --max_new 384       # ~2 h on the P6000, resumable per subset
python lto/lto_analyze.py results/lto/llama32_1b__n32_k12         # ~10-20 min (GPU)
python lto/lto_report.py  results/lto/llama32_1b__n32_k12
```

## How the answer is compared with the label

1. **Primary (`pred`).** Kojima et al. stage 2 ([2205.11916](https://arxiv.org/abs/2205.11916)): after the model's output, append `Therefore, among A through X, the answer is` and score each label as a continuation, `P(L) = P(" L") + P(" (") * P("L" | " (")`, normalised over the item's own labels. This always gives a letter, including when the reasoning was cut off at the token cap. That is the "never says the letter" problem.
2. **Audit columns.** `pred_codemmlu` is CodeMMLU's own regex parser (unparsable = unanswered = wrong, as in the paper). `hit_cap` flags truncated samples, and `acc_uncapped` reports accuracy without them. `letter_mass` is how committed the readout was.
3. **Direct baseline (`direct_pred`).** Zero-shot CodeMMLU template with the assistant turn prefilled `The answer is`, then the same letter scoring, with no generation (MMLU-style letter scoring, Hendrycks et al. [2009.03300](https://arxiv.org/abs/2009.03300)). CodeMMLU reports that CoT *lowers* accuracy on this benchmark (their Fig. 3), so this baseline matters.

## Deviations from the LTO paper (all deliberate, all reported)

| # | Paper | Here | Why |
|---|---|---|---|
| D1 | Demonstrations from the train split | From held-out CodeMMLU questions of the same subset that are never scored | CodeMMLU only has a test split |
| D2 | Diversity from a random 1-shot demo | Random 1-shot demo **and** sampling at T = 0.7 | Majority voting (the paper's baseline, [2203.11171](https://arxiv.org/abs/2203.11171)) needs sampled answers |
| D3 | Answer generated directly | Kojima stage-2 forced letter | Gives a comparable letter for every sample |
| D4 | Train/test split | 5-fold cross-fitting by question (StratifiedGroupKFold by subset) | No train split; every question is scored by an LRM that never saw it |
| D5 | Raw hidden states | Standardised per (layer, dim) with training-fold statistics | Llama residual streams have outlier dimensions |
| D6 | LRM only | LRM **and** a PCA-64 + logistic-regression probe | About 100x less data than the paper; the probe is a sanity baseline |
| D7 | N = 20 test samples | k = 12 | Compute (about 2 h on the P6000) |
| — | LRM batch size unspecified | 32 | — |

β: the paper sweeps 1e-3 to 1e-1 (Fig. A5) without naming a default. **0.01 is fixed in advance as primary.** The others are shown as sensitivity checks.

**Fit rule (fixed before looking at results):** a subset *fits* when the LRM's out-of-fold ROC-AUC 95% CI (question-level bootstrap) lies above 0.5 **and** the 95% CI of (LTO − majority vote) lies above 0.

## Speed (measured on the Quadro P6000, Llama-3.2-1B, 128 new tokens)

| dtype | batch 1 | batch 8 | batch 32 |
|---|---|---|---|
| fp16 | 61 tok/s | 200 tok/s | 661 tok/s |
| fp32 | 56 tok/s | 307 tok/s | 725 tok/s |

The notebook runner decodes one token at a time at batch 1. For every sample it also stores all-layer hidden states at every step, computes four per-layer geometry metrics (the intrinsic-dimension estimator has a Python loop over tokens), runs two extra full forward passes for the letter readouts (with a deep copy of the KV cache), and re-decodes the text every 4 tokens to find the earliest correct step. This pipeline batches generation, gets the letter readout and the latent thought from **one** batched forward pass, and runs in fp32. On Pascal, fp16 is not faster, and is slower at batch 8. Measured cost here is about 0.8 s per CoT sample on knowledge subsets and about 2.3 s on code subsets with long prompts, versus 3 to 14 s per **single** sample per transform in the notebook smoke run.
