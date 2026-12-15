# Report 1 — Option rotation / debiasing: papers vs our code

Scope: `option_rotate` in notebook v3 (the cells in `/mnt/project-files/codemmlu/src/`). Research only, no code was changed.
Sources checked:
- **PriDe**: Zheng et al., *Large Language Models Are Not Robust Multiple Choice Selectors*, ICLR 2024, arXiv 2309.03882. Checked against the paper **and the official code** (`github.com/chujiezheng/LLM-MCQ-Bias`, files `code/eval_clm_utils.py`, `code/utils.py`, `code/debias_utils.py`, `code/debias_pride.py`).
- **P&H**: Pezeshkpour & Hruschka, *Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions*, Findings of NAACL 2024, arXiv 2308.11483 (ACL Anthology 2024.findings-naacl.130). No official code; paper only.

---

## TL;DR

1. **The rotation itself is correct.** `rotate_options` produces exactly PriDe's cyclic orders (`answers[i:] + answers[:i]`, same as `cycle_options` in their `utils.py`). With 4 options, original + k=3 rotations = all 4 cyclic orders, so every option appears once in every slot.
2. **Three real bugs / gaps:**
   - (a) **Wrong probability source for any probability-based aggregation.** `letter_probs` reads the letter distribution *after* the model's own answer plus `"\nFinal answer: "`. Both papers' probability is the distribution at the **first answer token, right after the prompt**. So `wvote@k` (which would otherwise be exactly PriDe's "Cyclic Permutation" baseline) is computed from the wrong numbers, and PriDe cannot be computed from what we save.
   - (b) **Options that reference other options by letter or position** ("Both A and C", "All of the above", "None of the above") become wrong or meaningless after rotation. Neither paper guards this, but on CodeMMLU it corrupts the variant. Needs a guard.
   - (c) **k is fixed at 3** regardless of the number of options. For n≠4 the set of rotations is incomplete (n=5) or contains an identity/duplicate that is counted as a vote (n=2, n=3).
3. **PriDe is not implemented.** It can be added almost for free as post-hoc analysis once (a) is fixed, because we already run every cyclic order on every question.
4. **Majority vote** matches P&H's calibration in spirit; the differences (4 cyclic orders instead of 10 random orders, tie-break) are listed below, and the cyclic choice is a documented, better-balanced deviation.

---

## 1. What the papers do exactly

### 1.1 PriDe / Cyclic Permutation (Zheng et al.)

| Item | Exact procedure (paper + official code) |
|---|---|
| Prompt | Plain text, no chat template, for every local model incl. chat models. System line: `The following are multiple choice questions about {subject}. You should directly answer the question by choosing the correct option.` (non-MMLU: `The following are multiple choice questions. You should …`). Then `\n\n`, optional k-shot examples separated by `\n\n`, then `Question: {question}\nOptions:\nA. {opt}\nB. {opt}\nC. {opt}\nD. {opt}\nAnswer:` (`eval_clm_utils.py` L86–117). If the tokenizer has no space-prefixed letter tokens, a single space is appended after `Answer:`. 0-shot and 5-shot reported. |
| Decoding | **No generation.** One forward pass; take logits at the last prompt position (`eval_clm_utils.py` L190–203). |
| Option probability | Logits of the tokens for `": A"`-style and `":A"`-style letters (both tokenizations), **softmax over those 2n logits, then sum the two variants per letter** → P_observed over the n option IDs. Then renormalised to sum to 1 (`debias_utils.simple`). |
| Variants | Cyclic setting: all n cyclic shifts, `answers[i:] + answers[:i]` for i = 0..n−1 (`utils.cycle_options`). Full setting: all n! orders. |
| Cyclic Permutation baseline | For each original option, gather its probability in each of the n orders and take the **arithmetic mean**; predict argmax (`debias_utils.gather_probs` + `np.mean`). Cost ×n. |
| PriDe prior (Eq. 7) | Per question: prior over **displayed slots/IDs** = `softmax(mean_over_orders(log P_observed(slot)))` (`debias_utils.simple`, `prior = softmax(np.log(observed+1e-10).mean(axis=0))`). No labels used. |
| PriDe estimation budget | Randomly pick α=**5%** of the test questions (`RATIO_PREFIX_SAMPLES = 0.05`), run all cyclic orders on them, average their per-question priors → one global prior per task. Those 5% get the Cyclic-Permutation prediction. |
| PriDe debiasing (Eq. 8) | Every remaining question is run **once, in the original order**: predict `argmax(log P_observed − log prior)`. Cost ≈ 1 + α(n−1) per question. |
| Repetition | 5 random estimation/test splits (`n_iters = 5`); report mean accuracy and RStd (std of per-class recall, the paper's selection-bias metric). |
| Transfer | Priors transfer reasonably across domains (MMLU categories ↔ ARC); re-estimate when the domain gap is large. |
| Models | 20 models, 7B–70B + gpt-3.5-turbo. No model below 7B. falcon-7B noted as near-random. |

### 1.2 Pezeshkpour & Hruschka

| Item | Exact procedure (paper; no official code) |
|---|---|
| Prompt | `Choose the answer to the question only from A, B, C, D, and E choices. Question: {question}. Choices: {options}. Answer:` (letters listed match the number of options). Zero-shot main; few-shot with 1/2/5 demos chosen by Sentence-RoBERTa similarity from a pool of 100. |
| Models | GPT-4, InstructGPT (text-davinci-003); Llama-2-13b-chat in Table 1 only. |
| Decoding / answer extraction | Not stated in the paper (API generation). |
| Sensitivity metric | Sensitivity gap = max accuracy − min accuracy under an **oracle** ordering, i.e. share of questions correct under *some* order minus share correct under *every* order. Computed over **10 randomly chosen orders** per question (all 6 for 3-option Logical Deduction). |
| Calibration they keep | **Majority vote over the predictions from 10 random reorders** ("simple bootstrapping approach"). Tie-breaking not specified. Up to +8 pts (InstructGPT). |
| Calibration they reject | MEC (Wang et al. 2023: explanation before answer). Hurt InstructGPT in most tasks. |
| Bias analysis | Ask the model to sort options most→least probable; place the top-2 in specific slots to amplify or mitigate the bias. Analysis only, not a debiasing method we need. |

---

## 2. Where our code implements it

| Step | Location |
|---|---|
| Transform config | `12_run.py:12` — `{"type": "option_rotate", "k": 3}` |
| Rotation | `09_rewrites.py:216-224` `rotate_options`: r = (sample+1) % n, `order = range(n)[r:] + range(n)[:r]`, returns `disp2orig` |
| Prompt build | `09_rewrites.py:239-246` (branch in `build_transformed_user`) → `codemmlu_user(ex2)` (`07_data.py:38-46`) |
| Answer + probs | `11_runner.py:129-135`: greedy generation (`10_extract.py`), `predict` (`07_data.py:91-96`) = parsed letter, else forced; `letter_probs` (`07_data.py:80-89`); map back with `d2o` |
| Original = identity rotation | `11_runner.py:84-96` (original record), counted in the vote via `13_fit_table.py:44` |
| Majority vote | `13_fit_table.py:44-45` + `_vote` `11_runner.py:31-37` (ties → original prediction) |
| Prob-weighted vote | `13_fit_table.py:48-52,56` `_wvote` (sum of mapped-back letter probs) |
| Max-confidence | `13_fit_table.py:53-57` `_maxconf` (not from either paper) |
| Position-bias table | `13_fit_table.py:84-90` (predicted vs gold letter share, original order only) |
| Fragility | `13_fit_table.py:92-110` (`ROT`: answer changes across orders) and `14_latent.py:81-96` (probe target) |

---

## 3. Every difference, and the fix

Severity: **BUG** = gives wrong numbers; **GAP** = paper method missing; **DEV** = deliberate deviation to document, no fix needed.

### D1 — BUG: probability is read at the wrong place (`07_data.py:80-89`)
- Paper: P_observed = letter distribution at the **first token after the prompt** (`…Answer:`), before anything is generated.
- Ours: `prompt + generated_text + "\nFinal answer: "`, i.e. after the model already wrote its letter. With `ANSWER_STYLE="letter"` this mostly measures "will it repeat the letter it just wrote" (near one-hot), not the model's distribution over options. `wvote@k` therefore ≈ `vote@k` and is not the paper's Cyclic Permutation estimator; PriDe's prior (log-mean of these) would be meaningless.
- Also: trailing space after `"Final answer: "` while reading both `"A"` and `" A"` tokens; PriDe adds a space only if the tokenizer lacks space-prefixed letters, and **sums** the softmax probabilities of the two tokenizations, whereas we take the **max logit** of the two.
- **Fix:**
  1. In `extract_compact` (`10_extract.py:11`), before generating, keep `first_logits = out.logits[0, -1]` and return it (or return `first_letter_probs` directly).
  2. New helper in `07_data.py`:
     ```python
     def first_token_letter_probs(tok, first_logits, labels):
         ids = [_letter_token_ids(tok, lab) for lab in labels]          # ["A", " A"] variants
         flat = sorted({i for g in ids for i in g})
         p = torch.softmax(first_logits[flat].float(), 0)
         pos = {t: j for j, t in enumerate(flat)}
         out = torch.stack([sum(p[pos[t]] for t in g) for g in ids])     # SUM over tokenizations (PriDe)
         out = out / out.sum()
         return {lab: float(x) for lab, x in zip(labels, out)}
     ```
  3. Store it on every record as `probs_first` (original letters, after `d2o`) **and** `probs_first_shown` (displayed letters, no mapping) for the original and every rotation. Keep the old `probs`/`conf` under their current names for backward compatibility with other transforms.
  4. `_wvote` for `option_rotate` uses `probs_first` and **averages** (sum is equivalent for argmax only if every question has the same number of variants, so use mean).
- Caveat on a chat model: the first assistant token is usually the letter with our "Respond with the single letter" instruction, but check it: log the share of questions where the argmax first token is not a letter token at all. If it is high (>10%), document it; PriDe's base models do not have this issue.

### D2 — BUG: options that reference other options (`09_rewrites.py:216-246`)
- Neither paper guards this, but CodeMMLU has choices like "Both A and B", "All of the above", "None of the above", "A and C only". After rotation the letter references point at different options, and "of the above" changes meaning, so the rotated question can have a different correct answer while we still score against the mapped-back gold.
- **Fix:** in `build_transformed_user`'s rotate branch, before rotating:
  ```python
  _LETTER_REF = re.compile(r"\b(?:all|none|both|neither)\s+of\s+the\s+(?:above|below|options|choices)\b"
                           r"|\b(?:both|options?|choices?)\s+\(?[A-J]\)?\s*(?:,|and|&|or)\s*\(?[A-J]\)?\b"
                           r"|\b[A-J]\s*(?:,|and|&)\s*[A-J]\s*(?:only|both)?\b(?=\s*$)", re.I)
  if any(_LETTER_REF.search(c) for c in ex["choices"]) or re.search(r"\b(?:option|choice)\s+\(?[A-J]\)?\b", ex["question"]):
      return codemmlu_user(ex), {..., "num_changed": 0, "guard": "letter_reference", ...}
  ```
  Report the guard counts (already shown by the guard table, `13_fit_table.py` end). Keep the regex case-sensitive for the bare `A and B` letter pattern if it over-matches prose (check on the 400 sampled questions; print all matches once).
- Alternative (closer to "rotate anyway"): rotate only the options without letter references and pin the rest in place. Not recommended: it breaks the "every option in every slot once" property that both the vote and PriDe rely on.

### D3 — BUG: k fixed at 3 for every n (`12_run.py:12`, `09_rewrites.py:219-220`)
- Paper: all n cyclic orders (n = number of options of that question).
- Ours: k=3 for all questions. n=4 → correct. n=5+ → one or more rotations missing, so the vote/average is unbalanced across slots. n=3 → sample 2 gives r=0, recorded as `guard="too_few_options"` (wrong label; it is the identity). n=2 → sample 1 is identity, sample 2 duplicates sample 0, and duplicates are **counted again** in `vote@k` and `_wvote` (`applied=True, duplicate=True`).
- **Fix:**
  - Make rotations per question: in `run_multi`, for `option_rotate` use `k_eff = len(ex["choices"]) - 1` (config value `"k": "all"`), and in `rotate_options` return `None` only for `n < 2`.
  - Label `r == 0` as `guard="identity"`, not `too_few_options`.
  - In `13_fit_table.py` (both `vs` and the `ROT` block) and `_wvote`, use only `s["applied"] and not s.get("duplicate")` samples for `option_rotate`.
  - Before the run, print the distribution of `len(choices)` for the sampled questions (I could not load the HF dataset from this sandbox to check it).

### D4 — GAP: PriDe not implemented
- **Fix (post-hoc, new block in `13_fit_table.py`, no extra model calls once D1 is in):**
  ```python
  def pride_eval(recs, alpha=0.05, n_iters=5, seed=SEED):
      # per question: P_obs[order, slot] from probs_first_shown of original (order 0) + non-duplicate rotations
      # group by (subset, n_choices): PriDe's prior is over n slots, so never mix different n
      for (sub, n), group in groups:                      # only groups with all n orders present
          for it in range(n_iters):
              rng = random.Random(f"{seed}|{sub}|{n}|{it}"); g = group[:]; rng.shuffle(g)
              m = max(1, int(len(g) * alpha)); est, rest = g[:m], g[m:]
              priors = []
              for q in est:
                  P = renorm(q.P_obs)                     # [n orders, n slots], rows sum to 1
                  priors.append(softmax(np.log(P + 1e-10).mean(0)))
                  pred(q) = argmax(mean over orders of prob of each ORIGINAL option)   # Cyclic Permutation
              prior = np.mean(priors, 0)
              for q in rest:
                  pred(q) = argmax(np.log(q.P_obs[0] + 1e-10) - np.log(prior + 1e-10))   # original order only
          report: acc mean/min/max over iters, RStd (std of per-gold-letter recall), cost = mean #forward passes
  ```
  Report, per subset: original (argmax of first-token probs, cost 1), Cyclic Permutation (cost n), PriDe α=5% (cost ≈1.15 at n=4), and RStd for each.
- **DEV (documented):** α=5% of 100 questions per subset is 5 questions, which gives a noisy prior. Report α=5% (paper default) **and** α=20%, and also pool the four subsets (≈20 questions at 5%) as the paper does per task. PriDe estimates the prior per task; our "task" = CodeMMLU subset.

### D5 — DEV: answer comes from greedy generation + parsing, not from scoring
- PriDe scores the first token; P&H use API generations. Our `vote@k` uses parsed generations (`predict`, forced fallback), which is the P&H style. Keep both: generation-based majority vote (P&H) and first-token-probability aggregation (PriDe/Cyclic). They are different estimators; label them so.
- The forced fallback (`pred_mode == "forced"`) uses the D1-wrong probs. After D1, the fallback should use `probs_first` argmax so all variants are extracted the same way. (Overlaps report 5, final-answer protocol; coordinate there.)

### D6 — DEV: 4 cyclic orders instead of P&H's 10 random orders
- P&H: 10 random reorders, majority vote. Ours: n cyclic orders (4 for n=4).
- Cyclic is a Latin square: each option sits in each slot exactly once, so slot bias cancels by design, which random orders do not guarantee. It is also PriDe's setting. Keep cyclic, document it. If an exact P&H replication is wanted, add `option_shuffle` with 10 seeded random permutations (`random.Random(f"{SEED}|{uid}|{i}")`, excluding the identity, distinct) at 2.5× the cost; I don't recommend it at n=100 per subset with a 1.7B model.

### D7 — DEV/BUG-lite: tie-breaking in the majority vote (`11_runner.py:31-37`)
- P&H don't specify it. Ours: ties → original prediction, else alphabetical. With 4 voters, 2-2 ties are common, and "ties → original" pulls the result toward the unrotated order, which is what we're trying to debias.
- **Fix:** for `option_rotate`, break ties by the higher mean `probs_first` across the orders (the Cyclic Permutation score), then by the original prediction. Report the tie rate.

### D8 — GAP: sensitivity metric (`13_fit_table.py:92-110`)
- P&H's metric is the **sensitivity gap**: (share correct under *some* order) − (share correct under *every* order). Ours reports `fragile` (answer changes) and `acc_if_stable/fragile`, and `pass@k` in `fit_table` excludes the original order.
- **Fix:** in the `ROT` block add `any_correct = any(p == gold for p in preds)` and the already-computed `all_correct`; print `acc_max = any_correct.mean()`, `acc_min = all_correct.mean()`, `sens_gap = acc_max - acc_min` per subset. Label it "over the n cyclic orders (P&H used 10 random orders)".
- Add PriDe's **RStd** (std over gold letters of per-letter recall) next to the existing letter-position-bias table (`13_fit_table.py:84-90`), for original, vote, Cyclic Permutation and PriDe.

### D9 — DEV: prompt wording and chat template
- PriDe: plain text, `Question:/Options:/Answer:` with the "directly answer" system line, no chat template. P&H: `Choose the answer to the question only from A, B, C, D … Answer:`. Ours: CodeMMLU-style prompt (`07_data.py:38-46`) inside the Qwen3 chat template, "Respond with the single letter of the correct choice."
- Both papers study the **effect of reordering under a fixed prompt**; the prompt is not the method. Keep our prompt (it is shared by every transform and is being set in report 5), and document that the prompt differs. Requirement that does matter: the prompt must be byte-identical across orders except for the option block — true today.

### D10 — DEV: model size
- PriDe's smallest models are 7B; P&H use GPT-4/InstructGPT. Our models are ~1–2B (Qwen3-1.7B, Llama-3.2-1B). PriDe notes near-random models (falcon-7B) are degenerate. Document that at our size token/slot bias is expected to be large and accuracy near chance on some subsets, so the PriDe prior may be dominated by a single letter. That is a finding, not a failure. Nothing to fix.

### D11 — not from either paper: `maxconf@k`
- `_maxconf` is the generated-knowledge rule (report 3). For `option_rotate` it has no paper basis; drop it from the `option_rotate` row or mark it "n/a".

---

## 4. Fix checklist for notebook v4

1. `10_extract.py`: return first-token logits / letter probs at the last prompt position (D1).
2. `07_data.py`: `first_token_letter_probs` (sum over `"A"`/`" A"` tokenizations, renormalise); forced fallback uses it (D1, D5).
3. `11_runner.py`: store `probs_first` (original letters) and `probs_first_shown` (displayed letters) for the original and every variant (D1).
4. `09_rewrites.py`: `letter_reference` guard (D2); `identity` guard label and `n < 2` check (D3).
5. `12_run.py` + `11_runner.py`: `option_rotate` uses k = n−1 per question (D3).
6. `13_fit_table.py`: exclude duplicates from the rotation vote/average (D3); tie-break by mean first-token prob (D7); `wvote` uses mean `probs_first` = Cyclic Permutation (D1); new PriDe block at α=5% and 20%, 5 splits, grouped by (subset, n) (D4); sensitivity gap + RStd (D8); drop `maxconf` for `option_rotate` (D11).
7. Methods text (`build.py` notes): record D5, D6, D9 and D10 as deliberate deviations.

Cost: D1 adds no forward passes (the logits already exist). D3 adds passes only for questions with n>4. D4 is analysis-only.
