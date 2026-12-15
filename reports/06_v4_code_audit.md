# Notebook v4 code audit (against reports 01–05)

Notebook: `codemmlu/Transformations_CodeMMLU_v4.ipynb`. Cell sources: `codemmlu/src_v4/`.
Method: each report's fix checklist was compared, item by item, with the v4 code. Then the whole pipeline was run end to end on a tiny random stand-in model (every transform, the resume path, and every results table). A real model has not been run here, because this machine has no GPU and cannot reach Hugging Face.

## Per transform

| Variant | Paper | Code (cell → function) | Matches the paper | Documented deviation |
|---|---|---|---|---|
| final answer (all variants) | Kojima et al. 2205.11916 (stage 2); Hendrycks MMLU letter scoring; CodeMMLU `parse_answer` | 07 → `stage2_letter`, `predict`, `cm_parse`; 10 → `extract_compact` | Trigger `" \nTherefore, among A through {last}, the answer is"` built from token ids (prompt + generation + trigger), with no trailing space. Scores only the `" X"` single tokens (asserted for each tokenizer). CodeMMLU parser ported verbatim on stop-truncated text. `add_special_tokens=False`, so there is no double BOS. Letter cache is keyed by tokenizer | Stage 2 is one forward pass over the letter logits, not a 32-token generation plus regex (D3) |
| prompt | CodeMMLU templates, commit 2999a6a | 07 → `_TEMPLATE`, `codemmlu_user` | Verbatim per-subset zero-shot templates, `(A)` choices, no extra instruction. Gold is asserted to be in the labels | Wrapped in the chat template (D1) |
| `ctrl_formatspread` | FormatSpread 2310.11324 | 09 → `formatspread_formats`; 07 → `fmt` | Descriptor casing, separator, field spacing and option wrapper are sampled once with a fixed seed. The same formats are used for every item, and the original format is excluded. Spread (max − min) is reported in table 5 | Label set A–D and the `Answer:` cue are held fixed (D4) |
| `option_rotate` | PriDe 2309.03882; P&H 2308.11483 | 09 → `rotate_options`, `letter_reference`; 13 → `_cyclic`, `pride_eval` | Cyclic orders `answers[i:]+answers[:i]`, k = n−1 per question. Answers are mapped back to the original letters (unit-tested). First-position probs are summed over the "A" and " A" tokenizations. Cyclic Permutation is the headline. The PriDe prior is `softmax(mean log P)` at α = 5% and 20%, with 5 splits, grouped by (subset, n). Also reported: RStd, sensitivity gap, duplicates excluded, ties broken by mean probability | Cyclic orders instead of 10 random orders. Items that reference another option's letter are skipped |
| `re2` | Re2 2309.06275 | 09 → `re2_block` | "Read the question again:" followed by the whole item (the template's task sentence, the question and the choices), placed after the choices | Uses the CodeMMLU frame instead of "Q:/A:", so the re-read is the only difference from the original prompt |
| `rar_2step` | RaR 2311.04205 | 09 → `rar_rephrase` | Verbatim prompt. Same model, greedy, 384 tokens. No choices given and no masking. Strips surrounding quotes only. Original and rephrased question are both kept, with the respond instruction verbatim. Leaks are audited, not rejected. Truncation is flagged | none beyond model size |
| `rar_1step` | RaR | 09 | Verbatim one-step instruction, 384 tokens | Answer read by the stage-2 trigger, not "Answer: <letter>" |
| `echo_zs` | EchoPrompt 2309.10687 | 09 → `ECHO_CUES`; 11 → prefill + `stop_text` | 4 cue wordings as an assistant prefill plus `"`. Stops at the closing quote followed by a newline (or at 300 tokens), then the stage-2 trigger. Reported per cue (table 6b) and as the mean over cues, with no vote | Letters A–D instead of (a)–(e) |
| `gkp` | GKP 2110.08387 | 09 → `gkp_generate`; 13 → `_gkp_pred` | Verbatim instruction, 5 fixed demos, raw completion. top_p 0.5, T 1.0, 60 tokens, cut at the first newline, lstrip, drop empty, dedup, M = 20. Prepended as `f"{k} {q}"`. Answer = argmax over choices of the max over m = 0..M, with no knowledge as m = 0. Guards log only | Same small model generates the knowledge. **Demos are our drafts.** First-position letter probability instead of summed answer log-likelihood. Statements 4–20 are scored with one forward pass |
| `llm_stepback` | Step-Back 2310.06117 | 09 → `stepback_principles` | Table 7 prompt with the domain set to software development, 5 fixed exemplars, same model, greedy, 160 tokens, trimmed at `\nQuestion:`. Rejects output that is empty, longer than 600 characters, or names an option. Retries at T 0.5. "Principles:" is placed after the choices. First-attempt-only check in table 6c | **Exemplars are our drafts.** Zero-shot letter answer instead of 5-shot CoT |
| `ablation_rephrase_only` | EchoPrompt's negative ablation | 09 → `llm_rewrite` | Kept only as a comparison | Not a method from any paper |

## Fixed in this audit pass
1. Re2 now re-reads the template's task sentence too (for example "Given a code snippet below…" in execution_prediction). Before, it re-read only the code and the choices.
2. EchoPrompt is reported per cue and as a mean over cues, as the paper does. The majority vote was removed.
3. Step-Back principles longer than 600 characters are rejected, as specified. Before, they were cut to 600.
4. New `exemplar_overlap` guard for Step-Back and GKP: a scored question that nearly matches a hand-written exemplar is not transformed (report 4, S2).
5. RaR stage-1 truncation is flagged (`stage1_truncated` in the CSV).
6. The run logs questions cut by `max_prompt_chars` (D6).
7. Staged runs (smoke, pilot, confirm), a prompt preview, and seconds per question for each transform.

## Open items that only a real run can check
- **Single-token letters.** `" A"`…`" J"` must each be one token for each real tokenizer. The code asserts this, so a failure stops the run immediately instead of producing wrong numbers.
- **More than five options.** CodeMMLU's own parser only recognises A–E, so `pred_codemmlu` is unreliable when a question has more than five options. The primary score is not affected. The loader prints the number of choices per subset.
- **Llama chat template.** It trims the trailing space after `Answer: ` (report 5, D1). This is harmless, but it is one reason the smoke test exists.
- **Synthetic exemplars.** A person should read `GKP_DEMOS` and `STEPBACK_EXEMPLARS` before the GKP and Step-Back results are trusted.

## v4.1 fix after the Qwen3-1.7B smoke run (Dec 14)
The smoke run (3 questions per subset, T4) showed the letter reader was broken for chat models:
- After the stage-2 trigger, only about 0.00001 of the probability went to " A"…" D". The model wanted to write " (A)", which is how CodeMMLU shows the options.
- At the first answer position, about 0.000000001 went to the letters, because the model starts with a word ("To determine…").

The fix: the letter is now scored as a continuation, P(L) = P(" L") + P(" (L"). This is checked against brute-force scoring on the tiny model, and the two match to 1e-15. `probs_first` is now a direct-answer probe that prefills the assistant turn with "The answer is", so PriDe and GKP read a real letter distribution.

Other smoke findings:
- Qwen3 hit the 128-token cap on almost every answer, even with thinking off.
- Cost was about 220 s per question on a T4.
- The default model is now Llama-3.2-1B, and code_completion was added to the subsets.
