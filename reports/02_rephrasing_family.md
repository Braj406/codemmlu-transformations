# Report 2: Rephrasing family vs. Rephrase-and-Respond, EchoPrompt (and S2A)

Scope: `llm_paraphrase`, `llm_clarify`, `llm_simplify` (+ `_v2`, `_v3`) in notebook v3.
Research only; no code was changed. Written 2026-12-14.

Sources checked (primary, not secondary summaries):

| Paper | Where I read the procedure |
|---|---|
| Rephrase-and-Respond (RaR), Deng, Zhang, Chen, Gu, arXiv 2311.04205 | Paper HTML (v2), Sec. 3, 4.3, 5, 6.1, App. A, B.1, B.2; authors' code `github.com/uclaml/Rephrase-and-Respond` (`main.py`, `config.json`, `data/csqa_gpt-4.json`) |
| EchoPrompt, Mekala, Razeghi, Singh, arXiv 2309.10687 (v3) | Paper PDF, Sec. 2.2, 3.3, 5, Tables 1, 3, 4, 6, 7, 9, 11; authors' code `github.com/rajasekharmekala/echoprompt` (`main.py`, `utils/responses.py`, `utils/api.py`, `prompts/`) |
| System 2 Attention (S2A), Weston & Sukhbaatar, arXiv 2311.11829 | Paper (ar5iv), Fig. 2, 12 to 15 |

Where the paper text and the authors' code disagree, both are given and the paper wins.

---

## TL;DR

1. **None of our three transforms is an implementation of RaR or EchoPrompt.** Both papers keep the original question in the answering prompt and add the rephrase next to it. Our code *replaces* the question with the rewrite (`09_rewrites.py:258-260`). EchoPrompt tests exactly that condition as an ablation (Table 4, "rephrase only") and finds it is consistently worse than keeping both. So today our transforms are, at best, the EchoPrompt Table 4 ablation, not the method.
2. **Our rewrite prompt forbids what RaR asks for.** RaR says "rephrase and *expand*"; our template says "Do not add, remove, or change any factual detail" and keeps only the first paragraph of the output (`_clean_rewrite`, `09_rewrites.py:105`).
3. **Our k=3 style-directive paraphrases + vote@k have no source in either paper.** Both papers use one rephrase per question and no aggregation. The 8 style directives are our own (some overlap EchoPrompt's 4 few-shot styles, see §2.3).
4. **`llm_simplify` has a real ancestor, `llm_clarify` has a real ancestor, `_v2`/`_v3` have none.** EchoPrompt's rephrase cue is literally *"Rewriting in simple words, the question is:"* (→ simplify). RaR's stated purpose is resolving ambiguity, e.g. "even month" (→ clarify). S2A is **not** a source for simplify: it regenerates the *context* to drop biased/irrelevant text and keeps the question; the closest of ours is `_v3`, and only loosely.
5. **Fix:** add three faithful transforms (`rar_2step`, `rar_1step`, `echo_zs`), relabel the current ones as the "rephrase-only" ablation, and report `mean@k` / single-variant accuracy as the paper-comparable number. Exact specs in §5. Deliberate deviations for our ~1–2B setup are listed in §6.

---

## 1. What the papers do, exactly

### 1.1 Rephrase-and-Respond, one-step (paper Sec. 3, Eq. 3.1)

Prompt (verbatim, authors' `main.py:325-327`, the CSQA multiple-choice branch, GPT-4):

```
"{question}"
Rephrase and expand the question, and respond. Choices: A. {c0} B. {c1} C. {c2} D. {c3} E. {c4}
Select the *single* most sensible answer.
```

* The question is wrapped in double quotes. Choices follow the instruction on the same line, `"Choices: " + " ".join(f"{chr(65+i)}. {choice}")`. The last line is the per-task `SPEC` from `config.json` (`"csqa": "Select the *single* most sensible answer.\n"`).
* For gpt-3.5 the code swaps the instruction for `Reword and elaborate on the inquiry, then provide an answer.` (`main.py:317`). The paper's canonical wording is the GPT-4 one.
* **One** call, **one** response per question. The same model rephrases and answers, in a single generation.
* **RaR + CoT** (Sec. 6.1): the same prompt with "Let's think step by step" appended.
* **Multiple rephrasings** (App. B.2): the rephrase fed back into the same prompt for a 2nd and 3rd round, as an analysis only. No voting or aggregation anywhere in the paper.

### 1.2 Rephrase-and-Respond, two-step (paper Sec. 5)

Step 1, rephrasing LLM (verbatim, `main.py:290`):

```
"{question}"
Given the above question, rephrase and expand it to help you do better answering. Maintain all information in the original question.
```

* Only the **question** goes in. For CSQA the choices are **not** shown to the rephraser (`refine_question` uses `q["question"]` only; the released `data/csqa_gpt-4.json` confirms, e.g. "You can do knitting to get the feeling of what?" → "What emotions or sensations might you experience through the process of knitting?").
* Post-processing: only strip one pair of surrounding double quotes (`main.py:294-295`). No length cap, no first-paragraph cut, no guards.

Step 2, responding LLM (verbatim, `main.py:167-170`, CSQA branch):

```
(original) {question}
(rephrased) {refined_question}
Choices: A. {c0} B. {c1} C. {c2} D. {c3} E. {c4}
Use your answer for the rephrased question to answer the original question.
Select the *single* most sensible answer.
```

* Non-GPT-4 responders in the code get `(revised)` and `Use your answer in the revised question to answer the original question.` (`main.py:91-93`). The paper text gives the "(rephrased) … Use your answer for the rephrased question …" wording; use that.
* **Who does what:** the rephraser and responder may be the same or different models. The headline 2-step results use GPT-4 for both. Sec. 5 / Table 2 has GPT-4 rephrase for Vicuna-13B; GPT-4's rephrasings beat Vicuna's own (e.g. Sports 73.64 vs 65.00). App. B.1: "Vicuna-13b-v1.5's rephrased questions seldom offer substantial clarification." Sec. 4.3: weaker models get "modest improvements", sometimes small drops (Sports).
* **Number of variants:** 1 rephrase per question. **Aggregation:** none.

### 1.3 RaR decoding and answer extraction

* **Decoding:** not stated in the paper (App. A names models only). The authors' code calls `openai.ChatCompletion.create(model=..., messages=...)` with no `temperature`, so the API default (1.0) was used, for both rephrasing and answering.
* **Extraction:** free-text response; "accuracy is firstly estimated using exact matching on the words generated by the LLM", then wrong cases manually re-checked (App. A). For CSQA the code counts correct if the gold choice *text* appears and no wrong choice text appears (`main.py:182-183`). There is no letter parser and no forced final-answer stage.

### 1.4 EchoPrompt, zero-shot (paper Sec. 3.3, Tables 1, 11; code `utils/responses.py:83-128`)

The method is a **prefix on the model's own answer**, not a separate rewrite call. Same model, same context.

Stage 1 prompt (completion model):

```
Q: {question}
A: Let's repeat the question. "
```

* The model continues, echoing/rephrasing the question; generation stops at the closing `"` (the code adds `"` to the stop list when the cue ends in a quote, `responses.py:91-95`).
* Cue variants tested (Table 1, Table 11): `Let's repeat the question.` / `Let's reiterate the question.` / `Let's restate the question.` / `Let's summarize the question.`; with CoT: `Let's repeat the question and also think step by step.` (and the reiterate/restate/summarize versions). Reiterate is the most consistent on arithmetic (Table 1); restate is best on zero-shot DROP (Table 11).

Stage 2 (Kojima-style answer extraction): append the closing `"` plus the stage-2 cue to stage-1 text and generate ≤20 tokens. Cue: `Therefore, the answer is` for open answers; for multiple choice `From (a) through (e), the answer is` (Sec. 3.3).

* **Decoding:** greedy. `temperature=0, top_p=1` in every OpenAI call (`utils/api.py:26,109,149`); HF models `temperature=0.001`. Max tokens 300 for stage 1 in the README commands.
* **Variants / aggregation:** one generation per question; `epochs = 1` ("change this value for self-consistency experiments", `main.py:437`), so no self-consistency in reported results. Table 9 numbers are averaged over 3 runs.

### 1.5 EchoPrompt, few-shot (Sec. 2.2, Fig. 3, Tables 3, 22–24; `prompts/*`)

Each exemplar answer starts with the rephrase, then answers:

```
Q: {question}
Answer Choices: (a) ... (b) ...
A: Rewriting in simple words, the question is: "{rephrase}"
The given choices are as follows : (a) ... (b) ...
Now, to answer the rewritten question, {reasoning}. So the answer is (x).
```

(`prompts/csqa/cot_rephrase_v1_prompt.txt`). Rephrase styles (Sec. 2.2): **Repeat**, **Compound**, **Question First**, **Simple**. In the repo, `standard_rephrase_v1` exemplars are compound ("Given that …, how many …?"), `_v2` are question-first, `_v3` / `qrepeat` are verbatim repeats; all use the cue "Rewriting in simple words, the question is:". (The v1/v2/v3 → style mapping is my reading of the exemplar files.)

### 1.6 EchoPrompt findings that matter for us

* **Rephrase-only is worse** (Table 4, Sec. 5): feeding only the rephrased query "consistently yield[s] lower accuracies than EchoPrompt"; e.g. CoT GSM8K 61.1 baseline, compound-only 62.1, question-first-only 55.1, simple-only 61.3. Conclusion: both original and rephrase are needed.
* **Plain repetition** (Table 6): repeating the query more times hurts (GSM8K 63.5 at 1 repeat → 59.9 at 5).
* **Small models:** Llama-13B and GPT-J-6B gain mainly with standard (non-CoT) prompting; CoT gains are inconsistent (Table 9).
* **Multiple choice:** AQuA, MMLU-high-school, LogiQA show **no consistent gains**. CodeMMLU is multiple choice, so the prior is a null result.

### 1.7 System 2 Attention (for the simplify/clarify question)

Step 1 regenerates the *user text*: "extract the part that is unbiased and not their opinion … Please include the actual question or query", output split into `Unbiased text context …:` and `Question/Query …:`. Step 2 answers from the regenerated text only, with "Answer in an unbiased way." LLaMA-2-70B-chat does both; temperature 0.6, top-p 0.9. Variants: S2A-Single, S2A-KeepOrig (worse: 74.5 vs 80.3), S2A-NI. GSM-IC uses a relevance-focused version (Fig. 15).
**Verdict:** S2A removes distracting or opinionated context; it does not simplify or clarify the question. It is not a source for `llm_simplify`/`llm_clarify`. The nearest of ours is `llm_simplify_v3` ("keeping only the core facts and the question"), but CodeMMLU questions have no injected opinion or distractors, so S2A's mechanism has nothing to act on.

---

## 2. Where our code implements the family

| Piece | File:lines | What it does |
|---|---|---|
| Style directives (8) | `src/09_rewrites.py:16-25` | Paraphrase style list |
| Fixed styles | `src/09_rewrites.py:26-31` | `llm_clarify`, `llm_simplify`, `_v2`, `_v3` |
| Rewrite template | `src/09_rewrites.py:32-47` | One template for all; 1 fixed exemplar; rules "Keep EXACTLY the same meaning", "Do not add, remove, or change any factual detail", placeholder rule |
| Generation | `src/09_rewrites.py:83-91` | Same model as the answerer, chat template, `enable_thinking=False`, greedy unless temperature>0 |
| Cleaning | `src/09_rewrites.py:101-110` | Cut at last "Rewritten:", keep **first paragraph only**, strip quotes/backticks |
| Guards | `src/09_rewrites.py:112-119`, `128-138` | Non-identical, placeholders intact, numbers identical; gold-choice leak check |
| Driver | `src/09_rewrites.py:140-191` | Code masked to `[[Cn]]`; skip if <`MIN_PROSE_WORDS`; `attempts` retries; paraphrase style index = `(sample*101+a) % 8` → samples 0,1,2 start at styles 0,5,2; fixed styles retry at temperature 0.5; `rewrite_tokens` default 128 |
| Prompt assembly | `src/09_rewrites.py:236-260` → `src/07_data.py:38-46` | Rewrite **replaces** `ex["question"]` inside the standard CodeMMLU prompt |
| Run config | `src/12_run.py:10-18` | `llm_paraphrase` k=3, attempts 3; `llm_simplify` k=1, attempts 2; `llm_clarify` commented out |
| Answering | `src/11_runner.py:~110-140`, `src/10_extract.py` | Greedy, `max_new_tokens` 32 (letter) / 256 (brief_reason) |
| Extraction | `src/07_data.py:51-96` | `parse_choice` regex, else forced choice from letter probs after `"\nFinal answer: "` |
| Guard failure | `src/11_runner.py:113` onward | Sample stored as not applied, carries the **original** prediction |
| Aggregation | `src/13_fit_table.py:41-62` | mean@k, vote@k, wvote@k, maxconf@k, pass@k |

---

## 3. Every difference

### 3.1 `llm_paraphrase` vs RaR / EchoPrompt

| # | Aspect | Paper | Ours | Severity |
|---|---|---|---|---|
| P1 | What the answerer sees | RaR-2: original **and** rephrase; RaR-1/Echo: rephrase generated inside the answer, original still in context | Rewrite **only**; original removed (`09:258-260`) | **Critical.** This is EchoPrompt's Table 4 negative ablation |
| P2 | Instruction | RaR: "rephrase and expand it to help you do better answering. Maintain all information…" | "Keep EXACTLY the same meaning… Do not add… any factual detail" + a style directive | High. Expansion is forbidden |
| P3 | Style directives | RaR: none. Echo: 4 styles via few-shot exemplars | 8 hand-written directives, cycled per sample | High. No source |
| P4 | Exemplar | RaR zero-shot: none. Echo zero-shot: none; few-shot: ≥4 task exemplars | 1 fixed, hand-written exemplar | Medium |
| P5 | Input to rephraser | Full question text (quoted), no choices | Code masked to `[[Cn]]`, no choices | Medium. Masking is ours. RaR-2 does not need it, since the original stays in the prompt |
| P6 | Output handling | Strip surrounding quotes only | First paragraph only, 128-token cap, prefix strip, guards, retries | Medium. Truncates RaR-style expansions |
| P7 | Variants per question | 1 | k=3 | High |
| P8 | Aggregation | None (single-response accuracy) | vote@k etc. | High. vote@k is self-consistency over prompts, not RaR/Echo |
| P9 | Rephraser model | RaR: GPT-4 (strong) or self; Echo: self | Self (same 1.7B model) | Expected; see deviation D1 |
| P10 | Decoding | RaR: unspecified (code: API default T=1.0); Echo: greedy | Greedy; retries at T=0.5 for fixed styles only | Low |
| P11 | Answer prompt | RaR: free text + SPEC; Echo: Q/A completion + 2-stage extraction | CodeMMLU header + "Respond with the single letter" | Medium. RaR-1 / Echo need generation room |
| P12 | Extraction | RaR: exact text match + manual; Echo: split on "the answer is", stage-2 cue | Letter regex + forced letter probs | Low. Ours is better for MC and identical across variants; keep (D4) |
| P13 | Guard-failed samples | n/a | Count as original prediction (`applied=False`) | Medium for reporting: dilutes mean@k unless filtered |

### 3.2 `llm_simplify`

Everything in 3.1 applies, plus:
* **Source:** EchoPrompt's rephrase cue is "Rewriting in simple words, the question is:"; the "Simple" style is one of its four (Sec. 2.2). That is the honest citation. EchoPrompt keeps the original question (Table 4: simple-only 61.3 vs EchoPrompt higher), so our standalone simplify is the ablation, not the method.
* Our wording ("simplest possible words and the shortest possible sentences") is stronger than "simple words" and invites dropping detail.
* `_v2` (non-native speaker) and `_v3` (strip flourishes, keep core facts) have **no source** in RaR, EchoPrompt, or S2A.

### 3.3 `llm_clarify`

* No paper has a "clarify" transform by name. RaR's stated aim is to resolve ambiguity in the question (the "even month" example, Sec. 3), so **RaR two-step is the faithful version of "clarify"**. Our clarify forbids adding information, which is the opposite of "expand".

---

## 4. Is CodeMMLU even a good fit?

Two warnings to put in the write-up, not reasons to stop:
* EchoPrompt reports no consistent gains on multiple-choice sets (AQuA, MMLU-HS, LogiQA).
* RaR reports only modest gains, sometimes losses, for Vicuna-13B, and says Vicuna's own rephrasings "seldom offer substantial clarification". We are at 1–2B with self-rephrasing.

A null or negative result is therefore the literature-consistent expectation, which makes faithful replication more important: a null on a faithful RaR is a finding; a null on our current replace-the-question version is not comparable to anything.

---

## 5. Exact fix spec (for notebook v4)

All new transforms go through a new branch in `build_transformed_user` (`09_rewrites.py:236`), like `option_rotate`, because they change the **prompt**, not just `ex["question"]`. Each returns `(user_prompt, meta)` with `disp2orig=None`. Keep `codemmlu_user`'s header, choices block and tail, so answer extraction stays identical across all variants.

### 5.1 `rar_2step` (RaR two-step; replaces `llm_clarify`)

Step 1 (rephrase, same model):
```python
RAR_REPHRASE = ('"{q}"\nGiven the above question, rephrase and expand it to help you do better answering. '
                'Maintain all information in the original question.')
prompt = RAR_REPHRASE.replace("{q}", ex["question"])           # full question, code NOT masked, NO choices
raw = _llm_generate(model, tok, prompt, max_new_tokens=384, temperature=0.0)
rq = raw.strip()
if len(rq) >= 2 and rq[0] == '"' and rq[-1] == '"': rq = rq[1:-1]   # only post-processing RaR does
```
* No `_clean_rewrite`, no first-paragraph cut, no placeholder or number guards (the original is still in the prompt, so nothing can be lost). Keep only: empty output → not applied; gold-choice leak check (`_leakage_check`) → audited as `leak_flag`, not rejected (RaR does not filter).
* Truncation guard: if generation hit 384 tokens, keep it and set `meta["truncated"]=True`.

Step 2 (respond): new helper in `07_data.py`:
```python
def codemmlu_user_rar(ex, rq):
    head = "The following is a multiple choice question about software development.\n\n"
    if ex.get("problem_description"):
        head += f"Problem description:\n{ex['problem_description']}\n\n"
    q = ex["question"][:COMPACT_CFG["max_prompt_chars"]]
    body = (f"(original) {q}\n(rephrased) {rq}\n\n"
            f"Choices:\n{_fmt_choices(ex['labels'], ex['choices'])}\n\n"
            "Use your answer for the rephrased question to answer the original question.\n")
    return head + body + _answer_tail()          # factor the tail string out of codemmlu_user (07_data.py:44-45) so both share it
```
* `k=1`, `attempts=1` (greedy: more samples are duplicates; paper uses one).
* Report: single-variant accuracy and flips vs original. No vote.

### 5.2 `rar_1step` (RaR one-step)

```python
def codemmlu_user_rar1(ex):
    head = ...same header/problem_description...
    return (head + f'"{ex["question"]}"\nRephrase and expand the question, and respond.\n\n'
            f"Choices:\n{_fmt_choices(ex['labels'], ex['choices'])}\n\n"
            "Finish with 'Answer: <letter>'.")
```
* Needs generation room: per-transform `max_new_tokens=384` override (the runner currently uses one global `cfg["max_new_tokens"]`, 32 under `ANSWER_STYLE="letter"`, which makes 1-step RaR impossible). Add `tf.get("max_new_tokens")` → `extract_compact` cfg copy.
* Extraction unchanged: `parse_choice`, else forced letter probs after `"\nFinal answer: "`.
* `k=1`. Optional RaR+CoT variant: append " Let's think step by step." to the instruction line (Sec. 6.1).

### 5.3 `echo_zs` (EchoPrompt zero-shot)

Implemented as an **assistant prefill** on the standard prompt (Qwen3/Llama chat templates):
```python
ECHO_CUES = ["Let's repeat the question.", "Let's reiterate the question.",
             "Let's restate the question.", "Let's summarize the question."]   # k = 4, one cue per sample
prompt_t = format_prompt(tok, codemmlu_user(ex), think) + ECHO_CUES[sample] + ' "'
# stage 1: greedy, max_new_tokens=300, stop when the model closes the quote
# stage 2: text = prompt_t + echo + '"\nTherefore, among A through ' + labels[-1] + ', the answer is'
#          -> read letter probabilities at the next token (same mechanism as letter_probs)
```
* Stage-1 stop: CodeMMLU questions contain code with `"` inside. Stop on `"` followed by newline or end, or after 300 tokens, not on the first `"` (deviation D5).
* Stage-2 cue: the paper uses "From (a) through (e), the answer is"; ours uses letters A–D/J to match CodeMMLU labels (D6). For the forced read, take letter probs directly after the cue, not after `"\nFinal answer: "`, and record `pred_mode="echo_stage2"`.
* `k=4` cues, report each cue separately plus mean over cues (paper reports per cue). No vote.

### 5.4 Relabel the existing transforms

* `llm_paraphrase` → keep, rename in tables to `rephrase_only_style{i}` and cite it as "EchoPrompt Table 4 condition (rephrase replaces query)". Report `mean@k` as the primary number; mark vote@k/wvote@k as our own aggregation.
* `llm_simplify` → reword the directive to EchoPrompt's cue: `"Rewrite the question in simple words."` and present it EchoPrompt-style (original kept):
  `Question:\n{q}\n\nRewriting in simple words, the question is: "{rw}"\n\nChoices: …\n\nNow, to answer the rewritten question, …tail`. Keep the standalone version only as the ablation.
* `llm_clarify` → superseded by `rar_2step`; drop from the run list.
* `llm_simplify_v2`, `_v3` → mark "no literature source; exploratory" or drop.

### 5.5 Reporting fixes (`13_fit_table.py`)

* Exclude guard-failed (`applied=False`) samples from mean@k, or report `applied` rate next to it (it already exists; make it mandatory in the table).
* For the paper-faithful transforms (k=1), `vote@k`, `pass@k` are not defined: show `acc` and `d_acc`, and `vs_ctrl` against `format_jitter`.

---

## 6. Deliberate, documented deviations

| ID | Deviation | Why we cannot match the paper | Effect |
|---|---|---|---|
| D1 | Self-rephrasing by the 1.7B model (RaR's main 2-step results use GPT-4) | We study the small model's own behaviour; a stronger rephraser is an optional extra arm ("GPT-4 rephrases for Vicuna" analogue: e.g. Qwen3-4B or 8B rephrases for 1.7B, `rar_2step_strong`) | Expect smaller or negative gains (RaR App. B.1) |
| D2 | Greedy decoding for rephrasing | RaR does not state it (code implies T=1.0); greedy makes runs reproducible and matches EchoPrompt | Lower diversity; k>1 meaningless, so k=1 |
| D3 | Chat template with `enable_thinking=False` instead of completion-style `Q:/A:` | Instruct models; EchoPrompt itself used a chat wrapper for CodeLlama (`main.py:38`) | Echo cue goes in as assistant prefill |
| D4 | Letter extraction (`parse_choice` + forced letter probs) instead of exact text match + manual check | Must be identical and automatic across all variants; CodeMMLU choices are often code, so text matching is unreliable | More robust; not a fidelity risk |
| D5 | Echo stage-1 stop on closing quote + newline, not on the first `"` | Code in questions contains quotes | Avoids cutting the echo inside code |
| D6 | Stage-2 cue "Therefore, among A through D, the answer is" instead of "From (a) through (e)" | CodeMMLU uses A–D labels (and more in some subsets) | Cosmetic |
| D7 | `max_new_tokens` 384 for rephrase / RaR-1 | Memory and runtime on an L4; RaR had no cap | Long expansions may truncate; flagged in meta |
| D8 | `problem_description` stays in the header for fill_in_the_middle | The question is not self-contained without it | Not in paper (no such field) |

---

## 7. Suggested v4 run list for this family

```python
{"type": "rar_2step",  "k": 1},
{"type": "rar_1step",  "k": 1, "max_new_tokens": 384},
{"type": "echo_zs",    "k": 4},                      # repeat / reiterate / restate / summarize
{"type": "llm_paraphrase", "k": 3, "attempts": 3},   # relabelled: rephrase-only ablation
{"type": "llm_simplify",   "k": 1, "attempts": 2},   # EchoPrompt "simple" cue, original kept
```
Cost: `rar_1step` and `echo_zs` generate up to ~300–384 tokens per answer (vs 32 now), so they dominate runtime. Smoke-test at `N_PER_SUBSET=2` first.

---

## Sources

* [Rephrase and Respond, arXiv 2311.04205](https://arxiv.org/abs/2311.04205) · [HTML v2](https://arxiv.org/html/2311.04205v2) · [code](https://github.com/uclaml/Rephrase-and-Respond)
* [EchoPrompt, arXiv 2309.10687](https://arxiv.org/abs/2309.10687) · [PDF v3](https://arxiv.org/pdf/2309.10687v3) · [code](https://github.com/rajasekharmekala/echoprompt)
* [System 2 Attention, arXiv 2311.11829](https://ar5iv.labs.arxiv.org/html/2311.11829)
