# Spec: Re-Reading (Re2) and Step-Back prompting for the CodeMMLU pipeline

Research thread 4 of `research_threads_brief.md`. Research only: no code was edited. Target: notebook v4.
Date: 2026-12-14. Code read: `codemmlu/src/03–15` (notebook v3 cells).

## 0. Status in our code

Neither transform exists. `grep -i "re2|re-read|reread|step.?back"` over `src/*.py` and `Transformations_CodeMMLU.ipynb` returns nothing.
The nearest existing transform is `llm_knowledge` (09_rewrites.py, `_KNOW_TMPL` + append path), which is the right **control** for Step-Back (one generated piece of context vs. a structured abstraction).

Integration points (both transforms):
- `build_transformed_user` in `09_rewrites.py` (dispatch, same pattern as the `option_rotate` branch).
- `codemmlu_user` in `07_data.py` (prompt assembly; needs two optional args, below).
- `variant_key` in `09_rewrites.py`, `TRANSFORMS` in `12_run.py`.
- Answer extraction stays `extract_compact` → `predict` (`parse_choice` + `letter_probs`) so every variant is scored identically (thread 5's goal).

---

## 1. Re-Reading (Re2)

**Paper:** Xu, Tao, Shen, Xu, Xu, Long, Lou, Ma. *Re-Reading Improves Reasoning in Large Language Models.* arXiv 2309.06275 (EMNLP 2024).

### 1a. Exact procedure in the paper

| Item | Paper |
|---|---|
| Core operation | Repeat the input question once, verbatim, prefixed by `Read the question again:` |
| Templates (App. B, Tables 9–11 in v2 / Table 11 in v4) | **Vanilla:** `Q: {question}` / `#Answer format instruction#` / `A:` <br> **Vanilla+Re2:** `Q: {question}` / `Read the question again: {question}` / `#Answer format instruction#` / `A:` <br> **CoT:** as Vanilla, last line `A: Let's think step by step.` <br> **CoT+Re2:** as Vanilla+Re2, last line `A: Let's think step by step.` |
| What `{question}` contains on MC tasks | The full item **including the answer choices inline** (e.g. AQuA `Answer Choices: A)…, B)…`). The re-read line uses the same placeholder, so the choices are read twice. (Inferred from the template; not stated in a sentence.) |
| MC answer-format instruction (CSQA, AQuA, ARC) | "Your answer should be in the form \boxed{choice}. There is only one correct choice." The LaTeX is garbled in every online rendering (`$\overline{\mathit{choice}}$` / blank); `\boxed{choice}` is the reconstruction consistent with the numeric-task line "in the form $\boxed{answer}$". Treat the wrapper as uncertain. |
| Number of readings | 2 (one repeat). Ablation (Fig. 3, GSM): gains peak at 2–3 reads, then decline; "reading the question twice is optimal in most scenarios". |
| Variants per question | 1. Fully deterministic, no sampling, no aggregation. |
| Decoding | Greedy, temperature 0. |
| Who does what | One model, one call. No rewriter. |
| Shot setting | Zero-shot in main results. Few-shot (davinci-003, arithmetic only) applies Re2 to the exemplars too. |
| Self-consistency | Optional add-on only (ChatGPT, T=0.7, 10 samples, majority vote). Not part of Re2 itself. |
| Models | gpt-3.5-turbo-0613, text-davinci-003, Llama-2-13B/70B (non-IFT, zero-shot), GPT-4o-mini (appendix). |
| Answer extraction | Parsed from the requested format (boxed). Exact parser not published in the paper. |
| Known weak spots | Small/negative on AQuA (MC) for several models: ChatGPT Vanilla −4.33, Llama-2-13B Vanilla −5.12, GPT-4o-mini Vanilla −0.78. Gains on CSQA/ARC are small (≈ +0–1.5). |

### 1b. Our code
None. 

### 1c. Implementation spec (recommended: two variants)

Our base prompt (`codemmlu_user`) is not the paper's `Q:`/`A:` frame. If we swap the whole frame, a Re2 delta would mix "re-reading" with "different prompt format". So:

**`re2` (primary).** Keep our frame exactly; insert the re-read block after the choices, before the answer instruction. The only token difference from the original prompt is the re-read, so `re2 − original` isolates the paper's mechanism.

```python
# 07_data.py — add one optional argument; default behaviour unchanged.
def codemmlu_user(ex, question=None, reread=False, principles=None):
    q = question if question is not None else ex["question"]
    q = q[:COMPACT_CFG["max_prompt_chars"]]
    head = "The following is a multiple choice question about software development.\n\n"
    if ex.get("problem_description"):
        head += f"Problem description:\n{ex['problem_description']}\n\n"
    body = f"Question:\n{q}\n\nChoices:\n{_fmt_choices(ex['labels'], ex['choices'])}"
    tail = ("Respond with the single letter of the correct choice." if ANSWER_STYLE == "letter" else
            "Think briefly (at most three sentences), then finish with 'Answer: <letter>'.")
    s = head + body
    if reread:                                   # Re2: whole item (incl. description + choices) read twice
        pd_ = f"Problem description:\n{ex['problem_description']}\n\n" if ex.get("problem_description") else ""
        s += f"\n\nRead the question again:\n{pd_}{body}"
    if principles:                               # Step-Back stage-2 (section 2)
        s += f"\n\nPrinciples:\n{principles}"
    return f"{s}\n\n{tail}"
```

```python
# 09_rewrites.py — build_transformed_user, first lines (next to the option_rotate branch)
if tf_cfg["type"] == "re2":
    return codemmlu_user(ex, reread=True), {"transform_type": "re2", "num_changed": 1, "guard": "ok",
        "variation": "x2", "transformed_question": ex["question"], "disp2orig": None}
# variant_key:  if t == "re2": return "re2"
# 12_run.py:    {"type": "re2", "k": 1}
```

**`re2_literal` (fidelity check, optional, small n).** The paper's own frame, with its own baseline so the delta is still clean:

```
Q: {question}
Choices:
{choices}
Read the question again: {question}
Choices:
{choices}
Your answer should be in the form \boxed{choice}. There is only one correct choice.
A:
```
plus a matching `vanilla_literal` (same, without the re-read line) as its baseline. Needs a `\boxed{X}` cue added to `parse_choice` (`rf"\\boxed\{{\s*\(?([{L}])\)?\s*\}}"`), otherwise every boxed answer falls through to the forced letter-prob path. Only worth running if reviewers ask "did you use the paper's template".

### 1d. Deviations and why

| # | Deviation | Kind | Reason |
|---|---|---|---|
| R1 | Our frame (`Question:`/`Choices:`, letter instruction) instead of `Q:`/`A:` + boxed | Deliberate, documented | Keeps extraction identical across all transforms; isolates the re-read. `re2_literal` covers fidelity. |
| R2 | Re-read placed after the choices, repeating description + question + choices | Matches paper | Paper's `{question}` includes choices inline. |
| R3 | Chat template applied (`format_prompt`, `enable_thinking=False`) | Deliberate | Paper used API chat models the same way; Llama-2 non-IFT ran raw. We have IFT models only. |
| R4 | Vanilla only when `ANSWER_STYLE="letter"`; CoT+Re2 corresponds to `brief_reason` | Matches one paper cell | Paper's Vanilla+Re2 row. If `brief_reason` is used, that is ≈ CoT+Re2 but with our wording, not "Let's think step by step." |
| R5 | No self-consistency | Matches core method | SC is an optional extra in the paper; our inference is greedy by design. |
| R6 | `max_prompt_chars` truncates the question, then it is repeated | Deliberate | Re-read prompt can be ~2× long; Qwen3/Llama-3.2 context is ample. Log `prompt_len` per sample to check. |
| R7 | 1–2B models vs ≥13B | Unavoidable | Paper's smallest is Llama-2-13B. On MC tasks gains were already small/negative; expect a small effect. That is a finding, not a bug. |

Analysis notes: k=1, so `vote@k = mean@k`; `applied` is always 100 %. Prompt-hidden probe (`save_prompt_hidden`) still works (last prompt token).

---

## 2. Step-Back prompting

**Paper:** Zheng, Mishra, Chen, Cheng, Chi, Le, Zhou (Google DeepMind). *Take a Step Back: Evoking Reasoning via Abstraction in Large Language Models.* arXiv 2310.06117 (ICLR 2024).

### 2a. Exact procedure in the paper (MMLU STEM setting, the one that matches CodeMMLU)

Two stages, same model for both, greedy decoding, one abstraction per question, no aggregation.

**Stage 1, Abstraction (Table 7), 5-shot:**
```
You are an expert at Physics/Chemistry.
You are given a Physics/Chemistry problem.
Your task is to extract the Physics/Chemistry concepts and principles involved in solving the problem.
Here are a few examples:
Question: <Question Example1>
Principles Involved: <Principles Example1>
...
Question: <Question Example5>
Principles Involved: <Principles Example5>
Question: <Question>
Principles Involved:
```
For MMLU there is **no separately generated step-back question**: the step-back question is implicit and fixed ("What are the physics/chemistry principles and concepts involved in solving this task?"). Question-specific step-back questions are only used for TimeQA/SituatedQA/MuSiQue/StrategyQA (Tables 12–15), together with retrieval. Retrieval is **not** used for STEM.

**Stage 2, Reasoning (Table 8), 5-shot:**
```
You are an expert at Physics/Chemistry.
You are given a Physics/Chemistry problem and a set of principles involved in solving the problem.
Solve the problem step by step by following the principles.
Here are a few examples:
Question: <Question Example1>
Principles: <Principles Example1>
Answer: <Answer Example1>
...
Question: <Question>
Principles: <Principles>
Answer:
```

| Item | Paper |
|---|---|
| Question content | Includes the options, numbered `0)`–`3)`. |
| Exemplars | 5 hand-written (question, principles[, worked answer]) per domain. |
| Decoding | Greedy for all inferences. |
| Who does what | Same model does abstraction and reasoning (PaLM-2L, GPT-4, Llama2-70B). |
| Variants / aggregation | 1 per question; none. |
| Answer form | CoT answer ending "the correct answer is k)". |
| Scoring | Few-shot PaLM-2L judge decides equivalence with target (App. C). |
| Baselines | 0-shot, 1-shot, 0-shot CoT, 1-shot CoT, "Take a Deep Breath". |
| Results | Llama2-70B Physics 51.9→64.8, Chemistry 55.7→66.7; GPT-4 69.4→84.5 / 80.9→85.6. |
| Error analysis | >90 % of remaining errors are in the reasoning step, not the abstraction. |
| Small models | Not studied. Smallest is 70B. |

### 2b. Our code
None. `llm_knowledge` is the closest relative but differs on every axis (one free-form fact, no choices shown, no exemplar principles, appended inside the question, letter answer).

### 2c. Implementation spec

New type `llm_stepback`, run as a two-stage transform with the **same model** (matches paper).

**Stage 1 prompt** (domain swapped, everything else literal):
```python
_STEPBACK_TMPL = (
    "You are an expert at software development.\n"
    "You are given a software development problem.\n"
    "Your task is to extract the software development concepts and principles involved in solving the problem.\n"
    "Here are a few examples:\n"
    "{examples}"
    "Question: {q}\nPrinciples Involved:")
# each exemplar: "Question: {ex_q}\nPrinciples Involved: {ex_p}\n"
```
- `{q}` = description (if any) + question + choices, formatted with our `_fmt_choices` (A./B. labels), unmasked, truncated to `max_prompt_chars`. Choices are shown (paper does). 
- Greedy, `enable_thinking=False`, `max_new_tokens=160`, stop/trim at the first `\nQuestion:` (few-shot runaway), strip a leading `Principles( Involved)?:`.
- Guards (reuse `_check_guards_append` logic): reject empty / <10 chars / >600 chars, and reject if it names a choice ("the answer is", "option B", "correct answer"). Up to `attempts=2`; attempt 2 at T=0.5 as in the `_FIXED_STYLE` retry rule. On failure → `applied=False`, falls back to original (existing runner path).
- Audit (not reject): `_leakage_check` on the principles text → `leak_flag`.
- k=1 (paper: one abstraction per question).

**Stage 2 (primary variant `llm_stepback`)**: `codemmlu_user(ex, principles=P)`, i.e. Question → Choices → `Principles:` → our letter instruction. Same order as Table 8 (Question, Principles, Answer). Scored with `predict` like everything else. Meta: `num_changed=1`, `transformed_question=ex["question"]`, `rewritten_text=P`, `disp2orig=None`. The runner's dedup key (`tf_key` = hash of the user prompt) already handles it.

**Stage 2 (fidelity variant `llm_stepback_cot`, optional, small n)**: Table 8 instruction wording, zero-shot, `ANSWER_STYLE="brief_reason"`, `max_new_tokens=256`:
```
You are an expert at software development.
You are given a software development problem and a set of principles involved in solving the problem.
Solve the problem step by step by following the principles, then finish with 'Answer: <letter>'.
Question: {question + choices}
Principles: {P}
Answer:
```
Compare against `original` run with `brief_reason` (paper's CoT baseline), not against the letter-mode original.

**Exemplars (5, fixed across questions, as in the paper).** CodeMMLU has only a test split, and the paper's exemplars are hand-written. Draft set below (synthetic, written in CodeMMLU style, one per subset family). Before use: someone should check them, and the runner should drop any scored question whose text nearly matches an exemplar (e.g. `difflib` ratio > 0.8).

1. **Q:** Which SQL clause filters groups after aggregation has been applied? A. WHERE B. HAVING C. ORDER BY D. GROUP BY
   **Principles Involved:** Logical order of SQL query processing: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY. A row filter runs before rows are grouped, so it cannot reference aggregate values; conditions on aggregates must be evaluated on the groups after grouping.
2. **Q:** What is printed by `print([1, 2, 3] * 2)` in Python? A. [2, 4, 6] B. [1, 2, 3, 1, 2, 3] C. [[1, 2, 3], [1, 2, 3]] D. TypeError
   **Principles Involved:** Sequence repetition in Python: multiplying a list by an integer n returns a new list containing the original elements concatenated n times. Arithmetic operators on lists do not act element-wise; element-wise arithmetic needs a comprehension or NumPy arrays.
3. **Q:** Each time a new payment type is added, a developer must edit a long if/elif chain inside the Checkout class. Which change best follows SOLID design? A. Add another elif branch B. Introduce a PaymentMethod interface with one class per payment type C. Move the chain into a static utility function D. Make Checkout a singleton
   **Principles Involved:** Open/Closed Principle: modules should be open for extension but closed for modification. New behaviour should be added by adding new code, typically new implementations of an abstraction selected through polymorphism, rather than by editing existing, tested code.
4. **Q:** What does this code print?
   ```
   def f(n):
       if n <= 1:
           return n
       return f(n - 1) + f(n - 2)
   print(f(6))
   ```
   A. 5 B. 8 C. 13 D. 6
   **Principles Involved:** Recursion with base cases: f returns n for n <= 1 and otherwise the sum of the two previous values, which is the Fibonacci recurrence F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2). The result is found by evaluating the recurrence upward from the base cases.
5. **Q:** What is the worst-case time complexity of searching for a key in a binary search tree with n nodes? A. O(1) B. O(log n) C. O(n) D. O(n log n)
   **Principles Involved:** Search in a binary search tree costs time proportional to the tree's height. A plain BST is not self-balancing; inserting keys in sorted order produces a degenerate, list-like tree whose height grows linearly with n. Worst-case analysis must assume the worst possible tree shape.

(Gold answers for checking only, never shown: B, B, B, B, C. If they are used for the CoT variant's 5-shot Answer fields later, rotate the gold positions to avoid a "B" prior.)

### 2d. Deviations and why

| # | Deviation | Kind | Reason |
|---|---|---|---|
| S1 | Domain words "Physics/Chemistry" → "software development" | Necessary | Different benchmark; rest of wording literal. |
| S2 | Exemplars are synthetic, written by us, not from a dev split | Necessary | CodeMMLU has no dev split; paper's were hand-written too. Overlap check against scored items. |
| S3 | Options labelled A–D (ours), not 0)–3) | Deliberate | Consistency with every other transform and with `parse_choice`. |
| S4 | Primary stage 2 is zero-shot letter answer, not 5-shot CoT | Deliberate, documented | Keeps extraction identical across transforms and isolates the abstraction's effect. `llm_stepback_cot` covers the paper's CoT reasoning step. |
| S5 | Guards reject principles that name an option | Small addition | 1–2B models often just answer in stage 1; that would turn the transform into "model votes twice". Logged as guard reason. |
| S6 | Letter parse + letter-prob fallback instead of a PaLM-2L judge | Deliberate, improvement | MC answers are letters; a judge is unnecessary and would differ across transforms. |
| S7 | Retry at T=0.5 on guard failure | Small addition | Same as our `_FIXED_STYLE` retry; paper is single greedy pass. Record `attempts_used`; report results with attempt-1-only as a sensitivity check. |
| S8 | 1–2B models vs ≥70B | Unavoidable | Not studied in the paper. Abstraction quality on 1.7B is the open question; the paper's own error analysis says reasoning, not abstraction, is the bottleneck, which is exactly where small models are weak. Expect a weaker effect. |

### 2e. Cost
Stage 1 adds one ~160-token generation per question (k=1), same order as one `llm_knowledge` sample. Stage-1 prompt is long (5 exemplars ≈ 600 tokens + question). 400 questions → about the cost of one extra `llm_knowledge` sample set.

---

## 3. Recommended v4 TRANSFORMS additions

```python
{"type": "re2",          "k": 1},
{"type": "llm_stepback", "k": 1, "attempts": 2},
# fidelity checks, small n only:
# {"type": "re2_literal", "k": 1}, {"type": "vanilla_literal", "k": 1}
# {"type": "llm_stepback_cot", "k": 1, "attempts": 2}   # with ANSWER_STYLE="brief_reason"
```
Add `"llm_stepback"` (and `_cot`) to `LLM_TYPES` so `llm_ctx` is built; do **not** add it to `REWRITE_TYPES` (no code masking, no `no_prose` skip). `re2` is not an LLM type.

Comparisons to report: `re2` vs original and vs `format_jitter` (a re-read is also a length/format change); `llm_stepback` vs original and vs `llm_knowledge` (does a structured abstraction beat a single appended fact?).

## Sources
- Re2: [arXiv 2309.06275 (HTML v4)](https://arxiv.org/html/2309.06275v4), [HTML v2, templates and answer formats](https://arxiv.org/html/2309.06275v2), [PDF](https://arxiv.org/pdf/2309.06275), [EMNLP 2024](https://aclanthology.org/2024.emnlp-main.871/)
- Step-Back: [arXiv 2310.06117 (HTML v2)](https://arxiv.org/html/2310.06117v2), [PDF, Tables 7–8](https://arxiv.org/pdf/2310.06117), [ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/592da1445a51e54a3987958b5831948f-Abstract-Conference.html)
- Caveat: prompt text was read through a web-page extractor. Template wording above was quoted sentence by sentence, but the Re2 MC wrapper (`\boxed{choice}`) is a reconstruction because the LaTeX is garbled in all online copies.
