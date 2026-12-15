# Generated Knowledge Prompting: fidelity report (thread 3)

**Paper:** Liu, Liu, Lu, Welleck, West, Le Bras, Choi, Hajishirzi. *Generated Knowledge Prompting for Commonsense Reasoning.* ACL 2022. arXiv [2110.08387](https://arxiv.org/abs/2110.08387) ([ACL anthology](https://aclanthology.org/2022.acl-long.225)).
**Authors' code:** [github.com/liujch1998/GKP](https://github.com/liujch1998/GKP) (branch `master`): `knowledge/gpt3_generate_knowledge.py`, `utils/gpt3_generation.py`, `knowledge/prompts/*_prompt.txt`, `inference/infer_t5.py`, `inference/infer_numersense_t5.py`.
**Our code:** `/mnt/project-files/codemmlu/src/` (identical to cells in `Transformations_CodeMMLU.ipynb` v3; checked by string match).

**Verdict:** our `llm_knowledge` is *inspired by* GKP but is not GKP. Seven of the paper's core choices differ: prompt format and demonstrations, decoding (greedy vs nucleus sampling), number of statements (3 vs 20), knowledge position (append vs prepend), the no-knowledge pass is missing from the aggregation, the confidence used for the max rule, and extra filtering/retries. All of them except the generator size and the scoring function can be copied literally on a 1–2B model. Exact fix spec is in §4.

---

## 1. What the paper does, exactly

Two stages. A **knowledge model** generates statements from the question alone; an **inference model** answers the question once per statement and once without knowledge; the most confident single prediction wins.

### 1.1 Knowledge generation

| Item | Paper / authors' code |
|---|---|
| Generator | GPT-3 `davinci` (175B base model), raw text completion, no chat format (`utils/gpt3_generation.py`: `engine='davinci'`). Separate from the inference model in most experiments. |
| Generator input | The **question only**. Never the answer choices or the gold answer. |
| Prompt | Fixed task instruction + **5 fixed human-written demonstrations** (question → knowledge pairs) + the test question. Same 5 demos for every test question of a task. |
| Format (verbatim, QASC/CSQA2 instruction) | see block below |
| Decoding | Nucleus sampling, `top_p=0.5`, `temperature=1.0` (code default; the paper does not state temperature), `max_tokens=60` in code (paper text says 64; 128 for CSQA2), **stop at `"\n"`**. |
| Number of statements M | **M = 20** per question (`num_knowledge=20`, one API call with `n=20`). CSQA2 uses M = 5. |
| Post-processing | `.lstrip()` each generation, drop empty strings, dedup with `list(set(...))`. Nothing else: no answer-leak filter, no length filter, no retries. |

Verbatim prompt file (`knowledge/prompts/qasc_prompt.txt`):

```
Generate some knowledge about the input. Examples:

Input: What type of water formation is formed by clouds?
Knowledge: Clouds are made of water vapor.

Input: What can prevent food spoilage?
Knowledge: Dehydrating food is used for preserving food.

Input: The process by which genes are passed is
Knowledge: Genes are passed from parent to offspring.

Input: The stomach does what in the body?
Knowledge: The stomach is part of the digestive system.

Input: What can cause rocks to break down?
Knowledge: Mechanical weathering is when rocks are broken down by mechanical means.

Input: {question}
Knowledge:
```

Other instructions: CSQA "Generate some knowledge about the concepts in the input. Examples:"; NumerSense "Generate some numerical facts about objects. Examples:". The CSQA demos come from the training set with manually written knowledge; QASC uses one gold fact per demo.

### 1.2 Knowledge integration and inference

* Inputs: `q_0 = q` (no knowledge) and `q_m = [k_m || q]` for m = 1..M, i.e. **one statement per input, prepended to the question**, joined by a single space. In code: `source = f'{knowledge} {source}'` for T5 / Unicorn / NumerSense (`--h 1` = one statement per pass). The one exception is UnifiedQA, where the knowledge goes after the choices: `f'{query} \n (a) .. (b) .. \n {knowledge}'`.
* Score per choice: `s_I(a|q) = Σ_i log p(a_i | a_<i, q)` (summed answer-token log-likelihood), turned into `p_I(a|q) = softmax over the choices`.
* Inference models: zero-shot T5-11b, GPT-3 (few-shot), fine-tuned UnifiedQA and Unicorn. GPT-3 was also used as both generator and answerer (+9.0% on NumerSense), so "same model generates and answers" is a configuration the paper tested.

### 1.3 Aggregation and final answer

Eq. 1: `p_I(a | q, K_q) ∝ max_{0 ≤ m ≤ M} p_I(a | q_m)`, prediction `â = argmax_a max_{0≤m≤M} p_I(a | q_m)`.
The no-knowledge pass m = 0 **competes** with the knowledge passes. In code: `probs_` is stacked over [no-knowledge, k_1 .. k_M], `probs = max(probs_, dim=0)`, `pred = argmax(probs)` (`--aggfunc best_prob`, the default). The answer is chosen by scoring, never parsed from generated text.

### 1.4 Ablations that matter for us

* **Generator size (NumerSense dev, T5-11b inference):** 175B gives +10.5, 6.7B gives +5.0, **1.3B and 0.4B give no significant gain.** Our generator is 1–1.7B, so the paper itself predicts roughly null gains. Any gain we see is a finding, not a replication.
* **M:** accuracy rises with M and saturates at about M = 20, then declines slightly.
* **Integration (QASC dev):** max-confidence 58.32 > mixture-of-experts (sum) 56.26 > product-of-experts 55.94.
* Gains are larger for zero-shot and for smaller inference models.

---

## 2. Where our code implements it

| Piece | Location |
|---|---|
| Prompt `_KNOW_TMPL` | `src/09_rewrites.py:60-68` |
| Type registration `APPEND_TYPES = {"llm_knowledge"}` | `src/09_rewrites.py:79` |
| Generator call (same model, chat template, greedy) | `_llm_generate`, `src/09_rewrites.py:83-91` |
| Exemplar draw (random unscored *questions*, no knowledge) | `_draw_exemplars`, `src/09_rewrites.py:96-99`; pool built in `src/07_data.py:25-27` |
| Output cleaning | `_clean_rewrite`, `src/09_rewrites.py:101-110` |
| Append guards | `_check_guards_append`, `src/09_rewrites.py:121-126` |
| Generation loop, temperature, input, append | `llm_rewrite`, `src/09_rewrites.py:140-191` (temperature line 145/159, input `text[:2000]` line 160, prompt line 172-175, append `"\nRelevant background: "` line 180-182) |
| Leak audit (flag only) | `src/09_rewrites.py:255-257` |
| Run config `{"type": "llm_knowledge", "k": 3, "attempts": 3, "n_exemplars": 4}` | `src/12_run.py:14` |
| Per-sample seed, conf = `probs[pred]` | `src/11_runner.py:216, 242-249` |
| Letter probabilities (confidence) | `letter_probs` / `predict`, `src/07_data.py:80-96` |
| Max-confidence aggregation `maxconf@k` | `src/13_fit_table.py:44, 53-57` |

---

## 3. Every difference

| # | Aspect | Paper | Ours | Severity | Copyable at 1–2B? |
|---|---|---|---|---|---|
| D1 | Generator model | GPT-3 davinci 175B, separate from answerer | Same 1–1.7B model that answers | High (paper: ≤1.3B gives no gain) | **No: documented deviation** |
| D2 | Prompt format | `Generate some knowledge about the input. Examples:` + `Input:/Knowledge:` pairs, raw completion | Instruction + "Rules" list, through chat template | High | Yes |
| D3 | Demonstrations | 5 fixed, human-written **question → knowledge** pairs per task | 4 random unscored **questions only** (no knowledge shown), redrawn per attempt/sample as "style examples" | High: the model never sees what a knowledge statement looks like | Yes |
| D4 | Content constraints | None | "ONE short sentence", "Do NOT answer", "general fact … not about this specific code" | Medium | Yes (drop them) |
| D5 | Decoding | Nucleus top_p 0.5, T 1.0, ≤60 tokens, stop `\n` | Greedy (T 0), 128 tokens, no newline stop; diversity comes only from different exemplars | High | Yes |
| D6 | Number of statements | M = 20 (dedup) | k = 3 | High (max rule depends on M) | Yes, costs compute (§4.6) |
| D7 | Post-processing | lstrip, drop empty, dedup | `_clean_rewrite` strips prefixes, keeps first paragraph; guards reject <10 or >400 chars or "the answer is"-style text; up to 3 retries per sample | Low–medium | Yes |
| D8 | Integration | **Prepend**: `"{k} {q}"`, one statement per input | **Append**: `"{q}\nRelevant background: {k}"` | Medium | Yes |
| D9 | No-knowledge pass in aggregation | m = 0 included in the max | `vs()` adds the original only for `option_rotate` (`13_fit_table.py:44`), so `maxconf@k` for knowledge **excludes** it | High (changes the rule) | Yes |
| D10 | Confidence used for the max | Per-choice softmax over answer scores, argmax over max-over-m of all choices | `conf = probs[pred]` where `pred` is the **parsed** letter; `probs` read *after* the model's own generated answer + `"\nFinal answer: "` | Medium–high: the probe conditions on the model having already written its letter, so conf is near 1 for the stated letter and rarely discriminates between variants | Partly (see D11) |
| D11 | Answer scoring function | Summed log-likelihood of the answer **text**, choices not necessarily shown (T5 zero-shot) | Letter token probability with choices shown (MMLU style) | Low | Documented deviation: letter scoring is the standard MC equivalent for CodeMMLU and is what the UnifiedQA setting in the paper approximates (choices in input) |
| D12 | Generator input truncation | Full question | `text[:2000]` | Low | Yes (or keep, since `max_prompt_chars`=6000 applies elsewhere) |
| D13 | Determinism | Sampling, no seed control | Greedy, deterministic | n/a | Keep reproducible via seeded sampling |

Notes on what already matches: the generator sees the question but never the choices or gold (matches); the leak audit is flag-only (paper has none, so harmless); the duplicate handling in the runner (`tf_key`) is compatible with paper dedup.

---

## 4. Exact fix spec (for notebook v4)

### 4.1 Prompt (replaces `_KNOW_TMPL`, `09_rewrites.py:60-68`)

Use the paper's generic QASC/CSQA2 instruction verbatim, 5 fixed demos per subset, raw completion:

```python
_GKP_HEAD = "Generate some knowledge about the input. Examples:\n\n"
def gkp_prompt(subset, question):
    demos = GKP_DEMOS[subset]                       # exactly 5 (question, knowledge) pairs, fixed
    body = "".join(f"Input: {q}\nKnowledge: {k}\n\n" for q, k in demos)
    return _GKP_HEAD + body + f"Input: {question}\nKnowledge:"
```

`GKP_DEMOS`: 5 pairs per subset, **fixed** (same for every question), questions taken once from the unscored pool of that subset (seeded draw, then frozen in the notebook as literals), knowledge **written by a human** in one sentence, as in the paper (one relevant fact, not the answer). Draft demos to adapt (they must be replaced or checked against real unscored CodeMMLU items before the v4 run; HF is not reachable from this research sandbox so I could not pull them):

```python
GKP_DEMOS = {
 "dbms_sql": [
  ("Which SQL clause is used to filter groups produced by GROUP BY?",
   "WHERE filters rows before grouping, while HAVING filters the groups after aggregation."),
  ("Which normal form removes transitive dependencies on the primary key?",
   "A transitive dependency is when a non-key column depends on another non-key column."),
  ("What does a LEFT JOIN return when there is no matching row in the right table?",
   "Outer joins keep unmatched rows and fill the missing columns with NULL."),
  ("Which property of a transaction guarantees that committed changes survive a crash?",
   "ACID stands for atomicity, consistency, isolation and durability."),
  ("Which index type is best suited to range queries on a numeric column?",
   "B-tree indexes keep keys in sorted order."),
 ],
 "programming_syntax": [
  ("In Python, what is the type of the expression 3 / 2?",
   "In Python 3 the / operator always performs true division."),
  ("Which keyword declares a constant reference in JavaScript?",
   "Variables declared with const cannot be reassigned."),
  ("In C, what does the expression sizeof(char) evaluate to?",
   "The C standard defines the size of char as one byte."),
  ("Which Java keyword prevents a method from being overridden?",
   "A final method cannot be overridden by subclasses."),
  ("What does the 'self' parameter refer to in a Python method?",
   "Instance methods receive the object they were called on as their first argument."),
 ],
 "others": [
  ("Which design pattern ensures a class has only one instance?",
   "Creational patterns control how objects are instantiated."),
  ("What is the main purpose of a version control system?",
   "Version control records changes to files over time so earlier versions can be recovered."),
  ("Which HTTP status code indicates that a resource was not found?",
   "HTTP 4xx status codes signal client errors."),
  ("What is the average time complexity of lookup in a hash table?",
   "Hash tables compute the storage position of a key directly from its hash."),
  ("Which testing level checks individual functions in isolation?",
   "Unit tests exercise the smallest testable parts of a program."),
 ],
 "execution_prediction": [
  ("What is printed by: x = [1, 2, 3]; print(x[-1])",
   "Negative indices in Python count from the end of a list."),
  ("What is the output of: print(len('abc' * 2))",
   "Multiplying a Python string by an integer repeats it."),
  ("What does this return: def f(n): return n if n < 2 else f(n-1) + f(n-2); f(5)",
   "This recursion computes the Fibonacci sequence, starting 0, 1, 1, 2, 3, 5."),
  ("What is printed by: for i in range(1, 4): print(i, end='')",
   "range(a, b) produces integers from a up to but not including b."),
  ("What is the value of 7 // 2 in Python?",
   "The // operator performs floor division."),
 ],
}
```

Generator input `{question}`: the full original question text (code included), no choices, no gold. Keep `text[:2000]` only if long code breaks the context; otherwise pass it whole (D12). Collapse internal blank lines in the *demo* questions only; the test question is passed as-is.

### 4.2 Calling the generator: raw completion, not chat

The paper used a base model completing a few-shot pattern. Bypass `format_prompt`: tokenise the prompt string directly (`tok(prompt, return_tensors="pt")`, with BOS as the tokenizer adds it). For Qwen3-1.7B / Llama-3.2-1B-Instruct this is still the post-trained checkpoint, which is a documented deviation (D1), but the format is the paper's. Do not use `enable_thinking`.

### 4.3 Decoding (replaces greedy loop/attempts in `llm_rewrite` for this type)

```python
GKP_M, GKP_TOP_P, GKP_TEMP, GKP_MAX_TOKENS = 20, 0.5, 1.0, 60
set_seed(_variant_seed(uid, "llm_knowledge", 0))               # reproducible sampling
out = model.generate(**enc, do_sample=True, top_p=GKP_TOP_P, temperature=GKP_TEMP,
                     max_new_tokens=GKP_MAX_TOKENS, num_return_sequences=GKP_M,
                     pad_token_id=tok.eos_token_id,
                     stop_strings=["\n"], tokenizer=tok)        # or cut at first "\n" after decoding
gens = [tok.decode(o[L:], skip_special_tokens=True) for o in out]
gens = [g.split("\n")[0].lstrip() for g in gens]                # stop at newline, lstrip (paper)
gens = [g for g in gens if g.strip() != ""]                     # drop empty (paper)
knowledges = sorted(set(gens))                                  # dedup (paper uses set(); sort for determinism)
```

Generate all M once per question (not once per sample), cache them on the record (e.g. `rec["gkp_knowledge"]`), then each unique statement becomes one sample. No `attempts`, no retries, no `_clean_rewrite` (remove the strip of "Knowledge:" prefixes; with the stop at `\n` it is not needed). `_check_guards_append` becomes **log-only** (store `guard` but always apply), since the paper filters nothing; keep the leak flag as an audit column.

### 4.4 Integration (replaces `09_rewrites.py:182`)

```python
new_text = f"{k} {text}"          # paper: q_m = [k_m || q], single space, one statement per input
```

This goes into `codemmlu_user(ex, new_text)` as before, so it lands under `Question:` with the choices after it. Drop the `"Relevant background:"` label.

### 4.5 Aggregation (replaces `_maxconf` use for `llm_knowledge`, `13_fit_table.py:44, 53-57`)

```python
def _gkp_pred(r, ss):
    passes = [r["original"]] + [s for s in ss if not s.get("duplicate")]    # m = 0 .. M
    best = {}
    for p in passes:
        for lab, pr in (p.get("probs") or {}).items():
            best[lab] = max(best.get(lab, 0.0), pr)                          # max over m, per choice
    return max(best, key=best.get) if best else r["original"]["pred"]        # argmax over choices
```

and make `vs()` include the original for `llm_knowledge` as well as `option_rotate`. Report this as the headline `gkp@M` column for knowledge; `vote@k`, `mean@k`, `wvote@k` can stay as extra columns but are not the paper's rule.

### 4.6 Confidence source (D10) — coordinate with thread 5 (answer protocol)

`p_I(a|q_m)` must be the model's belief **before** it writes its answer. Current `letter_probs` appends the model's own generation then `"\nFinal answer: "`, so in `ANSWER_STYLE="letter"` the probability mostly echoes the letter it already wrote. For GKP, compute letter probabilities at the first answer position: run the prompt `format_prompt(tok, codemmlu_user(ex, q_m))` and read the next-token distribution over the letter tokens (renormalised over A–D). That value is already available as `out.logits[:, -1, :]` in `extract_compact` (`10_extract.py`, first forward pass) and costs nothing extra. Store it as `probs_prompt` and use it in §4.5. If thread 5 standardises a different letter-scoring protocol, use that one, as long as it is computed identically for m = 0 and every m ≥ 1.

### 4.7 Cost and M

Answer passes per question for this transform go from 3 to up to 20 (after dedup often fewer). In `letter` style each pass is ≤32 new tokens. If that is too slow for v4: the scoring needed for §4.5 is one forward pass per statement (no generation), so run the 20 statements through a prompt-only scoring pass and keep full trajectory extraction only for the first 3 statements. If even that is too slow, use M = 5 (the paper's own CSQA2 setting) and record it as a deviation. Do not go below 5.

### 4.8 Config line (`12_run.py:14`)

```python
{"type": "llm_knowledge", "M": 20, "top_p": 0.5, "temperature": 1.0, "max_tokens": 60}
```
and record these plus `"generator": "same model, raw completion"` in the run's `config.json`.

---

## 5. Deliberate, documented deviations (cannot be copied literally)

1. **Generator size (D1).** Paper: GPT-3 175B. Ours: the 1–1.7B answer model itself. The paper's own ablation reports no significant gain with 1.3B or 0.4B generators, so a null result is the expected outcome and should be reported as consistent with Liu et al., not as a failure of the method. Same-model generation is supported by the paper's GPT-3 self-knowledge experiment.
2. **Scoring function (D11).** Paper: summed log-likelihood of answer text (T5 infilling) or text generation over choices. Ours: next-token letter probability with choices in the prompt, renormalised over the letters. This is the standard MMLU/CodeMMLU scoring and keeps the answer protocol identical across all transforms.
3. **Base vs instruct checkpoint.** Paper used base davinci for generation; we use the post-trained checkpoint with a raw (non-chat) few-shot prompt.
4. **Demos.** Paper demos come from each task's training set with human knowledge. CodeMMLU has only a test split, so demos come from the unscored test pool (as our exemplars already do) with knowledge written by us.
5. **Code in the question.** The paper's tasks are short natural-language questions. CodeMMLU questions can contain long code; we pass it to the generator whole and do not mask it (knowledge needs to see the code).
