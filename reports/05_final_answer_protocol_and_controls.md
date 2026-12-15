# Report 5: final-answer protocol and controls

Scope: research thread 5 of `research_threads_brief.md`. No code was edited. This report gives the fix spec for notebook v4.

Sources checked (cloned and read, Dec 14 2026):

| Source | Where checked |
|---|---|
| CodeMMLU (Nguyen et al., ICLR 2025, arXiv 2410.01999) | `github.com/FSoft-AI4Code/CodeMMLU` @ `2999a6a` (Apr 21 2025): `src/codemmlu/prompts/*.py`, `task_utils.py`, `backends/hf.py`, `__main__.py`, and the paper PDF in the repo (`paper/2410.01999v4.pdf`, §4.1 "Answer extraction", App. B.2, prompt appendix) |
| Kojima et al. 2022, Zero-shot-CoT (2205.11916) | `github.com/kojima-takeshi188/zero_shot_cot` @ `5ef330f`: `main.py` (lines 36–75, 138–181), `utils.py` (`decoder_for_gpt3`, `answer_cleansing`) |
| MMLU (Hendrycks et al., 2009.03300) | `github.com/hendrycks/test` @ `4450500`: `evaluate.py` |
| lm-evaluation-harness MMLU | `EleutherAI/lm-evaluation-harness` @ `f50cdef`: `lm_eval/tasks/mmlu/default/_default_template_yaml`, `generative/`, `flan_cot_zeroshot/` |
| FormatSpread (Sclar et al., 2310.11324) | `github.com/msclar/formatspread`: `grammar_definition.py`, `utils.py` |
| PromptBench (Zhu et al., 2306.04528) | `github.com/microsoft/promptbench`: `promptbench/prompt_attack/attack.py`, `config.py` |

Our code: `/mnt/project-files/codemmlu/src/` (line numbers are per file).

---

## 0. Summary

The answer path has five problems that matter for the transformation study, plus several template mismatches.

1. **The scored answer comes from two different extractors.** `predict` (`07_data.py:91–96`) uses the parsed letter when the regex finds one and the forced letter-probability answer otherwise. A transform that changes how often the model states a letter also changes which extractor scores it. So flips can be extraction artefacts. Fix: score every variant with the same extractor (§3.4).
2. **The parser reads past the answer.** There is no stop-string truncation, and `parse_choice` takes the *last* match. When a 1B model answers "B" and then writes a new "Question: … Answer: D", we score D. CodeMMLU truncates at stop words first, then takes the *first* match (§3.2, tested below).
3. **Double BOS on Llama-3.2.** `apply_chat_template` output already starts with `<|begin_of_text|>`, and `tok(prompt_text)` adds a second one by default (`10_extract.py:6`, `07_data.py:85`, `09_rewrites.py:86`). Qwen3 is not affected. Fix: `add_special_tokens=False` (§3.6).
4. **The letter-token cache is shared across models.** `_LETTER_IDS` (`07_data.py:70`) is keyed by letter only. If Qwen and Llama run in the same kernel, the second model reads the wrong token ids (§3.5).
5. **The jitter control is not meaning-null on code.** Two of the six jitters call `q.strip()` (`09_rewrites.py:72, 76`), which removes the leading indentation of questions that start with code. That can change Python semantics in `execution_prediction`. The jitter is also our own design, not FormatSpread's (§4.1).

The prompt also differs from CodeMMLU's in wording, choice format (`A.` vs `(A)`), the added "Respond with the single letter" instruction, and the subset template (`execution_prediction` should use CodeMMLU's defect/execution template). See §2.

Deliberate, documented deviations that remain: the chat template (through CodeMMLU's own `instruction_prefix`/`assistant_prefix` hook), Qwen3 `enable_thinking=False`, forced letter-logit stage 2 instead of Kojima's 32-token generation, and a non-adversarial typo control instead of PromptBench's adversarial search.

---

## 1. What each source does

### 1.1 CodeMMLU (the benchmark we evaluate on)

**Prompts.** These are zero-shot, per subset, filled by `TEMPLATE.format(**example)` (`task_utils.py`, `_preprocess`). The choices are formatted as `"\n".join(f"({ascii_uppercase[i]}) {choice}")`. Every template ends with `Answer: ` (one trailing space).

`GENERAL_PROMPT["zeroshot"]` (used for `software_principles`, `dbms_sql`, `others`, `programming_syntax`, `api_frameworks`), verbatim:
```
The following are multiple choice questions (with answers) about software development.

Question: {question}
{choices}

Answer: 
```
`DEFECT_PROMPT["zeroshot"]` (`_defect.py`). The repo names this subset `defect_detection`. The paper calls the task *Execution Prediction*, and the HF config we load is `execution_prediction`. Verbatim:
```
The following are multiple choice questions (with answers) about programming problem.

Question: Given a code snippet below, which behavior most likely to occur when execute it?
{question}

{choices}

Answer: 
```
The CoT variants are `cot_zs`. General: "…about software devopment." (the typo is in the source), a line containing a single space, then the same body ending `Answer: Let's think step by step. `. Defect: `zeroshot + "Let's think step by step. "`. The `FIM_PROMPT`, `CODECOMP_PROMPT` and `CODEREPAIR_PROMPT` templates exist for the other real-world subsets (`fill_in_the_middle` uses "Problem statement: {problem_description}\n\nIncomplete Solution:\n{question}\n\nQuestion: The provided solution is missing a part, …").

**Chat wrapping.** The prompt is `instruction_prefix + TEMPLATE + assistant_prefix`. Both default to `""`, so the default run uses raw completion with no chat template.

**Decoding.** Greedy. `GenerationConfig(temperature=0.0)` has no `do_sample`, and the CLI default is `--temperature 0.0`. `max_new_tokens` defaults to 128 in the CLI (`__main__.py:29`); `Evaluator.generate` defaults to 1024. Generation stops at EOS. The stop words `['\n\nQ:', '\n\nQuestion:', '\n\n###', '\n#', "\n<|/", "\n```"]` are applied post hoc (`_stop_at_stop_token`).

**Extraction** (`parse_answer`):
1. `re.search(r"answer is (\(*[A-E][\).]*)", text, IGNORECASE)` takes the first match and strips `( ) .`.
2. Otherwise `re.search(r"(\(*[A-E][\).]*) is correct", text, IGNORECASE)`.
3. Otherwise `re.findall(r"(A|B|C|D|E)", text)[0]` returns the **first capital A–E anywhere** in the text, even inside a word.
4. Otherwise it returns `None`. Paper §4.1: "The model response is required to be parsable; otherwise, it will be marked as unanswered" (scored wrong).

Note: in the released repo, `process_response` and `parse_answer` are defined but never called (`# TODO: process response and extract answer`). The leaderboard takes `<task_id> <answer>` files. So the paper's description plus these two functions are the best available spec.

**Scoring.** Accuracy is exact match on the letter. There is no logit scoring.

**Position bias.** The paper (§4, Table 7, following Zheng et al. 2024) permutes the answer order and reports large swings. This is relevant to our `option_rotate` but is out of scope here (thread 1).

### 1.2 Kojima et al. Zero-shot-CoT, two-stage extraction (`main.py`, `utils.py`)

- **Stage 1 (reasoning):** `x = "Q: " + question + "\n" + "A:"`, then `x + " " + "Let's think step by step."`. For multiple choice, the question string is `stem + " Answer Choices: (A) t1 (B) t2 …"`. Greedy, `temperature=0`, `max_tokens = 128` (`--max_length_cot`), no stop sequence.
- **Stage 2 (answer extraction):** `z2 = x + z + " " + "\nTherefore, among A through E, the answer is"`. The letter range is per dataset: "A through E" for AQuA and CSQA, "A through C" for 3-way, "A through F" for 6-way. Greedy, `max_tokens = 32` (`--max_length_direct`).
- **Cleansing:** `re.findall(r'A|B|C|D|E', pred)` keeps the **first** element for zero-shot and zero-shot-CoT, then strips a trailing `.`. With no candidate, the answer is `""` (wrong).
- **Direct zero-shot baseline (no CoT):** `x + " " + "Among A through E, the answer is"`, one stage with 32 tokens and the same cleansing.

### 1.3 MMLU letter scoring

- **Hendrycks `evaluate.py`:** `"The following are multiple choice questions (with answers) about {subject}.\n\n"`, then k dev shots, then `question + "\nA. c0\nB. c1\nC. c2\nD. c3\nAnswer:"` with **no trailing space**. One forward step at temperature 0 with `logprobs=100`. It reads the log-probs of the tokens `" A"`, `" B"`, `" C"`, `" D"` (**space-prefixed**), takes the argmax, and the softmax over the 4 gives confidence. A letter missing from the top-100 gets −100.
- **lm-eval-harness `mmlu/default`:** `doc_to_text: "{{question.strip()}}\nA. …\nD. {{choices[3]}}\nAnswer:"`, `output_type: multiple_choice`, `doc_to_choice: ["A","B","C","D"]`. It compares the log-likelihood of each continuation with the default target delimiter `" "` (so `" A"` … `" D"`) and scores `acc` on the argmax.
- **lm-eval `mmlu/generative`:** the same prompt, `generate_until ["</s>", "\n"]`, then exact match on the first line after trimming.
- **lm-eval `flan_cot_zeroshot`:** `"Q: …\n(A) … (B) …\nA: Let's think step by step."`, greedy. The strict regex is `(?<=The answer is )(.*)(?=.)`. The flexible one is `\([A-Z]\)` with `group_select: -1` (the **last** parenthesised letter).

### 1.4 FormatSpread (Sclar et al.)

FormatSpread keeps the **content** fixed and samples prompt **formats** from a grammar (`grammar_definition.py`):
- descriptor casing: `x`, `x.title()`, `x.upper()`, `x.lower()`;
- separators between a descriptor and its text: `['', '::: ', ':: ', ': ', ' \n\t', '\n    ', ' : ', ' - ', ' ', '\n ', '\n\t', ':', '::', '- ', '\t']`;
- spaces between fields / options: `['', ' ', '  ', '\t']`;
- option item wrapper: `(x)`, `x.`, `x)`, `x )`, `[x]`, `<x>`;
- option enumeration: `1,2,3`, `A,B,C`, `a,b,c`, Roman numerals (lower and upper), and Unicode Roman.

The same sampled set of formats is reused for every example and model ("formats are generated once and then reused"). The result is reported as the **spread** (max − min accuracy across formats). Scoring is either `exact_prefix_matching` (generation `.strip(' .,()\n-><').lower()` must start with the answer) or `probability_ranking` over the valid options.

### 1.5 PromptBench (Zhu et al.)

PromptBench's character-level attacks are **adversarial** and target the **instruction prompt**, not the sample:
- **DeepWordBug:** `CompositeTransformation([NeighboringCharacterSwap, RandomCharacterSubstitution, RandomCharacterDeletion, RandomCharacterInsertion])`, with constraints `RepeatModification`, `StopwordModification` and `LevenshteinEditDistance(k)`. The search is `GreedyWordSwapWIR` (word-importance ranking via model queries, keeping edits that lower accuracy).
- **TextBugger:** the same character operations with `skip_first_char=True, skip_last_char=True` (insert a space, delete, neighbour swap), plus homoglyphs and embedding word swaps, a USE similarity constraint and greedy WIR search.

Random (non-adversarial) swap noise that keeps the first and last letters is the "Swap" noise of Belinkov & Bisk 2018 (1711.02173). That is the closest literal source for our `char/swap`.

---

## 2. Our prompt vs CodeMMLU

Our prompt is built by `codemmlu_user` (`07_data.py:38–46`), `_fmt_choices` (`07_data.py:32–36`) and `format_prompt` (`08_model.py:2–11`). Current output for a general-subset question:
```
The following is a multiple choice question about software development.

Question:
{q}

Choices:
A. c0
B. c1
...

Respond with the single letter of the correct choice.
```
This is then wrapped in the model's chat template, with Qwen3 `enable_thinking=False`.

| # | Difference | Ours | CodeMMLU | Fix |
|---|---|---|---|---|
| P1 | Header | "The following is a multiple choice question about…" | "The following are multiple choice questions (with answers) about…" | Use the verbatim template |
| P2 | Question layout | `Question:\n{q}\n\nChoices:\n…` | `Question: {q}\n{choices}` (general); the defect template adds a fixed question line and blank lines | Verbatim |
| P3 | Choice labels | `A. text`; multi-line choices become `A.\n<code>` | `(A) text`, joined by `\n`, with no multi-line special case | `"\n".join(f"({L}) {c}")` |
| P4 | Answer cue | Instruction "Respond with the single letter of the correct choice." | No instruction. The template ends with `Answer: ` | Drop the instruction (smoke-test parse rate; see §3.3) |
| P5 | Subset template | General header for all 4 subsets, including `execution_prediction` | `execution_prediction` uses `DEFECT_PROMPT` ("Given a code snippet below, which behavior most likely to occur when execute it?") | Per-subset dispatch, table below |
| P6 | FIM | `Problem description:\n…` before the question | FIM template ("Problem statement: … Incomplete Solution: … Question: The provided solution is missing a part…") | Verbatim FIM template (not in the v3 subsets, but fix it anyway) |
| P7 | Truncation | `q[:6000]` chars | None | Keep. Deviation (context limit); log how many were truncated |
| P8 | Chat wrapping | Chat template, Qwen3 no-think | Raw text by default; `instruction_prefix`/`assistant_prefix` hook for chat | **Deliberate deviation D1** (§5) |
| P9 | `brief_reason` style | "Think briefly (at most three sentences), then finish with 'Answer: <letter>'." | `cot_zs` template ending `Answer: Let's think step by step. ` | If `brief_reason` is used, use `cot_zs` verbatim |

**Fix spec (07_data.py, replaces `_fmt_choices` / `codemmlu_user`).** Copy the strings byte for byte from CodeMMLU @ `2999a6a`. Keep the "devopment" typo in the general `cot_zs`, the trailing space after `Answer:`, and the defect template's blank lines.
```python
CODEMMLU_COMMIT = "2999a6a888734a9dc48cc84d8a77a8311e9ca245"
_GENERAL_ZS = ("The following are multiple choice questions (with answers) about software development.\n\n"
               "Question: {question}\n{choices}\n\nAnswer: ")
_DEFECT_ZS  = ("The following are multiple choice questions (with answers) about programming problem.\n\n"
               "Question: Given a code snippet below, which behavior most likely to occur when execute it?\n"
               "{question}\n\n{choices}\n\nAnswer: ")
_GENERAL_COT = ("The following are multiple choice questions (with answers) about software devopment.\n \n"
                "Question: {question}\n{choices}\n\nAnswer: Let's think step by step. ")
_DEFECT_COT  = _DEFECT_ZS + "Let's think step by step. "
# (copy _FIM_ZS / _CODECOMP_ZS / _CODEREPAIR_ZS the same way if those subsets are enabled)
_TEMPLATE = {  # HF subset name -> (zeroshot, cot_zs)
    "software_principles": (_GENERAL_ZS, _GENERAL_COT), "dbms_sql": (_GENERAL_ZS, _GENERAL_COT),
    "others": (_GENERAL_ZS, _GENERAL_COT), "programming_syntax": (_GENERAL_ZS, _GENERAL_COT),
    "api_frameworks": (_GENERAL_ZS, _GENERAL_COT),
    "execution_prediction": (_DEFECT_ZS, _DEFECT_COT),   # repo name: defect_detection
}
def _fmt_choices(labels, choices):
    return "\n".join(f"({lab}) {c}" for lab, c in zip(labels, choices))   # CodeMMLU task_utils._preprocess
def codemmlu_user(ex, question=None):
    q = question if question is not None else ex["question"]
    q = q[:COMPACT_CFG["max_prompt_chars"]]
    zs, cot = _TEMPLATE[ex["subset"]]
    tmpl = zs if ANSWER_STYLE == "letter" else cot
    return tmpl.format(question=q, choices=_fmt_choices(ex["labels"], ex["choices"]))
```
Use `str.format` only on the template, never on the question: code containing `{}` is safe because `q` is a format *argument*. CodeMMLU's few-shot templates escape `{{}}` for the same reason.

**Interaction with other threads.** `option_rotate` reuses `codemmlu_user` and keeps working. Re2 and Step-Back (thread 4) must insert their text into `{question}` (or append after it) without changing the template's frame. `format_jitter` v2 (§4.1) changes the frame on purpose.

---

## 3. Final-answer extraction and scoring

### 3.1 Current pipeline (ours)
- Generation: `extract_compact` (`10_extract.py:3–44`), greedy argmax, `max_new_tokens = 32` (`04_config.py:38`). It stops at EOS ids (`stop_token_ids`, `08_model.py:13–19`) and has no stop strings.
- `parse_choice` (`07_data.py:51–68`) checks cue regexes in priority order and returns the **last** match of the first cue that hits. Next it tries a leading bare letter, then the **last** standalone letter. Capture is case-sensitive.
- `letter_probs` (`07_data.py:81–89`) re-tokenises `prompt_text + generated_text + "\nFinal answer: "`, takes the max logit over the first token of `"X"` and `" X"` per letter, and applies a softmax over the letters.
- `predict` (`07_data.py:91–96`) returns the parsed letter if there is one, else `argmax(letter_probs)` (mode `"forced"`).
- Runner: `11_runner.py:87` (original), `:131` (variants, then mapped back through `disp2orig`).

### 3.2 Parser behaviour vs CodeMMLU, tested
I ran both parsers on test strings with labels A–D (CodeMMLU's version gets stop-word truncation first):

| model output | ours | CodeMMLU |
|---|---|---|
| `B` | B | B |
| `The answer is (C).` | C | C |
| `(D) is correct` | D | D |
| `B is correct because ...` | **None → forced** | B |
| `B\n\nQuestion: next one?\nAnswer: D` (hallucinated next item) | **D (wrong)** | B |
| `The answer is a list of rows, so B.` | B | **"a"** (IGNORECASE bug) |
| `SELECT returns rows; I pick C.` | C | **E** (first capital inside "SELECT") |
| `I think the correct answer is C, not A.` | C | C |

Our parser is more conservative than CodeMMLU's fallback, which is noisy. But it has the stop-word failure, and "last match" is the opposite of CodeMMLU and Kojima, which both take the first match.

### 3.3 Differences and fixes

| # | Difference | Source behaviour | Fix |
|---|---|---|---|
| E1 | Mixed extractor (`predict`) | Every source uses one extractor for all items | Score the primary metric with one extractor for every variant (§3.4). Keep the other one as a column |
| E2 | No stop-string truncation | CodeMMLU truncates at `['\n\nQ:', '\n\nQuestion:', '\n\n###', '\n#', "\n<|/", "\n```"]` before parsing | Apply `_stop_at_stop_token` to `generated_text` before any parsing, and store both raw and truncated text. Keep generation itself unchanged so trajectories stay comparable to v3. Optionally add the same strings as early-stop criteria (that changes `gen_len`; decide once and keep it fixed) |
| E3 | Last match vs first match | CodeMMLU `re.search` gives the first; Kojima `pred[0]` gives the first | For the CodeMMLU-comparable score, port `parse_answer` **verbatim**, including its noisy fallback. Uppercase the result before comparing, because the IGNORECASE branch can return `"a"` |
| E4 | No "X is correct" pattern | CodeMMLU has it | Covered by the verbatim port |
| E5 | `max_new_tokens = 32` | CodeMMLU CLI 128; Kojima stage 1 128 / stage 2 32 | Set 128 for `letter`. With the instruction removed (P4), 1B chat models often write "The answer is (B) because…", and 32 tokens truncates many of those. Keep 256 for `brief_reason` (deviation from Kojima's 128; document it) |
| E6 | Stage-2 trigger `"\nFinal answer: "` | Kojima: `" \nTherefore, among A through E, the answer is"` (no trailing space, letter range = number of options) | Use Kojima's wording with the range set per item: `f" \nTherefore, among A through {labels[-1]}, the answer is"` |
| E7 | Trailing space in the trigger, and scoring `"X"` or `" X"` | Hendrycks and lm-eval end at `Answer:` with no space and score `" A"` … `" D"`, the space-prefixed single tokens | No trailing space. Score **only** the space-prefixed letter token and assert it is a single token for each label and tokenizer |
| E8 | Stage 2 re-tokenises decoded text | Kojima concatenates strings (API). Exact for API, but for local HF models it re-tokenises and can drift at the boundary | Build stage-2 input from ids: `prompt_ids + gen_ids + tok(trigger, add_special_tokens=False).input_ids`. This also guarantees the stage-2 context equals what the model actually generated |
| E9 | Stage 2 via letter logits instead of a 32-token greedy generation plus a first-letter regex | Kojima generates and regexes; MMLU scores logits | **Deliberate deviation D3** (§5): a single forward pass, always defined, identical across variants. Record `letter_mass` (below) to show when the model did not want to emit a letter |
| E10 | `conf = probs[pred]` when `pred` came from the parser | Hendrycks: confidence = softmax of the same letters that were argmaxed | Confidence comes from the stage-2 distribution, paired with the stage-2 answer |
| E11 | Gold normalisation `str(row["answer"]).strip().upper()[:1]` | n/a | I could not open the HF dataset card (host blocked here), so add `assert ex["answer"] in ex["labels"]` in `_norm_example`. If `answer` were ever an int index, this line would silently make every item wrong |
| E12 | Unparseable answer | CodeMMLU: "unanswered", scored wrong | In the CodeMMLU-comparable score, `None` counts as wrong. Report the unanswered rate per subset and variant |

### 3.4 Protocol to adopt (v4)

Generation (stage 1) stays as now: greedy, chat-wrapped verbatim CodeMMLU template. After that, compute **two answers for every original and every variant, with the same code path**:

1. **`pred` (primary, used for flips / vote@k / fit table): two-stage forced letter (Kojima stage-2 trigger + MMLU letter-logit scoring).**
   ```python
   def _trigger(labels): return f" \nTherefore, among A through {labels[-1]}, the answer is"   # Kojima main.py:138
   _LETTER_IDS = {}                                   # keyed by (tokenizer name, letter)
   def _letter_id(tok, lab):
       key = (tok.name_or_path, lab)
       if key not in _LETTER_IDS:
           ids = tok.encode(" " + lab, add_special_tokens=False)
           assert len(ids) == 1, f"' {lab}' is not one token for {tok.name_or_path}: {ids}"
           _LETTER_IDS[key] = ids[0]
       return _LETTER_IDS[key]
   @torch.inference_mode()
   def stage2_letter(tok, model, prompt_ids, gen_ids, labels):
       trig = tok(_trigger(labels), add_special_tokens=False).input_ids
       ids = torch.tensor([list(prompt_ids) + list(gen_ids) + trig], device=model.device)
       logp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
       lp = torch.stack([logp[_letter_id(tok, l)] for l in labels])
       probs = torch.softmax(lp, 0).cpu().numpy()                      # renormalised over letters (Hendrycks)
       letter_mass = float(lp.exp().sum())                              # share of full-vocab mass on the letters
       return {l: float(p) for l, p in zip(labels, probs)}, letter_mass
   ```
   `extract_compact` must return `prompt_ids` (`enc.input_ids[0].tolist()`) so stage 2 can reuse them. `pred = argmax(probs)`, `conf = probs[pred]`.
2. **`pred_codemmlu` (benchmark-comparable, audit): CodeMMLU `parse_answer` verbatim on the stop-truncated text.** Uppercase it, and count it as wrong if `None` or not in `labels`.
   ```python
   _CM_STOP = ['\n\nQ:', '\n\nQuestion:', '\n\n###', '\n#', "\n<|/", "\n```"]
   def cm_truncate(s):
       cut = [i for i in (s.find(t) for t in _CM_STOP) if i != -1]
       return s[:min(cut)] if cut else s
   def cm_parse(s):                                   # CodeMMLU task_utils.parse_answer, verbatim
       e = re.search(r"answer is (\(*[A-E][\).]*)", s, flags=re.IGNORECASE)
       if e: return e.group(1).replace("(", "").replace(")", "").replace(".", "").strip()
       e = re.search(r"(\(*[A-E][\).]*) is correct", s, flags=re.IGNORECASE)
       if e: return e.group(1).replace("(", "").replace(")", "").replace(".", "").strip()
       m = re.findall(r"(A|B|C|D|E)", s)
       return m[0] if m else None
   ```
   Keep our `parse_choice` only as a third, diagnostic column (`pred_parsed`), run on the truncated text. Keep `earliest_correct_step` on our parser (it is a trajectory diagnostic, not a score).
3. **Health check** (replaces `13_fit_table.py:73–82`), per subset × variant: CodeMMLU unanswered rate, agreement `pred == pred_codemmlu`, mean `letter_mass`, share hitting `max_new_tokens`. Warn if agreement is < 90% or mean `letter_mass` is < 0.5 on the originals. Then the fit table can be re-run with `pred_codemmlu` as a robustness check.

Why the forced letter is primary: it is defined for every item and is extracted the same way in every variant, so a transform cannot move items between extraction modes. That was the brief's stated goal. CodeMMLU's own regex is kept so our base accuracy can be compared with the leaderboard.

**Smoke test before the full run:** n=20 per subset on both models, letter style without our instruction (P4). If the CodeMMLU unanswered rate is > 20% on a model, the documented fallback is to append our one-line instruction ("Respond with the single letter of the correct choice.") after `Answer: `'s line as deviation D2b. This does not affect the primary score, which never depends on parsing.

### 3.5 Letter-token cache bug
`_LETTER_IDS = {}` (`07_data.py:70`) caches `lab → ids` for the first tokenizer it sees. In one Colab session running Qwen3 and then Llama-3.2, Llama would read Qwen's token ids. Fix: key the cache by `(tok.name_or_path, lab)` as above, or clear it in `load_model`. Also check the v3 runs: if both models were run in one kernel without a restart, the second model's `probs`/`conf`/forced predictions are wrong.

### 3.6 Double BOS (Llama-3.2)
`format_prompt` returns a chat-template string that already begins with `<|begin_of_text|>`. `tok(prompt_text, …)` defaults to `add_special_tokens=True`, and the Llama-3 tokenizer then prepends another BOS. Affected: `10_extract.py:6`, `07_data.py:85`, `09_rewrites.py:86`. Qwen tokenizers add no BOS, so Qwen is unaffected. Fix: `add_special_tokens=False` in all three calls whenever the text came from `apply_chat_template`. I could not load the tokenizer here (Hugging Face is not reachable from this machine), so confirm with one line in Colab: `tok(format_prompt(tok,"hi"), add_special_tokens=True).input_ids[:2]` shows two `128000` ids if the bug is live.

---

## 4. Controls

### 4.1 `format_jitter` (`09_rewrites.py:70–77`, `193–201`)

What it does: it picks `_JITTERS[sample % 6]`. The six are: prefix "Consider the following. ", wrap in double quotes (`'"' + q.strip() + '"'`), prefix "Q: ", prefix "[1] ", prefix "Question text: ", and suffix `q.strip() + "\n(end of question)"`. With k=3, every question gets jitters 0, 1 and 2.

| # | Issue | Detail |
|---|---|---|
| J1 | No published source | FormatSpread varies the *format* (descriptor casing, separators, spacing, option wrappers) while keeping the content fixed. Ours inserts new *words* into the content ("Consider the following.", "(end of question)", "Question text:"), so it is a light content edit, not a format change |
| J2 | Not meaning-null on code | `q.strip()` in jitters 1 and 5 removes leading indentation and blank lines. For questions that start with indented code this can change Python semantics, which matters for `execution_prediction`. Quote-wrapping code that itself contains `"` is also ambiguous |
| J3 | Clashes with the template | "Q: " and "Question text: " sit right after the template's own `Question:` ("Question: Q: …") |
| J4 | Same jitters for every item | k=3 always gives jitters 0–2, so the control measures three fixed edits. That part matches FormatSpread's "same formats for all items", but the edits themselves are the issue |
| J5 | Not reported as spread | FormatSpread's statistic is max − min accuracy over formats. We only report vote@k vs control |

**Fix: replace it with `format_jitter` v2, a FormatSpread-grammar control.** Sample formats from the published grammar and apply them to the **template frame**, not the question text:
- `Question:` descriptor casing ∈ {as-is, title, upper, lower} (FormatSpread `TEXT_DESCRIPTOR_FN_LIST`);
- the separator after `Question` ∈ FormatSpread `CHOSEN_SEPARATOR_LIST`, excluding `''`;
- field spacing (the `\n` between the question and the choices block, and between choices) ∈ {`\n`, `\n\n`, `\n `} (FormatSpread uses `['', ' ', '  ', '\t']` between options; restrict this to newline-based variants, because code choices span several lines);
- option item wrapper ∈ {`(x)`, `x.`, `x)`, `x )`, `[x]`, `<x>`} (`ITEM_WRAPPER_LIST`).

Hold these fixed, so the extraction stays identical across variants (deliberate deviation D4): the **label set A–D** (FormatSpread's number-format axis is excluded), the question and choice **text** (byte-identical, no strip), the header sentence, the final `Answer: ` cue, and the stage-2 trigger.

Sample k formats **once** with a fixed seed (for example `random.Random(f"{SEED}|formatspread")`), excluding the original format, and use the same k formats for every question and both models. Report per-subset accuracy for each format and the spread (max − min), next to vote@k. `num_changed` is always 1, and `guard="ok"`.

If v2 is too big a change for v4, a minimal patch to the current jitter: remove `.strip()` from jitters 1 and 5, drop "Q: " and "Question text: " (J3), and label it in the report as an "ad-hoc wording control (no published source)".

### 4.2 Character-swap typo control (`06_codesafe_transforms.py:86–87`, `117–131`, wrapped by `_on_prose` at `100–115`)

What it does: on prose only (code is masked to `[[Cn]]`), for each alphabetic word of length > 3, with probability `p`, it applies `neighbor_swap` `edits` times. `neighbor_swap` swaps positions `i` and `i+1` with `i ∈ [1, len−3]`, so the first and last letters never move. It is random and non-adversarial, seeded per (uid, variant, sample). It is currently **off** in v3 (`12_run.py:16`, commented out).

| # | Difference from PromptBench | Verdict |
|---|---|---|
| C1 | PromptBench attacks the instruction prompt; we perturb the question | Deliberate; we want question-level noise |
| C2 | PromptBench searches adversarially (greedy word-importance ranking, keeping edits that hurt the model); ours is random | **Deliberate deviation D5.** An adversarial search uses the model and gold label, so it cannot serve as a control. Cite Belinkov & Bisk 2018 "Swap" noise as the literal source and PromptBench DeepWordBug/TextBugger as the adversarial counterpart |
| C3 | Ours keeps the first and last letters | Matches TextBugger's swap (`skip_first_char=True, skip_last_char=True`) and Belinkov & Bisk. DeepWordBug's swap does not skip them. Keep ours |
| C4 | PromptBench forbids edits to stop-words (`StopwordModification`) | Ours can hit "with", "from", "that", "this". Fix: skip NLTK English stop-words (matches the PromptBench constraint) |
| C5 | PromptBench bounds the edit distance (DeepWordBug `levenshtein_edit_distance`) | Ours is bounded by `edits` per word and `p`. Fine. Record `p` and `edits` in the variant key (already done: `swap_p{p}`) |
| C6 | Technical terms in prose are noised | `_CODE_CHARS` only masks tokens with code punctuation, camelCase, etc. Bare terms like `varchar`, `PRIMARY`, `JOIN`, `Python`, `NumPy` can be swapped, and in a code benchmark that can change meaning. Our own safeguard (not from a source): also skip ALL-CAPS words and words with an internal capital |
| C7 | `"book"`-type words (identical neighbours) | The swap gives the same word and is correctly not counted. If all candidates are like this, `guard="no_change"` and the sample falls back to the original. Fine |

---

## 5. Deliberate, documented deviations (what cannot be copied literally at ~1–2B)

| ID | Deviation | Why |
|---|---|---|
| D1 | Chat template around the verbatim CodeMMLU template (Qwen3 `enable_thinking=False`) instead of raw completion | Our models are instruct/chat checkpoints. CodeMMLU supports this through `instruction_prefix`/`assistant_prefix`, and `apply_chat_template` is the exact form of those prefixes. Note that Llama-3's template trims the message, so the trailing space of `Answer: ` is lost. A raw-text run (no chat template) at n=20 is a cheap sensitivity check |
| D2 | No answer instruction (P4). D2b fallback: our one-line instruction, only if the unanswered rate is > 20% in the smoke test | Small models may not answer a bare `Answer: ` cue reliably. The primary score does not depend on this |
| D3 | Kojima stage 2 done as one forward pass with letter logits (MMLU-style) instead of a 32-token greedy generation plus a first-letter regex | Always defined and identical across variants. It also gives a calibrated confidence for wvote/maxconf. `letter_mass` reports when the model's own next token was not a letter |
| D4 | FormatSpread grammar without the option-enumeration axis, and the answer cue held fixed | Keeps the label set and extraction identical, so the control isolates format effects from extraction effects |
| D5 | Random typo noise instead of PromptBench's adversarial search | A control cannot be optimised against the gold label |
| D6 | `max_prompt_chars = 6000` truncation | Context and memory on a T4/L4. Log the count of truncated items |
| D7 | `brief_reason` uses 256 new tokens vs Kojima's 128 | The trajectory metrics need longer generations. Only relevant if that style is used |

---

## 6. Change list for notebook v4 (in merge order)

1. `07_data.py`: verbatim per-subset templates and `(A)` choices (§2). Drop the answer instruction. Add `assert answer in labels` in `_norm_example`.
2. `10_extract.py:6`, `07_data.py:85`, `09_rewrites.py:86`: `add_special_tokens=False` for chat-template strings. `extract_compact` also returns `prompt_ids`.
3. `07_data.py`: replace `letter_probs`/`predict` with `stage2_letter` (Kojima trigger, `" X"` token ids, cache keyed by tokenizer, ids-based input, `letter_mass`), plus `cm_truncate` + `cm_parse`. `predict` returns `pred` (forced, primary), `pred_codemmlu`, `pred_parsed`, `probs`, `conf`, `letter_mass`.
4. `11_runner.py:87, 131`: store all fields for the original and every variant. Map `pred_codemmlu`/`pred_parsed` back through `disp2orig` exactly like `pred`. Add the new columns to `write_multi_csv`. Bump `OUT_NAME` so v3 records are not mixed in on resume.
5. `04_config.py:38`: `max_new_tokens = 128` for `letter`.
6. `13_fit_table.py:73–82`: the new health check (§3.4). Add a fit-table re-run on `pred_codemmlu`.
7. `09_rewrites.py`: `format_jitter` v2 (FormatSpread grammar on the frame, fixed formats across items, spread metric), or at minimum the no-strip patch (§4.1).
8. `06_codesafe_transforms.py`: char swap skips stop-words, ALL-CAPS words and words with an internal capital. Re-enable it in `12_run.py` only if the team wants the typo control back.
9. Before the full run: an n=20 smoke test on both models in **fresh kernels**. Check that the double BOS is gone, check `letter_mass`, and check the CodeMMLU unanswered rate.

Open items I could not verify here (Hugging Face is not reachable from this machine): the exact `answer` field type and config names of `Fsoft-AIC/CodeMMLU` on HF (v3 loaded `execution_prediction`, so the name exists), and whether any subset has more than 5 options (CodeMMLU's regex assumes A–E; our labels come from `len(choices)`).
