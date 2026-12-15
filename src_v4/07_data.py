# ============================================================================
# CodeMMLU loader, prompt, and answer extraction (v4: report 5 + reports 1/3).
# Each example becomes a dict: uid, subset, task_id, question, choices, labels,
# answer (gold letter), problem_description (fill_in_the_middle only).
# ============================================================================
HF_CODEMMLU = "Fsoft-AIC/CodeMMLU"
LETTERS = string.ascii_uppercase

def _norm_example(subset, row):
    choices = [str(c) for c in row["choices"]]
    return {"uid": f"{subset}/{row['task_id']}", "subset": subset, "task_id": str(row["task_id"]),
            "question": row["question"], "choices": choices, "labels": list(LETTERS[:len(choices)]),
            "answer": str(row["answer"]).strip().upper()[:1],
            "problem_description": row.get("problem_description") or ""}

def _check_example(ex):
    assert ex["answer"] in ex["labels"], f"{ex['uid']}: gold {ex['answer']!r} not in {ex['labels']}"   # report 5 E11
    return ex

def load_examples(subsets, n_per_subset, seed=SEED):
    """Random (seeded) sample of n_per_subset questions from each subset.
    Also returns, per subset, a pool of UNSAMPLED questions for style exemplars
    (CodeMMLU only has a test split, so exemplars come from the questions we do NOT score)."""
    examples, pools, info = [], {}, {}
    for sub in subsets:
        ds = load_dataset(HF_CODEMMLU, sub, split="test")
        rng = random.Random(f"{seed}|{sub}")
        order = list(range(len(ds))); rng.shuffle(order)
        picked, rest = order[:n_per_subset], order[n_per_subset:n_per_subset + 64]
        examples += [_check_example(_norm_example(sub, ds[i])) for i in picked]
        pools[sub] = [ds[i]["question"] for i in rest]
        info[sub] = {"full_rows": ds.num_rows, "picked_rows": picked}
        nch = Counter(len(ds[i]["choices"]) for i in picked)
        print(f"  {sub:22s} {ds.num_rows:6d} rows -> sampled {len(picked)}   choices per question: {dict(sorted(nch.items()))}")
    return examples, pools, info


# ---------------------------------------------------------------------------
# PROMPT — CodeMMLU's own zero-shot templates, byte for byte (report 5, section 2).
# ---------------------------------------------------------------------------
# Verbatim CodeMMLU zero-shot / cot_zs templates, FSoft-AI4Code/CodeMMLU @ 2999a6a8 (src/codemmlu/prompts/*.py).
CODEMMLU_COMMIT = '2999a6a888734a9dc48cc84d8a77a8311e9ca245'
_T_GENERAL = ('The following are multiple choice questions (with answers) about software development.\n\nQuestion: {question}\n{choices}\n\nAnswer: ',
    "The following are multiple choice questions (with answers) about software devopment.\n \nQuestion: {question}\n{choices}\n\nAnswer: Let's think step by step. ")
_T_DEFECT = ('The following are multiple choice questions (with answers) about programming problem.\n\nQuestion: Given a code snippet below, which behavior most likely to occur when execute it?\n{question}\n\n{choices}\n\nAnswer: ',
    "The following are multiple choice questions (with answers) about programming problem.\n\nQuestion: Given a code snippet below, which behavior most likely to occur when execute it?\n{question}\n\n{choices}\n\nAnswer: Let's think step by step. ")
_T_CODECOMP = ('The following are multiple choice questions (with answers) about \nprogramming problem.\n\nQuestion: Which solution below is the most likely completion the following \ncode snippet to achieve the desired goal?\n{question}\n\n{choices}\n\nAnswer: ',
    "The following are multiple choice questions (with answers) about \nprogramming problem.\n\nQuestion: Which solution below is the most likely completion the following \ncode snippet to achieve the desired goal?\n```python\n{question}\n```\n{choices}\n\nAnswer: Let's think step by step. ")
_T_FIM = ('The following are multiple-choice questions (with answers) about a programming problem with incomplete solution.\n\nProblem statement: {problem_description}\n\nIncomplete Solution:\n{question}\n\nQuestion: The provided solution is missing a part, Which option below is the most likely to complete the solution and achieve the desired goal?\n\n{choices}\n\nAnswer: ',
    "The following are multiple-choice questions (with answers) about a programming problem with incomplete solution.\n\nProblem statement: {problem_description}\n\nIncomplete Solution:\n{question}\n\nQuestion: The provided solution is missing a part, Which option below is the most likely to\ncomplete the solution and achieve the desired goal?\n\n{choices}\n\nAnswer: Let's think step by step. ")
_T_CODEREPAIR = ('The following are multiple-choice questions (with answers) about debugging a programming problem.\n\nQuestion: The implementation below is producing incorrect results. \nWhich solution below correctly identifies the bug and repairs it to achieve the desired goal?\n{question}\n\n{choices}\n\nAnswer: ',
    "The following are multiple-choice questions (with answers) about debugging a programming problem.\n\nQuestion: The implementation below is producing incorrect results. \nWhich solution below correctly identifies the bug and repairs it to achieve the desired goal?\n{question}\n\n{choices}\n\nAnswer: Let's think step by step. ")

_TEMPLATE = {"software_principles": _T_GENERAL, "dbms_sql": _T_GENERAL, "others": _T_GENERAL,
             "programming_syntax": _T_GENERAL, "api_frameworks": _T_GENERAL,
             "execution_prediction": _T_DEFECT,          # repo name: defect_detection
             "code_completion": _T_CODECOMP, "fill_in_the_middle": _T_FIM, "code_repair": _T_CODEREPAIR}
_ANSWER_CUE = "\n\nAnswer: "

# FormatSpread-style frame formats (report 5, section 4.1). ORIGINAL_FMT reproduces CodeMMLU exactly.
ORIGINAL_FMT = {"desc_case": "as_is", "sep": ": ", "field": None, "wrap": "(x)"}
def _case(s, how):
    return {"as_is": s, "title": s.title(), "upper": s.upper(), "lower": s.lower()}[how]
def _wrap(lab, how):
    return {"(x)": f"({lab})", "x.": f"{lab}.", "x)": f"{lab})", "x )": f"{lab} )", "[x]": f"[{lab}]", "<x>": f"<{lab}>"}[how]

def _fmt_choices(labels, choices, wrap="(x)"):
    return "\n".join(f"{_wrap(lab, wrap)} {c}" for lab, c in zip(labels, choices))   # CodeMMLU task_utils._preprocess

def codemmlu_user(ex, question=None, choices=None, after_choices="", fmt=None):
    """CodeMMLU zero-shot (or cot_zs) prompt for ex's subset.
    question      : replaces the {question} field (transforms that rewrite / extend the question)
    choices       : list of choice texts in DISPLAY order (option rotation)
    after_choices : text inserted after the choices block, before the final "Answer: " cue
                    (Re2 re-read, Step-Back principles, RaR instruction)
    fmt           : FormatSpread frame format (format_jitter control); None = CodeMMLU original.
    The question is passed as a format ARGUMENT, so code containing { } is safe."""
    q = question if question is not None else ex["question"]
    q = q[:COMPACT_CFG["max_prompt_chars"]]
    ch = choices if choices is not None else ex["choices"]
    zs, cot = _TEMPLATE[ex["subset"]]
    tmpl = cot if ANSWER_STYLE == "codemmlu_cot" else zs
    f = fmt or ORIGINAL_FMT
    if fmt is not None:
        tmpl = tmpl.replace("Question: ", _case("Question", f["desc_case"]) + f["sep"], 1)
        if f.get("field") is not None:
            tmpl = tmpl.replace("}\n\n{choices}", "}" + f["field"] + "{choices}").replace("}\n{choices}", "}" + f["field"] + "{choices}")
    s = tmpl.format(question=q, choices=_fmt_choices(ex["labels"], ch, f["wrap"]),
                    problem_description=ex.get("problem_description", ""))
    if after_choices:
        i = s.rindex(_ANSWER_CUE)
        s = s[:i] + "\n" + after_choices + s[i:]
    return s

def build_user_and_gold(ex):
    return codemmlu_user(ex), ex["answer"]

# ---------------------------------------------------------------------------
# ANSWER EXTRACTION (report 5, section 3.4). For EVERY original and variant:
#   pred          PRIMARY. Kojima stage-2 trigger appended to the model's own output
#                 (built from token ids), then the letter is scored as a continuation:
#                 P(L) = P(" L") + P(" (L"), because CodeMMLU shows options as "(A)" and
#                 chat models usually continue "the answer is" with " (A)" (v4.1 fix:
#                 the smoke run put ~0.00001 of the mass on " A" alone). Always defined.
#   pred_codemmlu CodeMMLU parse_answer, verbatim, on stop-word-truncated text
#                 (benchmark-comparable audit; None = unanswered = wrong).
#   pred_parsed   our strict parser on the truncated text (diagnostic only).
#   probs_first   DIRECT-ANSWER probe: the same letter scoring right after the prompt with
#                 the assistant turn prefilled "The answer is" (no generation). PriDe, Cyclic
#                 Permutation and GKP use it (reports 1, 3). v4.1: the plain first token was a
#                 word, not a letter, for chat models (letter mass ~1e-9 in the smoke run).
# ---------------------------------------------------------------------------
_CM_STOP = ['\n\nQ:', '\n\nQuestion:', '\n\n###', '\n#', "\n<|/", "\n```"]
def cm_truncate(s):
    cut = [i for i in (s.find(t) for t in _CM_STOP) if i != -1]
    return s[:min(cut)] if cut else s

def cm_parse(s):
    """CodeMMLU task_utils.parse_answer, verbatim (including its noisy fallback)."""
    e = re.search(r"answer is (\(*[A-E][\).]*)", s, flags=re.IGNORECASE)
    if e: return e.group(1).replace("(", "").replace(")", "").replace(".", "").strip()
    e = re.search(r"(\(*[A-E][\).]*) is correct", s, flags=re.IGNORECASE)
    if e: return e.group(1).replace("(", "").replace(")", "").replace(".", "").strip()
    m = re.findall(r"(A|B|C|D|E)", s)
    return m[0] if m else None

def parse_choice(text, labels):
    """Diagnostic parser. Case-sensitive letter capture; FIRST cue match (CodeMMLU and Kojima take the first)."""
    L = "".join(labels)
    cues = [rf"(?i:final\s*answer)\s*[:\-]?\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:answer\s*is)\s*[:\-]?\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:answer)\s*[:\-]\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"\(?([{L}])\)?\s+(?i:is\s+correct)",
            rf"(?i:correct\s*(?:choice|option)\s*is)\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:option)\s*\(?([{L}])\)?(?![A-Za-z])",
            rf"\\boxed\{{\s*\(?([{L}])\)?\s*\}}",
            rf"\(([{L}])\)"]
    for pat in cues:
        m = re.search(pat, text)
        if m: return m.group(1)
    s = text.strip().lstrip("*")
    m = re.match(rf"^\(?([{L}])\)?(?:[\.\):\*]|\s*$|\s+(?![a-z]))", s)
    if m: return m.group(1)
    m = re.search(rf"(?<![A-Za-z])([{L}])(?:[\.\):]|\s*$)", text)
    return m.group(1) if m else None

def _trigger(labels):                                   # Kojima et al. main.py, letter range per item
    return f" \nTherefore, among A through {labels[-1]}, the answer is"
DIRECT_PREFILL = "The answer is"                        # direct-answer probe (assistant prefill)

import copy
def _cont_ids(tok, labels):
    """Continuation token ids per label: " L" and " (L" (tokenizer-agnostic), cached per tokenizer."""
    key = (tok.name_or_path, "cont", tuple(labels))
    if key not in _LETTER_IDS:
        _LETTER_IDS[key] = {L: [tok.encode(" " + L, add_special_tokens=False),
                                tok.encode(" (" + L, add_special_tokens=False)] for L in labels}
    return _LETTER_IDS[key]
_LETTER_IDS = {}

@torch.inference_mode()
def letter_scores(tok, model, ctx_ids, labels):
    """P(L | ctx) = P(" L") + P(" (L"), each continuation scored token by token on a copy of the
    context's KV cache. Returns (probs renormalised over labels, letter_mass = unnormalised sum)."""
    dev = model.device
    out = model(input_ids=torch.tensor([list(ctx_ids)], device=dev), use_cache=True)
    first = torch.log_softmax(out.logits[0, -1].float(), -1); past = out.past_key_values
    conts = _cont_ids(tok, labels); memo = {}
    def lp(ids):                                         # continuations sharing a prefix (" (") share one pass
        if len(ids) == 1: return float(first[ids[0]])
        pre = tuple(ids[:-1])
        if pre not in memo:
            pk = copy.deepcopy(past)
            o = model(input_ids=torch.tensor([list(pre)], device=dev), past_key_values=pk, use_cache=True)
            memo[pre] = torch.log_softmax(o.logits[0].float(), -1); del pk, o
        l = memo[pre]
        return float(first[ids[0]]) + sum(float(l[j, ids[j + 1]]) for j in range(len(ids) - 1))
    raw = np.array([sum(math.exp(lp(c)) for c in conts[L]) for L in labels])
    mass = float(raw.sum())
    probs = raw / mass if mass > 0 else np.full(len(labels), 1 / len(labels))
    del past, out
    return {L: float(p) for L, p in zip(labels, probs)}, mass

def stage2_letter(tok, model, prompt_ids, gen_ids, labels):
    trig = tok(_trigger(labels), add_special_tokens=False).input_ids
    return letter_scores(tok, model, list(prompt_ids) + list(gen_ids) + trig, labels)

def direct_letter(tok, model, prompt_ids, labels):
    return letter_scores(tok, model, list(prompt_ids) + tok(DIRECT_PREFILL, add_special_tokens=False).input_ids, labels)

def predict(tok, model, r, labels):
    """r = extract_compact output. Returns a dict of every answer field (displayed letters)."""
    probs, mass = stage2_letter(tok, model, r["prompt_ids"], r["gen_ids"], labels)
    pf, pf_mass = direct_letter(tok, model, r["prompt_ids"], labels)
    trunc = cm_truncate(r["generated_text"])
    pc = cm_parse(trunc); pc = pc.upper() if pc else None
    pred = max(probs, key=probs.get)
    return {"pred": pred, "probs": probs, "conf": probs[pred], "letter_mass": mass,
            "probs_first": pf, "first_letter_mass": pf_mass,
            "pred_codemmlu": pc if pc in labels else None, "pred_parsed": parse_choice(trunc, labels)}

def is_correct(pred, gold):
    return pred is not None and gold is not None and pred == gold

def earliest_correct_step(gen_ids, tok, gold, labels, stride=1):
    first, flags, last = -1, [], False
    for gi in range(len(gen_ids)):
        if stride > 1 and gi % stride and gi != len(gen_ids) - 1:
            flags.append(last); continue
        last = is_correct(parse_choice(tok.decode(gen_ids[:gi + 1], skip_special_tokens=True), labels), gold)
        flags.append(last)
        if last and first == -1: first = gi
    return first, np.asarray(flags, dtype=bool)

print("CodeMMLU loader, verbatim templates, and v4 answer extraction loaded.")
