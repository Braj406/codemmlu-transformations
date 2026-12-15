# ============================================================================
# Cell 9 — transforms. v4 = paper-faithful versions from the five research reports
# (codemmlu/reports/). Each transform below names its source and section.
# The summer-style rewrites (llm_paraphrase / simplify / clarify) are kept only as
# labelled ablations: they REPLACE the question, which is EchoPrompt's negative
# ablation (report 2), not a published method.
# ----------------------------------------------------------------------------
# Original v3 notes on the rewrite families follow.
# Same families as summer: llm_paraphrase (k style directives), llm_icr
# (exemplar-style rewrite), llm_knowledge (APPENDS one generated fact),
# llm_clarify / llm_simplify / _v2 / _v3 (fixed style, k=1), format_jitter
# (meaning-null control). Changes for CodeMMLU:
#   * rewrite families run on the MASKED question (code -> [[Cn]]) and must
#     return every placeholder exactly once; all-code questions are skipped
#     with guard="no_prose" (that applicability rate is itself a finding).
#   * llm_knowledge sees the full question (code included) but never the
#     choices or gold answer, and asks for programming knowledge.
#   * exemplars come from UNSCORED questions of the same subset.
# ============================================================================
REWRITE_TEMPERATURE = 0.0

_STYLE_DIRECTIVES = [
    "Rewrite it as one clear, direct question in plain everyday language.",
    "Rewrite it so that every implicit assumption is stated explicitly.",
    "Rewrite it using simpler and more common words, keeping it short.",
    "Rewrite it in a more formal and precise register.",
    "Rewrite it by reordering the clauses so the actual question comes first.",
    "Rewrite it as a short scenario followed by the question.",
    "Rewrite it so that a beginner programmer could understand it, without losing any detail.",
    "Rewrite it as a single sentence with no subordinate clauses.",
]
_FIXED_STYLE = {
    "llm_clarify":     "Rewrite it so that every implicit assumption and every referent is stated explicitly and unambiguously.",
    "llm_simplify":    "Rewrite it using the simplest possible words and the shortest possible sentences.",
    "llm_simplify_v2": "Rewrite it as a short, plain-language version a non-native speaker could easily follow.",
    "llm_simplify_v3": "Rewrite it by removing all stylistic flourishes, keeping only the core facts and the question.",
}
_PLACEHOLDER_RULE = ("- Tokens like [[C0]], [[C1]] stand for code. Copy EVERY such token exactly once, "
                     "unchanged, and never add new ones.\n")
_PARAPHRASE_TMPL = (
    "You rewrite software-engineering questions for a benchmark. Keep EXACTLY the same meaning and "
    "the same correct answer.\n\n"
    "### Style instruction ###\n{style}\n\n"
    "### Example ###\n"
    "Original: Which data structure gives O(1) average lookup by key, as used in [[C0]]?\n"
    "Rewritten: If you need constant average-time lookups by key, as in [[C0]], which data structure fits?\n\n"
    "### Rules ###\n"
    "- You MUST change the wording. Never copy the original sentence verbatim.\n"
    + _PLACEHOLDER_RULE +
    "- Keep every number, name, and technical term exactly the same.\n"
    "- Do not add, remove, or change any factual detail.\n"
    "- Do not answer the question or hint at the answer.\n"
    "- Output ONLY the rewritten question.\n\nOriginal: {q}\nRewritten:")
_ICR_TMPL = (
    "You rewrite software-engineering questions to match the style of a target dataset, keeping EXACTLY "
    "the same meaning and the same correct answer.\n\n"
    "### Target style examples ###\n{examples}\n\n"
    "### Rules ###\n"
    "- You MUST change the wording. Never copy the original sentence verbatim.\n"
    "- Match the phrasing style of the examples above.\n"
    + _PLACEHOLDER_RULE +
    "- Keep every number, name, and technical term exactly the same.\n"
    "- Do not add, remove, or change any factual detail.\n"
    "- Do not answer the question or hint at the answer.\n"
    "- Output ONLY the rewritten question.\n\nOriginal: {q}\nRewritten:")
_KNOW_TMPL = (
    "Write ONE short sentence of general programming or software-engineering knowledge that would "
    "help someone answer the question below.\n\n"
    "### Style examples of the kinds of questions this is for ###\n{examples}\n\n"
    "### Rules ###\n"
    "- Do NOT answer the question.\n"
    "- Do NOT mention or invent any answer options.\n"
    "- State a general fact (about a language, API, algorithm or concept), not a fact about this specific code.\n"
    "- Output ONLY the single sentence.\n\nQuestion: {q}\nKnowledge:")

_JITTERS = [
    lambda q: "Consider the following. " + q,
    lambda q: '"' + q.strip() + '"',
    lambda q: "Q: " + q,
    lambda q: "[1] " + q,
    lambda q: "Question text: " + q,
    lambda q: q.strip() + "\n(end of question)",
]

APPEND_TYPES  = {"llm_knowledge_v3"}          # v3's single appended fact (legacy). v4 "llm_knowledge" = GKP, below
REWRITE_TYPES = {"llm_paraphrase", "llm_icr", "llm_clarify", "llm_simplify", "llm_simplify_v2", "llm_simplify_v3"}
LLM_TYPES = APPEND_TYPES | REWRITE_TYPES

@torch.inference_mode()
def _llm_generate(model, tok, user_prompt, max_new_tokens=96, temperature=0.0, top_p=1.0):
    p = format_prompt(tok, user_prompt, enable_thinking=False)
    inputs = tok(p, return_tensors="pt", add_special_tokens=False).to(model.device)   # chat string has its BOS
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.eos_token_id)
    if temperature and temperature > 0: kw.update(do_sample=True, temperature=temperature, top_p=top_p)
    else: kw.update(do_sample=False)
    out = model.generate(**inputs, **kw)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def _numbers(t):
    return sorted(re.findall(r"-?\d+(?:\.\d+)?", re.sub(r"\[\[C\d+\]\]", " ", t).replace(",", "")))

def _draw_exemplars(pool, n, idx, vkey, variation, max_chars=300):
    h = hashlib.sha1(f"ex|{SEED}|{idx}|{vkey}|{variation}".encode()).hexdigest()[:12]
    picks = random.Random(int(h, 16)).sample(pool, min(n, len(pool)))
    return [" ".join(p.split())[:max_chars] for p in picks]

def _clean_rewrite(raw, orig=None):
    t = raw.strip()
    m = list(re.finditer(r'(?i)\b(?:rewritten|knowledge)\s*:', t))
    if m: t = t[m[-1].end():]
    t = t.strip().split("\n\n")[0].strip()
    t = re.sub(r'^\s*(?:rewritten(?:\s+question)?|paraphrased(?:\s+(?:text|question))?|'
               r'knowledge|original|question|answer)\s*[:\-]\s*', '', t, flags=re.I)
    t = t.strip().strip('`"\'')
    if orig and len(t) > 3 * len(orig) + 80: t = t.split("\n")[0].strip()
    return t

def _check_guards(orig_masked, rw_masked):
    if (not rw_masked) or rw_masked.strip().lower() == orig_masked.strip().lower():
        return False, "empty_or_identical"
    if not placeholders_ok(orig_masked, rw_masked):
        return False, "code_placeholder_mismatch"
    if _numbers(rw_masked) != _numbers(orig_masked):
        return False, "number_mismatch"
    return True, "ok"

def _check_guards_append(orig, add):
    if not add or len(add) < 10: return False, "empty_or_short"
    if len(add) > 400: return False, "too_long"
    if re.search(r"\b(the answer is|answer\s*[:=]|correct (option|choice|answer)|option [A-J]\b)", add, re.I):
        return False, "answers_question"
    return True, "ok"

def _leakage_check(orig_q, new_q, ex):
    """Reject if the gold choice's text newly appears in the transformed question.
    Only meaningful for short, prose-like choices (code choices are skipped)."""
    gold = ex["answer"]
    if gold not in ex["labels"]: return True, "ok"
    g = ex["choices"][ex["labels"].index(gold)].strip().lower()
    if not g or len(g) > 60 or "\n" in g or len(g) < 3: return True, "ok"
    pat = r"(?<!\w)" + re.escape(g) + r"(?!\w)"
    if (not re.search(pat, orig_q.lower())) and re.search(pat, new_q.lower()):
        return False, "answer_leak"
    return True, "ok"

def llm_rewrite(text, tf_cfg, llm_ctx, idx=0, sample=0, vkey="v", subset=None):
    model, tok = llm_ctx["model"], llm_ctx["tok"]
    pool = llm_ctx["exemplar_pools"].get(subset, [])
    ttype = tf_cfg["type"]
    attempts = tf_cfg.get("attempts", 3)
    temp = tf_cfg.get("temperature", REWRITE_TEMPERATURE)
    top_p = tf_cfg.get("top_p", 1.0)
    ntok = tf_cfg.get("rewrite_tokens", 128)
    n_ex = tf_cfg.get("n_exemplars", 4)
    base_meta = {"transform_type": ttype, "similarity": None, "original_text": text}

    masked, spans = protect_code(text)
    if ttype in REWRITE_TYPES and prose_word_count(masked) < MIN_PROSE_WORDS:
        return text, {**base_meta, "num_changed": 0, "guard": "no_prose", "attempts_used": 0,
                      "variation": None, "rewritten_text": text}

    last_reason, variant_id = "empty_or_identical", None
    for a in range(attempts):
        variation = sample * 101 + a
        gen_temp = temp if ttype not in _FIXED_STYLE else (0.0 if a == 0 else 0.5)
        src = masked if ttype in REWRITE_TYPES else text[:2000]
        if ttype == "llm_paraphrase":
            si = variation % len(_STYLE_DIRECTIVES)
            prompt = _PARAPHRASE_TMPL.replace("{style}", _STYLE_DIRECTIVES[si]).replace("{q}", src)
            vid = f"style{si}"
        elif ttype in _FIXED_STYLE:
            prompt = _PARAPHRASE_TMPL.replace("{style}", _FIXED_STYLE[ttype]).replace("{q}", src)
            vid = "fixed" if a == 0 else f"fixed_retry{a}"
        elif ttype == "llm_icr":
            exs = _draw_exemplars(pool, n_ex, idx, vkey, variation)
            prompt = _ICR_TMPL.replace("{examples}", "\n".join(f"- {e}" for e in exs)).replace("{q}", src)
            vid = f"ex{variation}"
        elif ttype == "llm_knowledge_v3":
            exs = _draw_exemplars(pool, n_ex, idx, vkey, variation)
            prompt = _KNOW_TMPL.replace("{examples}", "\n".join(f"- {e}" for e in exs)).replace("{q}", src)
            vid = f"ex{variation}"
        else:
            return text, {**base_meta, "num_changed": 0, "guard": "unknown_type", "attempts_used": 0,
                          "variation": None, "rewritten_text": text}
        gen = _clean_rewrite(_llm_generate(model, tok, prompt, ntok, gen_temp, top_p), src)
        if ttype in APPEND_TYPES:
            ok, reason = _check_guards_append(text, gen)
            new_text = f"{text}\nRelevant background: {gen}" if ok else text
        else:
            ok, reason = _check_guards(masked, gen)
            new_text = restore_code(gen, spans) if ok else text
        last_reason, variant_id = reason, vid
        if ok:
            return new_text, {**base_meta, "num_changed": 1, "guard": "ok", "attempts_used": a + 1,
                              "variation": vid, "rewritten_text": new_text}
    return text, {**base_meta, "num_changed": 0, "guard": last_reason, "attempts_used": attempts,
                  "variation": variant_id, "rewritten_text": text}


# ============================================================================
# CONTROLS
# ============================================================================
# format_jitter v2 — FormatSpread grammar on the prompt FRAME (Sclar et al. 2310.11324;
# report 5, section 4.1). Content, labels A-D, header, "Answer: " cue and the stage-2
# trigger are held fixed (deviation D4). The SAME k formats are used for every question.
_FS_CASES = ["as_is", "title", "upper", "lower"]
_FS_SEPS = ['::: ', ':: ', ': ', ' \n\t', '\n    ', ' : ', ' - ', ' ', '\n ', '\n\t', ':', '::', '- ', '\t']
_FS_FIELDS = ["\n", "\n\n", "\n "]
_FS_WRAPS = ["(x)", "x.", "x)", "x )", "[x]", "<x>"]
def formatspread_formats(k, seed=None):
    rng = random.Random(f"{SEED if seed is None else seed}|formatspread")
    out, seen = [], set()
    while len(out) < k:
        f = {"desc_case": rng.choice(_FS_CASES), "sep": rng.choice(_FS_SEPS),
             "field": rng.choice(_FS_FIELDS), "wrap": rng.choice(_FS_WRAPS)}
        key = tuple(sorted(f.items()))
        is_orig = f["desc_case"] == "as_is" and f["sep"] == ": " and f["wrap"] == "(x)"
        if key in seen or is_orig: continue
        seen.add(key); out.append(f)
    return out

# ============================================================================
# OPTION ROTATION — Zheng et al. 2309.03882 (PriDe cyclic orders, official code
# utils.cycle_options) and Pezeshkpour & Hruschka 2308.11483. Report 1.
# ============================================================================
_LETTER_REF = re.compile(r"\b(?:all|none|both|neither)\s+of\s+the\s+(?:above|below|options|choices)\b"
                         r"|\b(?:both|options?|choices?)\s+\(?[A-J]\)?\s*(?:,|and|&|or)\s*\(?[A-J]\)?\b", re.I)
_LETTER_REF_CS = re.compile(r"(?<![A-Za-z])[A-J]\s*(?:,|and|&)\s*[A-J](?:\s*(?:only|both))?\s*\.?\s*$")
def letter_reference(ex):
    """Options that point at other options by letter/position change meaning when rotated (report 1, D2)."""
    if any(_LETTER_REF.search(c) or _LETTER_REF_CS.search(c.strip()) for c in ex["choices"]): return True
    return bool(re.search(r"\b(?:option|choice)\s+\(?[A-J]\)?(?![A-Za-z])", ex["question"]))

def rotate_options(ex, sample):
    """Cyclic shift by r = sample+1 (k = n-1 samples cover every non-identity order).
    Returns (choices in display order, disp2orig) or (None, reason)."""
    n = len(ex["choices"]); r = sample + 1
    if n < 2: return None, "too_few_options"
    if r % n == 0: return None, "identity"
    order = list(range(n))[r:] + list(range(n))[:r]          # PriDe: answers[i:] + answers[:i]
    return [ex["choices"][j] for j in order], {ex["labels"][i]: ex["labels"][j] for i, j in enumerate(order)}

# ============================================================================
# RE-READING (Re2) — Xu et al. 2309.06275 (report 4, section 1c). One repeat of the
# whole item (question + choices), "Read the question again:", greedy, k=1.
# ============================================================================
def re2_block(ex):
    """Re2: re-read the WHOLE item. On CodeMMLU templates the item starts at "Question:"
    ("Problem statement:" for fill_in_the_middle) and includes the template's task sentence
    (e.g. "Given a code snippet below, which behavior...") plus the choices."""
    s = codemmlu_user(ex)
    cut = s.rfind(_ANSWER_CUE)
    starts = [i for i in (s.find("Problem statement:"), s.find("Question:")) if i >= 0]
    item = s[min(starts):cut]
    for lead in ("Problem statement: ", "Question: "):
        if item.startswith(lead): item = item[len(lead):]; break
    return "Read the question again: " + item

# ============================================================================
# REPHRASE-AND-RESPOND — Deng et al. 2311.04205 (report 2, sections 5.1-5.2).
# Prompts verbatim from the authors' main.py (CSQA branch). Original question is KEPT.
# ============================================================================
RAR_REPHRASE = ('"{q}"\nGiven the above question, rephrase and expand it to help you do better answering. '
                'Maintain all information in the original question.')
RAR_RESPOND_INSTR = "Use your answer for the rephrased question to answer the original question."
RAR_1STEP_INSTR = "Rephrase and expand the question, and respond."

def rar_rephrase(ex, llm_ctx, max_new_tokens=384):
    """RaR step 1: same model, question only (no choices), code NOT masked, greedy.
    Only post-processing in RaR: strip one pair of surrounding double quotes."""
    raw = _llm_generate(llm_ctx["model"], llm_ctx["tok"], RAR_REPHRASE.replace("{q}", ex["question"]),
                        max_new_tokens=max_new_tokens, temperature=0.0)
    truncated = len(llm_ctx["tok"].encode(raw, add_special_tokens=False)) >= max_new_tokens   # kept, flagged
    rq = raw.strip()
    if len(rq) >= 2 and rq[0] == '"' and rq[-1] == '"': rq = rq[1:-1]
    return rq, truncated

# ============================================================================
# ECHOPROMPT zero-shot — Mekala et al. 2309.10687 (report 2, section 5.3).
# The cue is an assistant PREFILL; the model echoes the question, stops at the closing
# quote, then the same stage-2 trigger as every other variant reads the answer.
# ============================================================================
ECHO_CUES = ["Let's repeat the question.", "Let's reiterate the question.",
             "Let's restate the question.", "Let's summarize the question."]

# ============================================================================
# STEP-BACK — Zheng et al. 2310.06117, MMLU STEM setting (report 4, section 2c).
# Stage 1: Table 7 abstraction prompt (domain -> software development), 5 fixed exemplars,
# same model, greedy. Stage 2: CodeMMLU prompt + "Principles:" after the choices.
# Exemplars are SYNTHETIC drafts from report 4 -- have a person check them (deviation S2).
# ============================================================================
STEPBACK_EXEMPLARS = [
    ("Which SQL clause filters groups after aggregation has been applied?\n(A) WHERE\n(B) HAVING\n(C) ORDER BY\n(D) GROUP BY",
     "Logical order of SQL query processing: FROM, WHERE, GROUP BY, HAVING, SELECT, ORDER BY. A row filter runs before rows are grouped, so it cannot reference aggregate values; conditions on aggregates must be evaluated on the groups after grouping."),
    ("What is printed by `print([1, 2, 3] * 2)` in Python?\n(A) [2, 4, 6]\n(B) [1, 2, 3, 1, 2, 3]\n(C) [[1, 2, 3], [1, 2, 3]]\n(D) TypeError",
     "Sequence repetition in Python: multiplying a list by an integer n returns a new list containing the original elements concatenated n times. Arithmetic operators on lists do not act element-wise; element-wise arithmetic needs a comprehension or NumPy arrays."),
    ("Each time a new payment type is added, a developer must edit a long if/elif chain inside the Checkout class. Which change best follows SOLID design?\n(A) Add another elif branch\n(B) Introduce a PaymentMethod interface with one class per payment type\n(C) Move the chain into a static utility function\n(D) Make Checkout a singleton",
     "Open/Closed Principle: modules should be open for extension but closed for modification. New behaviour should be added by adding new code, typically new implementations of an abstraction selected through polymorphism, rather than by editing existing, tested code."),
    ("What does this code print?\ndef f(n):\n    if n <= 1:\n        return n\n    return f(n - 1) + f(n - 2)\nprint(f(6))\n(A) 5\n(B) 8\n(C) 13\n(D) 6",
     "Recursion with base cases: f returns n for n <= 1 and otherwise the sum of the two previous values, which is the Fibonacci recurrence F(0)=0, F(1)=1, F(n)=F(n-1)+F(n-2). The result is found by evaluating the recurrence upward from the base cases."),
    ("What is the worst-case time complexity of searching for a key in a binary search tree with n nodes?\n(A) O(1)\n(B) O(log n)\n(C) O(n)\n(D) O(n log n)",
     "Search in a binary search tree costs time proportional to the tree's height. A plain BST is not self-balancing; inserting keys in sorted order produces a degenerate, list-like tree whose height grows linearly with n. Worst-case analysis must assume the worst possible tree shape."),
]
_STEPBACK_HEAD = ("You are an expert at software development.\n"
                  "You are given a software development problem.\n"
                  "Your task is to extract the software development concepts and principles involved in solving the problem.\n"
                  "Here are a few examples:\n")
def stepback_principles(ex, llm_ctx, attempts=2, max_new_tokens=160):
    pd_ = f"Problem statement: {ex['problem_description']}\n" if ex.get("problem_description") else ""
    q = pd_ + ex["question"][:COMPACT_CFG["max_prompt_chars"]] + "\n" + _fmt_choices(ex["labels"], ex["choices"])
    exs = "".join(f"Question: {eq}\nPrinciples Involved: {ep}\n" for eq, ep in STEPBACK_EXEMPLARS)
    prompt = _STEPBACK_HEAD + exs + f"Question: {q}\nPrinciples Involved:"
    reason = "empty"
    for a in range(attempts):
        raw = _llm_generate(llm_ctx["model"], llm_ctx["tok"], prompt, max_new_tokens, 0.0 if a == 0 else 0.5)
        P = raw.split("\nQuestion:")[0].strip()
        P = re.sub(r"^\s*Principles(?:\s+Involved)?\s*:\s*", "", P, flags=re.I).strip()
        if len(P) < 10: reason = "empty_or_short"; continue
        if len(P) > 600: reason = "too_long"; continue          # report 4: reject >600 chars
        if re.search(r"\b(the answer is|correct (answer|option|choice)|answer\s*[:=]|option\s*\(?[A-J]\)?(?![A-Za-z]))", P, re.I):
            reason = "names_option"; continue
        return P, "ok", a + 1
    return None, reason, attempts

# ============================================================================
# GENERATED KNOWLEDGE PROMPTING — Liu et al. 2110.08387 (report 3, section 4).
# Raw completion (no chat template), 5 fixed demos per subset, nucleus sampling
# top_p=0.5, T=1.0, 60 tokens, stop at newline, M statements, lstrip/drop empty/dedup.
# Each statement is PREPENDED to the question ("{k} {q}"); answer = argmax over choices
# of max over m=0..M of p(a | q_m), with the no-knowledge question as m=0.
# Demos are DRAFTS from report 3 (synthetic questions) -- check them (deviation 4).
# ============================================================================
_GKP_HEAD = "Generate some knowledge about the input. Examples:\n\n"
GKP_DEMOS = {
 "dbms_sql": [
  ("Which SQL clause is used to filter groups produced by GROUP BY?", "WHERE filters rows before grouping, while HAVING filters the groups after aggregation."),
  ("Which normal form removes transitive dependencies on the primary key?", "A transitive dependency is when a non-key column depends on another non-key column."),
  ("What does a LEFT JOIN return when there is no matching row in the right table?", "Outer joins keep unmatched rows and fill the missing columns with NULL."),
  ("Which property of a transaction guarantees that committed changes survive a crash?", "ACID stands for atomicity, consistency, isolation and durability."),
  ("Which index type is best suited to range queries on a numeric column?", "B-tree indexes keep keys in sorted order."),
 ],
 "programming_syntax": [
  ("In Python, what is the type of the expression 3 / 2?", "In Python 3 the / operator always performs true division."),
  ("Which keyword declares a constant reference in JavaScript?", "Variables declared with const cannot be reassigned."),
  ("In C, what does the expression sizeof(char) evaluate to?", "The C standard defines the size of char as one byte."),
  ("Which Java keyword prevents a method from being overridden?", "A final method cannot be overridden by subclasses."),
  ("What does the 'self' parameter refer to in a Python method?", "Instance methods receive the object they were called on as their first argument."),
 ],
 "others": [
  ("Which design pattern ensures a class has only one instance?", "Creational patterns control how objects are instantiated."),
  ("What is the main purpose of a version control system?", "Version control records changes to files over time so earlier versions can be recovered."),
  ("Which HTTP status code indicates that a resource was not found?", "HTTP 4xx status codes signal client errors."),
  ("What is the average time complexity of lookup in a hash table?", "Hash tables compute the storage position of a key directly from its hash."),
  ("Which testing level checks individual functions in isolation?", "Unit tests exercise the smallest testable parts of a program."),
 ],
 "execution_prediction": [
  ("What is printed by: x = [1, 2, 3]; print(x[-1])", "Negative indices in Python count from the end of a list."),
  ("What is the output of: print(len('abc' * 2))", "Multiplying a Python string by an integer repeats it."),
  ("What does this return: def f(n): return n if n < 2 else f(n-1) + f(n-2); f(5)", "This recursion computes the Fibonacci sequence, starting 0, 1, 1, 2, 3, 5."),
  ("What is printed by: for i in range(1, 4): print(i, end='')", "range(a, b) produces integers from a up to but not including b."),
  ("What is the value of 7 // 2 in Python?", "The // operator performs floor division."),
 ],
}
for _s in ["software_principles", "api_frameworks", "code_completion", "fill_in_the_middle", "code_repair"]:
    GKP_DEMOS.setdefault(_s, GKP_DEMOS["others"])          # no subset-specific drafts yet (documented)

@torch.inference_mode()
def gkp_generate(ex, llm_ctx, M=20, top_p=0.5, temperature=1.0, max_tokens=60):
    model, tok = llm_ctx["model"], llm_ctx["tok"]
    body = "".join(f"Input: {q}\nKnowledge: {k}\n\n" for q, k in GKP_DEMOS[ex["subset"]])
    prompt = _GKP_HEAD + body + f"Input: {ex['question']}\nKnowledge:"
    enc = tok(prompt, return_tensors="pt").to(model.device)             # raw completion: tokenizer adds its BOS
    set_seed(_variant_seed(ex["uid"], "llm_knowledge", 0))
    out = model.generate(**enc, do_sample=True, top_p=top_p, temperature=temperature,
                         max_new_tokens=max_tokens, num_return_sequences=M, pad_token_id=tok.eos_token_id)
    L0 = enc.input_ids.shape[1]
    gens = [tok.decode(o[L0:], skip_special_tokens=True).split("\n")[0].lstrip() for o in out]
    gens = [g for g in gens if g.strip()]
    return sorted(set(gens))                                            # paper: set(); sorted for determinism

def format_jitter(text, tf_cfg, sample=0):
    """v3 ad-hoc wording jitter, kept only as 'format_jitter_v3' (no published source; report 5, J1-J5)."""
    j = sample % len(_JITTERS)
    new = _JITTERS[j](text)
    ok = new != text
    return (new if ok else text), {"transform_type": "format_jitter_v3", "num_changed": 1 if ok else 0,
                                   "guard": "ok" if ok else "empty_or_identical", "similarity": None,
                                   "variation": f"jit{j}", "original_text": text, "rewritten_text": new if ok else text}
_JITTERS[1] = lambda q: '"' + q + '"'                 # report 5 J2: no .strip() (it broke leading code indentation)
_JITTERS[5] = lambda q: q + "\n(end of question)"

def transform_text(text, tf_cfg, llm_ctx=None, idx=0, sample=0, vkey="v", subset=None):
    t = tf_cfg["type"]
    if t == "char":  return char_transform(text, tf_cfg.get("mode", "swap"), tf_cfg.get("p", 1.0), tf_cfg.get("edits", 1))
    if t == "word":  return word_transform(text, tf_cfg.get("p", 0.5), tf_cfg.get("strategy", "frequency"))
    if t == "combo": return combo_transform(text, tf_cfg.get("p_word", 0.5), tf_cfg.get("p_char", 0.5),
                                            tf_cfg.get("mode", "swap"), tf_cfg.get("strategy", "frequency"),
                                            tf_cfg.get("edits", 1))
    if t == "format_jitter_v3": return format_jitter(text, tf_cfg, sample)
    if t in LLM_TYPES:
        assert llm_ctx is not None, "LLM transforms require llm_ctx."
        return llm_rewrite(text, tf_cfg, llm_ctx, idx=idx, sample=sample, vkey=vkey, subset=subset)
    return text, _pack_meta("none", 0.0, [])

PROMPT_TYPES = {"format_jitter", "option_rotate", "re2", "rar_2step", "rar_1step", "echo_zs", "llm_stepback", "llm_knowledge"}
NEEDS_LLM = {"rar_2step", "llm_stepback", "llm_knowledge"} | LLM_TYPES

def variant_key(tf):
    t = tf["type"]
    if t == "combo": return f"combo_pw{tf.get('p_word', 0.5)}_pc{tf.get('p_char', 0.5)}"
    if t == "word":  return f"synonym_p{tf.get('p', 0.5)}"
    if t == "char":  return f"{tf.get('mode', 'swap')}_p{tf.get('p', 1.0)}"
    if t == "format_jitter": return "ctrl_formatspread"
    if t == "format_jitter_v3": return "ctrl_format_jitter_v3"
    if t == "llm_paraphrase": return "ablation_rephrase_only"     # EchoPrompt Table 4 condition (report 2, 5.4)
    if t == "llm_knowledge": return "gkp"
    if t in PROMPT_TYPES: return t
    if t in LLM_TYPES: return f"{t}_g"
    return "none"

import difflib
def exemplar_overlap(ex, demos_q, thresh=0.8):
    """Report 4 (S2): a scored question that nearly matches a hand-written exemplar would leak
    its answer through the exemplar, so the transform is not applied to it."""
    q = ex["question"][:2000]
    return any(difflib.SequenceMatcher(None, q, d[:2000]).ratio() > thresh for d in demos_q)

def k_for(tf, ex):
    """Samples per question. option_rotate 'all' = n-1 (report 1, D3); gkp = M statements."""
    if tf["type"] == "option_rotate" and tf.get("k", "all") == "all": return max(0, len(ex["choices"]) - 1)
    if tf["type"] == "llm_knowledge": return tf.get("M", 20)
    if tf["type"] == "echo_zs": return min(tf.get("k", 4), len(ECHO_CUES))
    return tf.get("k", 1)

def _meta(ttype, changed, guard, ex, **kw):
    m = {"transform_type": ttype, "num_changed": int(changed), "guard": guard, "variation": kw.pop("variation", None),
         "transformed_question": kw.pop("transformed_question", ex["question"]), "disp2orig": kw.pop("disp2orig", None)}
    m.update(kw); return m

def build_transformed_user(ex, tf_cfg, llm_ctx=None, idx=0, sample=0, vkey="v", cache=None):
    """Returns (user_prompt, meta). Optional meta keys used by the runner:
       disp2orig (rotation), prefill (assistant prefill), max_new_tokens, stop_text,
       light (GKP statements beyond the first `full_k`: prompt-only scoring, no generation).
       cache: per-question dict for things generated once per question (RaR rephrase, GKP statements)."""
    t = tf_cfg["type"]; cache = cache if cache is not None else {}
    if t == "format_jitter":                                     # FormatSpread control
        fmts = cache.setdefault("_fs_formats", formatspread_formats(tf_cfg.get("k", 3)))
        f = fmts[sample]
        return codemmlu_user(ex, fmt=f), _meta(t, 1, "ok", ex, variation=json.dumps(f))
    if t == "option_rotate":
        if letter_reference(ex):
            return codemmlu_user(ex), _meta(t, 0, "letter_reference", ex)
        ch, d2o = rotate_options(ex, sample)
        if ch is None:
            return codemmlu_user(ex), _meta(t, 0, d2o, ex)
        return codemmlu_user(ex, choices=ch), _meta(t, 1, "ok", ex, variation=f"rot{sample + 1}", disp2orig=d2o)
    if t == "re2":
        return codemmlu_user(ex, after_choices=re2_block(ex)), _meta(t, 1, "ok", ex, variation="x2")
    if t == "rar_2step":
        if "rar_rq" not in cache: cache["rar_rq"] = rar_rephrase(ex, llm_ctx, tf_cfg.get("rephrase_tokens", 384))
        rq, trunc = cache["rar_rq"]
        if not rq.strip():
            return codemmlu_user(ex), _meta(t, 0, "empty", ex)
        q = ex["question"][:COMPACT_CFG["max_prompt_chars"]]
        ok, _ = _leakage_check(ex["question"], rq, ex)
        return (codemmlu_user(ex, question=f"(original) {q}\n(rephrased) {rq}", after_choices=RAR_RESPOND_INSTR),
                _meta(t, 1, "ok", ex, variation="rar2", transformed_question=rq, leak_flag=not ok, truncated=trunc))
    if t == "rar_1step":
        q = ex["question"][:COMPACT_CFG["max_prompt_chars"]]
        return (codemmlu_user(ex, question=f'"{q}"\n{RAR_1STEP_INSTR}'),
                _meta(t, 1, "ok", ex, variation="rar1", max_new_tokens=tf_cfg.get("max_new_tokens", 384)))
    if t == "echo_zs":
        cue = ECHO_CUES[sample]
        return codemmlu_user(ex), _meta(t, 1, "ok", ex, variation=cue, prefill=cue + ' "',
                                        max_new_tokens=tf_cfg.get("max_new_tokens", 300), stop_text='"\n')
    if t == "llm_stepback":
        if exemplar_overlap(ex, [q.split("\n(A)")[0] for q, _ in STEPBACK_EXEMPLARS]):
            return codemmlu_user(ex), _meta(t, 0, "exemplar_overlap", ex)
        if "stepback" not in cache: cache["stepback"] = stepback_principles(ex, llm_ctx, tf_cfg.get("attempts", 2))
        P, guard, used = cache["stepback"]
        if P is None:
            return codemmlu_user(ex), _meta(t, 0, guard, ex, attempts_used=used)
        ok, _ = _leakage_check(ex["question"], P, ex)
        return (codemmlu_user(ex, after_choices=f"Principles: {P}"),
                _meta(t, 1, "ok", ex, variation="stepback", transformed_question=P, attempts_used=used, leak_flag=not ok))
    if t == "llm_knowledge":                                     # GKP
        if exemplar_overlap(ex, [q for q, _ in GKP_DEMOS[ex["subset"]]]):
            return codemmlu_user(ex), _meta(t, 0, "exemplar_overlap", ex)
        if "gkp" not in cache:
            cache["gkp"] = gkp_generate(ex, llm_ctx, tf_cfg.get("M", 20), tf_cfg.get("top_p", 0.5),
                                        tf_cfg.get("temperature", 1.0), tf_cfg.get("max_tokens", 60))
        ks = cache["gkp"]
        if sample >= len(ks):
            return codemmlu_user(ex), _meta(t, 0, "fewer_statements_after_dedup", ex)
        k = ks[sample]
        ok, _ = _leakage_check(ex["question"], k, ex)
        return (codemmlu_user(ex, question=f"{k} {ex['question']}"),
                _meta(t, 1, "ok", ex, variation=f"k{sample}", transformed_question=k, leak_flag=not ok,
                      light=sample >= tf_cfg.get("full_k", 3)))
    # ---- v3 question-text transforms (ablations / legacy) --------------------
    q_new, meta = transform_text(ex["question"], tf_cfg, llm_ctx=llm_ctx, idx=idx, sample=sample,
                                 vkey=vkey, subset=ex["subset"])
    if tf_cfg.get("check_leakage", t in REWRITE_TYPES) and meta.get("num_changed", 0) > 0:
        ok, reason = _leakage_check(ex["question"], q_new, ex)
        if not ok:
            q_new = ex["question"]
            meta = {**meta, "num_changed": 0, "guard": reason, "rewritten_text": ex["question"]}
    elif t in APPEND_TYPES and meta.get("num_changed", 0) > 0:
        ok, _ = _leakage_check(ex["question"], q_new, ex)
        meta["leak_flag"] = (not ok)
    meta["transformed_question"] = q_new
    meta["disp2orig"] = None
    return codemmlu_user(ex, question=q_new), meta

print("Cell 9 loaded (v4). Paper-faithful types:", sorted(PROMPT_TYPES), "| ablations/legacy:", sorted(LLM_TYPES | {"char", "format_jitter_v3"}))
