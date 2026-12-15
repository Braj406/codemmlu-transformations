# ============================================================================
# Cell 9 — deterministic LLM rewrites (summer design, adapted for code).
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

APPEND_TYPES  = {"llm_knowledge"}
REWRITE_TYPES = {"llm_paraphrase", "llm_icr", "llm_clarify", "llm_simplify", "llm_simplify_v2", "llm_simplify_v3"}
LLM_TYPES = APPEND_TYPES | REWRITE_TYPES

@torch.inference_mode()
def _llm_generate(model, tok, user_prompt, max_new_tokens=96, temperature=0.0, top_p=1.0):
    p = format_prompt(tok, user_prompt, enable_thinking=False)
    inputs = tok(p, return_tensors="pt").to(model.device)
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
        elif ttype == "llm_knowledge":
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

def format_jitter(text, tf_cfg, sample=0):
    """Meaning-null surface perturbation. THIS IS THE CONTROL."""
    j = sample % len(_JITTERS)
    new = _JITTERS[j](text)
    ok = new.strip().lower() != text.strip().lower()
    return (new if ok else text), {"transform_type": "format_jitter", "num_changed": 1 if ok else 0,
                                   "guard": "ok" if ok else "empty_or_identical", "similarity": None,
                                   "variation": f"jit{j}", "original_text": text,
                                   "rewritten_text": new if ok else text}

def transform_text(text, tf_cfg, llm_ctx=None, idx=0, sample=0, vkey="v", subset=None):
    t = tf_cfg["type"]
    if t == "char":  return char_transform(text, tf_cfg.get("mode", "swap"), tf_cfg.get("p", 1.0), tf_cfg.get("edits", 1))
    if t == "word":  return word_transform(text, tf_cfg.get("p", 0.5), tf_cfg.get("strategy", "frequency"))
    if t == "combo": return combo_transform(text, tf_cfg.get("p_word", 0.5), tf_cfg.get("p_char", 0.5),
                                            tf_cfg.get("mode", "swap"), tf_cfg.get("strategy", "frequency"),
                                            tf_cfg.get("edits", 1))
    if t == "format_jitter": return format_jitter(text, tf_cfg, sample)
    if t in LLM_TYPES:
        assert llm_ctx is not None, "LLM transforms require llm_ctx."
        return llm_rewrite(text, tf_cfg, llm_ctx, idx=idx, sample=sample, vkey=vkey, subset=subset)
    return text, _pack_meta("none", 0.0, [])

def rotate_options(ex, sample):
    """Cyclic rotation of the answer options by (sample+1) positions. Returns the rotated
    example and disp2orig: displayed letter -> original letter. The question is untouched."""
    n = len(ex["choices"]); r = (sample + 1) % n
    if n < 2 or r == 0: return None, None
    order = list(range(n))[r:] + list(range(n))[:r]          # displayed position i shows original option order[i]
    ex2 = dict(ex); ex2["choices"] = [ex["choices"][j] for j in order]
    disp2orig = {ex["labels"][i]: ex["labels"][j] for i, j in enumerate(order)}
    return ex2, disp2orig

def variant_key(tf):
    t = tf["type"]
    if t == "combo": return f"combo_pw{tf.get('p_word', 0.5)}_pc{tf.get('p_char', 0.5)}"
    if t == "word":  return f"synonym_p{tf.get('p', 0.5)}"
    if t == "char":  return f"{tf.get('mode', 'swap')}_p{tf.get('p', 1.0)}"
    if t == "format_jitter": return "ctrl_format_jitter"
    if t == "option_rotate": return "option_rotate"
    if t in LLM_TYPES: return f"{t}_g"
    return "none"

def build_transformed_user(ex, tf_cfg, llm_ctx=None, idx=0, sample=0, vkey="v"):
    """Returns (user_prompt, meta). meta["disp2orig"] maps the letters shown in this prompt
    back to the original letters (identity unless the options were rotated)."""
    if tf_cfg["type"] == "option_rotate":
        ex2, d2o = rotate_options(ex, sample)
        if ex2 is None:
            return codemmlu_user(ex), {"transform_type": "option_rotate", "num_changed": 0, "guard": "too_few_options",
                                       "variation": None, "transformed_question": ex["question"], "disp2orig": None}
        return codemmlu_user(ex2), {"transform_type": "option_rotate", "num_changed": 1, "guard": "ok",
                                    "variation": f"rot{(sample + 1) % len(ex['choices'])}",
                                    "transformed_question": ex["question"], "disp2orig": d2o}
    q_new, meta = transform_text(ex["question"], tf_cfg, llm_ctx=llm_ctx, idx=idx, sample=sample,
                                 vkey=vkey, subset=ex["subset"])
    ttype = tf_cfg["type"]
    if tf_cfg.get("check_leakage", ttype in REWRITE_TYPES) and meta.get("num_changed", 0) > 0:
        ok, reason = _leakage_check(ex["question"], q_new, ex)
        if not ok:
            q_new = ex["question"]
            meta = {**meta, "num_changed": 0, "guard": reason, "rewritten_text": ex["question"]}
    elif ttype in APPEND_TYPES and meta.get("num_changed", 0) > 0:
        ok, _ = _leakage_check(ex["question"], q_new, ex)
        meta["leak_flag"] = (not ok)          # audited, not rejected (same as summer)
    meta["transformed_question"] = q_new
    meta["disp2orig"] = None
    return codemmlu_user(ex, q_new), meta

print("Cell 9 loaded: greedy, code-safe rewrites. Types:", sorted(LLM_TYPES | {"format_jitter", "char", "word", "combo", "option_rotate"}))
