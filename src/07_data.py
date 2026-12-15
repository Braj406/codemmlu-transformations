# ============================================================================
# NEW — CodeMMLU loader, prompt, and answer parsing.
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
        examples += [_norm_example(sub, ds[i]) for i in picked]
        pools[sub] = [ds[i]["question"] for i in rest]
        info[sub] = {"full_rows": ds.num_rows, "picked_rows": picked}
        print(f"  {sub:22s} {ds.num_rows:6d} rows -> sampled {len(picked)}")
    return examples, pools, info

def _fmt_choices(labels, choices):
    out = []
    for lab, txt in zip(labels, choices):
        out.append(f"{lab}.\n{txt}" if "\n" in txt.strip() else f"{lab}. {txt.strip()}")
    return "\n".join(out)

def codemmlu_user(ex, question=None):
    q = question if question is not None else ex["question"]
    q = q[:COMPACT_CFG["max_prompt_chars"]]
    head = "The following is a multiple choice question about software development.\n\n"
    if ex.get("problem_description"):
        head += f"Problem description:\n{ex['problem_description']}\n\n"
    tail = ("Respond with the single letter of the correct choice." if ANSWER_STYLE == "letter" else
            "Think briefly (at most three sentences), then finish with 'Answer: <letter>'.")
    return f"{head}Question:\n{q}\n\nChoices:\n{_fmt_choices(ex['labels'], ex['choices'])}\n\n{tail}"

def build_user_and_gold(ex):
    return codemmlu_user(ex), ex["answer"]

def parse_choice(text, labels):
    """Letter capture is CASE-SENSITIVE (only the cue words ignore case), so prose like
    "the answer is a list" or "option a" can never be read as choice A."""
    L = "".join(labels)
    cues = [rf"(?i:final\s*answer)\s*[:\-]?\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:answer\s*is)\s*[:\-]?\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:answer)\s*[:\-]\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:correct\s*(?:choice|option)\s*is)\s*\**\(?([{L}])\)?(?![A-Za-z])",
            rf"(?i:option)\s*\(?([{L}])\)?(?![A-Za-z])",
            rf"\(([{L}])\)"]
    for pat in cues:
        m = list(re.finditer(pat, text))
        if m: return m[-1].group(1)
    s = text.strip().lstrip("*")
    m = re.match(rf"^\(?([{L}])\)?(?:[\.\):\*]|\s*$|\s+(?![a-z]))", s)   # "B", "B.", "(B) ...", not "A list ..."
    if m: return m.group(1)
    m = list(re.finditer(rf"(?<![A-Za-z])([{L}])(?:[\.\):]|\s*$)", text))
    return m[-1].group(1) if m else None

_LETTER_IDS = {}
def _letter_token_ids(tok, lab):
    if lab not in _LETTER_IDS:
        ids = set()
        for variant in (lab, " " + lab):
            t = tok.encode(variant, add_special_tokens=False)
            if t: ids.add(t[0])
        _LETTER_IDS[lab] = sorted(ids)
    return _LETTER_IDS[lab]

@torch.inference_mode()
def letter_probs(tok, model, prompt_text, generated_text, labels):
    """Append "Final answer:" to the model's own output and read the next-token
    distribution over the choice letters (renormalised over the letters).
    Used for (a) the fallback when no letter is stated, (b) confidence."""
    enc = tok(prompt_text + generated_text + "\nFinal answer: ", return_tensors="pt").to(model.device)
    logits = model(**enc).logits[0, -1].float()
    scores = torch.stack([logits[_letter_token_ids(tok, lab)].max() for lab in labels])
    p = torch.softmax(scores, 0).cpu().numpy()
    return {lab: float(x) for lab, x in zip(labels, p)}

def predict(tok, model, prompt_text, generated_text, labels):
    """Returns (pred, mode, probs). pred = the letter the model stated; if none, the most likely letter."""
    probs = letter_probs(tok, model, prompt_text, generated_text, labels)
    p = parse_choice(generated_text, labels)
    if p is not None: return p, "parsed", probs
    return max(probs, key=probs.get), "forced", probs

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

print("CodeMMLU loader + parsing loaded.")
