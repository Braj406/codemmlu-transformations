# ============================================================================
# NEW for CodeMMLU — code-safe masking.
# CodeMMLU questions mix prose with code (often the whole question is code).
# Rewriting or typo-noising code changes the question's meaning, so every
# transform below only touches PROSE. Code lines, fenced blocks, inline `code`,
# and identifier-like tokens (foo_bar, obj.method(), x[0], SELECT ...) are swapped
# for placeholders [[C0]], [[C1]] ... before the transform and restored after.
# A rewrite that drops, duplicates, or invents a placeholder is rejected.
# ============================================================================
_KW_LOWER = re.compile(
    r"^\s*(def|class|import|from|return|if|elif|else|for|while|try|except|with|print|public|private|"
    r"protected|static|void|int|float|double|char|bool|string|func|fn|function|var|let|const|using|"
    r"namespace|package|struct|enum|template|auto|switch|case|break|continue|throw|new|delete|lambda)\b")
_CODE_LINE = re.compile(
    r"^\s{2,}\S|^\t|[{};]\s*$"                                   # indented / ends with { } ;
    r"|^\s*(#include|#define|>>>|//|/\*|\*/|\$ )"
    r"|^\s*(import [\w\.]+|from [\w\.]+ import|def \w+|class \w+|package [\w\.]+|using namespace)"                    # preprocessor, REPL, comments
    r"|^\s*(SELECT|INSERT INTO|UPDATE|DELETE FROM|CREATE (TABLE|INDEX|VIEW)|ALTER TABLE|DROP|WITH)\b"  # SQL (uppercase only)
    r"|^\s*[\w\.\[\]]+\s*(=|\+=|-=|==|:=)\s*\S"                       # assignment
    r"|^\s*[\w\.]+\(.*\)\s*;?\s*$|^\s*[\)\]\}]")                     # bare call / closing bracket
_CODE_CHARS = re.compile(r"[_()\[\]{}=<>`]|\w\.\w|\b[a-z]+[A-Z]\w*|^0x[0-9a-fA-F]+$|[+\-*/%&|^~!]{2,}")

def _mask_inline(text, ph):
    """Mask whitespace-delimited tokens that look like code (df.groupby('a'), my_col, x[0], ==).
    Trailing sentence punctuation stays outside the placeholder."""
    out, pos = [], 0
    for m in re.finditer(r"\S+", text):
        tok = m.group(0)
        core = tok.rstrip(".,;:?!")
        trail = tok[len(core):]
        if core and core.endswith(")") and core.count("(") < core.count(")"):
            core, trail = core[:-1], ")" + trail                      # "(see foo())" -> keep outer ")"
        lead = ""
        if core.startswith("(") and core.count("(") > core.count(")"):
            lead, core = "(", core[1:]
        out.append(text[pos:m.start()])
        out.append(lead + ph(core) + trail if core and _CODE_CHARS.search(core) else tok)
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)

def _looks_like_code_line(line):
    if not line.strip(): return False
    if _CODE_LINE.search(line): return True
    if _KW_LOWER.search(line) and re.search(r"[():{}=;\[\]]", line): return True   # lowercase keyword + code punctuation
    sym = sum(ch in "{}()[];=<>+-*/%&|^~\"'" for ch in line)
    words = re.findall(r"[A-Za-z]{2,}", line)
    return sym >= 4 and sym > 0.6 * max(1, len(words))

def protect_code(text):
    """Return (masked_text, spans). spans[i] is the original text of [[Ci]]."""
    spans = []
    def _ph(s):
        spans.append(s); return f"[[C{len(spans)-1}]]"
    # 1) fenced blocks
    text = re.sub(r"```.*?```", lambda m: _ph(m.group(0)), text, flags=re.S)
    # 2) runs of code-looking lines
    out, buf = [], []
    def _flush():
        if buf: out.append(_ph("\n".join(buf))); buf.clear()
    for line in text.split("\n"):
        if re.fullmatch(r"\s*\[\[C\d+\]\]\s*", line): _flush(); out.append(line); continue
        if _looks_like_code_line(line): buf.append(line)
        else: _flush(); out.append(line)
    _flush()
    text = "\n".join(out)
    # 3) inline code tokens inside prose lines (never inside an existing placeholder)
    parts = re.split(r"(\[\[C\d+\]\])", text)
    parts = [p if re.fullmatch(r"\[\[C\d+\]\]", p) else _mask_inline(p, _ph) for p in parts]
    return "".join(parts), spans

def restore_code(masked, spans):
    return re.sub(r"\[\[C(\d+)\]\]", lambda m: spans[int(m.group(1))] if int(m.group(1)) < len(spans) else m.group(0), masked)

def placeholders_ok(masked_orig, masked_new):
    a = sorted(re.findall(r"\[\[C\d+\]\]", masked_orig)); b = sorted(re.findall(r"\[\[C\d+\]\]", masked_new))
    return a == b

def prose_word_count(masked):
    return len(re.findall(r"[A-Za-z]{3,}", re.sub(r"\[\[C\d+\]\]", " ", masked)))

MIN_PROSE_WORDS = 4      # below this the question is "all code" -> rewrite/noise not applicable

# ---- char / word / combo noise (summer code) applied to prose only ----------
def _split_alpha(text): return re.findall(r"[A-Za-z]+|[^A-Za-z]+", text)
def neighbor_swap(w):
    i = random.randint(1, len(w) - 3); c = list(w); c[i], c[i + 1] = c[i + 1], c[i]; return "".join(c)
def random_ascii_insertion(w):
    i = random.randint(1, len(w) - 1); return w[:i] + random.choice(string.ascii_lowercase) + w[i:]
def random_deletion(w):
    i = random.randint(1, len(w) - 2); return w[:i] + w[i + 1:]
CHAR_OPS = {"swap": neighbor_swap, "insert": random_ascii_insertion, "delete": random_deletion}

def _pack_meta(ttype, p, changes):
    return {"transform_type": ttype, "transform_probability": p, "num_changed": len(changes),
            "original_words": [c["original"] for c in changes],
            "replacement_words": [c["replacement"] for c in changes],
            "affected_word_indices": [c["word_index"] for c in changes], "changes": changes}

def _on_prose(fn):
    """Wrap a text->(text, meta) transform so it only sees prose; code is masked."""
    def wrapped(text, *a, **kw):
        masked, spans = protect_code(text)
        if prose_word_count(masked) < MIN_PROSE_WORDS:
            m = _pack_meta("none", 0.0, []); m["guard"] = "no_prose"; return text, m
        chunks = re.split(r"(\[\[C\d+\]\])", masked)
        new_chunks, metas = [], []
        for ch in chunks:
            if re.fullmatch(r"\[\[C\d+\]\]", ch): new_chunks.append(ch); continue
            t, m = fn(ch, *a, **kw); new_chunks.append(t); metas.append(m)
        meta = metas[0] if metas else _pack_meta("none", 0.0, [])
        meta = dict(meta); meta["num_changed"] = sum(m["num_changed"] for m in metas)
        meta["guard"] = "ok" if meta["num_changed"] else "no_change"
        return restore_code("".join(new_chunks), spans), meta
    return wrapped

# Report 5: skip stopwords (NLTK English list, hardcoded so no download is needed) and
# ALL-CAPS / internal-capital words (acronyms and identifiers such as SQL, JavaScript).
_STOPWORDS = set("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her
hers herself it its itself they them their theirs themselves what which who whom this that these those am is are was
were be been being have has had having do does did doing a an the and but if or because as until while of at by for
with about against between into through during before after above below to from up down in out on off over under again
further then once here there when where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don should now d ll m o re ve y ain aren couldn didn doesn hadn hasn haven isn
ma mightn mustn needn shan shouldn wasn weren won wouldn""".split())
def _skip_word(w):
    return w.lower() in _STOPWORDS or w.isupper() or any(c.isupper() for c in w[1:])

def _char_transform_raw(text, mode="swap", p=1.0, edits=1):
    out, changes, wi = [], [], 0
    for tok in _split_alpha(text):
        if tok.isalpha():
            new = tok
            if len(tok) > 3 and not _skip_word(tok) and random.random() < p:
                cand = tok
                for _ in range(max(1, edits)):
                    if len(cand) > 3: cand = CHAR_OPS[mode](cand)
                if cand != tok:
                    new = cand; changes.append({"word_index": wi, "original": tok, "replacement": new})
            out.append(new); wi += 1
        else:
            out.append(tok)
    return "".join(out), _pack_meta(mode, p, changes)

def _penn_to_wn(tag): return {"N": wn.NOUN, "V": wn.VERB, "J": wn.ADJ}.get(tag[0])

def _best_synonym(word, wn_pos, strategy="frequency"):
    synsets = wn.synsets(word, pos=wn_pos)
    if not synsets: return None
    primary = synsets[0]
    pool = synsets[:1] if strategy == "first_synset" else synsets
    cands = []
    for s in pool:
        sim = primary.wup_similarity(s) or 0.0
        for lem in s.lemmas():
            name = lem.name().replace("_", " ")
            if name.lower() == word.lower() or not name.isalpha(): continue
            cands.append((lem.count(), sim, name))
    if not cands: return None
    if strategy == "similarity": cands.sort(key=lambda x: (-x[1], -x[0], x[2]))
    else: cands.sort(key=lambda x: (-x[0], -x[1], x[2]))
    nonzero = [c for c in cands if c[0] > 0]
    return (nonzero or cands)[0][2]

def _word_transform_raw(text, p=0.5, strategy="frequency"):
    chunks = _split_alpha(text)
    alpha_idx = [i for i, c in enumerate(chunks) if c.isalpha()]
    words = [chunks[i] for i in alpha_idx]
    if not words: return text, _pack_meta("synonym", p, [])
    tags = pos_tag(words); changes = []
    for wi, (i, (w, tag)) in enumerate(zip(alpha_idx, tags)):
        wn_pos = _penn_to_wn(tag)
        if wn_pos and len(w) > 2 and random.random() < p:
            syn = _best_synonym(w.lower(), wn_pos, strategy)
            if syn:
                rep = syn.capitalize() if w[0].isupper() else syn
                chunks[i] = rep; changes.append({"word_index": wi, "original": w, "replacement": rep})
    return "".join(chunks), _pack_meta("synonym", p, changes)

char_transform = _on_prose(_char_transform_raw)
word_transform = _on_prose(_word_transform_raw)

def combo_transform(text, p_word=0.5, p_char=0.5, char_mode="swap", strategy="frequency", edits=1):
    t1, mw = word_transform(text, p_word, strategy)
    t2, mc = char_transform(t1, char_mode, p_char, edits)
    n = mw["num_changed"] + mc["num_changed"]
    return t2, {"transform_type": "combo", "transform_probability": {"word": p_word, "char": p_char},
                "num_changed": n, "guard": "ok" if n else mw.get("guard", "no_change")}

def _variant_seed(idx, vkey, sample=0):
    """Per-(example, transform, sample) seed -> reproducible AND different across k samples."""
    return int(hashlib.sha1(f"{SEED}|{idx}|{vkey}|{sample}".encode()).hexdigest()[:8], 16)

print("Code-safe masking + prose-only char/word/combo transforms loaded.")
