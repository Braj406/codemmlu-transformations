"""LTO on Qwen2.5-Coder: sample CoT trajectories, read a forced letter for every sample, record latent thoughts.
reports/14_lto_plan.md sections 3 and 3b.

  python lto_q/lq_generate.py --model {qwen05,qwen15,qwen3} --part {pilot,pool,dev,test}
         --k 2 --max_new 1024 --prompt_variant {a,b,c,d,e} [--n_per_subset N] [--out results/lto_q/gen]

Refusals (checked before anything is loaded):
  --part test  unless results/lto_q/LTO_PROTOCOL_FROZEN.json exists  (test = split testsub)
  --part dev   unless results/lto_q/LTO_PREREG_P1.json exists
Per sample (uid, k): 1-shot TRAIN demo plan["demos"][uid][k] (user: CodeMMLU zero-shot template, assistant:
"The answer is (X).", X = demo gold from the dataset, cross-checked with gold_train.json), then the target in the
CodeMMLU CoT template (variant a) or CoT template + BRIEF (variant b); Qwen chat template, default system prompt.
Step-1b variants (CoT template + REASON, see lq_common): c = demo + assistant turn prefilled with an opener,
d = no demo turn, e = demo + no "answer" / EOS tokens during the first 32 generated tokens (MinReasonProcessor).
Decoding: T=0.7, top_p 1, top_k 0, repetition_penalty 1.0 (the logits processors HF actually built are captured
and asserted), batched, left-padded, fp32, sdpa. Per-sequence StoppingCriteria (LQStop): stated answer pattern,
8-gram loop / 3 identical consecutive lines, EOS; rows that stop are masked (pad) while the batch continues.
stop_reason in {answer, eos, loop, cap}. Then one right-padded forward per sequence prompt + CoT + Kojima trigger
(+ " (") gives the stage-2 letter readout for EVERY sample, the latent (every layer 1..L mean-pooled over the CoT
tokens only, up to and including the stopping token, EOS excluded; fp16) and the CoT token log-probs (T=1).
With --prefix_caps (default 384,512,768 for --part pilot): samples whose generation is longer than c get an extra
forced-letter readout on their first c CoT tokens, so one 1024-token generation answers the cap question.
Output <out>/<model>/<part>_<variant>_m<max_new>_k<k>[_nps<N>]/shard_XXX.{jsonl,lat.npy,json} (resumable).
"""
import argparse, copy, json, math, os, re, sys, time, zlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q  # noqa: E402

LOOP_N, LOOP_REP, LOOP_WIN, LINE_REP, TAIL = 8, 4, 128, 3, 128
ALLOWED_PROCESSORS = {"TemperatureLogitsWarper"}       # what HF may build for T=0.7, top_p 1, top_k 0, rp 1.0


# ============================================================================ answer pattern
def answer_regex(labels, allow_end=False):
    """'answer is (X)' / 'answer is X' / 'Answer: X' (also 'answer is: **X**'), X a valid label of the item.
    A bare X must be followed by a terminator (space, newline, . , ) * : ; !) so 'answer is A' only stops once the
    next character shows it is not the start of a word; allow_end=True also accepts X at the end of the text
    (post-hoc parsing of a finished sample)."""
    L = "".join(labels)
    term = r"(?=[\s\.\,\)\*:;!\}\$]" + ("|$)" if allow_end else ")")
    # review fix: also '**Answer**: X' and 'answer is $\boxed{X}$' (common Qwen formats that the first version missed)
    return re.compile(rf"(?i:answer\s+is|answer\s*\**\s*:)\s*[:\-]?\s*[\*\$]*\s*(?:\\boxed\{{\s*)?"
                      rf"(?:\(([{L}])\)|([{L}]){term})")


def parse_stated(text, labels):
    m = answer_regex(labels, allow_end=True).search(text)
    return (m.group(1) or m.group(2)) if m else None


# ============================================================================ stopping criterion
class LQStop:
    """Per-sequence stopping for HF generate (returns a BoolTensor [B]; HF masks finished rows with pad).
    Records for every row: reason in {answer, eos, loop, None(=cap)}, n_steps (tokens generated including the
    stopping token) and the stated letter. Checks per step and active row, in order: EOS, answer pattern (on the
    decoded last TAIL tokens), loop (the newest 8-gram occurs >= 4 times in the last 128 generated tokens, or the
    last 3 completed lines are identical and non-empty)."""

    def __init__(self, tok, prompt_width, labels_list, stop_ids):
        self.tok, self.P = tok, prompt_width
        self.res = [answer_regex(l) for l in labels_list]
        self.stop_ids = set(stop_ids)
        B = len(labels_list)
        self.reason, self.n_steps, self.stated = [None] * B, [None] * B, [None] * B

    def check_row(self, i, gen_tail, t):
        """gen_tail: last <= TAIL generated token ids of row i; t: number generated so far. Returns reason|None."""
        if gen_tail[-1] in self.stop_ids:
            return "eos"
        text = self.tok.decode(gen_tail, skip_special_tokens=False)
        m = self.res[i].search(text)
        if m:
            self.stated[i] = m.group(1) or m.group(2)
            return "answer"
        w = gen_tail[-LOOP_WIN:]
        if len(w) >= LOOP_N * LOOP_REP:
            last = w[-LOOP_N:]
            cnt = sum(1 for j in range(len(w) - LOOP_N + 1) if w[j:j + LOOP_N] == last)
            if cnt >= LOOP_REP:
                return "loop"
        if "\n" in text:
            lines = text.split("\n")[:-1]                  # completed lines only
            if len(lines) >= LINE_REP:
                tail = [x.rstrip() for x in lines[-LINE_REP:]]
                if tail[0].strip() and all(x == tail[0] for x in tail):
                    return "loop"
        return None

    def __call__(self, input_ids, scores=None, **kw):
        import torch
        t = input_ids.shape[1] - self.P
        lo = max(self.P, input_ids.shape[1] - TAIL)
        tail = input_ids[:, lo:].tolist()
        done = []
        for i, row in enumerate(tail):
            if self.reason[i] is None:
                r = self.check_row(i, row, t)
                if r is not None:
                    self.reason[i], self.n_steps[i] = r, t
            done.append(self.reason[i] is not None)
        return torch.tensor(done, dtype=torch.bool, device=input_ids.device)


# ============================================================================ prompts
def cot_user(ex, variant):
    import lto_generate as G
    return G.user_prompt(ex, "codemmlu_cot") + Q.VARIANTS[variant]


def cot_prompt_ids(tok, ex, demo, demo_letter, variant):
    """Variants a/b/e: 1-shot demo + target. d: no demo turn (demo ignored). c: demo + target, and the target's
    assistant turn is prefilled with Q.OPENER['c'] (the opener is part of the prompt ids, so out_start / the
    pooled latent / cot_len / text exclude it). Variants a and b are unchanged since step 1 (fingerprints in
    lto_q/ab_prompt_ids_expected.json, checked by lq_check --cpu_tests)."""
    import lto_generate as G
    if variant in Q.NO_DEMO:
        demo = None
    turns = []
    if demo is not None:
        turns += [("user", G.user_prompt(demo, "codemmlu_zeroshot")), ("assistant", f"The answer is ({demo_letter}).")]
    turns.append(("user", cot_user(ex, variant)))
    return tok(G.chat(tok, turns) + Q.OPENER.get(variant, ""), add_special_tokens=False).input_ids


# ============================================================================ min-reasoning processor (variant e)
ANSWER_WORD = "answer"


def answer_ban_ids(tok, stop_ids=()):
    """Token ids banned during the first MIN_REASON generated tokens of variant e: every vocabulary token whose
    decoded text, stripped of whitespace / punctuation at the start and lower-cased, starts with "answer" or is a
    prefix of it of >= 3 characters ("ans", "answ", "answe"; covers a split "Ans"+"wer"), plus the stop / EOS ids.
    This removes every way to spell "The answer", " the answer", "\nThe answer", "Answer:", " Answer" (the stop
    rule's patterns all need the word "answer"), without banning the first tokens " The" / "The" / "\n" of those
    strings, which are the most common tokens of ordinary reasoning sentences."""
    V = len(tok)
    texts = tok.batch_decode([[i] for i in range(V)], skip_special_tokens=False)
    punct = " \t\r\n*_#`>-:.,;!?()[]{}\"'"
    ban = set()
    for i, t in enumerate(texts):
        s = t.lstrip(punct).lower()
        if s.startswith(ANSWER_WORD) or (len(s) >= 3 and ANSWER_WORD.startswith(s)):
            ban.add(i)
    return sorted(ban | set(stop_ids))


class MinReasonProcessor:
    """LogitsProcessor: for generated positions t < n (t = tokens generated so far, prompt width P after left
    padding) set the logits of ban_ids to -inf; from t >= n on it is the identity (so the stop-at-answer rule and
    EOS work normally after n tokens; the stage-2 forced readout is a separate forward and is unaffected)."""

    def __init__(self, P, ban_ids, n):
        import torch
        self.P, self.n = P, n
        self.ban = torch.tensor(sorted(ban_ids), dtype=torch.long)

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] - self.P < self.n:
            scores = scores.clone()
            scores[:, self.ban.to(scores.device)] = float("-inf")
        return scores


def direct_prompt_ids(tok, ex):
    import lto_generate as G
    return tok(G.direct_prompt(tok, ex), add_special_tokens=False).input_ids


# ============================================================================ generation
def make_gen_config(model, tok, max_new, stop_ids, greedy=False, temperature=0.7):
    gc = copy.deepcopy(model.generation_config)
    gc.update(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=sorted(stop_ids),
              do_sample=not greedy, temperature=1.0 if greedy else temperature, top_p=1.0, top_k=0,
              repetition_penalty=1.0, num_beams=1)
    for k in ("min_p", "typical_p", "epsilon_cutoff", "eta_cutoff"):
        if hasattr(gc, k):
            setattr(gc, k, None if k == "min_p" else (1.0 if k == "typical_p" else 0.0))
    assert gc.repetition_penalty == 1.0 and gc.top_k == 0 and gc.top_p == 1.0
    return gc


def _capture_processors(model):
    if getattr(model, "_lq_capture", False):
        return
    orig = model._get_logits_processor

    def wrapped(*a, **k):
        lp = orig(*a, **k)
        model._lq_last_processors = [type(p).__name__ for p in lp]
        model._lq_last_rp = [getattr(p, "penalty", None) for p in lp if "Repetition" in type(p).__name__]
        return lp
    model._get_logits_processor = wrapped
    model._lq_capture = True


def generate_batch(model, tok, prompts, labels_list, max_new, stop_ids, seed, greedy=False, extra_processors=None,
                   temperature=0.7, min_reason=0, ban_ids=None):
    """Left-padded batched generation with LQStop. Returns list of dicts: gen (ids incl. the stopping token),
    cot (ids pooled: gen minus a trailing EOS), n_steps, reason, stated; plus the processor names used.
    min_reason > 0 (variant e): MinReasonProcessor bans ban_ids for the first min_reason generated tokens."""
    import torch
    from transformers import StoppingCriteriaList, LogitsProcessorList
    _capture_processors(model)
    P = max(len(p) for p in prompts)
    pad = tok.pad_token_id
    ids = torch.full((len(prompts), P), pad, dtype=torch.long)
    att = torch.zeros((len(prompts), P), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):] = torch.tensor(p); att[i, P - len(p):] = 1
    crit = LQStop(tok, P, labels_list, stop_ids)
    if min_reason:
        assert ban_ids, "min_reason needs ban_ids"
        extra_processors = list(extra_processors or []) + [MinReasonProcessor(P, ban_ids, min_reason)]
    gc = make_gen_config(model, tok, max_new, stop_ids, greedy, temperature)
    torch.manual_seed(seed)
    model._lq_last_processors = None
    with torch.inference_mode():
        out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device), generation_config=gc,
                             stopping_criteria=StoppingCriteriaList([crit]), use_model_defaults=False,
                             logits_processor=LogitsProcessorList(extra_processors or []))
    procs = model._lq_last_processors
    assert procs is not None, "could not capture the logits processors"
    extra = {type(p).__name__ for p in (extra_processors or [])}
    bad = set(procs) - ALLOWED_PROCESSORS - extra
    assert not bad, f"unexpected logits processors {bad} (repetition penalty / top-k / top-p must be off)"
    assert not model._lq_last_rp, f"repetition penalty processor present: {model._lq_last_rp}"
    gen = out[:, P:].tolist()
    res = []
    for i, row in enumerate(gen):
        reason, n = crit.reason[i], crit.n_steps[i]
        if reason is None:
            reason, n = "cap", max_new
            assert len(row) >= max_new
        g = row[:n]
        cot = g[:-1] if reason == "eos" else g
        res.append({"gen": g, "cot": cot, "n_steps": n, "reason": reason, "stated_stop": crit.stated[i]})
    return res, procs


# ============================================================================ scoring forward
def letter_logp(lp1, lp2, reader, labels):
    """Boost readout: log P(L) = logaddexp(lp(' L'|a), lp(' ('|a) + lp('L'|p)), normalised over labels."""
    raw = np.array([np.logaddexp(float(lp1[reader.sp[L]]), float(lp1[reader.paren[0]]) + float(lp2[reader.bare[L]]))
                    for L in labels], np.float64)
    lz = np.logaddexp.reduce(raw)
    mass = float(np.exp(lz))          # same definition as G.LetterReader.probs: sum_L P(' L') + P(' (')P('L'|' (')
    return raw - lz, mass


def score_batch(model, reader, seqs, want_latent=True, want_toklp=True):
    """Mirror of lto_generate.score_and_pool (one right-padded forward on ids + ' (') that also returns the
    normalised letter log-probs (no exp underflow) and the CoT token log-probs. seqs: dicts with ids
    (prompt + cot + trigger), out_start, out_end, labels. Returns per seq dict(logp, probs, mass, pooled [L,d] fp16,
    sum_lp, mean_lp, n_tok)."""
    import torch
    dev = model.device
    full = [s["ids"] + reader.paren for s in seqs]
    S = max(len(f) for f in full)
    ids = torch.full((len(full), S), reader.tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(full), S), dtype=torch.long)
    for i, f in enumerate(full):
        ids[i, :len(f)] = torch.tensor(f); att[i, :len(f)] = 1
    with torch.inference_mode():
        out = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=want_latent)
        last = out.last_hidden_state
        res = []
        pooled_all = None
        if want_latent:
            hs = out.hidden_states[1:]
            M = torch.zeros(len(seqs), S, device=dev, dtype=torch.float32)
            for i, s in enumerate(seqs):
                a, b = (s["out_start"], s["out_end"]) if s["out_end"] > s["out_start"] else (s["out_start"] - 1, s["out_start"])
                M[i, a:b] = 1.0 / (b - a)
            pooled_all = torch.stack([torch.einsum("bs,bsd->bd", M, h.float()) for h in hs], 1).half().cpu()
        for i, s in enumerate(seqs):
            n = len(full[i])
            lp = torch.log_softmax(model.lm_head(last[i, [n - 2, n - 1]]).float(), -1).cpu().numpy()
            logp, mass = letter_logp(lp[0], lp[1], reader, s["labels"])
            r = {"logp": logp, "mass": mass, "probs": {L: float(np.exp(x)) for L, x in zip(s["labels"], logp)}}
            if want_latent:
                r["pooled"] = pooled_all[i]
            if want_toklp:
                a, b = s["out_start"], s["out_end"]
                vals = []
                for c0 in range(a, b, 256):
                    c1 = min(c0 + 256, b)
                    l2 = torch.log_softmax(model.lm_head(last[i, c0 - 1:c1 - 1]).float(), -1)
                    tg = torch.tensor(s["ids"][c0:c1], device=dev)
                    vals.append(l2.gather(1, tg[:, None])[:, 0])
                v = torch.cat(vals).cpu().numpy() if vals else np.zeros(0)
                r.update(sum_lp=float(v.sum()), mean_lp=float(v.mean()) if len(v) else 0.0, n_tok=int(len(v)))
            res.append(r)
    del out
    return res


def run_with_oom_split(fn, items):
    """Run fn(items); on CUDA OOM split the batch in halves (recursively)."""
    import torch
    try:
        return fn(items)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(items) == 1:
            raise
        h = len(items) // 2
        print(f"[oom] splitting batch of {len(items)}", flush=True)
        return run_with_oom_split(fn, items[:h]) + run_with_oom_split(fn, items[h:])


# ============================================================================ main
def refuse(part):
    if part == "test" and not os.path.exists(Q.P_FROZEN):
        sys.exit(f"REFUSED: --part test needs {Q.P_FROZEN} (written by the PI/user at the freeze, plan section 7)")
    if part == "dev" and not os.path.exists(Q.P_PREREG):
        sys.exit(f"REFUSED: --part dev needs {Q.P_PREREG} (P1 pre-registration, plan section 1)")


def part_uids(plan, part, n_per_subset, split, pool_set):
    it = split["items"]
    if part == "pilot":
        u = plan["pilot"]
    elif part == "pool":
        u = plan[pool_set] if pool_set != "pool_all" else plan["pool"]
    elif part == "dev":
        u = plan["dev"]
    else:
        u = plan["testsub"]
    if n_per_subset:
        cnt, sel = {}, []
        for x in u:
            s = it[x]["subset"]
            if cnt.get(s, 0) < n_per_subset:
                sel.append(x); cnt[s] = cnt.get(s, 0) + 1
        u = sel
    return u


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen05", "qwen15", "qwen3"])
    ap.add_argument("--part", required=True, choices=["pilot", "pool", "dev", "test"])
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--max_new", type=int, required=True)
    ap.add_argument("--prompt_variant", required=True, choices=list(Q.ALL_VARIANTS))
    ap.add_argument("--out", default=os.path.join(Q.RES, "gen"))
    ap.add_argument("--n_per_subset", type=int, default=None, help="first N items per subset of the part (pilot)")
    ap.add_argument("--pool_set", default="lrm_train", choices=["lrm_train", "lrm_big3000", "pool_all"])
    ap.add_argument("--prefix_caps", default=None, help="comma list; default 384,512,768 for --part pilot")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--gen_bs", type=int, default=16)
    ap.add_argument("--gen_budget", type=int, default=48000, help="batch * (prompt + max_new) token budget")
    ap.add_argument("--fwd_budget", type=int, default=12000)
    ap.add_argument("--shard_size", type=int, default=256)
    ap.add_argument("--min_free_gb", type=float, default=10.0)
    a = ap.parse_args(argv)
    refuse(a.part)                                     # before anything is loaded
    Q.guard_test_gold()
    if a.part in ("pool", "pilot"):
        assert a.k <= 8
    import torch
    plan = Q.load_plan(check=True)
    assert a.k <= plan["k_max"]
    split = Q.load_split()
    it = split["items"]
    uids = part_uids(plan, a.part, a.n_per_subset, split, a.pool_set)
    pool = set(plan["pool"])
    if a.part in ("pool", "pilot"):
        assert set(uids) <= pool and not any(it[u]["lora_dev"] or it[u]["part"] != "train" for u in uids)
    if a.part == "dev":
        assert all(it[u]["lora_dev"] for u in uids)
    caps = [int(c) for c in (a.prefix_caps or ("384,512,768" if a.part == "pilot" else "")).split(",") if c]
    caps = [c for c in caps if c < a.max_new]

    C = Q.init_cells()
    import lto_generate as G
    import extract as E
    no_demo = a.prompt_variant in Q.NO_DEMO
    min_reason = Q.MIN_REASON.get(a.prompt_variant, 0)
    if not no_demo:
        assert all(len(plan["demos"][u]) >= a.k for u in uids), "fewer plan demos than k"
    demo_uids = [] if no_demo else sorted({d for u in uids for d in plan["demos"][u][:a.k]})
    assert all(it[d]["part"] == "train" for d in demo_uids)
    items = Q.load_items_for(list(dict.fromkeys(uids + demo_uids)), split)
    gold_train = Q.load_gold_train()
    for d in demo_uids:
        assert items[d]["gold"] >= 0 and items[d]["gold"] == gold_train[d], f"demo gold mismatch {d}"
    if a.part == "test":
        assert all(items[u]["gold"] == -1 for u in uids)
    keep_gold = a.part in ("pool", "pilot")

    tok, model = E.load_model(a.model)
    spec = E.MODELS[a.model]
    stop_ids = C["stop_token_ids"](tok, model)
    reader = G.LetterReader(tok)
    ban_ids = answer_ban_ids(tok, stop_ids) if min_reason else None
    L, d = model.config.num_hidden_layers, model.config.hidden_size
    tag = f"{a.part}_{a.prompt_variant}_m{a.max_new}_k{a.k}" + (f"_nps{a.n_per_subset}" if a.n_per_subset else "") + \
          ("" if a.part != "pool" or a.pool_set == "lrm_train" else f"_{a.pool_set}")
    odir = os.path.join(a.out, a.model, tag)
    os.makedirs(odir, exist_ok=True)
    meta = {"model": spec["id"], "revision": spec["rev"], "part": a.part, "n_items": len(uids), "k": a.k,
            "max_new": a.max_new, "prompt_variant": a.prompt_variant, "variant_text": Q.VARIANTS[a.prompt_variant],
            "temperature": a.temperature, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0,
            "snapshot_generation_config": model.generation_config.to_dict(), "stop_ids": sorted(stop_ids),
            "prefix_caps": caps, "dtype": "float32", "attn": model.config._attn_implementation,
            "latent": f"hidden_states[1..{L}] mean-pooled over CoT tokens (stop token included, EOS excluded), fp16",
            "loop_rule": f"{LOOP_N}-gram >= {LOOP_REP}x in last {LOOP_WIN} tokens, or {LINE_REP} identical consecutive "
                         "non-empty lines", "answer_regex_example": answer_regex(list("ABCD")).pattern,
            "plan_sha256": Q.sha256_file(Q.P_PLAN), "lq_generate_sha256": Q.sha256_file(os.path.abspath(__file__)),
            "lq_common_sha256": Q.sha256_file(Q.__file__), "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "gen_bs": a.gen_bs, "gen_budget": a.gen_budget,
            "fwd_budget": a.fwd_budget, "started": time.strftime("%F %T")}
    if a.prompt_variant not in ("a", "b"):     # step-1b variants (a/b meta kept as in step 1)
        meta.update(opener=Q.OPENER.get(a.prompt_variant, ""), no_demo=no_demo, min_reason=min_reason,
                    min_reason_ban="tokens whose decoded text (leading whitespace/punctuation stripped, lower-cased) "
                                   "starts with 'answer' or is a >=3-char prefix of it, plus stop/EOS ids"
                    if min_reason else None,
                    n_ban_ids=len(ban_ids) if ban_ids else 0,
                    ban_tokens_sample=[tok.decode([i]) for i in ban_ids[:40]] if ban_ids else None,
                    note="opener tokens are part of prompt_ids (excluded from cot / latent / cot_len / text); "
                         "variant d: no demo turn, demo_uid ''")
    json.dump(meta, open(os.path.join(odir, "meta.json"), "w"), indent=1)
    print(f"== {a.model} {tag}: {len(uids)} items x k={a.k}, caps {caps}, L={L} d={d} -> {odir}", flush=True)

    for si in range(0, len(uids), a.shard_size):
        sh = si // a.shard_size
        su = uids[si:si + a.shard_size]
        base = os.path.join(odir, f"shard_{sh:03d}")
        if os.path.exists(base + ".json"):
            done = json.load(open(base + ".json"))
            assert done["uids"] == su, f"stale shard {base}"
            print(f"[shard {sh:03d}] done, skipping", flush=True); continue
        fg = Q.free_gb(odir)
        if fg < a.min_free_gb:
            print(f"DISK GUARD: only {fg:.1f} GB free < {a.min_free_gb}", flush=True); sys.exit(3)
        t_sh = time.time()
        samples = []
        for u in su:
            ex = items[u]
            for k in range(a.k):
                if no_demo:
                    du, dex = "", None
                    ids = cot_prompt_ids(tok, ex, None, None, a.prompt_variant)
                else:
                    du = plan["demos"][u][k]; dex = items[du]
                    ids = cot_prompt_ids(tok, ex, dex, E.LET[dex["gold"]], a.prompt_variant)
                samples.append({"uid": u, "k": k, "demo_uid": du, "ex": ex, "prompt_ids": ids})
        # ---- generation
        bstats, procs_seen = [], set()
        for bi, bt in enumerate(G.batches(list(range(len(samples))), lambda j: len(samples[j]["prompt_ids"]) + a.max_new,
                                          a.gen_budget, a.gen_bs)):
            seed = zlib.crc32(f"lq|{a.model}|{tag}|{sh}|{bi}".encode())
            torch.cuda.synchronize(); tb = time.time()

            def gen_fn(idx, seed=seed):
                r, procs = generate_batch(model, tok, [samples[j]["prompt_ids"] for j in idx],
                                          [samples[j]["ex"]["labels"] for j in idx], a.max_new, stop_ids,
                                          seed + len(idx), temperature=a.temperature, min_reason=min_reason,
                                          ban_ids=ban_ids)
                procs_seen.update(procs)
                return r
            outs = run_with_oom_split(gen_fn, bt)
            torch.cuda.synchronize(); dt = time.time() - tb
            for j, r in zip(bt, outs):
                samples[j].update(r); samples[j]["batch"] = bi
            bstats.append({"batch": bi, "n": len(bt), "gen_s": dt, "steps": max(r["n_steps"] for r in outs),
                           "tokens": sum(r["n_steps"] for r in outs),
                           "prompt_max": max(len(samples[j]["prompt_ids"]) for j in bt),
                           "n_steps": [r["n_steps"] for r in outs]})
            print(f"[shard {sh:03d} batch {bi:03d}] {len(bt)} seqs {bstats[-1]['steps']} steps {dt:.1f}s "
                  f"reasons {dict(zip(*np.unique([r['reason'] for r in outs], return_counts=True)))}", flush=True)
        # ---- full readout + latent + token log-probs
        torch.cuda.synchronize(); tf = time.time()
        seqs = []
        for s in samples:
            trig = tok(C["_trigger"](s["ex"]["labels"]), add_special_tokens=False).input_ids
            Pn = len(s["prompt_ids"])
            seqs.append({"ids": s["prompt_ids"] + s["cot"] + trig, "out_start": Pn, "out_end": Pn + len(s["cot"]),
                         "labels": s["ex"]["labels"]})
        scored = [None] * len(seqs)
        for sb in G.batches(list(range(len(seqs))), lambda j: len(seqs[j]["ids"]) + 1, a.fwd_budget, 64):
            rr = run_with_oom_split(lambda idx: score_batch(model, reader, [seqs[j] for j in idx]), sb)
            for j, r in zip(sb, rr):
                scored[j] = r
        torch.cuda.synchronize(); score_s = time.time() - tf
        # ---- prefix-cap readouts (pilot): first c CoT tokens of samples that ran longer than c
        tp = time.time()
        pref = {}
        for c in caps:
            need = [j for j, s in enumerate(samples) if s["n_steps"] > c and len(s["cot"]) > c]
            pseq = []
            for j in need:
                s = samples[j]
                trig = tok(C["_trigger"](s["ex"]["labels"]), add_special_tokens=False).input_ids
                Pn = len(s["prompt_ids"])
                pseq.append({"ids": s["prompt_ids"] + s["cot"][:c] + trig, "out_start": Pn, "out_end": Pn + c,
                             "labels": s["ex"]["labels"]})
            for sb in G.batches(list(range(len(pseq))), lambda q: len(pseq[q]["ids"]) + 1, 2 * a.fwd_budget, 64):
                rr = run_with_oom_split(lambda idx: score_batch(model, reader, [pseq[q] for q in idx],
                                                                want_latent=False, want_toklp=False), sb)
                for q, r in zip(sb, rr):
                    pref[(need[q], c)] = r
        torch.cuda.synchronize(); prefix_s = time.time() - tp
        # ---- rows
        rows, lat = [], []
        order = sorted(range(len(samples)), key=lambda j: (su.index(samples[j]["uid"]), samples[j]["k"]))
        for j in order:
            s, r = samples[j], scored[j]
            ex = s["ex"]; labels = ex["labels"]
            pred = labels[int(np.argmax(r["logp"]))]
            text = tok.decode(s["gen"], skip_special_tokens=True)
            stated = s["stated_stop"] if s["reason"] == "answer" else parse_stated(text, labels)
            pc = C["cm_parse"](C["cm_truncate"](text)); pc = pc.upper() if pc else None
            gold = E.LET[ex["gold"]] if keep_gold and ex["gold"] >= 0 else None
            row = {"uid": s["uid"], "subset": ex["subset"], "k": s["k"], "demo_uid": s["demo_uid"],
                   "variant": a.prompt_variant, "labels": "".join(labels), "gold": gold,
                   "prompt_len": len(s["prompt_ids"]), "n_steps": s["n_steps"], "cot_len": len(s["cot"]),
                   "stop_reason": s["reason"], "hit_cap": s["reason"] == "cap", "stated": stated,
                   "pred": pred, "correct": (pred == gold) if gold else None,
                   "stated_correct": (stated == gold) if (gold and stated) else None,
                   "logp": [round(float(x), 6) for x in r["logp"]], "conf": float(np.exp(r["logp"].max())),
                   "letter_mass": r["mass"], "sum_tok_lp": r["sum_lp"], "mean_tok_lp": r["mean_lp"],
                   "pred_codemmlu": pc if pc in labels else None, "batch": s["batch"], "lat_row": len(lat),
                   "text": text}
            if a.prompt_variant in Q.OPENER:
                row["opener"] = Q.OPENER[a.prompt_variant]
            if min_reason:
                row["min_reason"] = min_reason
            if caps:
                row["prefix"] = {}
                for c in caps:
                    hit = s["n_steps"] > c
                    e = {"hit": hit}
                    if (j, c) in pref:
                        pr = pref[(j, c)]
                        e.update(pred=labels[int(np.argmax(pr["logp"]))], conf=float(np.exp(pr["logp"].max())),
                                 logp=[round(float(x), 6) for x in pr["logp"]])
                        e["correct"] = (e["pred"] == gold) if gold else None
                    row["prefix"][str(c)] = e
            rows.append(row); lat.append(r["pooled"].numpy())
        lat = np.stack(lat).astype(np.float16)
        assert lat.shape[1:] == (L, d), lat.shape
        np.save(base + ".lat.tmp.npy", lat); os.replace(base + ".lat.tmp.npy", base + ".lat.npy")
        with open(base + ".jsonl.tmp", "w") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        os.replace(base + ".jsonl.tmp", base + ".jsonl")
        n = len(samples)
        info = {"uids": su, "n_samples": n, "gen_s": sum(b["gen_s"] for b in bstats), "score_s": score_s,
                "prefix_s": prefix_s, "wall_s": time.time() - t_sh, "batches": bstats,
                "processors": sorted(procs_seen), "lat_shape": list(lat.shape),
                "peak_gb": torch.cuda.max_memory_reserved() / 2 ** 30, "finished": time.strftime("%F %T")}
        json.dump(info, open(base + ".json.tmp", "w")); os.replace(base + ".json.tmp", base + ".json")
        rs = [x["stop_reason"] for x in rows]
        acc = np.mean([x["correct"] for x in rows]) if keep_gold else float("nan")
        print(f"[shard {sh:03d}] {n} samples in {info['wall_s']:.0f}s (gen {info['gen_s']:.0f} score {score_s:.0f} "
              f"prefix {prefix_s:.0f}) = {info['wall_s'] / n:.2f} s/sample | stage-2 acc {acc:.3f} | "
              f"{ {r: rs.count(r) for r in sorted(set(rs))} } | median cot {np.median([x['cot_len'] for x in rows]):.0f}",
              flush=True)
        torch.cuda.empty_cache()
    meta["finished"] = time.strftime("%F %T")
    json.dump(meta, open(os.path.join(odir, "meta.json"), "w"), indent=1)
    print("[done]", odir, flush=True)
    return odir


if __name__ == "__main__":
    main()
