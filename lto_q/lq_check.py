"""Equivalence / sanity audit for lto_q (plan section 7 step 2). POOL (TRAIN) items only; nothing is generated on
DEV or TEST, nothing is written except results/lto_q/checks/<model>.json.

  CUDA_VISIBLE_DEVICES="" python lto_q/lq_check.py --cpu_tests        # stopping criteria + tiny-model generate
  python lto_q/lq_check.py --model qwen15                             # GPU checks (+ the CPU tests)

GPU checks:
  parity     direct readout of lto_q (G.direct_prompt + score_batch) == boost direct_trainx.pt letter_logp (< 1e-3),
             and the direct prompt ids == boost Builder.letter_seq ids
  mirror     score_batch == lto_generate.score_and_pool (letter probs, pooled latents) on CoT-shaped sequences
  batched    score_batch batched == one sequence at a time (logp, latent, token log-prob)
  greedy     padded (batched, left-padded) greedy generation == unpadded one-at-a-time (a divergence counts as OK
             only at a near-tie, top-2 logit gap < 1e-3)
  (CPU)      variant_tests: a/b prompt ids unchanged since step 1, c opener, d no demo, e min-reasoning ban
  reader     LetterReader on the Qwen tokenizer (' (' one token; ' L' / 'L' one token each; ' (L' = ' (' + 'L')
  rp         the logits processors HF builds for our sampled decoding contain no repetition penalty / top-k / top-p,
             although the snapshot generation_config sets repetition_penalty != 1
  latent     pooled latent shape [L, d] == model config
  stopping   a short sampled CoT generation with LQStop on 8 POOL prompts runs, stop reasons are consistent
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q  # noqa: E402
import lq_generate as LG  # noqa: E402


# ============================================================================ CPU tests
def _feed(crit, P, streams, pad, steps=None):
    """Feed per-row token streams step by step through the criterion like HF does (finished rows get pad)."""
    import torch
    B = len(streams)
    T = steps or max(len(s) for s in streams)
    cur = [[pad] * P for _ in range(B)]
    unfinished = [True] * B
    for t in range(T):
        for i in range(B):
            nxt = streams[i][t] if (unfinished[i] and t < len(streams[i])) else pad
            cur[i].append(nxt)
        done = crit(torch.tensor(cur), None)
        unfinished = [u and not bool(d) for u, d in zip(unfinished, done.tolist())]
        if not any(unfinished):
            break
    return crit


def cpu_tests(tok_name, rev):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_name, revision=rev)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    stop = {eos, tok.convert_tokens_to_ids("<|endoftext|>")}
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    rep = {}
    cases = [  # (text, labels, expected reason, expected stated, text the stop prefix must end with)
        ("Let me think. The answer is (B). More text after.", "ABCD", "answer", "B", "(B)"),
        ("Hmm, so the answer is C.\nThen more.", "ABCD", "answer", "C", "C."),
        ("Final Answer: D\nbla", "ABCD", "answer", "D", "D\n"),
        ("**Answer:** (A) is right", "ABCD", "answer", "A", "(A)"),
        ("The answer is: **B**.", "ABCD", "answer", "B", "B**"),
        ("The answer is (F). Since F is not a label we continue", "ABCD", None, None, None),
        ("I will finish with: The answer is (X). ok", "ABCDEFGHIJ", None, None, None),
        ("The answer is Always the first one", "ABCD", None, None, None),
        ("the answer is (J).", "ABCDEFGHIJ", "answer", "J", "(J)"),
        ("**Answer**: C\nmore", "ABCD", "answer", "C", "C\n"),                     # review addition
        ("So the answer is $\\boxed{B}$.", "ABCD", "answer", "B", "B}"),           # review addition
        ("the value of x is 5 and " * 12, "ABCD", "loop", None, None),
        ("Step: compute the sum now\n" * 3 + "tail", "ABCD", "loop", None, None),
        ("line one\n\n\n\nline two\n", "ABCD", None, None, None),        # blank lines are not a loop
    ]
    results = []
    for text, labels, want, want_stated, suffix in cases:
        ids = enc(text)
        crit = LG.LQStop(tok, 3, [list(labels)], stop)
        _feed(crit, 3, [ids], pad)
        got, n = crit.reason[0], crit.n_steps[0]
        ok = got == want and crit.stated[0] == want_stated
        if ok and suffix is not None:      # the stop is exactly at the token that completes the pattern
            ok = suffix in tok.decode(ids[:n]) and suffix not in tok.decode(ids[:n - 1])
        if ok and want is None:
            ok = n is None
        results.append({"text": text[:50], "want": want, "got": got, "stated": crit.stated[0], "n": n, "ok": bool(ok)})
    # EOS
    ids = enc("Some reasoning without answer") + [eos]
    crit = LG.LQStop(tok, 2, [list("ABCD")], stop); _feed(crit, 2, [ids], pad)
    results.append({"text": "eos", "want": "eos", "got": crit.reason[0], "n": crit.n_steps[0],
                    "ok": crit.reason[0] == "eos" and crit.n_steps[0] == len(ids)})
    # mixed batch: rows stop at different steps; a finished row keeps its first reason / step under pad tokens
    streams = [enc("The answer is (A). then lots more text " * 3), enc("x = 1\n" * 5),
               enc("no answer here, just words: first we read the code, then we check each option against "
                   "the specification, and finally we compare the outputs of the two loops carefully"),
               enc("Answer: B\n") + [eos]]
    crit = LG.LQStop(tok, 4, [list("ABCD")] * 4, stop); _feed(crit, 4, streams, pad, steps=len(streams[2]))
    mixed_ok = (crit.reason[0] == "answer" and crit.stated[0] == "A" and crit.reason[1] == "loop"
                and crit.reason[2] is None and crit.reason[3] == "answer" and crit.stated[3] == "B")
    results.append({"text": "mixed batch", "got": crit.reason, "n": crit.n_steps, "ok": bool(mixed_ok)})
    # post-hoc parser
    ph = [("so the answer is B", "ABCD", "B"), ("The answer is (C)", "ABCD", "C"), ("no answer", "ABCD", None),
          ("answer is E", "ABCD", None)]
    ph_ok = all(LG.parse_stated(t, list(l)) == w for t, l, w in ph)
    results.append({"text": "parse_stated", "ok": bool(ph_ok)})
    rep["criterion_cases"] = results
    rep["criterion_ok"] = all(r["ok"] for r in results)
    rep["tiny_generate"] = tiny_generate_test(tok, stop, enc)
    rep["variants"] = variant_tests(tok, stop, enc)
    rep["CPU_PASS"] = bool(rep["criterion_ok"] and rep["tiny_generate"]["ok"] and rep["variants"]["ok"])
    return rep


def variant_tests(tok, stop, enc):
    """Step-1b prompt variants. (1) a/b prompt ids byte-identical to the step-1 code (fingerprints computed before
    c/d/e were added: lto_q/ab_prompt_ids_expected.json; 90 pilot uids x demo slots 0..3 x 3 tokenizers);
    (2) c = e's prompt + the opener (the assistant turn is prefilled), (3) d has no demo turn, (4) e's ban list and
    MinReasonProcessor: answer tokens / EOS banned before 32 generated tokens, allowed from 32 on, and a scripted
    tiny-model generation that tries to answer at once only answers after 32 tokens (and with min_reason=0 at once)."""
    import torch
    import lq_prompt_hash as PH
    import extract as E
    out = {}
    exp = json.load(open(PH.P_EXPECTED))
    fp, _, uids = PH.fingerprints(("a", "b"))
    out["ab_fingerprints_unchanged"] = bool(fp == exp["sha256"] and Q.sha256_obj(uids) == exp["uids_sha256"])
    out["pilot_nps10_uids"] = len(uids)
    plan = Q.load_plan(check=False)
    u = uids[0]; du = plan["demos"][u][0]
    items = Q.load_items_for([u, du])
    ex, dex = items[u], items[du]
    P = {v: LG.cot_prompt_ids(tok, ex, dex, E.LET[dex["gold"]], v) for v in Q.ALL_VARIANTS}
    txt = {v: tok.decode(ids) for v, ids in P.items()}
    op = Q.OPENER["c"]
    out["c_opener"] = bool(txt["c"].endswith("<|im_start|>assistant\n" + op) and txt["c"] == txt["e"] + op
                           and P["c"][:len(P["e"])] == P["e"])
    out["d_no_demo"] = bool(txt["d"].count("<|im_start|>user") == 1 and "<|im_start|>assistant\nThe answer is" not in
                            txt["d"] and txt["e"].count("<|im_start|>user") == 2
                            and txt["d"].endswith("<|im_start|>assistant\n") and Q.REASON in txt["d"]
                            and P["d"] == LG.cot_prompt_ids(tok, ex, None, None, "d"))
    out["reason_text_no_X"] = "(X)" not in Q.REASON and Q.REASON in txt["e"] and Q.BRIEF not in txt["e"]
    # ---- ban list
    ban = LG.answer_ban_ids(tok, stop)
    must = [" answer", "answer", " Answer", "Answer", "Answer:", " ANSWER"]
    first = {m: enc(m)[0] for m in must}
    must_not = {m: enc(m)[0] for m in (" The", "The", "\n", " the", " option", " correct", " (", "A", " B", "\n\n")}
    bs = set(ban)
    out["ban_n"] = len(ban)
    out["ban_has"] = {m: (i in bs) for m, i in first.items()}
    out["ban_not"] = {m: (i not in bs) for m, i in must_not.items()}
    out["ban_has_stop"] = all(i in bs for i in stop)
    # every listed answer opener, tokenized, contains a banned token
    openers = [" The answer", "The answer", "\nThe answer", " the answer", "Answer:", " Answer", "the correct answer",
               "**Answer:**", "Final Answer: B"]
    out["openers_blocked"] = {o: any(i in bs for i in enc(o)) for o in openers}
    # ---- processor before / after 32
    V = len(tok) + 64
    proc = LG.MinReasonProcessor(5, ban, 32)
    sc = torch.zeros(2, V)
    before = proc(torch.zeros(2, 5 + 31, dtype=torch.long), sc.clone())
    after = proc(torch.zeros(2, 5 + 32, dtype=torch.long), sc.clone())
    out["proc_before_banned"] = bool(torch.isinf(before[:, ban]).all() and torch.isfinite(
        before[:, [i for i in range(1000) if i not in bs]]).all())
    out["proc_after_identity"] = bool(torch.equal(after, sc))
    # ---- scripted tiny generation
    out["tiny_min_reason"] = tiny_min_reason_test(tok, stop, enc, ban)
    out["ok"] = bool(out["ab_fingerprints_unchanged"] and out["c_opener"] and out["d_no_demo"] and out["reason_text_no_X"]
                     and all(out["ban_has"].values()) and all(out["ban_not"].values()) and out["ban_has_stop"]
                     and all(out["openers_blocked"].values()) and out["proc_before_banned"] and out["proc_after_identity"]
                     and out["tiny_min_reason"]["ok"])
    return out


def tiny_min_reason_test(tok, stop, enc, ban):
    """Tiny random Qwen2, greedy, scripted logits (scripted token 0, filler ' x' -5, rest -1e9; the processor runs
    after the script). Row 0 tries 'The answer is (C). ' from t=0; row 1 tries EOS at t=0 and again at t=40.
    With min_reason=32: no banned token and no 'answer' in the first 32 tokens, row 0 stops on the answer rule after
    32 tokens, row 1 stops on EOS at t=41. With min_reason=0: row 0 stops at once, row 1 at t=1 (EOS)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    m = Qwen2ForCausalLM(cfg).eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    filler = enc(" x")[0]
    words = enc(" first we read the code then check each option against the spec and compare outputs of both loops"
                " carefully while noting edge cases such as empty input negative numbers overflow plus unicode text"
                " because a function may return early when its argument list is shorter than expected by callers")
    head = enc("The answer is (C).")
    streams = [head + words[:32 - len(head) + 2] + enc(" The answer is (B).") + words,
               [eos] + words[:39] + [eos] + words]
    assert len(words) >= 40

    class Script:
        def __init__(self, P):
            self.P = P

        def __call__(self, input_ids, scores):
            t = input_ids.shape[1] - self.P
            out = torch.full_like(scores, -1e9)
            out[:, filler] = -5.0
            for i in range(scores.shape[0]):
                s = streams[i]
                out[i, s[t] if t < len(s) else s[-1]] = 0.0
            return out
    prompts = [enc("prompt one"), enc("prompt two here")]
    Pw = max(len(p) for p in prompts)
    rep = {}
    for mr in (32, 0):
        res, procs = LG.generate_batch(m, tok, prompts, [list("ABCD")] * 2, 60, stop, seed=1, greedy=True,
                                       extra_processors=[Script(Pw)], min_reason=mr, ban_ids=ban if mr else None)
        rep[mr] = {"reasons": [r["reason"] for r in res], "n_steps": [r["n_steps"] for r in res],
                   "first32_banned": [sum(i in set(ban) for i in r["gen"][:32]) for r in res],
                   "first32_text": [tok.decode(r["gen"][:32]) for r in res],
                   "text0": tok.decode(res[0]["gen"])[:200], "procs": procs}
        if mr:
            res32 = res
    a, b = rep[32], rep[0]
    a["stated"] = [r["stated_stop"] for r in res32]
    ok = (a["reasons"] == ["answer", "eos"] and a["n_steps"][0] > 32 and a["n_steps"][1] == 41 and a["stated"][0] == "B"
          and a["first32_banned"] == [0, 0] and not any("answer" in x.lower() for x in a["first32_text"])
          and "MinReasonProcessor" in a["procs"]
          and b["reasons"] == ["answer", "eos"] and b["n_steps"][0] <= 8 and b["n_steps"][1] == 1
          and "MinReasonProcessor" not in b["procs"])
    return {"min_reason_32": a, "min_reason_0": b, "ok": bool(ok)}


def tiny_generate_test(tok, stop, enc):
    """Full generate_batch path on CPU with a tiny random Qwen2 model whose tokens are forced per row by a scripted
    logits processor: checks per-row stopping inside HF generate, masking, n_steps, cot (EOS excluded), the
    processor capture (no repetition penalty although the model's generation_config sets 1.1)."""
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM, LogitsProcessor
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    m = Qwen2ForCausalLM(cfg).eval()
    m.generation_config.repetition_penalty = 1.1
    m.generation_config.top_k = 20
    m.generation_config.top_p = 0.8
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    streams = [enc("Reasoning here. The answer is (C). trailing words " * 2),
               enc("abc def\n" * 6),
               enc(" filler" * 40),
               enc("short then end") + [eos]]

    class Forced(LogitsProcessor):
        def __init__(self, P):
            self.P = P

        def __call__(self, input_ids, scores):
            t = input_ids.shape[1] - self.P
            out = torch.full_like(scores, -1e9)
            for i in range(scores.shape[0]):
                s = streams[i]
                out[i, s[t] if t < len(s) else s[-1]] = 0.0
            return out
    prompts = [enc("prompt one"), enc("a longer prompt number two here"), enc("p3"), enc("prompt four is here")]
    P = max(len(p) for p in prompts)
    res, procs = LG.generate_batch(m, tok, prompts, [list("ABCD")] * 4, 30, stop, seed=1,
                                   extra_processors=[Forced(P)])
    r = [x["reason"] for x in res]
    ok = r == ["answer", "loop", "cap", "eos"]
    ok &= "(C)" in tok.decode(res[0]["gen"]) and "(C)" not in tok.decode(res[0]["gen"][:-1])
    ok &= res[0]["stated_stop"] == "C" and res[0]["gen"] == streams[0][:res[0]["n_steps"]]
    ok &= res[1]["gen"] == streams[1][:res[1]["n_steps"]]
    ok &= res[2]["n_steps"] == 30 and len(res[2]["cot"]) == 30
    ok &= res[3]["gen"][-1] == eos and res[3]["cot"] == streams[3][:-1]
    ok &= "RepetitionPenaltyLogitsProcessor" not in procs and "TopKLogitsWarper" not in procs
    # sanity of the capture: HF's own defaults WOULD add a repetition penalty for this model
    m2 = m
    from transformers import GenerationConfig  # noqa
    LG._capture_processors(m2)
    with torch.inference_mode():
        m2.generate(input_ids=torch.tensor([prompts[0]]), max_new_tokens=2, do_sample=True,
                    pad_token_id=tok.pad_token_id)
    default_procs = m2._lq_last_processors
    ok &= "RepetitionPenaltyLogitsProcessor" in default_procs
    return {"reasons": r, "n_steps": [x["n_steps"] for x in res], "processors": procs,
            "default_processors_without_override": default_procs, "ok": bool(ok)}


# ============================================================================ GPU checks
def gpu_checks(model_name, n_parity=36):
    import torch
    import lto_generate as G
    import extract as E
    C = Q.init_cells()
    plan = Q.load_plan(check=True)
    split = Q.load_split(); it = split["items"]
    pool = plan["pool"]
    # POOL items only: 4 per subset, first in split order, not pilot items
    pil = set(plan["pilot"])
    sel, cnt = [], {}
    for u in pool:
        s = it[u]["subset"]
        if u not in pil and cnt.get(s, 0) < n_parity // 9:
            sel.append(u); cnt[s] = cnt.get(s, 0) + 1
    assert all(it[u]["part"] == "train" and not it[u]["lora_dev"] for u in sel)
    demo_u = sorted({plan["demos"][u][0] for u in sel})
    items = Q.load_items_for(sel + demo_u, split)
    tok, model = E.load_model(model_name)
    reader = G.LetterReader(tok)
    stop = C["stop_token_ids"](tok, model)
    rep = {"model": model_name, "items": sel}
    # ---- reader
    rep["reader"] = {"paren": reader.paren, "sp": reader.sp, "bare": reader.bare,
                     "trigger_tail": tok.decode(tok(C["_trigger"](list("ABCD")), add_special_tokens=False).input_ids[-2:])}
    rd_ok = len(reader.paren) == 1 and all(tok.encode(" (" + L, add_special_tokens=False) == reader.paren + [reader.bare[L]]
                                           for L in E.LET)
    # ---- parity with boost direct_trainx
    D = torch.load(os.path.join(Q.RES_BOOST, model_name, "base", "direct_trainx.pt"), weights_only=False)
    pos = {u: i for i, u in enumerate(D["uids"])}
    bld = E.Builder(tok, reader)
    seqs, id_mismatch = [], 0
    for u in sel:
        ex = items[u]
        ids = LG.direct_prompt_ids(tok, ex)
        id_mismatch += (ids + reader.paren) != bld.letter_seq(ex)["ids"]
        seqs.append({"ids": ids, "out_start": len(ids), "out_end": len(ids), "labels": ex["labels"]})
    out = LG.score_batch(model, reader, seqs, want_latent=False, want_toklp=False)
    d_par = 0.0
    for u, r in zip(sel, out):
        n = len(items[u]["labels"])
        d_par = max(d_par, float(np.abs(r["logp"] - D["letter_logp"][pos[u], :n]).max()))
    del D
    rep["parity_max_abs_dlogp"] = d_par; rep["parity_ids_mismatch"] = int(id_mismatch)
    # ---- CoT-shaped sequences: prompt + some tokens + trigger
    cot_seqs = []
    for j, u in enumerate(sel[::max(1, len(sel) // 8)][:8]):
        ex = items[u]; du = plan["demos"][u][0]; dex = items[du]
        p = LG.cot_prompt_ids(tok, ex, dex, E.LET[dex["gold"]], "a" if j % 2 else "b")
        body = tok(f"Step {j}: we look at the options carefully.\n" * (1 + 3 * j), add_special_tokens=False).input_ids
        trig = tok(C["_trigger"](ex["labels"]), add_special_tokens=False).input_ids
        cot_seqs.append({"ids": p + body + trig, "out_start": len(p), "out_end": len(p) + len(body), "labels": ex["labels"]})
    mine = LG.score_batch(model, reader, cot_seqs)
    ref = G.score_and_pool(model, reader, cot_seqs)
    d_mp, d_ml = 0.0, 0.0
    for a_, (pr, mass, pooled) in zip(mine, ref):
        d_mp = max(d_mp, max(abs(a_["probs"][L] - pr[L]) for L in pr))
        d_ml = max(d_ml, float((a_["pooled"].float() - pooled.float()).abs().max() / (pooled.float().abs().max() + 1e-6)))
    rep["mirror_max_abs_dprob"] = d_mp; rep["mirror_max_rel_dlatent"] = d_ml
    L_, d_ = model.config.num_hidden_layers, model.config.hidden_size
    rep["latent_shape"] = list(mine[0]["pooled"].shape); rep["latent_expected"] = [L_, d_]
    # ---- batched vs single
    d_b, d_bl, d_bt = 0.0, 0.0, 0.0
    for s, a_ in zip(cot_seqs, mine):
        o = LG.score_batch(model, reader, [s])[0]
        d_b = max(d_b, float(np.abs(o["logp"] - a_["logp"]).max()))
        d_bl = max(d_bl, float((o["pooled"].float() - a_["pooled"].float()).abs().max() / (o["pooled"].float().abs().max() + 1e-6)))
        d_bt = max(d_bt, abs(o["mean_lp"] - a_["mean_lp"]))
    rep["batched_max_abs_dlogp"] = d_b; rep["batched_max_rel_dlatent"] = d_bl; rep["batched_max_abs_dmean_tok_lp"] = d_bt
    # ---- padded vs unpadded greedy
    prompts = [s["ids"][:s["out_start"]] for s in cot_seqs]
    labs = [s["labels"] for s in cot_seqs]
    rb, _ = LG.generate_batch(model, tok, prompts, labs, 48, stop, seed=0, greedy=True)
    g_eq, ties = 0, []
    for i, p in enumerate(prompts):
        r1, _ = LG.generate_batch(model, tok, [p], [labs[i]], 48, stop, seed=0, greedy=True)
        a1, b1 = r1[0]["gen"], rb[i]["gen"]
        if a1 == b1:
            g_eq += 1; continue
        j = next((q for q in range(min(len(a1), len(b1))) if a1[q] != b1[q]), min(len(a1), len(b1)))
        with torch.inference_mode():
            lg = model(input_ids=torch.tensor([p + a1[:j]], device=model.device)).logits[0, -1].float()
        top = torch.topk(lg, 2).values
        ties.append({"row": i, "pos": j, "gap": float(top[0] - top[1])})
    rep["greedy_identical"] = f"{g_eq}/{len(prompts)}"; rep["greedy_divergences"] = ties
    greedy_ok = all(t["gap"] < 1e-3 for t in ties)
    # ---- sampled generation: processors, repetition penalty, stopping on the real model
    rs, procs = LG.generate_batch(model, tok, prompts, labs, 192, stop, seed=123)
    rep["snapshot_repetition_penalty"] = model.generation_config.repetition_penalty
    rep["sampled_processors"] = procs
    rep["sampled_reasons"] = [r["reason"] for r in rs]; rep["sampled_n_steps"] = [r["n_steps"] for r in rs]
    rep["sampled_stated"] = [r["stated_stop"] for r in rs]
    stop_ok = all((r["reason"] != "cap" or r["n_steps"] == 192) and (r["reason"] != "answer" or r["stated_stop"])
                  for r in rs)
    rp_ok = "RepetitionPenaltyLogitsProcessor" not in procs and set(procs) <= LG.ALLOWED_PROCESSORS
    rep["checks"] = {"reader": bool(rd_ok), "parity": d_par < 1e-3 and id_mismatch == 0,
                     "mirror": d_mp < 1e-4 and d_ml < 1e-3, "batched": d_b < 1e-3 and d_bl < 1e-3 and d_bt < 1e-3,
                     "greedy": bool(greedy_ok), "rp": bool(rp_ok),
                     "latent": rep["latent_shape"] == [L_, d_], "stopping": bool(stop_ok)}
    rep["GPU_PASS"] = all(rep["checks"].values())
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen05", "qwen15", "qwen3"], default=None)
    ap.add_argument("--cpu_tests", action="store_true", help="only the CPU tests (stopping criteria, tiny generate)")
    ap.add_argument("--out", default=os.path.join(Q.RES, "checks"))
    a = ap.parse_args()
    Q.guard_test_gold()
    os.makedirs(a.out, exist_ok=True)
    M = Q.models()
    m = a.model or "qwen15"
    t0 = time.time()
    rep = {"started": time.strftime("%F %T"), "cpu": cpu_tests(M[m]["id"], M[m]["rev"])}
    ok = rep["cpu"]["CPU_PASS"]
    if not a.cpu_tests:
        assert a.model, "--model is required for the GPU checks"
        rep["gpu"] = gpu_checks(a.model)
        ok = ok and rep["gpu"]["GPU_PASS"]
    rep["PASS"] = bool(ok); rep["wall_s"] = time.time() - t0
    fn = os.path.join(a.out, ("cpu_tests" if a.cpu_tests else a.model) + ".json")
    json.dump(rep, open(fn, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps({k: (v.get("checks", v.get("CPU_PASS")) if isinstance(v, dict) else v) for k, v in rep.items()},
                     default=str, indent=1))
    print("PASS" if ok else "FAIL", fn, flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
