"""
LTO on CodeMMLU, stage 1: sample reasoning trajectories and record their latent thoughts.

Follows Latent Thinking Optimization (Du, Dong & Ning, ICLR 2026, arXiv 2509.26314),
"Application to general LLMs" (Sec. 4) and Appendix G.2:
  * latent thought of a sample = the hidden states of ALL layers, each mean-pooled over the
    tokens of the model's output y (Appendix E, Table A1: mean over all tokens is best);
    layer l is treated as thinking step l.
  * diversity across samples: a different random in-context demonstration (question + answer)
    is prepended to the question for every sample (Appendix G.2).
Documented deviations (see lto/README.md):
  * D1  CodeMMLU has only a test split, so demonstrations come from held-out CodeMMLU
        questions of the same subset that are never scored.
  * D2  decoding is sampled at T=0.7 (self-consistency, Wang et al. 2203.11171, the paper's
        majority-voting baseline) on top of the random demonstration.
  * D3  the final letter is read with Kojima et al. (2205.11916) stage-2 answer extraction:
        "Therefore, among A through X, the answer is" appended after the model's output and the
        letter scored as a continuation, P(L) = P(" L") + P(" (") * P("L" | " ("). This always
        yields a letter, even when the reasoning is cut off by the token cap.

Prompts, CodeMMLU templates and the CodeMMLU parser are loaded from src_v4/ (single source of
truth with the notebook). Everything is batched (12x faster than batch-1 decoding on the P6000)
and runs in fp32 (fp16 is no faster on Pascal and is numerically riskier).
"""
import argparse, json, math, os, random, sys, time, zlib
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------- notebook cells
def load_cells():
    """Execute the notebook cells we reuse (setup, metrics, data/prompt/answer code) into a namespace."""
    ns = {"__name__": "src_v4"}
    for f in ("03_setup.py", "05_metrics.py"):
        exec(compile(open(os.path.join(REPO, "src_v4", f)).read(), f, "exec"), ns)
    ns["COMPACT_CFG"] = {"max_prompt_chars": 6000}
    ns["ANSWER_STYLE"] = "codemmlu_zeroshot"
    for f in ("07_data.py", "08_model.py"):
        exec(compile(open(os.path.join(REPO, "src_v4", f)).read(), f, "exec"), ns)
    return ns

C = None   # filled in main()/init()

def init(dtype=torch.float32):
    global C
    if C is None:
        C = load_cells()
    C["DTYPE"] = dtype
    return C

def user_prompt(ex, style):
    """CodeMMLU verbatim template; style = 'codemmlu_cot' (Let's think step by step) or 'codemmlu_zeroshot'."""
    C["ANSWER_STYLE"] = style
    try:
        return C["codemmlu_user"](ex)
    finally:
        C["ANSWER_STYLE"] = "codemmlu_zeroshot"

def chat(tok, turns):
    """turns: list of (role, text). Returns the chat-formatted string ending with the assistant header."""
    msgs = [{"role": r, "content": t} for r, t in turns]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

# ---------------------------------------------------------------------------- data
def load_subset(subset, n_eval, n_demo_pool, seed=0):
    """Same seeded order as the notebook's load_examples: the first n_eval rows are scored;
    the next n_demo_pool rows are the demonstration pool (never scored)."""
    from datasets import load_dataset
    ds = load_dataset(C["HF_CODEMMLU"], subset, split="test")
    rng = random.Random(f"{seed}|{subset}")
    order = list(range(len(ds))); rng.shuffle(order)
    ev = [C["_check_example"](C["_norm_example"](subset, ds[i])) for i in order[:n_eval]]
    pool = [C["_check_example"](C["_norm_example"](subset, ds[i])) for i in order[n_eval:n_eval + n_demo_pool]]
    return ev, pool

def cot_prompt(tok, ex, demo):
    """One-shot chat prompt: demo question -> its gold answer, then the target question with the
    CodeMMLU chain-of-thought template ("Answer: Let's think step by step.")."""
    turns = []
    if demo is not None:
        turns += [("user", user_prompt(demo, "codemmlu_zeroshot")),
                  ("assistant", f"The answer is ({demo['answer']}).")]
    turns.append(("user", user_prompt(ex, "codemmlu_cot")))
    return chat(tok, turns)

def direct_prompt(tok, ex):
    """CodeMMLU zero-shot template, assistant turn prefilled with 'The answer is' (no generation)."""
    return chat(tok, [("user", user_prompt(ex, "codemmlu_zeroshot"))]) + C["DIRECT_PREFILL"]

# ---------------------------------------------------------------------------- letter scoring
class LetterReader:
    """Batched version of src_v4 letter_scores for tokenizers where " (L" = [" (", "L"]."""
    def __init__(self, tok):
        self.tok = tok
        self.paren = tok.encode(" (", add_special_tokens=False)
        assert len(self.paren) == 1, "' (' must be one token"
        self.sp, self.bare = {}, {}
        for L in C["LETTERS"][:10]:
            a = tok.encode(" " + L, add_special_tokens=False)
            b = tok.encode(" (" + L, add_special_tokens=False)
            c = tok.encode(L, add_special_tokens=False)
            assert len(a) == 1 and b == self.paren + c and len(c) == 1, f"letter {L} tokenises unexpectedly"
            self.sp[L], self.bare[L] = a[0], c[0]

    def probs(self, logp1, logp2, labels):
        """logp1: log-probs after the trigger; logp2: log-probs after trigger + ' ('."""
        raw = np.array([math.exp(float(logp1[self.sp[L]])) +
                        math.exp(float(logp1[self.paren[0]]) + float(logp2[self.bare[L]])) for L in labels])
        mass = float(raw.sum())
        p = raw / mass if mass > 0 else np.full(len(labels), 1 / len(labels))
        return {L: float(x) for L, x in zip(labels, p)}, mass

# ---------------------------------------------------------------------------- model passes
@torch.inference_mode()
def generate(model, tok, prompts_ids, max_new, temperature, stop_ids, seed):
    """Left-padded batched sampling. Returns (gen_ids list, hit_cap list)."""
    torch.manual_seed(seed)
    P = max(len(p) for p in prompts_ids)
    pad = tok.pad_token_id
    ids = torch.full((len(prompts_ids), P), pad, dtype=torch.long)
    att = torch.zeros((len(prompts_ids), P), dtype=torch.long)
    for i, p in enumerate(prompts_ids):
        ids[i, P - len(p):] = torch.tensor(p); att[i, P - len(p):] = 1
    kw = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) if temperature > 0 else dict(do_sample=False)
    out = model.generate(input_ids=ids.to(model.device), attention_mask=att.to(model.device),
                         max_new_tokens=max_new, pad_token_id=pad, eos_token_id=sorted(stop_ids), **kw)
    gens, caps = [], []
    for row in out[:, P:].tolist():
        cut = next((j for j, t in enumerate(row) if t in stop_ids), None)
        gens.append(row[:cut] if cut is not None else row)
        caps.append(cut is None)
    return gens, caps

@torch.inference_mode()
def score_and_pool(model, reader, seqs):
    """seqs: list of dicts with ids (prompt + output + trigger), out_start, out_end, labels.
    One right-padded forward pass (+ the ' (' token) gives, per sequence:
      * the stage-2 letter distribution (logits at the last trigger token and at ' (')
      * the latent thought: every layer's hidden state mean-pooled over the output tokens
        [out_start, out_end); if the output is empty, the last prompt token's state.
    Returns list of (probs, mass, pooled [L, d] float16)."""
    dev = model.device
    full = [s["ids"] + reader.paren for s in seqs]
    S = max(len(f) for f in full)
    ids = torch.full((len(full), S), reader.tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(full), S), dtype=torch.long)
    for i, f in enumerate(full):
        ids[i, :len(f)] = torch.tensor(f); att[i, :len(f)] = 1
    out = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True)
    hs = out.hidden_states                                     # L+1 tensors [B, S, d]; [0] = embeddings
    res = []
    for i, s in enumerate(seqs):
        n = len(full[i])
        h_last = out.last_hidden_state[i, [n - 2, n - 1]]       # last trigger token, ' ('
        lp = torch.log_softmax(model.lm_head(h_last).float(), -1).cpu()
        probs, mass = reader.probs(lp[0], lp[1], s["labels"])
        a, b = (s["out_start"], s["out_end"]) if s["out_end"] > s["out_start"] else (s["out_start"] - 1, s["out_start"])
        pooled = torch.stack([hs[l][i, a:b].float().mean(0) for l in range(1, len(hs))]).half().cpu()
        res.append((probs, mass, pooled))
    del out, hs
    return res

def batches(items, length, budget, max_bs):
    """Group items (sorted by length) so that batch_size * max_length <= budget."""
    items = sorted(items, key=length)
    cur = []
    for it in items:
        if cur and (len(cur) + 1) * length(it) > budget or len(cur) >= max_bs:
            yield cur; cur = []
        cur.append(it)
    if cur: yield cur

# ---------------------------------------------------------------------------- main
def run(args):
    init(torch.float32)
    from transformers import AutoTokenizer, AutoModelForCausalLM
    spec = C["MODELS"][args.model]
    tok = AutoTokenizer.from_pretrained(spec["id"])
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32,
                                                 attn_implementation="sdpa").to("cuda").eval()
    stop_ids = C["stop_token_ids"](tok, model)
    reader = LetterReader(tok)
    out_dir = os.path.join(args.out, f"{spec['short']}__n{args.n_eval}_k{args.k}")
    os.makedirs(out_dir, exist_ok=True)
    meta = {"model": spec["id"], "dtype": "float32", "subsets": args.subsets, "n_eval": args.n_eval,
            "k_samples": args.k, "max_new_tokens": args.max_new, "temperature": args.temperature,
            "demo_pool": args.demo_pool, "seed": args.seed, "codemmlu_commit": C["CODEMMLU_COMMIT"],
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "latent": "hidden states of layers 1..L, mean-pooled over output tokens (LTO App. E/G.2)",
            "answer": "Kojima stage-2 trigger; P(L)=P(' L')+P(' (')P('L'|' (') over the item's labels",
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)

    for subset in args.subsets:
        f_rows = os.path.join(out_dir, f"{subset}.samples.jsonl")
        f_feat = os.path.join(out_dir, f"{subset}.latents.pt")
        if os.path.exists(f_rows) and os.path.exists(f_feat) and not args.overwrite:
            print(f"[{subset}] done already, skipping"); continue
        t0 = time.time()
        ev, pool = load_subset(subset, args.n_eval, args.demo_pool, args.seed)
        rng = random.Random(f"{args.seed}|demo|{subset}")
        # ---- direct zero-shot answer (CodeMMLU-style baseline, one forward pass per question)
        direct = {}
        d_items = []
        for ex in ev:
            p = tok(direct_prompt(tok, ex), add_special_tokens=False).input_ids
            d_items.append({"uid": ex["uid"], "ids": p, "out_start": len(p), "out_end": len(p), "labels": ex["labels"]})
        for bt in batches(d_items, lambda s: len(s["ids"]), args.fwd_budget, 64):
            for s, (pr, m, _) in zip(bt, score_and_pool(model, reader, bt)):
                direct[s["uid"]] = (pr, m)
        # ---- k sampled CoT trajectories per question, each with its own random demonstration
        items = []
        for ex in ev:
            for k in range(args.k):
                demo = rng.choice(pool) if pool else None
                ids = tok(cot_prompt(tok, ex, demo), add_special_tokens=False).input_ids
                items.append({"ex": ex, "k": k, "demo_uid": demo["uid"] if demo else None, "prompt_ids": ids})
        rows, feats = [], []
        bi = 0
        for bt in batches(items, lambda it: len(it["prompt_ids"]) + args.max_new, args.gen_budget, args.max_bs):
            gens, caps = generate(model, tok, [it["prompt_ids"] for it in bt], args.max_new, args.temperature,
                                  stop_ids, seed=zlib.crc32(f"{args.seed}|{subset}|{bi}".encode())); bi += 1
            seqs = []
            for it, g in zip(bt, gens):
                trig = tok(C["_trigger"](it["ex"]["labels"]), add_special_tokens=False).input_ids
                P = len(it["prompt_ids"])
                seqs.append({"ids": it["prompt_ids"] + g + trig, "out_start": P, "out_end": P + len(g),
                             "labels": it["ex"]["labels"]})
            scored = []
            for sb in batches(list(range(len(seqs))), lambda j: len(seqs[j]["ids"]), args.fwd_budget, 64):
                for j, r in zip(sb, score_and_pool(model, reader, [seqs[j] for j in sb])):
                    scored.append((j, r))
            scored = dict(scored)
            for j, (it, g, cap) in enumerate(zip(bt, gens, caps)):
                probs, mass, pooled = scored[j]
                ex = it["ex"]; text = tok.decode(g, skip_special_tokens=True)
                pred = max(probs, key=probs.get)
                pc = C["cm_parse"](C["cm_truncate"](text)); pc = pc.upper() if pc else None
                dp, dm = direct[ex["uid"]]
                rows.append({"uid": ex["uid"], "subset": subset, "k": it["k"], "gold": ex["answer"],
                             "labels": "".join(ex["labels"]), "demo_uid": it["demo_uid"],
                             "pred": pred, "correct": pred == ex["answer"], "conf": probs[pred],
                             "probs": probs, "letter_mass": mass,
                             "pred_codemmlu": pc if pc in ex["labels"] else None,
                             "gen_len": len(g), "hit_cap": cap, "prompt_len": len(it["prompt_ids"]),
                             "direct_pred": max(dp, key=dp.get), "direct_probs": dp, "direct_letter_mass": dm,
                             "text": text})
                feats.append(pooled)
            torch.cuda.empty_cache()
        order = sorted(range(len(rows)), key=lambda i: (rows[i]["uid"], rows[i]["k"]))
        rows = [rows[i] for i in order]; feats = torch.stack([feats[i] for i in order])
        with open(f_rows, "w") as fh:
            for r in rows: fh.write(json.dumps(r) + "\n")
        torch.save(feats, f_feat)
        acc = np.mean([r["correct"] for r in rows]); cap = np.mean([r["hit_cap"] for r in rows])
        dacc = np.mean([direct[e["uid"]][0][e["answer"]] == max(direct[e["uid"]][0].values()) for e in ev])
        print(f"[{subset}] {len(ev)} q x {args.k} = {len(rows)} samples in {time.time()-t0:.0f}s | "
              f"CoT acc {acc:.3f} | direct acc {dacc:.3f} | hit cap {cap:.2f} | "
              f"median len {np.median([r['gen_len'] for r in rows]):.0f}", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)
    return out_dir

def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama3.2-1b")
    ap.add_argument("--subsets", nargs="+", default=["software_principles", "dbms_sql", "others", "programming_syntax",
                    "api_frameworks", "code_completion", "fill_in_the_middle", "code_repair", "execution_prediction"])
    ap.add_argument("--n_eval", type=int, default=40, help="scored questions per subset")
    ap.add_argument("--k", type=int, default=16, help="sampled trajectories per question")
    ap.add_argument("--max_new", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--demo_pool", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gen_budget", type=int, default=40000, help="batch_size * (prompt+max_new) token budget")
    ap.add_argument("--fwd_budget", type=int, default=12000, help="token budget of the scoring forward pass")
    ap.add_argument("--max_bs", type=int, default=48)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "lto"))
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)

if __name__ == "__main__":
    print("output ->", run(parse()))
