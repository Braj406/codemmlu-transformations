"""GPU feature extractor for the boost protocol (reports/09_boost_protocol.md, section 3).

  python boost/extract.py --model {qwen05,qwen15,qwen3,llama1b}
                          --view {direct,rot,knn,knnrand,kshot,cf,cloze,choicesonly,official}
                          --part {trainx,test,rotsub,testsub,dev,pilot,mmlu_cs}
                          [--tag base] [--adapter DIR] [--no_hidden] [--limit N] [--n_per_subset K]
                          [--token_budget N] [--max_bs 64] [--out ROOT]

Output: <ROOT>/<model>/<tag>/<view>_<part>.pt  (ROOT default results/boost), a dict of numpy arrays in split
uid order (torch.load(..., weights_only=False)). Shards (contiguous 512-uid chunks in split order) live in
<ROOT>/<model>/<tag>/shards/ and are skipped when present (resumable). --limit N / --n_per_subset K draw ONLY
from TRAIN_X fold 0 (development; TEST is never touched by a limited run).

Prompt = verbatim CodeMMLU zero-shot template (src_v4 via lto/lto_generate), chat format, assistant prefill
"The answer is", then the " (" token appended. a = n-2 (last prefill token), p = n-1 (" (").
Readout P(L) = P(" L" | a) + P(" (" | a) * P("L" | p), normalised over the item's valid letters.
Features are captured with forward hooks (embedding, every decoder layer, final norm); never output_hidden_states.
"""
import argparse, hashlib, json, math, os, random, re, sys, time
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lto"))
import lto_generate as G   # noqa: E402  (lto/ is imported, never modified)

RES = os.path.join(REPO, "results", "boost")
MODELS = {
    "qwen05": {"id": "Qwen/Qwen2.5-Coder-0.5B-Instruct", "rev": "ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
               "layers": [6, 12, 15, 18, 21, 24], "budget": 16384},
    "qwen15": {"id": "Qwen/Qwen2.5-Coder-1.5B-Instruct", "rev": "2e1fd397ee46e1388853d2af2c993145b0f1098a",
               "layers": [7, 14, 18, 21, 24, 28], "budget": 16384},
    "qwen3": {"id": "Qwen/Qwen2.5-Coder-3B-Instruct", "rev": "488639f1ff808d1d3d0ba301aef8c11461451ec5",
              "layers": [9, 18, 22, 27, 32, 36], "budget": 8192},
    "llama1b": {"id": "meta-llama/Llama-3.2-1B-Instruct", "rev": "9213176726f574b556790deb65791e0c5aa438b6",
                "layers": [4, 8, 10, 12, 14, 16], "budget": 16384},
}
LET = "ABCDEFGHIJ"
SHARD = 512
CAP = 2048
CAP_DEMO = 3072
MMLU_CS = ["college_computer_science", "high_school_computer_science", "computer_security", "machine_learning"]
C = None


def sha256_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ============================================================================ data
def load_split():
    return json.load(open(os.path.join(RES, "split_v1.json")))


def strip_choices(choices):
    """Deviation D-WS (added 2026-12-15, before any TEST number): remove TRAILING whitespace from every option.
    In CodeMMLU code_repair (57/57 TRAIN items), code_completion (73/73 that have one) and fill_in_the_middle
    (10/10) the single option with trailing whitespace is always gold, and the verbatim prompt renders it as a
    blank line. Trailing whitespace carries no code meaning; leading whitespace / indentation is NOT touched."""
    return [str(c).rstrip() for c in choices]


def load_items(split):
    """All CodeMMLU items keyed by uid (normalised as src_v4). Gold index for TRAIN items only (-1 otherwise)."""
    from datasets import load_dataset
    out = {}
    for sub in split["subsets"]:
        for row in load_dataset(C["HF_CODEMMLU"], sub, split="test"):
            ex = C["_norm_example"](sub, row)
            ex["choices"] = strip_choices(ex["choices"])   # deviation D-WS (protocol 09): see strip_choices
            info = split["items"].get(ex["uid"])
            if info is None:
                continue
            ex["gold"] = LET.index(ex["answer"]) if info["part"] == "train" else -1
            del ex["answer"]           # blinding: test gold never travels further than this line
            out[ex["uid"]] = ex
    return out


def load_mmlu_cs():
    from datasets import load_dataset
    items, gold = [], {}
    for subj in MMLU_CS:
        for k, row in enumerate(load_dataset("cais/mmlu", subj, split="test")):
            uid = f"mmlu_cs/{subj}/{k}"
            ch = [str(c) for c in row["choices"]]
            items.append({"uid": uid, "subset": "others", "src_subset": subj, "task_id": str(k),
                          "question": row["question"], "choices": ch, "labels": list(LET[:len(ch)]),
                          "problem_description": "", "gold": -1})
            gold[uid] = int(row["answer"])
    json.dump(gold, open(os.path.join(RES, "gold_mmlu_cs.json"), "w"))
    return items


def part_uids(split, part, limit=None, n_per_subset=None):
    it = split["items"]
    order = list(it.keys())          # split order
    if limit or n_per_subset:
        pool = [u for u in order if it[u]["train_x"] and it[u]["fold"] == 0]
        if part == "dev":    # gate 2 (2026-12-15): a limited --part dev run draws from lora_dev (= E) items only
            pool = [u for u in pool if it[u]["lora_dev"]]
        if n_per_subset:
            cnt, sel = {}, []
            for u in pool:
                s = it[u]["subset"]
                if cnt.get(s, 0) < n_per_subset:
                    sel.append(u); cnt[s] = cnt.get(s, 0) + 1
            pool = sel
        return pool[:limit] if limit else pool
    f = {"trainx": lambda d: d["train_x"], "test": lambda d: d["part"] == "test", "rotsub": lambda d: d["rotsub"],
         "testsub": lambda d: d["testsub"], "dev": lambda d: d["lora_dev"],
         "pilot": lambda d: d["train_x"] and d["fold"] == 0}[part]
    u = [u for u in order if f(it[u])]
    return u[:200] if part == "pilot" else u


# ============================================================================ prompts
def rotated(ex, s):
    """Displayed position p shows original option (p+s) mod n."""
    n = len(ex["choices"])
    e = dict(ex); e["choices"] = [ex["choices"][(p + s) % n] for p in range(n)]
    return e


def user_text(ex, question=None):
    q = ex["question"] if question is None else question
    e = dict(ex); e["question"] = q
    return G.user_prompt(e, "codemmlu_zeroshot")


class Builder:
    """Builds token sequences (with char offsets) for the letter-readout views."""

    def __init__(self, tok, reader):
        self.tok, self.reader = tok, reader
        self.prefill = C["DIRECT_PREFILL"]

    def chat_str(self, turns):
        return G.chat(self.tok, turns) + self.prefill

    def encode(self, s):
        enc = self.tok(s, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], enc["offset_mapping"]

    def letter_seq(self, ex, demos=(), cap=CAP, question=None, want_opt=False, want_span=False):
        """demos: list of (demo_ex_rotated, gold_letter). Returns dict(ids, a, p, truncated, opt ends, span)."""
        turns = []
        for d, g in demos:
            turns += [("user", user_text(d)), ("assistant", f"The answer is ({g}).")]
        q = ex["question"]
        trunc = 0
        while True:
            user = user_text(ex, q)
            s = self.chat_str(turns + [("user", user)])
            ids, offs = self.encode(s)
            if len(ids) + 1 <= cap or len(q) == 0:
                break
            over = len(ids) + 1 - cap
            q = q[:max(0, len(q) - max(16, int(over * 2.5)))]          # cut the question tail, keep choices
            trunc = 1
        ids = ids + self.reader.paren
        n = len(ids)
        out = {"ids": ids, "a": n - 2, "p": n - 1, "truncated": trunc, "chat": s}
        if want_opt or want_span:
            u0 = s.rindex(user)
            starts = np.array([o[0] for o in offs]); ends = np.array([o[1] for o in offs])
            tok_at = lambda c: int(np.searchsorted(ends, c, side="right"))   # token whose span contains char c
            if want_span:
                out["span"] = (tok_at(u0), tok_at(u0 + len(user) - 1) + 1)
            if want_opt:
                B = C["_fmt_choices"](ex["labels"], ex["choices"])
                b0 = u0 + user.rindex(B)
                st, en, sp, ok = [], [], [], True
                off = 0
                for L, c in zip(ex["labels"], ex["choices"]):
                    sj = b0 + off
                    body = f"({L}) {c.rstrip()}"
                    ej = sj + len(body)
                    st_t = tok_at(sj)
                    en_t = tok_at(sj + 2) if c.strip() == "" else tok_at(ej - 1)
                    st.append(st_t); en.append(en_t); sp.append(int(ends[en_t] > (sj + 2 + 1 if c.strip() == "" else ej)))
                    off += len(f"({L}) {c}") + 1
                for j in range(len(st)):
                    nxt = st[j + 1] if j + 1 < len(st) else n - 2
                    if not (st[j] < en[j] < nxt):
                        ok = False
                out["opt_start"], out["opt_tok"], out["opt_spill"], out["opt_ok"] = st, en, sp, ok
        return out


# ============================================================================ model + hooks
class Hooks:
    """Forward hooks on the embedding, every decoder layer and the final norm. For each batch, gathers only
    rows at position a, p (and option-end tokens for the selected layers) and computes the logit lens there."""

    def __init__(self, model, sel_layers, lens_ids_a, lens_ids_p):
        self.m = model
        base = model.model
        self.L = model.config.num_hidden_layers
        self.sel = sel_layers
        self.ids_a = torch.tensor(lens_ids_a, device=model.device)
        self.ids_p = torch.tensor(lens_ids_p, device=model.device)
        self.active = False
        self.hs = [base.embed_tokens.register_forward_hook(self._mk(0))]
        for i, layer in enumerate(base.layers[:-1]):
            self.hs.append(layer.register_forward_hook(self._mk(i + 1)))
        self.hs.append(base.norm.register_forward_hook(self._mk(self.L)))

    def set(self, b_idx, pos_a, pos_p, ob, op, want_hidden):
        self.b, self.pa, self.pp, self.ob, self.op = b_idx, pos_a, pos_p, ob, op
        self.want_hidden = want_hidden
        B = len(b_idx)
        self.lens_a = torch.empty(B, self.L + 1, len(self.ids_a))
        self.lens_p = torch.empty(B, self.L + 1, len(self.ids_p))
        self.h_ans, self.h_par, self.h_opt = {}, {}, {}
        self.active = True

    def _mk(self, l):
        def hook(mod, inp, out):
            if not self.active:
                return
            h = out[0] if isinstance(out, tuple) else out
            ra, rp = h[self.b, self.pa], h[self.b, self.pp]
            x = torch.cat([ra, rp]).float()
            if l < self.L:
                self.active = False            # our own norm call must not re-trigger the norm hook
                try:
                    x = self.m.model.norm(x)
                finally:
                    self.active = True
            lp = torch.log_softmax(self.m.lm_head(x).float(), -1)
            B = ra.shape[0]
            self.lens_a[:, l] = lp[:B, self.ids_a].cpu()
            self.lens_p[:, l] = lp[B:, self.ids_p].cpu()
            if l == self.L:
                self.hL_a = ra.float().cpu()
            if self.want_hidden and l in self.sel:
                self.h_ans[l] = ra.half().cpu(); self.h_par[l] = rp.half().cpu()
                if self.ob is not None and len(self.ob):
                    self.h_opt[l] = h[self.ob, self.op].half().cpu()
        return hook


def load_model(name, adapter=None):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    spec = MODELS[name]
    tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw = dict(revision=spec["rev"], torch_dtype=torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(spec["id"], attn_implementation="sdpa", **kw)
    except Exception as e:      # noqa
        print("sdpa failed, falling back to eager:", e)
        model = AutoModelForCausalLM.from_pretrained(spec["id"], attn_implementation="eager", **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return tok, model.to("cuda").eval()


def pad_batch(seqs, pad_id, dev):
    S = max(len(s["ids"]) for s in seqs)
    ids = torch.full((len(seqs), S), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), S), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s["ids"])] = torch.tensor(s["ids"]); att[i, :len(s["ids"])] = 1
    return ids.to(dev), att.to(dev)


@torch.inference_mode()
def letter_forward(model, hooks, reader, seqs, want_hidden, want_mink, pad_id):
    """One right-padded forward. Returns per-seq dict of readouts (+ hidden rows, lens, min-k)."""
    dev = model.device
    ids, att = pad_batch(seqs, pad_id, dev)
    B = len(seqs)
    b = torch.arange(B, device=dev)
    pa = torch.tensor([s["a"] for s in seqs], device=dev); pp = torch.tensor([s["p"] for s in seqs], device=dev)
    ob = op = None
    if want_hidden and "opt_tok" in seqs[0]:
        ob = torch.tensor([i for i, s in enumerate(seqs) for _ in s["opt_tok"]], dtype=torch.long, device=dev)
        op = torch.tensor([t for s in seqs for t in s["opt_tok"]], dtype=torch.long, device=dev)
    hooks.set(b, pa, pp, ob, op, want_hidden)
    try:
        out = model.model(input_ids=ids, attention_mask=att)
    finally:
        hooks.active = False
    last = out.last_hidden_state
    res = []
    nA = len(hooks.ids_a) - 1
    for i, s in enumerate(seqs):
        la, lpp = hooks.lens_a[i, -1], hooks.lens_p[i, -1]       # layer L lens == the readout
        r = {"lp_sp": la[:nA].numpy().astype(np.float32), "lp_paren": float(la[nA]),
             "lp_bare": lpp.numpy().astype(np.float32), "lens_a": hooks.lens_a[i].numpy(),
             "lens_p": hooks.lens_p[i].numpy()}
        if want_hidden:
            r["h_ans"] = torch.stack([hooks.h_ans[l][i] for l in hooks.sel]).numpy()
            r["h_par"] = torch.stack([hooks.h_par[l][i] for l in hooks.sel]).numpy()
            if ob is not None:
                m = (ob == i).cpu()
                r["h_opt"] = torch.stack([hooks.h_opt[l][m] for l in hooks.sel], 1).numpy()
        if want_mink:
            s0, s1 = s["span"]
            tgt = torch.tensor(s["ids"][s0 + 1:s1], device=dev)
            vals = []
            for c0 in range(s0, s1 - 1, 256):
                c1 = min(c0 + 256, s1 - 1)
                lp = torch.log_softmax(model.lm_head(last[i, c0:c1]).float(), -1)
                vals.append(lp.gather(1, tgt[c0 - s0:c1 - s0, None])[:, 0])
            v = torch.cat(vals).cpu().numpy()
            k = max(1, int(math.ceil(0.2 * len(v))))
            r["mink20"] = float(np.sort(v)[:k].mean()); r["mean_tok_lp"] = float(v.mean())
        r["_last_a"] = last[i, s["a"]].float().cpu(); r["_hookL_a"] = hooks.hL_a[i]      # for pilot check (f); dropped before saving
        res.append(r)
    return res


def readout(r, n_opt):
    """letter_logp (normalised over valid letters), letter_mass, from lp_sp / lp_paren / lp_bare."""
    raw = np.logaddexp(r["lp_sp"][:n_opt].astype(np.float64), r["lp_paren"] + r["lp_bare"][:n_opt].astype(np.float64))
    lz = np.logaddexp.reduce(raw)
    out = np.full(10, -np.inf, np.float32); out[:n_opt] = raw - lz
    mass = float(np.exp(r["lp_paren"]) + np.exp(r["lp_sp"][:n_opt].astype(np.float64)).sum())
    return out, mass


def batches(idx, length, budget, max_bs):
    cur, mx = [], 0
    for j in sorted(idx, key=length):
        L = length(j)
        if cur and ((len(cur) + 1) * max(mx, L) > budget or len(cur) >= max_bs):
            yield cur; cur, mx = [], 0
        cur.append(j); mx = max(mx, L)
    if cur:
        yield cur


# ============================================================================ views
def run_letter_shard(ctx, exs, view, demos_map=None):
    """direct / choicesonly / cf / mmlu_cs / knn* / rot. Returns dict of arrays for this shard."""
    bld, model, hooks, reader, tok, a = ctx["bld"], ctx["model"], ctx["hooks"], ctx["reader"], ctx["tok"], ctx["args"]
    hidden = view == "direct" and not a.no_hidden
    mink = view == "direct"
    cap = CAP_DEMO if view in ("knn", "knnrand", "kshot") else CAP
    budget = ctx["budget"] // (2 if cap == CAP_DEMO else 1)
    seqs = []                     # (item index, shift, seq)
    for i, ex in enumerate(exs):
        if view == "rot":
            n = len(ex["choices"])
            if ex.get("refers_letters") or n == 1:
                continue
            for s in range(1, n):
                seqs.append((i, s, bld.letter_seq(rotated(ex, s))))
        elif view == "choicesonly":
            seqs.append((i, 0, bld.letter_seq(ex, question="")))
        elif view in ("knn", "knnrand", "kshot"):
            seqs.append((i, 0, bld.letter_seq(ex, demos=demos_map[ex["uid"]]["demos"], cap=cap)))
        else:
            seqs.append((i, 0, bld.letter_seq(ex, want_opt=hidden, want_span=mink)))
    res = [None] * len(seqs)
    t0, ntok = time.time(), 0
    for bt in batches(range(len(seqs)), lambda j: len(seqs[j][2]["ids"]), budget, a.max_bs):
        out = letter_forward(model, hooks, reader, [seqs[j][2] for j in bt], hidden, mink, tok.pad_token_id)
        for j, r in zip(bt, out):
            res[j] = r
        ntok += sum(len(seqs[j][2]["ids"]) for j in bt)
    dt = time.time() - t0
    N = len(exs)
    n_opt = np.array([len(e["choices"]) for e in exs], np.int16)
    D = {"uids": [e["uid"] for e in exs], "subset": [e["subset"] for e in exs], "n_opt": n_opt,
         "gold": np.array([e["gold"] for e in exs], np.int16),
         "_stats": {"tokens": ntok, "seconds": dt, "n_seq": len(seqs)}}
    if view == "rot":
        D["rot_logp"] = np.full((N, 7, 10), np.nan, np.float32)
        D["rot_logp_disp"] = np.full((N, 7, 10), np.nan, np.float32)
        D["rot_mass"] = np.full((N, 7), np.nan, np.float32)
        D["prompt_len"] = np.array([e["prompt_len"] for e in exs], np.int32)
        for (i, s, q), r in zip(seqs, res):
            n = n_opt[i]
            lp, mass = readout(r, n)
            D["rot_logp_disp"][i, s] = lp
            orig = np.full(10, -np.inf, np.float32)
            for p in range(n):
                orig[(p + s) % n] = lp[p]
            D["rot_logp"][i, s] = orig; D["rot_mass"][i, s] = mass
        return D
    D["letter_logp"] = np.full((N, 10), -np.inf, np.float32)
    D["lp_sp"] = np.full((N, 10), -np.inf, np.float32); D["lp_bare"] = np.full((N, 10), -np.inf, np.float32)
    D["lp_paren"] = np.zeros(N, np.float32); D["letter_mass"] = np.zeros(N, np.float32)
    D["prompt_len"] = np.zeros(N, np.int32); D["truncated"] = np.zeros(N, np.uint8)
    for (i, s, q), r in zip(seqs, res):
        n = n_opt[i]
        D["letter_logp"][i], D["letter_mass"][i] = readout(r, n)
        D["lp_sp"][i, :n] = r["lp_sp"][:n]; D["lp_bare"][i, :n] = r["lp_bare"][:n]; D["lp_paren"][i] = r["lp_paren"]
        D["prompt_len"][i] = len(q["ids"]); D["truncated"][i] = q["truncated"]
    if view in ("knn", "knnrand", "kshot"):
        D["demo_uid"] = [demos_map[e["uid"]]["demo_uids"] for e in exs]
        D["demo_cos"] = np.array([demos_map[e["uid"]]["cos"] for e in exs], np.float32)
        D["demo_dropped"] = np.array([demos_map[e["uid"]]["dropped"] for e in exs], np.uint8)
    if view == "direct":
        D["lens_a"] = np.stack([r["lens_a"] for r in res]).astype(np.float16)
        D["lens_p"] = np.stack([r["lens_p"] for r in res]).astype(np.float16)
        D["mink20"] = np.array([r["mink20"] for r in res], np.float32)
        D["mean_tok_lp"] = np.array([r["mean_tok_lp"] for r in res], np.float32)
        if hidden:
            D["h_ans"] = np.stack([r["h_ans"] for r in res]); D["h_par"] = np.stack([r["h_par"] for r in res])
            D["h_opt"] = np.concatenate([r["h_opt"] for r in res])
            D["opt_ptr"] = np.concatenate([[0], np.cumsum(n_opt.astype(np.int64))])
            D["opt_tok"] = np.array([t for (_, _, q) in seqs for t in q["opt_tok"]], np.int32)
            D["opt_spill"] = np.array([t for (_, _, q) in seqs for t in q["opt_spill"]], np.uint8)
            D["opt_ok"] = np.array([q["opt_ok"] for (_, _, q) in seqs], np.uint8)
    ctx["_last_res"], ctx["_last_seqs"] = res, seqs       # pilot checks
    return D


@torch.inference_mode()
def run_cloze_shard(ctx, exs):
    """B8: user = CodeMMLU template with an EMPTY choices block; assistant 'The answer is:' + ' ' + option.
    Stores the sum / number of tokens / number of chars of the option continuation log-prob."""
    tok, model, a = ctx["tok"], ctx["model"], ctx["args"]
    seqs = []
    for i, ex in enumerate(exs):
        e = dict(ex); e["choices"] = []; e["labels"] = []
        user = G.user_prompt(e, "codemmlu_zeroshot")
        pre = G.chat(tok, [("user", user)]) + "The answer is:"
        pids = tok(pre, add_special_tokens=False).input_ids
        for j, c in enumerate(ex["choices"]):
            full = tok(pre + " " + c.rstrip(), add_special_tokens=False).input_ids
            cp = 0
            while cp < min(len(pids), len(full)) and pids[cp] == full[cp]:
                cp += 1
            full = full[:max(CAP, cp + 1)]
            seqs.append((i, j, full, cp, len(c.rstrip())))
    N = len(exs)
    D = {"uids": [e["uid"] for e in exs], "subset": [e["subset"] for e in exs],
         "n_opt": np.array([len(e["choices"]) for e in exs], np.int16), "gold": np.array([e["gold"] for e in exs], np.int16),
         "cloze_sum": np.full((N, 10), np.nan, np.float32), "cloze_ntok": np.zeros((N, 10), np.float32),
         "cloze_nchar": np.zeros((N, 10), np.float32)}
    t0, ntok = time.time(), 0
    for bt in batches(range(len(seqs)), lambda k: len(seqs[k][2]), ctx["budget"], a.max_bs):
        ids, att = pad_batch([{"ids": seqs[k][2]} for k in bt], tok.pad_token_id, model.device)
        last = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        for r, k in enumerate(bt):
            i, j, full, cp, nch = seqs[k]
            if cp >= len(full):
                D["cloze_sum"][i, j] = 0.0; continue
            lp = torch.log_softmax(model.lm_head(last[r, cp - 1:len(full) - 1]).float(), -1)
            v = lp.gather(1, torch.tensor(full[cp:], device=model.device)[:, None])[:, 0]
            D["cloze_sum"][i, j] = float(v.sum()); D["cloze_ntok"][i, j] = len(full) - cp; D["cloze_nchar"][i, j] = nch
        ntok += sum(len(seqs[k][2]) for k in bt)
    D["_stats"] = {"tokens": ntok, "seconds": time.time() - t0, "n_seq": len(seqs)}
    return D


def run_official_shard(ctx, exs):
    """B0r: CodeMMLU prompt (no prefill), greedy 256 tokens, CodeMMLU regex parser verbatim."""
    tok, model, a = ctx["tok"], ctx["model"], ctx["args"]
    stop = C["stop_token_ids"](tok, model)
    prompts = [tok(G.chat(tok, [("user", user_text(e))]), add_special_tokens=False).input_ids for e in exs]
    texts, preds = [None] * len(exs), np.full(len(exs), -1, np.int16)
    t0, ntok = time.time(), 0
    for bt in batches(range(len(exs)), lambda i: len(prompts[i]) + 256, ctx["budget"] * 2, a.max_bs):
        gens, _ = G.generate(model, tok, [prompts[i] for i in bt], 256, 0.0, stop, seed=0)
        for i, g in zip(bt, gens):
            t = tok.decode(g, skip_special_tokens=True); texts[i] = t
            pc = C["cm_parse"](C["cm_truncate"](t)); pc = pc.upper() if pc else None
            preds[i] = LET.index(pc) if pc and pc in exs[i]["labels"] else -1
            ntok += len(prompts[i]) + len(g)
    return {"uids": [e["uid"] for e in exs], "subset": [e["subset"] for e in exs],
            "n_opt": np.array([len(e["choices"]) for e in exs], np.int16), "gold": np.array([e["gold"] for e in exs], np.int16),
            "gen_text": texts, "pred_regex": preds, "_stats": {"tokens": ntok, "seconds": time.time() - t0, "n_seq": len(exs)}}


def cf_items(subsets):
    """B2-(iii): 3 content-free items per subset ('N/A', '', '[MASK]' as question and every choice; 4 options)."""
    out = []
    for s in subsets:
        for k, t in enumerate(["N/A", "", "[MASK]"]):
            out.append({"uid": f"cf/{s}/{k}", "subset": s, "task_id": f"cf{k}", "question": t, "choices": [t] * 4,
                        "labels": list("ABCD"), "problem_description": t, "gold": -1, "prompt_len": 0})
    return out


def demo_map(path, items, split):
    """Expected demo json: {target_uid: {"demos": [{"uid", "letter" (target letter for its gold) | "shift"}...],
    "cos": float, "dropped": 0|1}} (or a list "demo_uids" + "shifts"). Demo gold is read from the dataset."""
    raw = json.load(open(path))
    raw = raw.get("items", raw)
    out = {}
    for u, d in raw.items():
        dl = d.get("demos")
        if dl is None:
            dl = [{"uid": x, "shift": s} for x, s in zip(d.get("demo_uids", []), d.get("shifts", [0] * 99))]
        demos, duids = [], []
        for x in dl:
            dex = items[x["uid"]]
            assert split["items"][x["uid"]]["part"] == "train" and dex["gold"] >= 0
            n = len(dex["choices"])
            if "shift" in x:
                s = int(x["shift"])
            elif "letter" in x:
                s = (dex["gold"] - LET.index(x["letter"])) % n         # displayed p shows (p+s): gold at p = g - s
            else:
                s = 0
            if split["items"][x["uid"]]["refers_letters"]:
                s = 0
            demos.append((rotated(dex, s), LET[(dex["gold"] - s) % n])); duids.append(x["uid"])
        cos = d.get("cos", d.get("demo_cos", np.nan))
        out[u] = {"demos": demos, "demo_uids": duids, "cos": float(np.max(cos)) if np.size(cos) else np.nan,
                  "dropped": int(d.get("dropped", d.get("demo_dropped", 0)))}
    return out


# ============================================================================ merge / IO
CONCAT0 = {"h_opt", "opt_tok", "opt_spill"}


def merge(shards):
    D = {}
    for k in shards[0]:
        if k.startswith("_"):
            continue
        v = [s[k] for s in shards]
        if k == "opt_ptr":
            off, parts = 0, []
            for j, p in enumerate(v):
                parts.append(p[(0 if j == 0 else 1):] + off); off += p[-1]
            D[k] = np.concatenate(parts)
        elif isinstance(v[0], list):
            D[k] = [x for p in v for x in p]
        else:
            D[k] = np.concatenate(v)
    return D


def main():
    global C
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--view", default="direct",
                    choices=["direct", "rot", "knn", "knnrand", "kshot", "cf", "cloze", "choicesonly", "official"])
    ap.add_argument("--part", default="pilot", choices=["trainx", "test", "rotsub", "testsub", "dev", "pilot", "mmlu_cs"])
    ap.add_argument("--tag", default="base")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--no_hidden", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N TRAIN_X fold-0 items (dev only)")
    ap.add_argument("--n_per_subset", type=int, default=None, help="first K TRAIN_X fold-0 items per subset (dev only)")
    ap.add_argument("--token_budget", type=int, default=None)
    ap.add_argument("--max_bs", type=int, default=64)
    ap.add_argument("--out", default=RES, help="output root (default results/boost)")
    ap.add_argument("--demos", default=None, help="override the demo json path (knn/knnrand/kshot views)")
    ap.add_argument("--keep_shards", action="store_true", help="keep shard files after a successful merge")
    ap.add_argument("--pilot_checks", action="store_true", help="run the pilot asserts (auto for --part pilot)")
    a = ap.parse_args()
    C = G.init(torch.float32)
    t_start = time.time()
    split = load_split()
    p_split = os.path.join(RES, "split_v1.json")
    limited = bool(a.limit or a.n_per_subset)
    if limited:
        assert a.part in ("trainx", "pilot", "dev"), "--limit/--n_per_subset only on TRAIN_X fold 0"

    tok, model = load_model(a.model, a.adapter)
    reader = G.LetterReader(tok)
    spec = MODELS[a.model]
    L = model.config.num_hidden_layers
    assert spec["layers"][-1] == L
    ids_a = [reader.sp[x] for x in LET] + reader.paren
    ids_p = [reader.bare[x] for x in LET]
    hooks = Hooks(model, spec["layers"], ids_a, ids_p)
    budget = a.token_budget or spec["budget"]
    ctx = {"tok": tok, "model": model, "reader": reader, "hooks": hooks, "bld": Builder(tok, reader), "args": a,
           "budget": budget}

    if a.part == "mmlu_cs":
        exs = load_mmlu_cs()
        for e in exs:
            e["prompt_len"] = 0
    elif a.view == "cf":
        exs = cf_items(split["subsets"])
    else:
        items = load_items(split)
        uids = part_uids(split, a.part, a.limit, a.n_per_subset)
        exs = []
        for u in uids:
            e = items[u]; info = split["items"][u]
            e["refers_letters"] = info["refers_letters"]; e["prompt_len"] = info["prompt_len"]
            exs.append(e)
    demos = None
    if a.view in ("knn", "knnrand", "kshot"):
        f = {"knn": "knn_demos.json", "knnrand": "knn_rand_demos.json", "kshot": "kshot_demos.json"}[a.view]
        demos = demo_map(a.demos or os.path.join(RES, f), items, split)

    part_name = a.part + (f"_lim{a.limit}" if a.limit else "") + (f"_nps{a.n_per_subset}" if a.n_per_subset else "")
    if a.view == "cf":
        part_name = "all"
    odir = os.path.join(a.out, a.model, a.tag)
    sdir = os.path.join(odir, "shards"); os.makedirs(sdir, exist_ok=True)
    logf = open(os.path.join(odir, f"{a.view}_{part_name}.log"), "a")
    def log(msg):
        print(msg, flush=True); logf.write(msg + "\n"); logf.flush()
    log(f"== {time.strftime('%F %T')} model={a.model} view={a.view} part={part_name} N={len(exs)} budget={budget} "
        f"hidden={a.view == 'direct' and not a.no_hidden}")

    runner = {"cloze": lambda xs: run_cloze_shard(ctx, xs), "official": lambda xs: run_official_shard(ctx, xs)}.get(
        a.view, lambda xs: run_letter_shard(ctx, xs, a.view, demos))
    shards, tot_tok, tot_s, shard_paths = [], 0, 0.0, []
    torch.cuda.reset_peak_memory_stats()
    for k in range(0, len(exs), SHARD):
        sp = os.path.join(sdir, f"{a.view}_{part_name}_{k // SHARD:03d}.pt")
        chunk = exs[k:k + SHARD]
        shard_paths.append(sp)
        if os.path.exists(sp) and not a.pilot_checks and not (a.part == "pilot" and a.view == "direct"):
            D = torch.load(sp, weights_only=False)
            assert D["uids"] == [e["uid"] for e in chunk], f"stale shard {sp}"
            shards.append(D); continue
        while True:
            try:
                torch.cuda.reset_peak_memory_stats()
                D = runner(chunk); break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                ctx["budget"] //= 2
                log(f"[oom] shard {k // SHARD}: retry with budget {ctx['budget']}")
                assert ctx["budget"] >= 512
        st = D.pop("_stats")
        st["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        tot_tok += st["tokens"]; tot_s += st["seconds"]
        log(f"[shard {k // SHARD:03d}] {len(chunk)} items {st['n_seq']} seqs {st['tokens']} tok {st['seconds']:.1f}s "
            f"{st['tokens'] / max(st['seconds'], 1e-9):.0f} tok/s {len(chunk) / max(st['seconds'], 1e-9):.2f} q/s "
            f"peak {st['peak_gb']:.2f} GB budget {ctx['budget']}")
        torch.save(D, sp)
        shards.append(D)
        torch.cuda.empty_cache()

    if (a.part == "pilot" or a.pilot_checks) and a.view == "direct":
        pilot_checks(ctx, exs, shards[0] if len(shards) == 1 else merge(shards), log)

    D = merge(shards)
    assert D["uids"] == [e["uid"] for e in exs], "merged uid order != split order"
    if a.part in ("test", "testsub", "mmlu_cs"):
        assert (D["gold"] == -1).all()
    if a.view == "rot":
        src = {"test": "test", "rotsub": "trainx"}.get(a.part, a.part)
        dp = os.path.join(odir, f"direct_{src}.pt")
        if os.path.exists(dp):
            Dd = torch.load(dp, weights_only=False)
            pos = {u: i for i, u in enumerate(Dd["uids"])}
            for i, u in enumerate(D["uids"]):
                D["rot_logp"][i, 0] = D["rot_logp_disp"][i, 0] = Dd["letter_logp"][pos[u]]
                D["rot_mass"][i, 0] = Dd["letter_mass"][pos[u]]
        else:
            log(f"[warn] {dp} missing: rot row 0 left NaN (run the direct view first, then re-run to merge)")
    import transformers
    try:
        import peft; pv = peft.__version__
    except ImportError:
        pv = None
    D["meta"] = {"model": spec["id"], "revision": spec["rev"], "torch": torch.__version__,
                 "transformers": transformers.__version__, "peft": pv, "dtype": "float32",
                 "layers": spec["layers"], "final_is_normed": True, "view": a.view, "part": part_name, "tag": a.tag,
                 "adapter": a.adapter, "split_sha256": sha256_file(p_split),
                 "extract_sha256": sha256_file(os.path.abspath(__file__)), "gpu": torch.cuda.get_device_name(0),
                 "wall_s": time.time() - t_start, "fwd_s": tot_s, "tok_s": tot_tok / max(tot_s, 1e-9),
                 "peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30, "token_budget": budget,
                 "readout": "P(L)=P(' L'|a)+P(' ('|a)P('L'|p) normalised over valid letters; letter_mass=P(' (')+sum P(' L')",
                 "lens_a_ids": "[' A'..' J', ' (']", "lens_p_ids": "['A'..'J']", "created": time.strftime("%F %T")}
    if "letter_logp" in D and D["gold"].max() >= 0:
        g = D["gold"]; m = g >= 0
        acc = float((D["letter_logp"][m].argmax(1) == g[m]).mean())
        D["meta"]["train_acc_b0"] = acc
        by = {}
        for s in sorted(set(D["subset"])):
            ii = np.array([x == s for x in D["subset"]]) & m
            by[s] = (int(ii.sum()), round(float((D["letter_logp"][ii].argmax(1) == g[ii]).mean()), 3),
                     round(float(np.median(D["letter_mass"][ii])), 3), round(float(np.percentile(D["letter_mass"][ii], 10)), 3))
        log(f"[train-part B0 acc] {acc:.3f} | per subset (n, acc, median mass, p10 mass): {json.dumps(by)}")
    op = os.path.join(odir, f"{a.view}_{part_name}.pt")
    torch.save(D, op)
    if not a.keep_shards:                     # merged file written: shards only served resumability (disk)
        for sp in shard_paths:
            if os.path.exists(sp):
                os.remove(sp)
    log(f"[done] {op} {os.path.getsize(op) / 2 ** 20:.1f} MB | fwd {tot_tok} tok in {tot_s:.0f}s = "
        f"{tot_tok / max(tot_s, 1e-9):.0f} tok/s, {len(exs) / max(tot_s, 1e-9):.2f} q/s | wall {time.time() - t_start:.0f}s")


# ============================================================================ pilot asserts
def pilot_checks(ctx, exs, D, log):
    tok, model, reader, bld, hooks = ctx["tok"], ctx["model"], ctx["reader"], ctx["bld"], ctx["hooks"]
    a = ctx["args"]
    rep = {}
    # (a) tokens == apply_chat_template(tokenize=True) + prefill ids + ' ('
    bad = 0
    for e in exs[:50]:
        q = bld.letter_seq(e)
        if q["truncated"]:
            continue
        ref = tok.apply_chat_template([{"role": "user", "content": user_text(e)}], tokenize=True, add_generation_prompt=True)
        ref = list(ref) + tok(C["DIRECT_PREFILL"], add_special_tokens=False).input_ids + reader.paren
        bad += ref != q["ids"]
    rep["a_tokens_mismatch"] = bad
    # (b) batched vs bs=1 on 20 items
    want_hidden = not a.no_hidden
    seqs = [bld.letter_seq(e, want_opt=want_hidden, want_span=True) for e in exs[:20]]
    rb = letter_forward(model, hooks, reader, seqs, want_hidden, True, tok.pad_token_id)
    d_lp, d_h = 0.0, 0.0
    for e, q, r in zip(exs[:20], seqs, rb):
        r1 = letter_forward(model, hooks, reader, [q], want_hidden, True, tok.pad_token_id)[0]
        n = len(e["choices"])
        d_lp = max(d_lp, float(np.abs(readout(r, n)[0][:n] - readout(r1, n)[0][:n]).max()))
        if want_hidden:
            d_h = max(d_h, float(np.abs(r["h_ans"].astype(np.float32) - r1["h_ans"].astype(np.float32)).max()
                                 / (np.abs(r1["h_ans"].astype(np.float32)).max() + 1e-6)))
    rep["b_max_abs_dlogp_batched_vs_bs1"] = d_lp; rep["b_max_rel_dh"] = d_h
    # (c) combined last-layer lens == letter_logp
    d_c = 0.0                                    # on the fp32 lens of the 20 batched items (stored lens is fp16)
    for e, r in zip(exs[:20], rb):
        n = len(e["choices"])
        la = r["lens_a"][-1].astype(np.float64); lpp = r["lens_p"][-1].astype(np.float64)
        comb = np.logaddexp(la[:n], la[10] + lpp[:n]); comb -= np.logaddexp.reduce(comb)
        d_c = max(d_c, float(np.abs(comb - readout(r, n)[0][:n]).max()))
    d_c16 = 0.0                                  # informative: stored fp16 lens vs letter_logp (prob space)
    for i, e in enumerate(exs):
        n = len(e["choices"])
        la = D["lens_a"][i, -1].astype(np.float64); lpp = D["lens_p"][i, -1].astype(np.float64)
        comb = np.logaddexp(la[:n], la[10] + lpp[:n]); comb -= np.logaddexp.reduce(comb)
        d_c16 = max(d_c16, float(np.abs(np.exp(comb) - np.exp(D["letter_logp"][i, :n])).max()))
    rep["c_fp16_lens_vs_letter_prob_maxabs"] = d_c16
    rep["c_lens_vs_letter_logp"] = d_c
    # (d) option-end checks
    if "opt_ok" in D:
        rep["d_opt_ok_frac"] = float(D["opt_ok"].mean()); rep["d_opt_spill_frac"] = float(D["opt_spill"].mean())
    # (e) tokenizer / template / reader ids equal across Qwen sizes
    if a.model.startswith("qwen"):
        from transformers import AutoTokenizer
        ref = {}
        for m in ("qwen05", "qwen15", "qwen3"):
            t = AutoTokenizer.from_pretrained(MODELS[m]["id"], revision=MODELS[m]["rev"])
            r = G.LetterReader(t)
            ref[m] = (len(t), t.chat_template, tuple(r.paren), tuple(sorted(r.sp.items())), tuple(sorted(r.bare.items())))
        rep["e_qwen_tokenizers_equal"] = ref["qwen05"] == ref["qwen15"] == ref["qwen3"]
    # (f) hooked layer-L state at a == last_hidden_state[a]
    rep["f_hookL_vs_last"] = max(float(np.abs(r["_hookL_a"].numpy() - r["_last_a"].numpy()).max()) for r in rb)
    ok = (rep["a_tokens_mismatch"] == 0 and d_lp < 1e-3 and d_c < 1e-3
          and rep.get("d_opt_ok_frac", 1.0) == 1.0 and rep.get("e_qwen_tokenizers_equal", True)
          and rep["f_hookL_vs_last"] < 1e-4)
    rep["PASS"] = bool(ok)
    log("[pilot] " + json.dumps(rep))
    json.dump(rep, open(os.path.join(a.out, a.model, a.tag, f"pilot_checks_{a.view}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
