"""How much reasoning is produced in the LTO pilot, and does it help? CPU only, TRAIN pilot items only."""
import glob, json, os, re, sys
from collections import defaultdict, Counter
import numpy as np
REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_common as Q
Q.guard_test_gold()
OUT = os.path.join(REPO, "results/lto_q/pilot/analysis")
RUNS = {("qwen05", "a"): "qwen05/pilot_a_m1024_k2", ("qwen05", "b"): "qwen05/pilot_b_m1024_k2",
        ("qwen15", "a"): "qwen15/pilot_a_m1024_k2", ("qwen15", "b"): "qwen15/pilot_b_m1024_k2",
        ("qwen3", "a"): "qwen3/pilot_a_m1024_k2_nps10", ("qwen3", "b"): "qwen3/pilot_b_m1024_k2_nps10"}
BUCKETS = [(0, 16, "<=16"), (17, 64, "17-64"), (65, 256, "65-256"), (257, 768, "257-768"), (769, 10**9, ">768")]
rng = np.random.default_rng(0)

def load(p):
    return [json.loads(x) for x in open(os.path.join(REPO, "results/lto_q/gen", p, "shard_000.jsonl"))]

def bucket(n):
    for lo, hi, nm in BUCKETS:
        if lo <= n <= hi: return nm

ANS = re.compile(r"(the )?(correct )?answer is", re.I)
def classify(t):
    m = ANS.search(t)
    pre = (t[:m.start()] if m else t).strip()
    words = len(pre.split())
    if words <= 3: return "answer_only"
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", pre) if s.strip()]
    if len(sents) <= 1 and words <= 40: return "one_sentence"
    return "real_reasoning"

def b0_preds(model, uids):
    import torch
    D = torch.load(os.path.join(Q.RES_BOOST, model, "base", "direct_trainx.pt"), weights_only=False)
    pos = {u: i for i, u in enumerate(D["uids"])}
    out = {}
    for u in uids:
        i = pos[u]; lp = np.asarray(D["letter_logp"][i], dtype=float)
        out[u] = (chr(65 + int(np.nanargmax(lp))), chr(65 + int(D["gold"][i])))
    return out

def boot_paired(d, B=10000):
    d = np.asarray(d, float); n = len(d)
    bs = d[rng.integers(0, n, (B, n))].mean(1)
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

def binom_two_sided(k, n):
    from math import comb
    if n == 0: return float("nan")
    p = sum(comb(n, i) for i in range(n + 1) if comb(n, i) <= comb(n, k) + 1e-12) / 2 ** n
    return min(1.0, p)

R = {}
data = {key: load(p) for key, p in RUNS.items()}
for (m, v), rows in data.items():
    L = np.array([r["cot_len"] for r in rows])
    res = {"n_samples": len(rows), "n_items": len({r["uid"] for r in rows}),
           "cot_len": {"mean": float(L.mean()), "median": float(np.median(L)),
                       **{f"p{q}": float(np.percentile(L, q)) for q in (10, 25, 75, 90)}},
           "stop_reason": dict(Counter(r["stop_reason"] for r in rows))}
    bk = Counter(bucket(x) for x in L)
    res["bucket_pct"] = {nm: 100 * bk[nm] / len(L) for _, _, nm in BUCKETS}
    acc_b = {}
    for _, _, nm in BUCKETS:
        c = [r["correct"] for r in rows if bucket(r["cot_len"]) == nm]
        acc_b[nm] = {"n": len(c), "acc": 100 * float(np.mean(c)) if c else None}
    res["acc_by_bucket"] = acc_b
    res["acc_overall"] = 100 * float(np.mean([r["correct"] for r in rows]))
    sub = defaultdict(list)
    for r in rows: sub[r["subset"]].append(r["cot_len"])
    res["subset_median"] = {s: float(np.median(x)) for s, x in sorted(sub.items())}
    cls = [classify(r["text"]) for r in rows]
    cc = Counter(cls)
    res["text_class_pct"] = {k: 100 * cc[k] / len(rows) for k in ("answer_only", "one_sentence", "real_reasoning")}
    res["acc_by_text_class"] = {k: {"n": cc[k], "acc": 100 * float(np.mean([r["correct"] for r, c in zip(rows, cls) if c == k])) if cc[k] else None}
                                for k in ("answer_only", "one_sentence", "real_reasoning")}
    if (m, v) == ("qwen15", "b"):
        ex = {}
        for k in ("answer_only", "one_sentence", "real_reasoning"):
            idx = [i for i, c in enumerate(cls) if c == k]
            pick = rng.choice(idx, size=min(3, len(idx)), replace=False)
            ex[k] = [rows[i]["text"][:300] for i in pick]
        res["examples"] = ex
    # per-question
    byq = defaultdict(list)
    for r in rows: byq[r["uid"]].append(r)
    # within-question length vs correctness
    longer = shorter = tie = 0
    for u, s in byq.items():
        if len(s) == 2 and s[0]["correct"] != s[1]["correct"]:
            cor = s[0] if s[0]["correct"] else s[1]; inc = s[1] if s[0]["correct"] else s[0]
            if cor["cot_len"] > inc["cot_len"]: longer += 1
            elif cor["cot_len"] < inc["cot_len"]: shorter += 1
            else: tie += 1
    res["within_q"] = {"n_mixed": longer + shorter + tie, "correct_longer": longer, "correct_shorter": shorter,
                       "tie": tie, "sign_test_p": binom_two_sided(longer, longer + shorter)}
    # diversity
    dif = [len({r["pred"] for r in s}) > 1 for s in byq.values()]
    mixed = [len({r["correct"] for r in s}) > 1 for s in byq.values()]
    res["diversity"] = {"pct_q_answers_differ": 100 * float(np.mean(dif)),
                        "pct_q_mixed_correctness": 100 * float(np.mean(mixed)),
                        "pct_q_both_correct": 100 * float(np.mean([all(r["correct"] for r in s) for s in byq.values()])),
                        "pct_q_both_wrong": 100 * float(np.mean([not any(r["correct"] for r in s) for s in byq.values()]))}
    # B0
    try:
        b0 = b0_preds(m, list(byq))
        assert all(b0[r["uid"]][1] == r["gold"] for r in rows), "B0 gold mismatch"
        same = fix = brk = swap_ww = 0
        for r in rows:
            bp = b0[r["uid"]][0]
            if r["pred"] == bp: same += 1
            elif r["correct"]: fix += 1
            elif bp == r["gold"]: brk += 1
            else: swap_ww += 1
        n = len(rows)
        res["vs_b0"] = {"b0_acc": 100 * float(np.mean([b0[u][0] == b0[u][1] for u in byq])),
                        "pct_same_as_b0": 100 * same / n, "pct_changed": 100 * (n - same) / n,
                        "changed_fix(b0 wrong->cot right)": fix, "changed_break(b0 right->cot wrong)": brk,
                        "changed_wrong_to_wrong": swap_ww, "n": n}
        for nm in ("answer_only", "one_sentence", "real_reasoning"):
            sel = [r for r, c in zip(rows, cls) if c == nm]
            if sel:
                res["vs_b0"][f"pct_same_as_b0[{nm}]"] = 100 * float(np.mean([r["pred"] == b0[r["uid"]][0] for r in sel]))
                res["vs_b0"][f"b0_acc_on_items[{nm}]"] = 100 * float(np.mean([b0[r["uid"]][0] == r["gold"] for r in sel]))
    except Exception as e:
        res["vs_b0"] = f"unavailable: {e!r}"
    R[f"{m}/{v}"] = res

# paired a vs b
for m in ("qwen05", "qwen15", "qwen3"):
    qa = defaultdict(list); qb = defaultdict(list)
    for r in data[(m, "a")]: qa[r["uid"]].append(r["correct"])
    for r in data[(m, "b")]: qb[r["uid"]].append(r["correct"])
    us = sorted(set(qa) & set(qb))
    d = [np.mean(qb[u]) - np.mean(qa[u]) for u in us]
    R[f"{m}/paired_b_minus_a"] = {"n_q": len(us), "acc_diff_pts_mean_lo_hi": [100 * x for x in boot_paired(d)]}

json.dump(R, open(os.path.join(OUT, "reasoning_analysis.json"), "w"), indent=1)

# compact print
for key, res in R.items():
    print("=" * 10, key)
    if "paired" in key: print(res); continue
    for k in ("n_samples", "acc_overall", "cot_len", "stop_reason", "bucket_pct", "acc_by_bucket", "text_class_pct",
              "acc_by_text_class", "within_q", "diversity", "vs_b0"):
        print(k, json.dumps(res[k], default=lambda x: round(x, 1)) if not isinstance(res[k], str) else res[k])
print("subset medians:")
subs = list(R["qwen15/a"]["subset_median"])
print("subset".ljust(28), *[k for k in RUNS and [f"{m}/{v}" for m, v in RUNS]])
for s in subs:
    print(s.ljust(28), *[f"{R[f'{m}/{v}']['subset_median'].get(s, float('nan')):8.0f}" for m, v in RUNS])
print("examples qwen15/b:")
for k, v in R["qwen15/b"]["examples"].items():
    for t in v: print(k, "|", repr(t[:200]))
