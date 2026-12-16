"""Frozen train/test split of CodeMMLU (protocol reports/09_boost_protocol.md, section 1).

CPU only, deterministic. Uses the Qwen2.5-Coder tokenizer only to compute prompt lengths.
Writes (results/boost/):
  split_v1.json    item flags, NO gold labels
  gold_test.json   {uid: gold_index}  (read ONLY by boost/evaluate.py)
  gold_train.json  {uid: gold_index}
  test_leak.json   per TEST item max char_wb TF-IDF cosine vs ALL of TRAIN, argmax uid, near_dup_free, leak_decile
  split_log.json   boilerplate / group histogram / cross-subset groups / summary (also printed)
Run:  CUDA_VISIBLE_DEVICES="" python boost/make_split.py
"""
import os, sys, re, json, time, hashlib, random, zlib, argparse
from collections import Counter, defaultdict
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lto"))
OUT = os.path.join(REPO, "results", "boost")
SUBSETS = sorted(["api_frameworks", "code_completion", "code_repair", "dbms_sql", "execution_prediction",
                  "fill_in_the_middle", "others", "programming_syntax", "software_principles"])
TOKENIZER_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"

REFERS = [re.compile(r"(?i)\b(all|none|both|neither)\s+of\s+(the\s+)?(above|these|them|the\s+options)\b"),
          re.compile(r"\b[A-G]\s*(and|&|or|,)\s*[A-G]\b"),
          re.compile(r"(?i)\boption\s*\(?[A-G]\)?(?![a-z])")]


def norm(s):
    return re.sub(r"\s+", " ", s.strip().lower())


class UF:
    def __init__(s, n): s.p = list(range(n))
    def find(s, x):
        while s.p[x] != x:
            s.p[x] = s.p[s.p[x]]; x = s.p[x]
        return x
    def union(s, a, b):
        a, b = s.find(a), s.find(b)
        if a != b: s.p[max(a, b)] = min(a, b)


def shingles(body, k=5):
    return {body[i:i + k] for i in range(max(1, len(body) - k + 1))}


def minhash_candidates(sh_list, eligible, n_hash=128, bands=32, rows=4, seed=0, family="v1_legacy"):
    """Own MinHash + LSH 32 bands x 4 rows. Returns candidate pairs (i<j) among eligible.
    family "v1_legacy" (used for the frozen split_v1): h_k(x) = (a_k * crc32(x) + b_k) mod (2^61 - 1), a,b < 2^32.
      KNOWN DEFECT (audit 2026-12-15): a*x < 2^64 = 8P, so the mod barely mixes and the 128 rows are strongly
      correlated; LSH misses some pairs with Jaccard >= 0.8 (5/200 synthetic pairs at J = 0.905, ideal ~1e-15).
      Kept only so that a rerun reproduces split_v1; split_v1 near-duplicates are re-checked exactly by
      boost/leak_v1b.py.
    family "v2": independent 64-bit hashes h_k(x) = blake2b(x, salt=seed||k) (use for any future split)."""
    sig = {}
    if family == "v2":
        import hashlib
        for i in eligible:
            L = list(sh_list[i])
            sig[i] = np.array([min(int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8,
                                                                  salt=f"{seed}|{k}".encode()[:16]).digest(), "little")
                                   for s in L) for k in range(n_hash)], dtype=np.uint64)
    else:
        P = np.uint64((1 << 61) - 1)
        rng = np.random.default_rng(seed)
        a = rng.integers(1, 2 ** 32 - 1, n_hash, dtype=np.uint64)
        b = rng.integers(0, 2 ** 32 - 1, n_hash, dtype=np.uint64)
        for i in eligible:
            x = np.fromiter((zlib.crc32(s.encode("utf-8")) for s in sh_list[i]), dtype=np.uint64)
            sig[i] = ((x[None, :] * a[:, None] + b[:, None]) % P).min(1)
    cands = set()
    for bd in range(bands):
        buckets = defaultdict(list)
        for i in eligible:
            buckets[sig[i][bd * rows:(bd + 1) * rows].tobytes()].append(i)
        for mem in buckets.values():
            if len(mem) > 1:
                for x in range(len(mem)):
                    for y in range(x + 1, len(mem)):
                        cands.add((mem[x], mem[y]))
    return cands


def take_groups(groups, order_key, target, count):
    """Walk groups in a seeded order, take whole groups until the count reaches target."""
    out, n = [], 0
    g = list(groups); random.Random(order_key).shuffle(g)
    for grp in g:
        if n >= target: break
        c = count(grp)
        if c == 0: continue
        out.append(grp); n += c
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--minhash", default="v1_legacy", choices=["v1_legacy", "v2"],
                    help="v1_legacy reproduces the frozen split_v1 (known weak hash family); v2 for future splits")
    ap.add_argument("--write_test_gold", action="store_true",
                    help="write gold_test.json even when --out is not results/boost (default: never outside it)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    import lto_generate as G
    C = G.init()
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    log = {}

    # ---- 1. load
    items = []
    for sub in SUBSETS:
        ds = load_dataset(C["HF_CODEMMLU"], sub, split="test")
        for row in ds:
            ex = C["_norm_example"](sub, row)
            if ex["answer"] not in ex["labels"]:            # others/k10418: gold 'C' with 2 options
                log.setdefault("excluded_invalid_gold", []).append(ex["uid"]); continue
            items.append(ex)
    uids = [e["uid"] for e in items]
    assert len(set(uids)) == len(uids), "duplicate uid"
    N = len(items); print(f"[load] {N} items in {time.time()-t0:.0f}s")

    # ---- 2/3. normalisation and template-stripped body
    qn = [norm(e["question"]) for e in items]
    cn = [tuple(sorted(norm(c) for c in e["choices"])) for e in items]
    bp = {}
    for sub in SUBSETS:
        idx = [i for i in range(N) if items[i]["subset"] == sub]
        cnt = Counter()
        for i in idx:
            cnt.update({norm(l) for l in items[i]["question"].split("\n") if norm(l)})
        thr = max(20, 0.01 * len(idx))
        bp[sub] = {l for l, c in cnt.items() if c >= thr}
    log["boilerplate"] = {s: {"n_lines": len(bp[s]), "examples": sorted(bp[s])[:3]} for s in SUBSETS}
    bodies = []
    for i, e in enumerate(items):
        lines = [norm(l) for l in e["question"].split("\n")]
        keep = [l for l in lines if l and l not in bp[e["subset"]]]
        bodies.append("\n".join(keep) + "\n" + "\n".join(cn[i]))

    # ---- 4. groups
    def build_groups(thr_c):
        uf = UF(N)
        for key in (qn, list(zip(qn, cn))):
            first = {}
            for i, k in enumerate(key):
                if k in first: uf.union(first[k], i)
                else: first[k] = i
        sh = [shingles(b) for b in bodies]
        elig = [i for i in range(N) if len(bodies[i]) >= 50]
        cands = minhash_candidates(sh, elig, family=args.minhash)
        n_ok = 0
        for i, j in cands:
            inter = len(sh[i] & sh[j])
            if inter / (len(sh[i]) + len(sh[j]) - inter) >= thr_c:
                uf.union(i, j); n_ok += 1
        return [uf.find(i) for i in range(N)], len(cands), n_ok
    thr_c = 0.8
    root, n_cand, n_ok = build_groups(thr_c)
    if max(Counter(root).values()) > 50:
        print("[groups] chaining guard triggered: re-running rule (c) at 0.85")
        thr_c = 0.85; root, n_cand, n_ok = build_groups(thr_c)
    log["rule_c"] = {"threshold": thr_c, "minhash_candidates": n_cand, "verified_pairs": n_ok}
    members = defaultdict(list)
    for i, r in enumerate(root): members[r].append(i)
    gid = {r: f"g{k:05d}" for k, r in enumerate(sorted(members, key=lambda r: min(members[r])))}
    group = [gid[r] for r in root]
    groups = {gid[r]: m for r, m in members.items()}
    stratum = {}
    for g, m in groups.items():
        c = Counter(items[i]["subset"] for i in m)
        best = max(c.values()); stratum[g] = sorted(s for s, v in c.items() if v == best)[0]
    sizes = Counter(len(m) for m in groups.values())
    cross = [g for g, m in groups.items() if len({items[i]["subset"] for i in m}) > 1]
    log["groups"] = {"n_groups": len(groups), "size_hist": dict(sorted(sizes.items())),
                     "largest": max(sizes), "n_cross_subset": len(cross),
                     "cross_subset_pairs": dict(Counter(" | ".join(sorted({items[i]["subset"] for i in groups[g]}))
                                                        for g in cross)),
                     "cross_subset_sizes": dict(Counter(len(groups[g]) for g in cross))}
    print("[groups]", json.dumps(log["groups"]))

    # ---- 5. TEST by group per stratum
    by_stratum = defaultdict(list)
    for g in sorted(groups): by_stratum[stratum[g]].append(g)
    part = ["train"] * N
    for s in SUBSETS:
        n_s = sum(len(groups[g]) for g in by_stratum[s])
        for g in take_groups(by_stratum[s], f"split_v1|{s}", round(0.25 * n_s), lambda g: len(groups[g])):
            for i in groups[g]: part[i] = "test"

    # ---- 6. folds inside TRAIN
    fold = [-1] * N
    for s in SUBSETS:
        tg = [g for g in by_stratum[s] if part[groups[g][0]] == "train"]
        random.Random(f"fold_v1|{s}").shuffle(tg)
        load = [0] * 5
        for g in tg:
            k = min(range(5), key=lambda f: (load[f], f))
            for i in groups[g]: fold[i] = k
            load[k] += len(groups[g])

    # ---- 7. TRAIN_X
    train_x = [False] * N
    cap = {"execution_prediction": 2500, "programming_syntax": 3000}
    for s in SUBSETS:
        tg = [g for g in by_stratum[s] if part[groups[g][0]] == "train"]
        sel = take_groups(tg, f"trainx_v1|{s}", cap[s], lambda g: len(groups[g])) if s in cap else tg
        for g in sel:
            for i in groups[g]: train_x[i] = True

    def flag_groups(key, pred, target, count_pred=None):
        f = [False] * N
        for s in SUBSETS:
            tg = [g for g in by_stratum[s] if any(pred(i) for i in groups[g])]
            cnt = lambda g: sum(1 for i in groups[g] if pred(i) and (count_pred is None or count_pred(i)))
            for g in take_groups(tg, f"{key}|{s}", target, cnt):
                for i in groups[g]:
                    if pred(i) and (count_pred is None or count_pred(i)): f[i] = True
        return f

    # ---- 12. prompt_len (needed by step 10)
    prompt_len = []
    for k in range(0, N, 512):
        txt = [G.direct_prompt(tok, e) for e in items[k:k + 512]]
        prompt_len += [len(x) + 1 for x in tok(txt, add_special_tokens=False).input_ids]   # + " ("

    rotsub = flag_groups("rotsub_v1", lambda i: train_x[i], 200)                          # 8
    lora_train = flag_groups("lora_v1", lambda i: train_x[i] and fold[i] != 0, 600,
                             count_pred=lambda i: prompt_len[i] <= 1024)                  # 10
    lora_dev = flag_groups("loradev_v1", lambda i: train_x[i] and fold[i] == 0, 150)

    # ---- 9. TESTSUB (items, stratified by the item's own subset)
    testsub = [False] * N
    tcount = {s: sum(1 for i in range(N) if part[i] == "test" and items[i]["subset"] == s) for s in SUBSETS}
    T = sum(tcount.values()); target = 1500
    alloc = {s: min(tcount[s], max(20, int(target * tcount[s] / T))) for s in SUBSETS}
    rem = sorted(SUBSETS, key=lambda s: -(target * tcount[s] / T - int(target * tcount[s] / T)))
    k = 0
    while sum(alloc.values()) < target and k < 10 * len(SUBSETS):
        s = rem[k % len(rem)]
        if alloc[s] < tcount[s]: alloc[s] += 1
        k += 1
    while sum(alloc.values()) > target:
        s = max(SUBSETS, key=lambda s: alloc[s]); alloc[s] -= 1
    for s in SUBSETS:
        ti = [i for i in range(N) if part[i] == "test" and items[i]["subset"] == s]
        random.Random(f"testsub_v1|{s}").shuffle(ti)
        for i in ti[:alloc[s]]: testsub[i] = True

    # ---- 11. refers_letters
    refers = [any(p.search(c) for c in e["choices"] for p in REFERS) for e in items]
    ex_ref = [(items[i]["uid"], next(c for c in items[i]["choices"] if any(p.search(c) for p in REFERS))[:80])
              for i in range(N) if refers[i]][:10]
    log["refers_letters"] = {"count": int(sum(refers)), "frac": sum(refers) / N, "examples": ex_ref}

    # ---- 13. write
    L = "ABCDEFGHIJ"
    split_items = {}
    for i, e in enumerate(items):
        split_items[e["uid"]] = {"subset": e["subset"], "group": group[i], "stratum": stratum[group[i]],
                                 "part": part[i], "fold": fold[i], "train_x": train_x[i], "rotsub": rotsub[i],
                                 "testsub": testsub[i], "lora_train": lora_train[i], "lora_dev": lora_dev[i],
                                 "n_opt": len(e["choices"]), "refers_letters": refers[i],
                                 "prompt_len": prompt_len[i]}
    sha = lambda xs: hashlib.sha256("\n".join(xs).encode()).hexdigest()
    test_u = [u for u in uids if split_items[u]["part"] == "test"]
    train_u = [u for u in uids if split_items[u]["part"] == "train"]
    split = {"version": "split_v1", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n": N,
             "tokenizer": TOKENIZER_ID, "subsets": SUBSETS, "rule_c_threshold": thr_c,
             "sha256_test_uids": sha(test_u), "sha256_train_uids": sha(train_u), "items": split_items}
    p_split = os.path.join(args.out, "split_v1.json")
    json.dump(split, open(p_split, "w"))
    # audit 2026-12-15: a determinism rerun into a scratch --out left an unguarded copy of the TEST gold there.
    # TEST gold is written only into results/boost (or with an explicit --write_test_gold).
    if os.path.realpath(args.out) == os.path.realpath(OUT) or args.write_test_gold:
        json.dump({e["uid"]: L.index(e["answer"]) for e in items if split_items[e["uid"]]["part"] == "test"},
                  open(os.path.join(args.out, "gold_test.json"), "w"))
    else:
        print("[split] gold_test.json NOT written (--out is not results/boost)")
    json.dump({e["uid"]: L.index(e["answer"]) for e in items if split_items[e["uid"]]["part"] == "train"},
              open(os.path.join(args.out, "gold_train.json"), "w"))

    # ---- summary
    rows = []
    for s in SUBSETS:
        I = [i for i in range(N) if items[i]["subset"] == s]
        f = lambda pred: sum(1 for i in I if pred(i))
        rows.append({"subset": s, "n": len(I), "train": f(lambda i: part[i] == "train"),
                     "test": f(lambda i: part[i] == "test"), "train_x": f(lambda i: train_x[i]),
                     "rotsub": f(lambda i: rotsub[i]), "testsub": f(lambda i: testsub[i]),
                     "lora_train": f(lambda i: lora_train[i]), "lora_dev": f(lambda i: lora_dev[i]),
                     "refers": f(lambda i: refers[i]),
                     "tok_trainx": sum(prompt_len[i] for i in I if train_x[i]),
                     "tok_test": sum(prompt_len[i] for i in I if part[i] == "test")})
    tot = {k: sum(r[k] for r in rows) for k in rows[0] if k != "subset"}; tot["subset"] = "TOTAL"
    rows.append(tot)
    hdr = list(rows[0].keys())
    print(" ".join(f"{h:>20}" if h == "subset" else f"{h:>10}" for h in hdr))
    for r in rows:
        print(" ".join(f"{r[h]:>20}" if h == "subset" else f"{r[h]:>10}" for h in hdr))
    log["summary"] = rows
    log["sha256_split_v1"] = hashlib.sha256(open(p_split, "rb").read()).hexdigest()
    print("[split] sha256(split_v1.json) =", log["sha256_split_v1"])

    # ---- 14. leakage report
    from sklearn.feature_extraction.text import TfidfVectorizer
    tr_i = [i for i in range(N) if part[i] == "train"]; te_i = [i for i in range(N) if part[i] == "test"]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    Xtr = vec.fit_transform([bodies[i] for i in tr_i]); Xte = vec.transform([bodies[i] for i in te_i])
    best, arg = np.zeros(len(te_i)), np.zeros(len(te_i), dtype=int)
    for k in range(0, len(te_i), 256):
        S = (Xte[k:k + 256] @ Xtr.T).toarray()
        arg[k:k + 256] = S.argmax(1); best[k:k + 256] = S.max(1)
    dec = np.minimum(9, (np.argsort(np.argsort(best, kind="stable"), kind="stable") * 10) // len(best))
    leak = {"threshold": 0.8, "items": {}}
    for n, i in enumerate(te_i):
        j = tr_i[arg[n]]
        leak["items"][uids[i]] = {"max_cos": round(float(best[n]), 5), "argmax_uid": uids[j],
                                  "argmax_subset": items[j]["subset"], "near_dup_free": bool(best[n] < 0.8),
                                  "leak_decile": int(dec[n])}
    leak["near_dup_free_per_subset"] = {s: [sum(1 for i in te_i if items[i]["subset"] == s and
                                                 leak["items"][uids[i]]["near_dup_free"]),
                                            sum(1 for i in te_i if items[i]["subset"] == s)] for s in SUBSETS}
    json.dump(leak, open(os.path.join(args.out, "test_leak.json"), "w"))
    print("[leak] near_dup_free / test per subset:", json.dumps(leak["near_dup_free_per_subset"]))
    log["leak_near_dup_free"] = leak["near_dup_free_per_subset"]
    json.dump(log, open(os.path.join(args.out, "split_log.json"), "w"), indent=1)
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
