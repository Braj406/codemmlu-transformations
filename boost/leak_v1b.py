"""Leakage report v1b for the frozen split_v1 (added 2026-12-15, before any TEST number; protocol 09 Deviations log).

Why: make_split.minhash_candidates uses a weak hash family (a, x < 2^32, so (a*x+b) mod (2^61-1) barely mixes);
signatures are correlated across LSH bands and rule (c) misses some pairs with 5-shingle Jaccard >= 0.8. split_v1
is NOT re-split (TRAIN_X features were already extracted on it). Instead this script finds near-duplicates by an
exact check and records them, using item TEXT only (no gold label of any part is read):

  * candidates: char_wb 3-5 TF-IDF (fit on ALL bodies) top-50 neighbours of every item;
  * exact 5-shingle Jaccard on the make_split bodies (template-stripped question + sorted normalised options);
  * question identical after removing all whitespace (qnows).

Writes (results/boost/):
  test_leak_v1b.json   per TEST uid: the test_leak.json fields + max_jacc5 / jacc_uid (TRAIN), jaccard_ge_0.8,
                       qnows_eq_train, near_dup_free_v1b = near_dup_free and not jaccard_ge_0.8 and not qnows_eq_train
  lora_exclude_v1b.json  lora_train uids that are near-duplicates of a TEST item (body TF-IDF cos >= 0.8, or exact
                       Jaccard >= 0.8, or qnows equal) -- boost/lora_train.py drops them (TEST text only, no labels)
  leak_v1b_log.json    counts (TRAIN-TEST / cross-fold missed pairs, per-subset flags)
Run: CUDA_VISIBLE_DEVICES="" python boost/leak_v1b.py   (~2-4 min, CPU)
"""
import json
import os
import re
import sys
from collections import Counter

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "lto"))
from make_split import norm, shingles  # noqa: E402

RES = os.path.join(REPO, "results", "boost")
TOPK = 50
THR = 0.8


def load_texts(split):
    """uid -> (subset, question, choices). The HF 'answer' field is dropped immediately and never used."""
    import lto_generate as G
    from datasets import load_dataset
    C = G.init()
    out = {}
    for sub in split["subsets"]:
        for row in load_dataset(C["HF_CODEMMLU"], sub, split="test"):
            ex = C["_norm_example"](sub, row)
            ex.pop("answer", None)
            if ex["uid"] in split["items"]:
                out[ex["uid"]] = (sub, ex["question"], list(ex["choices"]))
    return out


def main(out_dir=RES):
    from sklearn.feature_extraction.text import TfidfVectorizer
    split = json.load(open(os.path.join(RES, "split_v1.json")))
    S = split["items"]
    leak = json.load(open(os.path.join(RES, "test_leak.json")))
    txt = load_texts(split)
    U = list(S)
    # make_split step 2/3 bodies (same boilerplate rule)
    bp = {}
    for sub in split["subsets"]:
        idx = [u for u in U if S[u]["subset"] == sub]
        cnt = Counter()
        for u in idx:
            cnt.update({norm(line) for line in txt[u][1].split("\n") if norm(line)})
        thr = max(20, 0.01 * len(idx))
        bp[sub] = {line for line, c in cnt.items() if c >= thr}
    body = {}
    for u in U:
        sub, q, ch = txt[u]
        keep = [norm(line) for line in q.split("\n")]
        keep = [line for line in keep if line and line not in bp[sub]]
        body[u] = "\n".join(keep) + "\n" + "\n".join(sorted(norm(c) for c in ch))
    qnows = {u: re.sub(r"\s+", "", txt[u][1]) for u in U}
    sh = {u: shingles(body[u]) for u in U}
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform([body[u] for u in U])
    pos = {u: i for i, u in enumerate(U)}
    is_test = np.array([S[u]["part"] == "test" for u in U])
    test_i = np.where(is_test)[0]
    best_j = {}         # TEST uid -> (J, train uid)
    lora_hit = {}       # lora_train uid -> reason
    missed = Counter()
    miss_ex = []
    seen = set()
    for k in range(0, len(U), 512):
        M = (X[k:k + 512] @ X.T).toarray()
        for r in range(M.shape[0]):
            i = k + r
            top = np.argpartition(-M[r], TOPK)[:TOPK]
            for j in top:
                if j == i:
                    continue
                a, b = U[i], U[j]
                Jv = len(sh[a] & sh[b]) / max(len(sh[a] | sh[b]), 1)
                cos = float(M[r, j])
                if is_test[i] != is_test[j]:          # TEST-TRAIN pair, searched from both sides
                    te, tr = (a, b) if is_test[i] else (b, a)
                    if Jv > best_j.get(te, (-1, None))[0]:
                        best_j[te] = (Jv, tr)
                    if S[tr]["lora_train"] and (cos >= THR or Jv >= THR):
                        lora_hit.setdefault(tr, []).append({"test_uid": te, "cos": round(cos, 4),
                                                            "jacc5": round(Jv, 4)})
                key = (min(i, j), max(i, j))
                if Jv >= THR and key not in seen and len(body[a]) >= 50 and len(body[b]) >= 50:
                    seen.add(key)
                    if S[a]["group"] != S[b]["group"]:
                        if S[a]["part"] != S[b]["part"]:
                            kind = "train_test"
                        elif S[a]["part"] == "train" and S[a]["fold"] != S[b]["fold"]:
                            kind = "train_cross_fold"
                        else:
                            kind = "same_part_other"
                        missed[kind] += 1
                        if len(miss_ex) < 40:
                            miss_ex.append([a, b, round(Jv, 3), kind])
    # qnows equality TEST vs TRAIN (exact dict lookup, not limited to top-k)
    train_q = {}
    for u in U:
        if S[u]["part"] == "train" and qnows[u]:
            train_q.setdefault(qnows[u], []).append(u)
    for u in U:
        if S[u]["part"] == "test":
            for v in train_q.get(qnows[u], []):
                if S[v]["lora_train"]:
                    lora_hit.setdefault(v, []).append({"test_uid": u, "qnows_equal": True})
    items = {}
    for u in (U[i] for i in test_i):
        L = dict(leak["items"][u])
        Jv, ju = best_j.get(u, (0.0, None))
        L["max_jacc5"], L["jacc_uid"] = round(float(Jv), 4), ju
        L["jaccard_ge_0.8"] = bool(Jv >= THR and len(body[u]) >= 50 and len(body[ju]) >= 50) if ju else False
        L["qnows_eq_train"] = bool(qnows[u] and qnows[u] in train_q)
        L["near_dup_free_v1b"] = bool(L["near_dup_free"] and not L["jaccard_ge_0.8"] and not L["qnows_eq_train"])
        items[u] = L
    per_sub = {s: [sum(1 for u, L in items.items() if S[u]["subset"] == s and L["near_dup_free_v1b"]),
                   sum(1 for u in items if S[u]["subset"] == s)] for s in split["subsets"]}
    n_flip = sum(1 for L in items.values() if L["near_dup_free"] and not L["near_dup_free_v1b"])
    out = {"version": "v1b", "based_on": "test_leak.json", "topk": TOPK, "threshold": THR,
           "near_dup_free_v1b_per_subset": per_sub, "items": items}
    json.dump(out, open(os.path.join(out_dir, "test_leak_v1b.json"), "w"))
    json.dump({"version": "v1b", "rule": "lora_train item with body TF-IDF cos >= 0.8 or exact 5-shingle Jaccard >= "
               "0.8 to a TEST item (top-50 TF-IDF candidates), or a TEST item whose question is identical after "
               "removing all whitespace", "n": len(lora_hit), "uids": sorted(lora_hit), "evidence": lora_hit},
              open(os.path.join(out_dir, "lora_exclude_v1b.json"), "w"), indent=0)
    log = {"missed_jacc_pairs_not_grouped": dict(missed), "missed_examples": miss_ex,
           "test_jaccard_ge_0.8": sum(L["jaccard_ge_0.8"] for L in items.values()),
           "test_qnows_eq_train": sum(L["qnows_eq_train"] for L in items.values()),
           "near_dup_free_v1": sum(L["near_dup_free"] for L in items.values()),
           "near_dup_free_v1b": sum(L["near_dup_free_v1b"] for L in items.values()),
           "flipped_to_not_free": n_flip, "lora_exclude": len(lora_hit),
           "lora_train_total": sum(1 for u in U if S[u]["lora_train"])}
    json.dump(log, open(os.path.join(out_dir, "leak_v1b_log.json"), "w"), indent=1)
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else RES)
