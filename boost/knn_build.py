"""Demo selection for the in-context views (protocol reports/09_boost_protocol.md, M4 / B6 / B9). CPU only.

M4 (KATE, arXiv 2101.06804): for each target item, the most similar SAME-SUBSET TRAIN_X item by cosine of
char_wb TF-IDF on the template-stripped body (make_split.py step 3), with cosine < 0.8 (leakage threshold),
whose 1-shot prompt (demo + target, Qwen chat template, prefill, ' (') fits 3072 tokens. k = 1. If nothing fits,
the item is scored zero-shot with dropped = 1.
Demo rotation (all views): target letter drawn uniformly by random.Random(f"demo|{target_uid}") over the demo's
labels, cyclic shift so the demo's gold lands on it; no shift if the demo has refers_letters.
B6 (knnrand): a seeded random same-subset TRAIN_X demo (random.Random(f"knnrand|{uid}")) among demos that fit
3072, rotated by the same rule.
B9 (kshot): 3 random same-subset TRAIN_X demos (random.Random(f"kshot|{uid}")), each rotated by the same rule
(one rng stream per target), dropping demos from the end until the prompt fits 2048.

Writes {target_uid: {"demos": [{"uid", "letter"}], "cos": float, "dropped": 0|1}} as read by
extract.py demo_map():
  --part test  -> results/boost/knn_demos.json (TEST), knn_rand_demos.json + kshot_demos.json (TESTSUB)
  --part dev   -> results/boost/dev/knn_demos_dev.json, knn_rand_demos_dev.json, kshot_demos_dev.json
                  targets = TRAIN_X fold 0, demo pool = TRAIN_X folds 1-4 (grouped folds, so no shared group);
                  the vectorizer is fit on the pool only. TEST is never touched by --part dev.
  --part E     -> <outdir, default results/boost/gate2>/knn_demos_E.json, knn_rand_demos_E.json, kshot_demos_E.json
                  (gate 2, added 2026-12-15): targets = E = the lora_dev items (TRAIN_X fold 0), demo pool = TRAIN_X
                  folds 1-4, otherwise identical to --part dev (same vectorizer fit on the pool, same per-target rngs,
                  so an E target gets exactly the demo --part dev would give it). Also writes lora_train_E.json =
                  lora_train uids minus every pool item with body TF-IDF cos >= 0.8 to ANY E item (any subset), the
                  LoRA training list of the gate-2 run, and E_neardup_pool.json (the dropped pairs). Refuses to
                  overwrite existing outputs. TEST is never touched.
Demo gold comes from gold_train.json only (TRAIN). Test gold is never read.

Run: CUDA_VISIBLE_DEVICES="" python boost/knn_build.py --part {dev,test}
"""
import os, sys, json, random, time, argparse, hashlib
from collections import Counter
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "lto"))
sys.path.insert(0, os.path.join(REPO, "boost"))
RES = os.path.join(REPO, "results", "boost")
LET = "ABCDEFGHIJ"
TOKENIZER_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"     # identical across 0.5B/1.5B/3B (pilot check e)
COS_MAX = 0.8
CAP_KNN = 3072
CAP_KSHOT = 2048


def load_all(G, C, split):
    """All split items (question/choices/labels), keyed by uid, in split order. No gold here."""
    from datasets import load_dataset
    out = {}
    for sub in split["subsets"]:
        for row in load_dataset(C["HF_CODEMMLU"], sub, split="test"):
            ex = C["_norm_example"](sub, row)
            ex["choices"] = [str(c).rstrip() for c in ex["choices"]]   # deviation D-WS, same as extract.strip_choices
            del ex["answer"]
            if ex["uid"] in split["items"]:
                out[ex["uid"]] = ex
    return {u: out[u] for u in split["items"]}


def bodies_like_make_split(items, subsets):
    """Template-stripped body exactly as make_split.py steps 2/3 (boilerplate lines computed per subset over all
    split items: text only, no labels)."""
    from make_split import norm
    uids = list(items)
    bp = {}
    for sub in subsets:
        cnt, n = Counter(), 0
        for u in uids:
            if items[u]["subset"] == sub:
                n += 1
                cnt.update({norm(l) for l in items[u]["question"].split("\n") if norm(l)})
        thr = max(20, 0.01 * n)
        bp[sub] = {l for l, c in cnt.items() if c >= thr}
    out = {}
    for u in uids:
        e = items[u]
        keep = [norm(l) for l in e["question"].split("\n")]
        keep = [l for l in keep if l and l not in bp[e["subset"]]]
        out[u] = "\n".join(keep) + "\n" + "\n".join(sorted(norm(c) for c in e["choices"]))
    return out


class Fitter:
    """Exact token length of [demo user, demo assistant]* + target user + prefill + ' ('."""

    def __init__(self, G, C, tok, items, split, gold):
        self.G, self.C, self.tok, self.items, self.split, self.gold = G, C, tok, items, split, gold
        self.paren = 1   # ' (' is one token (LetterReader.paren)
        self._u = {}

    def user(self, ex):
        return self.G.user_prompt(ex, "codemmlu_zeroshot")

    def demo_letter(self, duid, rng):
        """Target letter for the demo's gold (the rotation rule). refers_letters -> keep the gold letter."""
        ex = self.items[duid]
        n = len(ex["choices"])
        if self.split["items"][duid]["refers_letters"] or n == 1:
            rng.randrange(max(n, 1))          # keep the rng stream aligned regardless
            return LET[self.gold[duid]]
        return LET[rng.randrange(n)]

    def rotated(self, duid, letter):
        ex = self.items[duid]
        n = len(ex["choices"])
        s = (self.gold[duid] - LET.index(letter)) % n          # displayed p shows original (p+s) mod n
        if self.split["items"][duid]["refers_letters"]:
            s = 0
        e = dict(ex); e["choices"] = [ex["choices"][(p + s) % n] for p in range(n)]
        assert LET[(self.gold[duid] - s) % n] == letter
        return e

    def length(self, tuid, demos):
        turns = []
        for duid, L in demos:
            turns += [("user", self.user(self.rotated(duid, L))), ("assistant", f"The answer is ({L}).")]
        turns.append(("user", self.user(self.items[tuid])))
        s = self.G.chat(self.tok, turns) + self.C["DIRECT_PREFILL"]
        return len(self.tok(s, add_special_tokens=False).input_ids) + self.paren


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["dev", "test", "E"], required=True)
    ap.add_argument("--outdir", default=None, help="--part E only: output dir (default results/boost/gate2)")
    ap.add_argument("--limit", type=int, default=None, help="--part E only: first N E items (smoke test)")
    ap.add_argument("--max_try", type=int, default=50, help="max candidates tokenized per target (by cosine)")
    a = ap.parse_args()
    t0 = time.time()
    import lto_generate as G
    C = G.init()
    from transformers import AutoTokenizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER_ID)
    p_split = os.path.join(RES, "split_v1.json")
    split = json.load(open(p_split))
    it = split["items"]
    gold = {u: int(g) for u, g in json.load(open(os.path.join(RES, "gold_train.json"))).items()}
    items = load_all(G, C, split)
    bodies = bodies_like_make_split(items, split["subsets"])
    print(f"[load] {len(items)} items, bodies built in {time.time()-t0:.0f}s", flush=True)

    if a.part == "test":
        targets = [u for u in it if it[u]["part"] == "test"]
        pool = [u for u in it if it[u]["train_x"]]
        sub_targets = [u for u in it if it[u]["testsub"]]
        odir = RES; sfx = ""
    elif a.part == "dev":
        targets = [u for u in it if it[u]["train_x"] and it[u]["fold"] == 0]
        pool = [u for u in it if it[u]["train_x"] and it[u]["fold"] != 0]
        sub_targets = targets
        odir = os.path.join(RES, "dev"); sfx = "_dev"
    else:   # gate 2: E = lora_dev (TRAIN_X fold 0)
        targets = [u for u in it if it[u]["lora_dev"]]
        assert all(it[u]["train_x"] and it[u]["fold"] == 0 and it[u]["part"] == "train" for u in targets)
        if a.limit:
            targets = targets[:a.limit]
        pool = [u for u in it if it[u]["train_x"] and it[u]["fold"] != 0]
        sub_targets = targets
        odir = a.outdir or os.path.join(RES, "gate2"); sfx = "_E"
        for name in ("knn_demos", "knn_rand_demos", "kshot_demos", "lora_train_E"):
            p_ = os.path.join(odir, f"{name}{sfx}.json" if name != "lora_train_E" else "lora_train_E.json")
            assert not os.path.exists(p_), f"{p_} exists: refusing to overwrite (move it aside first)"
    assert all(it[u]["part"] == "train" for u in pool) and all(u in gold for u in pool)
    pool_groups = {it[u]["group"] for u in pool}
    assert not any(it[u]["group"] in pool_groups for u in targets), "target shares a group with the demo pool"
    os.makedirs(odir, exist_ok=True)
    fit = Fitter(G, C, tok, items, split, gold)

    # ---------------- M4 kNN (KATE): TF-IDF fit on the pool (TRAIN_X for test)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=200000)
    Xp = vec.fit_transform([bodies[u] for u in pool])
    Xt = vec.transform([bodies[u] for u in targets])
    if a.part == "E":
        # LoRA training list for gate 2: lora_train minus pool items that are near-duplicates (cos >= COS_MAX, ANY
        # subset) of an E item. Groups are already disjoint (asserted above); this also catches the cross-fold
        # near-duplicate pairs that the MinHash grouping missed (audit A-MH).
        lt = [u for u in pool if it[u]["lora_train"]]
        lt_pos = {u: j for j, u in enumerate(pool)}
        Xl = Xp[[lt_pos[u] for u in lt]]
        near = {}
        for k in range(0, len(targets), 512):
            S = (Xt[k:k + 512] @ Xl.T).toarray()
            for r, j in zip(*np.nonzero(S >= COS_MAX)):
                tu, du = targets[k + r], lt[j]
                if du not in near or S[r, j] > near[du][1]:
                    near[du] = [tu, round(float(S[r, j]), 4)]
        lt_keep = [u for u in lt if u not in near]
        json.dump(lt_keep, open(os.path.join(odir, "lora_train_E.json"), "w"))
        json.dump({"cos_max": COS_MAX, "n_lora_train": len(lt), "n_dropped": len(near), "n_keep": len(lt_keep),
                   "n_E": len(targets), "dropped": near}, open(os.path.join(odir, "E_neardup_pool.json"), "w"), indent=1)
        print(f"[E] lora_train {len(lt)} -> {len(lt_keep)} (dropped {len(near)} near-dups of E items)", flush=True)
    psub = np.array([it[u]["subset"] for u in pool])
    knn, n_try_hist, cos_skip = {}, Counter(), 0
    for k in range(0, len(targets), 256):
        S = (Xt[k:k + 256] @ Xp.T).toarray()
        for r in range(S.shape[0]):
            tu = targets[k + r]
            s = S[r].copy()
            s[psub != it[tu]["subset"]] = -1.0
            cos_skip += int((s >= COS_MAX).sum() > 0)
            s[s >= COS_MAX] = -1.0
            order = np.argsort(-s, kind="stable")
            rec = {"demos": [], "cos": float("nan"), "dropped": 1}
            for t, j in enumerate(order[:a.max_try]):
                if s[j] < 0:
                    break
                du = pool[j]
                L = fit.demo_letter(du, random.Random(f"demo|{tu}"))
                if fit.length(tu, [(du, L)]) <= CAP_KNN:
                    rec = {"demos": [{"uid": du, "letter": L}], "cos": round(float(s[j]), 5), "dropped": 0,
                           "rank_tried": t}
                    n_try_hist[t] += 1
                    break
            knn[tu] = rec
        print(f"[knn] {min(k + 256, len(targets))}/{len(targets)} {time.time()-t0:.0f}s", flush=True)

    # ---------------- B6 random demo, B9 3-shot (TESTSUB for test; all dev targets for dev)
    by_sub = {}
    for u in pool:
        by_sub.setdefault(it[u]["subset"], []).append(u)
    rnd, ksh = {}, {}
    for tu in sub_targets:
        cand = list(by_sub[it[tu]["subset"]])
        random.Random(f"knnrand|{tu}").shuffle(cand)
        rec = {"demos": [], "cos": float("nan"), "dropped": 1}
        for t, du in enumerate(cand[:a.max_try]):
            L = fit.demo_letter(du, random.Random(f"demo|{tu}"))
            if fit.length(tu, [(du, L)]) <= CAP_KNN:
                rec = {"demos": [{"uid": du, "letter": L}], "cos": float("nan"), "dropped": 0}
                break
        rnd[tu] = rec
        dd = random.Random(f"kshot|{tu}").sample(by_sub[it[tu]["subset"]], 3)
        rng = random.Random(f"demo|{tu}")
        demos = [(du, fit.demo_letter(du, rng)) for du in dd]
        n0 = len(demos)
        while demos and fit.length(tu, demos) > CAP_KSHOT:
            demos = demos[:-1]
        ksh[tu] = {"demos": [{"uid": du, "letter": L} for du, L in demos], "cos": float("nan"),
                   "dropped": int(len(demos) < n0), "n_demos": len(demos)}
    print(f"[rand/kshot] {len(sub_targets)} targets {time.time()-t0:.0f}s", flush=True)

    meta = {"part": a.part, "created": time.strftime("%F %T"), "cos_max": COS_MAX, "cap_knn": CAP_KNN,
            "cap_kshot": CAP_KSHOT, "tokenizer": TOKENIZER_ID, "n_pool": len(pool),
            "split_sha256": hashlib.sha256(open(p_split, "rb").read()).hexdigest(),
            "knn_build_sha256": hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
            "vectorizer": "TfidfVectorizer(char_wb,(3,5),sublinear_tf,min_df=2,max_features=200000) fit on pool"}
    for name, D in (("knn_demos", knn), ("knn_rand_demos", rnd), ("kshot_demos", ksh)):
        p = os.path.join(odir, f"{name}{sfx}.json")
        json.dump({"meta": meta, "items": D}, open(p, "w"))
        print(f"[write] {p} ({len(D)} targets)")

    # ---------------- summary (no gold of targets used)
    summ = {"knn_dropped_per_subset": {}, "knn_cos_quantiles": {}, "rand_dropped": 0, "kshot_mean_demos": 0.0}
    for sub in split["subsets"]:
        tt = [u for u in targets if it[u]["subset"] == sub]
        cs = [knn[u]["cos"] for u in tt if not knn[u]["dropped"]]
        summ["knn_dropped_per_subset"][sub] = [sum(knn[u]["dropped"] for u in tt), len(tt)]
        summ["knn_cos_quantiles"][sub] = [round(float(q), 3) for q in np.percentile(cs, [10, 50, 90])] if cs else None
    summ["knn_targets_with_a_candidate_ge_cos_max"] = cos_skip
    summ["knn_rank_tried_hist"] = dict(sorted(n_try_hist.items())[:10])
    summ["rand_dropped"] = sum(r["dropped"] for r in rnd.values())
    summ["kshot_mean_demos"] = float(np.mean([r["n_demos"] for r in ksh.values()]))
    summ["demo_letter_hist_knn"] = dict(Counter(d["letter"] for r in knn.values() for d in r["demos"]))
    json.dump(summ, open(os.path.join(odir, f"knn_build_summary{sfx}.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print(f"[done] {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
