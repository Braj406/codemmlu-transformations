"""Step 1 of the LTO plan (reports/14_lto_plan.md, sections 2 and 7): CPU only, deterministic.

  CUDA_VISIBLE_DEVICES="" python lto_q/lq_make_plan.py [--n_train 1500] [--pilot_per_subset 20] [--k_max 8]

Writes results/lto_q/plan.json:
  pool        POOL = train_uids_all ∩ TRAIN_X minus lora_dev (split order)
  pilot       20 POOL items per subset (seeded), drawn FIRST and disjoint from lrm_train
  lrm_train   1,500 POOL items, subset-stratified: every non-pilot item of the small subsets
              (api_frameworks, code_completion, code_repair, dbms_sql), the rest proportional (largest remainder)
  lrm_nested  nested stratified subsamples 250 / 500 / 1000 of lrm_train (data-scaling curve, plan section 4)
  lrm_big3000 a 3,000-item superset of lrm_train (configuration "Big"), recorded only
  dev, testsub recorded, NOT generated here
  demos       uid -> k_max demo uids (POOL, DEV and all TEST uids), seed "lq|demo|{uid}|{k}": TRAIN only
              (train_uids_all), same subset, split prompt_len <= 512, never the item itself or its near-duplicate
              group, distinct across k
  sha256      of every input and of the lists
No label of any kind is read here (demo gold is read at generation time from the dataset / gold_train.json).
"""
import argparse, json, os, random, sys, time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q  # noqa: E402

SMALL = ["api_frameworks", "code_completion", "code_repair", "dbms_sql"]


def strat_sample(by_sub, n, seed, keep_all=()):
    """Subset-stratified sample of n uids: all of keep_all subsets, the rest proportional by largest remainder.
    by_sub: subset -> list of uids in a fixed (already shuffled) order; takes prefixes."""
    take = {s: len(by_sub[s]) for s in keep_all if s in by_sub}
    rest = [s for s in sorted(by_sub) if s not in take]
    n_rest = n - sum(take.values())
    assert n_rest >= 0, "keep_all subsets alone exceed n"
    tot = sum(len(by_sub[s]) for s in rest)
    quota = {s: n_rest * len(by_sub[s]) / tot for s in rest}
    fl = {s: int(quota[s]) for s in rest}
    left = n_rest - sum(fl.values())
    for s in sorted(rest, key=lambda s: (-(quota[s] - fl[s]), s))[:left]:
        fl[s] += 1
    take.update(fl)
    out = []
    for s in sorted(by_sub):
        out += by_sub[s][:take.get(s, 0)]
    assert len(out) == n
    return out, take


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=1500)
    ap.add_argument("--pilot_per_subset", type=int, default=20)
    ap.add_argument("--k_max", type=int, default=8)
    ap.add_argument("--demo_max_prompt_len", type=int, default=512)
    ap.add_argument("--seed", default="lq_plan_v1")
    ap.add_argument("--out", default=Q.P_PLAN)
    a = ap.parse_args()
    Q.guard_test_gold()
    split = Q.load_split()
    it = split["items"]
    P = Q.parts(split)
    Q.leak_asserts(split, P)
    pool = P["pool"]

    # ---- PILOT first (seeded per subset), then LRM-train from the rest
    by_sub = {}
    for u in pool:
        by_sub.setdefault(it[u]["subset"], []).append(u)
    shuffled = {}
    for s in sorted(by_sub):
        L = list(by_sub[s]); random.Random(f"{a.seed}|order|{s}").shuffle(L); shuffled[s] = L
    pilot, rest_by = [], {}
    for s in sorted(shuffled):
        pilot += shuffled[s][:a.pilot_per_subset]
        rest_by[s] = shuffled[s][a.pilot_per_subset:]
    lrm, take = strat_sample(rest_by, a.n_train, a.seed, keep_all=SMALL)
    # nested scaling-curve subsamples (prefix of each subset's order, proportional to the 1,500's composition)
    lrm_set = set(lrm)
    lrm_by = {s: [u for u in rest_by[s] if u in lrm_set] for s in rest_by}
    nested = {}
    for n in (250, 500, 1000):
        nested[str(n)], _ = strat_sample(lrm_by, n, a.seed)
    # Big: 3,000 superset of lrm (adds proportional items from the large subsets' remaining order)
    big_by = {s: rest_by[s] for s in rest_by}
    big, _ = strat_sample(big_by, 3000, a.seed, keep_all=SMALL)
    assert set(lrm) <= set(big) and len(big) == 3000
    order = {u: i for i, u in enumerate(it)}
    srt = lambda L: sorted(L, key=order.get)
    pilot, lrm, big = srt(pilot), srt(lrm), srt(big)
    nested = {k: srt(v) for k, v in nested.items()}
    for k in ("250", "500", "1000"):
        assert set(nested[k]) <= set(lrm)
    assert set(nested["250"]) <= set(nested["500"]) <= set(nested["1000"])

    # ---- demos: TRAIN only, same subset, short, never own group
    tall = P["train_all"]
    cand = {}
    for u in tall:
        if it[u]["prompt_len"] <= a.demo_max_prompt_len:
            cand.setdefault(it[u]["subset"], []).append(u)
    for s in cand:
        cand[s] = sorted(cand[s])
    demos = {}
    targets = list(dict.fromkeys(pool + P["dev"] + P["test"]))
    for u in targets:
        g = it[u]["group"]
        c = [d for d in cand[it[u]["subset"]] if it[d]["group"] != g and d != u]
        assert len(c) >= a.k_max, f"{u}: only {len(c)} demo candidates"
        ds = []
        for k in range(a.k_max):
            att = 0
            while True:
                d = random.Random(f"lq|demo|{u}|{k}" + (f"|{att}" if att else "")).choice(c)
                if d not in ds:
                    break
                att += 1
            ds.append(d)
        demos[u] = ds

    plan = {"version": "lto_q_plan_v1", "created": time.strftime("%F %T"), "seed": a.seed,
            "definition": {
                "pool": "blora/train_uids_all.json ∩ TRAIN_X minus lora_dev",
                "pilot": f"{a.pilot_per_subset} POOL items per subset (seeded order '{a.seed}|order|<subset>'), "
                         "drawn before lrm_train and disjoint from it",
                "lrm_train": f"{a.n_train} POOL non-pilot items; all non-pilot items of {SMALL}; the rest "
                             "proportional to subset size (largest remainder), prefix of the same seeded order",
                "dev": "split_v1 lora_dev (recorded, not generated in step 1)",
                "testsub": "split_v1 testsub flag (recorded, not generated before the freeze)",
                "demos": f"seed 'lq|demo|<uid>|<k>' (+'|<attempt>' to keep the {a.k_max} demos distinct); candidates "
                         f"= train_uids_all of the same subset with split prompt_len <= {a.demo_max_prompt_len}, "
                         "excluding the item and its near-duplicate group; for every POOL, DEV and TEST uid"},
            "counts": {"pool": len(pool), "pilot": len(pilot), "lrm_train": len(lrm), "dev": len(P["dev"]),
                       "testsub": len(P["testsub"]), "test": len(P["test"]), "demo_targets": len(demos),
                       "lrm_big3000": len(big), "lrm_nested": {k: len(v) for k, v in nested.items()}},
            "per_subset": {s: {"pool": len(by_sub[s]), "pilot": sum(it[u]["subset"] == s for u in pilot),
                               "lrm_train": take.get(s, 0), "dev": sum(it[u]["subset"] == s for u in P["dev"]),
                               "testsub": sum(it[u]["subset"] == s for u in P["testsub"]),
                               "demo_candidates": len(cand.get(s, []))} for s in sorted(by_sub)},
            "pool": pool, "pilot": pilot, "lrm_train": lrm, "lrm_nested": nested, "lrm_big3000": big,
            "dev": P["dev"], "testsub": P["testsub"], "demos": demos, "k_max": a.k_max}
    plan["sha256"] = {"split_v1.json": Q.sha256_file(Q.P_SPLIT),
                      "train_uids_all.json": Q.sha256_file(Q.P_TRAIN_ALL),
                      "lora_exclude_v1b.json": Q.sha256_file(Q.P_EXCL_V1B),
                      "lq_make_plan.py": Q.sha256_file(os.path.abspath(__file__)),
                      "lq_common.py": Q.sha256_file(Q.__file__),
                      **{f"list:{k}": Q.sha256_obj(plan[k]) for k in ("pool", "pilot", "lrm_train", "dev", "testsub",
                                                                         "demos", "lrm_big3000", "lrm_nested")}}
    Q.leak_asserts(split, P, plan)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".tmp"
    json.dump(plan, open(tmp, "w"))
    os.replace(tmp, a.out)
    print(json.dumps({"counts": plan["counts"], "per_subset": plan["per_subset"]}, indent=1))
    print("demo usage: max times one demo is used =", Counter(d for v in demos.values() for d in v).most_common(1))
    print("wrote", a.out, Q.sha256_file(a.out))


if __name__ == "__main__":
    main()
