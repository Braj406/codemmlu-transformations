"""Prompt-id fingerprints of the LTO prompt variants (CPU, TRAIN/POOL pilot items only).

The pre-existing variants (a) and (b) must keep byte-identical prompt ids when new variants are added, so the
step-1 pilot results (results/lto_q/gen/*/pilot_{a,b}_*) stay valid. The expected fingerprints were computed with
the code as it was BEFORE variants c/d/e were added and are stored in lto_q/ab_prompt_ids_expected.json:

  CUDA_VISIBLE_DEVICES="" python lto_q/lq_prompt_hash.py --write      # once, before editing (already done)
  CUDA_VISIBLE_DEVICES="" python lto_q/lq_prompt_hash.py              # compare with the stored fingerprints

Fingerprint = sha256 of the JSON list of prompt-id lists, for the 90 pilot uids (--n_per_subset 10) x demo slot
k = 0..3 (plan["demos"][uid][k]) per tokenizer (qwen05 / qwen15 / qwen3) and variant.
"""
import argparse, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q  # noqa: E402

P_EXPECTED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ab_prompt_ids_expected.json")
NPS, KMAX = 10, 4


def pilot_uids(plan, split, nps=NPS):
    it = split["items"]
    cnt, sel = {}, []
    for x in plan["pilot"]:
        s = it[x]["subset"]
        if cnt.get(s, 0) < nps:
            sel.append(x); cnt[s] = cnt.get(s, 0) + 1
    return sel


def fingerprints(variants=("a", "b"), models=("qwen05", "qwen15", "qwen3"), kmax=KMAX):
    """Returns ({model: {variant: sha256}}, {model: {variant: [prompt lengths]}}, uids)."""
    from transformers import AutoTokenizer
    import lq_generate as LG
    Q.init_cells()
    import extract as E
    plan = Q.load_plan(check=False)
    split = Q.load_split()
    uids = pilot_uids(plan, split)
    demos = sorted({d for u in uids for d in plan["demos"][u][:kmax]})
    items = Q.load_items_for(list(dict.fromkeys(uids + demos)), split)
    M = Q.models()
    out, lens = {}, {}
    for m in models:
        tok = AutoTokenizer.from_pretrained(M[m]["id"], revision=M[m]["rev"])
        out[m], lens[m] = {}, {}
        for v in variants:
            allids = []
            for u in uids:
                for k in range(kmax):
                    dex = items[plan["demos"][u][k]]
                    allids.append(LG.cot_prompt_ids(tok, items[u], dex, E.LET[dex["gold"]], v))
            out[m][v] = hashlib.sha256(json.dumps(allids).encode()).hexdigest()
            lens[m][v] = [len(x) for x in allids]
    return out, lens, uids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    Q.guard_test_gold()
    fp, lens, uids = fingerprints()
    if a.write:
        assert not os.path.exists(P_EXPECTED), f"{P_EXPECTED} exists; refusing to overwrite"
        json.dump({"note": "computed with lq_generate.cot_prompt_ids BEFORE variants c/d/e were added",
                   "n_per_subset": NPS, "kmax": KMAX, "uids_sha256": Q.sha256_obj(uids), "sha256": fp,
                   "prompt_lens": lens}, open(P_EXPECTED, "w"), indent=1)
        print("wrote", P_EXPECTED, json.dumps(fp, indent=1))
        return
    exp = json.load(open(P_EXPECTED))
    ok = fp == exp["sha256"] and Q.sha256_obj(uids) == exp["uids_sha256"]
    print(json.dumps(fp, indent=1)); print("AB_PROMPT_IDS", "UNCHANGED" if ok else "CHANGED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
