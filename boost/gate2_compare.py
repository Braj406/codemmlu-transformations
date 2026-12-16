"""boost/gate2_compare.py -- gate 2 (TRAIN only, user-approved 2026-12-15): M4 (kNN 1-shot) and M5 (LoRA aug)
against the honest bar on a common held-out set. CPU only; never reads TEST features or gold_test.json.

E = the lora_dev items (TRAIN_X split fold 0, <= ~150 per subset, 953 items). Everything that is fit, trained or
retrieved uses TRAIN_X folds 1-4 only:
  * B0 / CB* / B11 / B12 / M1 / M2 / M3-norot: the fold-0 rows of results/boost/gate/predictions.csv. evaluate.py
    --gate (run_cv): folds = common.cv_folds(uids) = split folds, and every fitter / nested method is called as
    fitter(sub(T, folds != k), sub(T, folds == k)), so fold-0 predictions come from models fit on folds 1-4 only
    (inner CV for hyperparameters also inside folds 1-4; B11's text prior uses training-row labels only).
  * M4 m4_knn_icl: knn view on E (results/boost/gate2/<m>/base/knn_dev.pt), demos from TRAIN_X folds 1-4
    (knn_build.py --part E); control b6_knnrand: random same-subset demo from the same pool (knnrand_dev.pt).
  * M5 m5_lora_aug: lora_train.py --variant aug trained on lora_train_E.json (lora_train = folds 1-4, minus TEST
    near-dups (lora_exclude_v1b) minus pool items with cos >= 0.8 to any E item); FIXED final checkpoint ckpt_100
    (--fixed_ckpt, no selection on E); per-item letter log-probs on E from dev_logp_ckpt_100.npz.
  * Not done: stacking M4/M5 log-probs with B12 features. A fit needs M4/M5 scores on training rows from folds
    1-4 that were not used to train/retrieve for them (we have none), so it would have to be fit on E. Skipped.

Statistics: paired cluster bootstrap (evaluate.Boot: clusters = subset|near-dup group, resampled within subset
strata, 10000 resamples) and cluster sign-flip permutation p, on ALL E, the KNOW slice (5 knowledge subsets) and
nofim (fill_in_the_middle excluded). Each slice gets its own Boot.

Outputs (--out, default results/boost/gate2): gate2.md, gate2.csv (one row per model x method x slice x
reference), gate2_per_subset.csv, gate2_predictions.csv.

  CUDA_VISIBLE_DEVICES="" python boost/gate2_compare.py [--models qwen05 qwen15 qwen3] [--part_name dev]
"""
import argparse, csv, json, os, sys, time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as EV  # noqa: E402  (Boot, guard, KNOW_SUBSETS; importing it runs nothing)
import common as C  # noqa: E402

LET = "ABCDEFGHIJ"
CSV_METHODS = ["b0_zeroshot", "cbstar", "b11_textprior", "b12_artifact_plus", "m1_probe_ans", "m2_probe_opt",
               "m3_stack_norot"]
REFS = ["b0_zeroshot", "cbstar", "b12_artifact_plus", "m3_stack_norot"]
EXTRA_REF = {"m4_knn_icl": ["b6_knnrand"]}
NEW = ["m4_knn_icl", "b6_knnrand", "m5_lora_aug"]
KIND = {"m4_knn_icl": "method", "m5_lora_aug": "method", "b6_knnrand": "control", "m3_stack_norot": "method(gate1)",
        "m1_probe_ans": "method(gate1)", "m2_probe_opt": "method(gate1)"}


def load_letter_view(path, uids_E):
    import torch
    V = torch.load(path, weights_only=False)
    u = [str(x) for x in V["uids"]]
    assert set(u) <= set(uids_E), f"{path}: uids outside E"
    lp = np.where(np.isfinite(V["letter_logp"]), V["letter_logp"], -np.inf)
    lp = C.masked_log_softmax(lp, V["n_opt"])
    g = np.asarray(V["gold"])
    info = {"src": path, "n": len(u)}
    if "demo_dropped" in V:
        info["demo_dropped"] = int(np.sum(V["demo_dropped"]))
        c = np.asarray(V["demo_cos"], float)
        info["demo_cos_median"] = float(np.nanmedian(c)) if np.isfinite(c).any() else None
        info["truncated"] = int(np.sum(V["truncated"]))
    return dict(zip(u, lp)), dict(zip(u, g)), info


def load_npz(path, uids_E):
    z = np.load(path)
    u = [str(x) for x in z["uids"]]
    assert set(u) <= set(uids_E), f"{path}: uids outside E"
    return dict(zip(u, z["logp"])), {"src": path, "n": len(u)}


def fmt(r, tag):
    if r is None:
        return ""
    return f"{r['d']:+.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen05", "qwen15", "qwen3"])
    ap.add_argument("--root", default=os.path.join(C.RES, "gate2"), help="where knn/knnrand/LoRA outputs live")
    ap.add_argument("--part_name", default="dev", help="extract part name of the knn files (dev; smoke: dev_nps8)")
    ap.add_argument("--lora_dir", default="lora_aug_s0")
    ap.add_argument("--ckpt", default="ckpt_100", help="fixed LoRA checkpoint (pre-specified; do not change)")
    ap.add_argument("--preds", default=os.path.join(C.RES, "gate", "predictions.csv"))
    ap.add_argument("--out", default=None, help="output dir (default --root)")
    ap.add_argument("--boot", type=int, default=EV.B_BOOT)
    ap.add_argument("--allow_partial", action="store_true",
                    help="evaluate on the E items available in every source (smoke tests); default requires all E")
    a = ap.parse_args()
    EV._guard_test_gold()
    out = a.out or a.root
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    items = C.load_split()["items"]
    uids_E = [u for u, d in items.items() if d["lora_dev"]]
    assert all(items[u]["train_x"] and items[u]["fold"] == 0 and items[u]["part"] == "train" for u in uids_E)
    gold = {u: int(g) for u, g in json.load(open(os.path.join(C.RES, "gold_train.json"))).items()}
    assert all(u in gold for u in uids_E)
    import pandas as pd
    P = pd.read_csv(a.preds, dtype=str)

    rows, per_sub, pred_rows, info, missing = [], [], [], {}, {}
    for model in a.models:
        src = {}
        Pm = P[(P["model"] == model) & (P["uid"].isin(set(uids_E)))].set_index("uid")
        if len(Pm) == 0:
            missing[model] = "no gate-1 predictions"; continue
        assert (Pm["fold"].astype(int) == 0).all(), "E rows must be split fold 0"
        assert all(LET.index(Pm.at[u, "gold"]) == gold[u] for u in Pm.index), "predictions.csv gold != gold_train"
        for m in CSV_METHODS:
            src[m] = {u: LET.index(Pm.at[u, m]) for u in Pm.index}
        minfo = {"gate1_predictions": {"src": a.preds, "n": len(Pm), "rows": "fold 0 (fit on folds 1-4)"}}
        for view, name in (("knn", "m4_knn_icl"), ("knnrand", "b6_knnrand")):
            p = os.path.join(a.root, model, "base", f"{view}_{a.part_name}.pt")
            if os.path.exists(p):
                lp, g, inf = load_letter_view(p, uids_E)
                assert all(int(g[u]) == gold[u] for u in g), f"{p}: gold != gold_train"
                src[name] = {u: int(np.argmax(v)) for u, v in lp.items()}
                minfo[name] = inf
        ldir = os.path.join(a.root, model, a.lora_dir)
        p = os.path.join(ldir, f"dev_logp_{a.ckpt}.npz")
        if os.path.exists(p):
            lp, inf = load_npz(p, uids_E)
            src["m5_lora_aug"] = {u: int(np.argmax(v)) for u, v in lp.items()}
            if os.path.exists(os.path.join(ldir, "dev_acc.json")):
                da = json.load(open(os.path.join(ldir, "dev_acc.json")))
                inf["selection"] = da.get("meta", {}).get("selection")
                inf["n_train"] = da.get("meta", {}).get("n_train")
                inf["best_link"] = da.get("best")
                assert inf["best_link"] == a.ckpt, f"{ldir}: best != fixed {a.ckpt} (selection on E?)"
            minfo["m5_lora_aug"] = inf
            p0 = os.path.join(ldir, "dev_logp_init.npz")
            if os.path.exists(p0):    # sanity: LoRA-script zero-shot readout == extract B0 (predictions.csv)
                lp0, _ = load_npz(p0, uids_E)
                agree = [int(np.argmax(v)) == src["b0_zeroshot"][u] for u, v in lp0.items() if u in src["b0_zeroshot"]]
                minfo["m5_lora_aug"]["init_vs_b0_agreement"] = float(np.mean(agree)) if agree else None
        avail = [m for m in CSV_METHODS + NEW if m in src]
        uu = [u for u in uids_E if all(u in src[m] for m in avail)]
        if not a.allow_partial:
            for m in avail:
                assert len(src[m]) == len(uids_E), f"{model}/{m}: {len(src[m])} of {len(uids_E)} E items " \
                                                   "(use --allow_partial only for smoke tests)"
        if not uu:
            missing[model] = "no common items"; continue
        y = np.array([gold[u] for u in uu])
        subs = np.array([items[u]["subset"] for u in uu])
        grps = [items[u]["group"] for u in uu]
        pred = {m: np.array([src[m][u] for u in uu]) for m in avail}
        corr = {m: (pred[m] == y).astype(float) for m in avail}
        slices = {"all": np.ones(len(uu), bool), "know": np.isin(subs, EV.KNOW_SUBSETS),
                  "nofim": subs != "fill_in_the_middle"}
        info[model] = {"n": len(uu), "methods": avail, "sources": minfo,
                       "n_know": int(slices["know"].sum()), "n_nofim": int(slices["nofim"].sum())}
        for sl, mask in slices.items():
            ix = np.where(mask)[0]
            if len(ix) == 0:
                continue
            bt = EV.Boot([subs[i] for i in ix], [grps[i] for i in ix], B=a.boot)
            for m in avail:
                base = {"model": model, "slice": sl, "method": m, "kind": KIND.get(m, "baseline"), "n": len(ix),
                        "acc": 100 * corr[m][ix].mean()}
                rows.append({**base, "ref": "", "d": "", "lo": "", "hi": "", "perm_p": ""})
                for ref in REFS + EXTRA_REF.get(m, []):
                    if ref == m or ref not in avail:
                        continue
                    dd = corr[m][ix] - corr[ref][ix]
                    r = bt.delta(dd)
                    rows.append({**base, "ref": ref, "d": r["delta"], "lo": r["lo"], "hi": r["hi"],
                                 "perm_p": bt.perm_p(dd)})
        for s in sorted(set(subs)):
            ix = subs == s
            per_sub.append({"model": model, "subset": s, "n": int(ix.sum()),
                            **{m: round(100 * corr[m][ix].mean(), 2) for m in avail}})
        for i, u in enumerate(uu):
            pred_rows.append({"model": model, "uid": u, "subset": subs[i], "group": grps[i], "gold": LET[y[i]],
                              **{m: LET[pred[m][i]] for m in avail}})
        print(f"[{model}] n={len(uu)} methods={avail} ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ write
    def wcsv(p, R):
        if not R:
            return
        keys = list(dict.fromkeys(k for r in R for k in r))
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(R)
    wcsv(os.path.join(out, "gate2.csv"), rows)
    wcsv(os.path.join(out, "gate2_per_subset.csv"), per_sub)
    wcsv(os.path.join(out, "gate2_predictions.csv"), pred_rows)

    def get(model, sl, m, ref):
        for r in rows:
            if r["model"] == model and r["slice"] == sl and r["method"] == m and r["ref"] == ref:
                return r
        return None

    L = ["# Gate 2 (TRAIN only): M4 kNN 1-shot and M5 LoRA-aug vs the honest bar", "",
         f"Created {time.strftime('%F %T')} by `boost/gate2_compare.py`. TEST features and gold_test.json were not "
         "read (open() of gold_test.json is blocked in this process).", "",
         f"E = lora_dev = TRAIN_X fold 0 ({len(uids_E)} items). Everything fit / trained / retrieved uses TRAIN_X "
         "folds 1-4: B0/CB*/B11/B12/M1/M2/M3-norot are the fold-0 out-of-fold rows of the gate-1 nested CV "
         "(results/boost/gate/predictions.csv); M4 demos come from folds 1-4 (same subset, cos < 0.8); "
         "b6_knnrand = random same-subset demo from the same pool; M5 = LoRA aug trained on lora_train_E.json "
         f"(folds 1-4, minus TEST near-dups, minus near-dups of E), fixed checkpoint {a.ckpt} (no selection on E). "
         "No stacked M4/M5 + B12 variant: it would need a fit on E. Deltas in accuracy points with paired "
         f"cluster-bootstrap 95% CIs ({a.boot} resamples, clusters = near-dup groups within subset strata); each "
         "slice has its own bootstrap. KNOW = 5 knowledge subsets; nofim = fill_in_the_middle excluded.", "",
         "With ~950 items (KNOW ~620) the paired CI half-width is about 2-4 points on all E and 3-5 points on "
         "KNOW (gate-1 rows vs B12: ~3.5 / ~5): gate 2 can detect gains of roughly +3 to +5, not +1.", ""]
    for model in a.models:
        if model not in info:
            L += [f"## {model}: skipped ({missing.get(model, 'missing')})", ""]
            continue
        inf = info[model]
        L += [f"## {model} (n = {inf['n']}, KNOW n = {inf['n_know']}, nofim n = {inf['n_nofim']})", "",
              "| method | kind | acc | Δ vs B0 | Δ vs CB* | Δ vs B12 | KNOW acc | KNOW Δ vs B0 | KNOW Δ vs B12 | "
              "nofim Δ vs B12 | Δ vs knnrand (KNOW) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for m in [x for x in NEW + ["m3_stack_norot", "b12_artifact_plus", "b11_textprior", "cbstar", "b0_zeroshot",
                                    "m1_probe_ans", "m2_probe_opt"] if x in inf["methods"]]:
            acc = get(model, "all", m, "")["acc"]
            kacc = get(model, "know", m, "")
            kacc_s = "" if kacc is None else f"{kacc['acc']:.1f}"
            kr = ""
            if m == "m4_knn_icl":
                kr = f"{fmt(get(model, 'all', m, 'b6_knnrand'), '')} ({fmt(get(model, 'know', m, 'b6_knnrand'), '')})"
            L.append(f"| {m} | {KIND.get(m, 'baseline')} | {acc:.1f} | {fmt(get(model, 'all', m, 'b0_zeroshot'), '')} | "
                     f"{fmt(get(model, 'all', m, 'cbstar'), '')} | {fmt(get(model, 'all', m, 'b12_artifact_plus'), '')} | "
                     f"{kacc_s} | "
                     f"{fmt(get(model, 'know', m, 'b0_zeroshot'), '')} | "
                     f"{fmt(get(model, 'know', m, 'b12_artifact_plus'), '')} | "
                     f"{fmt(get(model, 'nofim', m, 'b12_artifact_plus'), '')} | {kr} |")
        L.append("")
        for m, s in inf["sources"].items():
            L.append(f"- {m}: " + json.dumps(s, default=str))
        L.append("")
    # verdict table
    L += ["## Gate-2 flags (descriptive; the decision is the user's)", "",
          "beat_B12 = CI lower bound of Δ vs B12 on all E > 0; KNOW_gain = KNOW Δ vs B0 CI lower bound > 0 AND KNOW Δ "
          "vs B12 point > 0; for M4 also KNOW/all Δ vs knnrand reported above.", "",
          "| method | " + " | ".join(a.models) + " |", "|---|" + "---|" * len(a.models)]
    for m in ["m4_knn_icl", "m5_lora_aug", "m3_stack_norot"]:
        cells = []
        for model in a.models:
            if model not in info or m not in info[model]["methods"]:
                cells.append("n/a"); continue
            r12 = get(model, "all", m, "b12_artifact_plus")
            k0 = get(model, "know", m, "b0_zeroshot")
            k12 = get(model, "know", m, "b12_artifact_plus")
            b = r12 is not None and r12["lo"] > 0
            kg = k0 is not None and k12 is not None and k0["lo"] > 0 and k12["d"] > 0
            cells.append(f"beat_B12={'Y' if b else 'n'} KNOW_gain={'Y' if kg else 'n'}")
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    L.append("")
    open(os.path.join(out, "gate2.md"), "w").write("\n".join(L) + "\n")
    json.dump({"info": info, "missing": missing, "args": vars(a)}, open(os.path.join(out, "gate2_info.json"), "w"),
              indent=1, default=str)
    print(f"[done] {out}/gate2.md ({time.time() - t0:.0f}s)")
    if missing:
        print(f"[warn] missing: {missing}")


if __name__ == "__main__":
    main()
