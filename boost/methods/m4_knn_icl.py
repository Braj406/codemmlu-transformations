"""M4 m4_knn_icl: kNN 1-shot in-context demonstration from TRAIN (KATE). SECONDARY method.
Protocol: reports/09_boost_protocol.md, section "M4". Papers:
  - Liu et al. 2021, "What Makes Good In-Context Examples for GPT-3?" (KATE), arXiv 2101.06804:
    retrieve the training examples nearest to the test input in an embedding space and use them as the
    in-context demonstrations (kNN demo selection), instead of random demos.
  - Rubin et al. 2021/22, "Learning To Retrieve Prompts for In-Context Learning", arXiv 2112.08633: shows an
    unsupervised lexical retriever (BM25) is a strong baseline; a learned (EPR) retriever is better.
Faithful parts / deviations (all fixed in the protocol before any test number):
  - Retriever: char_wb 3-5 TF-IDF cosine on the template-stripped body (a sparse lexical retriever as in
    2112.08633's BM25 baseline), NOT the RoBERTa / SBERT dense encoders of KATE. Reason: code-heavy text,
    CPU-only, no extra model; the encoder is a documented deviation.
  - k = 1 (KATE uses up to 20 demos with GPT-3; small models + 3072 token cap). Same-subset only.
  - Leakage guard (not in the papers): demos with cosine >= 0.8 to the target are excluded.
  - Demo options are cyclically rotated so the demo's gold lands on a seeded uniform letter (avoids copying a
    letter prior from the demo); not in the papers.
  - The answer is read with the frozen forced-letter readout (same as B0), not by generation.
  - No learned retriever (EPR) and no learned parameters: the method has NO hyperparameter grid; k, the
    cosine cap and the readout were all fixed in the protocol. fit() therefore only records the config, and
    cv_report() gives the 5-fold grouped CV accuracy on train-only (dev) data for transparency.
Prediction: argmax of the knn view's letter_logp (dropped items fall back to the zero-shot prompt inside the
same view, demo_dropped = 1).

Usage (CPU only):
  CUDA_VISIBLE_DEVICES="" python boost/methods/m4_knn_icl.py --model qwen05 --mode dev     # TRAIN_X fold 0
  CUDA_VISIBLE_DEVICES="" python boost/methods/m4_knn_icl.py --model qwen05 --mode test    # writes preds only
  CUDA_VISIBLE_DEVICES="" python boost/methods/m4_knn_icl.py --selftest
--mode test never reads gold_test.json; Delta / CI / quintile tables come from boost/evaluate.py, which can call
report() below with the gold it owns.
"""
import argparse, json, os, sys

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as CM  # noqa: E402

METHOD = "m4_knn_icl"
GRID = [{"k": 1, "cos_max": 0.8, "readout": "forced_letter"}]      # fixed by protocol; nothing to select
DEFAULT_CFG = dict(GRID[0])


# ============================================================================ common interface
def fit(train_feats, train_labels, cfg=None):
    """No trainable parameters: demo retrieval is done in boost/knn_build.py (TRAIN_X only) and the readout is
    frozen. Returns the config plus the train accuracy of the given features (diagnostic only)."""
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    st = {"cfg": cfg}
    if train_feats is not None and train_labels is not None:
        pred, _ = predict(st, train_feats)
        y = np.asarray(train_labels)
        st["train_acc"] = float((pred == y).mean())
    return st


def predict(state, feats):
    """feats: dict with letter_logp [n,10] (from the knn view) and n_opt [n].
    Returns (pred_letter_idx [n], probs [n,10]) with probs = 0 on invalid letters."""
    lp = CM.masked_log_softmax(np.nan_to_num(np.asarray(feats["letter_logp"], np.float64), nan=-np.inf,
                                             neginf=-np.inf), feats["n_opt"])
    return lp.argmax(1).astype(np.int64), np.exp(lp)


def cv_report(feats, labels, uids, k=5):
    """5-fold grouped (by near-duplicate group) CV on train-only data. With no grid, each fold's 'model' is the
    same, so this is the per-fold held-out accuracy and its spread."""
    folds = CM.regroup_folds(list(uids), k=k) if len(set(CM.cv_folds(uids))) < k else CM.cv_folds(uids)
    accs = []
    for f in range(k):
        te = folds == f
        st = fit({kk: v[~te] for kk, v in feats.items()}, np.asarray(labels)[~te], None)
        p, _ = predict(st, {kk: v[te] for kk, v in feats.items()})
        accs.append(float((p == np.asarray(labels)[te]).mean()))
    return {"fold_acc": accs, "mean": float(np.mean(accs)), "sd": float(np.std(accs, ddof=1)),
            "selected": DEFAULT_CFG}


# ============================================================================ analysis helpers (gold supplied by caller)
def balanced_letter_acc(pred, gold, n_opt):
    """Mean over gold letters of the per-letter recall (letters with >= 1 gold item)."""
    rec = [float((pred[gold == L] == L).mean()) for L in range(10) if (gold == L).sum() > 0]
    return float(np.mean(rec))


def paired_cluster_bootstrap(correct_a, correct_b, groups, strata, n_boot=10000, seed=0):
    """Delta = mean(a) - mean(b) (in points), 95% CI from resampling groups within strata."""
    rng = np.random.default_rng(seed)
    d = correct_a.astype(np.float64) - correct_b.astype(np.float64)
    G = {}
    for i, (g, s) in enumerate(zip(groups, strata)):
        G.setdefault(s, {}).setdefault(g, []).append(i)
    per = []
    for s in sorted(G):
        gl = list(G[s].values())
        per.append((np.array([d[ix].sum() for ix in gl]), np.array([len(ix) for ix in gl])))
    N = len(d)
    bs = np.empty(n_boot)
    for b in range(n_boot):
        tot, cnt = 0.0, 0
        for sums, ns in per:
            j = rng.integers(0, len(sums), len(sums))
            tot += sums[j].sum(); cnt += ns[j].sum()
        bs[b] = tot / cnt
    return {"delta": 100 * float(d.mean()), "lo": 100 * float(np.percentile(bs, 2.5)),
            "hi": 100 * float(np.percentile(bs, 97.5)), "n": int(N)}


def report(gold, logp_m4, logp_b0, n_opt, subsets, groups, demo_cos, demo_dropped, near_dup_free=None,
           logp_b6=None, n_boot=10000):
    """Protocol M4 reports. gold must be supplied by the caller (evaluate.py for TEST, gold_train for dev)."""
    gold = np.asarray(gold); n_opt = np.asarray(n_opt); subsets = np.asarray(subsets)
    pm = np.asarray(logp_m4).argmax(1); p0 = np.asarray(logp_b0).argmax(1)
    cm, c0 = pm == gold, p0 == gold
    out = {"acc_m4": float(cm.mean()), "acc_b0": float(c0.mean()),
           "delta_vs_b0": paired_cluster_bootstrap(cm, c0, groups, subsets, n_boot),
           "balacc_m4": balanced_letter_acc(pm, gold, n_opt), "balacc_b0": balanced_letter_acc(p0, gold, n_opt),
           "pred_letter_hist_m4": np.bincount(pm, minlength=10)[:7].tolist(),
           "pred_letter_hist_b0": np.bincount(p0, minlength=10)[:7].tolist(),
           "gold_letter_hist": np.bincount(gold, minlength=10)[:7].tolist()}
    out["per_subset"] = {s: {"n": int((subsets == s).sum()), "acc_b0": float(c0[subsets == s].mean()),
                             "acc_m4": float(cm[subsets == s].mean()),
                             "dropped_rate": float(np.asarray(demo_dropped)[subsets == s].mean())}
                         for s in sorted(set(subsets.tolist()))}
    out["macro_delta"] = 100 * float(np.mean([v["acc_m4"] - v["acc_b0"] for v in out["per_subset"].values()]))
    cos = np.asarray(demo_cos, np.float64)
    ok = np.isfinite(cos)
    if ok.sum() >= 5:
        edges = np.percentile(cos[ok], [0, 20, 40, 60, 80, 100])
        q = np.clip(np.searchsorted(edges[1:-1], cos, side="right"), 0, 4)
        out["by_cos_quintile"] = [{"q": int(k), "cos_lo": float(edges[k]), "cos_hi": float(edges[k + 1]),
                                   "n": int(((q == k) & ok).sum()),
                                   "delta": 100 * float((cm[(q == k) & ok].astype(float) - c0[(q == k) & ok]).mean())}
                                  for k in range(5)]
    if near_dup_free is not None:
        m = np.asarray(near_dup_free, bool)
        out["near_dup_free"] = {"n": int(m.sum()), "delta": 100 * float((cm[m].astype(float) - c0[m]).mean())}
    if logp_b6 is not None:
        p6 = np.asarray(logp_b6).argmax(1); c6 = p6 == gold
        out["acc_b6"] = float(c6.mean())
        out["delta_m4_vs_b6"] = paired_cluster_bootstrap(cm, c6, groups, subsets, n_boot)
        out["delta_b6_vs_b0"] = paired_cluster_bootstrap(c6, c0, groups, subsets, n_boot)
    return out


# ============================================================================ CLI
def _align(D, uids):
    pos = {u: i for i, u in enumerate(D["uids"])}
    ix = np.array([pos[u] for u in uids])
    return ix


def run_dev(model, dev_dir, n_boot):
    """TRAIN_X fold 0 dev items (train gold from the feature files). knn demos from folds 1-4 only."""
    import torch
    base = os.path.join(dev_dir, model, "train")
    D0 = torch.load(os.path.join(base, "direct_trainx_nps40.pt"), weights_only=False)
    Dk = torch.load(os.path.join(base, "knn_trainx_nps40.pt"), weights_only=False)
    pr = os.path.join(base, "knnrand_trainx_nps40.pt")
    Dr = torch.load(pr, weights_only=False) if os.path.exists(pr) else None
    uids = list(Dk["uids"])
    assert uids == list(D0["uids"])
    items = CM.load_split()["items"]
    assert all(items[u]["train_x"] and items[u]["fold"] == 0 for u in uids), "dev must be TRAIN_X fold 0"
    for u, d in zip(uids, Dk["demo_uid"]):
        for x in d:
            assert items[x]["fold"] != 0 and items[x]["group"] != items[u]["group"], "demo leaks into dev fold"
    gold = np.asarray(Dk["gold"]).astype(np.int64)
    assert (gold >= 0).all() and (gold == D0["gold"]).all()
    n_opt = np.asarray(Dk["n_opt"])
    feats = {"letter_logp": np.asarray(Dk["letter_logp"]), "n_opt": n_opt}
    feats0 = {"letter_logp": np.asarray(D0["letter_logp"]), "n_opt": n_opt}
    st = fit(None, None)
    pm, _ = predict(st, feats)
    p0, _ = predict(st, feats0)
    rep = report(gold, CM.masked_log_softmax(np.where(np.isfinite(feats["letter_logp"]), feats["letter_logp"], -1e30), n_opt),
                 CM.masked_log_softmax(np.where(np.isfinite(feats0["letter_logp"]), feats0["letter_logp"], -1e30), n_opt),
                 n_opt, Dk["subset"], CM.item_groups(uids), Dk["demo_cos"], Dk["demo_dropped"],
                 logp_b6=None if Dr is None else Dr["letter_logp"], n_boot=n_boot)
    rep["cv_m4"] = cv_report(feats, gold, uids)
    rep["cv_b0"] = cv_report(feats0, gold, uids)
    rep["model"] = model; rep["n"] = len(uids)
    rep["truncated_knn"] = int(np.asarray(Dk["truncated"]).sum())
    rep["mean_prompt_len_knn"] = float(np.mean(Dk["prompt_len"])); rep["mean_prompt_len_b0"] = float(np.mean(D0["prompt_len"]))
    rep["median_letter_mass_knn"] = float(np.median(Dk["letter_mass"])); rep["median_letter_mass_b0"] = float(np.median(D0["letter_mass"]))
    out = os.path.join(dev_dir, f"m4_dev_{model}.json")
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("model", "n", "acc_b0", "acc_m4", "acc_b6") if k in rep}))
    print("delta_vs_b0", rep["delta_vs_b0"], "| m4 vs b6", rep.get("delta_m4_vs_b6"), "| b6 vs b0", rep.get("delta_b6_vs_b0"))
    print("cv_m4", rep["cv_m4"]["mean"], "cv_b0", rep["cv_b0"]["mean"], "| balacc m4/b0", rep["balacc_m4"], rep["balacc_b0"])
    print("hist m4", rep["pred_letter_hist_m4"], "b0", rep["pred_letter_hist_b0"], "gold", rep["gold_letter_hist"])
    for s, v in rep["per_subset"].items():
        print(f"  {s:22s} n={v['n']:3d} b0={v['acc_b0']:.3f} m4={v['acc_m4']:.3f}")
    print("by_cos_quintile", [(round(r["cos_lo"], 2), r["n"], round(r["delta"], 1)) for r in rep.get("by_cos_quintile", [])])
    print("[write]", out)
    return rep


def run_test(model, tag="base"):
    """Writes preds/m4_knn_icl.npz from knn_test.pt. Never reads gold_test.json."""
    Dk = CM.load_view(model, "knn", "test", tag)
    uids = list(Dk["uids"])
    pred, prob = predict(fit(None, None), {"letter_logp": Dk["letter_logp"], "n_opt": Dk["n_opt"]})
    logp = CM.masked_log_softmax(np.where(np.isfinite(Dk["letter_logp"]), Dk["letter_logp"], -1e30), Dk["n_opt"])
    sub = np.asarray(Dk["subset"])
    meta = {"method": METHOD, "cfg": DEFAULT_CFG, "cost_forward_passes": 1, "grid_edge": False,
            "note": "no hyperparameters; demo selection by boost/knn_build.py on TRAIN_X",
            "dropped_rate_per_subset": {s: float(np.asarray(Dk["demo_dropped"])[sub == s].mean()) for s in sorted(set(sub))},
            "truncated": int(np.asarray(Dk["truncated"]).sum()), "src_meta": Dk.get("meta")}
    p = CM.write_preds(model, METHOD, uids, logp, meta=meta,
                       extra={"demo_cos": Dk["demo_cos"], "demo_dropped": Dk["demo_dropped"]})
    print("[write]", p)
    pr = CM.view_path(model, "knnrand", "testsub", tag)
    if os.path.exists(pr):
        Dr = CM.load_view(model, "knnrand", "testsub", tag)
        lr = CM.masked_log_softmax(np.where(np.isfinite(Dr["letter_logp"]), Dr["letter_logp"], -1e30), Dr["n_opt"])
        p6 = CM.write_preds(model, "b6_randdemo", list(Dr["uids"]), lr,
                            meta={"method": "b6_randdemo", "cost_forward_passes": 1, "part": "testsub",
                                  "written_by": "boost/methods/m4_knn_icl.py"})
        print("[write]", p6)


def selftest():
    """CPU stub test on synthetic features: interface shapes, masking, NaN/-inf handling, report()."""
    rng = np.random.default_rng(0)
    n = 400
    n_opt = rng.choice([2, 4, 5], n)
    gold = np.array([rng.integers(0, k) for k in n_opt])
    lp0 = np.full((n, 10), -np.inf, np.float32)
    lpk = np.full((n, 10), -np.inf, np.float32)
    for i in range(n):
        z = rng.normal(size=n_opt[i]); z[gold[i]] += 0.6
        lp0[i, :n_opt[i]] = z - np.logaddexp.reduce(z)
        z2 = z.copy(); z2[gold[i]] += 0.5
        lpk[i, :n_opt[i]] = z2 - np.logaddexp.reduce(z2)
    st = fit({"letter_logp": lpk, "n_opt": n_opt}, gold, None)
    pred, prob = predict(st, {"letter_logp": lpk, "n_opt": n_opt})
    assert pred.shape == (n,) and prob.shape == (n, 10)
    assert np.allclose(prob.sum(1), 1, atol=1e-5) and (prob[np.arange(10)[None, :] >= n_opt[:, None]] == 0).all()
    assert (pred < n_opt).all()
    rep = report(gold, lpk, lp0, n_opt, np.array(["s1", "s2"] * (n // 2)), [f"g{i // 2}" for i in range(n)],
                 rng.uniform(0.1, 0.79, n), np.zeros(n, np.uint8), near_dup_free=np.ones(n, bool),
                 logp_b6=lp0, n_boot=500)
    assert rep["delta_vs_b0"]["delta"] > 0 and rep["delta_vs_b0"]["lo"] <= rep["delta_vs_b0"]["delta"] <= rep["delta_vs_b0"]["hi"]
    assert len(rep["by_cos_quintile"]) == 5 and sum(r["n"] for r in rep["by_cos_quintile"]) == n
    print("[selftest] OK", {k: rep[k] for k in ("acc_b0", "acc_m4")}, rep["delta_vs_b0"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen05")
    ap.add_argument("--mode", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--dev_dir", default=os.path.join(CM.RES, "dev"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.mode == "dev":
        run_dev(a.model, a.dev_dir, a.n_boot)
    else:
        run_test(a.model, a.tag)


if __name__ == "__main__":
    main()
