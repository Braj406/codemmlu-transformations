"""M1 m1_probe_ans: answer-position multi-layer probe (+ logit lens).  CPU only.

Protocol: reports/09_boost_protocol.md section 5 (M1). Secondary method.

Model: masked multinomial linear head over the 10 letter slots (softmax over the item's valid letters only):
    score_L(x) = x . W[:, L] + b_L ,   L < n_opt ;   loss = mean CE + lam * (||W||^2 + ||b||^2)
(b is penalised too: letters E..J are valid but rarely gold, an unpenalised bias diverges to -inf and gives
 infinite CE on items whose gold is such a letter.)
Features x (concatenated):
  * letter_logp (10; -inf -> -30)                                     -- the B0 readout
  * combined logit-lens readout for every layer l = 0..L:
        log(exp(lens_a[l][' L']) + exp(lens_a[l][' ('] + lens_p[l]['L'])), renormalised over valid letters
    ((L+1) x 10; -inf -> -30)                                        -- 2303.08112 / 2309.03883 / 2407.15018
  * PCA-512 standardised hidden states at position P in {a (h_ans), n-1 (h_par)} for layer set S in
    {each single selected layer, mid-3 (2nd-4th), all-6}             -- 2304.13734 / 2410.02707
Grid: P x S x lam, lam in {1e-4,1e-3,1e-2,1e-1} with the grid-edge rule (extend one decade, at most twice).
Selection: 5-fold grouped CV accuracy on TRAIN_X (split folds), CE breaks ties. Full-batch LBFGS (200 iters).

Interface (common to all method modules):
    fit(train_feats, train_labels, cfg, pca=None) -> state
    predict(state, feats) -> (pred_letter_idx [n], prob [n, 10])
`feats` is a dict of numpy arrays with keys letter_logp, lens_a, lens_p, h_ans, h_par, n_opt (row-aligned).

CLI:
    python boost/methods/m1_probe_ans.py --model qwen05                 # full run: TRAIN_X CV -> TEST preds
    python boost/methods/m1_probe_ans.py --model qwen05 --dev           # dev file, nested CV, no TEST
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

NEG = common.NEG
BASE_LAMS = [1e-4, 1e-3, 1e-2, 1e-1]
METHOD = "m1_probe_ans"
BIAS_L2 = 1e-3  # fixed small ridge on the letter bias of the logp+bias head


# ----------------------------------------------------------------------------------------------- features
def _valid_mask(n_opt):
    return np.arange(10)[None, :] < np.asarray(n_opt)[:, None]


def lens_readout(lens_a, lens_p, n_opt):
    """Combined per-layer lens readout, renormalised over valid letters: [N, L+1, 10] float32 (-inf invalid)."""
    la = lens_a[:, :, :10].astype(np.float64)
    par = lens_a[:, :, 10:11].astype(np.float64)
    lp = lens_p.astype(np.float64)
    comb = np.logaddexp(la, par + lp)
    mask = _valid_mask(n_opt)[:, None, :]
    comb = np.where(mask, comb, -np.inf)
    m = comb.max(axis=2, keepdims=True)
    comb = comb - m - np.log(np.exp(comb - m).sum(axis=2, keepdims=True))
    return comb.astype(np.float32)


def _clip(x):
    return np.maximum(np.nan_to_num(x, neginf=NEG), NEG).astype(np.float32)


def layer_sets(n_layers=6):
    sets = {f"L{i}": [i] for i in range(n_layers)}
    sets["mid3"] = [1, 2, 3]
    sets["all6"] = list(range(n_layers))
    return sets


class PCAStd:
    """PCA to k dims (k = min(512, d, n//2)) followed by z-scoring; fit on training rows only (unsupervised)."""

    def __init__(self, k=512, seed=0):
        self.k, self.seed = k, seed

    def fit(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        self.mu = X.mean(0)
        Xc = X - self.mu
        k = int(min(self.k, X.shape[1], X.shape[0] // 2))  # n//2 cap only binds on small dev data
        if k >= min(X.shape) - 1 or min(X.shape) <= 1024:
            # exact SVD (small problems)
            _, _, Vh = torch.linalg.svd(Xc, full_matrices=False)
            self.V = Vh[:k].T.contiguous()
        else:
            torch.manual_seed(self.seed)
            _, _, V = torch.pca_lowrank(Xc, q=k + 32, center=False, niter=4)
            self.V = V[:, :k].contiguous()
        Z = Xc @ self.V
        self.zm = Z.mean(0)
        self.zs = Z.std(0).clamp_min(1e-6)
        return self

    def transform(self, X):
        X = torch.as_tensor(X, dtype=torch.float32)
        return (((X - self.mu) @ self.V - self.zm) / self.zs).numpy()


def fit_pcas(feats, P, layers):
    """{layer_index: PCAStd} for position P ('a' -> h_ans, 'p' -> h_par)."""
    H = feats["h_ans" if P == "a" else "h_par"]
    return {li: PCAStd().fit(H[:, li, :].astype(np.float32)) for li in layers}


def design(feats, cfg, pca):
    """Feature matrix for a cfg: blocks in cfg['blocks'] subset of {'logp','lens','hid'}."""
    blocks = []
    if "logp" in cfg["blocks"]:
        blocks.append(_clip(feats["letter_logp"]))
    if "lens" in cfg["blocks"]:
        lr = feats.get("_lens_cache")
        if lr is None:
            lr = lens_readout(feats["lens_a"], feats["lens_p"], feats["n_opt"])
        blocks.append(_clip(lr).reshape(len(lr), -1))
    if "hid" in cfg["blocks"]:
        H = feats["h_ans" if cfg["P"] == "a" else "h_par"]
        for li in cfg["S"]:
            blocks.append(pca[li].transform(H[:, li, :].astype(np.float32)))
    return np.concatenate(blocks, axis=1).astype(np.float32)


# ------------------------------------------------------------------------------------------------- head
def _masked_logits(Z, n_opt):
    mask = torch.arange(10)[None, :] < n_opt[:, None]
    return Z.masked_fill(~mask, -1e4)


def _fit_head(X, y, n_opt, lam, head="multinomial", max_iter=200):
    X = torch.as_tensor(X, dtype=torch.float64)
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    n = torch.as_tensor(np.asarray(n_opt), dtype=torch.long)
    if head == "logp_bias":  # temperature + per-letter bias on letter_logp (B2-(ii) style), unpenalised
        a = torch.ones(1, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        params = [a, b]

        def scores():
            return X[:, :10] * a + b
    else:
        W = torch.zeros(X.shape[1], 10, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        params = [W, b]

        def scores():
            return X @ W + b
    opt = torch.optim.LBFGS(params, lr=1, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(_masked_logits(scores(), n), y)
        if head != "logp_bias":
            loss = loss + lam * ((W * W).sum() + (b * b).sum())
        else:  # letters that are valid but never gold in a fold would otherwise drive b -> -inf
            loss = loss + BIAS_L2 * (b * b).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {k: p.detach().numpy().copy() for k, p in zip(("a", "b") if head == "logp_bias" else ("W", "b"), params)}


def _head_logp(params, X, n_opt):
    if "a" in params:
        S = X[:, :10].astype(np.float64) * params["a"] + params["b"]
    else:
        S = X.astype(np.float64) @ params["W"] + params["b"]
    return common.masked_log_softmax(S, n_opt)


# ------------------------------------------------------------------------------------- public interface
def default_cfg():
    return {"blocks": ["logp", "lens", "hid"], "P": "a", "S": [1, 2, 3], "lam": 1e-2, "head": "multinomial"}


def fit(train_feats, train_labels, cfg, pca=None):
    """Fit the probe. PCA (if hidden features are used) is fit on train_feats only unless `pca` is given."""
    cfg = dict(cfg)
    if "hid" in cfg["blocks"] and pca is None:
        pca = fit_pcas(train_feats, cfg["P"], cfg["S"])
    X = design(train_feats, cfg, pca)
    params = _fit_head(X, train_labels, train_feats["n_opt"], cfg["lam"], cfg.get("head", "multinomial"))
    return {"cfg": cfg, "pca": pca, "params": params}


def predict(state, feats):
    X = design(feats, state["cfg"], state["pca"])
    logp = _head_logp(state["params"], X, feats["n_opt"])
    return logp.argmax(1), np.exp(logp)


def predict_logp(state, feats):
    return _head_logp(state["params"], design(feats, state["cfg"], state["pca"]), feats["n_opt"])


# ------------------------------------------------------------------------------------------ CV machinery
FEAT_KEYS = ["letter_logp", "lens_a", "lens_p", "h_ans", "h_par", "n_opt"]


def take(feats, idx):
    out = {k: feats[k][idx] for k in FEAT_KEYS}
    if "_lens_cache" in feats:
        out["_lens_cache"] = feats["_lens_cache"][idx]
    return out


def _acc_ce(logp, y):
    return float((logp.argmax(1) == y).mean()), float(-logp[np.arange(len(y)), y].mean())


class CV:
    """Grouped K-fold CV over a fixed fold vector, with cached per-fold PCA and design matrices."""

    def __init__(self, feats, y, folds, n_layers=6, log=print):
        self.f, self.y, self.folds, self.log = feats, np.asarray(y), np.asarray(folds), log
        self.K = sorted(set(self.folds.tolist()))
        self.n_layers = n_layers
        self._pca = {}

    def pca(self, k, P):
        if (k, P) not in self._pca:
            tr = np.where(self.folds != k)[0]
            t = time.time()
            self._pca[(k, P)] = fit_pcas(take(self.f, tr), P, list(range(self.n_layers)))
            self.log(f"  pca fold={k} P={P} {time.time() - t:.1f}s")
        return self._pca[(k, P)]

    def oof(self, cfg):
        logp = np.full((len(self.y), 10), -np.inf, dtype=np.float32)
        states = []
        for k in self.K:
            tr, va = np.where(self.folds != k)[0], np.where(self.folds == k)[0]
            pca = self.pca(k, cfg["P"]) if "hid" in cfg["blocks"] else None
            st = fit(take(self.f, tr), self.y[tr], cfg, pca=pca)
            logp[va] = predict_logp(st, take(self.f, va))
            states.append(st)
        return logp, states

    def score(self, cfg):
        logp, _ = self.oof(cfg)
        return _acc_ce(logp, self.y)

    def score_many(self, cfgs, n_jobs=1):
        """(acc, ce) for each cfg; (cfg, fold) fits run in a fork pool of single-threaded workers."""
        for P in sorted({c["P"] for c in cfgs if "hid" in c["blocks"]}):
            for k in self.K:
                self.pca(k, P)  # computed in the parent so forked workers share it
        tasks = [(i, k) for i in range(len(cfgs)) for k in self.K]
        global _CV_CTX
        _CV_CTX = (self, cfgs)
        if n_jobs > 1 and len(tasks) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(n_jobs, len(tasks)), initializer=_worker_init) as pool:
                outs = pool.map(_fold_task, tasks, chunksize=1)
        else:
            outs = [_fold_task(t) for t in tasks]
        res = []
        for i in range(len(cfgs)):
            logp = np.full((len(self.y), 10), -np.inf, dtype=np.float32)
            for (j, k), (va, lp) in zip(tasks, outs):
                if j == i:
                    logp[va] = lp
            res.append(_acc_ce(logp, self.y))
        return res


_CV_CTX = None


def _worker_init():
    torch.set_num_threads(1)


def _fold_task(t):
    i, k = t
    cv, cfgs = _CV_CTX
    cfg = cfgs[i]
    tr, va = np.where(cv.folds != k)[0], np.where(cv.folds == k)[0]
    pca = cv._pca[(k, cfg["P"])] if "hid" in cfg["blocks"] else None
    st = fit(take(cv.f, tr), cv.y[tr], cfg, pca=pca)
    return va, predict_logp(st, take(cv.f, va))


def cfg_name(c):
    s = "+".join(c["blocks"])
    if "hid" in c["blocks"]:
        sets = layer_sets()
        sname = next((k for k, v in sets.items() if v == list(c["S"])), str(c["S"]))
        s += f"|P={c['P']}|S={sname}"
    return s + f"|lam={c['lam']:g}"


def select(cv, blocks=("logp", "lens", "hid"), lams=None, max_ext=2, log=print, n_jobs=1):
    """CV grid over P x S x lam (+ grid-edge rule on lam for the best (P,S)). Returns best cfg and table."""
    lams = list(lams or BASE_LAMS)
    table = {}
    shapes = []
    if "hid" in blocks:
        for P in ("a", "p"):
            for sname, S in layer_sets().items():
                shapes.append({"blocks": list(blocks), "P": P, "S": S})
    else:
        shapes.append({"blocks": list(blocks), "P": None, "S": []})

    def run(c):
        name = cfg_name(c)
        if name not in table:
            t = time.time()
            acc, ce = cv.score(c)
            table[name] = {"cfg": c, "acc": acc, "ce": ce}
            log(f"  {name:45s} acc={acc:.4f} ce={ce:.4f} ({time.time() - t:.1f}s)")
        return table[name]

    grid = [dict(sh, lam=lam, head="multinomial") for sh in shapes for lam in lams]
    t = time.time()
    for c, (acc, ce) in zip(grid, cv.score_many(grid, n_jobs=n_jobs)):
        table[cfg_name(c)] = {"cfg": c, "acc": acc, "ce": ce}
        log(f"  {cfg_name(c):45s} acc={acc:.4f} ce={ce:.4f}")
    log(f"  grid of {len(grid)} cfgs x {len(cv.K)} folds: {time.time() - t:.1f}s")
    key = lambda r: (r["acc"], -r["ce"])  # noqa: E731
    best = max(table.values(), key=key)
    edge = {"extended": [], "at_edge_final": False}
    cur = sorted(lams)
    for _ in range(max_ext):
        lam = best["cfg"]["lam"]
        if lam == cur[0]:
            new = cur[0] / 10
        elif lam == cur[-1]:
            new = cur[-1] * 10
        else:
            break
        cur = sorted(cur + [new])
        edge["extended"].append(new)
        best = max([best, run(dict(best["cfg"], lam=new))], key=key)
    edge["at_edge_final"] = best["cfg"]["lam"] in (cur[0], cur[-1])
    return best, table, edge


# ------------------------------------------------------------------------------------------------- stats
def cluster_bootstrap(correct_a, correct_b, groups, strata, B=10000, seed=0):
    """Paired cluster bootstrap of mean(a)-mean(b), resampling groups within strata. Returns (lo, hi)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(correct_a, float) - np.asarray(correct_b, float)
    cells = {}
    for i, (g, s) in enumerate(zip(groups, strata)):
        cells.setdefault(s, {}).setdefault(g, []).append(i)
    sums, cnts = [], []
    for s in cells:
        gs = list(cells[s].values())
        sums.append(np.array([d[ix].sum() for ix in gs]))
        cnts.append(np.array([len(ix) for ix in gs]))
    out = np.empty(B)
    for b in range(B):
        S = N = 0.0
        for su, cn in zip(sums, cnts):
            j = rng.integers(0, len(su), len(su))
            S += su[j].sum()
            N += cn[j].sum()
        out[b] = S / N
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


# --------------------------------------------------------------------------------------------- drivers
def load_feats(d):
    f = {k: np.asarray(d[k]) for k in FEAT_KEYS}
    f["_lens_cache"] = lens_readout(f["lens_a"], f["lens_p"], f["n_opt"])
    return f


def run_dev(args):
    """Dev mode: all dev items are TRAIN_X fold 0, so we regroup them into 5 grouped folds. Reports
    (i) the flat-CV best config (optimistic, selection on the same folds) and (ii) NESTED CV accuracy
    (outer 5 grouped folds; inner 4-fold grouped CV selects P,S,lam) which is the honest estimate."""
    path = args.dev_path or os.path.join(common.RES, "dev", args.model, "train", "direct_trainx_nps40.pt")
    d = common.load_view(args.model, "direct", "dev", path=path)
    uids = list(d["uids"])
    f = load_feats(d)
    y = np.asarray(d["gold"]).astype(int)
    assert (y >= 0).all()
    groups = common.item_groups(uids)
    subsets = list(d["subset"])
    folds = common.regroup_folds(uids, k=5, seed=0)
    b0 = f["letter_logp"].argmax(1) == y
    log = print
    log(f"[dev {args.model}] N={len(y)} B0 acc={b0.mean():.4f}")
    res = {"model": args.model, "N": len(y), "b0_acc": float(b0.mean())}

    # (i) flat CV grid
    cv = CV(f, y, folds, log=log)
    best, table, edge = select(cv, log=log, n_jobs=args.jobs)
    res["flat_best"] = {"cfg": cfg_name(best["cfg"]), "acc": best["acc"], "ce": best["ce"], "edge": edge}
    for name, blocks in [("lens_only", ("lens",)), ("logp_only", ("logp",))]:
        b, _, _ = select(cv, blocks=blocks, log=log, n_jobs=args.jobs)
        res[f"flat_{name}"] = {"cfg": cfg_name(b["cfg"]), "acc": b["acc"]}
    lb_cfg = {"blocks": ["logp"], "P": None, "S": [], "lam": 0.0, "head": "logp_bias"}
    res["flat_logp_bias"] = {"acc": cv.score(lb_cfg)[0]}
    log(f"[dev] flat best {res['flat_best']}")

    # (ii) nested CV for the full M1 and the ablations
    nested = {}
    for name, blocks in [("m1", ("logp", "lens", "hid")), ("lens_only", ("lens",)),
                         ("hid_only", ("hid",)), ("logp_bias", None)]:
        logp = np.full((len(y), 10), -np.inf, dtype=np.float32)
        chosen = []
        for k in range(5):
            tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
            if blocks is None:
                st = fit(take(f, tr), y[tr], lb_cfg)
            else:
                inner_folds = common.regroup_folds([uids[i] for i in tr], k=4, seed=1)
                icv = CV(take(f, tr), y[tr], inner_folds, log=lambda *a: None)
                ib, _, _ = select(icv, blocks=blocks, log=lambda *a: None, n_jobs=args.jobs)
                chosen.append(cfg_name(ib["cfg"]))
                st = fit(take(f, tr), y[tr], ib["cfg"])
            logp[va] = predict_logp(st, take(f, va))
        corr = logp.argmax(1) == y
        lo, hi = cluster_bootstrap(corr, b0, groups, subsets, B=args.boot)
        nested[name] = {"acc": float(corr.mean()), "delta_vs_b0": float(corr.mean() - b0.mean()),
                        "ci95": [lo, hi], "chosen_per_fold": chosen}
        log(f"[dev nested] {name:10s} acc={corr.mean():.4f} delta={corr.mean() - b0.mean():+.4f} "
            f"CI=[{lo:+.3f},{hi:+.3f}] chosen={chosen}")
        if name == "m1":
            per = {}
            for s in sorted(set(subsets)):
                ix = np.array([x == s for x in subsets])
                per[s] = {"n": int(ix.sum()), "b0": float(b0[ix].mean()), "m1": float(corr[ix].mean())}
            nested[name]["per_subset"] = per
            nested[name]["pred_hist"] = np.bincount(logp.argmax(1), minlength=4)[:4].tolist()
    res["nested"] = nested
    res["gold_hist"] = np.bincount(y, minlength=4)[:4].tolist()
    res["b0_pred_hist"] = np.bincount(f["letter_logp"].argmax(1), minlength=4)[:4].tolist()
    out = os.path.join(common.RES, "dev", args.model, "m1_probe_ans_dev.json")
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"wrote {out}")


def run_full(args):
    t0 = time.time()
    dtr = common.load_view(args.model, "direct", "trainx", tag=args.tag, path=args.trainx_path)
    uids = list(dtr["uids"])
    f = load_feats(dtr)
    y = np.asarray(dtr["gold"]).astype(int)
    assert (y >= 0).all()
    folds = common.cv_folds(uids)
    if len(set(folds.tolist())) < 2:  # smoke test on a fold-0-only dev file
        assert args.trainx_path, "TRAIN_X must span the 5 split folds"
        folds = common.regroup_folds(uids, k=5, seed=0)
    n_layers = f["h_ans"].shape[1]
    out_dir = args.out_dir or os.path.join(common.RES, args.model, "preds")
    ck = os.path.join(out_dir, "m1_ckpt")
    os.makedirs(ck, exist_ok=True)
    cv = CV(f, y, folds, n_layers=n_layers)
    best, table, edge = select(cv, n_jobs=args.jobs)
    cfg = best["cfg"]
    print(f"[{args.model}] selected {cfg_name(cfg)} CV acc={best['acc']:.4f} (B0 TRAIN_X "
          f"{(f['letter_logp'].argmax(1) == y).mean():.4f})")
    with open(os.path.join(ck, "cv_table.json"), "w") as fh:
        json.dump({k: {"acc": v["acc"], "ce": v["ce"]} for k, v in table.items()}, fh, indent=1)
    oof, fold_states = cv.oof(cfg)
    del dtr
    # TEST (gold is -1 and never used here)
    dte = common.load_view(args.model, "direct", "test", tag=args.tag, path=args.test_path)
    assert (np.asarray(dte["gold"]) == -1).all(), "TEST features must be blinded"
    fte = load_feats(dte)
    test_uids = list(dte["uids"])
    refit = fit(f, y, cfg)
    test_logp = predict_logp(refit, fte)
    foldavg = np.mean([predict_logp(s, fte) for s in fold_states], axis=0)
    foldavg = common.masked_log_softmax(np.nan_to_num(foldavg, neginf=-1e9), fte["n_opt"])
    meta = {"method": METHOD, "model": args.model, "cfg": cfg_name(cfg), "cfg_raw": cfg, "cv_acc": best["acc"],
            "cv_ce": best["ce"], "grid_edge": edge, "b0_trainx_acc": float((f["letter_logp"].argmax(1) == y).mean()),
            "cv_table": {k: [v["acc"], v["ce"]] for k, v in table.items()}, "train_items": len(y),
            "test_items": len(test_uids), "runtime_s": None, "cost_forward_passes": 1}
    # ablations with the same selected P, S, lam
    abl = {"lensonly": dict(cfg, blocks=["lens"]), "hidonly": dict(cfg, blocks=["hid"]),
           "logpbias": {"blocks": ["logp"], "P": None, "S": [], "lam": 0.0, "head": "logp_bias"}}
    for name, c in abl.items():
        o, _ = cv.oof(c)
        st = fit(f, y, c, pca=refit["pca"] if "hid" in c["blocks"] else None)
        a_acc, a_ce = _acc_ce(o, y)
        common.write_preds(args.model, f"{METHOD}__abl_{name}", test_uids, predict_logp(st, fte), uids, o, out_dir=out_dir,
                           meta={"method": f"{METHOD}__abl_{name}", "cfg_raw": c, "cv_acc": a_acc, "cv_ce": a_ce})
        meta[f"abl_{name}_cv_acc"] = a_acc
    meta["runtime_s"] = time.time() - t0
    p = common.write_preds(args.model, METHOD, test_uids, test_logp, uids, oof, meta=meta,
                           extra={"test_logp_foldavg": foldavg}, out_dir=out_dir)
    print(f"wrote {p} ({meta['runtime_s']:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(common.MODELS))
    ap.add_argument("--tag", default="base")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev_path", default=None)
    ap.add_argument("--trainx_path", default=None, help="smoke tests only")
    ap.add_argument("--test_path", default=None, help="smoke tests only (gold must be -1)")
    ap.add_argument("--out_dir", default=None, help="override results/boost/<model>/preds")
    ap.add_argument("--threads", type=int, default=4, help="torch threads in the parent (refits)")
    ap.add_argument("--jobs", type=int, default=12, help="single-threaded CV worker processes")
    ap.add_argument("--boot", type=int, default=10000)
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "M1 is CPU only"
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)
    run_dev(args) if args.dev else run_full(args)


if __name__ == "__main__":
    main()
