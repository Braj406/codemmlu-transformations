"""M3 m3_stack: L2 conditional-logit stacker over per-option features (PRIMARY, frozen model).

Protocol: reports/09_boost_protocol.md, section 5 "M3". CPU only (run with CUDA_VISIBLE_DEVICES="").

Per-option features for option j of item i (all log-probs clipped at common.NEG = -30 for valid options):
  f1  direct letter_logp_j                                  (B0 readout)
  f2  rotation nanmean over shifts of rot_logp[:, s, j]     (2309.03882 / 2308.11483 permutation averaging)
  f3  rotation std over shifts (0 if only one shift)
  f4  PriDe-debiased logp_j = f1_j - log prior[j], renormalised (2309.03882 Eq. 7-8; prior estimated as in B4)
  f5  M1 (m1_probe_ans) log-prob of letter j   -- OOF on ROTSUB, 5-fold-model average on TEST
  f6  M2 (m2_probe_opt) log-prob of option j   -- same provenance as f5
  f7  one-hot (subset group x letter position)  -- the letter-prior / bias term (cf. 2309.17249, 2102.09690)
  int f1, f2, f5, f6 each x one-hot(subset group) (4 groups) -- added ON TOP of the shared main effect, so the
      L2 penalty shrinks group-specific slopes toward the shared slope.
No surface or length features.

Model: score_ij = w . x_ij, softmax over the item's valid options, loss = mean CE + l2 * ||w||^2 (mean-loss
scale, all weights penalised), L-BFGS. Continuous columns standardised with TRAIN-only mean/sd over valid
options. L2 grid {1e-3,1e-2,1e-1,1} chosen by 5-fold CV ACCURACY on ROTSUB with the split's grouped folds
(CE breaks ties); grid-edge rule: extend one decade at the chosen edge, at most twice.

Interface (shared by all method modules):
  fit(train_feats, train_labels, cfg) -> state      train_feats = {"blocks": {name: [N,10]}, "group": [N] str,
                                                    "n_opt": [N]}; cfg = {"spec": FEATURE_SET, "l2": float}
  predict(state, feats) -> (pred_idx [N], prob [N,10])
  select_l2(...) -> CV over the grid inside train only.

CLI:
  python boost/methods/m3_stack.py --model qwen05            # full run: fit on ROTSUB, predict TEST once
  python boost/methods/m3_stack.py --model qwen05 --dev      # dev: 5-fold grouped CV on the dev TRAIN_X file
  python boost/methods/m3_stack.py --selftest                # synthetic + pilot-file stub tests (no TEST)

This module never reads gold_test.json. TEST gold in feature files is -1 (asserted by common.load_view).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

K = 10
GRID = [1e-3, 1e-2, 1e-1, 1.0]
CONT = ["f1", "f2", "f3", "f4", "f5", "f6"]
INTERACT = ["f1", "f2", "f5", "f6"]

# Ablation ladder (protocol): f1+f7 only, +f2,f3,f4, +f5, +f6, all (= +group interactions).
LADDER = {
    "f1f7": dict(cont=["f1"], f7=True, inter=False),
    "f1f7_rot": dict(cont=["f1", "f2", "f3", "f4"], f7=True, inter=False),
    "f1f7_rot_m1": dict(cont=["f1", "f2", "f3", "f4", "f5"], f7=True, inter=False),
    "f1f7_rot_m1_m2": dict(cont=["f1", "f2", "f3", "f4", "f5", "f6"], f7=True, inter=False),
    "all": dict(cont=["f1", "f2", "f3", "f4", "f5", "f6"], f7=True, inter=True),
}


# --------------------------------------------------------------------------------------------- features
def valid_mask(n_opt):
    return np.arange(K)[None, :] < np.asarray(n_opt)[:, None]


def clip_lp(a, n_opt):
    """[N,10] log-probs -> finite on valid options (clip at NEG), 0 on invalid (masked anyway)."""
    a = np.array(a, dtype=np.float64)
    m = valid_mask(n_opt)
    a = np.where(np.isfinite(a), a, C.NEG)
    a = np.maximum(a, C.NEG)
    return np.where(m, a, 0.0)


def rot_feats(rot_logp, n_opt):
    """f2 = nanmean over shifts, f3 = nanstd over shifts (0 when only one shift is available)."""
    r = np.array(rot_logp, dtype=np.float64)
    r = np.where(np.isneginf(r), C.NEG, r)
    r = np.maximum(r, C.NEG)  # NaN passes through
    cnt = np.sum(np.isfinite(r), axis=1)  # [N,10]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(np.where(np.isfinite(r), r, 0), axis=1) / np.maximum(cnt, 1)
        sq = np.nansum(np.where(np.isfinite(r), (r - mean[:, None, :]) ** 2, 0), axis=1) / np.maximum(cnt, 1)
    std = np.sqrt(sq)
    m = valid_mask(n_opt)
    if np.any(m & (cnt == 0)):
        raise ValueError("rot view: a valid option has no finite rotation row (row 0 missing?)")
    return np.where(m, mean, 0.0), np.where(m, std, 0.0)


def pride_prior(rot_logp, rot_logp_disp, n_opt, idx):
    """B4 PriDe prior (2309.03882) from items idx with n_opt == 4 and all 4 cyclic shifts present.

    Per item: ens[o] = mean_s logp_orig_s[o]; r_{s,d} = logp_disp_s[d] - ens[(d+s) % 4].
    log prior = log_softmax(mean over items and shifts of r)   (protocol B4 formula).
    Paper Eq. 7 gives per-item prior softmax(mean_s logp_disp_s[d]); the ens term is constant in d per item,
    so per item this is identical. The protocol averages in log space across items; the paper averages the
    per-item softmax in probability space (documented deviation, pre-registered in B4).
    Returns (log_prior[4], n_items_used).
    """
    idx = np.asarray(idx)
    sel = idx[np.asarray(n_opt)[idx] == 4]
    ro = np.asarray(rot_logp, dtype=np.float64)[sel][:, :4, :4]
    rd = np.asarray(rot_logp_disp, dtype=np.float64)[sel][:, :4, :4]
    ok = np.isfinite(ro).all(axis=(1, 2)) & np.isfinite(rd).all(axis=(1, 2))
    ro, rd = ro[ok], rd[ok]
    if len(ro) == 0:
        return np.full(4, -np.log(4.0)), 0
    ens = ro.mean(axis=1)  # [M,4] over shifts
    r = np.empty_like(rd)
    for s in range(4):
        for d in range(4):
            r[:, s, d] = rd[:, s, d] - ens[:, (d + s) % 4]
    m = r.mean(axis=(0, 1))
    lp = m - np.log(np.sum(np.exp(m - m.max()))) - m.max()
    return lp, int(len(ro))


def pride_debias(f1, n_opt, log_prior):
    """f4 = log_softmax over valid options of (logp_j - log prior[j]); for n <= 4 the first n prior entries
    are used (renormalisation is implied by the log_softmax); options j >= 4 get no correction."""
    adj = np.zeros(K)
    adj[:4] = log_prior
    s = np.array(f1, dtype=np.float64) - adj[None, :]
    return clip_lp(C.masked_log_softmax(s, n_opt), n_opt)


def _stats(blocks, n_opt, names):
    m = valid_mask(n_opt)
    mu, sd = {}, {}
    for k in names:
        v = blocks[k][m]
        mu[k] = float(v.mean())
        sd[k] = float(v.std()) if v.std() > 1e-8 else 1.0
    return mu, sd


def design(blocks, group, n_opt, spec, mu, sd):
    """Per-option design tensor X [N,10,F] and column names."""
    N = len(n_opt)
    cols, names = [], []
    gidx = np.array([C.GROUPS.index(g) for g in group])
    z = {k: (blocks[k] - mu[k]) / sd[k] for k in spec["cont"]}
    for k in spec["cont"]:
        cols.append(z[k]); names.append(k)
    if spec["f7"]:
        for gi, g in enumerate(C.GROUPS):
            for j in range(K):
                c = np.zeros((N, K)); c[gidx == gi, j] = 1.0
                cols.append(c); names.append(f"f7[{g},{chr(65 + j)}]")
    if spec["inter"]:
        for k in INTERACT:
            if k not in spec["cont"]:
                continue
            for gi, g in enumerate(C.GROUPS):
                cols.append(z[k] * (gidx == gi)[:, None]); names.append(f"{k}x{g}")
    X = np.stack(cols, axis=2)
    # all-zero one-hot columns (letters never valid in a group) get weight 0 from the L2 penalty
    return X, names


# --------------------------------------------------------------------------------------------- model
def _obj(w, X, y, mask, l2):
    s = X @ w
    s = np.where(mask, s, -np.inf)
    mx = s.max(axis=1, keepdims=True)
    e = np.exp(s - mx)
    Z = e.sum(axis=1, keepdims=True)
    p = e / Z
    n = len(y)
    ll = s[np.arange(n), y] - (mx[:, 0] + np.log(Z[:, 0]))
    loss = -ll.mean() + l2 * np.dot(w, w)
    g = np.einsum("nk,nkf->f", p, X) - X[np.arange(n), y].sum(axis=0)
    g = g / n + 2 * l2 * w
    return loss, g


def fit(train_feats, train_labels, cfg):
    """Conditional logit. train_feats: {"blocks", "group", "n_opt"}; cfg: {"spec": dict, "l2": float}."""
    spec, l2 = cfg["spec"], float(cfg["l2"])
    n_opt = np.asarray(train_feats["n_opt"])
    y = np.asarray(train_labels, dtype=np.int64)
    assert (y >= 0).all() and (y < n_opt).all(), "labels must be valid TRAIN gold"
    mu, sd = _stats(train_feats["blocks"], n_opt, spec["cont"])
    X, names = design(train_feats["blocks"], train_feats["group"], n_opt, spec, mu, sd)
    mask = valid_mask(n_opt)
    w0 = np.zeros(X.shape[2])
    if "f1" in names:
        w0[names.index("f1")] = 1.0  # start at B0
    r = minimize(_obj, w0, args=(X, y, mask, l2), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=1000, gtol=1e-7))
    return dict(w=r.x, names=names, mu=mu, sd=sd, spec=spec, l2=l2, converged=bool(r.success),
                n_iter=int(r.nit), train_loss=float(r.fun))


def predict(state, feats):
    n_opt = np.asarray(feats["n_opt"])
    X, _ = design(feats["blocks"], feats["group"], n_opt, state["spec"], state["mu"], state["sd"])
    s = X @ state["w"]
    lp = C.masked_log_softmax(s, n_opt)
    prob = np.exp(lp.astype(np.float64))
    return np.argmax(lp, axis=1), prob


def _subset(feats, idx):
    return {"blocks": {k: v[idx] for k, v in feats["blocks"].items()},
            "group": [feats["group"][i] for i in idx], "n_opt": np.asarray(feats["n_opt"])[idx]}


def cv_eval(feats_for_fold, y, folds, spec, l2):
    """OOF log-probs. feats_for_fold(k) returns the full feature dict where any fold-dependent block (f4 prior,
    nested M1 proxy) was estimated WITHOUT fold k."""
    N = len(y)
    oof = np.full((N, K), -np.inf, dtype=np.float32)
    for k in np.unique(folds):
        F = feats_for_fold(k)
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        st = fit(_subset(F, tr), y[tr], dict(spec=spec, l2=l2))
        _, p = predict(st, _subset(F, te))
        oof[te] = np.log(np.clip(p, 1e-300, None))
    return oof


def score(lp, y):
    acc = float(np.mean(np.argmax(lp, axis=1) == y))
    ce = float(-np.mean(lp[np.arange(len(y)), y]))
    return acc, ce


def select_l2(feats_for_fold, y, folds, spec, grid=GRID, max_ext=2):
    """CV over the L2 grid with the grid-edge rule. Returns (best_l2, table, oof_of_best, edge_info)."""
    grid = list(grid)
    table, oofs = {}, {}
    ext = []

    def run(g):
        for l2 in g:
            if l2 not in table:
                oofs[l2] = cv_eval(feats_for_fold, y, folds, spec, l2)
                table[l2] = score(oofs[l2], y)

    run(grid)
    for _ in range(max_ext + 1):
        best = sorted(table, key=lambda l: (-table[l][0], table[l][1]))[0]
        g = sorted(table)
        if best == g[0] and len(ext) < max_ext:
            new = g[0] / 10
        elif best == g[-1] and len(ext) < max_ext:
            new = g[-1] * 10
        else:
            break
        ext.append(new)
        run([new])
    best = sorted(table, key=lambda l: (-table[l][0], table[l][1]))[0]
    g = sorted(table)
    at_edge = best in (g[0], g[-1])
    return best, {str(k): {"cv_acc": v[0], "cv_ce": v[1]} for k, v in sorted(table.items())}, oofs[best], \
        dict(extended=ext, final_at_edge=bool(at_edge))


# --------------------------------------------------------------------------------------------- inputs
def _load_pred(model, method, uids_train, uids_test):
    """M1/M2 inputs: OOF on train uids, 5-fold-model-average on TEST. Returns (train[N,10], test[M,10], note)."""
    p = os.path.join(C.RES, model, "preds", f"{method}.npz")
    if not os.path.exists(p):
        return None, None, f"{method}: missing {p}"
    z = np.load(p, allow_pickle=False)
    oof = dict(zip([str(u) for u in z["oof_uids"]], z["oof_logp"]))
    tr = np.stack([oof[u] for u in uids_train])
    note = f"{method}: OOF from {p}"
    for key in ("logp_foldavg", "test_logp_foldavg", "foldavg_logp"):
        if key in z.files:
            tk = dict(zip([str(u) for u in z["uids"]], z[key]))
            note += f"; TEST input = {key} (5-fold-model average)"
            break
    else:
        tk = dict(zip([str(u) for u in z["uids"]], z["logp"]))
        note += "; WARNING: no fold-average key, TEST input = refit 'logp' (provenance mismatch)"
    te = np.stack([tk[u] for u in uids_test]) if uids_test is not None else None
    return tr, te, note


def _available_spec(spec, have):
    cont = [c for c in spec["cont"] if c in have]
    return dict(cont=cont, f7=spec["f7"], inter=spec["inter"]), [c for c in spec["cont"] if c not in have]


def run_full(model, ladder_names=None):
    t0 = time.time()
    items = C.load_split()["items"]
    gold_train = {u: int(g) for u, g in json.load(open(os.path.join(C.RES, "gold_train.json"))).items()}
    rot_ok = os.path.exists(C.view_path(model, "rot", "rotsub")) and os.path.exists(C.view_path(model, "rot", "test"))
    method = "m3_stack" if rot_ok else "m3_stack_norot"
    Dte = C.load_view(model, "direct", "test")
    te_uids = list(Dte["uids"])
    if rot_ok:
        Rtr = C.load_view(model, "rot", "rotsub"); Rte = C.load_view(model, "rot", "test")
        tr_uids = list(Rtr["uids"])
        assert list(Rte["uids"]) == te_uids
    else:
        tr_uids = C.split_order(lambda it: it["train_x"])
    Dtr = C.load_view(model, "direct", "trainx")
    pos = {u: i for i, u in enumerate(Dtr["uids"])}
    ti = np.array([pos[u] for u in tr_uids])
    y = np.array([gold_train[u] for u in tr_uids])
    assert np.array_equal(y, np.asarray(Dtr["gold"])[ti]), "gold mismatch train file vs gold_train.json"
    n_tr = np.asarray(Dtr["n_opt"])[ti].astype(int)
    n_te = np.asarray(Dte["n_opt"]).astype(int)
    g_tr = [C.SUBSET_GROUP[items[u]["subset"]] for u in tr_uids]
    g_te = [C.SUBSET_GROUP[items[u]["subset"]] for u in te_uids]
    folds = C.cv_folds(tr_uids)

    btr = {"f1": clip_lp(np.asarray(Dtr["letter_logp"])[ti], n_tr)}
    bte = {"f1": clip_lp(Dte["letter_logp"], n_te)}
    del Dtr
    notes = []
    if rot_ok:
        # extract.py leaves rot row 0 NaN when the direct view did not exist at rot time; then f2 would silently
        # drop the unrotated view and the PriDe prior would silently fall back to uniform (0 complete items).
        for R_, n_, nm in ((Rtr, n_tr, "rotsub"), (Rte, n_te, "test")):
            r0 = np.asarray(R_["rot_logp"])[:, 0]
            assert not np.isnan(r0[valid_mask(n_)]).any(), f"rot_{nm}: row 0 (unrotated) missing; re-run extract.py"
        btr["f2"], btr["f3"] = rot_feats(Rtr["rot_logp"], n_tr)
        bte["f2"], bte["f3"] = rot_feats(Rte["rot_logp"], n_te)
        lp_all, n_all = pride_prior(Rtr["rot_logp"], Rtr["rot_logp_disp"], n_tr, np.arange(len(tr_uids)))
        assert n_all > 0, "PriDe prior: no ROTSUB item with n_opt=4 and all 4 shifts finite"
        bte["f4"] = pride_debias(bte["f1"], n_te, lp_all)
        btr["f4"] = pride_debias(btr["f1"], n_tr, lp_all)  # used only for the final refit
        notes.append(f"PriDe prior (all ROTSUB, {n_all} items): {np.round(np.exp(lp_all), 4).tolist()}")
    for f, meth in (("f5", "m1_probe_ans"), ("f6", "m2_probe_opt")):
        a, b, note = _load_pred(model, meth, tr_uids, te_uids)
        notes.append(note)
        if a is not None:
            btr[f], bte[f] = clip_lp(a, n_tr), clip_lp(b, n_te)
    Ftr = {"blocks": btr, "group": g_tr, "n_opt": n_tr}
    Fte = {"blocks": bte, "group": g_te, "n_opt": n_te}

    prior_k = {}

    def feats_for_fold(k):
        if not rot_ok:
            return Ftr
        if k not in prior_k:
            lp, n_used = pride_prior(Rtr["rot_logp"], Rtr["rot_logp_disp"], n_tr, np.where(folds != k)[0])
            prior_k[k] = lp
        b = dict(btr); b["f4"] = pride_debias(btr["f1"], n_tr, prior_k[k])
        return {"blocks": b, "group": g_tr, "n_opt": n_tr}

    b0_cv = score(C.masked_log_softmax(btr["f1"], n_tr).astype(np.float64), y)[0]
    out = {"model": model, "method": method, "train_set": "ROTSUB" if rot_ok else "TRAIN_X",
           "n_train": len(tr_uids), "n_test": len(te_uids), "b0_train_acc": b0_cv, "notes": notes, "ladder": {}}
    for name in (ladder_names or LADDER):
        spec, missing = _available_spec(LADDER[name], btr)
        l2, table, oof, edge = select_l2(feats_for_fold, y, folds, spec)
        st = fit(Ftr, y, dict(spec=spec, l2=l2))
        _, pte = predict(st, Fte)
        lte = np.log(np.clip(pte, 1e-300, None))
        mname = method if name == "all" else f"{method}__abl_{name}"
        if missing:  # never write the primary file name when a pre-registered input is absent
            mname += "__INCOMPLETE"
        meta = dict(spec=spec, missing_features=missing, l2=l2, cv=table, grid_edge=edge,
                    cv_acc=table[str(l2)]["cv_acc"], b0_train_acc=b0_cv, weights=dict(zip(st["names"], st["w"].tolist())),
                    converged=st["converged"], train_set=out["train_set"], notes=notes,
                    runtime_s=time.time() - t0, cost_fwd_per_item="n (rotations)" if rot_ok else 1)
        C.write_preds(model, mname, te_uids, lte, oof_uids=tr_uids, oof_logp=oof, meta=meta)
        out["ladder"][name] = dict(l2=l2, cv_acc=meta["cv_acc"], missing=missing, grid_edge=edge)
        print(f"[{model}] {mname}: L2={l2} ROTSUB-CV acc={meta['cv_acc']:.4f} (B0 {b0_cv:.4f}) missing={missing}",
              flush=True)
    return out


# --------------------------------------------------------------------------------------------- dev
def lens_combined(lens_a, lens_p, n_opt):
    """Per-layer combined lens readout log(exp(a[L]) + exp(a['('] + p[L])), renormalised. [N, L+1, 10]."""
    a = np.asarray(lens_a, dtype=np.float64)
    p = np.asarray(lens_p, dtype=np.float64)
    comb = np.logaddexp(a[:, :, :10], a[:, :, 10:11] + p)
    out = np.empty_like(comb)
    for l in range(comb.shape[1]):
        out[:, l] = C.masked_log_softmax(comb[:, l], n_opt)
    return out


def m1_proxy_fit_predict(lens, f1, n_opt, group, y, tr, te, l2=1e-2):
    """DEV-ONLY stand-in for M1 (lens-only probe): conditional logit on per-layer lens readouts + f1 + letter
    bias, fit on rows tr, log-probs for rows te. Not the real M1 (no hidden-state PCA)."""
    blocks = {f"L{l}": clip_lp(lens[:, l], n_opt) for l in range(lens.shape[1])}
    blocks["f1"] = f1
    spec = dict(cont=list(blocks), f7=True, inter=False)
    F = {"blocks": blocks, "group": group, "n_opt": n_opt}
    st = fit(_subset(F, tr), y[tr], dict(spec=spec, l2=l2))
    _, p = predict(st, _subset(F, te))
    return np.log(np.clip(p, 1e-300, None))


def cluster_bootstrap_delta(correct_a, correct_b, groups, subsets, B=10000, seed=0):
    """Paired cluster bootstrap (groups resampled within subset strata) of mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    d = correct_a.astype(float) - correct_b.astype(float)
    strata = {}
    for i, (g, s) in enumerate(zip(groups, subsets)):
        strata.setdefault(s, {}).setdefault(g, []).append(i)
    sums, cnts = [], []
    for s in strata:
        gl = list(strata[s].values())
        sums.append(np.array([d[ix].sum() for ix in gl])); cnts.append(np.array([len(ix) for ix in gl]))
    N = len(d)
    out = np.empty(B)
    for b in range(B):
        tot, n = 0.0, 0
        for su, cn in zip(sums, cnts):
            j = rng.integers(0, len(su), len(su))
            tot += su[j].sum(); n += cn[j].sum()
        out[b] = tot / n
    return float(d.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def run_dev(model, path=None):
    """5-fold grouped CV on the dev TRAIN_X file (all items are split fold 0, so folds are re-drawn by group with
    common.regroup_folds). The dev file has no rot view and no M1/M2 preds: ladder = f1+f7, f1+f7+inter, and a
    nested DEV-ONLY lens-probe proxy for f5 (fit inside each outer training fold with inner OOF)."""
    import torch
    t0 = time.time()
    p = path or os.path.join(C.RES, "dev", model, "train", "direct_trainx_nps40.pt")
    D = torch.load(p, weights_only=False)
    uids = list(D["uids"]); items = C.load_split()["items"]
    y = np.asarray(D["gold"]).astype(int); assert (y >= 0).all()
    n_opt = np.asarray(D["n_opt"]).astype(int)
    group = [C.SUBSET_GROUP[items[u]["subset"]] for u in uids]
    subsets = [items[u]["subset"] for u in uids]
    dup_groups = C.item_groups(uids)
    folds = C.regroup_folds(uids, k=5, seed=0)
    f1 = clip_lp(D["letter_logp"], n_opt)
    lens = lens_combined(D["lens_a"], D["lens_p"], n_opt)
    b0 = C.masked_log_softmax(f1, n_opt).astype(np.float64)
    b0_correct = np.argmax(b0, 1) == y
    res = {"model": model, "file": p, "n": len(y), "b0_acc": float(b0_correct.mean()), "configs": {}}

    # nested f5 proxy: for outer fold k, rows outside k get inner-OOF values (inner folds = other outer folds),
    # rows in k get a model trained on all rows outside k. So no label of fold k touches its own features.
    f5_cache = {}

    def f5_for(k):
        if k not in f5_cache:
            f5 = np.zeros((len(y), K))
            out_k = np.where(folds != k)[0]; in_k = np.where(folds == k)[0]
            f5[in_k] = m1_proxy_fit_predict(lens, f1, n_opt, group, y, out_k, in_k)
            for j in np.unique(folds[out_k]):
                tr = np.where((folds != k) & (folds != j))[0]; te = np.where(folds == j)[0]
                f5[te] = m1_proxy_fit_predict(lens, f1, n_opt, group, y, tr, te)
            f5_cache[k] = clip_lp(f5, n_opt)
        return f5_cache[k]

    cfgs = {
        "f1f7": dict(cont=["f1"], f7=True, inter=False),
        "f1f7_inter": dict(cont=["f1"], f7=True, inter=True),
        "f1f7_m1proxy": dict(cont=["f1", "f5"], f7=True, inter=False),
        "all_avail(f1,f5proxy,f7,inter)": dict(cont=["f1", "f5"], f7=True, inter=True),
    }
    for name, spec in cfgs.items():
        need5 = "f5" in spec["cont"]

        def ff(k, need5=need5):
            b = {"f1": f1}
            if need5:
                b["f5"] = f5_for(k)
            return {"blocks": b, "group": group, "n_opt": n_opt}
        l2, table, oof, edge = select_l2(ff, y, folds, spec)
        # NOTE: the L2 choice uses the same folds as the reported accuracy (no outer loop), so the reported
        # CV accuracy of the selected L2 is slightly optimistic; the per-L2 table is shown in full.
        corr = np.argmax(oof, 1) == y
        d, lo, hi = cluster_bootstrap_delta(corr, b0_correct, dup_groups, subsets, B=2000)
        bal = balanced_letter_acc(oof, y, n_opt) - balanced_letter_acc(b0, y, n_opt)
        res["configs"][name] = dict(l2=l2, cv_acc=float(corr.mean()), delta_vs_b0=d, ci95=[lo, hi],
                                    balanced_letter_delta=bal, grid=table, grid_edge=edge)
        print(f"[dev {model}] {name:34s} L2={l2:<7g} CV acc={corr.mean():.3f}  B0={b0_correct.mean():.3f}  "
              f"delta={100*d:+.1f} pts [{100*lo:+.1f},{100*hi:+.1f}]  bal-letter delta={100*bal:+.1f}", flush=True)
    # Nested CV (L2 chosen inside each outer training fold) for the configs without the f5 proxy: removes the
    # optimism of choosing L2 on the reporting folds.
    for name in ("f1f7", "f1f7_inter"):
        spec = cfgs[name]
        Ffull = {"blocks": {"f1": f1}, "group": group, "n_opt": n_opt}
        oof = np.full((len(y), K), -np.inf)
        chosen = []
        for k in np.unique(folds):
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            Fin = _subset(Ffull, tr)
            l2, _, _, _ = select_l2(lambda j, Fin=Fin: Fin, y[tr], folds[tr], spec)
            chosen.append(l2)
            st = fit(Fin, y[tr], dict(spec=spec, l2=l2))
            _, pk = predict(st, _subset(Ffull, te))
            oof[te] = np.log(np.clip(pk, 1e-300, None))
        corr = np.argmax(oof, 1) == y
        d, lo, hi = cluster_bootstrap_delta(corr, b0_correct, dup_groups, subsets, B=2000)
        res["configs"][name]["nested"] = dict(cv_acc=float(corr.mean()), delta_vs_b0=d, ci95=[lo, hi], l2s=chosen)
        print(f"[dev {model}] NESTED {name:27s} CV acc={corr.mean():.3f}  delta={100*d:+.1f} pts "
              f"[{100*lo:+.1f},{100*hi:+.1f}]  inner L2s={chosen}", flush=True)
    res["runtime_s"] = time.time() - t0
    return res


def balanced_letter_acc(lp, y, n_opt):
    """Mean over gold letters of per-letter recall."""
    pred = np.argmax(lp, 1)
    return float(np.mean([np.mean(pred[y == L] == L) for L in np.unique(y)]))


# --------------------------------------------------------------------------------------------- selftest
def selftest():
    rng = np.random.default_rng(0)
    # 1) gradient check
    N, F = 50, 5
    X = rng.normal(size=(N, K, F)); n_opt = rng.integers(2, 6, N); mask = valid_mask(n_opt)
    y = np.array([rng.integers(0, n) for n in n_opt]); w = rng.normal(size=F)
    _, g = _obj(w, X, y, mask, 0.1)
    num = np.array([(_obj(w + e, X, y, mask, 0.1)[0] - _obj(w - e, X, y, mask, 0.1)[0]) / 2e-6
                    for e in np.eye(F) * 1e-6])
    assert np.max(np.abs(num - g)) < 1e-5, ("grad", num, g)
    print("selftest: gradient OK", np.max(np.abs(num - g)))
    # 2) PriDe recovers a planted prior with cyclic shifts
    M = 400; true = np.log(np.array([0.1, 0.2, 0.3, 0.4]))
    content = rng.normal(size=(M, 4))
    ro = np.full((M, 7, 10), np.nan); rd = np.full((M, 7, 10), np.nan)
    for s in range(4):
        disp = np.array([[content[i, (d + s) % 4] + true[d] for d in range(4)] for i in range(M)])
        disp = disp - np.log(np.exp(disp).sum(1, keepdims=True))
        rd[:, s, :4] = disp
        for d in range(4):
            ro[:, s, (d + s) % 4] = disp[:, d]
    lp, n_used = pride_prior(ro, rd, np.full(M, 4), np.arange(M))
    assert n_used == M and np.max(np.abs(np.exp(lp) - np.exp(true))) < 1e-6, np.exp(lp)
    print("selftest: PriDe prior recovered", np.round(np.exp(lp), 4))
    # 3) stacker recovers a planted letter bias + signal (synthetic conditional-logit data)
    N = 3000; n_opt = np.full(N, 4); grp = rng.choice(C.GROUPS, N)
    sig = rng.normal(size=(N, K)); bias = np.zeros((4, K)); bias[1, 0] = 1.5
    gi = np.array([C.GROUPS.index(g) for g in grp])
    logits = 2 * sig + bias[gi]
    pr = np.exp(C.masked_log_softmax(logits, n_opt).astype(np.float64))
    y = np.array([rng.choice(K, p=p / p.sum()) for p in pr])
    f1 = clip_lp(C.masked_log_softmax(sig, n_opt), n_opt)
    feats = {"blocks": {"f1": f1}, "group": list(grp), "n_opt": n_opt}
    folds = np.arange(N) % 5
    l2, table, oof, edge = select_l2(lambda k: feats, y, folds, LADDER["f1f7"])
    acc_b0 = np.mean(np.argmax(C.masked_log_softmax(f1, n_opt), 1) == y); acc = np.mean(np.argmax(oof, 1) == y)
    oracle = np.mean(np.argmax(logits[:, :4], 1) == y)
    print(f"selftest: synthetic B0={acc_b0:.3f} stack CV={acc:.3f} oracle={oracle:.3f} L2={l2} edge={edge}")
    assert acc > acc_b0
    # 4) pilot stub: real rot_pilot_lim30 (row 0 filled from direct_pilot_lim40) through f1..f4 + fake f5/f6
    import torch
    sm = os.path.join(C.RES, "dev", "qwen05", "smoke")
    R = torch.load(os.path.join(sm, "rot_pilot_lim30.pt"), weights_only=False)
    Dd = torch.load(os.path.join(sm, "direct_pilot_lim40.pt"), weights_only=False)
    pos = {u: i for i, u in enumerate(Dd["uids"])}
    ix = np.array([pos[u] for u in R["uids"]])
    rl = np.array(R["rot_logp"]); rdp = np.array(R["rot_logp_disp"])
    rl[:, 0] = Dd["letter_logp"][ix]; rdp[:, 0] = Dd["letter_logp"][ix]
    n_opt = np.asarray(R["n_opt"]).astype(int); y = np.asarray(R["gold"]).astype(int)
    items = C.load_split()["items"]
    grp = [C.SUBSET_GROUP[items[u]["subset"]] for u in R["uids"]]
    f1 = clip_lp(rl[:, 0], n_opt); f2, f3 = rot_feats(rl, n_opt)
    # mapping sanity: rot row s, original option o must equal displayed row s, position (o - s) mod n
    for i in range(len(n_opt)):
        n = n_opt[i]
        for s in range(1, n):
            if np.isfinite(rl[i, s, 0]):
                for o in range(n):
                    assert abs(rl[i, s, o] - rdp[i, s, (o - s) % n]) < 1e-6
    lp, n_used = pride_prior(rl, rdp, n_opt, np.arange(len(n_opt)))
    f4 = pride_debias(f1, n_opt, lp)
    fake = clip_lp(C.masked_log_softmax(rng.normal(size=(len(y), K)), n_opt), n_opt)
    blocks = dict(f1=f1, f2=f2, f3=f3, f4=f4, f5=fake, f6=fake)
    F = {"blocks": blocks, "group": grp, "n_opt": n_opt}
    st = fit(F, y, dict(spec=LADDER["all"], l2=0.1))
    pred, prob = predict(st, F)
    assert prob.shape == (len(y), K) and np.allclose(prob.sum(1), 1) and (pred < n_opt).all()
    print(f"selftest: pilot stub OK (30 rot items, PriDe on {n_used} n=4 items: {np.round(np.exp(lp), 3)}; "
          f"{len(st['names'])} features; f2-f1 mean |diff| {np.abs(f2 - f1)[valid_mask(n_opt)].mean():.3f})")
    print("selftest: all passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen05")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--dev_path", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out_json", default=None)
    a = ap.parse_args()
    if a.selftest:
        selftest(); return
    res = run_dev(a.model, a.dev_path) if a.dev else run_full(a.model)
    if a.out_json:
        os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
        json.dump(res, open(a.out_json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
