"""M2 m2_probe_opt: listwise per-option probe (protocol reports/09_boost_protocol.md, section 5, M2).

CPU only (run with CUDA_VISIBLE_DEVICES=""). Secondary method.

For option j of item i, p_j is the PCA-512 projection (per layer, fit on TRAIN_X option rows only, no
labels) of h_opt_j, the hidden state at the option-end token, at the 6 selected layers; z(.) standardises
each PCA component with TRAIN_X statistics. For a layer set S the per-option feature is
    phi_j = [z(p_j), z(p_j) - mean_k z(p_k)]            (k over the item's own options)
and the option score is
    s_j = f(phi_j) + beta * letter_logp_j               (letter_logp: frozen B0 readout, -inf -> -30)
with a softmax cross-entropy over the item's own options. There is NO explicit per-letter parameter.
h_opt lines start with "(A"/"(B".., so f can still learn a letter prior implicitly (not letter-agnostic).

Grid (pre-registered, reduced): S in {best M1 single layer at position a, mid-3 (2nd-4th selected), all-6};
f linear with weight decay in {1e-4,1e-3,1e-2,1e-1}; then f = MLP(256, GELU, dropout 0.1) for the best S only,
same weight decays. Adam lr 1e-3, 30 epochs; full batch (linear) or minibatch 256 items (MLP). Selection by
5-fold grouped CV accuracy on TRAIN_X (split folds), CE breaks ties. Grid-edge rule: if the chosen decay is at
an edge, extend one decade in that direction (CV only, at most twice), logged in meta.

Outputs (results/boost/<model>/preds/m2_probe_opt.npz via common.write_preds):
  logp            refit-on-all-TRAIN_X TEST log-probs (M2's own TEST predictions)
  oof_uids/oof_logp  out-of-fold TRAIN_X log-probs of the selected config (input f6 to M3 on ROTSUB)
  extra: test_logp_foldavg  renormalised mean of the 5 fold models' TEST log-probs (M3's TEST input)
         loso_test_logp     TEST log-probs from the model trained without the item's own subset
Meta json: CV table, chosen config, grid-edge log, letter histograms, balanced-letter accuracy, LOSO table
(on TRAIN_X; TEST scoring is evaluate.py's job -- this module never reads TEST gold).

Per (config, fold) results are checkpointed in results/boost/<model>/m2_ckpt/ so a background run resumes.

Interface (common to all method modules):
  fit(train_feats, train_labels, cfg) -> state
  predict(state, feats) -> (pred_letter_idx [n], prob [n,10])
where feats is a direct-view dict (or a take_items() slice of one).

Usage:
  python boost/methods/m2_probe_opt.py --model qwen05            # full run (needs direct_trainx/test.pt)
  python boost/methods/m2_probe_opt.py --model qwen05 --dev      # train-only dev file, regrouped 5-fold CV
"""
import argparse
import hashlib
import json
import os
import sys
import time

_THREADS = "16"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, _THREADS)  # avoid BLAS oversubscription on the shared 80-core box

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C  # noqa: E402

METHOD = "m2_probe_opt"
NOPT = 10
WD_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
LR = 1e-3
EPOCHS = 30
MLP_HIDDEN = 256
MLP_DROPOUT = 0.1
MLP_BATCH = 256
PCA_DIM = 512
SEED = 0


# ----------------------------------------------------------------------------------------------------------
# data handling
# ----------------------------------------------------------------------------------------------------------
def take_items(d, idx):
    """Slice a direct-view dict to items idx (keeps h_opt rows consistent with opt_ptr)."""
    idx = np.asarray(idx, dtype=np.int64)
    ptr = np.asarray(d["opt_ptr"], dtype=np.int64)
    rows = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in idx]) if len(idx) else np.zeros(0, np.int64)
    n = np.asarray(d["n_opt"])[idx].astype(np.int64)
    out = {
        "uids": [d["uids"][i] for i in idx],
        "subset": [d["subset"][i] for i in idx],
        "n_opt": n,
        "gold": np.asarray(d["gold"])[idx],
        "letter_logp": np.asarray(d["letter_logp"])[idx],
        "h_opt": np.asarray(d["h_opt"])[rows],
        "opt_ptr": np.concatenate([[0], np.cumsum(n)]),
    }
    if "opt_spill" in d:
        out["opt_spill"] = np.asarray(d["opt_spill"])[rows]
    return out


def check_view(d):
    n = np.asarray(d["n_opt"]).astype(np.int64)
    ptr = np.asarray(d["opt_ptr"], dtype=np.int64)
    assert ptr[0] == 0 and (np.diff(ptr) == n).all() and ptr[-1] == len(d["h_opt"]), "opt_ptr inconsistent"
    if "opt_ok" in d:
        assert np.asarray(d["opt_ok"]).all(), "opt_ok assert failed in feature file"
    assert n.max() <= NOPT


class PCAZ:
    """Per-layer PCA (TRAIN rows only, unsupervised) followed by per-component standardisation."""

    def fit(self, h_opt, dim=PCA_DIM):
        """Exact PCA via eigendecomposition of the (float64) covariance; deterministic."""
        self.layers = []
        R, Lsel, d = h_opt.shape
        k = int(min(dim, d, R - 1))
        for l in range(Lsel):
            X = np.asarray(h_opt[:, l, :], dtype=np.float64)
            mean = X.mean(0)
            cov = np.zeros((d, d))
            for i in range(0, R, 8192):
                B = X[i:i + 8192] - mean
                cov += B.T @ B
            cov /= max(R - 1, 1)
            w, V = np.linalg.eigh(cov)
            order = np.argsort(w)[::-1][:k]
            comp = V[:, order].T
            comp *= np.sign(comp[np.arange(k), np.abs(comp).argmax(1)])[:, None]  # sign convention
            sd = np.sqrt(np.maximum(w[order], 0)) + 1e-6
            self.layers.append((mean.astype(np.float32), comp.astype(np.float32),
                                np.zeros(k, np.float32), sd.astype(np.float32)))
        self.k = k
        return self

    def transform(self, h_opt):
        out = np.empty((h_opt.shape[0], len(self.layers), self.k), dtype=np.float32)
        for l, (mean, comp, mu, sd) in enumerate(self.layers):
            X = np.asarray(h_opt[:, l, :], dtype=np.float32)
            out[:, l, :] = ((X - mean) @ comp.T - mu) / sd
        return out


def item_index(n_opt):
    n = np.asarray(n_opt).astype(np.int64)
    item = np.repeat(np.arange(len(n)), n)
    pos = np.concatenate([np.arange(k) for k in n]) if len(n) else np.zeros(0, np.int64)
    return item, pos


def make_phi(z, n_opt, S):
    """z [R,6,k] standardised PCA rows -> phi [R, 2*k*|S|] = [z, z - item mean]."""
    zz = z[:, list(S), :].reshape(z.shape[0], -1)
    item, _ = item_index(n_opt)
    n = np.asarray(n_opt).astype(np.float32)
    sums = np.zeros((len(n), zz.shape[1]), dtype=np.float32)
    np.add.at(sums, item, zz)
    mean = sums / n[:, None]
    return np.concatenate([zz, zz - mean[item]], axis=1)


# ----------------------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------------------
def _torch():
    import torch
    return torch


def _build(kind, D):
    torch = _torch()
    nn = torch.nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            if kind == "linear":
                self.f = nn.Linear(D, 1, bias=False)  # a bias is constant within an item -> dropped
                nn.init.zeros_(self.f.weight)
            else:
                self.f = nn.Sequential(nn.Linear(D, MLP_HIDDEN), nn.GELU(), nn.Dropout(MLP_DROPOUT),
                                       nn.Linear(MLP_HIDDEN, 1, bias=False))
            self.beta = nn.Parameter(torch.ones(()))

        def forward(self, phi, item, pos, ll, n_items):
            s = self.f(phi).squeeze(-1)
            S = torch.full((n_items, NOPT), float("-inf"), dtype=s.dtype)
            S[item, pos] = s
            return S + self.beta * ll

    return Scorer()


def _ll(letter_logp):
    ll = np.asarray(letter_logp, dtype=np.float32).copy()
    ll[~np.isfinite(ll)] = C.NEG
    return ll


def train_scorer(phi, n_opt, letter_logp, y, kind, wd, seed=SEED, threads=16):
    """Adam(lr 1e-3, weight_decay=wd) for 30 epochs; full batch (linear) or 256-item minibatches (MLP)."""
    torch = _torch()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    N = len(n_opt)
    item, pos = item_index(n_opt)
    ptr = np.concatenate([[0], np.cumsum(np.asarray(n_opt).astype(np.int64))])
    model = _build(kind, phi.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=wd)
    PHI = torch.from_numpy(phi)
    LL = torch.from_numpy(_ll(letter_logp))
    Y = torch.from_numpy(np.asarray(y, dtype=np.int64))
    mask_inf = torch.from_numpy(np.arange(NOPT)[None, :] >= np.asarray(n_opt)[:, None])
    LL = LL.masked_fill(mask_inf, 0.0)  # -inf handled by the scatter mask
    ce = torch.nn.functional.cross_entropy
    model.train()
    for ep in range(EPOCHS):
        if kind == "linear":
            batches = [np.arange(N)]
        else:
            perm = rng.permutation(N)
            batches = [perm[i:i + MLP_BATCH] for i in range(0, N, MLP_BATCH)]
        for b in batches:
            b = np.sort(b)
            rows = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in b])
            loc = np.repeat(np.arange(len(b)), np.asarray(n_opt)[b].astype(np.int64))
            out = model(PHI[rows], torch.from_numpy(loc), torch.from_numpy(pos[rows]), LL[b], len(b))
            loss = ce(out, Y[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def score_scorer(model, phi, n_opt, letter_logp):
    torch = _torch()
    item, pos = item_index(n_opt)
    LL = torch.from_numpy(_ll(letter_logp))
    mask_inf = torch.from_numpy(np.arange(NOPT)[None, :] >= np.asarray(n_opt)[:, None])
    LL = LL.masked_fill(mask_inf, 0.0)
    with torch.inference_mode():
        out = model(torch.from_numpy(phi), torch.from_numpy(item), torch.from_numpy(pos), LL, len(n_opt))
    return C.masked_log_softmax(out.numpy(), n_opt)


# ----------------------------------------------------------------------------------------------------------
# common method interface
# ----------------------------------------------------------------------------------------------------------
def fit(train_feats, train_labels, cfg):
    """cfg: {'S': [layer idx in 0..5], 'kind': 'linear'|'mlp', 'wd': float, optional 'pcaz': fitted PCAZ}."""
    check_view(train_feats)
    pz = cfg.get("pcaz") or PCAZ().fit(train_feats["h_opt"])
    z = pz.transform(train_feats["h_opt"])
    phi = make_phi(z, train_feats["n_opt"], cfg["S"])
    model = train_scorer(phi, train_feats["n_opt"], train_feats["letter_logp"], train_labels, cfg["kind"],
                         cfg["wd"], threads=cfg.get("threads", 16))
    return {"pcaz": pz, "model": model, "cfg": {k: v for k, v in cfg.items() if k != "pcaz"}}


def predict(state, feats):
    check_view(feats)
    z = state["pcaz"].transform(feats["h_opt"])
    phi = make_phi(z, feats["n_opt"], state["cfg"]["S"])
    lp = score_scorer(state["model"], phi, feats["n_opt"], feats["letter_logp"])
    return lp.argmax(1), np.exp(lp)


# ----------------------------------------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------------------------------------
def acc(lp, y):
    return float((np.asarray(lp).argmax(1) == y).mean())


def mean_ce(lp, y):
    v = -np.asarray(lp)[np.arange(len(y)), y]
    return float(np.mean(np.minimum(v, 50.0)))


def balanced_letter_acc(pred, y):
    rec = [float((pred[y == L] == L).mean()) for L in range(NOPT) if (y == L).any()]
    return float(np.mean(rec))


def letter_hist(pred, n=NOPT):
    return np.bincount(np.asarray(pred), minlength=n)[:n].tolist()


def calib_reference(letter_logp, n_opt, subset, y, folds, l2=1e-3):
    """REPORT-ONLY reference (not M2): conditional logit beta*letter_logp + bias[subset group, letter], i.e. a
    B2-(ii)-style per-group bias + temperature calibration, with the same folds. Separates M2's gain from the
    gain that pure letter-prior calibration would give."""
    torch = _torch()
    g = np.array([C.GROUPS.index(C.SUBSET_GROUP[s]) for s in subset])
    LL = torch.from_numpy(_ll(letter_logp))
    mask = torch.from_numpy(np.arange(NOPT)[None, :] >= np.asarray(n_opt)[:, None])
    oof = np.full((len(y), NOPT), -np.inf, dtype=np.float32)
    for k in range(5):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        beta = torch.ones((), requires_grad=True, dtype=torch.float64)
        bias = torch.zeros((len(C.GROUPS), NOPT), requires_grad=True, dtype=torch.float64)
        opt = torch.optim.LBFGS([beta, bias], max_iter=200, line_search_fn="strong_wolfe")
        Yt = torch.from_numpy(y[tr])

        def score(idx):
            s = beta * LL[idx].double() + bias[torch.from_numpy(g[idx])]
            return s.masked_fill(mask[idx], float("-inf"))

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(score(tr), Yt) + l2 * (bias ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            oof[va] = C.masked_log_softmax(score(va).numpy(), np.asarray(n_opt)[va])
    return oof


# ----------------------------------------------------------------------------------------------------------
# CV driver with per-(config, fold) checkpoints
# ----------------------------------------------------------------------------------------------------------
class Runner:
    def __init__(self, tr, te, folds, ckpt_dir, fingerprint, threads, log):
        self.tr, self.te, self.folds = tr, te, folds
        self.y = np.asarray(tr["gold"]).astype(np.int64)
        assert (self.y >= 0).all()
        self.ckpt, self.threads, self.log = ckpt_dir, threads, log
        os.makedirs(ckpt_dir, exist_ok=True)
        fp_path = os.path.join(ckpt_dir, "fingerprint.json")
        if os.path.exists(fp_path):
            old = json.load(open(fp_path))
            if old != fingerprint:
                raise SystemExit(f"checkpoint dir {ckpt_dir} was made from different inputs; move it away first")
        else:
            json.dump(fingerprint, open(fp_path, "w"), indent=1)
        t = time.time()
        self.pz = PCAZ().fit(tr["h_opt"])  # TRAIN_X rows only, no labels (protocol section 4)
        self.z_tr = self.pz.transform(tr["h_opt"])
        self.z_te = self.pz.transform(te["h_opt"]) if te is not None else None
        log(f"PCA: k={self.pz.k} per layer, rows train={len(self.z_tr)} "
            f"test={0 if te is None else len(self.z_te)} ({time.time() - t:.0f}s)")
        self.ptr = np.asarray(tr["opt_ptr"], dtype=np.int64)

    def _rows(self, idx):
        return np.concatenate([np.arange(self.ptr[i], self.ptr[i + 1]) for i in idx])

    def _phi(self, z, n_opt, S):
        return make_phi(z, n_opt, S)

    def run_fold(self, key, cfg, k, train_idx, val_idx):
        """Fit on train_idx, score val_idx (+ TEST); checkpointed."""
        p = os.path.join(self.ckpt, f"{key}_f{k}.npz")
        if os.path.exists(p):
            r = np.load(p)
            return r["val_lp"], (r["test_lp"] if "test_lp" in r.files else None)
        t = time.time()
        tr, n = self.tr, np.asarray(self.tr["n_opt"])
        phi_tr = self._phi(self.z_tr[self._rows(train_idx)], n[train_idx], cfg["S"])
        model = train_scorer(phi_tr, n[train_idx], tr["letter_logp"][train_idx], self.y[train_idx],
                             cfg["kind"], cfg["wd"], threads=self.threads)
        del phi_tr
        val_lp = None
        if len(val_idx):
            phi_va = self._phi(self.z_tr[self._rows(val_idx)], n[val_idx], cfg["S"])
            val_lp = score_scorer(model, phi_va, n[val_idx], tr["letter_logp"][val_idx])
        test_lp = None
        if self.te is not None:
            phi_te = self._phi(self.z_te, self.te["n_opt"], cfg["S"])
            test_lp = score_scorer(model, phi_te, self.te["n_opt"], self.te["letter_logp"])
        arrs = {"val_lp": val_lp if val_lp is not None else np.zeros((0, NOPT), np.float32)}
        if test_lp is not None:
            arrs["test_lp"] = test_lp
        np.savez(p + ".tmp.npz", **arrs)
        os.replace(p + ".tmp.npz", p)
        self.log(f"  {key} fold {k}: {time.time() - t:.1f}s")
        return arrs["val_lp"], test_lp

    def cv(self, cfg):
        key = cfg_key(cfg)
        N = len(self.y)
        oof = np.full((N, NOPT), -np.inf, dtype=np.float32)
        test_lps = []
        for k in range(5):
            va = np.where(self.folds == k)[0]
            trn = np.where(self.folds != k)[0]
            v, t = self.run_fold(key, cfg, k, trn, va)
            oof[va] = v
            if t is not None:
                test_lps.append(t)
        return oof, test_lps


def cfg_key(cfg):
    S = "-".join(str(s) for s in cfg["S"])
    return f"{cfg['kind']}_S{S}_wd{cfg['wd']:.0e}"


def select(cands):
    """cands: list of dicts with cv_acc, cv_ce -> best (accuracy, then lower CE)."""
    return max(cands, key=lambda c: (round(c["cv_acc"], 10), -c["cv_ce"]))


def grid_stage(runner, S_list, kind, log, table):
    """Run kind over S_list x WD_GRID, apply grid-edge rule to the winner's decay; returns best row."""
    rows = []
    for S in S_list:
        for wd in WD_GRID:
            cfg = {"S": list(S), "kind": kind, "wd": wd}
            oof, _ = runner.cv(cfg)
            r = {"key": cfg_key(cfg), "S": list(S), "kind": kind, "wd": wd,
                 "cv_acc": acc(oof, runner.y), "cv_ce": mean_ce(oof, runner.y)}
            rows.append(r)
            log(f"{r['key']:28s} cv_acc={r['cv_acc']:.4f} cv_ce={r['cv_ce']:.4f}")
    best = select(rows)
    edge_log = []
    lo, hi = min(WD_GRID), max(WD_GRID)
    for _ in range(2):  # grid-edge rule: at most twice
        if best["wd"] <= lo + 1e-15:
            new = lo / 10
            lo = new
        elif best["wd"] >= hi - 1e-15:
            new = hi * 10
            hi = new
        else:
            break
        cfg = {"S": best["S"], "kind": kind, "wd": new}
        oof, _ = runner.cv(cfg)
        r = {"key": cfg_key(cfg), "S": best["S"], "kind": kind, "wd": new,
             "cv_acc": acc(oof, runner.y), "cv_ce": mean_ce(oof, runner.y), "edge_extension": True}
        rows.append(r)
        log(f"{r['key']:28s} cv_acc={r['cv_acc']:.4f} cv_ce={r['cv_ce']:.4f} (grid-edge extension)")
        edge_log.append({"from": best["wd"], "to": new, "S": best["S"], "kind": kind})
        best = select([best, r])
    best = dict(best)
    best["at_grid_edge"] = bool(best["wd"] <= lo + 1e-15 or best["wd"] >= hi - 1e-15)
    table.extend(rows)
    return best, edge_log


def m1_single_layer(model, dev):
    """Best single layer (position a) chosen by M1's CV, if M1's meta exists; else None."""
    base = os.path.join(C.RES, "dev", model, "preds") if dev else os.path.join(C.RES, model, "preds")
    p = os.path.join(base, "m1_probe_ans.json")
    if not os.path.exists(p):
        return None, None
    m = json.load(open(p))
    for k in ("best_single_layer_a", "best_single_layer_pos_a", "best_single_layer"):
        if k in m and m[k] is not None:
            return int(m[k]), p
    # M1 meta: cv_table {"logp+lens+hid|P=a|S=L<i>|lam=..": [acc, ce]}; best single layer at position a
    import re
    best = None
    for name, v in (m.get("cv_table") or {}).items():
        r = re.search(r"\|P=a\|S=L(\d)\|", name)
        if r and name.startswith("logp+lens+hid|"):
            key = (v[0], -v[1])
            if best is None or key > best[0]:
                best = (key, int(r.group(1)))
    return (best[1] if best else None), p


# ----------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--dev", action="store_true",
                    help="use results/boost/dev/<model>/train/direct_trainx_nps40.pt (TRAIN_X fold 0 only) "
                         "with regrouped 5-fold CV; no TEST")
    ap.add_argument("--dev_path", default=None)
    ap.add_argument("--m1_layer", type=int, default=None, help="index 0..5 into the selected layers")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip_mlp", action="store_true")
    ap.add_argument("--skip_loso", action="store_true")
    args = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "run CPU-only: CUDA_VISIBLE_DEVICES=''"
    t0 = time.time()

    if args.dev:
        p = args.dev_path or os.path.join(C.RES, "dev", args.model, "train", "direct_trainx_nps40.pt")
        tr = C.load_view(args.model, "direct", "trainx", path=p)
        te = None
        folds = C.regroup_folds(tr["uids"])
        out_base = os.path.join(C.RES, "dev", args.model)
        src = [p]
    else:
        tr = C.load_view(args.model, "direct", "trainx")
        te = C.load_view(args.model, "direct", "test")
        folds = C.cv_folds(tr["uids"])
        out_base = os.path.join(C.RES, args.model)
        src = [C.view_path(args.model, "direct", "trainx"), C.view_path(args.model, "direct", "test")]
    check_view(tr)
    if te is not None:
        check_view(te)
        assert (np.asarray(te["gold"]) == -1).all()
    ckpt_dir = os.path.join(out_base, "m2_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    log_path = os.path.join(ckpt_dir, "run.log")

    def log(s):
        line = f"[{time.strftime('%H:%M:%S')}] {s}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    views = [tr] if te is None else [tr, te]  # each file stamped with its OWN creation time (was tr's for both)
    fingerprint = {"inputs": {os.path.basename(s): f"{os.path.getsize(s)}:{v['meta'].get('created')}"
                              for s, v in zip(src, views)},
                   "folds_sha": hashlib.sha256(folds.tobytes()).hexdigest()[:16],
                   "code_version": 2, "epochs": EPOCHS, "lr": LR, "pca": PCA_DIM}
    log(f"M2 {args.model} dev={args.dev} N_train={len(tr['uids'])} N_test={0 if te is None else len(te['uids'])} "
        f"fold sizes={np.bincount(folds).tolist()}")
    runner = Runner(tr, te, folds, ckpt_dir, fingerprint, args.threads, log)
    y = runner.y
    b0 = np.asarray(tr["letter_logp"])
    log(f"B0 (zero-shot) TRAIN accuracy={acc(b0, y):.4f}")

    # --- layer sets ---------------------------------------------------------------------------------------
    m1_layer, m1_src = (args.m1_layer, "cli") if args.m1_layer is not None else m1_single_layer(args.model,
                                                                                                args.dev)
    deviations = []
    if m1_layer is None:
        single = [[l] for l in range(6)]
        deviations.append("M1's best single layer was not available, so all 6 single layers were in M2's grid "
                          "(superset of the registered grid; still selected by train CV only).")
    else:
        single = [[int(m1_layer)]]
    S_list = single + [[1, 2, 3], [0, 1, 2, 3, 4, 5]]
    table = []
    best_lin, edge_lin = grid_stage(runner, S_list, "linear", log, table)
    log(f"best linear: {best_lin['key']} cv_acc={best_lin['cv_acc']:.4f}")
    best, edge_mlp = best_lin, []
    if not args.skip_mlp:
        best_mlp, edge_mlp = grid_stage(runner, [best_lin["S"]], "mlp", log, table)
        log(f"best mlp: {best_mlp['key']} cv_acc={best_mlp['cv_acc']:.4f}")
        best = select([best_lin, best_mlp])
    else:
        deviations.append("MLP stage skipped (--skip_mlp)")
    cfg = {"S": best["S"], "kind": best["kind"], "wd": best["wd"]}
    log(f"SELECTED {cfg_key(cfg)} cv_acc={best['cv_acc']:.4f} (B0 {acc(b0, y):.4f})")

    oof, fold_test = runner.cv(cfg)
    pred_oof = oof.argmax(1)
    subsets = np.array(tr["subset"])
    per_sub = {}
    for s in sorted(set(subsets)):
        m = subsets == s
        per_sub[s] = {"n": int(m.sum()), "b0": acc(b0[m], y[m]), "m2_oof": acc(oof[m], y[m])}
    report = {
        "train_cv": {"b0_acc": acc(b0, y), "m2_oof_acc": acc(oof, y), "m2_oof_ce": mean_ce(oof, y),
                     "b0_balanced_letter_acc": balanced_letter_acc(b0.argmax(1), y),
                     "m2_balanced_letter_acc": balanced_letter_acc(pred_oof, y),
                     "gold_hist": letter_hist(y), "b0_pred_hist": letter_hist(b0.argmax(1)),
                     "m2_pred_hist": letter_hist(pred_oof), "per_subset": per_sub},
    }
    ref = calib_reference(b0, tr["n_opt"], tr["subset"], y, folds)
    report["train_cv"]["ref_calib_groupbias_oof_acc"] = acc(ref, y)
    report["train_cv"]["ref_calib_balanced_letter_acc"] = balanced_letter_acc(ref.argmax(1), y)
    for s in per_sub:
        m = subsets == s
        per_sub[s]["ref_calib"] = acc(ref[m], y[m])
    log(json.dumps(report["train_cv"], default=str))

    # --- refit on all TRAIN_X and TEST predictions -----------------------------------------------------------
    extra = {}
    test_logp = None
    if te is not None:
        allidx = np.arange(len(y))
        _, test_logp = runner.run_fold(cfg_key(cfg), cfg, "refit", allidx, np.zeros(0, np.int64))
        fa = np.mean(np.stack(fold_test), 0)
        extra["test_logp_foldavg"] = C.masked_log_softmax(fa, te["n_opt"])
        report["test_pred_hist_refit"] = letter_hist(test_logp.argmax(1))
        report["test_pred_hist_foldavg"] = letter_hist(extra["test_logp_foldavg"].argmax(1))
        report["test_pred_hist_b0"] = letter_hist(np.asarray(te["letter_logp"]).argmax(1))

    # --- leave-one-subset-out (secondary): train on TRAIN_X minus subset s, score subset s ---------------------
    if not args.skip_loso:
        loso = {}
        loso_test = np.full((0 if te is None else len(te["uids"]), NOPT), -np.inf, dtype=np.float32)
        te_sub = np.array(te["subset"]) if te is not None else None
        for s in sorted(set(subsets)):
            va = np.where(subsets == s)[0]
            trn = np.where(subsets != s)[0]
            v, t = runner.run_fold(cfg_key(cfg), cfg, f"loso-{s}", trn, va)
            loso[s] = {"n": int(len(va)), "b0": acc(b0[va], y[va]), "m2_loso": acc(v, y[va]),
                       "m2_in_dist_oof": per_sub[s]["m2_oof"]}
            if t is not None:
                m = te_sub == s
                loso_test[m] = t[m]
            log(f"LOSO {s:22s} n={len(va):5d} B0={loso[s]['b0']:.3f} M2_loso={loso[s]['m2_loso']:.3f} "
                f"M2_oof={per_sub[s]['m2_oof']:.3f}")
        report["loso_trainx"] = loso
        if te is not None:
            extra["loso_test_logp"] = loso_test

    meta = {
        "method": METHOD, "model": args.model, "dev": args.dev, "selected": best, "cv_table": table,
        "grid_edge_log": edge_lin + edge_mlp, "at_grid_edge": best.get("at_grid_edge", False),
        "m1_single_layer": m1_layer, "m1_source": m1_src, "layers_abs": C.LAYERS[args.model],
        "pca_k": runner.pz.k, "hyper": {"lr": LR, "epochs": EPOCHS, "mlp_hidden": MLP_HIDDEN,
                                         "mlp_dropout": MLP_DROPOUT, "mlp_batch": MLP_BATCH, "seed": SEED},
        "deviations": deviations, "report": report, "runtime_s": time.time() - t0,
        "inputs": fingerprint["inputs"], "test_logp_is": "refit on all TRAIN_X",
        "extra_keys": {"test_logp_foldavg": "renormalised mean of 5 fold-model log-probs (M3 TEST input)",
                       "loso_test_logp": "model trained without the item's own subset"},
    }
    if te is not None:
        path = C.write_preds(args.model, METHOD, te["uids"], test_logp, oof_uids=tr["uids"], oof_logp=oof,
                             meta=meta, extra=extra)
    else:
        path = C.write_preds(args.model, METHOD, tr["uids"][:0], np.zeros((0, NOPT), np.float32),
                             oof_uids=tr["uids"], oof_logp=oof, meta=meta,
                             out_dir=os.path.join(out_base, "preds"))
    log(f"wrote {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
