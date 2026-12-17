"""LTO scale test analysis (go/no-go before P1 pre-registration). CPU only; TRAIN (POOL / lrm_train) items only;
never opens gold_test.json (lq_common.guard_test_gold) and never touches DEV / TEST.

Implements results/lto_q/scale_test/RULE.json (read at run time and copied verbatim into report.json):

  data      qwen15, plan lrm_train (1,500 TRAIN items), variant e, k=4, max_new 768;
            results/lto_q/gen/qwen15/pool_e_m768_k4/shard_*.{jsonl,lat.npy,json}; latents [28, 1536] fp16, every
            layer mean-pooled over the CoT.
  outer CV  GroupKFold, 5 folds x 5 seeds (seed = permutation of the group order). Groups = split_v1 near-duplicate
            groups (reviewer fix: 152 of the 1,500 lrm_train uids share a group with another uid; uid grouping alone
            would put near-duplicates on both sides). Every uid's 4 samples are always in one group, so this is the
            RULE's uid grouping or stricter. Each test question is
            scored by models that never saw it; out-of-fold scores are rank-normalised within each outer test fold
            (so scores of different scorer types can be pooled across folds) and averaged over the 5 seeds.
  latent scorers
            lrm        LRM as lto/lto_analyze.py (sinusoidal positions over the 28-layer sequence, 2-layer Transformer
                       encoder, mean pool, 2-layer ReLU MLP head, BCE), inputs standardised per (layer, dim) with
                       training-fold statistics. CPU-sized (deviation, documented): a learned linear input projection
                       1536 -> 128, d_model 128, 4 heads, FF 256, dropout 0.1, AdamW lr 1e-3 wd 1e-2, batch 64,
                       10 epochs (the paper's d_model 1536 / FF 8960 / lr 5e-6 would take ~30 min per fit on CPU).
            pca64_lr   StandardScaler -> PCA-64 -> StandardScaler -> logistic regression (balanced; C by inner
                       grouped 3-fold CV, pooled AUC), all 28 layers concatenated (as repilot_analysis.py).
            pca64_dm_lr  same on per-question demeaned latents (latent minus the mean of its question's k=4 samples;
                       uses only the question's own unlabeled samples, so it is available at test time).
  chosen latent scorer (primary)
            per outer (seed, fold): inner GroupKFold(3) by the same groups on the OUTER-TRAIN questions only; every latent
            scorer is fit on inner-train and scored on inner-test; the scorer with the highest inner out-of-fold
            within-question AUC (mean over mixed questions) is chosen (ties: pca64_lr, pca64_dm_lr, lrm order), refit
            on the full outer-train and applied to the outer-test fold. The outer test folds are never used to choose.
  non-latent scorers  conf (forced-readout confidence), mean_tok_lp, cot_len, b0_conf (B0 direct confidence;
            constant within a question).
  metrics   question bootstrap (B = --boot, default 2000) 95% CIs: pooled AUC, within-question AUC (pairwise, mean
            over questions with mixed correctness), selection accuracy (top-scored of 4; ties = expectation over the
            tied samples), random pick (mean over samples), majority vote (ties = expectation over tied letters),
            conf-weighted vote (sum of conf per letter; ties = expectation), oracle (any sample correct), B0 direct
            accuracy; paired CIs for selection - MV, selection - random, selection - conf-weighted vote.
            Robustness: the same point metrics per seed (no seed averaging). Per-subset within-q AUC.
            Learning curve of the chosen pipeline (inner selection + refit) on nested random subsamples of each
            outer-train fold (250 / 500 / 1000 questions) plus the full outer-train (1,200 questions in 5-fold CV;
            1,500 training questions are not reachable inside 5-fold CV on 1,500 questions).
  verdict   (RULE.json, verbatim thresholds; primary = chosen-scorer pipeline)
            GO     if within-q AUC >= 0.55 AND (selection - MV) 95% CI lower bound > 0
            WEAK   if within-q AUC >= 0.55 but the selection - MV CI does not exclude 0 from below
                   (RULE text: "CI includes 0"; a CI entirely below 0 is also WEAK and flagged) -> report, no auto go
            NO_GO  if within-q AUC < 0.55

Run (full data):
  CUDA_VISIBLE_DEVICES="" python lto_q/lq_scale_analysis.py
Dry run on the re-pilot (verdict meaningless, proves the pipeline runs; never writes into results/lto_q/scale_test):
  CUDA_VISIBLE_DEVICES="" python lto_q/lq_scale_analysis.py --run_dir results/lto_q/gen/qwen15/pilot_e_m768_k4_nps10 \
      --test --out <scratch dir> --lc_sizes 20,40
Negative control (latent rows permuted within each question; latent within-q AUC must come out ~0.5):
  ... --control shuffle --control_seed 0 --out <scratch dir>
Writes <out>/report.json, report.md, oof_scores.npz and prints "VERDICT: GO|WEAK|NO_GO".
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                     # one thread per worker; parallelism = --n_jobs processes
import argparse, glob, json, math, sys, time, warnings
from collections import Counter
import numpy as np

REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_common as Q  # noqa: E402
Q.guard_test_gold()
warnings.filterwarnings("ignore")

DEFAULT_RUN = os.path.join(REPO, "results/lto_q/gen/qwen15/pool_e_m768_k4")
SCALE_DIR = os.path.join(REPO, "results/lto_q/scale_test")
P_RULE = os.path.join(SCALE_DIR, "RULE.json")
LATENT = ["pca64_lr", "pca64_dm_lr", "lrm"]          # order = tie-break order for the inner choice
NONLAT = ["conf", "mean_tok_lp", "cot_len", "b0_conf"]
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
NPCA = 64
LRM_CFG = {"d_model": 128, "heads": 4, "ff": 256, "layers": 2, "dropout": 0.1, "lr": 1e-3, "wd": 1e-2, "bs": 64,
           "epochs": 10}
K = 4
AUC_MIN = 0.55
# capture comparison (only used with --capture_dir)
CAP_DIR = os.path.join(REPO, "results/lto_q/capture_test")
CAP_DEFAULT = os.path.join(CAP_DIR, "qwen15_pool_e")
P_CAP_RULE = os.path.join(CAP_DIR, "RULE.json")
CAP_POSITIONS = ["full_mean", "last_tok", "last32_mean", "stated_letter", "readout"]


# ============================================================================ loading
def load_data(run_dir, test_mode, allow_partial, model="qwen15"):
    """model: qwen15 (P1 default, unchanged) / qwen05 / qwen3 (P2): the run's HF model id must be that size."""
    import lq_models as LM
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    assert meta["k"] == K and meta["max_new"] == 768 and meta["prompt_variant"] == "e", meta
    assert LM.SIZE_TAG[model] in meta["model"] and LM.size_ok(model, meta["model"]), (model, meta["model"])
    rows, lat = [], []
    shards = sorted(glob.glob(os.path.join(run_dir, "shard_*.jsonl")))
    assert shards, f"no shards in {run_dir}"
    seen = {}
    for f in shards:
        base = f[:-len(".jsonl")]
        assert os.path.exists(base + ".json") and os.path.exists(base + ".lat.npy"), f"{base}: shard incomplete"
        rr = [json.loads(x) for x in open(f)]
        sj = json.load(open(base + ".json"))
        L = np.load(base + ".lat.npy", mmap_mode="r")
        # lat_row alignment: one latent row per sample, each used exactly once
        assert L.shape[0] == len(rr) == sj["n_samples"], (f, L.shape, len(rr), sj["n_samples"])
        assert list(L.shape) == list(sj["lat_shape"]), (f, L.shape, sj["lat_shape"])
        assert sorted(r["lat_row"] for r in rr) == list(range(len(rr))), f"{f}: lat_row not a permutation"
        assert sorted({r["uid"] for r in rr}) == sorted(sj["uids"]), f"{f}: uids differ from shard json"
        for r in rr:
            assert r["uid"] not in seen or seen[r["uid"]] == f, f"uid {r['uid']} in two shards"
            seen[r["uid"]] = f
        X = np.asarray(L[[r["lat_row"] for r in rr]], dtype=np.float32)
        assert np.isfinite(X).all(), f"{f}: non-finite latents"
        lat.append(X)
        rows += rr
    X = np.concatenate(lat)
    for r in rows:   # JSON bools, gold present, correctness consistent
        assert isinstance(r["correct"], bool) and isinstance(r["hit_cap"], bool), r["uid"]
        assert r["gold"] and r["correct"] == (r["pred"] == r["gold"]), r["uid"]
        assert r["variant"] == "e"
    cnt = Counter(r["uid"] for r in rows)
    assert all(c == K for c in cnt.values()), f"not {K} samples per uid: {Counter(cnt.values())}"
    ks = Counter((r["uid"], r["k"]) for r in rows)
    assert max(ks.values()) == 1 and all(r["k"] in range(K) for r in rows), "duplicate / out-of-range (uid, k)"
    # plan membership / leakage
    plan = Q.load_plan(check=True)
    P = Q.parts()
    uids = set(cnt)
    assert not uids & (set(P["dev"]) | set(P["test"]) | set(plan["dev"]) | set(plan["testsub"])), "DEV/TEST uid"
    assert uids <= set(plan["pool"]), "uid outside POOL"
    if not test_mode:
        assert uids <= set(plan["lrm_train"]), "uid outside plan lrm_train"
        assert not uids & set(plan["pilot"]), "pilot uid in the scale-test data"
        if not allow_partial:
            assert uids == set(plan["lrm_train"]), f"only {len(uids)}/{len(plan['lrm_train'])} lrm_train uids present"
    # canonical order: by uid, then k -> arrays reshape to [n_q, K]
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["uid"], rows[i]["k"]))
    rows = [rows[i] for i in order]
    X = X[order]
    return rows, X, meta, plan


def b0_info(model="qwen15"):
    """B0 direct readout of results/boost/<model>/base/direct_trainx.pt (default qwen15 = P1)."""
    import torch
    assert model in ("qwen05", "qwen15", "qwen3"), model
    D = torch.load(os.path.join(Q.RES_BOOST, model, "base", "direct_trainx.pt"), weights_only=False)
    out = {}
    for i, u in enumerate(D["uids"]):
        g = int(D["gold"][i])
        if g < 0:
            continue
        lp = np.asarray(D["letter_logp"][i], float)
        ok = np.isfinite(lp)
        lpf = np.where(ok, lp, -np.inf)
        p = np.exp(lpf - np.logaddexp.reduce(lpf[ok]))
        out[u] = {"pred": Q.LET[int(np.argmax(lpf))], "gold": Q.LET[g], "correct": bool(np.argmax(lpf) == g),
                  "conf": float(p.max())}
    del D
    return out


# ============================================================================ scorers (run in worker processes)
def _within_auc_q(y, s, g):
    """mean within-question pairwise AUC over mixed questions (groups g)."""
    vals = []
    for q in np.unique(g):
        ii = g == q
        c, sc = y[ii], s[ii]
        pos, neg = sc[c == 1], sc[c == 0]
        if len(pos) and len(neg):
            d = pos[:, None] - neg[None, :]
            vals.append(float(((d > 0) + 0.5 * (d == 0)).mean()))
    return float(np.mean(vals)) if vals else float("nan")


def _inner_C(A, y, g):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    best = (-1, 1e-2)
    for C in CS:
        s = []
        for tr, te in GroupKFold(3).split(A, y, g):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                continue
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A[tr], y[tr])
            s.append(roc_auc_score(y[te], m.decision_function(A[te])))
        if s and np.mean(s) > best[0]:
            best = (float(np.mean(s)), C)
    return best[1]


def fit_pca_lr(Ftr, ytr, gtr, Fte, seed):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(set(ytr)) < 2:
        return np.zeros(len(Fte))
    sc = StandardScaler().fit(Ftr)
    A, B = sc.transform(Ftr), sc.transform(Fte)
    p = PCA(min(NPCA, len(A) - 1), random_state=seed, svd_solver="randomized").fit(A)
    A, B = p.transform(A), p.transform(B)
    s2 = StandardScaler().fit(A)
    A, B = s2.transform(A), s2.transform(B)
    C = _inner_C(A, ytr, gtr)
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, ytr).decision_function(B)


def make_lrm(din, c=None):
    """The CPU-sized LRM module (class unchanged from the original fit_lrm; moved here so that trained weights can be
    saved as a state_dict and re-loaded by lq_dev_eval.py)."""
    import torch.nn as nn
    sys.path.insert(0, os.path.join(REPO, "lto"))
    from lto_analyze import SinPE                     # same positional encoding as the paper-config LRM
    c = c or LRM_CFG

    class LRMs(nn.Module):
        def __init__(self, din):
            super().__init__()
            self.inp = nn.Linear(din, c["d_model"])
            self.pe = SinPE(c["d_model"])
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(c["d_model"], c["heads"], c["ff"],
                                                                         dropout=c["dropout"], batch_first=True),
                                             c["layers"])
            self.head = nn.Sequential(nn.Linear(c["d_model"], c["d_model"]), nn.ReLU(), nn.Linear(c["d_model"], 1))

        def forward(self, x):
            return self.head(self.enc(self.pe(self.inp(x))).mean(1)).squeeze(-1)

    return LRMs(din)


def train_lrm(Xtr, ytr, seed, epochs):
    """Training half of fit_lrm (identical operations and RNG order). Returns (model in eval mode, mu, sd) with
    mu / sd the per-(layer, dim) standardisation statistics [1, L, d] of Xtr; (None, None, None) if ytr has one class."""
    import torch, torch.nn as nn
    torch.set_num_threads(1)
    torch.manual_seed(seed); np.random.seed(seed)
    c = LRM_CFG
    if len(set(ytr)) < 2:
        return None, None, None
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-5      # per (layer, dim), train fold
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32)
    m = make_lrm(A.shape[2], c)
    opt = torch.optim.AdamW(m.parameters(), lr=c["lr"], weight_decay=c["wd"])
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), c["bs"]):
            b = perm[i:i + c["bs"]]
            loss = lossf(m(A[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m, mu, sd


def predict_lrm(m, mu, sd, Xte):
    """Scoring half of fit_lrm: standardise with the training statistics, eval-mode forward in chunks of 512."""
    import torch
    torch.set_num_threads(1)
    B = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    m.eval()
    with torch.no_grad():
        out = torch.cat([m(B[i:i + 512]) for i in range(0, len(B), 512)])
    return out.numpy().astype(np.float64)


def fit_lrm(Xtr, ytr, Xte, seed, epochs):
    m, mu, sd = train_lrm(Xtr, ytr, seed, epochs)
    if m is None:
        return np.zeros(len(Xte))
    return predict_lrm(m, mu, sd, Xte)


def fit_scorer(name, X, Fdm, y, g, tr, te, seed, epochs):
    n = len(X)
    if name == "lrm":
        return fit_lrm(np.asarray(X[tr]), y[tr], np.asarray(X[te]), seed, epochs)
    F = (X if name == "pca64_lr" else Fdm).reshape(n, -1)
    return fit_pca_lr(np.asarray(F[tr]), y[tr], g[tr], np.asarray(F[te]), seed)


def run_job(job, X, Fdm, y, q, cvg, epochs):
    """job: dict(kind, seed, fold, size, tr, te). Inner grouped 3-fold choice on tr only, then refit all latent
    scorers on tr and score te. q = question id per sample (within-q AUC); cvg = CV group per sample (near-duplicate
    group of the question; every question's samples share one group, so this is uid grouping or stricter)."""
    from sklearn.model_selection import GroupKFold
    t0 = time.time()
    tr, te, seed = job["tr"], job["te"], job["seed"]
    assert not set(cvg[tr]) & set(cvg[te]), "outer train/test share a CV group"
    inner = {}
    oof = {nm: np.zeros(len(tr)) for nm in LATENT}
    gi = np.random.default_rng(seed * 100 + job["fold"]).permutation(int(cvg.max()) + 1)[cvg[tr]]   # shuffled groups
    for ii, (itr, ite) in enumerate(GroupKFold(3).split(tr, y[tr], gi)):
        assert not set(cvg[tr[itr]]) & set(cvg[tr[ite]])
        for nm in LATENT:
            oof[nm][ite] = fit_scorer(nm, X, Fdm, y, cvg, tr[itr], tr[ite], seed * 1000 + job["fold"] * 10 + ii,
                                      epochs)
    for nm in LATENT:
        inner[nm] = _within_auc_q(y[tr], oof[nm], q[tr])
    finite = {k: v for k, v in inner.items() if np.isfinite(v)}
    chosen = max(LATENT, key=lambda k: (finite.get(k, -1.0), -LATENT.index(k)))
    outer = {nm: fit_scorer(nm, X, Fdm, y, cvg, tr, te, seed * 1000 + job["fold"] * 10 + 9, epochs) for nm in LATENT}
    return {"kind": job["kind"], "seed": seed, "fold": job["fold"], "size": job["size"], "te": te, "inner": inner,
            "chosen": chosen, "outer": outer, "sec": time.time() - t0}


# ============================================================================ metrics (main process)
def _rank01(s):
    from scipy.stats import rankdata
    return rankdata(s) / len(s)


def mv_value(preds, gold, w=None):
    """vote over letters; w = weights (None -> 1); ties = expectation over tied letters."""
    tot = {}
    for i, p in enumerate(preds):
        tot[p] = tot.get(p, 0.0) + (1.0 if w is None else float(w[i]))
    top = max(tot.values())
    win = [p for p, v in tot.items() if abs(v - top) <= 1e-12]
    return float(np.mean([p == gold for p in win]))


class Ctx:
    def __init__(self, rows, b0, B):
        self.nq = len(rows) // K
        self.C = np.array([r["correct"] for r in rows], float).reshape(self.nq, K)
        self.uids = [rows[i * K]["uid"] for i in range(self.nq)]
        self.subset = np.array([rows[i * K]["subset"] for i in range(self.nq)])
        preds = [[rows[i * K + j]["pred"] for j in range(K)] for i in range(self.nq)]
        conf = np.array([r["conf"] for r in rows]).reshape(self.nq, K)
        golds = [rows[i * K]["gold"] for i in range(self.nq)]
        self.mv = np.array([mv_value(preds[i], golds[i]) for i in range(self.nq)])
        self.cwv = np.array([mv_value(preds[i], golds[i], conf[i]) for i in range(self.nq)])
        self.rnd = self.C.mean(1)
        self.orc = self.C.max(1)
        self.b0 = np.array([float(b0[u]["correct"]) for u in self.uids])
        self.mixed = (self.C.sum(1) > 0) & (self.C.sum(1) < K)
        self.B = B
        self.boot_idx = np.random.default_rng(12345).integers(0, self.nq, (B, self.nq))

    def ci(self, v, idx=None):
        v = np.asarray(v, float)
        idx = self.boot_idx if idx is None else idx
        with np.errstate(all="ignore"):
            bs = np.nanmean(v[idx], 1)
        bs = bs[np.isfinite(bs)]
        if not len(bs) or not np.isfinite(v).any():
            return [float("nan")] * 3
        return [float(np.nanmean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    def per_q(self, s):
        """s: [n] scores in canonical order -> (within-q AUC per q (nan if not mixed), selection per q)."""
        S = np.asarray(s, float).reshape(self.nq, K)
        d = S[:, :, None] - S[:, None, :]
        G = (d > 0) + 0.5 * (d == 0)
        M = self.C[:, :, None] * (1 - self.C[:, None, :])
        with np.errstate(all="ignore"):
            wq = np.where(M.sum((1, 2)) > 0, (G * M).sum((1, 2)) / M.sum((1, 2)), np.nan)
        top = S == S.max(1, keepdims=True)
        sel = (self.C * top).sum(1) / top.sum(1)
        return wq, sel

    def pooled_auc(self, s, boot=True):
        from sklearn.metrics import roc_auc_score
        S = np.asarray(s, float).reshape(self.nq, K)
        y = self.C
        a = float(roc_auc_score(y.ravel(), S.ravel())) if 0 < y.mean() < 1 else float("nan")
        if not boot or not np.isfinite(a):
            return [a, float("nan"), float("nan")]
        bs = []
        for idx in self.boot_idx:
            yy = y[idx].ravel()
            if 0 < yy.mean() < 1:
                bs.append(roc_auc_score(yy, S[idx].ravel()))
        return [a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]

    def metrics(self, s, boot_auc=True):
        wq, sel = self.per_q(s)
        return {"pooled_auc": self.pooled_auc(s, boot_auc), "within_auc": self.ci(wq),
                "n_mixed_q": int(np.isfinite(wq).sum()), "select": self.ci(sel),
                "select_minus_mv": self.ci(sel - self.mv), "select_minus_random": self.ci(sel - self.rnd),
                "select_minus_cwv": self.ci(sel - self.cwv)}

    def point(self, s):
        wq, sel = self.per_q(s)
        return {"within_auc": float(np.nanmean(wq)), "select": float(sel.mean()),
                "select_minus_mv": float((sel - self.mv).mean())}

    def per_subset(self, s):
        wq, sel = self.per_q(s)
        out = {}
        for sub in sorted(set(self.subset)):
            m = self.subset == sub
            v = wq[m]
            idx = np.random.default_rng(7).integers(0, m.sum(), (self.B, m.sum()))
            out[sub] = {"n_q": int(m.sum()), "n_mixed_q": int(np.isfinite(v).sum()), "within_auc": self.ci(v, idx),
                        "select_minus_mv": self.ci((sel - self.mv)[m], idx)}
        return out


def verdict(prim):
    w = prim["within_auc"][0]
    lo, hi = prim["select_minus_mv"][1], prim["select_minus_mv"][2]
    if not np.isfinite(w) or w < AUC_MIN:
        return "NO_GO", f"within-q AUC {w:.4f} < {AUC_MIN}"
    if lo > 0:
        return "GO", f"within-q AUC {w:.4f} >= {AUC_MIN} and selection - MV CI lower bound {lo:+.4f} > 0"
    extra = " (CI entirely below 0: selection is worse than MV)" if hi < 0 else ""
    return "WEAK", (f"within-q AUC {w:.4f} >= {AUC_MIN} but selection - MV CI [{lo:+.4f}, {hi:+.4f}] does not "
                    f"exclude 0 from below{extra}")


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default=DEFAULT_RUN)
    ap.add_argument("--out", default=None)
    ap.add_argument("--test", action="store_true", help="dry run: allow non-lrm_train (e.g. pilot) items")
    ap.add_argument("--allow_partial", action="store_true", help="allow a subset of lrm_train (report flagged)")
    ap.add_argument("--n_jobs", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=LRM_CFG["epochs"])
    ap.add_argument("--lc_sizes", default="250,500,1000")
    ap.add_argument("--lc_seeds", type=int, default=None, help="seeds used for the learning curve (default all)")
    ap.add_argument("--control", default="none", choices=["none", "shuffle"],
                    help="shuffle: negative control; latent rows permuted at random WITHIN each question (= correctness "
                         "labels shuffled within question relative to the latents). Latent within-q AUC must be ~0.5.")
    ap.add_argument("--control_seed", type=int, default=0)
    ap.add_argument("--capture_dir", default=None,
                    help="capture comparison (results/lto_q/capture_test/RULE.json): latents per position from "
                         "lq_capture.py npz shards; scorer x position chosen by inner CV. Default run unaffected.")
    ap.add_argument("--positions", default=",".join(CAP_POSITIONS), help="capture mode: positions (order = tie-break)")
    ap.add_argument("--mm_dir", default="/dev/shm", help="capture mode: where per-position arrays are memmapped")
    ap.add_argument("--model", default="qwen15", choices=["qwen05", "qwen15", "qwen3"],
                    help="LLM of --run_dir (B0 from results/boost/<model>/base). Only qwen15 has official outputs; "
                         "other models are exploratory and need --run_dir / --capture_dir and an explicit --out")
    a = ap.parse_args()
    if a.model != "qwen15":
        assert a.out and os.path.abspath(a.run_dir) != DEFAULT_RUN, "--model != qwen15 needs --run_dir and --out"
    if a.capture_dir:
        return main_capture(a)
    t0 = time.time()
    run_dir = os.path.abspath(a.run_dir)
    official = run_dir == DEFAULT_RUN and not a.test and not a.allow_partial and a.control == "none"
    out = a.out or (SCALE_DIR if official else None)
    assert out, "non-official runs (--test / --allow_partial / other --run_dir) need an explicit --out"
    out = os.path.abspath(out)
    if not official:
        assert out != SCALE_DIR, "only the full official run may write into results/lto_q/scale_test"
    os.makedirs(out, exist_ok=True)
    rule = json.load(open(P_RULE))
    assert "within-question AUC >= 0.55" in rule["GO_if"] and "lower bound > 0" in rule["GO_if"], rule["GO_if"]
    assert "< 0.55" in rule["NO_GO_if"], rule["NO_GO_if"]

    rows, X, meta, plan = load_data(run_dir, a.test, a.allow_partial, a.model)
    b0 = b0_info(a.model)
    assert all(b0[r["uid"]]["gold"] == r["gold"] for r in rows), "B0 gold mismatch"
    n, nq = len(rows), len(rows) // K
    y = np.array([r["correct"] for r in rows], int)
    qid = np.repeat(np.arange(nq), K)
    assert all(rows[i]["uid"] == rows[i - i % K]["uid"] for i in range(n))
    # CV groups = near-duplicate groups of split_v1 (stricter than uid: near-duplicate TRAIN questions never straddle
    # a train/test split; each uid's K samples always share a group)
    items = json.load(open(Q.P_SPLIT))["items"]
    gname = [items[rows[i * K]["uid"]]["group"] for i in range(nq)]
    gmap = {gnm: j for j, gnm in enumerate(sorted(set(gname)))}
    cvg = np.repeat(np.array([gmap[x] for x in gname]), K)
    n_grp = len(gmap)
    if a.control == "shuffle":   # permute latent rows within each question (labels / preds / conf stay in place)
        rng_c = np.random.default_rng(10_000 + a.control_seed)
        pi = np.concatenate([i * K + rng_c.permutation(K) for i in range(nq)])
        X = X[pi]
    Fdm =(X.reshape(nq, K, *X.shape[1:]) - X.reshape(nq, K, *X.shape[1:]).mean(1, keepdims=True)).reshape(X.shape)
    print(f"loaded {n} samples / {nq} q ({n_grp} CV groups), latents {X.shape}, acc {y.mean():.3f}"
          f"{' CONTROL=' + a.control + ' seed ' + str(a.control_seed) if a.control != 'none' else ''} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- jobs
    from sklearn.model_selection import GroupKFold
    seeds = list(range(a.seeds))
    lc_sizes = [int(s) for s in a.lc_sizes.split(",") if s]
    lc_seeds = seeds[: a.lc_seeds] if a.lc_seeds else seeds
    jobs = []
    for s in seeds:
        perm = np.random.default_rng(s).permutation(n_grp)       # CV group -> shuffled group id
        g_s = perm[cvg]
        for f, (tr, te) in enumerate(GroupKFold(a.folds).split(X, y, g_s)):
            assert not set(qid[tr]) & set(qid[te]) and not set(cvg[tr]) & set(cvg[te])
            jobs.append({"kind": "main", "seed": s, "fold": f, "size": len(set(qid[tr])), "tr": tr, "te": te})
            if s in lc_seeds:
                qtr = np.unique(qid[tr])
                order = np.random.default_rng(1000 * s + f).permutation(qtr)    # nested subsamples
                for sz in lc_sizes:
                    if sz < len(qtr):
                        keep = np.isin(qid[tr], order[:sz])
                        jobs.append({"kind": "lc", "seed": s, "fold": f, "size": sz, "tr": tr[keep], "te": te})
    jobs.sort(key=lambda j: -len(j["tr"]))
    print(f"{len(jobs)} jobs on {a.n_jobs} processes", flush=True)
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=a.n_jobs, verbose=5, max_nbytes="1M")(
        delayed(run_job)(j, X, Fdm, y, qid, cvg, a.epochs) for j in jobs)
    t_fit = time.time() - t0
    print(f"fits done {t_fit:.0f}s", flush=True)

    # ---------------- assemble out-of-fold scores (rank-normalised within each outer test fold)
    S = {nm: np.full((len(seeds), n), np.nan) for nm in LATENT + ["chosen"]}
    LC = {sz: {nm: np.full((len(seeds), n), np.nan) for nm in LATENT + ["chosen"]} for sz in lc_sizes}
    choice = {"main": Counter(), **{sz: Counter() for sz in lc_sizes}}
    inner_tab = []
    for r in res:
        tgt = S if r["kind"] == "main" else LC[r["size"]]
        si = seeds.index(r["seed"])
        for nm in LATENT:
            tgt[nm][si, r["te"]] = _rank01(r["outer"][nm])
        tgt["chosen"][si, r["te"]] = _rank01(r["outer"][r["chosen"]])
        choice["main" if r["kind"] == "main" else r["size"]][r["chosen"]] += 1
        if r["kind"] == "main":
            inner_tab.append({"seed": r["seed"], "fold": r["fold"], "chosen": r["chosen"],
                              **{f"inner_{k}": v for k, v in r["inner"].items()}, "sec": round(r["sec"], 1)})
    for nm in S:
        assert np.isfinite(S[nm]).all(), f"{nm}: missing out-of-fold scores"
    scores = {nm: S[nm].mean(0) for nm in S}
    scores["conf"] = np.array([r["conf"] for r in rows], float)
    scores["mean_tok_lp"] = np.array([r["mean_tok_lp"] for r in rows], float)
    scores["cot_len"] = np.array([r["cot_len"] for r in rows], float)
    scores["b0_conf"] = np.array([b0[r["uid"]]["conf"] for r in rows], float)

    ctx = Ctx(rows, b0, a.boot)
    R = {"rule": rule, "run_dir": os.path.relpath(run_dir, REPO), "official": official, "test_mode": a.test,
         "partial": a.allow_partial, "n_samples": n, "n_q": nq, "items_sha256": Q.sha256_obj(sorted(ctx.uids)),
         "model": meta["model"], "variant": meta["prompt_variant"], "k": K, "max_new": meta["max_new"],
         "control": a.control, "control_seed": a.control_seed if a.control != "none" else None, "n_cv_groups": n_grp,
         "cv": {"outer": f"GroupKFold({a.folds}) by near-duplicate group (each uid's samples always together; "
                f"{n_grp} groups for {nq} uids) x {len(seeds)} seeds", "inner": "GroupKFold(3) by near-duplicate group "
                "on outer-train only; metric within-question AUC", "score_combination": "rank within outer test fold, "
                "mean over seeds"},
         "lrm_cfg": {**LRM_CFG, "epochs": a.epochs}, "npca": NPCA, "boot": a.boot}
    # descriptive
    stops = Counter(r["stop_reason"] for r in rows)
    cl = np.array([r["cot_len"] for r in rows])
    R["data"] = {"acc": ctx.C.mean(), "acc_ci": ctx.ci(ctx.C.mean(1)), "mixed_q": float(ctx.mixed.mean()),
                 "n_mixed_q": int(ctx.mixed.sum()), "all_correct_q": float((ctx.C.sum(1) == K).mean()),
                 "all_wrong_q": float((ctx.C.sum(1) == 0).mean()),
                 "cot_len_median": float(np.median(cl)), "cot_len_p10_p90": [float(np.percentile(cl, 10)),
                                                                            float(np.percentile(cl, 90))],
                 "stop_reason": {k: v / n for k, v in stops.items()}}
    R["baselines"] = {"random": ctx.ci(ctx.rnd), "majority_vote": ctx.ci(ctx.mv), "conf_weighted_vote": ctx.ci(ctx.cwv),
                      "oracle": ctx.ci(ctx.orc), "b0_direct": ctx.ci(ctx.b0),
                      "mv_minus_random": ctx.ci(ctx.mv - ctx.rnd), "cwv_minus_mv": ctx.ci(ctx.cwv - ctx.mv)}
    R["scorers"] = {}
    for nm in ["chosen"] + LATENT + NONLAT:
        R["scorers"][nm] = ctx.metrics(scores[nm])
        print(f"  metrics {nm} ({time.time() - t0:.0f}s)", flush=True)
    R["per_seed"] = {nm: [ctx.point(S[nm][i]) for i in range(len(seeds))] for nm in ["chosen"] + LATENT}
    R["per_subset"] = {nm: ctx.per_subset(scores[nm]) for nm in ["chosen"] + LATENT + ["conf", "mean_tok_lp"]}
    R["inner_choice"] = {"counts_main": dict(choice["main"]), "per_fold": inner_tab}
    # learning curve
    lc = {}
    for sz in lc_sizes:
        si = [seeds.index(s) for s in lc_seeds]
        if not all(np.isfinite(LC[sz]["chosen"][i]).all() for i in si):
            lc[str(sz)] = {"skipped": "size >= outer-train size"}
            continue
        lc[str(sz)] = {"choice_counts": dict(choice[sz])}
        for nm in ["chosen"] + LATENT:
            sc = LC[sz][nm][si].mean(0)
            m = ctx.metrics(sc, boot_auc=False)
            lc[str(sz)][nm] = {"within_auc": m["within_auc"], "select_minus_mv": m["select_minus_mv"]}
    full_sz = int(np.median([j["size"] for j in jobs if j["kind"] == "main"]))
    lc[f"full({full_sz})"] = {"choice_counts": dict(choice["main"]),
                              **{nm: {"within_auc": R["scorers"][nm]["within_auc"],
                                      "select_minus_mv": R["scorers"][nm]["select_minus_mv"]}
                                 for nm in ["chosen"] + LATENT}}
    if lc_seeds != seeds:   # comparable full-size point on the same seeds
        si = [seeds.index(s) for s in lc_seeds]
        lc[f"full({full_sz})"]["chosen_same_seeds"] = {k: ctx.metrics(S["chosen"][si].mean(0), False)[k]
                                                       for k in ("within_auc", "select_minus_mv")}
    R["learning_curve"] = lc
    v, why = verdict(R["scorers"]["chosen"])
    if not official:
        why += " [NOT the official scale test: " + ("NEGATIVE CONTROL (latents shuffled within question)"
                                                     if a.control != "none" else "dry run" if a.test
                                                     else "partial / non-default data") + "]"
    R["verdict"] = v
    R["verdict_reason"] = why
    R["wall_s"] = time.time() - t0
    R["fit_s"] = t_fit
    np.savez_compressed(os.path.join(out, "oof_scores.npz"), uids=np.array([r["uid"] for r in rows]),
                        k=np.array([r["k"] for r in rows]), correct=y,
                        **{f"seed_{nm}": S[nm] for nm in S}, **{nm: scores[nm] for nm in scores})
    json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    md = render(R)
    open(os.path.join(out, "report.md"), "w").write(md)
    print(md)
    print(f"VERDICT: {v}" + ("" if official else "  (not official)"))


# ============================================================================ markdown
def p(x, d=1):
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}"


def a3(x):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.3f}"


def ci(c, pct=True, signed=False):
    if pct:
        fm = (lambda x: "n/a" if not np.isfinite(x) else f"{100 * x:+.1f}") if signed else p
    else:
        fm = a3
    return f"{fm(c[0])} [{fm(c[1])}, {fm(c[2])}]"


def render(R):
    D, Bl, S = R["data"], R["baselines"], R["scorers"]
    L = ["# LTO scale test: latent correctness classifier (qwen15, variant e, k=4)", "",
         f"**VERDICT: {R['verdict']}** - {R['verdict_reason']}", "",
         f"Rule (RULE.json, pre-registered): GO if {R['rule']['GO_if']}; WEAK if {R['rule']['WEAK_if']}; "
         f"NO_GO if {R['rule']['NO_GO_if']}.", "",
         f"Data: `{R['run_dir']}`, {R['n_samples']} samples / {R['n_q']} questions (items sha256 "
         f"{R['items_sha256'][:12]}), stage-2 accuracy {ci(D['acc_ci'])}%, mixed-correctness questions "
         f"{p(D['mixed_q'])}% ({D['n_mixed_q']}), all correct {p(D['all_correct_q'])}%, all wrong {p(D['all_wrong_q'])}%; "
         f"CoT median {D['cot_len_median']:.0f} tokens [p10 {D['cot_len_p10_p90'][0]:.0f}, p90 "
         f"{D['cot_len_p10_p90'][1]:.0f}]; stop reasons " + ", ".join(f"{k} {p(v)}%" for k, v in
                                                                         sorted(D['stop_reason'].items())) + ".", "",
         f"CV: {R['cv']['outer']}; chosen scorer by {R['cv']['inner']}; {R['cv']['score_combination']}. "
         f"Bootstrap: {R['boot']} question resamples. Wall time {R['wall_s'] / 60:.1f} min.", "",
         "## Primary (chosen latent scorer pipeline)", "",
         f"- within-question AUC: **{ci(S['chosen']['within_auc'], False)}** over {S['chosen']['n_mixed_q']} mixed "
         "questions (threshold 0.55)",
         f"- selection accuracy: {ci(S['chosen']['select'])}%; selection - MV: **{ci(S['chosen']['select_minus_mv'], True, True)} "
         f"pts**; selection - random: {ci(S['chosen']['select_minus_random'], True, True)} pts; selection - conf-weighted "
         f"vote: {ci(S['chosen']['select_minus_cwv'], True, True)} pts",
         f"- pooled AUC: {ci(S['chosen']['pooled_auc'], False)}",
         f"- inner choice counts over the {sum(R['inner_choice']['counts_main'].values())} outer folds: "
         + ", ".join(f"{k} {v}" for k, v in sorted(R['inner_choice']['counts_main'].items())), "",
         "## Baselines (question level, %)", "",
         "| random pick | majority vote | conf-weighted vote | oracle | B0 direct | MV - random pts | CWV - MV pts |",
         "|---|---|---|---|---|---|---|",
         f"| {ci(Bl['random'])} | {ci(Bl['majority_vote'])} | {ci(Bl['conf_weighted_vote'])} | {ci(Bl['oracle'])} | "
         f"{ci(Bl['b0_direct'])} | {ci(Bl['mv_minus_random'], True, True)} | {ci(Bl['cwv_minus_mv'], True, True)} |", "",
         "## All scorers (secondary)", "",
         "| scorer | pooled AUC [CI] | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] |",
         "|---|---|---|---|---|---|"]
    for nm, m in S.items():
        L.append(f"| {nm} | {ci(m['pooled_auc'], False)} | {ci(m['within_auc'], False)} | {ci(m['select'])} | "
                 f"{ci(m['select_minus_mv'], True, True)} | {ci(m['select_minus_random'], True, True)} |")
    L += ["", "b0_conf is constant within a question: its within-q AUC is 0.5 and its selection equals random pick "
          "by construction.", "", "## Seed robustness (no averaging over seeds; point estimates per seed)", "",
          "| scorer | within-q AUC per seed | mean | min | select - MV pts per seed |", "|---|---|---|---|---|"]
    for nm, ps in R["per_seed"].items():
        w = [x["within_auc"] for x in ps]
        L.append(f"| {nm} | {', '.join(a3(x) for x in w)} | {a3(np.mean(w))} | {a3(np.min(w))} | "
                 + ", ".join("%+.1f" % (100 * x["select_minus_mv"]) for x in ps) + " |")
    L += ["", "## Learning curve (chosen pipeline re-run on nested subsamples of each outer-train fold)", "",
          "| training questions | inner choice | chosen within-q AUC [CI] | chosen select - MV pts [CI] | "
          "pca64_lr wq-AUC | pca64_dm_lr wq-AUC | lrm wq-AUC |", "|---|---|---|---|---|---|---|"]
    for sz, x in R["learning_curve"].items():
        if "skipped" in x:
            L.append(f"| {sz} | skipped ({x['skipped']}) | | | | | |")
            continue
        L.append(f"| {sz} | {', '.join(f'{k} {v}' for k, v in sorted(x['choice_counts'].items()))} | "
                 f"{ci(x['chosen']['within_auc'], False)} | {ci(x['chosen']['select_minus_mv'], True, True)} | "
                 + " | ".join(a3(x[nm]['within_auc'][0]) for nm in LATENT) + " |")
    L += ["", "With 5-fold CV on all questions the largest training set is 4/5 of them; a 1,500-question training "
          "point is not reachable inside this CV.", "", "## Within-question AUC per subset", "",
          "| subset | n q | mixed q | " + " | ".join(R["per_subset"]) + " |",
          "|---|---|---|" + "---|" * len(R["per_subset"])]
    subs = list(next(iter(R["per_subset"].values())))
    for sub in subs:
        first = R["per_subset"]["chosen"][sub]
        L.append(f"| {sub} | {first['n_q']} | {first['n_mixed_q']} | " +
                 " | ".join(ci(R["per_subset"][nm][sub]["within_auc"], False) for nm in R["per_subset"]) + " |")
    L += ["", "## Inner CV per outer fold (within-q AUC on outer-train inner out-of-fold scores)", "",
          "| seed | fold | " + " | ".join(LATENT) + " | chosen | sec |", "|---|---|" + "---|" * (len(LATENT) + 2)]
    for t in sorted(R["inner_choice"]["per_fold"], key=lambda t: (t["seed"], t["fold"])):
        L.append(f"| {t['seed']} | {t['fold']} | " + " | ".join(a3(t[f'inner_{k}']) for k in LATENT) +
                 f" | {t['chosen']} | {t['sec']} |")
    c = R["lrm_cfg"]
    L += ["", "## Notes", "",
          f"- LRM (CPU-sized deviation from lto/lto_analyze.py's paper config): standardise per (layer, dim) on the "
          f"training fold, linear 1536 -> {c['d_model']}, sinusoidal positions over the 28 layers, {c['layers']}-layer "
          f"Transformer encoder ({c['heads']} heads, FF {c['ff']}, dropout {c['dropout']}), mean pool, 2-layer ReLU "
          f"MLP, BCE; AdamW lr {c['lr']}, wd {c['wd']}, batch {c['bs']}, {c['epochs']} epochs.",
          f"- PCA probes: StandardScaler -> PCA-{R['npca']} -> logistic regression (balanced; C by inner grouped "
          "3-fold CV, pooled AUC); demeaned variant subtracts each question's mean latent over its 4 samples (no "
          "labels; available at test time).",
          "- Selection = top-scored of the 4 samples (ties: expectation); MV / conf-weighted vote ties: expectation "
          "over tied letters; within-q AUC = pairwise AUC averaged over questions with mixed correctness.",
          "- Out-of-fold scores are rank-normalised within each outer test fold (scorer choice can differ between "
          "folds) and averaged over seeds; per-seed results above show the effect of that averaging."]
    return "\n".join(L) + "\n"


# ============================================================================ capture comparison (--capture_dir)
# results/lto_q/capture_test/RULE.json: same data / CV / scorers as above, latents read at several positions
# (lq_capture.py); per outer (seed, fold) the inner GroupKFold(3) on outer-train only chooses over the (position x
# scorer) grid (ties: --positions order, then LATENT order); the chosen pair is the primary pipeline. Every position
# (its own inner choice over the 3 scorers, and each scorer) is reported as secondary. Implementation: one worker job
# per (seed, fold, position) runs run_job() unchanged on that position's latents (inner splits / fit seeds depend on
# (seed, fold) only, so they are identical across positions); the grid choice is made in the main process from the
# returned inner within-q AUCs. No learning curve in capture mode (not part of the capture RULE).
def run_job_cap(job, xpath, fpath, y, q, cvg, epochs):
    X = np.load(xpath, mmap_mode="r")
    Fdm = np.load(fpath, mmap_mode="r")
    r = run_job(job, X, Fdm, y, q, cvg, epochs)
    r["pos"] = job["pos"]
    return r


def load_capture(cap_dir, rows, positions):
    """-> (keep: indices into rows of the samples present in the capture (whole questions only), {pos: float32
    [n_keep, L, d]}, info). Checks (uid, k, lat_row) alignment and the per-shard parity flag."""
    files = sorted(glob.glob(os.path.join(cap_dir, "shard_*.npz")))
    assert files, f"no capture shards in {cap_dir}"
    where, info = {}, {"shards": [], "stated_flags": Counter(), "n_cot_len_ok": 0}
    for f in files:
        sj = json.load(open(f[:-len(".npz")] + ".json"))
        assert sj["parity"]["ok"], f"{f}: parity not ok"
        z = np.load(f)
        for i, (u, k, lr) in enumerate(zip(z["uid"], z["k"], z["lat_row"])):
            assert (str(u), int(k)) not in where, f"duplicate {(u, k)} in capture"
            where[(str(u), int(k))] = (f, i, int(lr))
        info["shards"].append({"file": os.path.basename(f), "n": sj["n"], "parity": sj["parity"],
                               "cot_len_match_rate": sj["cot_len_match_rate"]})
        info["stated_flags"].update(sj["stated_flags"])
        info["n_cot_len_ok"] += sj["cot_len_ok"]
    have = [(r["uid"], r["k"]) in where for r in rows]
    for r, h in zip(rows, have):
        if h:
            assert where[(r["uid"], r["k"])][2] == r["lat_row"], f"lat_row mismatch {r['uid']} {r['k']}"
    qok = np.array(have).reshape(-1, K).all(1)
    keep = np.flatnonzero(np.repeat(qok, K))
    Xp = {}
    by_file = {}
    for j, i in enumerate(keep):
        f, zi, _ = where[(rows[i]["uid"], rows[i]["k"])]
        by_file.setdefault(f, ([], []))
        by_file[f][0].append(j); by_file[f][1].append(zi)
    for p_ in positions:
        A = None
        for f, (dst, src) in by_file.items():
            z = np.load(f)
            arr = z[p_]
            if A is None:
                A = np.empty((len(keep),) + arr.shape[1:], np.float32)
            A[dst] = arr[src].astype(np.float32)
        assert np.isfinite(A).all(), f"{p_}: non-finite"
        Xp[p_] = A
    info["stated_flags"] = dict(info["stated_flags"])
    info["n_captured"] = len(where)
    return keep, Xp, info


def main_capture(a):
    import shutil, tempfile
    t0 = time.time()
    run_dir, cap_dir = os.path.abspath(a.run_dir), os.path.abspath(a.capture_dir)
    positions = [x for x in a.positions.split(",") if x]
    assert positions and all(x in CAP_POSITIONS for x in positions) and len(set(positions)) == len(positions), positions
    official = (run_dir == DEFAULT_RUN and cap_dir == CAP_DEFAULT and not a.test and not a.allow_partial
                and a.control == "none" and positions == CAP_POSITIONS and a.seeds == 5 and a.folds == 5
                and a.epochs == LRM_CFG["epochs"])
    out = a.out or (CAP_DIR if official else None)
    assert out, "non-official capture runs (control / partial / other positions / seeds) need an explicit --out"
    out = os.path.abspath(out)
    if not official:
        assert out != CAP_DIR, "only the full official capture run may write into results/lto_q/capture_test"
    assert out != SCALE_DIR, "capture mode never writes into results/lto_q/scale_test"
    os.makedirs(out, exist_ok=True)
    rule = json.load(open(P_CAP_RULE))
    assert "within-question AUC >= 0.55" in rule["GO_if"] and "lower bound > 0" in rule["GO_if"], rule["GO_if"]
    assert "< 0.55" in rule["NO_GO_if"], rule["NO_GO_if"]

    rows, X0, meta, plan = load_data(run_dir, a.test, a.allow_partial, a.model)
    keep, Xp, cinfo = load_capture(cap_dir, rows, positions + (["full_mean"] if "full_mean" not in positions else []))
    if len(keep) < len(rows):
        assert a.allow_partial, f"capture covers {len(keep)}/{len(rows)} samples (whole questions); need --allow_partial"
        rows = [rows[i] for i in keep]
    X0 = X0[keep]
    # parity re-check: capture full_mean vs the saved scale-test latents
    A, B = Xp["full_mean"].astype(np.float64), X0.astype(np.float64)
    cosl = (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-30)
    parity = {"median_cos": float(np.median(np.median(cosl, 1))), "min_cos": float(cosl.min()),
              "frac_minlayer_gt_0.99": float((cosl.min(1) > 0.99).mean())}
    del A, B, X0
    if "full_mean" not in positions:
        del Xp["full_mean"]
    b0 = b0_info(a.model)
    assert all(b0[r["uid"]]["gold"] == r["gold"] for r in rows), "B0 gold mismatch"
    n, nq = len(rows), len(rows) // K
    y = np.array([r["correct"] for r in rows], int)
    qid = np.repeat(np.arange(nq), K)
    assert all(rows[i]["uid"] == rows[i - i % K]["uid"] for i in range(n))
    items = json.load(open(Q.P_SPLIT))["items"]
    gname = [items[rows[i * K]["uid"]]["group"] for i in range(nq)]
    gmap = {gnm: j for j, gnm in enumerate(sorted(set(gname)))}
    cvg = np.repeat(np.array([gmap[x] for x in gname]), K)
    n_grp = len(gmap)
    if a.control == "shuffle":   # same within-question permutation for every position
        rng_c = np.random.default_rng(10_000 + a.control_seed)
        pi = np.concatenate([i * K + rng_c.permutation(K) for i in range(nq)])
        Xp = {p_: v[pi] for p_, v in Xp.items()}
    mm = tempfile.mkdtemp(prefix="lq_capture_mm_", dir=a.mm_dir if os.path.isdir(a.mm_dir) else out)
    paths = {}
    try:
        for p_ in positions:
            Xv = Xp.pop(p_)
            Fv = (Xv.reshape(nq, K, *Xv.shape[1:]) - Xv.reshape(nq, K, *Xv.shape[1:]).mean(1, keepdims=True)
                  ).reshape(Xv.shape)
            paths[p_] = (os.path.join(mm, f"{p_}.X.npy"), os.path.join(mm, f"{p_}.F.npy"))
            np.save(paths[p_][0], Xv); np.save(paths[p_][1], Fv)
            del Xv, Fv
        print(f"loaded {n} samples / {nq} q ({n_grp} CV groups), positions {positions}, acc {y.mean():.3f}, parity "
              f"{parity}{' CONTROL=' + a.control + ' seed ' + str(a.control_seed) if a.control != 'none' else ''} "
              f"({time.time() - t0:.0f}s)", flush=True)
        from sklearn.model_selection import GroupKFold
        seeds = list(range(a.seeds))
        jobs = []
        for s in seeds:
            perm = np.random.default_rng(s).permutation(n_grp)
            g_s = perm[cvg]
            for f, (tr, te) in enumerate(GroupKFold(a.folds).split(np.zeros(n), y, g_s)):
                assert not set(qid[tr]) & set(qid[te]) and not set(cvg[tr]) & set(cvg[te])
                for p_ in positions:
                    jobs.append({"kind": "main", "seed": s, "fold": f, "size": len(set(qid[tr])), "tr": tr, "te": te,
                                 "pos": p_})
        print(f"{len(jobs)} jobs ({len(seeds)} seeds x {a.folds} folds x {len(positions)} positions) on {a.n_jobs} "
              "processes", flush=True)
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=a.n_jobs, verbose=5)(
            delayed(run_job_cap)(j, paths[j["pos"]][0], paths[j["pos"]][1], y, qid, cvg, a.epochs) for j in jobs)
    finally:
        shutil.rmtree(mm, ignore_errors=True)
    t_fit = time.time() - t0
    print(f"fits done {t_fit:.0f}s", flush=True)

    grid = [(p_, nm) for p_ in positions for nm in LATENT]
    keys = ["chosen"] + [f"{p_}/chosen" for p_ in positions] + [f"{p_}/{nm}" for p_, nm in grid]
    S = {k: np.full((len(seeds), n), np.nan) for k in keys}
    byf = {}
    for r in res:
        byf.setdefault((r["seed"], r["fold"]), {})[r["pos"]] = r
    choice, choice_pos, pos_choice, inner_tab = Counter(), Counter(), {p_: Counter() for p_ in positions}, []
    for (s, f), d in sorted(byf.items()):
        assert set(d) == set(positions), (s, f, set(d))
        si = seeds.index(s)
        te = d[positions[0]]["te"]
        inner = {(p_, nm): d[p_]["inner"][nm] for p_, nm in grid}
        ch = max(grid, key=lambda c: (inner[c] if np.isfinite(inner[c]) else -1.0, -grid.index(c)))
        S["chosen"][si, te] = _rank01(d[ch[0]]["outer"][ch[1]])
        choice[f"{ch[0]}/{ch[1]}"] += 1
        choice_pos[ch[0]] += 1
        for p_ in positions:
            assert np.array_equal(d[p_]["te"], te)
            S[f"{p_}/chosen"][si, te] = _rank01(d[p_]["outer"][d[p_]["chosen"]])
            pos_choice[p_][d[p_]["chosen"]] += 1
            for nm in LATENT:
                S[f"{p_}/{nm}"][si, te] = _rank01(d[p_]["outer"][nm])
        inner_tab.append({"seed": s, "fold": f, "chosen": f"{ch[0]}/{ch[1]}",
                          **{f"inner_{p_}/{nm}": inner[(p_, nm)] for p_, nm in grid},
                          "sec": round(sum(d[p_]["sec"] for p_ in positions), 1)})
    for k in S:
        assert np.isfinite(S[k]).all(), f"{k}: missing out-of-fold scores"
    scores = {k: S[k].mean(0) for k in S}
    scores["conf"] = np.array([r["conf"] for r in rows], float)
    scores["mean_tok_lp"] = np.array([r["mean_tok_lp"] for r in rows], float)
    scores["cot_len"] = np.array([r["cot_len"] for r in rows], float)
    scores["b0_conf"] = np.array([b0[r["uid"]]["conf"] for r in rows], float)
    ctx = Ctx(rows, b0, a.boot)
    R = {"rule": rule, "mode": "capture", "run_dir": os.path.relpath(run_dir, REPO),
         "capture_dir": os.path.relpath(cap_dir, REPO), "positions": positions, "official": official,
         "test_mode": a.test, "partial": a.allow_partial, "n_samples": n, "n_q": nq,
         "items_sha256": Q.sha256_obj(sorted(ctx.uids)), "model": meta["model"], "variant": meta["prompt_variant"],
         "k": K, "control": a.control, "control_seed": a.control_seed if a.control != "none" else None,
         "n_cv_groups": n_grp, "capture": cinfo, "parity_recheck": parity,
         "cv": {"outer": f"GroupKFold({a.folds}) by near-duplicate group x {len(seeds)} seeds",
                "inner": "GroupKFold(3) by near-duplicate group on outer-train only; metric within-question AUC; "
                         f"choice over the {len(grid)} (position x scorer) pairs (ties: position order "
                         f"{positions}, then {LATENT})",
                "score_combination": "rank within outer test fold, mean over seeds"},
         "lrm_cfg": {**LRM_CFG, "epochs": a.epochs}, "npca": NPCA, "boot": a.boot, "n_jobs": a.n_jobs,
         "learning_curve": "not run in capture mode"}
    R["data"] = {"acc": ctx.C.mean(), "mixed_q": float(ctx.mixed.mean()), "n_mixed_q": int(ctx.mixed.sum())}
    R["baselines"] = {"random": ctx.ci(ctx.rnd), "majority_vote": ctx.ci(ctx.mv), "conf_weighted_vote": ctx.ci(ctx.cwv),
                      "oracle": ctx.ci(ctx.orc), "b0_direct": ctx.ci(ctx.b0)}
    R["scorers"] = {}
    for k in keys + NONLAT:
        R["scorers"][k] = ctx.metrics(scores[k])
    print(f"  metrics ({time.time() - t0:.0f}s)", flush=True)
    R["per_seed"] = {k: [ctx.point(S[k][i]) for i in range(len(seeds))] for k in ["chosen"] +
                     [f"{p_}/chosen" for p_ in positions]}
    R["per_subset"] = {k: ctx.per_subset(scores[k]) for k in ["chosen"] + [f"{p_}/chosen" for p_ in positions] +
                       ["conf"]}
    R["inner_choice"] = {"counts_grid": dict(choice), "counts_position": dict(choice_pos),
                         "per_position_scorer_counts": {p_: dict(c) for p_, c in pos_choice.items()},
                         "per_fold": inner_tab}
    ref = os.path.join(SCALE_DIR, "report.json")
    if os.path.exists(ref):
        rr = json.load(open(ref))
        R["scale_test_reference"] = {"verdict": rr.get("verdict"),
                                     "chosen_within_auc": rr["scorers"]["chosen"]["within_auc"],
                                     "chosen_select_minus_mv": rr["scorers"]["chosen"]["select_minus_mv"]}
    v, why = verdict(R["scorers"]["chosen"])
    if not official:
        why += " [NOT the official capture test: " + ("NEGATIVE CONTROL (latents shuffled within question)"
                                                       if a.control != "none" else "dry run" if a.test
                                                       else "partial / non-default settings") + "]"
    if a.control != "none":
        w = R["scorers"]["chosen"]["within_auc"]
        R["control_check"] = {"chosen_within_auc": w, "ci_contains_0.5": bool(w[1] <= 0.5 <= w[2]),
                              "note": "negative control: within-q AUC must be ~0.5 (CI containing 0.5)"}
    R["verdict"], R["verdict_reason"] = v, why
    R["wall_s"], R["fit_s"] = time.time() - t0, t_fit
    np.savez_compressed(os.path.join(out, "oof_scores.npz"), uids=np.array([r["uid"] for r in rows]),
                        k=np.array([r["k"] for r in rows]), correct=y,
                        **{f"seed_{k}": S[k] for k in S}, **{k: scores[k] for k in scores})
    json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    md = render_capture(R)
    open(os.path.join(out, "report.md"), "w").write(md)
    print(md)
    print(f"VERDICT: {v}" + ("" if official else "  (not official)"))


def render_capture(R):
    S, Bl, pos = R["scorers"], R["baselines"], R["positions"]
    ch = S["chosen"]
    L = ["# LTO capture comparison: where to read the latent (qwen15, variant e, k=4)", "",
         f"**VERDICT: {R['verdict']}** - {R['verdict_reason']}", "",
         f"Rule (capture_test/RULE.json, pre-registered): GO if {R['rule']['GO_if']}; WEAK if {R['rule']['WEAK_if']}; "
         f"NO_GO if {R['rule']['NO_GO_if']}. Controls: {R['rule']['controls']}", "",
         f"Data: `{R['run_dir']}` + capture `{R['capture_dir']}`, {R['n_samples']} samples / {R['n_q']} questions "
         f"({R['data']['n_mixed_q']} mixed), accuracy {p(R['data']['acc'])}%. Capture parity re-check (full_mean vs "
         f"saved latents): median cos {R['parity_recheck']['median_cos']:.6f}, min {R['parity_recheck']['min_cos']:.4f}, "
         f"min-layer cos > 0.99 for {p(R['parity_recheck']['frac_minlayer_gt_0.99'])}% of samples. Stated-letter flags: "
         f"{R['capture']['stated_flags']} (non-'ok' = last CoT token used).", "",
         f"CV: {R['cv']['outer']}; {R['cv']['inner']}; {R['cv']['score_combination']}. Bootstrap {R['boot']}. "
         f"Wall time {R['wall_s'] / 60:.1f} min.", ""]
    if R.get("control_check"):
        c = R["control_check"]
        L += [f"**Negative control**: chosen within-q AUC {ci(c['chosen_within_auc'], False)}; CI contains 0.5: "
              f"{c['ci_contains_0.5']}", ""]
    L += ["## Primary (inner-CV choice over position x scorer)", "",
          f"- within-question AUC: **{ci(ch['within_auc'], False)}** over {ch['n_mixed_q']} mixed questions "
          "(threshold 0.55)",
          f"- selection accuracy {ci(ch['select'])}%; selection - MV **{ci(ch['select_minus_mv'], True, True)} pts**; "
          f"selection - random {ci(ch['select_minus_random'], True, True)} pts; selection - CWV "
          f"{ci(ch['select_minus_cwv'], True, True)} pts",
          f"- pooled AUC {ci(ch['pooled_auc'], False)}",
          f"- inner choice counts ({len(R['inner_choice']['per_fold'])} outer folds): " + ", ".join(f"{k} {v}" for k, v in
                                                               sorted(R['inner_choice']['counts_grid'].items())), ""]
    if R.get("scale_test_reference"):
        s = R["scale_test_reference"]
        L += [f"Reference, scale test (saved full_mean latents): {s['verdict']}, within-q AUC "
              f"{ci(s['chosen_within_auc'], False)}, selection - MV {ci(s['chosen_select_minus_mv'], True, True)} pts.",
              ""]
    L += ["## Baselines (question level, %)", "", "| random | MV | CWV | oracle | B0 direct |", "|---|---|---|---|---|",
          f"| {ci(Bl['random'])} | {ci(Bl['majority_vote'])} | {ci(Bl['conf_weighted_vote'])} | {ci(Bl['oracle'])} | "
          f"{ci(Bl['b0_direct'])} |", "",
          "## Per position (secondary, exploratory: 5 positions x 3 scorers, no multiplicity correction)", "",
          "| position / scorer | within-q AUC [CI] | select - MV pts [CI] | pooled AUC [CI] | inner scorer choice |",
          "|---|---|---|---|---|"]
    for p_ in pos:
        for nm in ["chosen"] + LATENT:
            m = S[f"{p_}/{nm}"]
            cc = ", ".join(f"{k} {v}" for k, v in sorted(R["inner_choice"]["per_position_scorer_counts"][p_].items())) \
                if nm == "chosen" else ""
            L.append(f"| {p_} / {nm} | {ci(m['within_auc'], False)} | {ci(m['select_minus_mv'], True, True)} | "
                     f"{ci(m['pooled_auc'], False)} | {cc} |")
    L += ["", "## Non-latent scorers", "", "| scorer | within-q AUC [CI] | select - MV pts [CI] | pooled AUC [CI] |",
          "|---|---|---|---|"]
    for nm in NONLAT:
        m = S[nm]
        L.append(f"| {nm} | {ci(m['within_auc'], False)} | {ci(m['select_minus_mv'], True, True)} | "
                 f"{ci(m['pooled_auc'], False)} |")
    L += ["", "## Seed robustness (within-q AUC per seed)", "", "| pipeline | per seed | mean | min |", "|---|---|---|---|"]
    for k, ps in R["per_seed"].items():
        w = [x["within_auc"] for x in ps]
        L.append(f"| {k} | {', '.join(a3(x) for x in w)} | {a3(np.mean(w))} | {a3(np.min(w))} |")
    L += ["", "## Within-question AUC per subset", "", "| subset | n q | " + " | ".join(R["per_subset"]) + " |",
          "|---|---|" + "---|" * len(R["per_subset"])]
    for sub in next(iter(R["per_subset"].values())):
        L.append(f"| {sub} | {R['per_subset']['chosen'][sub]['n_q']} | " +
                 " | ".join(ci(R["per_subset"][k][sub]["within_auc"], False) for k in R["per_subset"]) + " |")
    L += ["", "## Inner CV per outer fold (best inner within-q AUC per position)", "",
          "| seed | fold | " + " | ".join(pos) + " | chosen | sec |", "|---|---|" + "---|" * (len(pos) + 2)]
    for t in sorted(R["inner_choice"]["per_fold"], key=lambda t: (t["seed"], t["fold"])):
        L.append(f"| {t['seed']} | {t['fold']} | " +
                 " | ".join(a3(max(t[f'inner_{p_}/{nm}'] for nm in LATENT)) for p_ in pos) +
                 f" | {t['chosen']} | {t['sec']} |")
    L += ["", "## Notes", "",
          "- Positions (lq_capture.py): full_mean = mean over CoT tokens (reproduces the saved latents), last_tok = last "
          "CoT token, last32_mean = mean of the last 32 CoT tokens, stated_letter = token of the stated answer letter "
          "(last CoT token when there is none), readout = the forced ' (' position after the Kojima trigger.",
          "- Scorers, CV, metrics, verdict thresholds: identical to lq_scale_analysis.py default mode (scale test). "
          "No learning curve in capture mode."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
