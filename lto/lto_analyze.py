"""
LTO on CodeMMLU, stage 2: Latent Reward Model (LRM) + Latent Thinking Optimization selection.

Paper: Du, Dong & Ning, "Latent Thinking Optimization", ICLR 2026, arXiv 2509.26314.
  LRM (Appendix E + G.2, general LLMs): 2-layer Transformer encoder over the sequence of
      latent thoughts (one per layer), d_model / heads / MLP size = the LLM's, sinusoidal
      positions, mean pooling over steps, 2-layer ReLU MLP, BCE, Adam lr 5e-6, 10 epochs.
  LTO (Algorithm 1, Theorems 1-2): from N sampled trajectories, accept z_i with probability
      exp((r_i - r_max)/beta) until M=1 is accepted. Its output distribution is
      softmax(r/beta) over the N samples (Theorem 1/2), so its expected accuracy is computed
      exactly; a literal simulation of Algorithm 1 is reported as a check.
  Baselines (Table 1): base model, majority voting, weighted majority voting with the LRM.
Documented deviations (lto/README.md):
  D4  CodeMMLU has no train split -> 5-fold cross-fitting split BY QUESTION (StratifiedGroupKFold,
      stratified by subset): every question is scored by an LRM that never saw it.
  D5  inputs are standardised per (layer, dim) with training-fold statistics (raw Llama
      residual streams have outlier dimensions in the 100s).
  D6  a cheap linear probe (PCA-64 + logistic regression on all layers) is reported next to the
      paper's Transformer LRM, because the data here are ~100x smaller than the paper's.
Run: python lto/lto_analyze.py results/lto/<run_dir> [--device cuda]
"""
import argparse, glob, json, os, math, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BETAS = [0.001, 0.01, 0.1]          # range of the paper's Fig. A5; 0.01 is the pre-registered primary
BETA_PRIMARY = 0.01

# ---------------------------------------------------------------------------- data
def load_run(run_dir):
    rows, feats = [], []
    for f in sorted(glob.glob(os.path.join(run_dir, "*.samples.jsonl"))):
        sub = os.path.basename(f).split(".")[0]
        R = [json.loads(l) for l in open(f)]
        X = torch.load(os.path.join(run_dir, f"{sub}.latents.pt"))
        assert len(R) == X.shape[0], f"{sub}: {len(R)} rows vs {X.shape[0]} latents"
        rows += R; feats.append(X)
    df = pd.DataFrame(rows)
    X = torch.cat(feats).float().numpy()
    return df, X

# ---------------------------------------------------------------------------- LRM (paper config)
class SinPE(nn.Module):
    def __init__(self, d, n=512):
        super().__init__()
        pe = torch.zeros(n, d); pos = torch.arange(n).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
    def forward(self, x): return x + self.pe[: x.shape[1]]

class LRM(nn.Module):
    def __init__(self, d, heads, ff, layers=2):
        super().__init__()
        self.pe = SinPE(d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, ff, batch_first=True), layers)
        self.head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(self, x):                       # x [B, T, d]
        return self.head(self.enc(self.pe(x)).mean(1)).squeeze(-1)

def fit_lrm(Xtr, ytr, Xte, cfg, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-5
    Xtr = torch.tensor((Xtr - mu) / sd, dtype=torch.float32); Xte = torch.tensor((Xte - mu) / sd, dtype=torch.float32)
    ytr = torch.tensor(ytr, dtype=torch.float32)
    m = LRM(Xtr.shape[2], cfg["heads"], cfg["ff"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=cfg["lr"])
    lossf = nn.BCEWithLogitsLoss()                      # plain BCE, as in the paper (batch size 32 is ours: unspecified)
    for ep in range(cfg["epochs"]):
        m.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), cfg["bs"]):
            b = perm[i:i + cfg["bs"]]
            loss = lossf(m(Xtr[b].to(device)), ytr[b].to(device))
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xte), 256):
            out.append(torch.sigmoid(m(Xte[i:i + 256].to(device))).cpu())
    del m, opt; torch.cuda.empty_cache() if device == "cuda" else None
    return torch.cat(out).numpy()

def fit_probe(Xtr, ytr, Xte, layers=None, n_pca=64, seed=0):
    sel = slice(None) if layers is None else layers
    A = Xtr[:, sel].reshape(len(Xtr), -1); B = Xte[:, sel].reshape(len(Xte), -1)
    k = min(n_pca, A.shape[0] - 1, A.shape[1])
    clf = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=seed, svd_solver="randomized"),
                        LogisticRegression(C=0.1, max_iter=5000, class_weight="balanced"))
    clf.fit(A, ytr)
    return clf.predict_proba(B)[:, 1]

# ---------------------------------------------------------------------------- selection
def vote(preds, w, conf):
    s = {}
    for p, wi, c in zip(preds, w, conf):
        a = s.setdefault(p, [0.0, 0.0]); a[0] += wi; a[1] += c
    return max(s, key=lambda p: (round(s[p][0], 9), s[p][1], -ord(p)))

def lto_expected(r, c, beta):
    z = (r - r.max()) / beta
    p = np.exp(z); p /= p.sum()
    return float((p * c).sum())

def lto_simulate(r, c, beta, rng, M=1):
    """Algorithm 1 literally: draw z_i ~ uniform over the N candidates, accept w.p. exp((r_i - r_max)/beta)."""
    rmax = r.max(); acc = []
    while len(acc) < M:
        i = rng.integers(len(r))
        if rng.random() < math.exp((r[i] - rmax) / beta): acc.append(i)
    return float(c[acc[0]])

def per_question(df, score_col):
    out = []
    for uid, g in df.groupby("uid", sort=False):
        c = g["correct"].to_numpy(float); r = g[score_col].to_numpy(float)
        preds = g["pred"].tolist(); conf = g["conf"].tolist(); gold = g["gold"].iloc[0]
        row = {"uid": uid, "subset": g["subset"].iloc[0], "n": len(g),
               "base": c.mean(), "first_sample": c[0], "oracle": float(c.max()),
               "mixed": bool(0 < c.sum() < len(c)),
               "direct": float(g["direct_pred"].iloc[0] == gold),
               "majority_vote": float(vote(preds, [1.0] * len(preds), conf) == gold),
               "weighted_vote_lrm": float(vote(preds, r.tolist(), conf) == gold),
               "best_of_n_lrm": float(c[int(np.argmax(r))])}
        for b in BETAS: row[f"lto_b{b:g}"] = lto_expected(r, c, b)
        if row["mixed"] and len(set(c)) == 2: row["within_auc"] = roc_auc_score(c, r)
        out.append(row)
    return pd.DataFrame(out)

def boot_ci(x, B=2000, seed=0):
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if len(x) == 0: return (np.nan, np.nan)
    m = rng.choice(x, (B, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def cluster_auc_ci(df, col, B=1000, seed=0):
    rng = np.random.default_rng(seed); uids = df["uid"].unique(); g = {u: d for u, d in df.groupby("uid")}
    vals = []
    for _ in range(B):
        d = pd.concat([g[u] for u in rng.choice(uids, len(uids))])
        if d["correct"].nunique() == 2: vals.append(roc_auc_score(d["correct"], d[col]))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)

# ---------------------------------------------------------------------------- main
def main(a):
    t0 = time.time()
    df, X = load_run(a.run_dir)
    meta = json.load(open(os.path.join(a.run_dir, "meta.json")))
    out = os.path.join(a.run_dir, "analysis"); os.makedirs(out, exist_ok=True)
    y = df["correct"].astype(int).to_numpy(); groups = df["uid"].to_numpy(); strat = df["subset"].to_numpy()
    L, d = X.shape[1], X.shape[2]
    from transformers import AutoConfig
    mc = AutoConfig.from_pretrained(meta["model"])
    cfg = {"heads": mc.num_attention_heads, "ff": mc.intermediate_size, "lr": 5e-6, "epochs": a.epochs, "bs": 32}
    print(f"{len(df)} samples, {df.uid.nunique()} questions, {L} layers x {d} dims; accuracy {y.mean():.3f}; LRM cfg {cfg}")

    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(X, strat, groups))
    df["r_lrm"] = np.nan; df["r_probe"] = np.nan; depth = {}
    depths = sorted(set([1, 2, 4, 6, 8, 10, 12, 14, L]) & set(range(1, L + 1)))
    for fi, (tr, te) in enumerate(folds):
        df.loc[df.index[te], "r_probe"] = fit_probe(X[tr], y[tr], X[te], seed=fi)
        if not a.skip_lrm:
            df.loc[df.index[te], "r_lrm"] = fit_lrm(X[tr], y[tr], X[te], cfg, a.device, seed=fi)
        for t in depths:                                  # LTO Fig. 3 analogue: only the first t latent steps
            depth.setdefault(t, np.full(len(df), np.nan))[te] = fit_probe(X[tr], y[tr], X[te], layers=slice(0, t), seed=fi)
        print(f"  fold {fi}: train {len(tr)} test {len(te)}  ({time.time()-t0:.0f}s)", flush=True)
    df.drop(columns=["text"]).to_csv(os.path.join(out, "oof_scores.csv"), index=False)

    rewards = ["r_probe"] + ([] if a.skip_lrm else ["r_lrm"])
    # ---- classifier quality
    auc_rows = []
    for sub, g in list(df.groupby("subset")) + [("ALL", df)]:
        e = {"subset": sub, "samples": len(g), "questions": g.uid.nunique(), "accuracy": g.correct.mean(),
             "hit_cap": g.hit_cap.mean(), "acc_uncapped": g.loc[~g.hit_cap, "correct"].mean(),
             "letter_mass_median": g.letter_mass.median()}
        for rc in rewards:
            if g.correct.nunique() == 2:
                e[f"auc_{rc}"] = roc_auc_score(g.correct, g[rc]); lo, hi = cluster_auc_ci(g, rc)
                e[f"auc_{rc}_lo"], e[f"auc_{rc}_hi"] = lo, hi
        auc_rows.append(e)
    AUC = pd.DataFrame(auc_rows); AUC.to_csv(os.path.join(out, "lrm_auc.csv"), index=False)
    D = pd.DataFrame([{"first_t_layers": t, "auc": roc_auc_score(y, depth[t])} for t in depths])
    D.to_csv(os.path.join(out, "auc_by_depth.csv"), index=False)

    # ---- selection (Table 1 analogue), one table per reward model
    rng = np.random.default_rng(0); sel_all = {}
    for rc in rewards:
        Q = per_question(df, rc)
        sim = []                                           # literal Algorithm 1 at the primary beta
        for uid, g in df.groupby("uid", sort=False):
            sim.append(np.mean([lto_simulate(g[rc].to_numpy(float), g["correct"].to_numpy(float), BETA_PRIMARY, rng)
                                for _ in range(200)]))
        Q["lto_sim_primary"] = sim
        Q.to_csv(os.path.join(out, f"per_question_{rc}.csv"), index=False); sel_all[rc] = Q
    methods = ["direct", "base", "first_sample", "majority_vote", "weighted_vote_lrm", "best_of_n_lrm"] + \
              [f"lto_b{b:g}" for b in BETAS] + ["lto_sim_primary", "oracle"]
    tabs = []
    for rc, Q in sel_all.items():
        for sub, g in list(Q.groupby("subset")) + [("ALL", Q)]:
            e = {"reward": rc, "subset": sub, "questions": len(g), "mixed_frac": g.mixed.mean(),
                 "within_q_auc": g.within_auc.mean() if "within_auc" in g else np.nan}
            for m in methods: e[m] = g[m].mean()
            diff = g[f"lto_b{BETA_PRIMARY:g}"] - g["majority_vote"]; e["lto_minus_mv"] = diff.mean()
            e["lto_minus_mv_lo"], e["lto_minus_mv_hi"] = boot_ci(diff)
            diff2 = g[f"lto_b{BETA_PRIMARY:g}"] - g["base"]; e["lto_minus_base"] = diff2.mean()
            e["lto_minus_base_lo"], e["lto_minus_base_hi"] = boot_ci(diff2)
            tabs.append(e)
    SEL = pd.DataFrame(tabs); SEL.to_csv(os.path.join(out, "selection.csv"), index=False)

    # ---- fit verdict per subset (pre-registered rule, see README)
    main_r = "r_probe" if a.skip_lrm else a.primary_reward
    V = []
    for sub in sorted(df.subset.unique()):
        aa = AUC[AUC.subset == sub].iloc[0]; ss = SEL[(SEL.reward == main_r) & (SEL.subset == sub)].iloc[0]
        lo = aa.get(f"auc_{main_r}_lo", np.nan)
        signal = (lo > 0.5) if not np.isnan(lo) else False
        gain = ss["lto_minus_mv_lo"] > 0
        verdict = "fits" if (signal and gain) else ("latent signal, no selection gain yet" if signal else
                  ("gain without clear signal" if gain else "no evidence"))
        V.append({"subset": sub, "auc": aa.get(f"auc_{main_r}"), "auc_ci": f"[{lo:.2f}, {aa.get(f'auc_{main_r}_hi', np.nan):.2f}]",
                  "mixed_frac": ss.mixed_frac, "base": ss.base, "majority_vote": ss.majority_vote,
                  "lto": ss[f"lto_b{BETA_PRIMARY:g}"], "lto_minus_mv": ss.lto_minus_mv,
                  "ci": f"[{ss.lto_minus_mv_lo:+.3f}, {ss.lto_minus_mv_hi:+.3f}]", "verdict": verdict})
    VER = pd.DataFrame(V); VER.to_csv(os.path.join(out, "fit_verdict.csv"), index=False)
    json.dump({"reward_primary": main_r, "beta_primary": BETA_PRIMARY, "betas": BETAS, "lrm_cfg": cfg,
               "folds": 5, "split": "StratifiedGroupKFold by question, stratified by subset", "seconds": time.time() - t0},
              open(os.path.join(out, "analysis_meta.json"), "w"), indent=2)
    pd.set_option("display.width", 250)
    print(AUC.round(3).to_string(index=False)); print(D.round(3).to_string(index=False))
    print(SEL.round(3).to_string(index=False)); print(VER.round(3).to_string(index=False))
    print(f"analysis -> {out} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--skip_lrm", action="store_true")
    ap.add_argument("--primary_reward", default="r_lrm")
    main(ap.parse_args())
