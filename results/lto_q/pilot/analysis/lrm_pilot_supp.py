"""Supplement: is the latent signal between-question (difficulty) or within-question (which sample is right)?
(1) B0 direct confidence (no CoT, question-level) as a scorer of CoT-sample correctness.
(2) within-question-demeaned latents (sample latent - its question's mean over samples) -> LR, grouped CV; within-q AUC.
(3) sanity: how well latents (PCA LR) predict 'short' (<=16 tok) -- the length confound.
"""
import json, os, sys, warnings
import numpy as np, pandas as pd, torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, os.path.dirname(__file__))
from lrm_pilot_probe import load, RUNS, within, select, boot_q, auc, ROOT, OUT, SEEDS
warnings.filterwarnings("ignore")

def b0conf(model):
    D = torch.load(os.path.join(ROOT, "results/boost", model, "base", "direct_trainx.pt"), weights_only=False)
    out = {}
    for u, lp in zip(D["uids"], D["letter_logp"]):
        lp = np.asarray(lp, float); lp = lp[np.isfinite(lp)]; out[u] = float(np.exp(lp - np.logaddexp.reduce(lp)).max())
    return out

def cv_scores(F, y, uids, C=0.01):
    S = []
    for s in SEEDS:
        rng = np.random.default_rng(s); perm = {u: i for i, u in enumerate(rng.permutation(np.unique(uids)))}
        g = np.array([perm[u] for u in uids]); sc = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(F, y, g):
            ss = StandardScaler().fit(F[tr]); p = PCA(min(64, len(tr) - 1), random_state=s).fit(ss.transform(F[tr]))
            A, B = p.transform(ss.transform(F[tr])), p.transform(ss.transform(F[te]))
            s2 = StandardScaler().fit(A)
            sc[te] = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(s2.transform(A), y[tr]).decision_function(s2.transform(B))
        S.append(pd.Series(sc).rank(pct=True).to_numpy())
    return np.mean(S, 0), [auc(y, x) for x in S]

R = {}
for model in RUNS:
    bc = b0conf(model)
    da, Xa = load(model, "a"); db, Xb = load(model, "b")
    for sn, (df, X) in {"a": (da, Xa), "b": (db, Xb), "ab": (pd.concat([da, db], ignore_index=True), np.concatenate([Xa, Xb]))}.items():
        y = df["correct"].to_numpy(); u = df["uid"].to_numpy(); F = X.reshape(len(X), -1)
        r = {}
        s = df["uid"].map(bc).to_numpy() + 1e-9 * np.random.default_rng(0).random(len(df))
        r["b0conf_auc"] = auc(y, s); r["b0conf_auc_ci"] = boot_q(df, lambda i: auc(y[i], s[i]))
        # demeaned latents
        Fm = F - pd.DataFrame(F).groupby(u).transform("mean").to_numpy()
        sd, aucs = cv_scores(Fm, y, u)
        r["demeaned_pooled_auc"] = auc(y, sd); r["demeaned_within_auc"], r["n_mixed_q"] = within(df, sd)
        wq = [roc_auc_score(g["correct"], g["s"]) for _, g in df.assign(s=sd).groupby("uid") if 0 < g["correct"].sum() < len(g)]
        bs = np.random.default_rng(0).choice(wq, (2000, len(wq))).mean(1); r["demeaned_within_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        r["demeaned_select"] = select(df, sd)
        cm = df["conf"].to_numpy() - df.groupby("uid")["conf"].transform("mean").to_numpy()
        r["conf_within_auc"] = within(df, df["conf"].to_numpy())[0]
        # length confound: latents -> short
        sh = df["short"].to_numpy()
        if 0 < sh.sum() < len(sh):
            ssh, _ = cv_scores(F, sh, u); r["latent_predicts_short_auc"] = auc(sh, ssh)
        # mixed-pair composition by length
        comp = {"short_short": 0, "long_long": 0, "short_long": 0}; short_wins = []
        for _, g in df.groupby("uid"):
            c = g["correct"].to_numpy()
            if 0 < c.sum() < len(c) and len(g) == 2:
                k = sorted(g["short"]); comp[["long_long", "short_long", "short_short"][sum(k)]] += 1
                if sum(k) == 1: short_wins.append(int(g.loc[g["short"] == 1, "correct"].iloc[0]))
        r["mixed_pair_length_mix"] = comp; r["short_correct_in_short_long_pairs"] = [float(np.mean(short_wins)) if short_wins else None, len(short_wins)]
        R[f"{model}/{sn}"] = r; print(model, sn, json.dumps(r, default=float), flush=True)
json.dump(R, open(os.path.join(OUT, "supp.json"), "w"), indent=1, default=float)
