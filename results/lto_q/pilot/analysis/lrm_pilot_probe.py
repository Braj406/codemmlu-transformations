"""Pilot: can a latent classifier (LTO LRM proxy) separate correct vs incorrect CoT samples, and does short CoT hurt?
TRAIN-only pilot items. CPU. Grouped 5-fold CV by question uid x 5 seeds. Writes results.json + results.md next to this file.
"""
import json, os, sys, warnings, time
import numpy as np, pandas as pd, torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
ROOT = "/home/diversity_project/codemmlu"; OUT = os.path.join(ROOT, "results/lto_q/pilot/analysis")
RUNS = {"qwen05": ("pilot_a_m1024_k2", "pilot_b_m1024_k2"), "qwen15": ("pilot_a_m1024_k2", "pilot_b_m1024_k2"),
        "qwen3": ("pilot_a_m1024_k2_nps10", "pilot_b_m1024_k2_nps10")}
SHORT = 16; SEEDS = [0, 1, 2, 3, 4]; NF = 5; CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]; NPCA = 64

def load(model, v):
    d = os.path.join(ROOT, "results/lto_q/gen", model, RUNS[model]["ab".index(v)])
    df = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "shard_000.jsonl"))])
    X = np.load(os.path.join(d, "shard_000.lat.npy")).astype(np.float32)[df["lat_row"].to_numpy()]
    df["correct"] = df["correct"].astype(str).eq("True").astype(int)
    lp = np.array([np.array(x if isinstance(x, list) else json.loads(x), float) for x in df["logp"]], dtype=object)
    df["maxsoft"] = [float(np.exp(l - np.logaddexp.reduce(l)).max()) for l in lp]
    for c in ["conf", "letter_mass", "mean_tok_lp", "cot_len"]: df[c] = df[c].astype(float)
    df["short"] = (df["cot_len"] <= SHORT).astype(int)
    return df.reset_index(drop=True), X

def b0(model, uids):
    D = torch.load(os.path.join(ROOT, "results/boost", model, "base", "direct_trainx.pt"), weights_only=False)
    pos = {u: i for i, u in enumerate(D["uids"])}; out = {}
    for u in uids:
        i = pos[u]; assert D["gold"][i] >= 0
        out[u] = int(np.argmax(np.asarray(D["letter_logp"][i])) == D["gold"][i])
    return out

def inner_C(A, y, g, seed):
    """pick C by grouped 3-fold inner CV on the training fold (AUC)."""
    gk = GroupKFold(3); best = (-1, CS[0])
    for C in CS:
        s = []
        for tr, te in gk.split(A, y, g):
            if len(set(y[te])) < 2 or len(set(y[tr])) < 2: continue
            m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A[tr], y[tr])
            s.append(roc_auc_score(y[te], m.decision_function(A[te])))
        if s and np.mean(s) > best[0]: best = (np.mean(s), C)
    return best[1]

def feats(name, Xtr, Xte, dtr, dte, seed):
    L = Xtr.shape[1]
    if name.startswith("L"):           # single layer, standardized
        l = int(name[1:]); A, B = Xtr[:, l], Xte[:, l]
        sc = StandardScaler().fit(A); return sc.transform(A), sc.transform(B)
    A, B = Xtr.reshape(len(Xtr), -1), Xte.reshape(len(Xte), -1)
    sc = StandardScaler().fit(A); A, B = sc.transform(A), sc.transform(B)
    p = PCA(min(NPCA, len(A) - 1), random_state=seed, svd_solver="randomized").fit(A)
    A, B = p.transform(A), p.transform(B); s = StandardScaler().fit(A); A, B = s.transform(A), s.transform(B)
    if name in ("pca_conf", "mlp_conf"):
        c = lambda d: np.log(np.clip(d["conf"].to_numpy(), 1e-6, 1 - 1e-6))[:, None]
        ca, cb = c(dtr), c(dte); m, sd = ca.mean(), ca.std() + 1e-9
        A, B = np.hstack([A, (ca - m) / sd]), np.hstack([B, (cb - m) / sd])
    return A, B

def fold_job(name, X, df, tr, te, seed):
    y = df["correct"].to_numpy(); g = df["uid"].to_numpy()
    if name == "conf_lr":   # logistic on log-conf alone (monotone -> same AUC as conf; kept as the like-for-like reference)
        A = np.log(np.clip(df["conf"].to_numpy(), 1e-6, 1))[:, None]
        return te, LogisticRegression().fit(A[tr], y[tr]).decision_function(A[te])
    A, B = feats(name, X[tr], X[te], df.iloc[tr], df.iloc[te], seed)
    if name.startswith("mlp"):
        m = MLPClassifier((64,), alpha=1.0, max_iter=400, early_stopping=False, random_state=seed).fit(A, y[tr])
        return te, m.predict_proba(B)[:, 1]
    C = inner_C(A, y[tr], g[tr], seed)
    return te, LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, y[tr]).decision_function(B)

def oof(name, X, df):
    """OOF scores per seed; returns [n_seeds, N] (rank-normalized within seed so averaging across seeds is fair)."""
    jobs = []
    for s in SEEDS:
        uids = df["uid"].unique(); rng = np.random.default_rng(s); perm = {u: i for i, u in enumerate(rng.permutation(uids))}
        gid = df["uid"].map(perm).to_numpy()
        for tr, te in GroupKFold(NF).split(X, df["correct"], gid % NF if False else gid):
            jobs.append((s, tr, te))
    res = Parallel(n_jobs=25)(delayed(fold_job)(name, X, df, tr, te, s) for s, tr, te in jobs)
    S = np.zeros((len(SEEDS), len(df)))
    for (s, _, _), (te, sc) in zip(jobs, res): S[SEEDS.index(s), te] = sc
    return S

# ---------------------------------------------------------------- metrics
def auc(y, s): return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan
def rank(s): return pd.Series(s).rank(pct=True).to_numpy()

def within(df, s):
    w = []
    for _, g in df.assign(s=s).groupby("uid"):
        c, r = g["correct"].to_numpy(), g["s"].to_numpy()
        if 0 < c.sum() < len(c): w.append(roc_auc_score(c, r))
    return (float(np.mean(w)) if w else np.nan), len(w)

def select(df, s):
    sel, rnd, mv, orc = [], [], [], []
    for _, g in df.assign(s=s).groupby("uid"):
        c = g["correct"].to_numpy(float); r = g["s"].to_numpy()
        top = np.flatnonzero(r == r.max()); sel.append(c[top].mean())
        rnd.append(c.mean()); orc.append(c.max())
        vc = g["pred"].value_counts(); win = vc[vc == vc.max()].index        # tie -> uniform over tied answers (expectation)
        mv.append(np.mean([float(p == g["gold"].iloc[0]) for p in win]))
    return dict(select=np.mean(sel), random=np.mean(rnd), mv=np.mean(mv), oracle=np.mean(orc))

def boot_q(df, fn, B=1000, seed=0):
    rng = np.random.default_rng(seed); groups = [g.index.to_numpy() for _, g in df.groupby("uid")]; v = []
    for _ in range(B):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        x = fn(idx)
        if not np.isnan(x): v.append(x)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def evaluate(df, scores, perseed):
    y = df["correct"].to_numpy(); out = {}; sh = df["short"].to_numpy() == 1
    for k, s in scores.items():
        r = {"auc": auc(y, s)}
        if k in perseed: r["auc_seed_sd"] = float(np.std([auc(y, x) for x in perseed[k]]))
        r["auc_ci"] = boot_q(df, lambda i: auc(y[i], s[i]))
        r["auc_short"] = auc(y[sh], s[sh]); r["auc_long"] = auc(y[~sh], s[~sh])
        r["auc_short_ci"] = boot_q(df[sh].reset_index(drop=True), lambda i, ys=y[sh], ss=s[sh]: auc(ys[i], ss[i])) if sh.sum() > 10 else None
        r["auc_long_ci"] = boot_q(df[~sh].reset_index(drop=True), lambda i, ys=y[~sh], ss=s[~sh]: auc(ys[i], ss[i])) if (~sh).sum() > 10 else None
        r["within_auc"], r["n_mixed_q"] = within(df, s)
        r.update(select(df, s)); out[k] = r
    # paired: latent+conf vs conf (and pca vs conf) AUC difference, bootstrap over questions
    c = scores["conf"]
    for k in ["pca_conf", "pca", "mlp_conf"]:
        if k in scores:
            out[k]["d_auc_vs_conf"] = float(auc(y, scores[k]) - auc(y, c))
            out[k]["d_auc_vs_conf_ci"] = boot_q(df, lambda i, s=scores[k]: auc(y[i], s[i]) - auc(y[i], c[i]))
            for nm, m in (("short", sh), ("long", ~sh)):
                if m.sum() > 10 and len(set(y[m])) == 2:
                    d2 = df[m].reset_index(drop=True); ys, ss, cs = y[m], scores[k][m], c[m]
                    out[k][f"d_auc_vs_conf_{nm}"] = float(auc(ys, ss) - auc(ys, cs))
                    out[k][f"d_auc_vs_conf_{nm}_ci"] = boot_q(d2, lambda i: auc(ys[i], ss[i]) - auc(ys[i], cs[i]))
    return out

def describe(df, b0m):
    y = df["correct"]; sh = df["short"] == 1
    qs = df.groupby("uid")
    return dict(n=len(df), n_q=df["uid"].nunique(), acc=y.mean(), b0=np.mean([b0m[u] for u in df["uid"].unique()]),
                frac_short=sh.mean(), acc_short=y[sh].mean() if sh.any() else np.nan, acc_long=y[~sh].mean() if (~sh).any() else np.nan,
                n_short=int(sh.sum()), cot_len_median=float(df["cot_len"].median()), cot_len_mean=float(df["cot_len"].mean()),
                frac_cap=float(df["hit_cap"].astype(str).eq("True").mean()),
                frac_mixed_q=float(qs["correct"].apply(lambda c: 0 < c.sum() < len(c)).mean()),
                agree_b0_short=float(np.mean([(r.correct == b0m[r.uid]) for r in df[sh].itertuples()])) if sh.any() else np.nan)

def main():
    t0 = time.time(); R = {}
    for model in RUNS:
        da, Xa = load(model, "a"); dbb, Xb = load(model, "b"); b0m = b0(model, da["uid"].unique())
        sets = {"a": (da, Xa), "b": (dbb, Xb), "ab": (pd.concat([da, dbb], ignore_index=True), np.concatenate([Xa, Xb]))}
        for sn, (df, X) in sets.items():
            L = X.shape[1]; layers = sorted({max(0, round(L * f) - 1) for f in (0.25, 0.5, 0.75, 1.0)})
            scores, perseed = {}, {}
            for c in ["conf", "letter_mass", "maxsoft", "mean_tok_lp", "cot_len"]: scores[c] = df[c].to_numpy()
            scores["neg_cot_len"] = -df["cot_len"].to_numpy()
            for name in [f"L{l}" for l in layers] + ["pca", "pca_conf", "mlp", "mlp_conf"]:
                S = oof(name, X, df); perseed[name] = S
                scores[name] = np.mean([rank(s) for s in S], 0)
            R[f"{model}/{sn}"] = dict(desc=describe(df, b0m), layers=[l + 1 for l in layers], metrics=evaluate(df, scores, perseed))
            print(f"{model}/{sn} done {time.time()-t0:.0f}s", flush=True)
            json.dump(R, open(os.path.join(OUT, "results.json"), "w"), indent=1, default=float)
    write_md(R)

def f(x, p=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"
def ci(c): return "" if not c else f" [{c[0]:.2f},{c[1]:.2f}]"

def write_md(R):
    L = ["# Pilot LRM probe: correct-vs-incorrect from latents (TRAIN pilot items, grouped 5-fold x 5 seeds)", ""]
    for key, r in R.items():
        d = r["desc"]; M = r["metrics"]
        L += [f"## {key}  (n={d['n']} samples, {d['n_q']} q; acc {d['acc']:.3f}, B0 {d['b0']:.3f}; short<=16 tok {d['frac_short']:.2f} "
              f"(acc short {f(d['acc_short'])}, long {f(d['acc_long'])}); mixed q {d['frac_mixed_q']:.2f}; latent layers {r['layers']})", "",
              "| scorer | AUC [95% CI] | seed sd | AUC short | AUC long | within-q AUC (n mixed q) | select | random | MV | oracle |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k, m in M.items():
            L.append(f"| {k} | {f(m['auc'])}{ci(m['auc_ci'])} | {f(m.get('auc_seed_sd'))} | {f(m['auc_short'])}{ci(m['auc_short_ci'])} | "
                     f"{f(m['auc_long'])}{ci(m['auc_long_ci'])} | {f(m['within_auc'])} ({m['n_mixed_q']}) | {f(m['select'])} | {f(m['random'])} | {f(m['mv'])} | {f(m['oracle'])} |")
        for k in ["pca", "pca_conf", "mlp_conf"]:
            m = M[k]
            L.append(f"- dAUC({k} - conf): all {f(m['d_auc_vs_conf'])}{ci(m['d_auc_vs_conf_ci'])}; short {f(m.get('d_auc_vs_conf_short'))}{ci(m.get('d_auc_vs_conf_short_ci'))}; "
                     f"long {f(m.get('d_auc_vs_conf_long'))}{ci(m.get('d_auc_vs_conf_long_ci'))}")
        L.append("")
    open(os.path.join(OUT, "results.md"), "w").write("\n".join(L))

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "md": write_md(json.load(open(os.path.join(OUT, "results.json"))))
    else: main()
