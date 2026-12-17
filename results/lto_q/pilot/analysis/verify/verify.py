"""Independent verifier for pilot reasoning/LRM claims. TRAIN pilot items only. CPU."""
import json, os, sys, numpy as np, torch
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
R = "/home/diversity_project/codemmlu/results"
RUNS = {"qwen05": ["pilot_a_m1024_k2", "pilot_b_m1024_k2"], "qwen15": ["pilot_a_m1024_k2", "pilot_b_m1024_k2"],
        "qwen3": ["pilot_a_m1024_k2_nps10", "pilot_b_m1024_k2_nps10"]}
def tobool(x):
    if isinstance(x, bool): return x
    if isinstance(x, str): assert x in ("True", "False"), x; return x == "True"
    raise TypeError(x)
def load(m, v):
    d = f"{R}/lto_q/gen/{m}/{RUNS[m]['ab'.index(v)]}"
    rows = [json.loads(l) for l in open(d + "/shard_000.jsonl")]
    X = np.load(d + "/shard_000.lat.npy").astype(np.float32)
    lr = [r["lat_row"] for r in rows]
    assert sorted(lr) == list(range(len(rows))) == list(range(X.shape[0])), "lat_row not a permutation"
    for r in rows:
        r["c"] = tobool(r["correct"]); r["L"] = int(r["cot_len"])
        assert r["c"] == (r["pred"] == r["gold"]), "correct != pred==gold"
    return rows, X[lr]
def b0(m):
    D = torch.load(f"{R}/boost/{m}/base/direct_trainx.pt", weights_only=False)
    out = {}
    for i, u in enumerate(D["uids"]):
        lp = np.asarray(D["letter_logp"][i], float); g = int(D["gold"][i])
        if g < 0: continue
        p = np.exp(lp - np.logaddexp.reduce(lp))
        out[u] = (int(lp.argmax() == g), float(p.max()), g)
    return out
def auc(y, s): return roc_auc_score(y, s) if len(set(y)) == 2 else float("nan")
def within(uids, y, s):
    """pairwise within-question AUC averaged over mixed questions"""
    w = []
    for u in sorted(set(uids)):
        i = np.flatnonzero(uids == u); c = y[i]
        if 0 < c.sum() < len(c):
            pos, neg = s[i][c == 1], s[i][c == 0]
            w.append(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
    return float(np.mean(w)) if w else float("nan"), len(w)
def oof_lr(X, y, g, npca=32, C=0.01, shuffle=False, seed=0):
    Xf = X.reshape(len(X), -1); s = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Xf, y, g):
        assert not set(g[tr]) & set(g[te]), "LEAK"
        sc = StandardScaler().fit(Xf[tr]); A, B = sc.transform(Xf[tr]), sc.transform(Xf[te])
        p = PCA(npca, random_state=0).fit(A); A, B = p.transform(A), p.transform(B)
        ytr = y[tr].copy()
        if shuffle: ytr = np.random.default_rng(seed).permutation(ytr)
        s[te] = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(A, ytr).decision_function(B)
    return s
out = {}
for m in RUNS:
    B = b0(m); data = {}
    for v in "ab":
        rows, X = load(m, v)
        for r in rows:
            assert r["uid"] in B; gl = r["labels"].index(r["gold"]); assert gl == B[r["uid"]][2], "gold mismatch vs B0"
        data[v] = (rows, X)
        L = np.array([r["L"] for r in rows]); y = np.array([r["c"] for r in rows], int)
        uids = np.array([r["uid"] for r in rows])
        nq = len(set(uids)); qs = sorted(set(uids))
        mixed = sum(0 < y[uids == u].sum() < 2 for u in qs)
        diff = sum(len({r["pred"] for r in rows if r["uid"] == u}) > 1 for u in qs)
        b0acc = np.mean([B[u][0] for u in qs])
        b0c = np.array([B[u][0] for u in uids]); b0conf = np.array([B[u][1] for u in uids])
        fix = int(((b0c == 0) & (y == 1)).sum()); brk = int(((b0c == 1) & (y == 0)).sum())
        conf = np.array([float(r["conf"]) for r in rows])
        sh = L <= 16
        e = dict(n=len(rows), nq=nq, pct_le16=round(100 * sh.mean(), 1), median_len=float(np.median(L)), mean_len=round(L.mean(), 1),
                 stop=dict(Counter(r["stop_reason"] for r in rows)), acc=round(100 * y.mean(), 1), b0_acc=round(100 * b0acc, 1),
                 acc_short=round(100 * y[sh].mean(), 1), acc_long=round(100 * y[~sh].mean(), 1),
                 mixed_q=int(mixed), pct_mixed=round(100 * mixed / nq, 1), answers_differ_pct=round(100 * diff / nq, 1),
                 fix=fix, brk=brk,
                 short_text_answer_only=round(100 * np.mean([r["text"].strip().lower().startswith(("the answer is", "the correct answer is")) for r in rows if r["L"] <= 16]), 1) if sh.any() else None)
        # scorers
        s_lat = oof_lr(X, y, uids); s_null = oof_lr(X, y, uids, shuffle=True)
        e["auc_conf"] = round(auc(y, conf), 3); e["auc_b0conf"] = round(auc(y, b0conf), 3)
        e["auc_lat"] = round(auc(y, s_lat), 3); e["auc_lat_shuffledlabels"] = round(auc(y, s_null), 3)
        e["wq_lat"], e["wq_n"] = within(uids, y, s_lat); e["wq_conf"], _ = within(uids, y, conf)
        e["wq_len_longer_correct"], _ = within(uids, y, L.astype(float))
        e["auc_lat_short"] = round(auc(y[sh], s_lat[sh]), 3); e["auc_lat_long"] = round(auc(y[~sh], s_lat[~sh]), 3)
        e["auc_conf_short"] = round(auc(y[sh], conf[sh]), 3); e["auc_conf_long"] = round(auc(y[~sh], conf[~sh]), 3)
        # alignment sanity: decode stated letter of short samples from latents (should be high if rows aligned)
        st = np.array([r["pred"] for r in rows]); ii = np.flatnonzero(sh)
        if len(ii) > 40:
            from sklearn.model_selection import cross_val_score
            Xs = X[ii][:, X.shape[1] * 3 // 4]
            e["align_pred_letter_acc_short"] = round(float(cross_val_score(LogisticRegression(C=0.01, max_iter=3000), StandardScaler().fit_transform(Xs), st[ii], cv=5).mean()), 3)
            e["align_majority_letter"] = round(Counter(st[ii]).most_common(1)[0][1] / len(ii), 3)
        out[f"{m}_{v}"] = e
        print(m, v, json.dumps(e), flush=True)
    # paired b-a per question
    (ra, _), (rb, _) = data["a"], data["b"]
    qa = {}; qb = {}
    for r in ra: qa.setdefault(r["uid"], []).append(r["c"])
    for r in rb: qb.setdefault(r["uid"], []).append(r["c"])
    d = np.array([np.mean(qb[u]) - np.mean(qa[u]) for u in qa])
    bs = np.random.default_rng(0).choice(d, (10000, len(d))).mean(1)
    out[f"{m}_b_minus_a"] = [round(100 * d.mean(), 2), round(100 * np.percentile(bs, 2.5), 1), round(100 * np.percentile(bs, 97.5), 1)]
    print(m, "b-a", out[f"{m}_b_minus_a"], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify.json"), "w"), indent=1, default=float)
