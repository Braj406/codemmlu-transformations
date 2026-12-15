# ============================================================================
# Cell 14 — does the latent trajectory signal (summer classifier features)
# separate right from wrong answers on each subset?
#   * single-metric AUC: each metric averaged over layers
#   * grouped-CV logistic regression on the full [layers x 4] metric matrix,
#     split by QUESTION (a question's original + variants stay in one fold),
#     same leakage rule as the summer Cell 16.
# AUC ~0.5 = no signal. Needs both classes in a subset; small subsets are noisy.
# ============================================================================
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold

def latent_rows(recs):
    rows = []
    for r in recs:
        items = [("original", r["original"])] + [(k, s) for k, v in r["variants"].items() for s in v["samples"]]
        for src, s in items:
            if s["metrics"].numel() == 0: continue
            rows.append({"uid": r["uid"], "subset": r["subset"], "source": src, "label": int(s["correct"]),
                         "gen_len": s["gen_len"], "M": s["metrics"].float().numpy()})
    return rows

LAT = latent_rows(recs)
gl = np.array([r["gen_len"] for r in LAT])
print(f"usable trajectories: {len(LAT)} | generated tokens median {np.median(gl):.0f}, mean {gl.mean():.1f}")
if np.median(gl) < 3:
    print("WARNING: most answers are 1-2 tokens, so per-layer entropy / rank / ID are near-constant.\n"
          "         Raise max_new_tokens or set ANSWER_STYLE = 'codemmlu_cot' for a meaningful latent analysis.")

lat_table = []
for sub in SUBSETS:
    rs = [r for r in LAT if r["subset"] == sub]
    if not rs: continue
    y = np.array([r["label"] for r in rs]); g = np.array([r["uid"] for r in rs])
    X = np.stack([r["M"].reshape(-1) for r in rs])
    entry = {"subset": sub, "rows": len(rs), "correct_rate": y.mean()}
    if 0 < y.sum() < len(y):
        for i, m in enumerate(METRIC_NAMES):
            entry[f"auc_{m}"] = roc_auc_score(y, np.stack([r["M"][:, i].mean() for r in rs]))
        n_groups = len(set(g))
        if n_groups >= 5 and min(y.sum(), len(y) - y.sum()) >= 5:
            probs = np.full(len(y), np.nan)
            for tr, te in GroupKFold(n_splits=5).split(X, y, g):
                if len(set(y[tr])) < 2: continue
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
                clf.fit(X[tr], y[tr]); probs[te] = clf.predict_proba(X[te])[:, 1]
            ok = ~np.isnan(probs)
            if ok.sum() and len(set(y[ok])) == 2:
                entry["auc_logreg_cv"] = roc_auc_score(y[ok], probs[ok])
    lat_table.append(entry)
LATENT = pd.DataFrame(lat_table)
print(LATENT.round(3).to_string(index=False))


# ============================================================================
# v3 additions
# (a) QUESTION-STATE PROBE: hidden state of the last prompt token (before any answer
#     token), one layer at a time, PCA-32 + logistic regression, grouped CV by question.
#     Targets: original correctness, and fragility under option rotation.
# (b) EIGENSCORE (INSIDE, arXiv 2402.03744): spread of a question's variant
#     embeddings (mean-pooled generated hidden states) at each layer; high spread
#     should mean the model is unsure. AUC vs original correctness, per subset.
# ============================================================================
from sklearn.decomposition import PCA

def _grouped_auc(X, y, groups, n_pca=32, folds=5):
    if len(set(y)) < 2 or min(y.sum(), len(y) - y.sum()) < 5 or len(set(groups)) < folds: return np.nan
    probs = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        if len(set(y[tr])) < 2: continue
        k = min(n_pca, X.shape[1], len(tr) - 1)
        clf = make_pipeline(StandardScaler(), PCA(n_components=k, random_state=SEED),
                            LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(X[tr], y[tr]); probs[te] = clf.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(probs)
    return roc_auc_score(y[ok], probs[ok]) if ok.sum() and len(set(y[ok])) == 2 else np.nan

frag = dict(zip(ROT["uid"], ROT["flips"])) if "ROT" in dir() and len(ROT) else {}
q_rows = [r for r in recs if r["original"].get("prompt_hidden") is not None and r["original"]["prompt_hidden"].numel()]
probe_table = []
if q_rows:
    n_layers = q_rows[0]["original"]["prompt_hidden"].shape[0]
    layers = sorted(set([n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers - 1]))
    for sub in SUBSETS + ["ALL"]:
        rs = [r for r in q_rows if sub == "ALL" or r["subset"] == sub]
        if len(rs) < 20: continue
        y_c = np.array([int(r["original"]["correct"]) for r in rs]); g_ = np.array([r["uid"] for r in rs])
        y_f = np.array([int(frag.get(r["uid"], False)) for r in rs])
        entry = {"subset": sub, "n": len(rs), "correct_rate": y_c.mean(), "fragile_rate": y_f.mean()}
        for l in layers:
            X = np.stack([r["original"]["prompt_hidden"][l].float().numpy() for r in rs])
            entry[f"auc_correct_L{l}"] = _grouped_auc(X, y_c, g_)
            if frag: entry[f"auc_fragile_L{l}"] = _grouped_auc(X, y_f, g_)
        probe_table.append(entry)
PROBE = pd.DataFrame(probe_table)
print("\nQuestion-state probe (last prompt token, before answering), grouped-CV AUC by layer:")
print(PROBE.round(3).to_string(index=False) if len(PROBE) else "  skipped: needs >= 20 questions per subset with prompt hidden states (save_prompt_hidden=True)")

def eigenscore(H, alpha=1e-3):
    """INSIDE EigenScore for one question at one layer. H: [K variants, d]."""
    K = H.shape[0]
    if K < 3: return np.nan
    Z = H - H.mean(0, keepdims=True)
    C = Z @ Z.T / H.shape[1]                         # K x K Gram (cheaper than d x d)
    ev = np.linalg.eigvalsh(C + alpha * np.eye(K))
    return float(np.mean(np.log(np.clip(ev, 1e-12, None))))

es_rows = []
for r in recs:
    hs = [r["original"]["hidden"]] + [s["hidden"] for v in r["variants"].values() for s in v["samples"]
                                      if s["applied"] and not s.get("duplicate") and s["hidden"].numel()]
    hs = [h for h in hs if h.numel() and h.dim() == 2]
    if len(hs) < 3: continue
    Hs = torch.stack(hs).float().numpy()             # [K, L+1, d]
    es_rows.append({"subset": r["subset"], "correct": int(r["original"]["correct"]), "K": len(hs),
                    **{f"L{l}": eigenscore(Hs[:, l, :]) for l in range(Hs.shape[1])}})
ES = pd.DataFrame(es_rows)
if len(ES):
    lcols = [c for c in ES.columns if c.startswith("L")]
    out = []
    for sub, g_ in list(ES.groupby("subset")) + [("ALL", ES)]:
        if g_["correct"].nunique() < 2: continue
        aucs = {c: roc_auc_score(g_["correct"], -g_[c]) for c in lcols}   # low spread -> predicts correct
        best = max(aucs, key=lambda c: abs(aucs[c] - 0.5))
        out.append({"subset": sub, "n": len(g_), "auc_mid_layer": aucs[lcols[len(lcols) // 2]],
                    "best_layer": best, "auc_best_layer": aucs[best]})
    print("\nEigenScore across each question's variants (AUC for predicting the original answer is correct;")
    print("best_layer is chosen post hoc, so treat it as optimistic):")
    print(pd.DataFrame(out).round(3).to_string(index=False))
