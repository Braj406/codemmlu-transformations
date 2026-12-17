"""Step-1b re-pilot analysis (forced short real reasoning). CPU only; TRAIN pilot (POOL) items only; never opens
gold_test.json (lq_common.guard_test_gold) and never touches DEV / TEST.

  CUDA_VISIBLE_DEVICES="" python results/lto_q/pilot/analysis/repilot_analysis.py select   # after Stage A (qwen15)
  CUDA_VISIBLE_DEVICES="" python results/lto_q/pilot/analysis/repilot_analysis.py report   # after Stage B

Runs read: results/lto_q/gen/<model>/pilot_<v>_m768_k4_nps10 (v in b, c, d, e; 90 pilot uids x k=4) and, for
reference only, the step-1 runs pilot_{a,b}_m1024_k2[_nps10] restricted to the same 90 uids (k=2, cap 1024).

PRE-SET SELECTION RULE (fixed in this docstring and in lto_q/queue_step1b.sh before any step-1b data existed;
copied verbatim into choice.json). Applied to the qwen15 Stage-A runs b, c, d, e (same 90 items, k=4, max_new 768):
  real reasoning (per sample) = cot_len > 16 tokens AND not "answer_only" under the profile analyst's split rule
                                (reasoning_analysis.classify: <= 3 words before the first "(the) (correct) answer is";
                                a text without that phrase is judged on all its words)
  eligible  iff  real-reasoning share >= 60%  AND  cap-hit rate (stop_reason == cap at 768) <= 5%
                 AND  loop rate (stop_reason == loop) <= 5%
                 AND  stage-2 accuracy (forced readout, mean over samples) >= stage-2 accuracy of variant b - 3 points
                      (same items)
  choice    among eligible variants: the highest fraction of questions with mixed correctness across their 4 samples;
            tie -> higher stage-2 accuracy; remaining tie -> alphabetical order.
            If none is eligible: b, flagged NONE_ELIGIBLE.
(b itself is a candidate if it meets the rule.) Thresholds compared with a 1e-9 float tolerance.

Report (per model x variant): CoT length distribution and real-reasoning share (plus the analyst's three text
classes and an "early commit" diagnostic: <= 3 words before "the correct/right/best option/choice/answer/solution
is", i.e. a letter stated before any reasoning without using the banned word "answer"), cap / loop / eos / stated
rates, stage-2 accuracy vs B0 (results/boost/<m>/base/direct_trainx.pt, TRAIN gold) and vs variant b
(paired, question bootstrap), majority vote over the k samples (ties: expectation over the tied letters), oracle
(any sample correct), mixed-correctness and answers-differ fractions, fix / break vs B0 (sample level).
Classifier (correct vs incorrect sample, grouped-by-uid 5-fold CV x 5 seeds, out-of-fold scores rank-normalised
per seed then averaged): logistic regression on PCA-32 / PCA-64 of the standardised all-layer pooled latents
(C by inner grouped 3-fold CV), the same on per-question demeaned latents (latent - mean of its question's k
samples; needs only the question's own unlabeled samples), stage-2 confidence, B0 direct confidence (question
level), mean token log-prob, CoT length. Metrics: pooled AUC, within-question AUC (pairwise, mixed questions),
selection accuracy of the top-scored sample per question vs random (mean over samples) vs MV vs oracle; 95% CIs
by question bootstrap (1000 resamples).
Writes results/lto_q/pilot/repilot/{choice.json | report.json, report.md}.
"""
import glob, json, os, re, sys, time, warnings
from collections import Counter, defaultdict
import numpy as np

REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_common as Q  # noqa: E402
Q.guard_test_gold()
warnings.filterwarnings("ignore")

# env overrides are for testing the script on smoke data only (defaults = the real re-pilot)
GEN = os.environ.get("REPILOT_GEN", os.path.join(REPO, "results/lto_q/gen"))
OUT = os.environ.get("REPILOT_OUT", os.path.join(REPO, "results/lto_q/pilot/repilot"))
OLD_GEN = os.path.join(REPO, "results/lto_q/gen")
MODELS = ["qwen15", "qwen05", "qwen3"]
NEW_VARIANTS = ["b", "c", "d", "e"]
NEW_TAG = os.environ.get("REPILOT_TAG", "pilot_{v}_m768_k4_nps10")
OLD_TAG = {"qwen05": "pilot_{v}_m1024_k2", "qwen15": "pilot_{v}_m1024_k2", "qwen3": "pilot_{v}_m1024_k2_nps10"}
SHORT = 16
EPS = 1e-9
RULE = {"decider_model": "qwen15", "candidates": NEW_VARIANTS, "real_reasoning_min": 0.60, "cap_hit_max": 0.05,
        "loop_max": 0.05, "acc_min_vs_b_pts": -3.0,
        "real_reasoning_def": "cot_len > 16 AND not answer_only (<= 3 words before the first '(the) (correct) answer "
                              "is'; whole text if absent) [reasoning_analysis.classify]",
        "objective": "max fraction of questions with mixed correctness across the 4 samples",
        "tie_break": "higher stage-2 accuracy, then alphabetical", "fallback": "b, flagged NONE_ELIGIBLE"}
BUCKETS = [(0, 16, "<=16"), (17, 64, "17-64"), (65, 256, "65-256"), (257, 512, "257-512"), (513, 10 ** 9, ">512")]
ANS = re.compile(r"(the )?(correct )?answer is", re.I)                     # reasoning_analysis.py, unchanged
EARLY = re.compile(r"(correct|right|best)\s+(option|choice|answer|solution)\s+(is|would be)", re.I)
SEEDS, NF, CS, NBOOT = [0, 1, 2, 3, 4], 5, [1e-4, 1e-3, 1e-2, 1e-1, 1.0], 1000


# ============================================================================ loading
def classify(t):
    """reasoning_analysis.classify (profile analyst's split rule), unchanged."""
    m = ANS.search(t)
    pre = (t[:m.start()] if m else t).strip()
    words = len(pre.split())
    if words <= 3:
        return "answer_only"
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", pre) if s.strip()]
    if len(sents) <= 1 and words <= 40:
        return "one_sentence"
    return "real_reasoning"


def early_commit(t):
    m = EARLY.search(t)
    return bool(m) and len(t[:m.start()].split()) <= 3


def load_run(d, keep_uids=None, need_lat=False):
    rows, lat = [], []
    for f in sorted(glob.glob(os.path.join(d, "shard_*.jsonl"))):
        rr = [json.loads(x) for x in open(f)]
        if need_lat:
            X = np.load(f[:-len(".jsonl")] + ".lat.npy")
            lat.append(X[[r["lat_row"] for r in rr]])
        rows += rr
    X = np.concatenate(lat).astype(np.float32) if need_lat and lat else None
    if keep_uids is not None:
        idx = [i for i, r in enumerate(rows) if r["uid"] in keep_uids]
        rows = [rows[i] for i in idx]
        X = X[idx] if X is not None else None
    for r in rows:
        assert r["gold"] and isinstance(r["correct"], bool) and r["correct"] == (r["pred"] == r["gold"])
        r["cls"] = classify(r["text"])
        r["real"] = r["cot_len"] > SHORT and r["cls"] != "answer_only"
        r["early"] = early_commit(r["text"])
    meta = json.load(open(os.path.join(d, "meta.json")))
    return rows, X, meta


def b0_info(model):
    import torch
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


def find_runs(models, with_old=True, with_lat=False):
    runs = {}
    for m in models:
        for v in NEW_VARIANTS:
            d = os.path.join(GEN, m, NEW_TAG.format(v=v))
            if glob.glob(os.path.join(d, "shard_*.json")):
                runs[(m, v)] = d
    uids = None
    ref = {}
    for (m, v), d in runs.items():
        rows, _, _ = load_run(d)
        u = sorted({r["uid"] for r in rows})
        assert uids is None or u == uids, f"{m}/{v}: different item set"
        uids = u
    if with_old and uids:
        for m in models:
            for v in "ab":
                d = os.path.join(OLD_GEN, m, OLD_TAG[m].format(v=v))
                if glob.glob(os.path.join(d, "shard_*.json")):
                    ref[(m, f"{v}_old")] = d
    return runs, ref, set(uids or [])


# ============================================================================ basic metrics
def qboot(vals_by_q, B=NBOOT, seed=0):
    """vals_by_q: array [n_q] (nan allowed = question not applicable). Mean + 95% CI over question resamples."""
    v = np.asarray(vals_by_q, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (B, len(v)))
    bs = np.nanmean(v[idx], 1)
    bs = bs[np.isfinite(bs)]
    return [float(np.nanmean(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if len(bs) else [
        float("nan")] * 3


def mv_value(L, gold):
    vc = Counter(r["pred"] for r in L)
    top = max(vc.values())
    win = [p for p, c in vc.items() if c == top]
    return float(np.mean([p == gold for p in win]))


def basic(rows, b0, b_rows=None):
    n = len(rows)
    byq = defaultdict(list)
    for r in rows:
        byq[r["uid"]].append(r)
    qs = sorted(byq)
    L = np.array([r["cot_len"] for r in rows])
    cls = Counter(r["cls"] for r in rows)
    rs = Counter(r["stop_reason"] for r in rows)
    real = [r["real"] for r in rows]
    out = {"n_samples": n, "n_q": len(qs), "k": round(n / len(qs), 2),
           "cot_len": {"mean": float(L.mean()), "median": float(np.median(L)),
                       **{f"p{q}": float(np.percentile(L, q)) for q in (10, 25, 75, 90)}, "max": int(L.max())},
           "bucket_pct": {nm: 100 * float(np.mean([lo <= x <= hi for x in L])) for lo, hi, nm in BUCKETS},
           "text_class_pct": {k: 100 * cls[k] / n for k in ("answer_only", "one_sentence", "real_reasoning")},
           "real_reasoning": float(np.mean(real)), "early_commit": float(np.mean([r["early"] for r in rows])),
           "cap_hit": rs["cap"] / n, "loop": rs["loop"] / n, "eos": rs["eos"] / n, "answer_stop": rs["answer"] / n,
           "stated": float(np.mean([r["stated"] is not None for r in rows])),
           "acc": float(np.mean([r["correct"] for r in rows])),
           "acc_real": float(np.mean([r["correct"] for r in rows if r["real"]])) if any(real) else float("nan"),
           "acc_not_real": float(np.mean([r["correct"] for r in rows if not r["real"]])) if not all(real) else float("nan"),
           "agree_stated_forced": float(np.mean([r["stated"] == r["pred"] for r in rows if r["stated"]]))
           if any(r["stated"] for r in rows) else float("nan")}
    accq = np.array([np.mean([r["correct"] for r in byq[u]]) for u in qs])
    out["acc_ci"] = qboot(accq)
    out["mv_acc"] = float(np.mean([mv_value(byq[u], byq[u][0]["gold"]) for u in qs]))
    out["oracle"] = float(np.mean([any(r["correct"] for r in byq[u]) for u in qs]))
    out["mixed_q"] = float(np.mean([0 < sum(r["correct"] for r in byq[u]) < len(byq[u]) for u in qs]))
    out["answers_differ_q"] = float(np.mean([len({r["pred"] for r in byq[u]}) > 1 for u in qs]))
    out["all_correct_q"] = float(np.mean([all(r["correct"] for r in byq[u]) for u in qs]))
    out["all_wrong_q"] = float(np.mean([not any(r["correct"] for r in byq[u]) for u in qs]))
    if b0:
        assert all(b0[r["uid"]]["gold"] == r["gold"] for r in rows), "B0 gold mismatch"
        out["b0_acc"] = float(np.mean([b0[u]["correct"] for u in qs]))
        same = fix = brk = ww = 0
        for r in rows:
            bp = b0[r["uid"]]["pred"]
            if r["pred"] == bp:
                same += 1
            elif r["correct"]:
                fix += 1
            elif bp == r["gold"]:
                brk += 1
            else:
                ww += 1
        out["vs_b0"] = {"same_pct": 100 * same / n, "fix": fix, "break": brk, "wrong_to_wrong": ww,
                        "fix_minus_break_per_100": 100 * (fix - brk) / n}
        out["acc_minus_b0_ci"] = qboot(accq - np.array([b0[u]["correct"] for u in qs]), seed=1)
    if b_rows is not None:
        bq = defaultdict(list)
        for r in b_rows:
            bq[r["uid"]].append(r["correct"])
        assert set(bq) == set(qs)
        out["acc_minus_b_ci"] = qboot(accq - np.array([np.mean(bq[u]) for u in qs]), seed=2)
    out["per_subset"] = {s: {"n": sum(r["subset"] == s for r in rows),
                             "real": float(np.mean([r["real"] for r in rows if r["subset"] == s])),
                             "median_cot": float(np.median([r["cot_len"] for r in rows if r["subset"] == s])),
                             "cap_hit": float(np.mean([r["stop_reason"] == "cap" for r in rows if r["subset"] == s])),
                             "acc": float(np.mean([r["correct"] for r in rows if r["subset"] == s]))}
                         for s in sorted({r["subset"] for r in rows})}
    return out


# ============================================================================ select mode
def select_rule(M):
    """M: {variant: basic metrics} for the decider model. Returns (choice, flag, table)."""
    acc_b = M["b"]["acc"]
    tab = {}
    for v in RULE["candidates"]:
        if v not in M:
            tab[v] = {"missing": True, "eligible": False}
            continue
        x = M[v]
        crit = {"real_reasoning": x["real_reasoning"] >= RULE["real_reasoning_min"] - EPS,
                "cap_hit": x["cap_hit"] <= RULE["cap_hit_max"] + EPS,
                "loop": x["loop"] <= RULE["loop_max"] + EPS,
                "acc_vs_b": x["acc"] >= acc_b + RULE["acc_min_vs_b_pts"] / 100 - EPS}
        tab[v] = {"real_reasoning": x["real_reasoning"], "cap_hit": x["cap_hit"], "loop": x["loop"], "acc": x["acc"],
                  "acc_minus_b_pts": 100 * (x["acc"] - acc_b), "mixed_q": x["mixed_q"], "criteria": crit,
                  "eligible": all(crit.values())}
    el = [v for v in RULE["candidates"] if tab[v]["eligible"]]
    if not el:
        return "b", "NONE_ELIGIBLE", tab
    el.sort(key=lambda v: (-tab[v]["mixed_q"], -tab[v]["acc"], v))
    return el[0], "OK", tab


def do_select():
    m = RULE["decider_model"]
    runs, _, uids = find_runs([m], with_old=False)
    missing = [v for v in NEW_VARIANTS if (m, v) not in runs]
    assert not missing, f"select: missing Stage-A runs {missing}"
    b0 = b0_info(m)
    rows = {v: load_run(runs[(m, v)])[0] for v in NEW_VARIANTS}
    M = {v: basic(rows[v], b0, rows["b"]) for v in NEW_VARIANTS}
    choice, flag, tab = select_rule(M)
    rec = {"choice": choice, "flag": flag, "decider_model": m, "n_items": len(uids), "items_sha256": Q.sha256_obj(sorted(uids)),
           "rule": RULE, "rule_text": __doc__.split("PRE-SET SELECTION RULE")[1].split("Report (per model")[0].strip(),
           "table": tab, "runs": {v: os.path.relpath(runs[(m, v)], REPO) for v in NEW_VARIANTS},
           "created": time.strftime("%F %T")}
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "choice.json")
    if os.path.exists(fn):
        old = json.load(open(fn))
        if (old["choice"], old["flag"], old["items_sha256"]) != (choice, flag, rec["items_sha256"]):
            sys.exit(f"choice.json exists with a different decision {old['choice']}/{old['flag']}; not overwriting")
        print("choice.json exists with the same decision; kept", flush=True)
    else:
        json.dump(rec, open(fn, "w"), indent=1)
    print(json.dumps({"choice": choice, "flag": flag, "table": tab}, indent=1, default=float))
    print("CHOICE", choice, flag)


# ============================================================================ classifier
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
            mdl = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A[tr], y[tr])
            s.append(roc_auc_score(y[te], mdl.decision_function(A[te])))
        if s and np.mean(s) > best[0]:
            best = (float(np.mean(s)), C)
    return best[1]


def _fold(F, y, g, tr, te, npca, seed):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(set(y[tr])) < 2:
        return te, np.zeros(len(te))
    sc = StandardScaler().fit(F[tr])
    A, B = sc.transform(F[tr]), sc.transform(F[te])
    p = PCA(min(npca, len(tr) - 1), random_state=seed, svd_solver="randomized").fit(A)
    A, B = p.transform(A), p.transform(B)
    s2 = StandardScaler().fit(A)
    A, B = s2.transform(A), s2.transform(B)
    C = _inner_C(A, y[tr], g[tr])
    return te, LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(A, y[tr]).decision_function(B)


def oof(F, y, uids, npca):
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold
    jobs = []
    for s in SEEDS:
        perm = {u: i for i, u in enumerate(np.random.default_rng(s).permutation(np.unique(uids)))}
        g = np.array([perm[u] for u in uids])
        for tr, te in GroupKFold(NF).split(F, y, g):
            assert not set(uids[tr]) & set(uids[te])
            jobs.append((s, g, tr, te))
    res = Parallel(n_jobs=min(40, os.cpu_count() or 4))(delayed(_fold)(F, y, g, tr, te, npca, s) for s, g, tr, te in jobs)
    S = np.zeros((len(SEEDS), len(y)))
    for (s, *_), (te, sc) in zip(jobs, res):
        S[SEEDS.index(s), te] = sc
    from scipy.stats import rankdata
    return np.mean([rankdata(x) / len(x) for x in S], 0), S


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def scorer_metrics(rows, y, uids, s, qs, qidx):
    """Pooled AUC (+CI), within-q AUC (+CI), selection vs random / MV / oracle (+CIs)."""
    r = {"auc": _auc(y, s)}
    rng = np.random.default_rng(3)
    bs = []
    for _ in range(NBOOT):
        ii = np.concatenate([qidx[q] for q in rng.integers(0, len(qs), len(qs))])
        if len(set(y[ii])) == 2:
            bs.append(_auc(y[ii], s[ii]))
    r["auc_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    wq, sel, rnd, mv, orc = [], [], [], [], []
    for q, ii in enumerate(qidx):
        c, sc = y[ii], s[ii]
        pos, neg = sc[c == 1], sc[c == 0]
        wq.append(float(np.mean([(p > n_) + 0.5 * (p == n_) for p in pos for n_ in neg])) if len(pos) and len(neg)
                  else np.nan)
        top = np.flatnonzero(sc == sc.max())
        sel.append(c[top].mean()); rnd.append(c.mean()); orc.append(c.max())
        mv.append(mv_value([rows[i] for i in ii], rows[ii[0]]["gold"]))
    sel, rnd, mv, orc, wq = map(np.array, (sel, rnd, mv, orc, wq))
    r["within_auc"] = qboot(wq, seed=4); r["n_mixed_q"] = int(np.isfinite(wq).sum())
    r["select"] = qboot(sel, seed=5); r["random"] = float(rnd.mean()); r["mv"] = float(mv.mean())
    r["oracle"] = float(orc.mean())
    r["select_minus_random"] = qboot(sel - rnd, seed=6); r["select_minus_mv"] = qboot(sel - mv, seed=7)
    return r


def classifier(rows, X, b0):
    y = np.array([r["correct"] for r in rows], int)
    uids = np.array([r["uid"] for r in rows])
    qs = sorted(set(uids))
    qidx = [np.flatnonzero(uids == u) for u in qs]
    F = X.reshape(len(X), -1)
    Fdm = F.copy()
    for ii in qidx:
        Fdm[ii] -= F[ii].mean(0, keepdims=True)
    scores, seed_sd = {}, {}
    for name, FF, npca in (("pca32_lr", F, 32), ("pca64_lr", F, 64), ("pca64_demeaned_lr", Fdm, 64)):
        s, S = oof(FF, y, uids, npca)
        scores[name] = s; seed_sd[name] = float(np.std([_auc(y, x) for x in S]))
    scores["conf"] = np.array([r["conf"] for r in rows])
    scores["b0_conf"] = np.array([b0[r["uid"]]["conf"] for r in rows])
    scores["mean_tok_lp"] = np.array([r["mean_tok_lp"] for r in rows])
    scores["cot_len"] = np.array([r["cot_len"] for r in rows], float)
    out = {"n": len(y), "n_q": len(qs), "acc": float(y.mean())}
    for k, s in scores.items():
        out[k] = scorer_metrics(rows, y, uids, s, qs, qidx)
        if k in seed_sd:
            out[k]["auc_seed_sd"] = seed_sd[k]
    rng = np.random.default_rng(8)
    for k in ("pca64_lr", "pca32_lr", "pca64_demeaned_lr"):
        d = []
        for _ in range(NBOOT):
            ii = np.concatenate([qidx[q] for q in rng.integers(0, len(qs), len(qs))])
            if len(set(y[ii])) == 2:
                d.append(_auc(y[ii], scores[k][ii]) - _auc(y[ii], scores["conf"][ii]))
        out[k]["d_auc_vs_conf"] = [out[k]["auc"] - out["conf"]["auc"], float(np.percentile(d, 2.5)),
                                   float(np.percentile(d, 97.5))]
    return out


# ============================================================================ report mode
def f(x, p=1, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{100 * x:.{p}f}" if pct else f"{x:.{p}f}"


def fci(c, pct=True, p=1):
    return f"{f(c[0], p, pct)} [{f(c[1], p, pct)}, {f(c[2], p, pct)}]"


def do_report():
    t0 = time.time()
    runs, ref, uids = find_runs(MODELS)
    assert runs, "no step-1b runs found"
    choice = json.load(open(os.path.join(OUT, "choice.json"))) if os.path.exists(os.path.join(OUT, "choice.json")) else None
    R = {"choice": choice, "items": len(uids), "items_sha256": Q.sha256_obj(sorted(uids)), "runs": {}, "classifier": {},
         "examples": {}, "notes": []}
    for m in MODELS:
        keys = [(m, v) for v in NEW_VARIANTS if (m, v) in runs] + [k for k in ref if k[0] == m]
        if not keys:
            continue
        b0 = b0_info(m)
        b_rows = load_run(runs[(m, "b")])[0] if (m, "b") in runs else None
        for key in keys:
            d = runs.get(key) or ref[key]
            rows, X, meta = load_run(d, keep_uids=uids, need_lat=True)
            assert {r["uid"] for r in rows} == uids, f"{key}: items differ from the re-pilot items"
            name = f"{m}/{key[1]}"
            bm = basic(rows, b0, b_rows if key in runs and key[1] != "b" else None)
            bm.update(tag=os.path.basename(d), max_new=meta["max_new"], k_meta=meta["k"],
                      opener=meta.get("opener", ""), min_reason=meta.get("min_reason", 0),
                      reference_only=key not in runs)
            R["runs"][name] = bm
            rng = np.random.default_rng(0)
            pick = rng.choice(len(rows), size=min(3, len(rows)), replace=False)
            R["examples"][name] = [{"cot_len": rows[i]["cot_len"], "stop": rows[i]["stop_reason"],
                                    "correct": rows[i]["correct"], "text": rows[i]["text"][:240]} for i in pick]
            R["classifier"][name] = classifier(rows, X, b0)
            print(f"{name} done {time.time() - t0:.0f}s", flush=True)
            os.makedirs(OUT, exist_ok=True)
            json.dump(R, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    R["wall_s"] = time.time() - t0
    json.dump(R, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write(render(R))
    print(render(R))


def render(R):
    L = ["# Step-1b re-pilot: forced short real reasoning (TRAIN pilot items only)", ""]
    c = R["choice"]
    if c:
        L += [f"**Choice (pre-set rule, decided on {c['decider_model']} Stage A): variant ({c['choice']}), flag "
              f"{c['flag']}.**", "", "Rule: " + " ".join(c["rule_text"].split()), "",
              "| variant | real reasoning % | cap-hit % | loop % | stage-2 acc % | vs b (pts) | mixed q % | eligible |",
              "|---|---|---|---|---|---|---|---|"]
        for v, t in c["table"].items():
            if t.get("missing"):
                L.append(f"| {v} | missing | | | | | | no |"); continue
            L.append(f"| {v} | {f(t['real_reasoning'])} | {f(t['cap_hit'])} | {f(t['loop'])} | {f(t['acc'])} | "
                     f"{t['acc_minus_b_pts']:+.1f} | {f(t['mixed_q'])} | {'yes' if t['eligible'] else 'no'} "
                     f"{'' if t['eligible'] else [k for k, ok in t['criteria'].items() if not ok]} |")
        L.append("")
    L += [f"{R['items']} items; new runs k=4, max_new 768 (unless the run tag says otherwise); `*_old` = step-1 runs (k=2, max_new 1024) "
          "on the same items, for reference (their cap-hit is at 1024).", "",
          "## Reasoning and accuracy", "",
          "| model/variant | n | real % | answer-only % | early commit % | CoT median [p10, p90] | cap % | loop % | "
          "stated % | stage-2 acc % [CI] | B0 % | acc - B0 pts [CI] | acc - b pts [CI] | MV % | oracle % | mixed q % | "
          "answers differ q % | fix / break vs B0 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, x in R["runs"].items():
        cl = x["cot_len"]
        dab = fci(x["acc_minus_b_ci"]) if "acc_minus_b_ci" in x else "-"
        L.append(f"| {k} | {x['n_samples']} | {f(x['real_reasoning'])} | {x['text_class_pct']['answer_only']:.1f} | "
                 f"{f(x['early_commit'])} | {cl['median']:.0f} [{cl['p10']:.0f}, {cl['p90']:.0f}] | {f(x['cap_hit'])} | "
                 f"{f(x['loop'])} | {f(x['stated'])} | {fci(x['acc_ci'])} | {f(x['b0_acc'])} | "
                 f"{fci(x['acc_minus_b0_ci'])} | {dab} | {f(x['mv_acc'])} | {f(x['oracle'])} | {f(x['mixed_q'])} | "
                 f"{f(x['answers_differ_q'])} | {x['vs_b0']['fix']} / {x['vs_b0']['break']} |")
    L += ["", "## Classifier: correct vs incorrect sample (grouped-by-uid 5-fold CV x 5 seeds; 95% question-bootstrap CIs)", ""]
    for k, C in R["classifier"].items():
        L += [f"### {k} (n={C['n']}, {C['n_q']} q, acc {f(C['acc'])}%)", "",
              "| scorer | pooled AUC [CI] | within-q AUC [CI] (n mixed q) | select % [CI] | random % | MV % | oracle % | "
              "select - random pts [CI] | select - MV pts [CI] |", "|---|---|---|---|---|---|---|---|---|"]
        for s, m in C.items():
            if not isinstance(m, dict):
                continue
            L.append(f"| {s} | {f(m['auc'], 3, False)} [{f(m['auc_ci'][0], 3, False)}, {f(m['auc_ci'][1], 3, False)}] | "
                     f"{fci(m['within_auc'], False, 3)} ({m['n_mixed_q']}) | {fci(m['select'])} | {f(m['random'])} | "
                     f"{f(m['mv'])} | {f(m['oracle'])} | {fci(m['select_minus_random'])} | {fci(m['select_minus_mv'])} |")
        for s in ("pca32_lr", "pca64_lr", "pca64_demeaned_lr"):
            L.append(f"- dAUC({s} - conf) = {fci(C[s]['d_auc_vs_conf'], False, 3)}; seed sd {C[s]['auc_seed_sd']:.3f}")
        L.append("")
    L += ["## Examples (first 240 chars, 3 random samples per run)", ""]
    for k, ex in R["examples"].items():
        L.append(f"**{k}**")
        for e in ex:
            L.append(f"- [{e['cot_len']} tok, {e['stop']}, {'correct' if e['correct'] else 'wrong'}] "
                     f"`{' '.join(e['text'].split())[:240]}`")
        L.append("")
    L += ["Definitions: real = cot_len > 16 and not answer-only (<= 3 words before 'answer is'); early commit = <= 3 "
          "words before 'the correct/right/best option/choice/answer/solution is'; stage-2 acc = forced letter "
          "readout after the CoT; MV ties = expectation over tied letters; within-q AUC averaged over questions "
          "with mixed correctness (b0_conf is constant within a question, so its within-q AUC is 0.5 by construction)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "select":
        do_select()
    elif mode == "report":
        do_report()
    elif mode == "md":
        print(render(json.load(open(os.path.join(OUT, "report.json")))))
    else:
        sys.exit("usage: repilot_analysis.py select|report")
