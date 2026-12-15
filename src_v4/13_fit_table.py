# ============================================================================
# Cell 13 — WHICH CODEMMLU TASKS FIT THE APPROACH? (v4)
# Primary score: `pred` = Kojima stage-2 letter (every question gets exactly one letter).
# Each transform is scored with ITS PAPER'S decision rule ("acc_tf"):
#   k=1 transforms (re2, rar_*, stepback)      -> the single transformed answer
#   option_rotate                               -> Cyclic Permutation: argmax of mean first-position
#                                                  probs over all n orders (PriDe's baseline);
#                                                  vote@n (P&H majority vote) also shown
#   gkp                                         -> argmax_a max_m p(a | q_m), m = 0 (no knowledge) .. M
#   ctrl_formatspread, echo_zs, ablation        -> majority vote over the k variants (+ original
#                                                  for rotation only), ties -> original
# Columns:
#   applied  share of questions the transform could be applied to
#   base     original accuracy on those questions;  acc_tf  the transform's own rule;  d = acc_tf - base
#   mean@k   average accuracy of the k single variants;  pass@k  any variant correct (upper bound)
#   +flip/-flip  questions that went wrong->right / right->wrong under acc_tf;  p_sign  sign test
#   vs_ctrl  d minus the FormatSpread control's d on the same subset (negative = within noise)
# ============================================================================
from scipy.stats import binomtest

def _applied(ss):  return [s for s in ss if s["applied"]]
def _nodup(ss):    return [s for s in ss if s["applied"] and not s.get("duplicate")]
def _ok(field):    return (lambda s, gold: s.get(field) is not None and str(s.get(field)) == gold)

def _cyclic(r, ss):
    """PriDe 'Cyclic Permutation': mean first-position prob of each ORIGINAL option over all orders."""
    tot = Counter(); n = 0
    for s in [r["original"]] + ss:
        for lab, p in (s.get("probs_first") or {}).items(): tot[lab] += p
        n += 1
    return ({k: v / n for k, v in tot.items()}, max(tot, key=tot.get)) if tot else ({}, r["original"]["pred"])

def _gkp_pred(r, ss):
    best = {}
    for s in [r["original"]] + ss:                                    # m = 0 is the no-knowledge pass
        for lab, p in (s.get("probs_first") or {}).items(): best[lab] = max(best.get(lab, 0.0), p)
    return max(best, key=best.get) if best else r["original"]["pred"]

def fit_table(recs, field="pred", pooled=False):
    ok = _ok(field)
    if pooled: recs = [{**r, "subset": "ALL"} for r in recs]
    keys = sorted({k for r in recs for k in r["variants"]})
    subsets = ["ALL"] if pooled else [s for s in SUBSETS if any(r["subset"] == s for r in recs)]
    table = []
    for sub in subsets:
        sub_recs = [r for r in recs if r["subset"] == sub]
        for k in keys:
            rows = [(r, r["variants"][k]["samples"]) for r in sub_recs if k in r["variants"]]
            if not rows: continue
            applied = [(r, _nodup(ss) if k == "option_rotate" else _applied(ss)) for r, ss in rows]
            applied = [(r, ss) for r, ss in applied if ss]
            e = {"subset": sub, "transform": k, "n": len(rows), "applied": len(applied) / len(rows)}
            if applied:
                oc = np.array([ok(r["original"], r["gold"]) for r, _ in applied], dtype=float)
                mean_k = np.array([np.mean([ok(s, r["gold"]) for s in ss]) for r, ss in applied])
                pass_k = np.array([any(ok(s, r["gold"]) for s in ss) for r, ss in applied], dtype=float)
                kk = max(len(ss) for _, ss in applied)
                if k == "option_rotate":
                    def _rule(r, ss):
                        return _cyclic(r, ss)[1] if field == "pred" else \
                               _vote([s.get(field) for s in [r["original"]] + ss], r["original"].get(field))
                    vote = np.array([_vote([s.get(field) for s in [r["original"]] + ss], r["original"].get(field),
                                           tiebreak=_cyclic(r, ss)[0]) == r["gold"] for r, ss in applied], dtype=float)
                    rule = "cyclic_perm" if field == "pred" else "vote"
                elif k == "gkp":
                    _rule = (lambda r, ss: _gkp_pred(r, ss)) if field == "pred" else \
                            (lambda r, ss: _vote([s.get(field) for s in ss if not s.get("light")], r["original"].get(field)))
                    vote = np.array([_vote([s.get(field) for s in ss], r["original"].get(field)) == r["gold"]
                                     for r, ss in applied], dtype=float)
                    rule = "max_m" if field == "pred" else "vote(full)"
                elif k == "echo_zs":                 # report 2: per cue + mean over cues, no vote
                    _rule = None; vote = None; rule = "mean_cues"
                elif kk == 1:
                    _rule = lambda r, ss: ss[0].get(field); vote = None; rule = "single"
                else:
                    _rule = lambda r, ss: _vote([s.get(field) for s in ss], r["original"].get(field))
                    vote = None; rule = "vote"
                if _rule is None:                      # echo: accuracy = mean over cues; flips per cue in table 6b
                    tf_c = mean_k; up = down = np.nan
                else:
                    tf_c = np.array([str(_rule(r, ss)) == r["gold"] for r, ss in applied], dtype=float)
                    up, down = int(((tf_c == 1) & (oc == 0)).sum()), int(((tf_c == 0) & (oc == 1)).sum())
                e.update({"k": kk, "rule": rule, "base": oc.mean(), "acc_tf": tf_c.mean(), "d": tf_c.mean() - oc.mean(),
                          "mean@k": mean_k.mean(), "pass@k": pass_k.mean(),
                          "vote@k": vote.mean() if vote is not None else np.nan,
                          "+flip": up, "-flip": down,
                          "p_sign": np.nan if up != up else (binomtest(up, up + down).pvalue if up + down else 1.0),
                          "leak_rate": np.mean([any(s.get("leak_flag") for s in ss) for _, ss in applied])})
            table.append(e)
    df = pd.DataFrame(table)
    ctrl = df[df["transform"] == "ctrl_formatspread"].set_index("subset")["d"] if "d" in df else pd.Series(dtype=float)
    df["vs_ctrl"] = df.apply(lambda r: r.get("d", np.nan) - ctrl.get(r["subset"], 0.0), axis=1)
    return df

recs = torch.load(PT_PATH, weights_only=False)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 30)
def _show(df):
    try: display(df)
    except NameError: print(df.to_string())

# ---- 1. answer-extraction health check (report 5 §3.4): read this BEFORE the fit table ----
_h = []
for r in recs:
    o = r["original"]
    _h.append({"subset": r["subset"], "variant": "original", "unanswered_codemmlu": o.get("pred_codemmlu") is None,
               "agree": o.get("pred_codemmlu") == o["pred"], "letter_mass": o.get("letter_mass"),
               "first_letter_mass": o.get("first_letter_mass"), "hit_cap": o.get("hit_cap"), "correct": o["correct"]})
    for k, v in r["variants"].items():
        for s in _nodup(v["samples"]):
            if s.get("light"): continue
            _h.append({"subset": r["subset"], "variant": k, "unanswered_codemmlu": s.get("pred_codemmlu") is None,
                       "agree": s.get("pred_codemmlu") == s["pred"], "letter_mass": s.get("letter_mass"),
                       "first_letter_mass": s.get("first_letter_mass"), "hit_cap": s.get("hit_cap"), "correct": s["correct"]})
HEALTH = pd.DataFrame(_h)
_trunc = Counter(r["subset"] for r in recs if r.get("q_len", 0) > COMPACT_CFG["max_prompt_chars"])
if _trunc: print(f"NOTE: questions cut to max_prompt_chars={COMPACT_CFG['max_prompt_chars']} (deviation D6): {dict(_trunc)}")
print("1. Answer-extraction health (per subset x variant). unanswered = CodeMMLU's own parser found no letter;")
print("   agree = CodeMMLU parser == our stage-2 letter; letter_mass = probability on A-D after the trigger.")
_show(HEALTH.groupby(["subset", "variant"])[["unanswered_codemmlu", "agree", "letter_mass", "first_letter_mass", "hit_cap", "correct"]]
      .mean().round(2))
_o = HEALTH[HEALTH["variant"] == "original"]
if _o["letter_mass"].mean() < 0.5:
    print("WARNING: mean letter_mass < 0.5 on the originals: the trigger is not eliciting letters well.")
if _o["agree"].mean() < 0.9:
    print(f"NOTE: stage-2 letter and CodeMMLU's parser agree on only {_o['agree'].mean():.0%} of originals "
          "(often because CodeMMLU's parser finds no letter). The robustness table below shows if it matters.")
if _o["unanswered_codemmlu"].mean() > 0.2:
    print("NOTE: CodeMMLU unanswered rate > 20%. Primary score is unaffected; see report 5, deviation D2b.")

# ---- 2. letter-position bias and RStd (PriDe's selection-bias metric) ----
def rstd(preds, golds):
    rec_ = [np.mean([p == g for p, g in zip(preds, golds) if g == L]) for L in sorted(set(golds))]
    return float(np.std(rec_)) if rec_ else np.nan
print("\n2. Letter-position bias (originals): share predicted vs share correct, and RStd (std of per-letter recall; 0 = no bias)")
for sub in SUBSETS:
    rs = [r for r in recs if r["subset"] == sub]
    if not rs: continue
    P_ = pd.Series([r["original"]["pred"] for r in rs]).value_counts(normalize=True)
    G_ = pd.Series([r["gold"] for r in rs]).value_counts(normalize=True)
    cells = "  ".join(f"{L}: {P_.get(L, 0):.0%}/{G_.get(L, 0):.0%}" for L in "ABCDEFGH" if L in P_ or L in G_)
    print(f"  {sub:22s} RStd {rstd([r['original']['pred'] for r in rs], [r['gold'] for r in rs]):.3f}   pred/gold  {cells}")

# ---- 3. option rotation: fragility, sensitivity gap (P&H), tie rate ----
_rot = []
for r in recs:
    v = r["variants"].get("option_rotate")
    if not v: continue
    ss = _nodup(v["samples"])
    if not ss: continue
    preds = [r["original"]["pred"]] + [s["pred"] for s in ss]
    c = Counter(preds); top = max(c.values())
    _rot.append({"subset": r["subset"], "uid": r["uid"], "flips": len(set(preds)) > 1,
                 "orig_correct": r["original"]["correct"],
                 "some_correct": any(p == r["gold"] for p in preds), "all_correct": all(p == r["gold"] for p in preds),
                 "vote_tie": sum(1 for n in c.values() if n == top) > 1, "full_cycle": len(ss) == r["n_choices"] - 1})
ROT = pd.DataFrame(_rot)
if len(ROT):
    print("\n3. Option rotation (all cyclic orders). fragile = answer changes across orders;")
    print("   sens_gap = correct under SOME order - correct under EVERY order (Pezeshkpour & Hruschka)")
    _show(ROT.groupby("subset").apply(lambda g_: pd.Series({
        "n": len(g_), "fragile": g_["flips"].mean(), "sens_gap": g_["some_correct"].mean() - g_["all_correct"].mean(),
        "acc_if_stable": g_.loc[~g_["flips"], "orig_correct"].mean(),
        "acc_if_fragile": g_.loc[g_["flips"], "orig_correct"].mean(),
        "vote_tie_rate": g_["vote_tie"].mean()})).round(2))

# ---- 4. PriDe (Zheng et al. 2024): estimate a slot prior on alpha of the questions, debias the rest ----
def _softmax(x): x = np.exp(x - x.max()); return x / x.sum()
def pride_eval(recs, alpha=0.05, n_iters=5, seed=SEED, pooled=False):
    rows = []
    full = []
    for r in recs:
        v = r["variants"].get("option_rotate")
        if not v: continue
        ss = sorted(_nodup(v["samples"]), key=lambda s: s["sample"])
        if len(ss) != r["n_choices"] - 1: continue                       # needs every cyclic order
        labs = r["labels"]
        obs = np.array([[s["probs_first_shown"][L] for L in labs] for s in [r["original"]] + ss])   # [orders, slots]
        p0 = np.array([r["original"]["probs_first"][L] for L in labs])
        cyc = labs[int(np.argmax(np.mean([[s["probs_first"][L] for L in labs] for s in [r["original"]] + ss], 0)))]
        full.append({"r": r, "obs": obs, "p0": p0, "cyc": cyc, "labs": labs,
                     "group": ("all" if pooled else r["subset"], r["n_choices"])})
    for grp in sorted({f["group"] for f in full}):
        g = [f for f in full if f["group"] == grp]
        accs, rs_, costs = [], [], []
        for it in range(n_iters):
            rng = np.random.RandomState(seed + it); order = rng.permutation(len(g))
            m = max(1, int(round(len(g) * alpha))); est, rest = [g[i] for i in order[:m]], [g[i] for i in order[m:]]
            prior = np.mean([_softmax(np.log(f["obs"] + 1e-10).mean(0)) for f in est], 0)
            preds = [f["cyc"] for f in est] + [f["labs"][int(np.argmax(np.log(f["p0"] + 1e-10) - np.log(prior + 1e-10)))] for f in rest]
            golds = [f["r"]["gold"] for f in est + rest]
            accs.append(np.mean([p == q for p, q in zip(preds, golds)])); rs_.append(rstd(preds, golds))
            costs.append((m * grp[1] + len(rest)) / len(g))
        golds = [f["r"]["gold"] for f in g]
        base_p = [f["labs"][int(np.argmax(f["p0"]))] for f in g]; cyc_p = [f["cyc"] for f in g]
        rows.append({"subset": grp[0], "n_choices": grp[1], "n": len(g), "alpha": alpha,
                     "first_tok_acc": np.mean([p == q for p, q in zip(base_p, golds)]), "first_tok_RStd": rstd(base_p, golds),
                     "cyclic_acc": np.mean([p == q for p, q in zip(cyc_p, golds)]), "cyclic_RStd": rstd(cyc_p, golds),
                     "pride_acc": np.mean(accs), "pride_acc_min": np.min(accs), "pride_acc_max": np.max(accs),
                     "pride_RStd": np.mean(rs_), "pride_cost": np.mean(costs)})
    return pd.DataFrame(rows)
if len(ROT):
    PRIDE = pd.concat([pride_eval(recs, 0.05), pride_eval(recs, 0.20), pride_eval(recs, 0.05, pooled=True)], ignore_index=True)
    if len(PRIDE):
        print("\n4. PriDe (first-position probabilities, no generation). first_tok = plain argmax in the original order;")
        print("   cyclic = average over all orders (cost n); pride = prior from alpha of questions, 5 random splits (cost ~1).")
        print("   'all' rows pool the subsets, as the paper does per task. alpha=5% of a small subset is noisy.")
        _show(PRIDE.round(3))

# ---- 5. FormatSpread control: accuracy per format and spread (max - min) ----
_fs = [{"subset": r["subset"], "format": s["sample"], "correct": s["correct"]}
       for r in recs if "ctrl_formatspread" in r["variants"] for s in _applied(r["variants"]["ctrl_formatspread"]["samples"])]
if _fs:
    FS = pd.DataFrame(_fs).pivot_table(index="subset", columns="format", values="correct", aggfunc="mean")
    FS.columns = [f"fmt{c}" for c in FS.columns]
    FS["original"] = pd.Series({s: np.mean([r["original"]["correct"] for r in recs if r["subset"] == s]) for s in FS.index})
    FS["spread"] = FS.max(1) - FS.min(1)
    print("\n5. FormatSpread control: accuracy per prompt format (same content). spread = max - min.")
    print("   A transform gain smaller than this spread is not distinguishable from formatting noise.")
    _show(FS.round(2))

# ---- 6. the fit table (primary: stage-2 letter) ----
FIT = fit_table(recs, "pred")
show = ["subset", "transform", "rule", "k", "n", "applied", "base", "acc_tf", "d", "vs_ctrl", "+flip", "-flip", "p_sign",
        "mean@k", "vote@k", "pass@k", "leak_rate"]
print("\n6. Fit table (primary score: stage-2 letter)")
_show(FIT[[c for c in show if c in FIT]].round(3))

real = FIT[(FIT["transform"] != "ctrl_formatspread") & (FIT["applied"] >= 0.5)].dropna(subset=["vs_ctrl"])
if len(real):
    best = real.sort_values("vs_ctrl", ascending=False).groupby("subset").head(1).sort_values("vs_ctrl", ascending=False)
    print("\nBest transform per subset (applied to >=50% of questions), ranked by gain over the FormatSpread control:")
    for _, r in best.iterrows():
        if r["+flip"] != r["+flip"]:
            verdict = "see table 6b (per cue)" if r["vs_ctrl"] > 0 else "no gain"
        else:
            verdict = "FITS" if (r["vs_ctrl"] > 0 and r["+flip"] > r["-flip"] and r["p_sign"] < 0.05) else \
                      ("hint" if r["vs_ctrl"] > 0 and r["+flip"] > r["-flip"] else "no gain")
        print(f"  {r['subset']:22s} {r['transform']:24s} base {r['base']:.0%} -> {r['acc_tf']:.0%} ({r['rule']}) "
              f"vs ctrl {r['vs_ctrl']:+.0%}, flips +{r['+flip']:.0f}/-{r['-flip']:.0f}, p={r['p_sign']:.3f}  {verdict}")

# ---- 6b. EchoPrompt per cue (report 2: the paper reports each cue separately) ----
_ec = []
for r in recs:
    v = r["variants"].get("echo_zs")
    if not v: continue
    for s in _applied(v["samples"]):
        _ec.append({"subset": r["subset"], "cue": ECHO_CUES[s["sample"]], "correct": s["correct"],
                    "up": (not r["original"]["correct"]) and s["correct"], "down": r["original"]["correct"] and not s["correct"],
                    "base": r["original"]["correct"]})
if _ec:
    EC = pd.DataFrame(_ec).groupby(["subset", "cue"]).agg(n=("correct", "size"), base=("base", "mean"), acc=("correct", "mean"),
                                                         up=("up", "sum"), down=("down", "sum"))
    EC["d"] = EC["acc"] - EC["base"]
    EC["p_sign"] = [binomtest(int(u), int(u + d_)).pvalue if u + d_ else 1.0 for u, d_ in zip(EC["up"], EC["down"])]
    print("\n6b. EchoPrompt, one row per cue wording")
    _show(EC.round(3))

# ---- 6c. Step-Back sensitivity: first-attempt principles only (report 4, S7) ----
_sb = [(r, s) for r in recs if "llm_stepback" in r["variants"] for s in _applied(r["variants"]["llm_stepback"]["samples"])]
if _sb:
    a1 = [(r, s) for r, s in _sb if s.get("attempts_used") == 1]
    print(f"\n6c. Step-Back: {len(_sb)} applied, {len(a1)} on the first (greedy) attempt. "
          f"acc all {np.mean([s['correct'] for _, s in _sb]):.0%} vs first-attempt only "
          f"{np.mean([s['correct'] for _, s in a1]) if a1 else float('nan'):.0%} "
          f"(base on the same questions {np.mean([r['original']['correct'] for r, _ in a1]) if a1 else float('nan'):.0%})")

# ---- PILOT SCREEN: pooled over subsets, decides what goes to the confirm stage ----
POOL = fit_table(recs, "pred", pooled=True)
_fs_spread = float(FS["spread"].max()) if "FS" in dir() and len(FS) else 0.0
print("\nPILOT SCREEN (all subsets pooled). This is screening, not proof: it only decides where to spend")
print(f"more compute. Rule: gain over control > 0, wrong->right flips at least twice right->wrong, and at")
print(f"least 3 net flips. Largest FormatSpread spread in any subset = {_fs_spread:.0%} (gains below it are noise).")
for _, r in POOL[POOL["transform"] != "ctrl_formatspread"].sort_values("vs_ctrl", ascending=False).iterrows():
    if r.get("acc_tf") != r.get("acc_tf"): continue
    if r["+flip"] == r["+flip"]:
        keep = r["vs_ctrl"] > 0 and r["+flip"] >= 2 * max(r["-flip"], 1) and r["+flip"] - r["-flip"] >= 3
        fl = f"flips +{int(r['+flip'])}/-{int(r['-flip'])}, p={r['p_sign']:.3f}"
    else:
        keep = r["vs_ctrl"] > 0; fl = "flips: see 6b"
    print(f"  {'KEEP' if keep else 'drop'}  {r['transform']:24s} applied {r['applied']:.0%}  base {r['base']:.0%} -> "
          f"{r['acc_tf']:.0%} ({r['rule']}), vs ctrl {r['vs_ctrl']:+.0%}, {fl}")
print("Then look at the per-subset rows in table 6 for the KEEP transforms to choose CONFIRM_SUBSETS.")

# ---- 7. robustness: same table scored with CodeMMLU's own parser (unanswered = wrong) ----
FIT_CM = fit_table(recs, "pred_codemmlu")
print("\n7. Robustness: fit table re-scored with CodeMMLU's parse_answer (unanswered counts as wrong)")
_show(FIT_CM[[c for c in ["subset", "transform", "rule", "applied", "base", "acc_tf", "d", "vs_ctrl", "+flip", "-flip", "p_sign"] if c in FIT_CM]].round(3))

# ---- 8. why transforms were not applied ----
GUARDS = pd.DataFrame([{"subset": r["subset"], "transform": k, "guard": s.get("guard") or "ok"}
                       for r in recs for k, v in r["variants"].items() for s in v["samples"]])
print("\n8. Guard outcomes per subset x transform (counts over all samples). letter_reference = an option")
print("   mentions another option's letter, so rotation would change its meaning; identity = n < 2.")
print(GUARDS.pivot_table(index=["subset", "transform"], columns="guard", aggfunc="size", fill_value=0).to_string())
