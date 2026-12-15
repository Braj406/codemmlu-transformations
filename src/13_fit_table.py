# ============================================================================
# Cell 13 — WHICH CODEMMLU TASKS FIT THE APPROACH?
# Per subset x transform:
#   applied   share of questions the transform could actually be applied to
#             (all-code questions are skipped by rewrites -> low "applied")
#   base      original (untransformed) accuracy on those questions
#   mean@k    average accuracy over the k transformed variants
#   vote@k    majority vote over the k variants (ties -> original prediction)
#   pass@k    any variant correct (optimistic upper bound)
#   +flip/-flip  questions that flipped wrong->right / right->wrong under vote@k
#   p_sign    two-sided sign test on the flips (small n: read as a hint, not proof)
#   vs_ctrl   vote@k gain minus the jitter control's vote@k gain on the same subset
# ============================================================================
from scipy.stats import binomtest

def _rows_for(recs, vkey, subset=None):
    out = []
    for r in recs:
        if subset and r["subset"] != subset: continue
        v = r["variants"].get(vkey)
        if not v: continue
        ss = [s for s in v["samples"] if s["applied"]]
        out.append((r, ss))
    return out

def fit_table(recs):
    keys = sorted({k for r in recs for k in r["variants"]})
    subsets = [s for s in SUBSETS if any(r["subset"] == s for r in recs)]
    table = []
    for sub in subsets:
        sub_recs = [r for r in recs if r["subset"] == sub]
        base_all = np.mean([r["original"]["correct"] for r in sub_recs])
        for k in keys:
            rows = _rows_for(recs, k, sub)
            if not rows: continue
            applied = [(r, ss) for r, ss in rows if ss]
            entry = {"subset": sub, "transform": k, "n": len(rows), "applied": len(applied) / len(rows),
                     "base_all": base_all}
            if applied:
                oc = np.array([r["original"]["correct"] for r, _ in applied], dtype=float)
                mean_k = np.array([np.mean([s["correct"] for s in ss]) for _, ss in applied])
                # For option_rotate the original IS the identity rotation, so it votes too. Otherwise a
                # model that always picks the first slot would "win" by alphabetical tie-breaking.
                vs = (lambda r, ss: [r["original"]] + ss) if k == "option_rotate" else (lambda r, ss: ss)
                vote_c = np.array([_vote([s["pred"] for s in vs(r, ss)], r["original"]["pred"]) == r["gold"]
                                   for r, ss in applied], dtype=float)
                pass_k = np.array([any(s["correct"] for s in ss) or False for _, ss in applied], dtype=float)
                def _wvote(r, ss):          # confidence-weighted vote over variants (letter probs summed)
                    tot = Counter()
                    for s_ in ss:
                        for lab, p_ in (s_.get("probs") or {}).items(): tot[lab] += p_
                    return max(tot, key=tot.get) if tot else r["original"]["pred"]
                def _maxconf(r, ss):        # most confident variant wins (generated-knowledge rule)
                    best = max(ss, key=lambda s_: s_.get("conf") if s_.get("conf") == s_.get("conf") and s_.get("conf") is not None else -1)
                    return best["pred"]
                wvote_c = np.array([_wvote(r, vs(r, ss)) == r["gold"] for r, ss in applied], dtype=float)
                maxc_c = np.array([_maxconf(r, vs(r, ss)) == r["gold"] for r, ss in applied], dtype=float)
                up, down = int(((vote_c == 1) & (oc == 0)).sum()), int(((vote_c == 0) & (oc == 1)).sum())
                entry.update({"base": oc.mean(), "mean@k": mean_k.mean(), "vote@k": vote_c.mean(),
                              "wvote@k": wvote_c.mean(), "maxconf@k": maxc_c.mean(),
                              "pass@k": pass_k.mean(), "d_vote": vote_c.mean() - oc.mean(),
                              "d_pass": pass_k.mean() - oc.mean(), "+flip": int(up), "-flip": int(down),
                              "p_sign": binomtest(up, up + down).pvalue if up + down else 1.0})
            table.append(entry)
    df = pd.DataFrame(table)
    ctrl = df[df["transform"] == "ctrl_format_jitter"].set_index("subset")["d_vote"] if "d_vote" in df else pd.Series(dtype=float)
    df["vs_ctrl"] = df.apply(lambda r: r.get("d_vote", np.nan) - ctrl.get(r["subset"], 0.0), axis=1)
    return df

recs = torch.load(PT_PATH, weights_only=False)

# ---- answer-extraction health check: read this BEFORE the fit table ----------
_h = []
for r in recs:
    o = r["original"]
    _h.append({"subset": r["subset"], "forced": o.get("pred_mode") == "forced",
               "hit_cap": o["gen_len"] >= COMPACT_CFG["max_new_tokens"], "correct": o["correct"]})
_h = pd.DataFrame(_h)
print("Answer extraction (original questions): share needing the forced-choice fallback, share hitting max_new_tokens")
print(_h.groupby("subset")[["forced", "hit_cap", "correct"]].mean().round(2).to_string())
if _h["forced"].mean() > 0.2:
    print("WARNING: >20% of answers were not stated in the output. Look at a few 'orig_generated' rows in the CSV.")

# ---- letter-position bias: how often each letter is PREDICTED vs how often it is CORRECT ----
_pb = pd.DataFrame([{"subset": r["subset"], "pred": r["original"]["pred"], "gold": r["gold"]} for r in recs])
print("\nLetter-position bias (original questions): share predicted vs share correct, per letter")
for sub, g_ in _pb.groupby("subset"):
    pred_share = g_["pred"].value_counts(normalize=True); gold_share = g_["gold"].value_counts(normalize=True)
    cells = "  ".join(f"{L}: {pred_share.get(L, 0):.0%} pred / {gold_share.get(L, 0):.0%} gold" for L in "ABCD")
    print(f"  {sub:22s} {cells}")

# ---- rotation fragility: does the (mapped-back) answer change when the options are rotated? ----
_rot = []
for r in recs:
    v = r["variants"].get("option_rotate")
    if not v: continue
    ss = [s for s in v["samples"] if s["applied"]]
    if not ss: continue
    preds = [r["original"]["pred"]] + [s["pred"] for s in ss]
    _rot.append({"subset": r["subset"], "uid": r["uid"], "flips": len(set(preds)) > 1,
                 "orig_correct": r["original"]["correct"],
                 "all_correct": all(p == r["gold"] for p in preds)})
ROT = pd.DataFrame(_rot)
if len(ROT):
    print("\nOption-rotation fragility: share of questions whose answer changes under rotation,")
    print("and accuracy on stable vs fragile questions (stable = same answer in every order)")
    print(ROT.groupby("subset").apply(lambda g_: pd.Series({
        "fragile": g_["flips"].mean(),
        "acc_if_stable": g_.loc[~g_["flips"], "orig_correct"].mean(),
        "acc_if_fragile": g_.loc[g_["flips"], "orig_correct"].mean()})).round(2).to_string())

FIT = fit_table(recs)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
show = ["subset", "transform", "n", "applied", "base", "mean@k", "vote@k", "wvote@k", "maxconf@k", "pass@k", "d_vote", "vs_ctrl", "+flip", "-flip", "p_sign"]
try: display(FIT[[c for c in show if c in FIT]].round(3))
except NameError: print(FIT[[c for c in show if c in FIT]].round(3).to_string())

# One line per subset: best non-control transform by vote@k gain over the control.
real = FIT[(FIT["transform"] != "ctrl_format_jitter") & (FIT["applied"] >= 0.5)].dropna(subset=["vs_ctrl"])
if len(real):
    best = real.sort_values("vs_ctrl", ascending=False).groupby("subset").head(1)
    best = best.sort_values("vs_ctrl", ascending=False)
    print("\nBest transform per subset (applied to >=50% of questions), ranked by vote@k gain over control:")
    for _, r in best.iterrows():
        verdict = "FITS" if (r["vs_ctrl"] > 0 and r["+flip"] > r["-flip"]) else "no gain"
        print(f"  {r['subset']:22s} {r['transform']:24s} base {r['base']:.0%} -> vote {r['vote@k']:.0%} "
              f"(vs ctrl {r['vs_ctrl']:+.0%}, flips +{int(r['+flip'])}/-{int(r['-flip'])}, p={r['p_sign']:.2f})  {verdict}")
not_applicable = FIT[(FIT["transform"] != "ctrl_format_jitter") & (FIT["applied"] < 0.5)]
if len(not_applicable):
    print("\nTransforms applied to <50% of questions in a subset (see the guard breakdown below for why):")
    print(not_applicable.groupby("subset")["transform"].apply(lambda s: ", ".join(s)).to_string())

# Why transforms were not applied: no_prose = question is all code; others = rewrite failed a guard.
GUARDS = pd.DataFrame([{"subset": r["subset"], "transform": k, "guard": s.get("guard") or "ok"}
                       for r in recs for k, v in r["variants"].items() for s in v["samples"]])
print("\nGuard outcomes per subset x transform (counts over all k samples):")
print(GUARDS.pivot_table(index=["subset", "transform"], columns="guard", aggfunc="size", fill_value=0).to_string())
