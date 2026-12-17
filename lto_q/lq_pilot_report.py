"""Cap and prompt pilot report (plan section 3b, section 7 step 3). CPU only; TRAIN (POOL) items only.

  CUDA_VISIBLE_DEVICES="" python lto_q/lq_pilot_report.py [--gen results/lto_q/gen] [--out results/lto_q/pilot]

Reads results/lto_q/gen/<model>/pilot_<variant>_m<M>_k<k>[_nps<N>]/shard_*.{jsonl,json} (one generation at
max_new M = 1024 per model x variant) and, for each cap c in 384/512/768/1024, evaluates every sample as if it had been
generated with max_new = c: a sample is finished at c iff stop_reason != cap and n_steps <= c, otherwise it is
capped at c and its answer is the forced-letter readout on its first c CoT tokens (recorded by lq_generate).
Per model x variant x cap, overall and per subset: cap-hit rate, loop rate, stated-answer rate, CoT stage-2
accuracy (mean over samples), majority vote over the k samples (ties: summed stage-2 confidence), accuracy on
finished vs forced (capped) samples and on stated-answer samples, stated-vs-forced agreement, and B0 direct accuracy
on the same items (results/boost/<model>/base/direct_trainx.pt, TRAIN gold).

Pre-registered rules applied (section 3b; interpretation recorded in reports/14 "Implementation deviations"):
  variant  decided on qwen15 (plan step 3) at the reference cap 512: use (b) iff cap-hit(b) < cap-hit(a) and
           stage-2 acc(b) >= acc(a) - 2 points; otherwise (a). Other models are shown as sensitivity.
  max_new  for the chosen variant, the smallest c in {384, 512, 768, 1024} with overall cap-hit <= 5% and cap-hit
           <= 15% on every subset, required on every piloted model (one cap for all models); if even 1024 misses
           a subset, 1024 and the subset is reported as truncation-heavy.
  rates    s/sample at repetition_penalty 1.0 (generation + readout/latent forward; prefix readouts excluded),
           measured at 1024 and projected to the chosen cap; budget of configuration R recomputed.
"""
import argparse, glob, json, os, re, sys
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q  # noqa: E402

PLAN_RATE = {"qwen05": 1.52, "qwen15": 3.39, "qwen3": 5.52}       # plan section 6 (snapshot rp, max_new 512)
R_SAMPLES = {"lrm_train 1500 x 4": 6000, "dev 953 x 6": 5718, "testsub 1500 x 6": 9000}
R_EXTRA = {"qwen05": 0.5 + 0.4, "qwen15": 1.5 + 0.8, "qwen3": 3.5 + 1.4}  # LRM training + cheap baselines (plan 6)
MODELS = ["qwen05", "qwen15", "qwen3"]
SHORT = 16                                  # CoT of <= 16 tokens = answered without reasoning
XLIT = re.compile(r"answer is \(X\)")
EPS = 1e-9                                  # float tolerance for the <= / 2-point thresholds


def load_run(d):
    rows, info = [], []
    for f in sorted(glob.glob(os.path.join(d, "shard_*.jsonl"))):
        rows += [json.loads(x) for x in open(f)]
        info.append(json.load(open(f[:-len(".jsonl")] + ".json")))
    meta = json.load(open(os.path.join(d, "meta.json")))
    return rows, info, meta


def at_cap(r, c, max_new):
    fin = r["stop_reason"] != "cap" and r["n_steps"] <= c
    if c >= max_new or fin or str(c) not in r.get("prefix", {}) or "pred" not in r["prefix"][str(c)]:
        pred, conf = r["pred"], r["conf"]                 # full readout (also when the CoT is <= c tokens long)
    else:
        e = r["prefix"][str(c)]; pred, conf = e["pred"], e["conf"]
    # review fix: a finished sample has a stated answer if the stop rule fired OR the text ends with one before EOS
    # ('... the answer is A<|im_end|>': no terminator, so the stop rule cannot fire; lq_generate parses it post hoc)
    st = fin and r["stated"] is not None
    return {"fin": fin, "hit": not fin, "loop": fin and r["stop_reason"] == "loop",
            "stated": st, "pred": pred, "conf": conf,
            "correct": pred == r["gold"], "stated_letter": r["stated"] if st else None}


def mean(x):
    x = list(x)
    return float(np.mean(x)) if x else float("nan")


def metrics(rows, c, max_new, b0):
    S = [(r, at_cap(r, c, max_new)) for r in rows]
    by_item = defaultdict(list)
    for r, s in S:
        by_item[r["uid"]].append((r, s))
    mv = []
    for u, L in by_item.items():
        votes = defaultdict(lambda: [0, 0.0])
        for r, s in L:
            votes[s["pred"]][0] += 1; votes[s["pred"]][1] += s["conf"]
        win = max(votes, key=lambda x: (votes[x][0], votes[x][1]))
        mv.append(win == L[0][0]["gold"])
    st = [(r, s) for r, s in S if s["stated"]]
    return {"n_samples": len(S), "n_items": len(by_item),
            "cap_hit": mean(s["hit"] for _, s in S), "loop": mean(s["loop"] for _, s in S),
            "stated": mean(s["stated"] for _, s in S), "acc": mean(s["correct"] for _, s in S), "mv_acc": mean(mv),
            "acc_finished": mean(s["correct"] for _, s in S if s["fin"]),
            "acc_forced": mean(s["correct"] for _, s in S if s["hit"]),
            "acc_unstated": mean(s["correct"] for _, s in S if not s["stated"]),     # forced answer, no stated one
            # review additions (smoke): no-reasoning samples that copy the demo's bare answer, and samples that copy
            # the variant-(b) placeholder 'The answer is (X)' literally (seen with qwen05)
            "short_cot": mean(min(r["cot_len"], c) <= SHORT for r, _ in S),
            "x_literal": mean("X" not in r["labels"] and bool(XLIT.search(r["text"][:4 * c])) for r, _ in S),
            "acc_stage2_on_stated": mean(s["correct"] for _, s in st),
            "acc_stated_letter": mean(s["stated_letter"] == r["gold"] for r, s in st),
            "agree_stated_forced": mean(s["stated_letter"] == s["pred"] for r, s in st),
            "b0_acc": mean(b0[u] for u in by_item) if b0 else float("nan")}


def b0_correct(model, uids):
    import torch
    D = torch.load(os.path.join(Q.RES_BOOST, model, "base", "direct_trainx.pt"), weights_only=False)
    pos = {u: i for i, u in enumerate(D["uids"])}
    out = {}
    for u in uids:
        i = pos[u]
        assert D["gold"][i] >= 0
        out[u] = bool(D["letter_logp"][i].argmax() == D["gold"][i])
    del D
    return out


def rates(info, rows, c):
    """s/sample measured at the generation cap and projected to cap c (per batch: time x min(steps, c) / steps;
    the readout forward scaled by its token count). Conservative: later decode steps are the more expensive ones."""
    n = sum(i["n_samples"] for i in info)
    gen = sum(i["gen_s"] for i in info); score = sum(i["score_s"] for i in info)
    gen_c = sum(b["gen_s"] * min(b["steps"], c) / max(b["steps"], 1) for i in info for b in i["batches"])
    tok_full = sum(r["prompt_len"] + r["cot_len"] for r in rows)
    tok_c = sum(r["prompt_len"] + min(r["cot_len"], c) for r in rows)
    return {"measured_s_per_sample": (gen + score) / n, "gen_s_per_sample": gen / n, "score_s_per_sample": score / n,
            "prefix_s_per_sample": sum(i["prefix_s"] for i in info) / n,
            "projected_s_per_sample": (gen_c + score * tok_c / tok_full) / n}


def fmt(x, pct=True):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{100 * x:.1f}" if pct else f"{x:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default=os.path.join(Q.RES, "gen"))
    ap.add_argument("--out", default=os.path.join(Q.RES, "pilot"))
    ap.add_argument("--ref_cap", type=int, default=512)
    ap.add_argument("--decider", default="qwen15")
    a = ap.parse_args()
    Q.guard_test_gold()
    plan = Q.load_plan(check=True)
    pil = set(plan["pilot"])
    os.makedirs(a.out, exist_ok=True)
    R = {"runs": {}, "rates": {}, "notes": []}
    runs = {}
    for m in MODELS:
        for v in "ab":
            # step-1 runs only (max_new 1024, k=2); the step-1b re-pilot runs (pilot_*_m768_k4_*) live in the same
            # directory and are analysed by results/lto_q/pilot/analysis/repilot_analysis.py
            ds = sorted(glob.glob(os.path.join(a.gen, m, f"pilot_{v}_m1024_k2*")))
            ds = [d for d in ds if glob.glob(os.path.join(d, "shard_*.jsonl"))]
            if not ds:
                continue
            if len(ds) > 1:
                R["notes"].append(f"{m}/{v}: several pilot runs {ds}; using {ds[-1]}")
            rows, info, meta = load_run(ds[-1])
            assert all(r["uid"] in pil and r["gold"] for r in rows), "pilot rows must be PILOT (TRAIN) items with gold"
            runs[(m, v)] = (rows, info, meta, os.path.basename(ds[-1]))
    if not runs:
        sys.exit("no pilot runs found under " + a.gen)
    b0 = {m: b0_correct(m, sorted({r["uid"] for (mm, v), (rows, *_ ) in runs.items() if mm == m for r in rows}))
          for m in {m for m, _ in runs}}
    for (m, v), (rows, info, meta, tag) in runs.items():
        M = meta["max_new"]
        assert meta["repetition_penalty"] == 1.0 and all(set(i["processors"]) <= {"TemperatureLogitsWarper"} for i in info)
        ent = {"tag": tag, "max_new": M, "k": meta["k"], "n_items": meta["n_items"], "caps": {}}
        for c in [c for c in Q.CAPS if c <= M]:
            ent["caps"][c] = {"overall": metrics(rows, c, M, b0[m]),
                              "per_subset": {s: metrics([r for r in rows if r["subset"] == s], c, M, b0[m])
                                             for s in sorted({r["subset"] for r in rows})}}
            ent["caps"][c]["rate"] = rates(info, rows, c)
        R["runs"][f"{m}/{v}"] = ent

    # ---- decision 1: prompt variant
    def var_rule(m):
        ka, kb = f"{m}/a", f"{m}/b"
        if ka not in R["runs"] or kb not in R["runs"]:
            return None, "missing variant"
        A = R["runs"][ka]["caps"][a.ref_cap]["overall"]; B = R["runs"][kb]["caps"][a.ref_cap]["overall"]
        ok = B["cap_hit"] < A["cap_hit"] - EPS and B["acc"] >= A["acc"] - 0.02 - EPS
        return ("b" if ok else "a"), (f"cap-hit@{a.ref_cap} a {fmt(A['cap_hit'])}% b {fmt(B['cap_hit'])}%; stage-2 acc "
                                      f"a {fmt(A['acc'])} b {fmt(B['acc'])}")
    per_model_var = {m: var_rule(m) for m in MODELS}
    decider = a.decider if per_model_var.get(a.decider, (None,))[0] else next(
        (m for m in MODELS if per_model_var[m][0]), None)
    variant = per_model_var[decider][0] if decider else "a"
    if decider != a.decider:
        R["notes"].append(f"decider {a.decider} missing; variant decided on {decider}")
    # ---- decision 2: max_new (same for all models), for the chosen variant
    per_model_cap, heavy = {}, {}
    for m in MODELS:
        k = f"{m}/{variant}"
        if k not in R["runs"]:
            continue
        chosen = None
        for c in sorted(R["runs"][k]["caps"]):
            o = R["runs"][k]["caps"][c]
            if o["overall"]["cap_hit"] <= 0.05 + EPS and all(s["cap_hit"] <= 0.15 + EPS for s in o["per_subset"].values()):
                chosen = c; break
        if chosen is None:
            chosen = max(R["runs"][k]["caps"])
            o = R["runs"][k]["caps"][chosen]
            heavy[m] = {"overall_cap_hit": o["overall"]["cap_hit"],
                        "subsets_over_15pct": [s for s, x in o["per_subset"].items() if x["cap_hit"] > 0.15]}
        per_model_cap[m] = chosen
    max_new = max(per_model_cap.values()) if per_model_cap else None
    # ---- rates and budget for R at the chosen cap
    budget = {}
    for m in MODELS:
        k = f"{m}/{variant}"
        if k not in R["runs"] or max_new not in R["runs"][k]["caps"]:
            continue
        rt = R["runs"][k]["caps"][max_new]["rate"]
        gen_h = sum(R_SAMPLES.values()) * rt["projected_s_per_sample"] / 3600
        budget[m] = {"rate_projected": rt["projected_s_per_sample"], "rate_measured_1024": R["runs"][k]["caps"][
            max(R["runs"][k]["caps"])]["rate"]["measured_s_per_sample"], "plan_rate": PLAN_RATE[m],
            "over_plan_pct": 100 * (rt["projected_s_per_sample"] / PLAN_RATE[m] - 1),
            "gen_h": gen_h, "extra_h": R_EXTRA[m], "total_h": gen_h + R_EXTRA[m]}
    R["decision"] = {"variant": variant, "variant_decider": decider,
                     "variant_rule_per_model": {m: {"choice": x[0], "why": x[1]} for m, x in per_model_var.items()},
                     "max_new": max_new, "cap_per_model": per_model_cap, "truncation_heavy": heavy,
                     "budget_R": budget, "budget_R_total_h": sum(b["total_h"] for b in budget.values()),
                     "budget_flag_over_20pct": [m for m, b in budget.items() if b["over_plan_pct"] > 20]}
    json.dump(R, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=str)
    md = render(R, a.ref_cap)
    open(os.path.join(a.out, "report.md"), "w").write(md)
    print(md)


def render(R, ref_cap):
    D = R["decision"]
    L = ["# LTO cap and prompt pilot (POOL/TRAIN items only)", "",
         f"**Decision.** prompt variant **({D['variant']})** (decided on {D['variant_decider']} at cap {ref_cap}); "
         f"max_new **{D['max_new']}** (per-model smallest cap meeting <=5% overall / <=15% per subset: "
         f"{D['cap_per_model']}).", ""]
    if D["truncation_heavy"]:
        L.append(f"Even 1024 misses a target (truncation-heavy, report as such): {D['truncation_heavy']}"); L.append("")
    L.append("Variant rule per model: " + "; ".join(f"{m}: ({x['choice']}) {x['why']}" for m, x in
                                                    D["variant_rule_per_model"].items()))
    L += ["", "## Budget of configuration R at the chosen cap", "",
          "| model | s/sample projected | measured @1024 | plan s/sample | vs plan | generation h | + LRM/baselines h | total h |",
          "|---|---|---|---|---|---|---|---|"]
    for m, b in D["budget_R"].items():
        L.append(f"| {m} | {b['rate_projected']:.2f} | {b['rate_measured_1024']:.2f} | {b['plan_rate']:.2f} | "
                 f"{b['over_plan_pct']:+.0f}% | {b['gen_h']:.1f} | {b['extra_h']:.1f} | {b['total_h']:.1f} |")
    L += ["", f"R total (without the ~1.5 h of checks and pilots): **{D['budget_R_total_h']:.1f} GPU-h**. "
          + (f"Rate more than 20% above plan for {D['budget_flag_over_20pct']}: show the budget to the PI before night 1."
             if D["budget_flag_over_20pct"] else "No rate is more than 20% above the plan."), ""]
    L += ["## Overall, per model x variant x cap", "",
          "| model/variant | cap | n | cap-hit % | loop % | stated % | stage-2 acc | MV acc | acc finished | acc forced | "
          "acc unstated | acc stated (stage-2 / stated letter) | agree stated-forced | B0 direct | s/sample | "
          f"CoT <= {SHORT} tok % | literal '(X)' % |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in R["runs"].items():
        for c, x in e["caps"].items():
            o = x["overall"]
            L.append(f"| {k} | {c} | {o['n_samples']} | {fmt(o['cap_hit'])} | {fmt(o['loop'])} | {fmt(o['stated'])} | "
                     f"{fmt(o['acc'])} | {fmt(o['mv_acc'])} | {fmt(o['acc_finished'])} | {fmt(o['acc_forced'])} | "
                     f"{fmt(o['acc_unstated'])} | "
                     f"{fmt(o['acc_stage2_on_stated'])} / {fmt(o['acc_stated_letter'])} | {fmt(o['agree_stated_forced'])} | "
                     f"{fmt(o['b0_acc'])} | {x['rate']['projected_s_per_sample']:.2f} | {fmt(o['short_cot'])} | "
                     f"{fmt(o['x_literal'])} |")
    L += ["", "## Per subset (cap-hit % / stage-2 acc / B0 direct)", ""]
    for k, e in R["runs"].items():
        subs = sorted(next(iter(e["caps"].values()))["per_subset"])
        L += [f"### {k} ({e['tag']})", "", "| subset | " + " | ".join(str(c) for c in e["caps"]) + " |",
              "|---|" + "---|" * len(e["caps"])]
        for s in subs:
            cells = []
            for c, x in e["caps"].items():
                p = x["per_subset"][s]
                cells.append(f"{fmt(p['cap_hit'])} / {fmt(p['acc'])} / {fmt(p['b0_acc'])}")
            L.append(f"| {s} | " + " | ".join(cells) + " |")
        L.append("")
    if R["notes"]:
        L += ["## Notes", ""] + [f"- {n}" for n in R["notes"]]
    L += ["", "Rates: generation + readout/latent forward at repetition_penalty 1.0; the pilot-only prefix readouts "
          "are excluded. Projection to a smaller cap scales each batch's generation time by min(steps, cap)/steps "
          "(conservative). Pilot accuracies rest on 20 items per subset x k=2 (about +-7 points overall, "
          "+-15 per subset)."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
