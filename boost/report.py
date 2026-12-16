"""boost/report.py -- figures + markdown report from boost/evaluate.py output. CPU only, reads no gold.

  python boost/report.py          # results/boost/eval_results.json -> results/boost/figs/, reports/10_boost_results.md
  python boost/report.py --dev    # results/boost/dev/eval_dev/eval_results.json -> .../eval_dev/figs/,
                                  #   reports/10_boost_results_dev.md (train-only dev numbers, clearly labelled)
Tables include the D-B12 success-rule condition and the D-KNOW knowledge-subset endpoint (2026-12-15).
The D-GATE table is written by evaluate.py --gate itself (results/boost/gate/gate.md).
"""
import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "boost")
MODELS = ["qwen05", "qwen15", "qwen3"]
MODEL_LABEL = {"qwen05": "Qwen2.5-Coder-0.5B", "qwen15": "Qwen2.5-Coder-1.5B", "qwen3": "Qwen2.5-Coder-3B"}
COLORS = {"qwen05": "#257de0", "qwen15": "#f47230", "qwen3": "#00b894"}   # validated categorical slots 1-3
MARKERS = {"qwen05": "o", "qwen15": "s", "qwen3": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["m5_lora", "m3_stack", "m1_probe_ans", "m2_probe_opt", "m4_knn_icl", "m5_lora_noaug", "m5_lora_lm",
         "m5_lora_noexec", "m3_stack_norot", "cbstar", "b12_artifact_plus", "b11_textprior", "b7_artifact", "b5_choicesonly", "b4_pride", "b3_permavg",
         "b2ii_biasvs", "b2i_batchcal", "b2iii_contextual", "b1_prior", "b6_randdemo", "b8_cloze", "b9_kshot",
         "b10_choicesprompt", "b0r_official"]


RULE_KEYS = ["pt>=4", "CI>0&p_holm<.05", "CI_vs_CB*>0", "balanced_letter", "CI_vs_B12>0"]


def order_key(m):
    return (ORDER.index(m) if m in ORDER else len(ORDER), m)


def forest(rows, ref, path, title):
    """Gain vs `ref` (points) with 95% cluster-bootstrap CI, one row per method, one marker per model."""
    tag = {"b0_zeroshot": "B0", "cbstar": "CBstar", "b12_artifact_plus": "B12"}[ref]
    methods = sorted({r["method"] for r in rows if f"d_{tag}" in r and r["method"] != ref and r["items"] == "ALL"
                      and "__abl" not in r["method"]}, key=order_key)
    if not methods:
        return False
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(methods) + 1.6), dpi=150)
    off = {"qwen05": 0.22, "qwen15": 0.0, "qwen3": -0.22}
    for m in MODELS:
        for i, meth in enumerate(methods):
            r = next((x for x in rows if x["model"] == m and x["method"] == meth), None)
            if r is None:
                continue
            yv = len(methods) - 1 - i + off[m]
            d, lo, hi = r[f"d_{tag}"], r[f"lo_{tag}"], r[f"hi_{tag}"]
            ax.plot([lo, hi], [yv, yv], color=COLORS[m], lw=2, solid_capstyle="round")
            ax.scatter([d], [yv], s=36, color=COLORS[m], marker=MARKERS[m], edgecolors="white", linewidths=1.2,
                       zorder=3)
    ax.axvline(0, color=TEXT2, lw=1)
    if ref == "b0_zeroshot":
        ax.axvline(4, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
        ax.text(4, len(methods) - 0.4, " +4 bar", color=TEXT2, fontsize=8, va="bottom")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(list(reversed(methods)), fontsize=9, color=TEXT)
    refname = {"B0": "B0 (zero-shot)", "CBstar": "CB* (train-selected calibration)",
               "B12": "B12 (B0 + artifact features)"}[tag]
    ax.set_xlabel(f"accuracy gain over {refname}"
                  " [points, 95% cluster-bootstrap CI]", fontsize=9, color=TEXT)
    fig.suptitle(title, fontsize=10, color=TEXT, x=0.02, ha="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_ylim(-0.6, len(methods) - 0.2)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=COLORS[m], marker=MARKERS[m], lw=2, markersize=6, markeredgecolor="white",
                      label=MODEL_LABEL[m]) for m in MODELS]
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0.01, 0.965))
    fig.savefig(path)
    plt.close(fig)
    return True


def fmt_ci(r, tag):
    if f"d_{tag}" not in r:
        return ""
    return f"{r[f'd_{tag}']:+.1f} ({r[f'lo_{tag}']:+.1f} to {r[f'hi_{tag}']:+.1f})"


def md_table(rows):
    out = ["| model | method | kind | items | n | cost | acc | macro | bal-letter | Δ vs B0 (95% CI) | p perm (Holm) | "
           "McNemar p | Δ macro vs B0 | Δ vs CB* (95% CI) | Δ vs B7 | Δ vs B12 (95% CI) | subsets Δ>0 | conc. flag |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for r in sorted([x for x in rows if x["model"] == m], key=lambda x: (x["kind"] != "method", order_key(x["method"]))):
            p = r.get("perm_p_B0")
            ph = r.get("perm_p_B0_holm")
            pstr = "" if p is None else (f"{p:.4f}" + (f" ({ph:.4f})" if ph is not None else ""))
            mc = r.get("mcnemar_p_B0")
            dm = (f"{r['dmacro_B0']:+.1f} ({r['lomacro_B0']:+.1f} to {r['himacro_B0']:+.1f})"
                  if "dmacro_B0" in r else "")
            out.append(f"| {m} | {r['method']} | {r['kind']} | {r['items']} | {r['n']} | {r['cost']} | {r['acc']:.1f} | "
                       f"{r['acc_macro']:.1f} | {r['bal_letter_acc']:.1f} | {fmt_ci(r, 'B0')} | {pstr} | "
                       f"{'' if mc is None else f'{mc:.4f}'} | {dm} | {fmt_ci(r, 'CBstar')} | "
                       f"{'' if 'd_B7' not in r else format(r['d_B7'], '+.1f')} | {fmt_ci(r, 'B12')} | {r.get('n_subsets_pos', '')} | "
                       f"{'YES' if r.get('concentration_flag') else ''} |")
    return "\n".join(out)


def per_subset_table(per_sub, methods):
    subs = sorted({r["subset"] for r in per_sub})
    out = ["| model | method | " + " | ".join(subs) + " |", "|---|---|" + "---|" * len(subs)]
    for m in MODELS:
        for meth in ["b0_zeroshot"] + methods:
            cells = []
            for s in subs:
                r = next((x for x in per_sub if x["model"] == m and x["method"] == meth and x["subset"] == s), None)
                if r is None:
                    cells.append("")
                elif meth == "b0_zeroshot":
                    cells.append(f"{r['acc']:.1f} (n={r['n']})")
                else:
                    cells.append(f"{r['acc']:.1f} ({r.get('d_B0', 0):+.1f})")
            if any(cells):
                out.append(f"| {m} | {meth} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    src = os.path.join(RES, "dev", "eval_dev", "eval_results.json") if a.dev else os.path.join(RES, "eval_results.json")
    if not os.path.exists(src):
        sys.exit(f"missing {src}; run boost/evaluate.py{' --dev' if a.dev else ''} first")
    R = json.load(open(src))
    rows, per_sub = R["summary"], R["per_subset"]
    figdir = os.path.join(os.path.dirname(src), "figs")
    os.makedirs(figdir, exist_ok=True)
    what = "DEV: nested 5-fold grouped CV on 317 TRAIN_X fold-0 items" if a.dev else "held-out TEST"
    f1 = os.path.join(figdir, "gain_vs_b0.png")
    f2 = os.path.join(figdir, "gain_vs_cbstar.png")
    forest(rows, "b0_zeroshot", f1, f"Gain over zero-shot B0 ({what})")
    forest(rows, "cbstar", f2, f"Gain over CB* ({what})")
    f3 = os.path.join(figdir, "gain_vs_b12.png")
    forest(rows, "b12_artifact_plus", f3, f"Gain over B12 ({what})")

    out_md = os.path.join(ROOT, "reports", "10_boost_results_dev.md" if a.dev else "10_boost_results.md")
    rel = lambda p: os.path.relpath(p, os.path.dirname(out_md))  # noqa: E731
    L = []
    if a.dev:
        L += ["# 10 (DEV) - CodeMMLU boosting: train-only development numbers",
              "",
              "**These are NOT test results.** All numbers come from `boost/evaluate.py --dev`: 317 TRAIN_X fold-0 items",
              "(40 per subset; code_repair 12, code_completion 25, fill_in_the_middle 40), outer 5-fold grouped CV with",
              "every hyperparameter chosen by an inner 4-fold grouped CV on the outer training fold (nested). TEST and",
              "gold_test.json were not touched. n is small: a 95% CI is roughly ±5-7 points, so these numbers only rank",
              "methods and flag problems; they cannot show the pre-registered +4 bar.",
              ""]
    else:
        L += ["# 10 - CodeMMLU boosting results (held-out TEST, pre-registered protocol reports/09)", "",
              "Every gain is in accuracy points on the same TEST items, written as \"+X (95% CI lo to hi)\" from a paired",
              "cluster bootstrap (10,000 resamples of near-duplicate groups, stratified by subset). The p-value is the",
              "cluster sign-flip permutation test (Holm over the 6 primary tests in brackets); McNemar is descriptive.",
              "**Gains over B0 include letter-prior calibration**; the co-primary reference is CB*, the calibration",
              "baseline selected by TRAIN_X cross-validation (its choice was logged before TEST gold was opened).", ""]
    L += [f"Source: `{os.path.relpath(src, ROOT)}` (created {R.get('created')}, split sha256 {R.get('split_sha256', '')[:12]}).",
          "", "## Gains per method across the three models", "",
          f"![gain vs B0]({rel(f1)})", "", f"![gain vs CB*]({rel(f2)})", "", f"![gain vs B12]({rel(f3)})", "",
          "## Results table", "", md_table(rows), "",
          "Columns: acc = micro accuracy; macro = mean of the 9 subset accuracies; bal-letter = mean per-gold-letter",
          "accuracy over A-D; cost = forward passes per item (n = number of options); conc. flag = more than 70% of",
          "the net gain over B0 comes from one subset.", ""]
    info = R.get("info", {})
    cb = []
    for m in MODELS:
        mi = info.get(m, {}).get("method_info", {}).get("cbstar")
        if mi:
            cb.append(f"- {m}: {json.dumps(mi, default=str)}")
    if cb:
        L += ["## CB* selection (train only)", ""] + cb + [""]
    rule = R.get("success_rule", {})
    if rule:
        L += ["## Pre-registered success rule (section 6.2, with the D-B12 co-primary condition of 2026-12-15)", "",
              "| method | label | success on all 3 models | AI-venue strength | per model: pt>=4 / CI>0 & Holm p<.05 / "
              "CI vs CB*>0 / balanced-letter / CI vs B12>0 |",
              "|---|---|---|---|---|"]
        for meth in sorted(rule, key=order_key):
            v = rule[meth]
            pm = []
            for m in MODELS:
                p = v["per_model"].get(m)
                pm.append(f"{m}: " + ("n/a" if p is None else "/".join(
                    ("Y" if p[k] else "n") if k in p else "-" for k in RULE_KEYS)))
            L.append(f"| {meth} | {v['label']} | {'YES' if v['success'] else 'no'} | {'YES' if v['ai_venue'] else 'no'} | "
                     f"{'; '.join(pm)} |")
        L += ["", "A method missing on any model (n/a) cannot pass. D-B12: on every model the 95% CI lower bound of",
              "Delta vs B12 (B0 + B11 artifact features) must also be > 0. In dev mode the rule is shown only as a preview.",
              ""]
    kn = R.get("know_endpoint")
    if kn and kn.get("per_model"):
        L += ["## D-KNOW secondary endpoint: knowledge subsets only (whitespace/format-artifact-light slice)", "",
              f"Subsets: {', '.join(kn['subsets'])}. Pre-registered 2026-12-15, not part of the success rule.", "",
              "| model | method | n | acc | Δ vs B0 (95% CI) | Δ vs CB* (95% CI) | Δ vs B12 (95% CI) |",
              "|---|---|---|---|---|---|---|"]
        for m in MODELS:
            pm = kn["per_model"].get(m, {})
            for meth in sorted(pm, key=lambda x: (x not in rule, order_key(x))):
                e = pm[meth]
                c = lambda t: (f"{e['d_' + t]:+.1f} ({e['ci_' + t][0]:+.1f} to {e['ci_' + t][1]:+.1f})"  # noqa: E731
                               if "d_" + t in e else "")
                L.append(f"| {m} | {meth} | {e['n']} | {e['acc']:.1f} | {c('B0')} | {c('CBstar')} | {c('B12')} |")
        L.append("")
        # sensitivity slices pre-registered 2026-12-15 (audit): D-KNOW x near_dup_free_v1b, near_dup_free_v1b, FIM-excluded
        for sl, title in (("know_ndf", "D-KNOW x near_dup_free (v1b)"), ("ndf", "near_dup_free (v1b) items"),
                          ("nofim", "fill_in_the_middle excluded")):
            rows_sl = [(m, meth, kn["per_model"][m][meth][sl]) for m in MODELS for meth in kn["per_model"].get(m, {})
                       if sl in kn["per_model"][m][meth]]
            if not rows_sl:
                continue
            L += [f"### Sensitivity: {title}", "",
                  "| model | method | n | acc | Δ vs B0 (95% CI) | Δ vs CB* (95% CI) | Δ vs B12 (95% CI) |",
                  "|---|---|---|---|---|---|---|"]
            for m, meth, e in rows_sl:
                c = lambda t: (f"{e['d_' + t]:+.1f} ({e['ci_' + t][0]:+.1f} to {e['ci_' + t][1]:+.1f})"  # noqa: E731
                               if "d_" + t in e else "")
                L.append(f"| {m} | {meth} | {e['n']} | {e['acc']:.1f} | {c('B0')} | {c('CBstar')} | {c('B12')} |")
            L.append("")
    meths = sorted({r["method"] for r in rows if r["kind"] == "method" and r["items"] == "ALL"}, key=order_key)
    L += ["## Per-subset accuracy (Δ vs B0 in brackets; small subsets are descriptive only)", "",
          per_subset_table(per_sub, ["cbstar"] + meths), ""]
    det = R.get("details", {})
    if not a.dev and det:
        L += ["## Leakage and contamination breakdowns (Δ vs B0, points)", ""]
        for m in MODELS:
            for meth in meths:
                d = det.get(m, {}).get(meth, {})
                if "near_dup_free" in d:
                    L.append(f"- {m} {meth}: near_dup_free n={d['near_dup_free']['n']} Δ={d['near_dup_free']['d_B0']:+.1f}; "
                             f"Min-K% quartiles " + ", ".join(f"Q{k}:{v['d_B0']:+.1f}" for k, v in
                                                              d.get("mink20_quartile", {}).items()))
        L.append("")
        mm = [(m, info.get(m, {}).get("mmlu_cs")) for m in MODELS]
        if any(v for _, v in mm):
            L += ["## MMLU-CS external check (item bootstrap)", ""]
            for m, v in mm:
                if v:
                    L.append(f"- {m}: B0 {v['b0_acc']:.1f} (n={v['n']}); " + "; ".join(
                        f"{k} {x['acc']:.1f} ({x['d_B0']:+.1f}, {x['lo']:+.1f} to {x['hi']:+.1f})"
                        for k, x in v.items() if isinstance(x, dict)))
            L.append("")
    if a.dev:
        L += ["## Dev method notes", ""]
        for m in MODELS:
            for meth, v in info.get(m, {}).get("method_info", {}).items():
                if meth != "cbstar":
                    L.append(f"- {m} {meth}: {json.dumps(v, default=str)[:300]}")
        L.append("")
    with open(out_md, "w") as f:
        f.write("\n".join(L))
    print("wrote", out_md, "and", figdir)


if __name__ == "__main__":
    main()
