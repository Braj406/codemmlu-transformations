"""Figures + markdown report for an analysed LTO run. Run: python lto/lto_report.py results/lto/<run_dir>"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": S["ink2"], "axes.labelcolor": S["ink"],
                     "xtick.color": S["ink2"], "ytick.color": S["ink2"], "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": S["grid"], "grid.linewidth": 0.8,
                     "axes.axisbelow": True})

def fig_depth(D, path):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(D.first_t_layers, D.auc, color=S["blue"], lw=2, marker="o", ms=6, mec="white", mew=1.5)
    ax.axhline(0.5, color=S["ink2"], lw=1, ls="--"); ax.text(D.first_t_layers.max(), 0.505, "chance", ha="right", va="bottom", color=S["ink2"], fontsize=9)
    ax.set_xlabel("Latent thinking steps used (first t layers)"); ax.set_ylabel("ROC-AUC, held-out questions")
    ax.set_title("Correctness signal by depth (linear probe, all subsets)", loc="left", fontsize=11, color=S["ink"])
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)

def fig_selection(SEL, reward, beta_col, path):
    T = SEL[(SEL.reward == reward)].set_index("subset")
    order = [s for s in T.index if s != "ALL"] + ["ALL"]
    T = T.loc[order]
    series = [("direct", "Direct zero-shot", S["blue"]), ("base", "Single CoT sample", S["orange"]),
              ("majority_vote", "Majority vote", S["aqua"]), (beta_col, "LTO (LRM)", S["yellow"])]
    y = np.arange(len(T)); h = 0.19
    fig, ax = plt.subplots(figsize=(7.6, 0.55 * len(T) + 1.4))
    for i, (col, lab, c) in enumerate(series):
        ax.barh(y + (i - 1.5) * h, T[col], height=h - 0.03, color=c, label=lab)
    ax.scatter(T["oracle"], y, marker="|", s=160, color=S["ink"], label="Oracle (any sample correct)", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([s.replace("_", " ") for s in T.index]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("Accuracy"); ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy by answer-selection method", loc="left", fontsize=11, color=S["ink"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09 - 1.1 / (0.55 * len(T) + 1.4)), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)

def md_table(df, cols, fmt=None):
    fmt = fmt or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(fmt[c](v) if c in fmt else (f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)

def main(run_dir):
    A = os.path.join(run_dir, "analysis")
    meta = json.load(open(os.path.join(run_dir, "meta.json"))); am = json.load(open(os.path.join(A, "analysis_meta.json")))
    AUC = pd.read_csv(os.path.join(A, "lrm_auc.csv")); D = pd.read_csv(os.path.join(A, "auc_by_depth.csv"))
    SEL = pd.read_csv(os.path.join(A, "selection.csv")); VER = pd.read_csv(os.path.join(A, "fit_verdict.csv"))
    beta_col = f"lto_b{am['beta_primary']:g}"; rp = am["reward_primary"]
    fig_depth(D, os.path.join(A, "fig_auc_by_depth.png"))
    fig_selection(SEL, rp, beta_col, os.path.join(A, "fig_selection.png"))
    S1 = SEL[SEL.reward == rp]
    pct = lambda v: f"{100*v:.1f}%"
    rep = [f"# LTO on CodeMMLU: {meta['model']}",
           f"Run: {meta['n_eval']} questions x {len(meta['subsets'])} subsets, {meta['k_samples']} sampled CoT trajectories each, "
           f"max {meta['max_new_tokens']} new tokens, T={meta['temperature']}, fp32, {meta['gpu']}. Started {meta['started']}, finished {meta.get('finished','?')}.",
           "", "## 1. Can every sample be compared with the label?",
           "Every sample gets a letter from the Kojima stage-2 readout (a forced choice over the item's own labels), so accuracy is defined for all samples, "
           "including the ones cut off by the token cap. `acc_uncapped` is accuracy over samples that ended on their own; `letter_mass` is how much "
           "probability the model put on the letters at the readout (1.0 = fully committed).", "",
           md_table(AUC, ["subset", "samples", "accuracy", "hit_cap", "acc_uncapped", "letter_mass_median"],
                    {"hit_cap": pct, "accuracy": pct, "acc_uncapped": pct}),
           "", "## 2. Do the latent thoughts encode correctness? (LRM, out-of-fold)",
           "ROC-AUC on questions the classifier never saw (5-fold, split by question). 95% CIs from a question-level bootstrap. 0.5 = no signal.", "",
           md_table(AUC, ["subset"] + [c for c in AUC.columns if c.startswith("auc_")]),
           "", "![AUC by depth](fig_auc_by_depth.png)", "",
           f"## 3. Does LTO pick better answers? (reward = `{rp}`, beta = {am['beta_primary']})",
           "`base` = expected accuracy of one sampled CoT; `lto_minus_mv` = LTO minus majority vote, with a 95% bootstrap CI over questions. "
           "`mixed_frac` = share of questions whose samples disagree in correctness: LTO can only help there. "
           "`within_q_auc` = how well the reward ranks a question's own samples (what selection actually needs).", "",
           md_table(S1, ["subset", "questions", "mixed_frac", "within_q_auc", "direct", "base", "majority_vote", "weighted_vote_lrm",
                         beta_col, "lto_sim_primary", "oracle", "lto_minus_mv", "lto_minus_mv_lo", "lto_minus_mv_hi"]),
           "", "![Selection](fig_selection.png)", "",
           "## 4. Which CodeMMLU tasks fit the approach?",
           "Pre-registered rule: **fits** = the LRM's AUC CI lies above 0.5 AND LTO beats majority voting (CI of the gain above 0).", "",
           md_table(VER, list(VER.columns)), ""]
    open(os.path.join(A, "report.md"), "w").write("\n".join(rep))
    print("report ->", os.path.join(A, "report.md"))

if __name__ == "__main__":
    main(sys.argv[1])
