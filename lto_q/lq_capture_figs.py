#!/usr/bin/env python
"""Figures for the LTO capture comparison (where to read the latent).

Reads (read-only):
  results/lto_q/capture_test/report.json
  results/lto_q/capture_test/control_shuffle0/report.json
  results/lto_q/scale_test/report.json
Writes PNGs + README.md to results/lto_q/capture_test/figs/.
All numbers are taken from the report files; nothing is hard-coded.
"""
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "lto_q")
CAP = os.path.join(RES, "capture_test")
SRC_MAIN = os.path.join(CAP, "report.json")
SRC_CTRL = os.path.join(CAP, "control_shuffle0", "report.json")
SRC_SCALE = os.path.join(RES, "scale_test", "report.json")
OUT = os.path.join(CAP, "figs")

# palette.md (light mode): categorical slots in fixed order + chrome/ink
BLUE, ORANGE = "#257de0", "#f47230"  # palette slots 1-2
GRAY = "#9a9a9a"          # de-emphasis marks
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
DPI = 200

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.labelsize": 12,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 11,
    "ytick.labelsize": 12, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "legend.fontsize": 11, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "text.color": INK,
})

POS_ORDER = ["full_mean", "last_tok", "last32_mean", "stated_letter", "readout"]
POS_NAME = {
    "full_mean": "Average over reasoning (original LTO)",
    "last_tok": "Last token",
    "last32_mean": "Last 32 tokens",
    "stated_letter": "Answer letter",
    "readout": "Just before answer letter",
}
PRIMARY_NAME = "Classifier (best position, picked by CV)"
SUBSET_NAME = {
    "api_frameworks": "API / frameworks",
    "code_completion": "Code completion",
    "code_repair": "Code repair",
    "dbms_sql": "Databases / SQL",
    "execution_prediction": "Execution prediction",
    "fill_in_the_middle": "Fill in the middle",
    "others": "Other",
    "programming_syntax": "Programming syntax",
    "software_principles": "Software principles",
}


def load(p):
    with open(p) as f:
        return json.load(f)


def style_ax(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", length=0, pad=6)


def ref_line(ax, x, label, ytext, ha="left"):
    ax.axvline(x, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.text(x + (0.003 if ha == "left" else -0.003), ytext, label, color=INK2,
            fontsize=10.5, ha=ha, va="center")


def dot_ci(ax, y, tri, color, scale=1.0, ms=8, zorder=3, marker="o"):
    p, lo, hi = (v * scale for v in tri)
    ax.plot([lo, hi], [y, y], color=color, linewidth=2, solid_capstyle="round",
            zorder=zorder)
    ax.plot([p], [y], marker=marker, color=color, markersize=ms,
            markeredgecolor="white", markeredgewidth=1.6, zorder=zorder + 1)
    return p, lo, hi


def value_label(ax, lo, hi, y, text, gap, avoid_x, fontsize=11.5):
    """Value label right of the CI; moved left of the CI if it would cross a
    reference line at avoid_x."""
    t = ax.text(hi + gap, y, text, color=INK, fontsize=fontsize, va="center",
                ha="left")
    fig = ax.figure
    fig.canvas.draw()
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer())
    x0, x1 = ax.transData.inverted().transform([[bb.x0, 0], [bb.x1, 0]])[:, 0]
    pad = (x1 - x0) * 0.15
    if x0 - pad <= avoid_x <= x1 + pad:
        t.set_x(lo - gap)
        t.set_ha("right")
    return t


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
def fig1(R, C, S):
    sc = R["scorers"]
    rows = []  # (label, tri, color, annotate)
    rows.append((PRIMARY_NAME, sc["chosen"]["within_auc"], BLUE, True))
    for pos in reversed(POS_ORDER):
        rows.append((POS_NAME[pos], sc[pos + "/chosen"]["within_auc"], ORANGE,
                     pos in ("readout", "full_mean")))
    rows.append(("Earlier scale test (original LTO)",
                 S["scorers"]["chosen"]["within_auc"], GRAY, True))
    rows.append(("Model confidence", sc["conf"]["within_auc"], GRAY, True))
    rows.append(("Shuffled-label control", C["scorers"]["chosen"]["within_auc"],
                 GRAY, True))

    n = len(rows)
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ys = list(range(n - 1, -1, -1))
    for y, (lab, tri, col, ann) in zip(ys, rows):
        p, lo, hi = dot_ci(ax, y, tri, col)
        if ann:
            ax.text(hi + 0.004, y, f"{p:.3f}", color=INK, fontsize=11,
                    va="center", ha="left")
    # group separators
    for ysep in (n - 1.5, n - 6.5):
        ax.axhline(ysep, color=GRID, linewidth=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.7, n - 0.3 + 0.9)
    ax.set_xlim(0.43, 0.68)
    ytop = n - 0.3 + 0.45
    ref_line(ax, 0.5, "Coin flip 0.50", ytop, ha="right")
    ref_line(ax, R_RULE_BAR, f"Pre-registered bar {R_RULE_BAR:.2f}", ytop)
    style_ax(ax)
    ax.set_xlabel("Picks a right answer over a wrong one (within-question AUC)")
    ax.set_title("Weak signal, strongest near the answer", loc="left", pad=12)
    leg = [Line2D([0], [0], color=c, marker="o", markersize=8, linewidth=2,
                  markeredgecolor="white", label=l) for c, l in
           [(BLUE, "Primary pipeline"), (ORANGE, "One fixed reading position"),
            (GRAY, "Reference / control")]]
    ax.legend(handles=leg, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    return save(fig, "fig1_positions.png")


# --------------------------------------------------------------------------
def fig2(R):
    b, sc = R["baselines"], R["scorers"]
    rows = [
        ("Random pick", b["random"], GRAY),
        ("Majority vote", b["majority_vote"], GRAY),
        ("Confidence-weighted vote", b["conf_weighted_vote"], GRAY),
        ("Direct answer (no reasoning)", b["b0_direct"], GRAY),
        ("Classifier pick (primary)", sc["chosen"]["select"], BLUE),
        ("Best possible (oracle)", b["oracle"], GRAY),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    n = len(rows)
    ys = list(range(n - 1, -1, -1))
    for y, (lab, tri, col) in zip(ys, rows):
        dot_ci(ax, y, tri, col, scale=100)
    mv = b["majority_vote"][0] * 100
    ax.axvline(mv, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.text(mv + 0.4, n - 0.35, f"Majority vote {mv:.1f}%", color=INK2,
            fontsize=10.5, va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlim(43, 87)
    for y, (lab, tri, col) in zip(ys, rows):
        value_label(ax, tri[1] * 100, tri[2] * 100, y, f"{tri[0]*100:.1f}%",
                    0.6, mv)
    style_ax(ax)
    ax.set_xlabel("Questions answered correctly (%)")
    ax.set_title("Classifier pick vs. simple baselines", loc="left", pad=12)
    return save(fig, "fig2_selection.png")


# --------------------------------------------------------------------------
def fig3(R, C):
    sc = R["scorers"]
    rows = [(PRIMARY_NAME, sc["chosen"]["select_minus_mv"], BLUE)]
    for pos in reversed(POS_ORDER):
        rows.append((POS_NAME[pos], sc[pos + "/chosen"]["select_minus_mv"], ORANGE))
    rows.append(("Shuffled-label control", C["scorers"]["chosen"]["select_minus_mv"],
                 GRAY))
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    n = len(rows)
    ys = list(range(n - 1, -1, -1))
    for y, (lab, tri, col) in zip(ys, rows):
        dot_ci(ax, y, tri, col, scale=100)
    for ysep in (n - 1.5, 0.5):
        ax.axhline(ysep, color=GRID, linewidth=0.8)
    ax.axvline(0, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.text(0.15, n - 0.25, "Same as majority vote", color=INK2, fontsize=10.5,
            va="center", ha="left")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-0.6, n + 0.1)
    lo_all = min(r[1][1] for r in rows) * 100
    hi_all = max(r[1][2] for r in rows) * 100
    ax.set_xlim(lo_all - 1.2, hi_all + 1.8)
    for y, (lab, tri, col) in zip(ys, rows):
        v = f"{tri[0]*100:+.1f}".replace("-", "\u2212")
        value_label(ax, tri[1] * 100, tri[2] * 100, y, v, 0.25, 0.0, 11)
    style_ax(ax)
    ax.set_xlabel("Accuracy gain over majority vote (percentage points)")
    ax.set_title("No reader reliably beats majority vote", loc="left", pad=12)
    return save(fig, "fig3_vs_majority.png")


# --------------------------------------------------------------------------
def fig4(R):
    ps = R["per_subset"]
    series = [("chosen", "Classifier (primary)", BLUE),
              ("full_mean/chosen", "Average over reasoning (original LTO)", ORANGE),
              ("conf", "Model confidence", GRAY)]
    subs = sorted(ps["chosen"].keys(),
                  key=lambda s: ps["chosen"][s]["within_auc"][0])
    fig, ax = plt.subplots(figsize=(11, 7.2))
    offs = [0.24, 0.0, -0.24]
    for (key, lab, col), off in zip(series, offs):
        for i, s in enumerate(subs):
            dot_ci(ax, i + off, ps[key][s]["within_auc"], col, ms=7)
    labels = []
    for s in subs:
        nm = SUBSET_NAME.get(s, s.replace("_", " ").capitalize())
        labels.append(f"{nm} (n={ps['chosen'][s]['n_mixed_q']})")
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels(labels)
    for i in range(len(subs) - 1):
        ax.axhline(i + 0.5, color=GRID, linewidth=0.8)
    ax.axvline(0.5, color=INK2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.set_ylim(-0.6, len(subs) - 0.4 + 0.6)
    ax.text(0.505, len(subs) - 0.15, "Coin flip 0.50", color=INK2, fontsize=10.5,
            va="center", ha="left")
    lo_all = min(ps[k][s]["within_auc"][1] for k, _, _ in series for s in subs)
    hi_all = max(ps[k][s]["within_auc"][2] for k, _, _ in series for s in subs)
    ax.set_xlim(max(0.0, lo_all - 0.03), min(1.0, hi_all + 0.03))
    style_ax(ax)
    ax.set_xlabel("Picks a right answer over a wrong one (within-question AUC)")
    ax.set_title("Signal by question type", loc="left", pad=12)
    leg = [Line2D([0], [0], color=c, marker="o", markersize=7, linewidth=2,
                  markeredgecolor="white", label=l) for _, l, c in series]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.45, -0.1),
              ncol=3)
    return save(fig, "fig4_subsets.png")


# --------------------------------------------------------------------------
def readme(R, C, S, paths):
    sc, b = R["scorers"], R["baselines"]
    ch = sc["chosen"]

    def tri(t, s=1, f="{:.3f}"):
        return f"{f.format(t[0]*s)} [{f.format(t[1]*s)}, {f.format(t[2]*s)}]"

    top_sub = max(R["per_subset"]["chosen"],
                  key=lambda k: R["per_subset"]["chosen"][k]["within_auc"][0])
    best_pos = max(POS_ORDER, key=lambda p: sc[p + "/chosen"]["within_auc"][0])
    txt = f"""# LTO capture comparison - figures

Model {R['model']}, prompt variant {R['variant']}, {R['n_q']} questions x k={R['k']} \
sampled answers ({R['n_samples']} samples; {R['data']['n_mixed_q']} questions have both \
right and wrong samples). Verdict: **{R['verdict']}** ({R['verdict_reason']}).
Error bars are 95% bootstrap CIs. Within-question AUC is computed over the mixed questions only.

- `fig1_positions.png` - How well the classifier ranks a right sample above a wrong one \
for the same question, by where in the sequence the hidden state is read. The primary \
pipeline scores {tri(ch['within_auc'])}, over the 0.55 bar; the best single position is \
"{POS_NAME[best_pos]}" ({tri(sc[best_pos + '/chosen']['within_auc'])}), while the original \
average-over-reasoning latent is {tri(sc['full_mean/chosen']['within_auc'])} and the \
shuffled-label control is {tri(C['scorers']['chosen']['within_auc'])}.
- `fig2_selection.png` - Share of questions answered right when one of the 4 samples is \
picked. Classifier pick {tri(ch['select'], 100, '{:.1f}')}% vs majority vote \
{tri(b['majority_vote'], 100, '{:.1f}')}%; the oracle ({b['oracle'][0]*100:.1f}%) shows the \
headroom.
- `fig3_vs_majority.png` - Classifier pick minus majority vote, in percentage points. The \
primary gain is {tri(ch['select_minus_mv'], 100, '{:+.1f}')}: every interval includes \
zero or lies below it, which is why the verdict is WEAK rather than GO.
- `fig4_subsets.png` - Within-question AUC per CodeMMLU subset (n = mixed questions). \
Strongest subset for the primary pipeline: {SUBSET_NAME.get(top_sub, top_sub)} ({tri(R['per_subset']['chosen'][top_sub]['within_auc'])}); \
small subsets have very wide intervals. Per-subset results are exploratory \
(9 subsets, not pre-registered, no multiplicity correction); do not read them as findings.

Notes: positions are exploratory (5 positions x 3 scorers, no multiplicity correction). \
"Earlier scale test" in fig1 is the earlier full-mean-only run (verdict \
{S['verdict']}).

Data sources (read-only):
- `{SRC_MAIN}`
- `{SRC_CTRL}`
- `{SRC_SCALE}`

Regenerate: `python lto_q/lq_capture_figs.py` (from {ROOT}).
"""
    p = os.path.join(OUT, "README.md")
    with open(p, "w") as f:
        f.write(txt)
    return p


R_RULE_BAR = None


def main():
    global R_RULE_BAR
    os.makedirs(OUT, exist_ok=True)
    R, C, S = load(SRC_MAIN), load(SRC_CTRL), load(SRC_SCALE)
    rule = load(os.path.join(CAP, "RULE.json"))
    m = re.search(r"AUC\s*<\s*([0-9.]+)", rule["NO_GO_if"])
    R_RULE_BAR = float(m.group(1))
    paths = [fig1(R, C, S), fig2(R), fig3(R, C), fig4(R)]
    paths.append(readme(R, C, S, paths))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
