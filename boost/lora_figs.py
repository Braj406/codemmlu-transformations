"""boost/lora_figs.py -- figures + summary for the full M5 LoRA run (step 2, 2026-12-16). DEV ONLY.

Evaluation set: lora_dev (TRAIN fold 0, 953 items), which no LoRA run trained on. TEST is never read: B0/B12
per-item predictions come from results/boost/gate/predictions.csv (fold-0 rows, fitted on folds 1-4), LoRA
predictions from results/boost/<model>/<tag>/dev_logp_<best>.npz (the checkpoint lora_train.py selected).
CIs: paired cluster bootstrap over near-duplicate groups (B=10,000, seed 0).

  CUDA_VISIBLE_DEVICES="" python boost/lora_figs.py   ->  results/boost/lora_full_dev/
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "boost")
OUT = os.path.join(RES, "lora_full_dev")
MODELS = [("qwen05", "Qwen2.5-Coder 0.5B"), ("qwen15", "Qwen2.5-Coder 1.5B"), ("qwen3", "Qwen2.5-Coder 3B")]
RUNS = [("lora_s0", "LoRA (main, M5)"), ("lora_noaug_s0", "LoRA, no option shuffling"),
        ("lora_lm_s0", "LoRA, plain LM objective")]
EXTRA05 = [("lora_s1", "LoRA seed 1"), ("lora_s2", "LoRA seed 2"), ("lora_noexec_s0", "LoRA w/o exec-prediction")]
KNOW = {"api_frameworks", "dbms_sql", "others", "programming_syntax", "software_principles"}
LET = "ABCDEFGHIJ"
B, SEED = 10_000, 0
# reference palette (dataviz skill): baselines in grays, LoRA variants in categorical slots 1-3
C_B0, C_B12 = "#bdbdbd", "#666666"
C_RUN = ["#257de0", "#f47230", "#00b894"]
TXT, TXT2 = "#191919", "#666666"


def load_base(model):
    it = json.load(open(os.path.join(RES, "split_v1.json")))["items"]
    rows = [r for r in csv.DictReader(open(os.path.join(RES, "gate", "predictions.csv")))
            if r["model"] == model and r["fold"] == "0" and it[r["uid"]]["lora_dev"]]   # fold 0 = 2,267; lora_dev = 953
    assert len(rows) == 953, len(rows)
    uids = [r["uid"] for r in rows]
    gold = np.array([LET.index(r["gold"]) for r in rows])
    b0 = np.array([LET.index(r["b0_zeroshot"]) for r in rows])
    b12 = np.array([LET.index(r["b12_artifact_plus"]) for r in rows])
    return uids, gold, b0, b12, np.array([r["group"] for r in rows]), np.array([r["subset"] for r in rows])


def load_run(model, tag, uids):
    d = os.path.join(RES, model, tag)
    best = json.load(open(os.path.join(d, "dev_acc.json")))["best"]
    z = np.load(os.path.join(d, f"dev_logp_{best}.npz"), allow_pickle=True)
    idx = {u: i for i, u in enumerate(z["uids"])}
    have = np.array([u in idx for u in uids])        # lora_noexec_s0 is scored without execution_prediction
    lp = np.full((len(uids), np.asarray(z["logp"]).shape[1]), -np.inf)
    lp[have] = np.asarray(z["logp"], dtype=float)[[idx[u] for u in np.asarray(uids)[have]]]
    lp = np.where(np.isfinite(lp), lp, -np.inf)
    return lp.argmax(1), best, have


def boot(correct_a, correct_b, groups, mask=None):
    """paired cluster bootstrap of acc(a) - acc(b) in points; returns (delta, lo, hi)."""
    if mask is not None:
        correct_a, correct_b, groups = correct_a[mask], correct_b[mask], groups[mask]
    ug, inv = np.unique(groups, return_inverse=True)
    da = np.bincount(inv, correct_a.astype(float) - correct_b.astype(float), minlength=len(ug))
    nn = np.bincount(inv, minlength=len(ug)).astype(float)
    rng = np.random.default_rng(SEED)
    s = rng.integers(0, len(ug), size=(B, len(ug)))
    d = da[s].sum(1) / nn[s].sum(1) * 100
    return 100 * (correct_a.mean() - correct_b.mean()), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, per_sub = [], []
    data = {}
    for m, name in MODELS:
        uids, gold, b0, b12, grp, sub = load_base(m)
        know = np.isin(sub, list(KNOW))
        c0, c12 = b0 == gold, b12 == gold
        runs = RUNS + (EXTRA05 if m == "qwen05" else [])
        data[m] = {"n": len(uids), "B0": 100 * c0.mean(), "B12": 100 * c12.mean(),
                   "B0_know": 100 * c0[know].mean(), "B12_know": 100 * c12[know].mean(), "runs": {}}
        for tag, lab in runs:
            if not os.path.exists(os.path.join(RES, m, tag, "dev_acc.json")):
                continue
            pred, best, have = load_run(m, tag, uids)
            c = pred == gold
            r = {"model": m, "run": tag, "label": lab, "ckpt": best, "n": int(have.sum()), "acc": 100 * c[have].mean()}
            for base, cb in (("B0", c0), ("B12", c12)):
                for sl, mk in (("all", have), ("know", know & have)):
                    d, lo, hi = boot(c, cb, grp, mk)
                    r[f"d_{base}_{sl}"], r[f"lo_{base}_{sl}"], r[f"hi_{base}_{sl}"] = d, lo, hi
            r["acc_know"] = 100 * c[know & have].mean()
            rows.append(r)
            data[m]["runs"][tag] = r
            if tag == "lora_s0":
                for s in sorted(set(sub)):
                    k = sub == s
                    per_sub.append({"model": m, "subset": s, "n": int(k.sum()), "B0": 100 * c0[k].mean(),
                                    "B12": 100 * c12[k].mean(), "LoRA": 100 * c[k].mean()})
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        [w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}) for r in rows]
    with open(os.path.join(OUT, "per_subset.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_sub[0]))
        w.writeheader()
        [w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}) for r in per_sub]
    json.dump(data, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
                         "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    from matplotlib.patches import Patch
    short = [n.replace("Qwen2.5-Coder ", "") for _, n in MODELS]
    x = np.arange(len(MODELS))
    grid = dict(color="#e6e6e6", lw=0.8)

    # ---- fig 1: accuracy per model
    fig, ax = plt.subplots(figsize=(7, 4.6))
    wdt = 0.26
    series = [("Zero-shot", C_B0, [data[m]["B0"] for m, _ in MODELS]),
              ("B12 (shortcut baseline)", C_B12, [data[m]["B12"] for m, _ in MODELS]),
              ("LoRA", C_RUN[0], [data[m]["runs"]["lora_s0"]["acc"] for m, _ in MODELS])]
    for i, (lab, col, v) in enumerate(series):
        bars = ax.bar(x + (i - 1) * wdt, v, wdt - 0.04, color=col, label=lab)
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", fontsize=8.5, color=TXT)
    ax.set_xticks(x, short); ax.set_xlabel("Qwen2.5-Coder model size")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 80)
    ax.grid(axis="y", **grid); ax.set_axisbelow(True)
    ax.set_title("Accuracy on held-out questions (n=953)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_accuracy.png"), dpi=200); plt.close(fig)

    # ---- fig 2: gain vs B12 with 95% CI
    RLAB = ["LoRA (main)", "No shuffling", "Plain objective"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True)
    for ax, sl, title in ((axs[0], "all", "Gain over B12: all subsets"), (axs[1], "know", "Knowledge subsets only")):
        ax.axhspan(4, 8, color="#257de0", alpha=0.07, lw=0)
        for j, (tag, _) in enumerate(RUNS):
            xs = x + (j - 1) * 0.24
            d = [data[m]["runs"][tag][f"d_B12_{sl}"] for m, _ in MODELS]
            lo = [data[m]["runs"][tag][f"lo_B12_{sl}"] for m, _ in MODELS]
            hi = [data[m]["runs"][tag][f"hi_B12_{sl}"] for m, _ in MODELS]
            ax.errorbar(xs, d, yerr=[np.subtract(d, lo), np.subtract(hi, d)], fmt="o", ms=7, color=C_RUN[j],
                        mec="white", mew=1.2, elinewidth=2, capsize=0, label=RLAB[j])
        ax.axhline(0, color=TXT2, lw=1)
        ax.set_xticks(x, short); ax.set_xlim(-0.5, 2.5); ax.set_title(title)
        ax.grid(axis="y", **grid); ax.set_axisbelow(True)
    axs[0].set_ylabel("Gain over B12 (points, 95% CI)")
    h, l = axs[0].get_legend_handles_labels()
    h.append(Patch(color="#257de0", alpha=0.15)); l.append("NLP-venue target (4-8)")
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(OUT, "fig2_gain_vs_b12.png"), dpi=200); plt.close(fig)

    # ---- fig 3: 0.5B repeat runs
    d5 = data["qwen05"]
    tags = [("lora_s0", "Seed 0\n(main)"), ("lora_s1", "Seed 1"), ("lora_s2", "Seed 2"),
            ("lora_noexec_s0", "No exec.\nprediction")]
    tags = [t for t in tags if t[0] in d5["runs"]]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (tag, lab) in enumerate(tags):
        r = d5["runs"][tag]
        ax.errorbar(i, r["d_B12_all"], yerr=[[r["d_B12_all"] - r["lo_B12_all"]], [r["hi_B12_all"] - r["d_B12_all"]]],
                    fmt="o", ms=7, color=C_RUN[0] if i < 3 else C_RUN[2], mec="white", mew=1.2, elinewidth=2)
        ax.text(i + 0.1, r["d_B12_all"], f"{r['d_B12_all']:+.1f}", va="center", fontsize=9, color=TXT)
    seeds = [d5["runs"][t]["d_B12_all"] for t in ("lora_s0", "lora_s1", "lora_s2") if t in d5["runs"]]
    ax.axhline(np.mean(seeds), color=C_RUN[0], lw=1, ls="--", label=f"Seed average ({np.mean(seeds):+.1f})")
    ax.axhline(0, color=TXT2, lw=1)
    ax.set_xticks(range(len(tags)), [l for _, l in tags]); ax.set_xlim(-0.5, len(tags) - 0.4)
    ax.set_ylabel("Gain over B12 (points, 95% CI)")
    ax.grid(axis="y", **grid); ax.set_axisbelow(True)
    ax.set_title("0.5B: repeat runs")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_qwen05_seeds.png"), dpi=200); plt.close(fig)

    # ---- fig 4: per-subset gain (one panel per model, shared axes)
    NICE = {"api_frameworks": "API frameworks", "code_completion": "Code completion", "code_repair": "Code repair",
            "dbms_sql": "DBMS / SQL", "execution_prediction": "Exec. prediction", "fill_in_the_middle": "Fill-in-middle",
            "others": "Others", "programming_syntax": "Syntax", "software_principles": "SW principles"}
    subs = sorted({r["subset"] for r in per_sub}, key=lambda s: NICE[s])[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True, sharex=True)
    for ax, (m, _), nm in zip(axs, MODELS, short):
        ps = {r["subset"]: r for r in per_sub if r["model"] == m}
        y = np.arange(len(subs))
        ax.barh(y + 0.2, [ps[s]["LoRA"] - ps[s]["B0"] for s in subs], 0.36, color=C_B0, label="vs zero-shot")
        ax.barh(y - 0.2, [ps[s]["LoRA"] - ps[s]["B12"] for s in subs], 0.36, color=C_RUN[0], label="vs B12")
        ax.axvline(0, color=TXT2, lw=1)
        ax.set_title(nm); ax.grid(axis="x", **grid); ax.set_axisbelow(True)
    n0 = {r["subset"]: r["n"] for r in per_sub if r["model"] == MODELS[0][0]}
    axs[0].set_yticks(np.arange(len(subs)), [f"{NICE[s]} ({n0[s]})" for s in subs], fontsize=9)
    axs[1].set_xlabel("LoRA gain (points)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(os.path.join(OUT, "fig4_per_subset.png"), dpi=200); plt.close(fig)

    # ---- markdown summary
    L = ["# M5 LoRA full run: dev results (lora_dev, n=953; TEST sealed)", "",
         "Generated by `boost/lora_figs.py`. 95% CIs: paired cluster bootstrap over near-duplicate groups (B=10,000).", "",
         "| Model | Run | ckpt | Acc | Δ vs B0 [95% CI] | Δ vs B12 [95% CI] | KNOW acc | KNOW Δ vs B12 [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for m, name in MODELS:
        L.append(f"| {name} | Zero-shot B0 | | {data[m]['B0']:.1f} | | | {data[m]['B0_know']:.1f} | |")
        L.append(f"| {name} | B12 | | {data[m]['B12']:.1f} | | | {data[m]['B12_know']:.1f} | |")
        for tag, r in data[m]["runs"].items():
            L.append(f"| {name} | {r['label'] + ('' if r['n'] == data[m]['n'] else ' (n=%d, same items)' % r['n'])} | {r['ckpt']} | {r['acc']:.1f} | {r['d_B0_all']:+.1f} [{r['lo_B0_all']:+.1f}, {r['hi_B0_all']:+.1f}] | "
                     f"{r['d_B12_all']:+.1f} [{r['lo_B12_all']:+.1f}, {r['hi_B12_all']:+.1f}] | {r['acc_know']:.1f} | "
                     f"{r['d_B12_know']:+.1f} [{r['lo_B12_know']:+.1f}, {r['hi_B12_know']:+.1f}] |")
    open(os.path.join(OUT, "README.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
