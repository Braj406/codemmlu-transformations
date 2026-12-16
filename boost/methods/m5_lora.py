"""boost/methods/m5_lora.py -- M5 LoRA readout-SFT, CPU side (protocol reports/09_boost_protocol.md, section 5).

The trainable part (LoRA fit, checkpoint selection on lora_dev) runs on the GPU in boost/lora_train.py. This module
only reads what the harness writes after training and turns it into predictions:

  results/boost/<model>/<tag>/dev_acc.json          checkpoint rule result (selected on lora_dev = TRAIN fold 0)
  results/boost/<model>/<tag>/direct_test.pt        extract.py --adapter <tag>/adapter/best --part test --no_hidden
  results/boost/<model>/<tag>/direct_mmlu_cs.pt     same adapter on MMLU-CS (external transfer check)

and writes results/boost/<model>/preds/<method>.npz (TEST, read by boost/evaluate.py) and
results/boost/<model>/preds_mmlu_cs/<method>.npz.

Common interface:
  fit(train_feats, train_labels, cfg) -> state     no CPU-side parameters. The only hyperparameter (50% vs 100%
      epoch checkpoint) was chosen inside TRAIN by lora_train.py on lora_dev; fit reads that record and, if
      train_feats (= the adapter's direct view on TRAIN items, e.g. part dev) is given, reports its accuracy.
  predict(state, feats) -> (pred_idx [N], prob [N, max_n_opt])   argmax of the adapter's normalised readout.
  GRID = {"checkpoint": ["ckpt_050", "ckpt_100"]} (selected on lora_dev, a grouped TRAIN fold; never on TEST).

Variants (thin wrappers): m5_lora_noaug.py (control a), m5_lora_lm.py (control b), m5_lora_noexec.py (held-out
subset; evaluation restricted to execution_prediction TEST items is done in evaluate.py from the meta flag).

Fidelity to the cited papers (IDs verified on arxiv.org):
  2106.09685 LoRA (Hu et al.): W + (alpha/r) B A, B zero-init (smoke test: zero-init == base, |d|=0).
     DEVIATION: adapts all attention + MLP projections (q,k,v,o,gate,up,down), not only W_q, W_v; r16/alpha32.
  2205.05638 T-Few (Liu et al.): PEFT with an answer-choice-normalised objective. DEVIATION: we use LoRA (not
     (IA)^3) and only the normalised-over-valid-letters CE (no unlikelihood / length-normalised terms: the answer
     is one letter, so length normalisation is moot).
  2305.16938 (Mosbach et al.): FT vs ICL with the same model size; motivates M4 (kNN ICL) vs M5 and the controls.
  2308.11483 (Pezeshkpour & Hruschka): option-order sensitivity -> cyclic option-shift augmentation (gold relabelled;
     refers_letters items never shifted).
  Hyperparameters are pre-registered (not tuned); only the 50%/100% checkpoint is chosen, on lora_dev (TRAIN fold 0).
  5-fold CV of LoRA training is not run (5x GPU cost); the grouped lora_train(folds 1-4)/lora_dev(fold 0) holdout
  replaces it, which is exactly one of the 5 grouped folds.

CLI:  python boost/methods/m5_lora.py --model qwen05 [--tag lora_s0] [--method m5_lora]
      python boost/methods/m5_lora.py --dev_report DIR      (CPU dev experiment summary; see --help)
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common  # noqa: E402

GRID = {"checkpoint": ["ckpt_050", "ckpt_100"]}
DEFAULT_TAG = "lora_s0"
METHOD = "m5_lora"


def _maxopt(feats):
    return int(np.max(feats["n_opt"]))


def fit(train_feats, train_labels, cfg):
    """No CPU-side fitting. cfg: {"model", "tag"}; optionally train_feats/labels = adapter direct view on TRAIN items
    (e.g. lora_dev) for a sanity accuracy. Returns the state with the dev-selected checkpoint record."""
    d = os.path.join(common.RES, cfg["model"], cfg.get("tag", DEFAULT_TAG))
    p = os.path.join(d, "dev_acc.json")
    rec = json.load(open(p)) if os.path.exists(p) else None
    state = {"model": cfg["model"], "tag": cfg.get("tag", DEFAULT_TAG), "dev_record": rec,
             "selected": rec["best"] if rec else None, "grid": GRID}
    if train_feats is not None and train_labels is not None:
        pred, _ = predict(state, train_feats)
        y = np.asarray(train_labels)
        m = y >= 0
        state["train_acc"] = float((pred[m] == y[m]).mean())
    return state


def predict(state, feats):
    lp = np.asarray(feats["letter_logp"], dtype=np.float64)
    lp = common.masked_log_softmax(np.where(np.isfinite(lp), lp, -np.inf), feats["n_opt"])   # renormalise (no-op)
    k = _maxopt(feats)
    prob = np.exp(lp[:, :k])
    return lp.argmax(1).astype(np.int64), prob


def run(model, tag, method, extra_meta=None):
    state = fit(None, None, {"model": model, "tag": tag})
    D = common.load_view(model, "direct", "test", tag=tag)
    assert D["meta"].get("adapter"), f"{tag}/direct_test.pt was not scored with an adapter"
    pred, _ = predict(state, D)
    lp = common.masked_log_softmax(D["letter_logp"], D["n_opt"])
    meta = {"method": method, "tag": tag, "selected_checkpoint": state["selected"],
            "dev_record": state["dev_record"], "grid_edge": False, "cost_fwd_per_item": 1,
            "adapter": D["meta"].get("adapter"), "feature_meta": D["meta"],
            "note": "argmax of LoRA-adapted forced-letter readout; checkpoint chosen on lora_dev (TRAIN fold 0)"}
    meta.update(extra_meta or {})
    out = common.write_preds(model, method, D["uids"], lp, meta=meta)
    print("wrote", out)
    pm = common.view_path(model, "direct", "mmlu_cs", tag)
    if os.path.exists(pm):
        import torch
        Dm = torch.load(pm, weights_only=False)
        lpm = common.masked_log_softmax(Dm["letter_logp"], Dm["n_opt"])
        out2 = common.write_preds(model, method, Dm["uids"], lpm, meta={**meta, "part": "mmlu_cs"},
                                  out_dir=os.path.join(common.RES, model, "preds_mmlu_cs"))
        print("wrote", out2)
    else:
        print("[warn] no", pm)
    return out


# ------------------------------------------------------------------ CPU dev experiment report (TRAIN data only)
def dev_report(root, base_file):
    """root/<variant>/dev_logp_*.npz from CPU lora_train.py runs on TRAIN items; base_file = harness direct view
    on the same TRAIN items (B0). Paired accuracy, cluster bootstrap over near-duplicate groups (TRAIN gold)."""
    import torch
    gold = json.load(open(os.path.join(common.RES, "gold_train.json")))
    if base_file.endswith(".npz"):                 # e.g. <aug>/dev_logp_init.npz (zero-init LoRA == base model)
        z0 = np.load(base_file); B = {"uids": list(z0["uids"]), "letter_logp": z0["logp"]}
    else:
        B = torch.load(base_file, weights_only=False)
    bpos = {u: i for i, u in enumerate(B["uids"])}
    out = {}
    for var in sorted(os.listdir(root)):
        vd = os.path.join(root, var)
        if not os.path.isdir(vd):
            continue
        for f in sorted(os.listdir(vd)):
            if not (f.startswith("dev_logp_") and f.endswith(".npz")):
                continue
            z = np.load(os.path.join(vd, f))
            uids = list(z["uids"])
            keep = [i for i, u in enumerate(uids) if u in bpos]
            uids = [uids[i] for i in keep]
            lp = z["logp"][keep]
            y = np.array([_g(gold[u]) for u in uids])
            b0 = B["letter_logp"][[bpos[u] for u in uids]]
            cm, cb = (lp.argmax(1) == y).astype(float), (b0.argmax(1) == y).astype(float)
            groups = common.item_groups(uids)
            lo, hi = _cluster_boot(cm - cb, groups)
            out[f"{var}/{f[9:-4]}"] = {"n": len(uids), "acc": round(cm.mean(), 4), "acc_b0": round(cb.mean(), 4),
                                       "delta_pts": round(100 * (cm.mean() - cb.mean()), 2),
                                       "ci95_pts": [round(100 * lo, 2), round(100 * hi, 2)],
                                       "bal_letter_acc": round(_bal(lp.argmax(1), y), 4),
                                       "bal_letter_acc_b0": round(_bal(b0.argmax(1), y), 4),
                                       "init_vs_b0_max_abs": (float(np.nanmax(np.abs(np.where(np.isfinite(lp), lp - b0, 0))))
                                                              if f == "dev_logp_init.npz" else None)}
    return out


def _g(v):
    return int(v) if not isinstance(v, str) else "ABCDEFGHIJ".index(v)


def _bal(pred, y):
    accs = [(pred[y == k] == k).mean() for k in range(10) if (y == k).any()]
    return float(np.mean(accs))


def _cluster_boot(diff, groups, n=10000, seed=0):
    gs = sorted(set(groups))
    gi = {g: i for i, g in enumerate(gs)}
    s = np.zeros(len(gs)); c = np.zeros(len(gs))
    for d, g in zip(diff, groups):
        s[gi[g]] += d; c[gi[g]] += 1
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(gs), size=(n, len(gs)))
    st = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))


def main(method=METHOD, tag_default=DEFAULT_TAG, extra_meta=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen05", "qwen15", "qwen3", "llama1b"])
    ap.add_argument("--tag", default=tag_default)
    ap.add_argument("--method", default=method)
    ap.add_argument("--dev_report", default=None, help="dir with <variant>/dev_logp_*.npz from CPU dev runs")
    ap.add_argument("--base_file", default=None, help="harness direct view on the same TRAIN items (B0)")
    a = ap.parse_args()
    if a.dev_report:
        rep = dev_report(a.dev_report, a.base_file)
        print(json.dumps(rep, indent=1))
        json.dump(rep, open(os.path.join(a.dev_report, "dev_report.json"), "w"), indent=1)
        return
    run(a.model, a.tag, a.method, extra_meta)


if __name__ == "__main__":
    main()
