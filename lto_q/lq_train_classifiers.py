"""Train, SAVE and LABEL the frozen classifiers of results/lto_q/LTO_PREREG_P1.json (CPU only; TRAIN lrm_train only).

  python lto_q/lq_train_classifiers.py                    # official: writes results/lto_q/classifiers/<name>/ + FROZEN_DEV_P1.json
  python lto_q/lq_train_classifiers.py --verify_only      # re-hash every file listed in FROZEN_DEV_P1.json
  python lto_q/lq_train_classifiers.py --smoke --out <scratch> [--epochs 1 --seeds 1 --limit_q 200]

Classifiers (prereg "primary_classifier", "secondary_classifiers_exploratory", "controls"):
  qwen15_e_readout_lrm_lrmtrain1500_v1                 PRIMARY. readout position, all 28 layers, LRM, seeds 0-4
  qwen15_e_stated_letter_lrm_lrmtrain1500_v1           secondary (exploratory), stated_letter position, same recipe
  qwen15_e_full_mean_lrm_lrmtrain1500_v1               secondary (exploratory), full_mean position, same recipe
  qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1   negative control: readout, correctness labels shuffled within
                                                       question (shuffle seed 0), then the same 5 model seeds
Training data: all 6,000 samples (1,500 plan lrm_train questions x k=4) of results/lto_q/gen/qwen15/pool_e_m768_k4,
latents from the capture results/lto_q/capture_test/qwen15_pool_e, loaded with lq_scale_analysis.load_data /
load_capture (the exact loaders, ordering and checks of the capture test). Every model = lq_scale_analysis.train_lrm
(the training half of fit_lrm, unchanged recipe: LRM_CFG, standardise per (layer, dim) with the training mean / sd,
torch.manual_seed(seed), 1 CPU thread) on ALL samples, seed = 0..4.

Shuffled control: the within-question permutation pi of the capture-test negative control (lq_scale_analysis
main_capture, rng default_rng(10_000 + 0), pi = concat_i(i*K + rng.permutation(K))) is applied to the LABELS as
y_ctrl = y[argsort(pi)], which gives exactly the same (latent, label) pairs as the capture control's X[pi] with y.

Per classifier directory (refuses to overwrite; written to <name>.tmp_<pid> and renamed when complete):
  model_seed{s}.pt     torch state_dict of lq_scale_analysis.make_lrm(1536)
  standardiser.npz     mu, sd float32 [1, 28, 1536] (sd already includes + 1e-5, as in fit_lrm): x_std = (x - mu) / sd
  config.json          position, layers, LRM config, epochs, seeds, ensemble rule, label rule
  train_scores.npz     in-sample raw score per seed, uid, k, labels used, true labels
  manifest.json        everything above + training-data description, input sha256, code sha256, in-sample metrics,
                       timestamp, environment, sha256 of every file in the directory
  README.md            human-readable label
Then <out>/FROZEN_DEV_P1.json lists every file of every classifier with its sha256 (written last). Every saved model
is re-loaded from disk and must reproduce its in-memory training-set scores bit-exactly before the dir is finalised.
Order guard: the official run refuses if a DEV generation / DEV capture directory already exists (classifiers must be
frozen before DEV data exists), and if FROZEN_DEV_P1.json already exists it only verifies (never retrains).

P2 (results/lto_q/LTO_PREREG_P2.json): the identical recipe for qwen05 / qwen3:
  python lto_q/lq_train_classifiers.py --model qwen05 --prereg P2        # -> classifiers/qwen05_e_*_v1 +
                                                                          #    classifiers/FROZEN_DEV_P2_qwen05.json
  python lto_q/lq_train_classifiers.py --model qwen3 --prereg P2 --verify_only
  smoke on tiny scratch data: --smoke --out <scratch> --train_run <scratch gen> --train_cap <scratch capture>
Names <model>_e_<pos>_lrm_lrmtrain1500_v1 / <model>_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1; training data
results/lto_q/gen/<model>/pool_e_m768_k4 + capture_test/<model>_pool_e; B0 from results/boost/<model>/base; the
per-model DEV dirs (lq_models.paths) must not exist at freeze. Input shape [L, d] from the capture (qwen05 24 x 896,
qwen15 28 x 1536, qwen3 36 x 2048). Defaults --model qwen15 --prereg P1 = the P1 behaviour above.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse, glob, json, platform, shutil, sys, tempfile, time
import numpy as np

REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_common as Q             # noqa: E402
Q.guard_test_gold()
import lq_scale_analysis as SA    # noqa: E402
import lq_models as LM            # noqa: E402

OUT = os.path.join(Q.RES, "classifiers")
FROZEN_NAME = "FROZEN_DEV_P1.json"
TRAIN_RUN = SA.DEFAULT_RUN
TRAIN_CAP = SA.CAP_DEFAULT
DEV_GEN = os.path.join(Q.RES, "gen", "qwen15", "dev_e_m768_k4")
DEV_CAP = os.path.join(Q.RES, "dev_test", "capture_qwen15_dev_e")
SEEDS = [0, 1, 2, 3, 4]
SHUFFLE_SEED = 0
CLASSIFIERS = {
    "qwen15_e_readout_lrm_lrmtrain1500_v1": {"role": "primary", "position": "readout", "labels": "true"},
    "qwen15_e_stated_letter_lrm_lrmtrain1500_v1": {"role": "secondary_exploratory", "position": "stated_letter",
                                                   "labels": "true"},
    "qwen15_e_full_mean_lrm_lrmtrain1500_v1": {"role": "secondary_exploratory", "position": "full_mean",
                                               "labels": "true"},
    "qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1": {"role": "negative_control", "position": "readout",
                                                           "labels": "shuffled_within_question"},
}
PRIMARY = "qwen15_e_readout_lrm_lrmtrain1500_v1"
CONTROL = "qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1"
POSITION_TEXT = {
    "readout": "hidden state at the forced ' (' token after the Kojima answer trigger (prompt + CoT + trigger + ' ('; "
               "the position that predicts the letter), lq_capture.py",
    "stated_letter": "hidden state at the CoT token holding the stated answer letter (last answer-pattern match whose "
                     "letter == row 'stated'; last CoT token if none), lq_capture.py",
    "full_mean": "mean over all CoT tokens (the original LTO latent; reproduces the saved generation latents), "
                 "lq_capture.py",
}
ENSEMBLE_RULE = ("score of a sample = mean over the seeds of that seed's rank of the sample among all scored samples "
                 "(lq_scale_analysis._rank01 = scipy rankdata / n); per question pick the highest-scored sample, ties "
                 "-> expectation over tied samples")


def code_files(model="qwen15"):
    fs = [os.path.abspath(__file__), SA.__file__, Q.__file__, os.path.join(REPO, "lto", "lto_analyze.py")]
    if model != "qwen15":
        fs.append(LM.__file__)
    return {os.path.relpath(p, REPO): p for p in fs}


def shuffle_perm(nq, seed=SHUFFLE_SEED):
    """capture-test control permutation (lq_scale_analysis.main_capture)."""
    rng_c = np.random.default_rng(10_000 + seed)
    return np.concatenate([i * SA.K + rng_c.permutation(SA.K) for i in range(nq)])


def sha_array(a):
    import hashlib
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


# ---------------------------------------------------------------------------- verification (also used by lq_dev_eval)
def verify_frozen(frozen_path):
    """Re-hash every file listed in FROZEN_DEV_P1.json. Returns (frozen dict, list of problems)."""
    fr = json.load(open(frozen_path))
    base = os.path.dirname(os.path.abspath(frozen_path))
    bad = []
    for name, ent in fr["classifiers"].items():
        d = os.path.join(base, name)
        on_disk = sorted(os.path.relpath(p, d) for p in glob.glob(os.path.join(d, "**"), recursive=True)
                         if os.path.isfile(p))
        if on_disk != sorted(ent["files"]):
            bad.append(f"{name}: files on disk {on_disk} != listed {sorted(ent['files'])}")
        for f, h in ent["files"].items():
            p = os.path.join(d, f)
            if not os.path.exists(p):
                bad.append(f"{name}/{f}: missing")
            elif Q.sha256_file(p) != h:
                bad.append(f"{name}/{f}: sha256 mismatch")
    return fr, bad


def load_classifier(cdir):
    """-> (manifest, config, mu, sd, {seed: model}). Models are SA.make_lrm modules in eval mode."""
    man = json.load(open(os.path.join(cdir, "manifest.json")))
    cfg = json.load(open(os.path.join(cdir, "config.json")))
    mu, sd, models = _load_parts(cdir, cfg)
    return man, cfg, mu, sd, models


def check_prereg_recipe(prereg_key, model):
    """the pre-registered recipe text matches the code (P1 as before; P2: identical recipe, plan unchanged since P1)."""
    p1 = json.load(open(LM.PREREG["P1"]))
    assert p1["training_data"]["plan_sha256"] == Q.sha256_file(Q.P_PLAN), "plan.json changed since the prereg"
    if prereg_key == "P1":
        assert "seeds 0-4" in p1["primary_classifier"]["ensemble"]
        return
    p2 = json.load(open(LM.PREREG["P2"]))
    pc = p2["primary_classifier"]
    assert "identical to P1" in pc and "5 seeds 0-4" in pc and LM.primary(model) in pc, pc
    assert ("d_model 128 heads 4 ff 256 layers 2 dropout 0.1 lr 1e-3 wd 0.01 bs 64 epochs 10" in pc
            and "per-(layer,dim) TRAIN standardisation" in pc and "position readout, all layers" in pc), pc
    llm = p2["llm"]
    assert llm["prompt_variant"] == "e" and llm["k"] == SA.K and llm["max_new"] == 768 and llm["fp32"], llm
    assert any(m_ in x for x in p2["models"] for m_ in (model,)), p2["models"]
    assert "SHUFFLED" in " ".join(p2["per_model_order"]) and "full_mean/lrm" in " ".join(p2["per_model_order"])


# ---------------------------------------------------------------------------- worker
def train_job(name, seed, xpath, y, epochs):
    import torch
    t0 = time.time()
    X = np.array(np.load(xpath, mmap_mode="r"))           # in-memory float32 copy (as fit_scorer's X[tr])
    m, mu, sd = SA.train_lrm(X, y, seed, epochs)
    assert m is not None, "single-class labels"
    sc = SA.predict_lrm(m, mu, sd, X)
    sdict = {k: v.detach().clone() for k, v in m.state_dict().items()}
    return {"name": name, "seed": seed, "state_dict": sdict, "mu": mu.astype(np.float32), "sd": sd.astype(np.float32),
            "train_scores": sc, "sec": time.time() - t0, "torch_threads": torch.get_num_threads()}


# ---------------------------------------------------------------------------- in-sample metrics
def in_sample(ctx, rows, y_used, qid, per_seed_scores):
    from sklearn.metrics import roc_auc_score
    out = {"per_seed": {}, "note": "IN-SAMPLE (training-set) metrics: optimistic by construction; not an estimate "
                                   "of generalisation. Labels = true correctness unless stated."}
    ranks = []
    for s, sc in per_seed_scores.items():
        pt = ctx.point(sc)
        pt["pooled_auc"] = float(roc_auc_score(ctx.C.ravel(), np.asarray(sc).reshape(ctx.nq, SA.K).ravel()))
        pt["within_auc_vs_labels_used"] = SA._within_auc_q(y_used, np.asarray(sc), qid)
        out["per_seed"][str(s)] = pt
        ranks.append(SA._rank01(sc))
    ens = np.mean(ranks, 0)
    pt = ctx.point(ens)
    pt["pooled_auc"] = float(roc_auc_score(ctx.C.ravel(), ens.reshape(ctx.nq, SA.K).ravel()))
    pt["within_auc_vs_labels_used"] = SA._within_auc_q(y_used, ens, qid)
    out["ensemble_rank_mean"] = pt
    out["baselines"] = {"majority_vote": float(ctx.mv.mean()), "random": float(ctx.rnd.mean()),
                        "oracle": float(ctx.orc.mean()), "acc": float(ctx.C.mean()), "n_mixed_q": int(ctx.mixed.sum())}
    return out


def readme(man):
    m = man
    ins = m["in_sample_metrics"]["ensemble_rank_mean"]
    L = [f"# {m['name']}", "",
         f"**Role:** {m['role']}{' (SMOKE TEST - NOT A REAL CLASSIFIER)' if m['smoke'] else ''}  ",
         f"**Pre-registration:** `{m['prereg']['path']}` (sha256 `{m['prereg']['sha256'][:16]}...`)  ",
         f"**Created:** {m['created']}", "",
         "## What it is", "",
         f"A {len(m['seeds'])}-model ensemble (seeds {m['seeds']}) of the CPU-sized LRM latent correctness classifier "
         f"of the LTO capture test, trained on {m.get('llm_key', 'qwen15')} ({m['llm']['model'].split('/')[-1]}) CoT "
         f"samples, prompt variant e, "
         f"k=4. It predicts whether a sample's forced-readout answer is correct from the model's hidden states.", "",
         f"- position: `{m['position']}` - {m['position_text']}",
         f"- layers: {m['layers']}; input [{m.get('input_shape', [28, 1536])[0]}, "
         f"{m.get('input_shape', [28, 1536])[1]}] per sample",
         f"- labels: {m['labels']['description']}",
         f"- model: {m['model_description']}",
         f"- standardisation: {m['standardisation']}",
         f"- ensemble rule: {m['ensemble_rule']}", "",
         "## Training data", "",
         f"- {m['training_data']['description']}",
         f"- {m['training_data']['n_q']} questions / {m['training_data']['n_samples']} samples, positive rate "
         f"{m['training_data']['positive_rate_labels_used']:.4f} (labels used)",
         f"- uids sha256 `{m['training_data']['uids_sha256'][:16]}...`, X sha256 `{m['training_data']['X_sha256'][:16]}"
         f"...`, labels-used sha256 `{m['training_data']['labels_used_sha256'][:16]}...`",
         f"- uses DEV or TEST: {m['training_data']['uses_dev_or_test']}", "",
         "## In-sample (training-set) metrics - optimistic, not generalisation", "",
         f"- ensemble within-question AUC {ins['within_auc']:.4f} (vs labels used {ins['within_auc_vs_labels_used']:.4f}), "
         f"pooled AUC {ins['pooled_auc']:.4f}, selection {100 * ins['select']:.2f}% vs MV "
         f"{100 * m['in_sample_metrics']['baselines']['majority_vote']:.2f}%", "",
         "## How to load", "", "```python",
         "import sys; sys.path.insert(0, 'lto_q'); import lq_train_classifiers as T",
         f"man, cfg, mu, sd, models = T.load_classifier('{m['dir']}')",
         "scores = {s: T.SA.predict_lrm(models[s], mu, sd, X) for s in models}   # X float32 [n, %d, %d]"
         % tuple(m.get("input_shape", [28, 1536])),
         "```", "",
         "## Files (sha256)", ""] + [f"- `{f}` `{h}`" for f, h in sorted(m["files"].items())] + [
         "", f"Integrity: every file is also listed in `../{m.get('frozen_file', 'FROZEN_DEV_P1.json')}`; lq_dev_eval.py "
         "verifies them before scoring."]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--smoke", action="store_true", help="tiny run to a scratch --out (flagged smoke in every file)")
    ap.add_argument("--epochs", type=int, default=SA.LRM_CFG["epochs"])
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--limit_q", type=int, default=None, help="smoke: first N training questions only")
    ap.add_argument("--n_jobs", type=int, default=20)
    ap.add_argument("--verify_only", action="store_true")
    ap.add_argument("--model", default="qwen15", choices=list(LM.ALL_MODELS))
    ap.add_argument("--prereg", default="P1", choices=sorted(LM.PREREG))
    ap.add_argument("--train_run", default=None, help="smoke only: scratch lrm_train generation run (partial ok)")
    ap.add_argument("--train_cap", default=None, help="smoke only: scratch capture of --train_run")
    a = ap.parse_args()
    MP = LM.paths(a.model, a.prereg)            # refuses model / prereg combinations the prereg does not cover
    classifiers = LM.names(a.model)
    primary, control = LM.primary(a.model), LM.control(a.model)
    frozen_name = MP["frozen_name"]
    p_prereg = MP["prereg"]
    if a.prereg == "P1":                        # P1 = the module constants (unchanged)
        assert (classifiers == CLASSIFIERS and primary == PRIMARY and control == CONTROL and frozen_name == FROZEN_NAME
                and MP["train_run"] == TRAIN_RUN and MP["train_cap"] == TRAIN_CAP and MP["dev_gen"] == DEV_GEN
                and MP["dev_cap"] == DEV_CAP and p_prereg == Q.P_PREREG and MP["classifiers"] == OUT)
    train_run = os.path.abspath(a.train_run or MP["train_run"])
    train_cap = os.path.abspath(a.train_cap or MP["train_cap"])
    custom_data = (train_run, train_cap) != (MP["train_run"], MP["train_cap"])
    out = os.path.abspath(a.out)
    official = out == OUT
    if official:
        assert not a.smoke and a.epochs == SA.LRM_CFG["epochs"] and a.seeds == len(SEEDS) and a.limit_q is None, \
            "the official classifiers use the pre-registered recipe only (smoke runs need a scratch --out)"
        assert not custom_data, "the official classifiers use the pre-registered training data only"
    else:
        assert a.smoke, "a non-default --out is only for --smoke runs"
        assert not out.startswith(os.path.abspath(Q.RES)), "smoke runs never write under results/lto_q"
    fpath = os.path.join(out, frozen_name)
    if a.verify_only or os.path.exists(fpath):
        if not os.path.exists(fpath):
            sys.exit(f"no {fpath}")
        fr, bad = verify_frozen(fpath)
        print(f"{fpath}: {len(fr['classifiers'])} classifiers, frozen {fr['frozen_at']}, "
              f"{sum(len(v['files']) for v in fr['classifiers'].values())} files")
        if bad:
            print("FROZEN VERIFY FAIL:\n  " + "\n  ".join(bad)); sys.exit(2)
        print("FROZEN VERIFY OK" + ("" if a.verify_only else " (already frozen: nothing retrained)"))
        return
    seeds = SEEDS[: a.seeds]
    names = list(classifiers)
    exists = [n for n in names if os.path.exists(os.path.join(out, n))]
    if exists:
        sys.exit(f"REFUSED: classifier dir(s) already exist without {frozen_name}: {exists}; never overwritten - "
                 "inspect / move them by hand")
    dev_exists = [p for p in (MP["dev_gen"], MP["dev_cap"]) if os.path.exists(p)]
    if dev_exists:
        sys.exit(f"REFUSED: DEV data already exists ({dev_exists}); the prereg requires the classifiers to be frozen "
                 "BEFORE DEV generation")
    check_prereg_recipe(a.prereg, a.model)
    for k_, v_ in (("d_model", 128), ("heads", 4), ("ff", 256), ("layers", 2), ("dropout", 0.1), ("lr", 1e-3),
                   ("wd", 1e-2), ("bs", 64), ("epochs", 10)):
        assert SA.LRM_CFG[k_] == v_, (k_, SA.LRM_CFG[k_], v_)      # prereg "scorer" text
    t0 = time.time()
    created = time.strftime("%F %T %Z")
    os.makedirs(out, exist_ok=True)

    # ---------------- data (exact capture-test loaders)
    rows, X0, gmeta, plan = SA.load_data(train_run, False, custom_data, a.model)
    assert gmeta["part"] == "pool" and gmeta["model"] == Q.models()[a.model]["id"], (gmeta["part"], gmeta["model"])
    positions = sorted({c["position"] for c in classifiers.values()})
    keep, Xp, cinfo = SA.load_capture(train_cap, rows, positions)
    if custom_data:                             # smoke on a tiny scratch run: whole run must be captured
        assert len(keep) == len(rows), (len(keep), len(rows))
    else:
        assert len(keep) == len(rows) == 6000, (len(keep), len(rows))
    n_layers, d_model_llm = Xp["readout"].shape[1:] if "readout" in Xp else next(iter(Xp.values())).shape[1:]
    A, B = Xp["full_mean"].astype(np.float64), X0.astype(np.float64)
    cosl = (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-30)
    parity = {"median_cos": float(np.median(np.median(cosl, 1))), "min_cos": float(cosl.min()),
              "frac_minlayer_gt_0.99": float((cosl.min(1) > 0.99).mean())}
    del A, B, X0, cosl
    if a.limit_q:
        n_keep = a.limit_q * SA.K
        rows = rows[:n_keep]
        Xp = {p_: v[:n_keep] for p_, v in Xp.items()}
    n, nq = len(rows), len(rows) // SA.K
    y = np.array([r["correct"] for r in rows], int)
    qid = np.repeat(np.arange(nq), SA.K)
    pi = shuffle_perm(nq)
    y_ctrl = y[np.argsort(pi)]
    assert all(sorted(y_ctrl[qid == q]) == sorted(y[qid == q]) for q in range(0, nq, 97)), "shuffle not within q"
    labels = {"true": y, "shuffled_within_question": y_ctrl}
    print(f"loaded {n} samples / {nq} q, acc {y.mean():.4f}, parity {parity}, control labels changed "
          f"{(y_ctrl != y).mean():.4f} ({time.time() - t0:.0f}s)", flush=True)
    b0 = SA.b0_info(a.model)
    assert all(r["uid"] in b0 and b0[r["uid"]]["gold"] == r["gold"] for r in rows), "B0 missing uid / gold mismatch"
    ctx = SA.Ctx(rows, b0, 10)
    uids = sorted({r["uid"] for r in rows})
    assert not set(uids) & (set(plan["dev"]) | set(plan["testsub"])), "DEV/TEST uid in training data"

    print("hashing inputs ...", flush=True)
    in_files = sorted(glob.glob(os.path.join(train_run, "*")) + glob.glob(os.path.join(train_cap, "*")))
    in_sha = {os.path.relpath(p, REPO): Q.sha256_file(p) for p in in_files if os.path.isfile(p)}
    in_sha[os.path.relpath(Q.P_PLAN, REPO)] = Q.sha256_file(Q.P_PLAN)
    in_sha[os.path.relpath(Q.P_SPLIT, REPO)] = Q.sha256_file(Q.P_SPLIT)
    in_sha[os.path.relpath(Q.P_GOLD_TRAIN, REPO)] = Q.sha256_file(Q.P_GOLD_TRAIN)
    x_sha = {p_: sha_array(Xp[p_]) for p_ in positions}
    code_sha = {k: Q.sha256_file(p) for k, p in code_files(a.model).items()}
    prereg_sha = Q.sha256_file(p_prereg)

    # ---------------- train (one process per (classifier, seed))
    mm = tempfile.mkdtemp(prefix="lq_cls_mm_", dir="/dev/shm" if os.path.isdir("/dev/shm") else out)
    try:
        xpaths = {}
        for p_ in positions:
            xpaths[p_] = os.path.join(mm, f"{p_}.npy")
            np.save(xpaths[p_], Xp[p_])
        jobs = [(nm, s) for nm in names for s in seeds]
        print(f"{len(jobs)} fits ({len(names)} classifiers x seeds {seeds}, {a.epochs} epochs) on "
              f"{min(a.n_jobs, len(jobs))} processes", flush=True)
        from joblib import Parallel, delayed
        res = Parallel(n_jobs=min(a.n_jobs, len(jobs)), verbose=5)(
            delayed(train_job)(nm, s, xpaths[classifiers[nm]["position"]], labels[classifiers[nm]["labels"]], a.epochs)
            for nm, s in jobs)
    finally:
        shutil.rmtree(mm, ignore_errors=True)
    t_fit = time.time() - t0
    print(f"fits done ({t_fit:.0f}s); max fit {max(r['sec'] for r in res):.0f}s", flush=True)

    # ---------------- save + label
    import torch
    by = {}
    for r in res:
        by.setdefault(r["name"], {})[r["seed"]] = r
    frozen = {"name": frozen_name[:-len(".json")],
              "prereg": {"path": os.path.relpath(p_prereg, REPO), "sha256": prereg_sha},
              "smoke": a.smoke, "created": created, "classifiers": {},
              "dev_data_absent_at_freeze": {os.path.relpath(p, REPO): not os.path.exists(p)
                                            for p in (MP["dev_gen"], MP["dev_cap"])},
              "code_sha256": code_sha, "primary": primary, "negative_control": control}
    if a.prereg != "P1":
        frozen.update(llm_key=a.model, llm=gmeta["model"], input_shape=[int(n_layers), int(d_model_llm)])
    for nm in names:
        spec = classifiers[nm]
        p_ = spec["position"]
        d_final = os.path.join(out, nm)
        d = d_final + f".tmp_{os.getpid()}"
        os.makedirs(d)
        mu, sd = by[nm][seeds[0]]["mu"], by[nm][seeds[0]]["sd"]
        for s in seeds:
            assert np.array_equal(by[nm][s]["mu"], mu) and np.array_equal(by[nm][s]["sd"], sd), "stats differ by seed"
            torch.save(by[nm][s]["state_dict"], os.path.join(d, f"model_seed{s}.pt"))
        np.savez(os.path.join(d, "standardiser.npz"), mu=mu, sd=sd)
        L_ = int(Xp[p_].shape[1])
        cfg = {"name": nm, "role": spec["role"], "position": p_, "layers": f"hidden_states[1..{L_}] (all {L_})",
               "input_dim": int(Xp[p_].shape[2]), "n_layers_in": int(Xp[p_].shape[1]),
               "lrm_cfg": dict(SA.LRM_CFG), "epochs": a.epochs, "seeds": seeds, "labels": spec["labels"],
               "shuffle_seed": SHUFFLE_SEED if spec["labels"] != "true" else None, "ensemble_rule": ENSEMBLE_RULE,
               "standardise": "x_std = (x - mu) / sd, mu / sd per (layer, dim) over all training samples; "
                              "sd = std + 1e-5 (stored)", "torch_threads": 1, "smoke": a.smoke}
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
        # reload from disk -> must reproduce the in-memory training scores exactly
        mu2, sd2, models = _load_parts(d, cfg)
        Xfull = Xp[p_]
        repro = {}
        for s in seeds:
            sc = SA.predict_lrm(models[s], mu2, sd2, Xfull)
            repro[s] = bool(np.array_equal(sc, by[nm][s]["train_scores"]))
        assert all(repro.values()), f"{nm}: reloaded model does not reproduce training scores {repro}"
        y_used = labels[spec["labels"]]
        np.savez(os.path.join(d, "train_scores.npz"), uid=np.array([r["uid"] for r in rows]),
                 k=np.array([r["k"] for r in rows]), labels_used=y_used, labels_true=y,
                 **{f"score_seed{s}": by[nm][s]["train_scores"] for s in seeds})
        ins = in_sample(ctx, rows, y_used, qid, {s: by[nm][s]["train_scores"] for s in seeds})
        lab_desc = ("true correctness of the forced-readout answer (row 'correct' = pred == gold, gold from the "
                    "TRAIN dataset item, cross-checked with gold_train.json at generation)") if spec["labels"] == "true" \
            else (f"NEGATIVE CONTROL: true correctness labels shuffled WITHIN each question (shuffle seed "
                  f"{SHUFFLE_SEED}): y_ctrl = y[argsort(pi)], pi = concat_i(i*4 + default_rng(10000+{SHUFFLE_SEED})"
                  ".permutation(4)) (same (latent, label) pairs as capture_test control_shuffle0); fraction of "
                  f"labels changed {(y_ctrl != y).mean():.4f}")
        man = {"name": nm, "role": spec["role"], "smoke": a.smoke, "created": created,
               **({} if a.prereg == "P1" else {"llm_key": a.model, "input_shape": [L_, int(Xp[p_].shape[2])],
                                               "frozen_file": frozen_name}),
               "dir": os.path.relpath(d_final, REPO) if official else d_final,
               "prereg": {"path": os.path.relpath(p_prereg, REPO), "sha256": prereg_sha},
               "llm": {"model": gmeta["model"], "revision": gmeta.get("revision"), "prompt_variant": "e", "k": SA.K,
                       "max_new": gmeta["max_new"], "dtype": "float32 (frozen, no fine-tuning)"},
               "position": p_, "position_text": POSITION_TEXT[p_], "layers": cfg["layers"],
               "model_description": f"lq_scale_analysis.make_lrm: linear {cfg['input_dim']} -> {SA.LRM_CFG['d_model']}, "
                                    f"sinusoidal positions over the {L_} layers, {SA.LRM_CFG['layers']}-layer Transformer "
                                    f"encoder ({SA.LRM_CFG['heads']} heads, FF {SA.LRM_CFG['ff']}, dropout "
                                    f"{SA.LRM_CFG['dropout']}), mean pool, 2-layer ReLU MLP -> 1 logit; BCE, AdamW lr "
                                    f"{SA.LRM_CFG['lr']} wd {SA.LRM_CFG['wd']}, batch {SA.LRM_CFG['bs']}, {a.epochs} "
                                    "epochs, torch.manual_seed(seed), 1 CPU thread (lq_scale_analysis.train_lrm)",
               "lrm_cfg": dict(SA.LRM_CFG), "epochs": a.epochs, "seeds": seeds,
               "standardisation": cfg["standardise"] + "; stored in standardiser.npz",
               "ensemble_rule": ENSEMBLE_RULE,
               "labels": {"kind": spec["labels"], "description": lab_desc,
                          "shuffle_seed": cfg["shuffle_seed"]},
               "training_data": {
                   "description": "plan.json lrm_train (TRAIN POOL questions) generations "
                                  f"{os.path.relpath(train_run, REPO)} + capture {os.path.relpath(train_cap, REPO)} "
                                  f"(position '{p_}'); loaded with lq_scale_analysis.load_data / load_capture; "
                                  "canonical order (uid, k); ALL samples used (no CV split)"
                                  + (f"; SMOKE: first {a.limit_q} questions only" if a.limit_q else "")
                                  + ("; SMOKE: tiny scratch data" if custom_data else ""),
                   "n_q": nq, "n_samples": n, "uids_sha256": Q.sha256_obj(uids),
                   "items_sha256": Q.sha256_obj(sorted(ctx.uids)),
                   "X_sha256": x_sha[p_] if not a.limit_q else sha_array(Xfull), "X_dtype": "float32 (from fp16 npz)",
                   "labels_used_sha256": sha_array(y_used), "labels_true_sha256": sha_array(y),
                   "positive_rate_labels_used": float(y_used.mean()), "uses_dev_or_test": False,
                   "capture_parity_full_mean_vs_saved": parity, "capture_stated_flags": cinfo["stated_flags"],
                   "input_files_sha256": in_sha},
               "code_sha256": code_sha,
               "refactor_check": "fit_lrm was split into train_lrm + predict_lrm (+ make_lrm); verified bit-exact "
                                 "against the pre-refactor fit_lrm on a real 400/200 fold (2 seeds) incl. a "
                                 "state_dict save/load round trip",
               "reload_reproduces_training_scores": {str(s): v for s, v in repro.items()},
               "fit_seconds": {str(s): round(by[nm][s]["sec"], 1) for s in seeds},
               "in_sample_metrics": ins,
               "environment": {"python": platform.python_version(), "torch": torch.__version__,
                               "numpy": np.__version__, "host": platform.node()}}
        if a.model == "qwen15" and nm.startswith("qwen15_e_readout") and spec["labels"] == "true":
            cap = json.load(open(os.path.join(SA.CAP_DIR, "report.json")))
            man["capture_test_reference_cv"] = {"report_sha256": Q.sha256_file(os.path.join(SA.CAP_DIR, "report.json")),
                                                "readout/lrm_within_auc": cap["scorers"]["readout/lrm"]["within_auc"],
                                                "readout/lrm_select_minus_mv": cap["scorers"]["readout/lrm"]["select_minus_mv"],
                                                "verdict": cap["verdict"]}
        files = {f: Q.sha256_file(os.path.join(d, f)) for f in sorted(os.listdir(d))}
        man["files"] = files                                  # every file except manifest.json / README.md
        json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1, default=float)
        open(os.path.join(d, "README.md"), "w").write(readme(man))
        all_files = {f: Q.sha256_file(os.path.join(d, f)) for f in sorted(os.listdir(d))}
        assert not os.path.exists(d_final), f"{d_final} appeared; refusing to overwrite"
        os.rename(d, d_final)
        frozen["classifiers"][nm] = {"role": spec["role"], "position": p_, "labels": spec["labels"], "seeds": seeds,
                                     "files": all_files}
        print(f"[saved] {d_final}: in-sample ensemble within-q AUC "
              f"{ins['ensemble_rank_mean']['within_auc']:.4f} (labels used "
              f"{ins['ensemble_rank_mean']['within_auc_vs_labels_used']:.4f})", flush=True)
    frozen["frozen_at"] = time.strftime("%F %T %Z")
    frozen["frozen_at_epoch"] = time.time()
    frozen["wall_s"] = time.time() - t0
    assert not os.path.exists(fpath)
    json.dump(frozen, open(fpath + ".tmp", "w"), indent=1)
    os.replace(fpath + ".tmp", fpath)
    _, bad = verify_frozen(fpath)
    assert not bad, bad
    print(f"FROZEN {fpath} sha256 {Q.sha256_file(fpath)} ({frozen['wall_s']:.0f}s)", flush=True)


def _load_parts(d, cfg):
    """mu, sd, models from a directory that has no manifest yet (pre-finalisation reload check)."""
    import torch
    st = np.load(os.path.join(d, "standardiser.npz"))
    models = {}
    for s in cfg["seeds"]:
        m = SA.make_lrm(cfg["input_dim"], cfg["lrm_cfg"])
        m.load_state_dict(torch.load(os.path.join(d, f"model_seed{s}.pt"), weights_only=True), strict=True)
        m.eval()
        models[s] = m
    return st["mu"], st["sd"], models


if __name__ == "__main__":
    main()
