"""P1 DEV test: score the DEV generations ONCE with the frozen classifiers of results/lto_q/LTO_PREREG_P1.json.
CPU only. Never opens gold_test.json (lq_common.guard_test_gold), never touches TEST.

  python lto_q/lq_dev_eval.py                       # official: writes results/lto_q/dev_test/report.{json,md}
  python lto_q/lq_dev_eval.py --test --run_dir <scratch gen run> --capture_dir <scratch capture> \
         --classifiers <scratch classifiers> --out <scratch>          # smoke on partial data (never official)

Steps (prereg section in brackets):
  1 integrity   [frozen_before_dev] re-hash every classifier file against <classifiers>/FROZEN_DEV_P1.json (any
                mismatch -> exit 4, nothing scored); FROZEN prereg sha256 == current prereg; freeze time < DEV generation
                start (official: hard requirement); FROZEN not a smoke freeze (official).
  2 data        DEV generation run (lq_generate --part dev: rows carry no gold). Gold for the DEV uids is taken from
                lq_common.load_gold_train() (DEV = split_v1 lora_dev, a subset of TRAIN; verified: every DEV uid is in
                gold_train, is part=train / lora_dev, and the gold equals the B0 file's gold and the dataset item's
                gold). correct = (forced-readout pred == gold), as in the TRAIN runs. Official: exactly the 953 plan dev
                uids x k=4.
  3 capture     lq_capture.py output for the DEV run (positions readout / stated_letter / full_mean), loaded with
                lq_scale_analysis.load_capture; [controls: capture parity] full_mean vs the saved generation latents:
                median per-sample median-layer cos > 0.999 and >= 95% of samples min-layer cos > 0.99, else STOP (exit 3).
  4 scoring     [ensemble] per classifier and seed: raw = predict_lrm(model, mu, sd, X_dev); rank among all DEV samples
                (lq_scale_analysis._rank01); score = mean over seeds of the ranks. [selection] top-scored sample per
                question, ties -> expectation (lq_scale_analysis.Ctx).
  5 metrics     [metrics] lq_scale_analysis.Ctx with question-level bootstrap (B = 2000, 95% percentile): within-q AUC
                (mixed questions), selection accuracy, selection - MV / - random / - CWV, pooled AUC; baselines random,
                MV, CWV, oracle, B0 direct (results/boost/qwen15/base/direct_trainx.pt); conf, mean_tok_lp, cot_len,
                b0_conf as sample scorers; secondaries and the shuffled-label negative control scored identically;
                per-seed point metrics; per-subset table (exploratory).
  6 leak check  [controls: leak check] counts of DEV uids / near-duplicate groups shared with lrm_train, with the demo
                questions used in the DEV prompts, and with the demos used in the lrm_train prompts. If any DEV question
                shares a group with lrm_train or a demo, the primary metrics are ALSO reported with those questions
                excluded (sensitivity row); the verdict stays on the full set.
  7 verdict     [rule] lq_scale_analysis.verdict on the primary ensemble (GO: within-q AUC >= 0.55 and selection - MV
                CI lower bound > 0; WEAK: AUC >= 0.55 otherwise; NO_GO: AUC < 0.55). Secondaries / per-subset / control
                cannot change it.
Writes <out>/report.json, report.md, dev_scores.npz. Official run refuses if <out>/report.json exists (scored once).

P2 (results/lto_q/LTO_PREREG_P2.json, qwen05 / qwen3, identical recipe):
  python lto_q/lq_dev_eval.py --model qwen05 --prereg P2    # -> results/lto_q/dev_test_qwen05/report.{json,md}
Per-model defaults (lq_models.paths): DEV run gen/<m>/dev_e_m768_k4, capture dev_test_<m>/capture_<m>_dev_e,
classifiers classifiers/<m>_e_* verified against classifiers/FROZEN_DEV_P2_<m>.json, B0 direct from
results/boost/<m>/base/direct_trainx.pt, leak check against gen/<m>/pool_e_m768_k4. Rule = P2 rule_per_model (same
thresholds as P1). The shuffled-label control is reported per the P2 control_interpretation_note as a
'between-question-only' reference (not expected at 0.5); primary - control within-q AUC is reported with a paired
question bootstrap. It does not change the verdict. No TRAIN-CV reference exists for P2 models (none is computed).
Defaults --model qwen15 --prereg P1 = the P1 run above.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, glob, json, sys, time
from collections import Counter
from datetime import datetime
import numpy as np

REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_common as Q                # noqa: E402
Q.guard_test_gold()
import lq_scale_analysis as SA       # noqa: E402
import lq_train_classifiers as T     # noqa: E402
import lq_models as LM               # noqa: E402

K = SA.K
OUT = os.path.join(Q.RES, "dev_test")
POSITIONS = ["readout", "stated_letter", "full_mean"]
SHORT = {"qwen15_e_readout_lrm_lrmtrain1500_v1": "readout/lrm (PRIMARY)",
         "qwen15_e_stated_letter_lrm_lrmtrain1500_v1": "stated_letter/lrm (secondary)",
         "qwen15_e_full_mean_lrm_lrmtrain1500_v1": "full_mean/lrm (secondary)",
         "qwen15_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1": "readout/lrm SHUFFLED labels (neg. control)"}
NONLAT = ["conf", "mean_tok_lp", "cot_len", "b0_conf"]
MODEL, PREREG_KEY, PRIMARY, CONTROL = "qwen15", "P1", T.PRIMARY, T.CONTROL     # set by main() (--model / --prereg)


def short_names(model):
    nm = LM.names(model)
    lab = {"readout": "readout/lrm", "stated_letter": "stated_letter/lrm", "full_mean": "full_mean/lrm"}
    out = {}
    for k_, v in nm.items():
        if v["role"] == "primary":
            out[k_] = "readout/lrm (PRIMARY)"
        elif v["role"] == "negative_control":
            out[k_] = "readout/lrm SHUFFLED labels (neg. control)"
        else:
            out[k_] = f"{lab[v['position']]} (secondary)"
    return out


assert short_names("qwen15") == SHORT


def load_dev(run_dir, plan, P, split, official, model="qwen15"):
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    assert meta["part"] == "dev" and meta["prompt_variant"] == "e" and meta["k"] == K and meta["max_new"] == 768, \
        (meta["part"], meta["prompt_variant"], meta["k"], meta["max_new"])
    assert LM.size_ok(model, meta["model"]) and abs(meta["temperature"] - 0.7) < 1e-12, (meta["model"], meta["temperature"])
    assert meta["model"] == Q.models()[model]["id"], (meta["model"], model)
    assert meta["plan_sha256"] == Q.sha256_file(Q.P_PLAN)
    rows, lat = [], []
    shards = sorted(glob.glob(os.path.join(run_dir, "shard_*.jsonl")))
    assert shards, f"no shards in {run_dir}"
    seen = {}
    for f in shards:                                      # same alignment checks as lq_scale_analysis.load_data
        base = f[:-len(".jsonl")]
        assert os.path.exists(base + ".json") and os.path.exists(base + ".lat.npy"), f"{base}: shard incomplete"
        rr = [json.loads(x) for x in open(f)]
        sj = json.load(open(base + ".json"))
        L = np.load(base + ".lat.npy", mmap_mode="r")
        assert L.shape[0] == len(rr) == sj["n_samples"] and list(L.shape) == list(sj["lat_shape"]), f
        assert sorted(r["lat_row"] for r in rr) == list(range(len(rr))), f"{f}: lat_row not a permutation"
        assert sorted({r["uid"] for r in rr}) == sorted(sj["uids"]), f"{f}: uids differ from shard json"
        for r in rr:
            assert r["uid"] not in seen or seen[r["uid"]] == f, f"uid {r['uid']} in two shards"
            seen[r["uid"]] = f
        X = np.asarray(L[[r["lat_row"] for r in rr]], dtype=np.float32)
        assert np.isfinite(X).all(), f"{f}: non-finite latents"
        lat.append(X)
        rows += rr
    X = np.concatenate(lat)
    cnt = Counter(r["uid"] for r in rows)
    assert all(c == K for c in cnt.values()), f"not {K} samples per uid: {Counter(cnt.values())}"
    ks = Counter((r["uid"], r["k"]) for r in rows)
    assert max(ks.values()) == 1 and all(r["k"] in range(K) for r in rows)
    uids = set(cnt)
    it = split["items"]
    assert uids <= set(plan["dev"]) and set(plan["dev"]) == set(P["dev"]), "uid outside plan dev"
    assert all(it[u]["lora_dev"] and it[u]["part"] == "train" for u in uids)
    assert not uids & (set(P["test"]) | set(plan["testsub"]) | set(P["pool"])), "TEST / POOL uid in the DEV run"
    complete = uids == set(plan["dev"])
    if official:
        assert complete, f"official DEV evaluation needs all {len(plan['dev'])} DEV uids, run has {len(uids)}"
    # gold: TRAIN gold loader (DEV = lora_dev subset of TRAIN)
    gt = Q.load_gold_train()
    miss = [u for u in uids if u not in gt]
    assert not miss, f"{len(miss)} DEV uids not in gold_train.json, e.g. {miss[:3]}"
    for r in rows:
        assert r["variant"] == "e" and isinstance(r["hit_cap"], bool)
        g = gt[r["uid"]]
        assert 0 <= g < len(r["labels"]), (r["uid"], g, r["labels"])
        gold = Q.LET[g]
        assert r["gold"] in (None, gold) and r["correct"] in (None, r["pred"] == gold), "row gold inconsistent"
        r["gold_in_row"] = r["gold"]
        r["gold"] = gold
        r["correct"] = bool(r["pred"] == gold)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["uid"], rows[i]["k"]))
    return [rows[i] for i in order], X[order], meta, complete


def dataset_gold_check(uids, split):
    """gold of the DEV items as loaded from the dataset (boost.extract.load_items, D-WS applied) vs gold_train."""
    Q.init_cells()
    items = Q.load_items_for(sorted(uids), split)
    gt = Q.load_gold_train()
    bad = [u for u in uids if items[u]["gold"] != gt[u]]
    return {"n": len(uids), "n_mismatch": len(bad), "examples": bad[:5]}


def leak_check(rows, plan, split, train_run):
    it = split["items"]
    dev = sorted({r["uid"] for r in rows})
    g = lambda us: {it[u]["group"] for u in us}               # noqa: E731
    lrm = set(plan["lrm_train"])
    demo_dev = {r["demo_uid"] for r in rows if r["demo_uid"]}
    train_rows_demo = set()
    for f in sorted(glob.glob(os.path.join(train_run, "shard_*.jsonl"))):
        for x in open(f):
            train_rows_demo.add(json.loads(x)["demo_uid"])
    train_rows_demo.discard("")
    gd = g(dev)
    res = {
        "n_dev_q": len(dev), "n_dev_groups": len(gd),
        "dev_uids_in_lrm_train": len(set(dev) & lrm), "dev_groups_in_lrm_train_groups": len(gd & g(lrm)),
        "n_demo_uids_in_dev_prompts": len(demo_dev),
        "dev_uids_in_dev_prompt_demos": len(set(dev) & demo_dev),
        "dev_groups_in_dev_prompt_demo_groups": len(gd & g(demo_dev)),
        "n_demo_uids_in_lrm_train_prompts": len(train_rows_demo),
        "dev_uids_in_lrm_train_prompt_demos": len(set(dev) & train_rows_demo),
        "dev_groups_in_lrm_train_prompt_demo_groups": len(gd & g(train_rows_demo)),
        "dev_uids_in_test_or_testsub": len(set(dev) & ({u for u in it if it[u]["part"] == "test"} | set(plan["testsub"]))),
        "info_dev_prompt_demos_that_are_lrm_train_questions": len(demo_dev & lrm),
        "info_note": "demos are TRAIN questions shown with their gold in the prompt; a DEV-prompt demo that is also an "
                     "lrm_train question is not a DEV leak (no DEV question / group is involved)",
        "demo_rows_match_plan": all(r["demo_uid"] == plan["demos"][r["uid"]][r["k"]] for r in rows),
    }
    bad_groups = g(lrm) | g(demo_dev) | g(train_rows_demo)
    excl = sorted(u for u in dev if it[u]["group"] in bad_groups)
    res["dev_q_sharing_a_group_with_lrm_train_or_demos"] = len(excl)
    res["excluded_uids_for_sensitivity"] = excl
    res["leak_free"] = (res["dev_uids_in_lrm_train"] == 0 and res["dev_groups_in_lrm_train_groups"] == 0 and
                        res["dev_uids_in_dev_prompt_demos"] == 0 and res["dev_groups_in_dev_prompt_demo_groups"] == 0
                        and res["dev_uids_in_lrm_train_prompt_demos"] == 0
                        and res["dev_groups_in_lrm_train_prompt_demo_groups"] == 0
                        and res["dev_uids_in_test_or_testsub"] == 0)
    return res


def main():
    global MODEL, PREREG_KEY, PRIMARY, CONTROL, SHORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen15", choices=list(LM.ALL_MODELS))
    ap.add_argument("--prereg", default="P1", choices=sorted(LM.PREREG))
    ap.add_argument("--run_dir", default=None, help="default: the model's DEV run (P1: %s)" % T.DEV_GEN)
    ap.add_argument("--capture_dir", default=None, help="default: the model's DEV capture (P1: %s)" % T.DEV_CAP)
    ap.add_argument("--classifiers", default=None, help="default: %s" % T.OUT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--test", action="store_true", help="smoke: partial data, smoke classifiers, never official")
    ap.add_argument("--skip_dataset_gold_check", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    MP = LM.paths(a.model, a.prereg)            # refuses model / prereg combinations the prereg does not cover
    MODEL, PREREG_KEY = a.model, a.prereg
    PRIMARY, CONTROL, SHORT = LM.primary(a.model), LM.control(a.model), short_names(a.model)
    if a.prereg == "P1":
        assert (MP["dev_gen"], MP["dev_cap"], MP["classifiers"], MP["dev_out"], MP["frozen_name"], MP["prereg"]) == \
            (T.DEV_GEN, T.DEV_CAP, T.OUT, OUT, T.FROZEN_NAME, Q.P_PREREG) and (PRIMARY, CONTROL) == (T.PRIMARY, T.CONTROL)
    run_dir, cap_dir, cls_dir = (os.path.abspath(x) for x in (a.run_dir or MP["dev_gen"], a.capture_dir or MP["dev_cap"],
                                                               a.classifiers or MP["classifiers"]))
    official = (not a.test and run_dir == MP["dev_gen"] and cap_dir == MP["dev_cap"] and cls_dir == MP["classifiers"]
                and a.boot == 2000 and not a.skip_dataset_gold_check)
    if not a.test:
        assert official, "non-default settings need --test (smoke, never official)"
    out_off = MP["dev_out"]
    out = os.path.abspath(a.out or (out_off if official else ""))
    assert a.out or official, "--test runs need an explicit --out"
    if not official:
        assert out != out_off and not out.startswith(os.path.abspath(Q.RES)), "smoke runs never write under results/lto_q"
    if official and os.path.exists(os.path.join(out, "report.json")):
        sys.exit(f"REFUSED: {out}/report.json exists; DEV is scored once (prereg eval_set.scored)")
    p_prereg = MP["prereg"]
    prereg = json.load(open(p_prereg))
    prereg_sha = Q.sha256_file(p_prereg)
    if a.prereg == "P1":
        rule = prereg["rule"]
        assert "2000" in prereg["metrics"]["ci"]
    else:
        rule = dict(prereg["rule_per_model"])
        rule.setdefault("note", "per model; across models: " + prereg["across_models_summary_rule"])
        mb = prereg["metrics_baselines_ci"]
        assert "identical to P1" in mb and "bootstrap 2000" in mb and "results/boost/<model>/base/direct_trainx.pt" in mb, mb
        r1 = json.load(open(LM.PREREG["P1"]))["rule"]
        assert all(r1[k_] == rule[k_] for k_ in ("GO_if", "WEAK_if", "NO_GO_if")), "P2 rule differs from P1"
    assert "primary within-q AUC >= 0.55" in rule["GO_if"] and "lower bound > 0" in rule["GO_if"], rule["GO_if"]
    assert "< 0.55" in rule["NO_GO_if"] and SA.AUC_MIN == 0.55, rule["NO_GO_if"]
    R = {"prereg": {"path": os.path.relpath(p_prereg, REPO), "sha256": prereg_sha, "rule": rule},
         "official": official, "test_mode": a.test, "run_dir": run_dir, "capture_dir": cap_dir, "classifiers_dir": cls_dir,
         "started": time.strftime("%F %T %Z")}
    if a.prereg != "P1":
        R.update(llm_key=a.model, prereg_key=a.prereg, out_dir=out,
                 b0_source=os.path.relpath(os.path.join(Q.RES_BOOST, a.model, "base", "direct_trainx.pt"), REPO))

    # ---------------- 1 integrity
    fpath = os.path.join(cls_dir, MP["frozen_name"])
    if not os.path.exists(fpath):
        print(f"REFUSED: no {fpath} (classifiers must be trained + frozen before DEV evaluation)"); sys.exit(4)
    fr, bad = T.verify_frozen(fpath)
    integ = {"frozen_file": fpath, "frozen_sha256": Q.sha256_file(fpath), "n_files_verified":
             sum(len(v["files"]) for v in fr["classifiers"].values()), "problems": bad, "frozen_at": fr["frozen_at"],
             "frozen_smoke": fr["smoke"], "frozen_prereg_sha256_matches": fr["prereg"]["sha256"] == prereg_sha,
             "classifiers": sorted(fr["classifiers"])}
    gmeta = json.load(open(os.path.join(run_dir, "meta.json")))
    gen_start = datetime.strptime(gmeta["started"], "%Y-%m-%d %H:%M:%S").timestamp()
    first_shard = min((os.path.getmtime(p) for p in glob.glob(os.path.join(run_dir, "shard_*"))), default=float("inf"))
    integ["dev_generation_started"] = gmeta["started"]
    integ["frozen_before_dev_generation"] = bool(fr["frozen_at_epoch"] < gen_start and fr["frozen_at_epoch"] < first_shard)
    integ["code_sha256_now_vs_frozen"] = {k: (Q.sha256_file(os.path.join(REPO, k)) == v) for k, v in fr["code_sha256"].items()}
    R["integrity"] = integ
    print(f"integrity: {integ['n_files_verified']} files, problems {len(bad)}, frozen before DEV gen "
          f"{integ['frozen_before_dev_generation']}, prereg sha match {integ['frozen_prereg_sha256_matches']}", flush=True)
    if bad:
        print("FROZEN VERIFY FAIL:\n  " + "\n  ".join(bad)); sys.exit(4)
    assert set(SHORT) == set(fr["classifiers"]), sorted(fr["classifiers"])
    assert fr["primary"] == PRIMARY and fr["negative_control"] == CONTROL, (fr["primary"], fr["negative_control"])
    if a.prereg != "P1":
        assert fr.get("llm_key") == a.model, fr.get("llm_key")
    if official:
        assert not fr["smoke"], "official evaluation with a smoke freeze"
        assert integ["frozen_prereg_sha256_matches"], "prereg changed since the classifiers were frozen"
        if not integ["frozen_before_dev_generation"]:
            print("ORDER VIOLATION: classifiers frozen after the DEV generation started"); sys.exit(4)

    # ---------------- 2 data
    plan = Q.load_plan(check=True)
    P = Q.parts()
    split = Q.load_split()
    rows, X0, meta, complete = load_dev(run_dir, plan, P, split, official, a.model)
    uids = sorted({r["uid"] for r in rows})
    b0 = SA.b0_info(a.model)
    assert all(u in b0 for u in uids), "B0 direct missing DEV uids"
    b0_gold_ok = all(b0[r["uid"]]["gold"] == r["gold"] for r in rows)
    assert b0_gold_ok, "B0 gold != gold_train gold for a DEV uid"
    gchk = {"source": "lq_common.load_gold_train() (results/boost/gold_train.json)", "dev_uids_in_gold_train": len(uids),
            "b0_gold_agrees": b0_gold_ok, "rows_had_gold": int(sum(r["gold_in_row"] is not None for r in rows))}
    if not a.skip_dataset_gold_check:
        gchk["dataset_items"] = dataset_gold_check(uids, split)
        assert gchk["dataset_items"]["n_mismatch"] == 0, gchk["dataset_items"]
    R["gold_check"] = gchk
    print(f"DEV: {len(rows)} samples / {len(uids)} q (complete {complete}), acc {np.mean([r['correct'] for r in rows]):.4f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ---------------- 3 capture + parity
    keep, Xp, cinfo = SA.load_capture(cap_dir, rows, POSITIONS)
    cap_complete = len(keep) == len(rows)
    if len(keep) < len(rows):
        assert not official, f"capture covers {len(keep)}/{len(rows)} samples"
        rows = [rows[i] for i in keep]
        X0 = X0[keep]
        uids = sorted({r["uid"] for r in rows})
    A, B = Xp["full_mean"].astype(np.float64), X0.astype(np.float64)
    cosl = (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-30)
    del A, B
    med = np.median(cosl, 1)
    parity = {"median_cos": float(np.median(med)), "min_cos": float(cosl.min()),
              "frac_minlayer_gt_0.99": float((cosl.min(1) > 0.99).mean())}
    parity["ok"] = bool(parity["median_cos"] > 0.999 and parity["frac_minlayer_gt_0.99"] >= 0.95)
    cmeta = json.load(open(os.path.join(cap_dir, "meta.json")))
    R["capture"] = {**{k: v for k, v in cinfo.items() if k != "shards"}, "parity_recheck": parity,
                    "cot_len_match_rate": cmeta.get("cot_len_match_rate"), "capture_meta_parity": cmeta.get("parity"),
                    "n_shards": len(cinfo["shards"])}
    print(f"capture parity {parity}", flush=True)
    n, nq = len(rows), len(rows) // K
    R.update(n_samples=n, n_q=nq, complete_dev=bool(complete and cap_complete), boot=a.boot,
             items_sha256=Q.sha256_obj(uids), model=meta["model"], variant="e", k=K, max_new=meta["max_new"])
    if not parity["ok"]:
        R["verdict"], R["verdict_reason"] = "STOPPED", "capture parity failed (prereg controls: 'else stop')"
        os.makedirs(out, exist_ok=True)
        json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
        print("PARITY FAIL: stopped"); sys.exit(3)

    # ---------------- 4 scoring with the frozen ensembles
    raw, ranks, scores = {}, {}, {}
    for nm in SHORT:
        man, cfg, mu, sd, models = T.load_classifier(os.path.join(cls_dir, nm))
        assert cfg["position"] in POSITIONS and man["name"] == nm == cfg["name"]
        assert cfg["lrm_cfg"] == SA.LRM_CFG, (cfg["lrm_cfg"], SA.LRM_CFG)
        if official:
            assert cfg["seeds"] == T.SEEDS and cfg["epochs"] == SA.LRM_CFG["epochs"] and not cfg["smoke"]
            assert man.get("llm", {}).get("model") == meta["model"], (man.get("llm"), meta["model"])
        Xd = Xp[cfg["position"]]
        assert Xd.shape[1:] == mu.shape[1:], (Xd.shape, mu.shape)
        raw[nm] = {s: SA.predict_lrm(models[s], mu, sd, Xd) for s in cfg["seeds"]}
        for s, v in raw[nm].items():      # rankdata would silently propagate / mis-rank NaN
            assert v.shape == (len(rows),) and np.isfinite(v).all(), f"{nm} seed {s}: non-finite DEV scores"
        ranks[nm] = {s: SA._rank01(v) for s, v in raw[nm].items()}
        scores[nm] = np.mean([ranks[nm][s] for s in cfg["seeds"]], 0)
        print(f"  scored {nm} ({len(cfg['seeds'])} seeds)", flush=True)
    scores["conf"] = np.array([r["conf"] for r in rows], float)
    scores["mean_tok_lp"] = np.array([r["mean_tok_lp"] for r in rows], float)
    scores["cot_len"] = np.array([r["cot_len"] for r in rows], float)
    scores["b0_conf"] = np.array([b0[r["uid"]]["conf"] for r in rows], float)
    nonfin = {k_: int((~np.isfinite(scores[k_])).sum()) for k_ in NONLAT}
    for k_ in NONLAT:                     # exploratory baselines: a NaN would crash roc_auc_score after the GPU run
        scores[k_] = np.where(np.isfinite(scores[k_]), scores[k_], -1e30)
    R["nonlatent_nonfinite_set_to_min"] = nonfin

    # ---------------- 5 metrics
    ctx = SA.Ctx(rows, b0, a.boot)
    stops = Counter(r["stop_reason"] for r in rows)
    cl = np.array([r["cot_len"] for r in rows])
    R["data"] = {"acc": float(ctx.C.mean()), "acc_ci": ctx.ci(ctx.C.mean(1)), "mixed_q": float(ctx.mixed.mean()),
                 "n_mixed_q": int(ctx.mixed.sum()), "all_correct_q": float((ctx.C.sum(1) == K).mean()),
                 "all_wrong_q": float((ctx.C.sum(1) == 0).mean()), "cot_len_median": float(np.median(cl)),
                 "stop_reason": {k: v / n for k, v in stops.items()},
                 "subset_counts": dict(Counter(ctx.subset.tolist()))}
    R["baselines"] = {"random": ctx.ci(ctx.rnd), "majority_vote": ctx.ci(ctx.mv), "conf_weighted_vote": ctx.ci(ctx.cwv),
                      "oracle": ctx.ci(ctx.orc), "b0_direct": ctx.ci(ctx.b0), "mv_minus_random": ctx.ci(ctx.mv - ctx.rnd),
                      "cwv_minus_mv": ctx.ci(ctx.cwv - ctx.mv)}
    R["scorers"] = {}
    for k_ in list(SHORT) + NONLAT:
        R["scorers"][k_] = ctx.metrics(scores[k_])
    R["per_seed"] = {nm: {str(s): ctx.point(ranks[nm][s]) for s in ranks[nm]} for nm in SHORT}
    R["per_subset"] = {k_: ctx.per_subset(scores[k_]) for k_ in list(SHORT) + ["conf"]}
    ctl = R["scorers"][CONTROL]["within_auc"]
    R["control_check"] = {"control_within_auc": ctl, "ci_contains_0.5": bool(ctl[1] <= 0.5 <= ctl[2]),
                          "expected": "~0.5 (prereg controls)"}
    if a.prereg == "P1":
        cap = json.load(open(os.path.join(SA.CAP_DIR, "report.json")))
        R["train_cv_reference"] = {"capture_test_report_sha256": Q.sha256_file(os.path.join(SA.CAP_DIR, "report.json")),
                                   "readout/lrm_within_auc": cap["scorers"]["readout/lrm"]["within_auc"],
                                   "readout/lrm_select_minus_mv": cap["scorers"]["readout/lrm"]["select_minus_mv"],
                                   "chosen_within_auc": cap["scorers"]["chosen"]["within_auc"], "verdict": cap["verdict"]}
    else:
        # P2 control_interpretation_note: between-question-only reference, not expected at 0.5; key comparisons are
        # primary vs MV (in the verdict) and primary vs this control (paired question bootstrap, same resamples)
        wq_p, sel_p = ctx.per_q(scores[PRIMARY])
        wq_c, sel_c = ctx.per_q(scores[CONTROL])
        R["control_check"] = {
            "control_within_auc": ctl, "ci_contains_0.5": bool(ctl[1] <= 0.5 <= ctl[2]),
            "expected": "NOT ~0.5: between-question-only reference (P2 control_interpretation_note; P1 qwen15 "
                        "control within-q AUC 0.595)",
            "interpretation_note": prereg["control_interpretation_note"],
            "primary_minus_control_within_auc": ctx.ci(wq_p - wq_c),
            "primary_minus_control_select": ctx.ci(sel_p - sel_c),
            "affects_verdict": False}
        R["train_cv_reference"] = None

    # ---------------- 6 leak check (+ sensitivity)
    lk = leak_check(rows, plan, split, MP["train_run"])
    R["leak_check"] = lk
    if lk["excluded_uids_for_sensitivity"]:
        ex = set(lk["excluded_uids_for_sensitivity"])
        ii = np.array([r["uid"] not in ex for r in rows])
        sub_rows = [r for r, m in zip(rows, ii) if m]
        R["sensitivity_excluding_shared_groups"] = {
            "n_q_excluded": len(ex), "n_q": len(sub_rows) // K,
            "primary": SA.Ctx(sub_rows, b0, a.boot).metrics(scores[PRIMARY][ii]) if sub_rows else None,
            "note": "sensitivity only; the verdict is on the full DEV set as pre-registered"}
    else:
        R["sensitivity_excluding_shared_groups"] = {"n_q_excluded": 0, "note": "no DEV question shares a near-duplicate "
                                                    "group with lrm_train or any demo: no sensitivity row needed"}

    # ---------------- 7 verdict
    v, why = SA.verdict(R["scorers"][PRIMARY])
    if not official:
        why += " [NOT the official DEV test: smoke / partial data]"
    R["verdict"], R["verdict_reason"] = v, why
    R["wall_s"] = time.time() - t0
    R["finished"] = time.strftime("%F %T %Z")
    R["code_sha256"] = {os.path.relpath(p, REPO): Q.sha256_file(p) for p in
                        [os.path.abspath(__file__), T.__file__, SA.__file__, Q.__file__]
                        + ([] if a.prereg == "P1" else [LM.__file__])}
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "dev_scores.npz"), uid=np.array([r["uid"] for r in rows]),
                        k=np.array([r["k"] for r in rows]), correct=ctx.C.ravel().astype(int),
                        **{f"{nm}__score": scores[nm] for nm in SHORT},
                        **{f"{nm}__raw_seed{s}": raw[nm][s] for nm in SHORT for s in raw[nm]},
                        **{k_: scores[k_] for k_ in NONLAT})
    json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1, default=float)
    md = render(R)
    open(os.path.join(out, "report.md"), "w").write(md)
    print(md)
    print(f"VERDICT: {v}" + ("" if official else "  (not official)"))


def render(R):
    ci, p, a3 = SA.ci, SA.p, SA.a3
    S, Bl, D = R["scorers"], R["baselines"], R["data"]
    pr = S[PRIMARY]
    I, lk = R["integrity"], R["leak_check"]
    p2 = PREREG_KEY != "P1"
    ffile = os.path.basename(I["frozen_file"])
    L = [f"# {PREREG_KEY} DEV test: frozen readout classifier on unseen DEV questions ({MODEL}"
         + (f" = {LM.LONG[MODEL]}" if p2 else "") + ", variant e, k=4)", "",
         f"**VERDICT: {R['verdict']}** - {R['verdict_reason']}", "",
         f"Rule (`{R['prereg']['path']}`, sha256 `{R['prereg']['sha256'][:16]}...`, written before any DEV generation): "
         f"GO if {R['prereg']['rule']['GO_if']}; WEAK if {R['prereg']['rule']['WEAK_if']}; NO_GO if "
         f"{R['prereg']['rule']['NO_GO_if']}. {R['prereg']['rule']['note']}.", "",
         f"Data: `{os.path.relpath(R['run_dir'], REPO)}` + capture `{os.path.relpath(R['capture_dir'], REPO)}`; "
         f"{R['n_samples']} samples / {R['n_q']} DEV questions ({D['n_mixed_q']} with mixed correctness); stage-2 "
         f"accuracy {ci(D['acc_ci'])}%; all correct {p(D['all_correct_q'])}%, all wrong {p(D['all_wrong_q'])}%; CoT "
         f"median {D['cot_len_median']:.0f} tokens; stop reasons " +
         ", ".join(f"{k} {p(v)}%" for k, v in sorted(D["stop_reason"].items())) + ".", "",
         f"Integrity: {I['n_files_verified']} classifier files re-hashed against `{ffile}` (frozen "
         f"{I['frozen_at']}): {'OK' if not I['problems'] else 'FAIL'}; frozen before DEV generation started "
         f"({I['dev_generation_started']}): {I['frozen_before_dev_generation']}; prereg unchanged since freeze: "
         f"{I['frozen_prereg_sha256_matches']}; classifier code unchanged since freeze: "
         f"{all(I['code_sha256_now_vs_frozen'].values())} {I['code_sha256_now_vs_frozen']}. Capture parity (full_mean vs saved latents): median cos "
         f"{R['capture']['parity_recheck']['median_cos']:.6f}, min-layer cos > 0.99 for "
         f"{p(R['capture']['parity_recheck']['frac_minlayer_gt_0.99'])}% -> {'OK' if R['capture']['parity_recheck']['ok'] else 'FAIL'}. "
         f"Gold: {R['gold_check']['source']}, agrees with B0 gold: {R['gold_check']['b0_gold_agrees']}"
         + (f", dataset items mismatches: {R['gold_check']['dataset_items']['n_mismatch']}"
            if "dataset_items" in R["gold_check"] else "") + ".", "",
         f"## Primary: {PRIMARY} ({len(R['per_seed'][PRIMARY])}-seed rank-mean ensemble, "
         "frozen)", "",
         f"- within-question AUC: **{ci(pr['within_auc'], False)}** over {pr['n_mixed_q']} mixed questions (threshold 0.55)",
         f"- selection accuracy {ci(pr['select'])}%; selection - MV **{ci(pr['select_minus_mv'], True, True)} pts**; "
         f"selection - random {ci(pr['select_minus_random'], True, True)} pts; selection - CWV "
         f"{ci(pr['select_minus_cwv'], True, True)} pts",
         f"- pooled AUC {ci(pr['pooled_auc'], False)}"]
    if R.get("train_cv_reference"):
        L += [f"- TRAIN-CV reference (capture test, readout/lrm): within-q AUC "
              f"{ci(R['train_cv_reference']['readout/lrm_within_auc'], False)}, selection - MV "
              f"{ci(R['train_cv_reference']['readout/lrm_select_minus_mv'], True, True)} pts"]
    else:
        L += ["- TRAIN-CV reference: none for P2 models (no capture-test CV was run; not part of the P2 prereg)"]
    if p2:
        L += [f"- B0 direct baseline from `{R['b0_source']}` (reported alongside; the prereg's known risk: a GO for "
              "selection vs MV does not imply beating B0 direct)"]
    L += ["",
         "## Baselines (question level, %)", "",
         "| random | MV | CWV | oracle | B0 direct | MV - random pts | CWV - MV pts |", "|---|---|---|---|---|---|---|",
         f"| {ci(Bl['random'])} | {ci(Bl['majority_vote'])} | {ci(Bl['conf_weighted_vote'])} | {ci(Bl['oracle'])} | "
         f"{ci(Bl['b0_direct'])} | {ci(Bl['mv_minus_random'], True, True)} | {ci(Bl['cwv_minus_mv'], True, True)} |", "",
         "## All scorers (primary, secondaries / control / non-latent are exploratory)", "",
         "| scorer | within-q AUC [CI] | select % [CI] | select - MV pts [CI] | select - random pts [CI] | pooled AUC [CI] |",
         "|---|---|---|---|---|---|"]
    for k_, m in S.items():
        L.append(f"| {SHORT.get(k_, k_)} | {ci(m['within_auc'], False)} | {ci(m['select'])} | "
                 f"{ci(m['select_minus_mv'], True, True)} | {ci(m['select_minus_random'], True, True)} | "
                 f"{ci(m['pooled_auc'], False)} |")
    c = R["control_check"]
    if p2:
        L += ["", f"**Between-question-only reference** (readout/lrm trained with labels shuffled within question; P2 "
              f"control_interpretation_note: it keeps between-question / difficulty information, so it is NOT expected "
              f"at 0.5 - P1 qwen15 gave 0.595 - and it does not change the verdict): within-q AUC "
              f"{ci(c['control_within_auc'], False)}. Primary - control (paired question bootstrap): within-q AUC "
              f"{ci(c['primary_minus_control_within_auc'], False, True)}, selection "
              f"{ci(c['primary_minus_control_select'], True, True)} pts.", ""]
    else:
        L += ["", f"**Negative control** (labels shuffled within question at training): within-q AUC "
              f"{ci(c['control_within_auc'], False)}; CI contains 0.5: {c['ci_contains_0.5']}"
              + ("" if c["ci_contains_0.5"] else " **(control deviates from 0.5 - interpret the primary with care)**"), ""]
    L += ["b0_conf is constant within a question (within-q AUC 0.5, selection = random by construction).", "",
          "## Leak check", "",
          "| check | count |", "|---|---|"]
    for k_ in ["n_dev_q", "n_dev_groups", "dev_uids_in_lrm_train", "dev_groups_in_lrm_train_groups",
               "n_demo_uids_in_dev_prompts", "dev_uids_in_dev_prompt_demos", "dev_groups_in_dev_prompt_demo_groups",
               "n_demo_uids_in_lrm_train_prompts", "dev_uids_in_lrm_train_prompt_demos",
               "dev_groups_in_lrm_train_prompt_demo_groups", "dev_uids_in_test_or_testsub",
               "dev_q_sharing_a_group_with_lrm_train_or_demos", "info_dev_prompt_demos_that_are_lrm_train_questions"]:
        L.append(f"| {k_} | {lk[k_]} |")
    L += ["", f"Leak free: **{lk['leak_free']}**; DEV prompt demos match plan: {lk['demo_rows_match_plan']}. "
          f"{lk['info_note']}.", ""]
    se = R["sensitivity_excluding_shared_groups"]
    if se.get("primary"):
        m = se["primary"]
        L += [f"Sensitivity (exploratory; verdict stays on the full set): excluding {se['n_q_excluded']} DEV questions "
              f"that share a near-duplicate group with lrm_train / demos -> {se['n_q']} questions: within-q AUC "
              f"{ci(m['within_auc'], False)}, selection - MV {ci(m['select_minus_mv'], True, True)} pts.", ""]
    else:
        L += [f"Sensitivity row: {se['note']}.", ""]
    L += ["## Seed robustness (each seed's rank alone; point estimates)", "",
          "| classifier | within-q AUC per seed | select - MV pts per seed |", "|---|---|---|"]
    for nm, ps in R["per_seed"].items():
        L.append(f"| {SHORT[nm]} | " + ", ".join(a3(x["within_auc"]) for x in ps.values()) + " | " +
                 ", ".join("%+.1f" % (100 * x["select_minus_mv"]) for x in ps.values()) + " |")
    L += ["", "## Per subset (exploratory)", "",
          "| subset | n q | mixed q | " + " | ".join(f"{SHORT.get(k_, k_)} wq-AUC" for k_ in R["per_subset"]) +
          " | primary select - MV pts |", "|---|---|---|" + "---|" * (len(R["per_subset"]) + 1)]
    for sub in sorted(R["per_subset"][PRIMARY]):
        f0 = R["per_subset"][PRIMARY][sub]
        L.append(f"| {sub} | {f0['n_q']} | {f0['n_mixed_q']} | " +
                 " | ".join(ci(R["per_subset"][k_][sub]["within_auc"], False) for k_ in R["per_subset"]) +
                 f" | {ci(f0['select_minus_mv'], True, True)} |")
    L += ["", "## Notes", "",
          "- Scores: per classifier and seed, the frozen model's logit on every DEV sample is ranked among all DEV "
          "samples; the ensemble score is the mean rank over seeds (prereg). Selection = top-scored of the 4 samples "
          "(ties: expectation). MV / CWV ties: expectation over tied letters. Within-q AUC = pairwise AUC averaged "
          "over questions with mixed correctness. CIs: question-level bootstrap (lq_scale_analysis.Ctx, "
          f"B = {R.get('boot', 2000)}, rng 12345; per-subset rng 7).",
          "- Correctness = forced-readout letter == gold (gold from gold_train.json; DEV = lora_dev subset of TRAIN).",
          f"- Wall time {R['wall_s'] / 60:.1f} min."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
