"""LTO capture comparison: re-read the scale-test samples' hidden states at several positions (forward only, no
generation). Implements the data side of results/lto_q/capture_test/RULE.json.

  python lto_q/lq_capture.py [--run_dir results/lto_q/gen/qwen15/pool_e_m768_k4]
                             [--out results/lto_q/capture_test/qwen15_pool_e] [--limit N] [--fwd_budget 12000]
  DEV (P1, results/lto_q/LTO_PREREG_P1.json; needs that file): a run with meta part == "dev", e.g.
  python lto_q/lq_capture.py --run_dir results/lto_q/gen/qwen15/dev_e_m768_k4 --out results/lto_q/dev_test/capture_qwen15_dev_e
  (positions / forward / parity identical; only the uid membership checks differ: DEV uids must be plan["dev"]).
  P2 (results/lto_q/LTO_PREREG_P2.json; qwen05 / qwen3, identical recipe; defaults from lq_models.paths):
  python lto_q/lq_capture.py --model qwen05 --prereg P2      # gen/qwen05/pool_e_m768_k4 -> capture_test/qwen05_pool_e
  python lto_q/lq_capture.py --model qwen05 --prereg P2 --run_dir results/lto_q/gen/qwen05/dev_e_m768_k4 \
         --out results/lto_q/dev_test_qwen05/capture_qwen05_dev_e
  --model defaults to qwen15 and --prereg to P1 (P1 behaviour unchanged). Layers / width come from the model config
  (qwen05 24 x 896, qwen15 28 x 1536, qwen3 36 x 2048).

For every sample (row) of the scale-test run:
  prompt ids   rebuilt with lq_generate.cot_prompt_ids (variant e, the row's demo_uid = plan demos[uid][k]); asserted
               len == prompt_len.
  CoT ids      the generated ids are not stored; recovered by re-tokenising the row text (no special tokens). The
               generation pooled gen minus a trailing EOS (stop token included, EOS excluded) and the text was decoded
               with skip_special_tokens=True, so the re-tokenised text is the pooled CoT whenever BPE round-trips.
               len == cot_len is checked and the match rate reported (mismatches are kept, flagged).
  forward      prompt + cot + Kojima trigger + ' (' (exactly the lq_generate.score_batch sequence), right-padded, fp32.
  positions    hidden_states[1..L] (L = 28, d = 1536) at
                 full_mean     mean over all CoT tokens (score_batch masking; empty CoT -> the last prompt token)
                 last_tok      last CoT token
                 last32_mean   mean over the last 32 CoT tokens (all if shorter)
                 stated_letter the token holding the stated answer letter (last answer-pattern match in the text whose
                               letter == row 'stated'); last CoT token if none (flagged)
                 readout       the final ' (' position (predicts the letter)
  parity       full_mean vs the saved lat.npy row: cosine per layer. Required: median (over samples) of the per-sample
               median-layer cosine > 0.999 and >= 95% of samples with min-layer cosine > 0.99; otherwise the script
               stops (exit 2) after writing the failing shard's stats (no npz for that shard).
Output per shard: <out>/shard_00X.npz (arrays per position [N, L, d] fp16 in jsonl row order, plus uid, k, lat_row,
cot_len_ok, stated_flag, stated_pos, parity cosines) and shard_00X.json (stats); <out>/meta.json. Resumable per shard.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lq_common as Q            # noqa: E402
import lq_generate as LG         # noqa: E402
import lq_models as LM           # noqa: E402

POSITIONS = ["full_mean", "last_tok", "last32_mean", "stated_letter", "readout"]
LAST_N = 32
DEFAULT_RUN = os.path.join(Q.RES, "gen", "qwen15", "pool_e_m768_k4")
DEFAULT_OUT = os.path.join(Q.RES, "capture_test", "qwen15_pool_e")
DEV_OUT = os.path.join(Q.RES, "dev_test", "capture_qwen15_dev_e")      # P1 DEV test (LTO_PREREG_P1.json)
PAR_MED, PAR_MIN, PAR_FRAC = 0.999, 0.99, 0.95


def stated_char(text, labels, stated):
    """char index of the stated letter: last answer-pattern match whose letter == stated; None if not found."""
    if not stated:
        return None
    best = None
    for m in LG.answer_regex(labels, allow_end=True).finditer(text):
        gi = 1 if m.group(1) else 2
        if m.group(gi) == stated:
            best = m.start(gi)
    return best


def prep_row(tok, row, items, plan, trig_cache, C):
    E_LET = Q.LET
    ex = items[row["uid"]]
    du = row["demo_uid"]
    assert du == plan["demos"][row["uid"]][row["k"]], (row["uid"], row["k"], du)
    dex = items[du]
    p_ids = LG.cot_prompt_ids(tok, ex, dex, E_LET[dex["gold"]], row["variant"])
    assert len(p_ids) == row["prompt_len"], (row["uid"], row["k"], len(p_ids), row["prompt_len"])
    labels = ex["labels"]
    assert "".join(labels) == row["labels"]
    enc = tok(row["text"], add_special_tokens=False, return_offsets_mapping=True)
    cot = list(enc.input_ids)
    offs = enc.offset_mapping
    key = labels[-1]
    if key not in trig_cache:
        trig_cache[key] = tok(C["_trigger"](labels), add_special_tokens=False).input_ids
    trig = trig_cache[key]
    Pn, n = len(p_ids), len(cot)
    # stated-letter token
    ci = stated_char(row["text"], labels, row["stated"])
    flag, st = "ok", None
    if row["stated"] is None:
        flag = "no_stated"
    elif ci is None:
        flag = "no_match"
    else:
        for t, (a, b) in enumerate(offs):
            if a <= ci < b:
                st = t
                break
        if st is None:
            flag = "no_token"
        elif row["stated"] not in tok.decode([cot[st]]):
            flag, st = "token_mismatch", None
    if n == 0:
        flag = flag if flag != "ok" else "empty_cot"
        st = None
    if st is None:
        st_abs = Pn + n - 1 if n else Pn - 1
    else:
        st_abs = Pn + st
    return {"ids": p_ids + cot + trig, "Pn": Pn, "n": n, "cot_len_ok": n == row["cot_len"],
            "stated_flag": flag, "stated_pos": st_abs, "stated_tok": tok.decode([cot[st]]) if st is not None else None}


def capture_batch(model, reader, seqs):
    """One right-padded forward on ids + ' ('. Returns dict position -> [B, L, d] float16 numpy."""
    import torch
    dev = model.device
    full = [s["ids"] + reader.paren for s in seqs]
    S = max(len(f) for f in full)
    B = len(full)
    ids = torch.full((B, S), reader.tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((B, S), dtype=torch.long)
    for i, f in enumerate(full):
        ids[i, :len(f)] = torch.tensor(f); att[i, :len(f)] = 1
    Mf = torch.zeros(B, S, device=dev, dtype=torch.float32)
    Ml = torch.zeros(B, S, device=dev, dtype=torch.float32)
    last, stp, rd = [], [], []
    for i, s in enumerate(seqs):
        a, b = s["Pn"], s["Pn"] + s["n"]
        if b <= a:                                   # same convention as score_batch
            a, b = a - 1, a
        Mf[i, a:b] = 1.0 / (b - a)
        la = max(a, b - LAST_N)
        Ml[i, la:b] = 1.0 / (b - la)
        last.append(b - 1); stp.append(s["stated_pos"]); rd.append(len(full[i]) - 1)
    ar = torch.arange(B, device=dev)
    last, stp, rd = (torch.tensor(x, device=dev) for x in (last, stp, rd))
    with torch.inference_mode():
        out = model.model(input_ids=ids.to(dev), attention_mask=att.to(dev), output_hidden_states=True)
        hs = out.hidden_states[1:]
        res = {"full_mean": torch.stack([torch.einsum("bs,bsd->bd", Mf, h.float()) for h in hs], 1),
               "last32_mean": torch.stack([torch.einsum("bs,bsd->bd", Ml, h.float()) for h in hs], 1),
               "last_tok": torch.stack([h[ar, last] for h in hs], 1),
               "stated_letter": torch.stack([h[ar, stp] for h in hs], 1),
               "readout": torch.stack([h[ar, rd] for h in hs], 1)}
        res = {k: v.half().cpu().numpy() for k, v in res.items()}
    del out, hs
    return res


def cos_layers(A, B):
    """A, B: [N, L, d] -> [N, L] cosine (float64)."""
    A = A.astype(np.float64); B = B.astype(np.float64)
    num = (A * B).sum(-1)
    den = np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1) + 1e-30
    return num / den


def parity_stats(cos):
    med_layer = np.median(cos, 1)
    mn = cos.min(1)
    return {"n": int(len(cos)), "median_cos": float(np.median(med_layer)), "mean_cos": float(cos.mean()),
            "min_cos": float(cos.min()), "frac_minlayer_gt_0.99": float((mn > PAR_MIN).mean()),
            "p01_minlayer": float(np.percentile(mn, 1)),
            "ok": bool(np.median(med_layer) > PAR_MED and (mn > PAR_MIN).mean() >= PAR_FRAC)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen15", choices=list(LM.ALL_MODELS))
    ap.add_argument("--prereg", default="P1", choices=sorted(LM.PREREG))
    ap.add_argument("--run_dir", default=None, help="default: <model> lrm_train run (P1: %s)" % DEFAULT_RUN)
    ap.add_argument("--out", default=None, help="default: <model> TRAIN capture dir (P1: %s)" % DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N rows (jsonl order) of the run in total")
    ap.add_argument("--fwd_budget", type=int, default=12000)
    ap.add_argument("--max_bs", type=int, default=64)
    a = ap.parse_args(argv)
    Q.guard_test_gold()
    MP = LM.paths(a.model, a.prereg)                 # refuses model / prereg combinations the prereg does not cover
    if a.prereg == "P1":
        assert MP["train_run"] == DEFAULT_RUN and MP["train_cap"] == DEFAULT_OUT and MP["dev_cap"] == DEV_OUT
    import torch
    run_dir = os.path.abspath(a.run_dir or MP["train_run"])
    out = os.path.abspath(a.out or MP["train_cap"])
    official_outs = {os.path.abspath(x) for x in (DEFAULT_OUT, DEV_OUT)}
    for m_ in LM.ALL_MODELS:
        for pr_ in LM.PREREG:
            if m_ in LM.PREREG_MODELS[pr_]:
                official_outs |= {os.path.abspath(LM.paths(m_, pr_)[x]) for x in ("train_cap", "dev_cap")}
    if a.limit is not None:
        assert out not in official_outs, "--limit runs need a scratch --out"
    gmeta = json.load(open(os.path.join(run_dir, "meta.json")))
    assert gmeta["prompt_variant"] == "e" and gmeta["part"] in ("pool", "dev"), (gmeta["prompt_variant"], gmeta["part"])
    is_dev = gmeta["part"] == "dev"
    p_prereg = MP["prereg"]
    if is_dev:
        assert os.path.exists(p_prereg), f"DEV capture needs {p_prereg}"
    if a.prereg != "P1":
        # P2: under results/lto_q only this model's own run / capture paths (never another model's / P1's dirs);
        # the official DEV capture only after this model's classifiers are frozen (prereg per_model_order 3 -> 4)
        res_ = os.path.abspath(Q.RES) + os.sep
        exp_run, exp_out = (MP["dev_gen"], MP["dev_cap"]) if is_dev else (MP["train_run"], MP["train_cap"])
        if run_dir.startswith(res_):
            assert run_dir == os.path.abspath(exp_run), f"--run_dir {run_dir} is not the {a.model} run {exp_run}"
        if out.startswith(res_):
            assert out == os.path.abspath(exp_out), f"--out {out} is not the {a.model} capture dir {exp_out}"
        if is_dev and out == os.path.abspath(MP["dev_cap"]):
            fz = os.path.join(MP["classifiers"], MP["frozen_name"])
            assert os.path.exists(fz), f"REFUSED: official {a.model} DEV capture before the freeze ({fz} missing)"
    os.makedirs(out, exist_ok=True)
    plan = Q.load_plan(check=True)
    P = Q.parts()
    shards = sorted(f[:-len(".jsonl")] for f in os.listdir(run_dir) if f.startswith("shard_") and f.endswith(".jsonl"))
    rows_by = {}
    for sh in shards:
        rows_by[sh] = [json.loads(x) for x in open(os.path.join(run_dir, sh + ".jsonl"))]
    uids = sorted({r["uid"] for rr in rows_by.values() for r in rr})
    if is_dev:
        bad = set(uids) & (set(P["test"]) | set(plan["testsub"]) | set(P["pool"]) | set(plan["lrm_train"]))
        assert not bad, "TEST / POOL uid in the DEV run"
        assert set(uids) <= set(plan["dev"]) and set(plan["dev"]) == set(P["dev"]), "uid outside plan dev"
    else:
        bad = set(uids) & (set(P["dev"]) | set(P["test"]) | set(plan["dev"]) | set(plan["testsub"]))
        assert not bad, "DEV/TEST uid in the run"
        assert set(uids) <= set(plan["lrm_train"]), "uid outside plan lrm_train"
    demo_uids = sorted({r["demo_uid"] for rr in rows_by.values() for r in rr})
    C = Q.init_cells()
    import lto_generate as G
    import extract as E
    spec = E.MODELS[a.model]
    assert gmeta["model"] == spec["id"] and gmeta["revision"] == spec["rev"], (gmeta["model"], spec)
    split = Q.load_split()
    items = Q.load_items_for(list(dict.fromkeys(uids + demo_uids)), split)
    gold_train = Q.load_gold_train()
    for d in demo_uids:
        assert items[d]["gold"] >= 0 and items[d]["gold"] == gold_train[d], f"demo gold mismatch {d}"
    tok, model = E.load_model(a.model)
    assert model.config._attn_implementation == gmeta["attn"]
    reader = G.LetterReader(tok)
    L, d = model.config.num_hidden_layers, model.config.hidden_size
    rule_p = p_prereg if (is_dev or a.prereg != "P1") else os.path.join(Q.RES, "capture_test", "RULE.json")
    meta = {"rule": os.path.relpath(rule_p, Q.REPO), "llm_key": a.model, "prereg_key": a.prereg,
            "part": gmeta["part"],
            "run_dir": os.path.relpath(run_dir, Q.REPO), "model": spec["id"], "revision": spec["rev"],
            "positions": POSITIONS, "last_n": LAST_N, "layers": f"hidden_states[1..{L}]", "dtype_saved": "float16",
            "forward": "fp32, " + model.config._attn_implementation + ", right-padded, prompt + cot + trigger + ' ('",
            "cot_ids": "re-tokenised row text (add_special_tokens=False)", "limit": a.limit,
            "parity_rule": f"median per-sample median-layer cos > {PAR_MED} and >= {PAR_FRAC:.0%} samples min-layer cos "
                           f"> {PAR_MIN}", "fwd_budget": a.fwd_budget, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0), "lq_capture_sha256": Q.sha256_file(os.path.abspath(__file__)),
            "lq_generate_sha256": Q.sha256_file(LG.__file__), "started": time.strftime("%F %T")}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    trig_cache = {}
    left = a.limit
    all_cos, tot = [], {"n": 0, "cot_len_ok": 0, "flags": {}, "sec": 0.0}
    for sh in shards:
        if left is not None and left <= 0:
            break
        rows = rows_by[sh][: left] if left is not None else rows_by[sh]
        if left is not None:
            left -= len(rows)
        base = os.path.join(out, sh)
        if os.path.exists(base + ".npz") and os.path.exists(base + ".json"):
            info = json.load(open(base + ".json"))
            assert info["n"] == len(rows) and info["uids_k"] == [[r["uid"], r["k"]] for r in rows], f"stale {base}"
            print(f"[{sh}] done, skipping", flush=True)
            z = np.load(base + ".npz")
            all_cos.append(z["parity_cos"]); tot["n"] += info["n"]; tot["cot_len_ok"] += info["cot_len_ok"]
            for k, v in info["stated_flags"].items():
                tot["flags"][k] = tot["flags"].get(k, 0) + v
            tot["sec"] += info["sec"]
            continue
        t0 = time.time()
        seqs = [prep_row(tok, r, items, plan, trig_cache, C) for r in rows]
        t_prep = time.time() - t0
        outp = {p: np.zeros((len(rows), L, d), np.float16) for p in POSITIONS}
        torch.cuda.synchronize(); tf = time.time()
        for bt in G.batches(list(range(len(seqs))), lambda j: len(seqs[j]["ids"]) + 1, a.fwd_budget, a.max_bs):
            rr = LG.run_with_oom_split(lambda idx: [capture_batch(model, reader, [seqs[j] for j in idx])], bt)
            off = 0
            for part in rr:
                m = len(part["full_mean"])
                for p in POSITIONS:
                    outp[p][bt[off:off + m]] = part[p]
                off += m
        torch.cuda.synchronize(); t_fwd = time.time() - tf
        lat = np.load(os.path.join(run_dir, sh + ".lat.npy"), mmap_mode="r")
        saved = np.asarray(lat[[r["lat_row"] for r in rows]])
        cos = cos_layers(outp["full_mean"], saved)
        ps = parity_stats(cos)
        flags = {}
        for s in seqs:
            flags[s["stated_flag"]] = flags.get(s["stated_flag"], 0) + 1
        nok = int(sum(s["cot_len_ok"] for s in seqs))
        okm = np.array([s["cot_len_ok"] for s in seqs])
        ps_match = parity_stats(cos[okm]) if okm.any() else None
        ps_mis = parity_stats(cos[~okm]) if (~okm).any() else None
        info = {"n": len(rows), "uids_k": [[r["uid"], r["k"]] for r in rows], "cot_len_ok": nok,
                "cot_len_match_rate": nok / len(rows), "stated_flags": flags, "parity": ps,
                "parity_cot_len_match": ps_match, "parity_cot_len_mismatch": ps_mis,
                "cot_len_diff_hist": {str(k): int(v) for k, v in zip(*np.unique(
                    [s["n"] - r["cot_len"] for s, r in zip(seqs, rows)], return_counts=True))},
                "prep_s": t_prep, "fwd_s": t_fwd, "sec": time.time() - t0,
                "peak_gb": torch.cuda.max_memory_reserved() / 2 ** 30, "finished": time.strftime("%F %T")}
        print(f"[{sh}] {len(rows)} rows fwd {t_fwd:.0f}s ({t_fwd / len(rows):.3f} s/sample) | cot_len match "
              f"{nok}/{len(rows)} | stated {flags} | parity median {ps['median_cos']:.6f} min {ps['min_cos']:.4f} "
              f"frac>0.99 {ps['frac_minlayer_gt_0.99']:.3f} ok={ps['ok']}", flush=True)
        if not ps["ok"]:
            json.dump(info, open(base + ".PARITY_FAIL.json", "w"), indent=1)
            print(f"PARITY FAIL in {sh}: see {base}.PARITY_FAIL.json; stopping", flush=True)
            sys.exit(2)
        np.savez(base + ".tmp.npz", **outp, uid=np.array([r["uid"] for r in rows]),
                 k=np.array([r["k"] for r in rows]), lat_row=np.array([r["lat_row"] for r in rows]),
                 cot_len_ok=okm, stated_flag=np.array([s["stated_flag"] for s in seqs]),
                 stated_pos_rel=np.array([s["stated_pos"] - s["Pn"] for s in seqs]),
                 cot_len_retok=np.array([s["n"] for s in seqs]), parity_cos=cos.astype(np.float32))
        os.replace(base + ".tmp.npz", base + ".npz")
        json.dump(info, open(base + ".json.tmp", "w"), indent=1); os.replace(base + ".json.tmp", base + ".json")
        all_cos.append(cos.astype(np.float32)); tot["n"] += len(rows); tot["cot_len_ok"] += nok
        for k, v in flags.items():
            tot["flags"][k] = tot["flags"].get(k, 0) + v
        tot["sec"] += info["sec"]
        torch.cuda.empty_cache()
    cos = np.concatenate(all_cos)
    meta.update(n=tot["n"], cot_len_match_rate=tot["cot_len_ok"] / tot["n"], stated_flags=tot["flags"],
                parity=parity_stats(cos), sec=tot["sec"], s_per_sample=tot["sec"] / tot["n"],
                finished=time.strftime("%F %T"))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("n", "cot_len_match_rate", "stated_flags", "parity", "s_per_sample")},
                     indent=1), flush=True)
    if not meta["parity"]["ok"]:
        sys.exit(2)
    print("[done]", out, flush=True)


if __name__ == "__main__":
    main()
