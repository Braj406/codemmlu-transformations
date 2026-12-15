# ============================================================================
# Cell 11 — runner (summer run_multi, keyed by CodeMMLU uid, resumable on Drive).
# v4 changes (reports 1-5):
#   * every answer goes through predict(): Kojima stage-2 letter (primary `pred`),
#     direct-answer letter probs (`probs_first`), CodeMMLU parse_answer
#     (`pred_codemmlu`, robustness check) and parse_choice (`pred_parsed`, diagnostic)
#   * k per question comes from k_for() (rotation "all" = n-1, GKP = M statements)
#   * per-question cache: RaR rephrase, Step-Back principles, GKP statements and
#     FormatSpread formats are generated once per question
#   * transforms can set an assistant prefill, their own max_new_tokens and a stop_text
#   * GKP statements beyond full_k are scored prompt-only (one forward pass, no trajectory)
#   * rotated answers are mapped back to ORIGINAL letters; displayed-position probs kept
#     as probs_first_shown for the PriDe prior
# ============================================================================
def _mean_over_layers(m):
    if m.numel() == 0: return {k: float("nan") for k in METRIC_NAMES}
    v = m.mean(0); return {METRIC_NAMES[i]: float(v[i]) for i in range(4)}

def _js(d):
    return None if d is None else json.dumps({k: round(float(v), 5) for k, v in d.items()})

def write_multi_csv(records, path):
    rows = []
    for r in records:
        o = r["original"]; mo = _mean_over_layers(o["metrics"])
        for vkey, v in r["variants"].items():
            for s in v["samples"]:
                mt = _mean_over_layers(s["metrics"])
                rows.append({"uid": r["uid"], "subset": r["subset"], "gold": r["gold"], "n_choices": r["n_choices"],
                             "transform": vkey, "sample": s["sample"], "applied": s["applied"],
                             "duplicate": s.get("duplicate", False), "light": s.get("light", False),
                             "guard": s.get("guard"), "variation": s.get("variation"),
                             "leak_flag": s.get("leak_flag", False), "attempts_used": s.get("attempts_used"),
                             "stage1_truncated": s.get("truncated", False),
                             "orig_pred": o["pred"], "orig_conf": o.get("conf"), "orig_correct": o["correct"],
                             "orig_letter_mass": o.get("letter_mass"), "orig_first_letter_mass": o.get("first_letter_mass"),
                             "orig_pred_codemmlu": o.get("pred_codemmlu"), "orig_correct_codemmlu": o.get("correct_codemmlu"),
                             "orig_pred_parsed": o.get("pred_parsed"), "orig_hit_cap": o.get("hit_cap"),
                             "orig_probs": _js(o.get("probs")), "orig_probs_first": _js(o.get("probs_first")),
                             "orig_generated": o["generated"],
                             "tf_pred": s["pred"], "tf_pred_shown": s.get("pred_shown"),
                             "tf_conf": s.get("conf"), "tf_correct": s["correct"],
                             "tf_letter_mass": s.get("letter_mass"), "tf_first_letter_mass": s.get("first_letter_mass"),
                             "tf_pred_codemmlu": s.get("pred_codemmlu"), "tf_correct_codemmlu": s.get("correct_codemmlu"),
                             "tf_pred_parsed": s.get("pred_parsed"), "tf_hit_cap": s.get("hit_cap"),
                             "tf_probs": _js(s.get("probs")), "tf_probs_first": _js(s.get("probs_first")),
                             "tf_probs_first_shown": _js(s.get("probs_first_shown")),
                             "disp2orig": json.dumps(s["disp2orig"]) if s.get("disp2orig") else None,
                             "prefill": s.get("prefill"), "tf_generated": s.get("generated"),
                             "flip_to_correct": s["flip_to_correct"], "flip_to_incorrect": s["flip_to_incorrect"],
                             "gen_len_orig": o["gen_len"], "gen_len_tf": s["gen_len"],
                             "tf_question": s.get("tf_question"),
                             **{f"orig_{k}": mo[k] for k in METRIC_NAMES},
                             **{f"tf_{k}": mt[k] for k in METRIC_NAMES}})
    pd.DataFrame(rows).to_csv(path, index=False)

def _vote(preds, fallback, tiebreak=None):
    """Majority vote. Ties: highest tiebreak score if given (rotation: mean probs_first,
    report 1 D7), else the original prediction, else alphabetical."""
    preds = [p for p in preds if p not in (None, "None", "")]
    if not preds: return fallback
    c = Counter(preds); top = max(c.values())
    tied = [p for p, n in c.items() if n == top]
    if len(tied) > 1 and tiebreak:
        return max(tied, key=lambda p: (tiebreak.get(p, -1), p == fallback))
    return fallback if fallback in tied else sorted(tied)[0]

def _answer_fields(P, gold, to_orig):
    """P = predict() output in DISPLAYED letters -> fields in ORIGINAL letters."""
    m = lambda x: None if x is None else to_orig.get(x)
    pred = m(P["pred"]); probs = {to_orig[k]: v for k, v in P["probs"].items()}
    pf = {to_orig[k]: v for k, v in P["probs_first"].items()}
    pc = m(P["pred_codemmlu"])
    return {"pred": str(pred), "pred_shown": str(P["pred"]), "probs": probs, "conf": probs.get(pred, float("nan")),
            "letter_mass": P["letter_mass"], "probs_first": pf, "probs_first_shown": dict(P["probs_first"]),
            "first_letter_mass": P["first_letter_mass"],
            "pred_codemmlu": pc, "correct_codemmlu": is_correct(pc, gold),
            "pred_parsed": m(P["pred_parsed"]), "correct": is_correct(pred, gold)}

_COPY_FIELDS = ("pred", "probs", "conf", "letter_mass", "probs_first", "probs_first_shown", "first_letter_mass",
                "pred_codemmlu", "correct_codemmlu", "pred_parsed", "correct", "generated", "hit_cap")

def run_multi(model_key, subsets, transforms, n_per_subset, cfg=None, resume=True, out_name=None):
    cfg = dict(cfg or COMPACT_CFG); spec = MODELS[model_key]
    tag = f"{spec['short']}__{DATASET}" + (f"__{out_name}" if out_name else "")
    drive_pt  = os.path.join(DRIVE_DIR, tag + ".pt")
    drive_csv = os.path.join(DRIVE_DIR, tag + ".csv")
    drive_cfg = os.path.join(DRIVE_DIR, tag + ".config.json")
    local_pt  = f"/content/{tag}.temp.pt" if os.path.isdir("/content") else f"{tag}.temp.pt"
    keys = [variant_key(t) for t in transforms]
    if resume and os.path.exists(drive_pt):
        shutil.copy2(drive_pt, local_pt); records = torch.load(local_pt, weights_only=False)
    else:
        records = []
    by_uid = {r["uid"]: r for r in records}
    print(f"{tag}: {len(records)} existing records; transforms = {keys}")

    tok, model, _ = load_model(model_key); sanity_check(tok, model, spec)
    stop_ids = stop_token_ids(tok, model)
    examples, pools, ds_info = load_examples(subsets, n_per_subset)
    think = cfg["enable_thinking"] if model_key.startswith("qwen3") else None
    llm_needed = any(t["type"] in NEEDS_LLM for t in transforms)
    llm_ctx = {"model": model, "tok": tok, "exemplar_pools": pools} if llm_needed else None
    stride = cfg.get("ecs_stride", 1)

    _prev_t = json.load(open(drive_cfg)).get("timing_runs", []) if (resume and os.path.exists(drive_cfg)) else []
    json.dump({"timing_runs": _prev_t, "model": spec["id"], "dataset": HF_CODEMMLU, "codemmlu_commit": CODEMMLU_COMMIT,
               "subsets": subsets, "n_per_subset": n_per_subset,
               "dataset_info": ds_info, "answer_style": ANSWER_STYLE,
               "answer_extraction": "Kojima stage-2 trigger, argmax over ' X' letter tokens (pred); "
                                    "CodeMMLU parse_answer (pred_codemmlu); direct-answer probe after 'The answer is' (probs_first)",
               "transforms": transforms, "variant_keys": keys, "seed": SEED,
               "inference": "greedy / temperature=0 (deterministic)",
               "hidden_pooling": cfg["hidden_pooling"], "max_new_tokens": cfg["max_new_tokens"],
               "created": datetime.datetime.now().isoformat()},
              open(drive_cfg, "w"), indent=2, default=str)

    def _flush():
        recs = list(by_uid.values()); torch.save(recs, local_pt)
        shutil.copy2(local_pt, drive_pt); write_multi_csv(recs, drive_csv)

    def _run(prompt_text, labels, gold_shown, max_new=None, stop_text=None):
        r = extract_compact(tok, model, prompt_text, cfg, stop_ids, max_new_tokens=max_new, stop_text=stop_text)
        P = predict(tok, model, r, labels)
        fc, _ = earliest_correct_step(r["gen_ids"], tok, gold_shown, labels, stride=stride)
        r.pop("first_logits", None)                              # never stored (vocab-sized)
        return r, P, int(fc)

    import time
    TIMING = defaultdict(float); n_timed = defaultdict(int)       # seconds per transform, to plan the next stage
    n_new = 0; pbar = tqdm(range(len(examples)), desc=tag)
    for idx in pbar:
        ex = examples[idx]; rec = by_uid.get(ex["uid"])
        ks = [k_for(t, ex) for t in transforms]
        need = any((rec is None) or (k not in rec.get("variants", {}))
                   or (len(rec["variants"][k]["samples"]) < kk) for k, kk in zip(keys, ks))
        if not need: continue
        cache = {}
        try:
            user, gold = build_user_and_gold(ex)
            ident = {l: l for l in ex["labels"]}
            if rec is None:
                _t0 = time.time()
                r_o, P_o, fo = _run(format_prompt(tok, user, think), ex["labels"], gold)
                A = _answer_fields(P_o, gold, ident)
                rec = {"idx": idx, "uid": ex["uid"], "subset": ex["subset"], "dataset": DATASET, "gold": str(gold),
                       "n_choices": len(ex["labels"]), "labels": list(ex["labels"]), "q_len": len(ex["question"]),
                       "original": {**A, "generated": r_o["generated_text"], "hit_cap": r_o["hit_cap"],
                                    "prompt_hidden": r_o["prompt_hidden"],
                                    "hidden": r_o["hidden"], "metrics": r_o["metrics"],
                                    "gen_len": r_o["gen_len"], "first_correct_step": fo},
                       "variants": {}}
                by_uid[ex["uid"]] = rec
                TIMING["original"] += time.time() - _t0; n_timed["original"] += 1
            o = rec["original"]; c_o = o["correct"]
            for tf, vkey, k in zip(transforms, keys, ks):
                slot = rec["variants"].setdefault(vkey, {"transform": tf, "k": k, "samples": []})
                slot["k"] = max(slot.get("k", k), k)
                samples = slot["samples"]
                _t0 = time.time(); _todo = len(samples) < k
                seen = {s["tf_key"]: s for s in samples if s.get("tf_key") and not s.get("duplicate")}
                for si in range(len(samples), k):
                    set_seed(_variant_seed(ex["uid"], vkey, si))
                    user_tf, tm = build_transformed_user(ex, tf, llm_ctx, idx=ex["uid"], sample=si, vkey=vkey, cache=cache)
                    prompt_t = format_prompt(tok, user_tf, think) + tm.get("prefill", "")
                    tf_key = hashlib.sha1(prompt_t.encode()).hexdigest()
                    d2o = tm.get("disp2orig") or ident
                    o2d = {v: kk for kk, v in d2o.items()}
                    base = {"sample": si, "guard": tm.get("guard"), "variation": tm.get("variation"),
                            "leak_flag": tm.get("leak_flag", False), "attempts_used": tm.get("attempts_used"),
                            "truncated": tm.get("truncated", False), "tf_question": tm.get("transformed_question", ""), "disp2orig": tm.get("disp2orig")}
                    if tm.get("num_changed", 0) == 0:                    # not applicable -> copy the original answer
                        samples.append({**base, "applied": False, "duplicate": False,
                                        **{f: o.get(f) for f in _COPY_FIELDS},
                                        "flip_to_correct": False, "flip_to_incorrect": False,
                                        "hidden": torch.empty(0), "metrics": torch.empty(0),
                                        "gen_len": o["gen_len"], "first_correct_step": o["first_correct_step"]})
                        continue
                    if tf_key in seen:                                   # identical prompt -> reuse, mark duplicate
                        p = seen[tf_key]
                        samples.append({**{kk: vv for kk, vv in p.items() if kk not in ("hidden", "metrics", "prompt_hidden")},
                                        **base, "applied": True, "duplicate": True, "tf_key": tf_key,
                                        "hidden": torch.empty(0), "metrics": torch.empty(0)})
                        continue
                    if tm.get("light"):                                  # GKP statement beyond full_k: prompt-only
                        _ids = tok(prompt_t, add_special_tokens=False).input_ids
                        pf, pfm = direct_letter(tok, model, _ids, ex["labels"])
                        pd_ = max(pf, key=pf.get)
                        P = {"pred": pd_, "probs": pf, "conf": pf[pd_], "letter_mass": pfm, "probs_first": pf,
                             "first_letter_mass": pfm, "pred_codemmlu": None, "pred_parsed": None}
                        A = _answer_fields(P, gold, d2o)
                        smp = {**base, **A, "applied": True, "duplicate": False, "light": True, "tf_key": tf_key,
                               "generated": None, "hit_cap": False,
                               "flip_to_correct": (not c_o and A["correct"]), "flip_to_incorrect": (c_o and not A["correct"]),
                               "hidden": torch.empty(0), "metrics": torch.empty(0), "gen_len": 0, "first_correct_step": -1}
                        samples.append(smp); seen[tf_key] = smp
                        continue
                    r_t, P_t, ft = _run(prompt_t, ex["labels"], o2d.get(gold),
                                        max_new=tm.get("max_new_tokens"), stop_text=tm.get("stop_text"))
                    A = _answer_fields(P_t, gold, d2o)
                    smp = {**base, **A, "applied": True, "duplicate": False, "light": False, "tf_key": tf_key,
                           "prefill": tm.get("prefill"), "prompt_hidden": r_t["prompt_hidden"],
                           "generated": r_t["generated_text"], "hit_cap": r_t["hit_cap"],
                           "flip_to_correct": (not c_o and A["correct"]), "flip_to_incorrect": (c_o and not A["correct"]),
                           "hidden": r_t["hidden"], "metrics": r_t["metrics"],
                           "gen_len": r_t["gen_len"], "first_correct_step": ft}
                    samples.append(smp); seen[tf_key] = smp
                if _todo: TIMING[vkey] += time.time() - _t0; n_timed[vkey] += 1
            n_new += 1
            if n_new % cfg["save_every"] == 0: _flush()
            pbar.set_postfix(records=len(by_uid), new=n_new)
        except Exception as e:
            import traceback
            print(f"[skip {ex['uid']}] {type(e).__name__}: {e}\n{traceback.format_exc(limit=4)}")
        finally:
            gc.collect()
            if DEVICE.type == "cuda": torch.cuda.empty_cache()
    _flush(); recs = list(by_uid.values())
    print(f"\nDone -> {drive_pt} | {len(recs)} questions")
    if n_timed:
        per_q = {k: TIMING[k] / n_timed[k] for k in TIMING}
        tot = sum(per_q.values())
        print("\nSeconds per question, by transform (use this to plan the next stage):")
        for k_, v_ in sorted(per_q.items(), key=lambda x: -x[1]):
            print(f"  {k_:24s} {v_:7.1f} s  ({v_ / tot:4.0%})")
        print(f"  {'TOTAL':24s} {tot:7.1f} s/question -> 60 questions ~ {tot * 60 / 3600:.1f} h, "
              f"200 questions ~ {tot * 200 / 3600:.1f} h")
        cfgj = json.load(open(drive_cfg)); cfgj.setdefault("timing_runs", []).append(
            {"seconds_per_question": per_q, "questions_timed": dict(n_timed), "gpu": GPU_NAME,
             "finished": datetime.datetime.now().isoformat()})
        json.dump(cfgj, open(drive_cfg, "w"), indent=2, default=str)
    del model, tok; gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return recs, drive_pt

print("Cell 11 loaded (v4 runner).")
