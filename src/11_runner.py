# ============================================================================
# Cell 11 — runner (summer run_multi, keyed by CodeMMLU uid, resumable on Drive).
# ============================================================================
def _mean_over_layers(m):
    if m.numel() == 0: return {k: float("nan") for k in METRIC_NAMES}
    v = m.mean(0); return {METRIC_NAMES[i]: float(v[i]) for i in range(4)}

def write_multi_csv(records, path):
    rows = []
    for r in records:
        o = r["original"]; mo = _mean_over_layers(o["metrics"])
        for vkey, v in r["variants"].items():
            for s in v["samples"]:
                mt = _mean_over_layers(s["metrics"])
                rows.append({"uid": r["uid"], "subset": r["subset"], "gold": r["gold"], "transform": vkey,
                             "sample": s["sample"], "applied": s["applied"], "duplicate": s.get("duplicate", False),
                             "guard": s.get("guard"), "variation": s.get("variation"),
                             "leak_flag": s.get("leak_flag", False),
                             "orig_pred": o["pred"], "orig_pred_mode": o.get("pred_mode"), "orig_conf": o.get("conf"), "orig_correct": o["correct"],
                             "orig_generated": o["generated"],
                             "tf_pred": s["pred"], "tf_pred_shown": s.get("pred_shown"), "tf_pred_mode": s.get("pred_mode"),
                             "tf_conf": s.get("conf"), "tf_correct": s["correct"],
                             "tf_generated": s.get("generated"),
                             "flip_to_correct": s["flip_to_correct"], "flip_to_incorrect": s["flip_to_incorrect"],
                             "gen_len_orig": o["gen_len"], "gen_len_tf": s["gen_len"],
                             "tf_question": s.get("tf_question"),
                             **{f"orig_{k}": mo[k] for k in METRIC_NAMES},
                             **{f"tf_{k}": mt[k] for k in METRIC_NAMES}})
    pd.DataFrame(rows).to_csv(path, index=False)

def _vote(preds, fallback):
    """Majority vote over predictions; ties broken toward the original prediction."""
    preds = [p for p in preds if p not in (None, "None", "")]
    if not preds: return fallback
    c = Counter(preds); top = max(c.values())
    tied = [p for p, n in c.items() if n == top]
    return fallback if fallback in tied else sorted(tied)[0]

def run_multi(model_key, subsets, transforms, n_per_subset, cfg=None, resume=True, out_name=None):
    cfg = dict(cfg or COMPACT_CFG); spec = MODELS[model_key]
    tag = f"{spec['short']}__{DATASET}" + (f"__{out_name}" if out_name else "")
    drive_pt  = os.path.join(DRIVE_DIR, tag + ".pt")
    drive_csv = os.path.join(DRIVE_DIR, tag + ".csv")
    drive_cfg = os.path.join(DRIVE_DIR, tag + ".config.json")
    local_pt  = f"/content/{tag}.temp.pt" if os.path.isdir("/content") else f"{tag}.temp.pt"
    keys = [variant_key(t) for t in transforms]
    ks = [t.get("k", 1) for t in transforms]
    if resume and os.path.exists(drive_pt):
        shutil.copy2(drive_pt, local_pt); records = torch.load(local_pt, weights_only=False)
    else:
        records = []
    by_uid = {r["uid"]: r for r in records}
    print(f"{tag}: {len(records)} existing records; transforms = {list(zip(keys, ks))}")

    tok, model, _ = load_model(model_key); sanity_check(tok, model, spec)
    stop_ids = stop_token_ids(tok, model)
    examples, pools, ds_info = load_examples(subsets, n_per_subset)
    think = cfg["enable_thinking"] if model_key.startswith("qwen3") else None
    llm_needed = any(t["type"] in LLM_TYPES for t in transforms)
    llm_ctx = {"model": model, "tok": tok, "exemplar_pools": pools} if llm_needed else None

    json.dump({"model": spec["id"], "dataset": HF_CODEMMLU, "subsets": subsets, "n_per_subset": n_per_subset,
               "dataset_info": ds_info, "answer_style": ANSWER_STYLE,
               "transforms": transforms, "variant_keys": keys, "k_per_transform": ks, "seed": SEED,
               "inference": "greedy / temperature=0 (deterministic)",
               "rewrite": "greedy / temperature=0; code masked as [[Cn]] placeholders",
               "exemplar_pool": "unscored questions from the same subset",
               "hidden_pooling": cfg["hidden_pooling"], "max_new_tokens": cfg["max_new_tokens"],
               "created": datetime.datetime.now().isoformat()},
              open(drive_cfg, "w"), indent=2, default=str)

    def _flush():
        recs = list(by_uid.values()); torch.save(recs, local_pt)
        shutil.copy2(local_pt, drive_pt); write_multi_csv(recs, drive_csv)

    n_new = 0; pbar = tqdm(range(len(examples)), desc=tag)
    for idx in pbar:
        ex = examples[idx]; rec = by_uid.get(ex["uid"])
        need = any((rec is None) or (k not in rec.get("variants", {}))
                   or (len(rec["variants"][k]["samples"]) < kk) for k, kk in zip(keys, ks))
        if not need: continue
        try:
            user, gold = build_user_and_gold(ex)
            if rec is None:
                prompt_o = format_prompt(tok, user, think)
                r_o = extract_compact(tok, model, prompt_o, cfg, stop_ids)
                pred_o, mode_o, probs_o = predict(tok, model, prompt_o, r_o["generated_text"], ex["labels"]); c_o = is_correct(pred_o, gold)
                fo, _ = earliest_correct_step(r_o["gen_ids"], tok, gold, ex["labels"])
                rec = {"idx": idx, "uid": ex["uid"], "subset": ex["subset"], "dataset": DATASET, "gold": str(gold),
                       "n_choices": len(ex["labels"]),
                       "original": {"generated": r_o["generated_text"], "pred": str(pred_o), "pred_mode": mode_o, "correct": c_o,
                                    "probs": probs_o, "conf": probs_o.get(pred_o, float("nan")),
                                    "prompt_hidden": r_o["prompt_hidden"],
                                    "hidden": r_o["hidden"], "metrics": r_o["metrics"],
                                    "gen_len": r_o["gen_len"], "first_correct_step": int(fo)},
                       "variants": {}}
                by_uid[ex["uid"]] = rec
            o = rec["original"]; c_o = o["correct"]
            for tf, vkey, k in zip(transforms, keys, ks):
                slot = rec["variants"].setdefault(vkey, {"transform": tf, "k": k, "samples": []})
                slot["k"] = max(slot.get("k", k), k)
                samples = slot["samples"]
                seen = {s.get("tf_key", s.get("tf_question")): s for s in samples if s["applied"] and not s.get("duplicate")}
                for si in range(len(samples), k):
                    set_seed(_variant_seed(ex["uid"], vkey, si))
                    user_tf, tmeta = build_transformed_user(ex, tf, llm_ctx, idx=ex["uid"], sample=si, vkey=vkey)
                    qtf = tmeta.get("transformed_question", "")
                    tf_key = hashlib.sha1(user_tf.encode()).hexdigest()
                    d2o = tmeta.get("disp2orig") or {l: l for l in ex["labels"]}
                    o2d = {v: k for k, v in d2o.items()}
                    base = {"sample": si, "guard": tmeta.get("guard"),
                            "variation": tmeta.get("variation"), "leak_flag": tmeta.get("leak_flag", False)}
                    if tmeta.get("num_changed", 0) == 0:
                        samples.append({**base, "applied": False, "duplicate": False, "tf_question": qtf,
                                        "generated": o["generated"], "pred": o["pred"], "correct": c_o,
                                        "flip_to_correct": False, "flip_to_incorrect": False,
                                        "hidden": torch.empty(0), "metrics": torch.empty(0),
                                        "gen_len": o["gen_len"], "first_correct_step": o["first_correct_step"]})
                        continue
                    if tf_key in seen:
                        p = seen[tf_key]
                        samples.append({**base, "applied": True, "duplicate": True, "tf_question": qtf, "tf_key": tf_key,
                                        "probs": p.get("probs"), "conf": p.get("conf"),
                                        "generated": p["generated"], "pred": p["pred"], "correct": p["correct"],
                                        "flip_to_correct": p["flip_to_correct"], "flip_to_incorrect": p["flip_to_incorrect"],
                                        "hidden": torch.empty(0), "metrics": torch.empty(0),
                                        "gen_len": p["gen_len"], "first_correct_step": p["first_correct_step"]})
                        continue
                    prompt_t = format_prompt(tok, user_tf, think)
                    r_t = extract_compact(tok, model, prompt_t, cfg, stop_ids)
                    pred_d, mode_t, probs_d = predict(tok, model, prompt_t, r_t["generated_text"], ex["labels"])
                    pred_t = d2o.get(pred_d)                                   # back to ORIGINAL letters
                    probs_t = {d2o[k]: v for k, v in probs_d.items()}
                    c_t = is_correct(pred_t, gold)
                    ft, _ = earliest_correct_step(r_t["gen_ids"], tok, o2d.get(gold), ex["labels"])
                    smp = {**base, "applied": True, "duplicate": False, "tf_question": qtf, "tf_key": tf_key,
                           "disp2orig": tmeta.get("disp2orig"), "pred_shown": str(pred_d),
                           "probs": probs_t, "conf": probs_t.get(pred_t, float("nan")), "prompt_hidden": r_t["prompt_hidden"],
                           "generated": r_t["generated_text"], "pred": str(pred_t), "pred_mode": mode_t, "correct": c_t,
                           "flip_to_correct": (not c_o and c_t), "flip_to_incorrect": (c_o and not c_t),
                           "hidden": r_t["hidden"], "metrics": r_t["metrics"],
                           "gen_len": r_t["gen_len"], "first_correct_step": int(ft)}
                    samples.append(smp); seen[tf_key] = smp
            n_new += 1
            if n_new % cfg["save_every"] == 0: _flush()
            pbar.set_postfix(records=len(by_uid), new=n_new)
        except Exception as e:
            print(f"[skip {ex['uid']}] {type(e).__name__}: {e}")
        finally:
            gc.collect()
            if DEVICE.type == "cuda": torch.cuda.empty_cache()
    _flush(); recs = list(by_uid.values())
    print(f"\nDone -> {drive_pt} | {len(recs)} questions")
    del model, tok; gc.collect()
    if DEVICE.type == "cuda": torch.cuda.empty_cache()
    return recs, drive_pt

print("Cell 11 loaded.")
