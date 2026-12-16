"""boost/lora_train.py -- M5 LoRA readout-SFT (GPU script; protocol reports/09_boost_protocol.md, section 5, M5).

arXiv 2106.09685 (LoRA), 2205.05638 (IA3/T-Few: PEFT + unlikelihood/length-normalised answer-choice loss),
2305.16938 (few-shot FT vs ICL, fair comparison), 2308.11483 (option-order sensitivity -> permutation augmentation).

Variants (--variant):
  aug    (M5 proper, tag lora_s<seed>)       loss = -log NORMALISED forced-letter P(gold), cyclic option shift
  noaug  (control a, tag lora_noaug_s<seed>) same loss, options never shifted
  lm     (control b, tag lora_lm_s<seed>)    token CE on the assistant target ' (' + X + ').' after the
                                              prefill (no normalisation over valid labels), with the shift
  --exclude_subset execution_prediction       held-out-subset run (tag lora_noexec_s<seed>), train AND dev

Input = the harness `direct` view exactly (extract.Builder.letter_seq: CodeMMLU zero-shot template, chat, prefill
'The answer is', appended ' ('). P(L) = exp(lp_sp[L]) + exp(lp_paren + lp_bare[L]) at a = n-2 and p = n-1,
computed from model.model(...) with lm_head only at a and p. Dev scoring reuses extract.readout().

Usage (GPU engineer only; nothing here runs on TEST):
  python boost/lora_train.py --model qwen05 --variant aug --seed 0 [--smoke] [--dry_steps 50]
  then: python boost/extract.py --model qwen05 --adapter results/boost/qwen05/lora_s0/adapter/best \
            --view direct --part test --no_hidden --tag lora_s0      (and --part mmlu_cs)
  (--run_test runs those two extract.py commands at the end.)
CPU development: --device cpu with --train_uids / --dev_uids JSON lists and --out (see boost/methods/m5_lora.py).
"""
import argparse, json, math, os, random, subprocess, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract as X   # noqa: E402  (readout, Builder, rotated, MODELS, load_items, load_split)

LET = X.LET
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MICRO_BUDGET = {"qwen05": 4096, "qwen15": 2048, "qwen3": 2048, "llama1b": 2048}


def tag_for(variant, seed, exclude):
    if exclude:
        return f"lora_no{exclude[:4]}_s{seed}"            # execution_prediction -> lora_noexec_s0
    return {"aug": f"lora_s{seed}", "noaug": f"lora_noaug_s{seed}", "lm": f"lora_lm_s{seed}"}[variant]


def shift_for(seed, epoch, ex, augment):
    """Cyclic shift s in [0, n): displayed position p shows original option (p+s) mod n (extract.rotated).
    refers_letters items and n=1 items are never shifted."""
    n = len(ex["choices"])
    if not augment or ex.get("refers_letters") or n <= 1:
        return 0
    return random.Random(f"aug|{seed}|{epoch}|{ex['uid']}").randrange(n)


def build(bld, reader, ex, s, lm_target):
    """Token sequence for item ex under shift s; gold relabelled to its displayed position."""
    e = X.rotated(ex, s) if s else ex
    q = bld.letter_seq(e)
    n = len(ex["choices"])
    g = (ex["gold"] - s) % n
    assert e["choices"][g] == ex["choices"][ex["gold"]]
    out = {"ids": q["ids"], "a": q["a"], "p": q["p"], "n": n, "gold": g, "uid": ex["uid"], "trunc": q["truncated"]}
    if lm_target:   # ' (' (already appended) + X + ').'
        tail = [reader.bare[LET[g]]] + reader.close
        out["ids"] = q["ids"] + tail
        # positions predicting the target tokens: a -> ' (', p -> X, p+1 -> ')' ...
        out["tgt_pos"] = [q["a"], q["p"]] + [q["p"] + 1 + j for j in range(len(tail) - 1)]
        out["tgt_ids"] = reader.paren + tail
    return out


def micro_batches(seqs, budget):
    """Length-sorted micro-batches with padded tokens (B * max_len) <= budget (always >= 1 item)."""
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]["ids"]))
    cur, mx = [], 0
    for i in order:
        L = len(seqs[i]["ids"])
        if cur and (len(cur) + 1) * max(mx, L) > budget:
            yield [seqs[j] for j in cur]; cur, mx = [], 0
        cur.append(i); mx = max(mx, L)
    if cur:
        yield [seqs[j] for j in cur]


def base_decoder(model):
    """The decoder stack (Qwen2Model) under a PeftModel or a plain CausalLM."""
    m = model
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model          # PeftModel -> LoraModel -> CausalLM
    return m.model, m.lm_head


def forward_scores(model, reader, seqs, pad_id, dev, lm=False):
    """Right-padded forward. Returns (raw letter log-scores [B,10] with -inf beyond n, lp dict) or LM token lps."""
    dec, head = base_decoder(model)
    ids, att = X.pad_batch(seqs, pad_id, dev)
    out = dec(input_ids=ids, attention_mask=att).last_hidden_state
    B = len(seqs)
    if lm:
        res = []
        for i, s in enumerate(seqs):
            h = out[i, torch.tensor(s["tgt_pos"], device=dev)]
            lp = torch.log_softmax(head(h).float(), -1)
            res.append(lp.gather(1, torch.tensor(s["tgt_ids"], device=dev)[:, None])[:, 0])
        return res
    b = torch.arange(B, device=dev)
    pa = torch.tensor([s["a"] for s in seqs], device=dev)
    pp = torch.tensor([s["p"] for s in seqs], device=dev)
    lpa = torch.log_softmax(head(out[b, pa]).float(), -1)
    lpp = torch.log_softmax(head(out[b, pp]).float(), -1)
    sp = torch.tensor([reader.sp[L] for L in LET], device=dev)
    bare = torch.tensor([reader.bare[L] for L in LET], device=dev)
    lp_sp, lp_paren, lp_bare = lpa[:, sp], lpa[:, reader.paren[0]], lpp[:, bare]
    raw = torch.logaddexp(lp_sp, lp_paren[:, None] + lp_bare)                 # [B,10]
    nvec = torch.tensor([s["n"] for s in seqs], device=dev)
    raw = raw.masked_fill(torch.arange(10, device=dev)[None, :] >= nvec[:, None], float("-inf"))
    return raw, {"lp_sp": lp_sp, "lp_paren": lp_paren, "lp_bare": lp_bare}


def item_losses(model, reader, seqs, pad_id, dev, variant):
    if variant == "lm":
        return torch.stack([-t.mean() for t in forward_scores(model, reader, seqs, pad_id, dev, lm=True)])
    raw, _ = forward_scores(model, reader, seqs, pad_id, dev)
    logp = raw - torch.logsumexp(raw, 1, keepdim=True)
    g = torch.tensor([s["gold"] for s in seqs], device=dev)
    return -logp[torch.arange(len(seqs), device=dev), g]


@torch.no_grad()
def score(model, reader, bld, exs, pad_id, dev, budget):
    """Unshifted dev scoring with extract.readout (identical readout to the harness). Returns letter_logp [N,10]."""
    was = model.training
    model.eval()
    seqs = [build(bld, reader, e, 0, False) for e in exs]
    for i, s in enumerate(seqs):
        s["i"] = i
    out = np.full((len(exs), 10), -np.inf, np.float32)
    for mb in micro_batches(seqs, budget * 2):
        _, d = forward_scores(model, reader, mb, pad_id, dev)
        for j, s in enumerate(mb):
            r = {"lp_sp": d["lp_sp"][j].cpu().numpy(), "lp_paren": float(d["lp_paren"][j]),
                 "lp_bare": d["lp_bare"][j].cpu().numpy()}
            out[s["i"]], _ = X.readout(r, s["n"])
    model.train(was)
    return out


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def acc_of(logp, exs):
    g = np.array([e["gold"] for e in exs])
    return float((logp.argmax(1) == g).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(X.MODELS))
    ap.add_argument("--variant", default="aug", choices=["aug", "noaug", "lm"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude_subset", default=None, help="e.g. execution_prediction (held-out-subset run)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=16, help="items per optimiser step")
    ap.add_argument("--micro_budget", type=int, default=None)
    ap.add_argument("--train_uids", default=None, help="JSON list overriding lora_train (CPU dev runs)")
    ap.add_argument("--dev_uids", default=None, help="JSON list overriding lora_dev (CPU dev runs)")
    ap.add_argument("--out", default=None, help="output dir (default results/boost/<model>/<tag>)")
    ap.add_argument("--eval_init", action="store_true", help="also score dev before training (B0 check)")
    ap.add_argument("--dry_steps", type=int, default=0, help="pilot: run N steps, log timing, save nothing")
    ap.add_argument("--smoke", action="store_true", help="peft smoke test: get_peft_model/fwd/bwd/save/reload")
    ap.add_argument("--run_test", action="store_true", help="after training, run extract.py on test + mmlu_cs")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--fixed_ckpt", default=None, choices=["ckpt_050", "ckpt_100"],
                    help="gate 2 (2026-12-15): no checkpoint selection on dev; 'best' := this checkpoint. Use when the "
                         "dev set is also the evaluation set (dev scores are still written, but select nothing)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available()
    X.C = X.G.init(torch.float32)
    tag = tag_for(a.variant, a.seed, a.exclude_subset)
    odir = a.out or os.path.join(X.RES, a.model, tag)
    os.makedirs(odir, exist_ok=True)
    logf = open(os.path.join(odir, "train_log.jsonl" if not a.dry_steps else "dry_run.jsonl"), "a")
    def log(d):
        d["t"] = time.strftime("%F %T"); print(json.dumps(d, default=_json_default), flush=True); logf.write(json.dumps(d, default=_json_default) + "\n"); logf.flush()

    # ---------------------------------------------------------------- model
    from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
    from peft import LoraConfig, get_peft_model, PeftModel
    import peft, transformers
    spec = X.MODELS[a.model]
    tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(spec["id"], revision=spec["rev"], torch_dtype=torch.float32,
                                                attn_implementation="sdpa").to(dev)
    reader = X.G.LetterReader(tok)
    reader.close = tok.encode(").", add_special_tokens=False)
    bld = X.Builder(tok, reader)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=TARGETS, bias="none",
                     task_type="CAUSAL_LM")
    model = get_peft_model(base, cfg)
    if a.model == "qwen3":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    ntrain = sum(p.numel() for p in model.parameters() if p.requires_grad)
    budget = a.micro_budget or MICRO_BUDGET[a.model]
    pad_id = tok.pad_token_id

    # ---------------------------------------------------------------- data (TRAIN only; never TEST)
    split = X.load_split()
    it = split["items"]
    items = X.load_items(split)
    def mk(uids):
        out = []
        for u in uids:
            assert it[u]["part"] == "train", f"{u} is not a TRAIN item"
            e = dict(items[u]); e["refers_letters"] = it[u]["refers_letters"]
            assert e["gold"] >= 0
            out.append(e)
        return out
    tr_u = json.load(open(a.train_uids)) if a.train_uids else [u for u in it if it[u]["lora_train"]]
    dv_u = json.load(open(a.dev_uids)) if a.dev_uids else [u for u in it if it[u]["lora_dev"]]
    # audit 2026-12-15 (protocol 09 Deviations log, before any TEST number): drop lora_train items that are
    # near-duplicates of a TEST item (body TF-IDF cos >= 0.8, exact 5-shingle Jaccard >= 0.8, or identical question
    # modulo whitespace), so M5 cannot memorise TRAIN gold of TEST near-duplicates. Built from TEST TEXT only by
    # boost/leak_v1b.py (no TEST label is read). Required file.
    excl_p = os.path.join(X.RES, "lora_exclude_v1b.json")
    excl = set(json.load(open(excl_p))["uids"])
    n_before = len(tr_u)
    tr_u = [u for u in tr_u if u not in excl]
    n_excluded = n_before - len(tr_u)
    if a.exclude_subset:
        tr_u = [u for u in tr_u if it[u]["subset"] != a.exclude_subset]
        dv_u = [u for u in dv_u if it[u]["subset"] != a.exclude_subset]
    assert not (set(tr_u) & set(dv_u)), "train/dev overlap"
    assert not ({it[u]["group"] for u in tr_u} & {it[u]["group"] for u in dv_u}), "train/dev share a group"
    tr, dv = mk(tr_u), mk(dv_u)
    meta = {"model": a.model, "revision": spec["rev"], "variant": a.variant, "seed": a.seed, "tag": tag,
            "exclude_subset": a.exclude_subset, "n_train": len(tr), "n_dev": len(dv), "lora": cfg.to_dict(),
            "n_excluded_test_neardup": n_excluded, "lora_exclude_sha256": X.sha256_file(excl_p),
            "trainable_params": ntrain, "lr": a.lr, "chunk": a.chunk, "micro_budget": budget, "epochs": a.epochs,
            "device": str(dev), "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "split_sha256": X.sha256_file(os.path.join(X.RES, "split_v1.json")),
            "lora_train_sha256": X.sha256_file(os.path.abspath(__file__))}
    log({"event": "start", **{k: v for k, v in meta.items() if k != "lora"}})

    if a.smoke:
        smoke(model, reader, bld, tr[:4], pad_id, dev, budget, odir, base_spec=spec, log=log)
        return

    # ---------------------------------------------------------------- optimiser + schedule
    steps_per_epoch = math.ceil(len(tr) / a.chunk)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sch = get_cosine_schedule_with_warmup(opt, math.ceil(0.03 * total), total)
    ckpt_steps = {math.ceil(0.5 * total): "ckpt_050", total: "ckpt_100"}
    dev_res = {}
    if a.eval_init and not a.dry_steps:
        lp0 = score(model, reader, bld, dv, pad_id, dev, budget)
        dev_res["init"] = {"acc": acc_of(lp0, dv), "step": 0}
        np.savez(os.path.join(odir, "dev_logp_init.npz"), uids=np.array([e["uid"] for e in dv]), logp=lp0)
        log({"event": "dev", "ckpt": "init", "acc": dev_res["init"]["acc"]})

    model.train()
    step = 0
    for ep in range(a.epochs):
        order = list(range(len(tr)))
        random.Random(f"shuffle|{a.seed}|{ep}").shuffle(order)
        for c0 in range(0, len(order), a.chunk):
            t0 = time.time()
            chunk = [tr[i] for i in order[c0:c0 + a.chunk]]
            seqs = [build(bld, reader, e, shift_for(a.seed, ep, e, a.variant != "noaug"), a.variant == "lm")
                    for e in chunk]
            opt.zero_grad(set_to_none=True)
            tot_loss, real, padded = 0.0, 0, 0
            for mb in micro_batches(seqs, budget):
                l = item_losses(model, reader, mb, pad_id, dev, a.variant)
                (l.sum() / len(chunk)).backward()
                tot_loss += float(l.sum())
                real += sum(len(s["ids"]) for s in mb); padded += len(mb) * max(len(s["ids"]) for s in mb)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1e9)
            opt.step(); sch.step(); step += 1
            rec = {"event": "step", "step": step, "of": total, "loss": tot_loss / len(chunk), "lr": sch.get_last_lr()[0],
                   "grad_norm": float(gn), "real_tok": real, "padded_tok": padded, "sec": round(time.time() - t0, 3)}
            if dev.type == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
            log(rec)
            if a.dry_steps and step >= a.dry_steps:
                log({"event": "dry_done", "steps": step}); return
            if step in ckpt_steps:
                name = ckpt_steps[step]
                cdir = os.path.join(odir, "adapter", name)
                model.save_pretrained(cdir)
                lp = score(model, reader, bld, dv, pad_id, dev, budget)
                dev_res[name] = {"acc": acc_of(lp, dv), "step": step}
                np.savez(os.path.join(odir, f"dev_logp_{name}.npz"), uids=np.array([e["uid"] for e in dv]), logp=lp)
                log({"event": "dev", "ckpt": name, "acc": dev_res[name]["acc"]})
    # checkpoint rule (decided before training): higher dev accuracy; a tie keeps the full epoch (ckpt_100)
    best = "ckpt_100" if dev_res["ckpt_100"]["acc"] >= dev_res["ckpt_050"]["acc"] else "ckpt_050"
    if a.fixed_ckpt:          # gate 2: fixed checkpoint, chosen before training; dev accuracy is not consulted
        best = a.fixed_ckpt
    meta["selection"] = f"fixed:{a.fixed_ckpt}" if a.fixed_ckpt else "dev_acc(ckpt_050 vs ckpt_100)"
    link = os.path.join(odir, "adapter", "best")
    if os.path.islink(link):
        os.unlink(link)
    os.symlink(best, link)
    # NB: LoraConfig.to_dict() holds target_modules as a set -> encode sets as sorted lists (a plain json.dump crashed
    # mid-write, leaving a truncated dev_acc.json and skipping --run_test). Write atomically.
    tmp = os.path.join(odir, "dev_acc.json.tmp")
    with open(tmp, "w") as f:
        json.dump({"best": best, "dev": dev_res, "meta": meta}, f, indent=1, default=_json_default)
    os.replace(tmp, os.path.join(odir, "dev_acc.json"))
    log({"event": "done", "best": best, "dev": dev_res})

    if a.run_test:
        del model, base, opt
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        # extract.py resumes from <tag>/shards/ checking only uids, not the adapter: shards left by an earlier
        # training run in this tag dir would be silently reused for the new adapter. Move them aside (no delete).
        sdir = os.path.join(X.RES, a.model, tag, "shards")
        if os.path.isdir(sdir) and os.listdir(sdir):
            stale = sdir + "_stale_" + time.strftime("%Y%m%d_%H%M%S")
            os.rename(sdir, stale)
            log({"event": "stale_shards_moved", "to": stale})
        for part in ("test", "mmlu_cs"):
            cmd = [sys.executable, os.path.join(HERE, "extract.py"), "--model", a.model, "--adapter", link,
                   "--view", "direct", "--part", part, "--no_hidden", "--tag", tag]
            log({"event": "run", "cmd": " ".join(cmd)})
            subprocess.run(cmd, check=True)


def smoke(model, reader, bld, exs, pad_id, dev, budget, odir, base_spec, log):
    """peft smoke test: zero-init LoRA == base readout; fwd/bwd gives LoRA grads; save/reload/merge round trip."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    seqs = [build(bld, reader, e, 0, False) for e in exs]
    model.eval()
    with torch.no_grad():
        raw0, _ = forward_scores(model, reader, seqs, pad_id, dev)
        with model.disable_adapter():
            rawb, _ = forward_scores(model, reader, seqs, pad_id, dev)
    d0 = float((raw0 - rawb).abs().nan_to_num(0).max())
    model.train()
    l = item_losses(model, reader, seqs, pad_id, dev, "aug").mean()
    l.backward()
    g = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    gnz = sum(int(x is not None and x.abs().sum() > 0) for x in g)
    with torch.no_grad():                         # perturb B so that save/reload is a non-trivial round trip
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 1e-3)
    model.eval()
    with torch.no_grad():
        raw1, _ = forward_scores(model, reader, seqs, pad_id, dev)
    sdir = os.path.join(odir, "adapter", "smoke")
    model.save_pretrained(sdir)
    re_base = AutoModelForCausalLM.from_pretrained(base_spec["id"], revision=base_spec["rev"],
                                                   torch_dtype=torch.float32, attn_implementation="sdpa").to(dev)
    merged = PeftModel.from_pretrained(re_base, sdir).merge_and_unload().eval()   # as extract.load_model does
    with torch.no_grad():
        raw2, _ = forward_scores(merged, reader, seqs, pad_id, dev)
    d_re = float((raw1 - raw2).abs().nan_to_num(0).max())
    d_pert = float((raw1 - raw0).abs().nan_to_num(0).max())
    res = {"event": "smoke", "zero_init_vs_base_max_abs": d0, "loss": float(l), "lora_B_with_grad": gnz,
           "lora_B_total": len(g), "perturbed_vs_init": d_pert, "reload_merged_vs_live_max_abs": d_re,
           "PASS": bool(d0 < 1e-5 and gnz == len(g) and d_pert > 1e-4 and d_re < 1e-3)}
    log(res)
    json.dump(res, open(os.path.join(odir, "smoke.json"), "w"), indent=1, default=_json_default)


if __name__ == "__main__":
    main()
