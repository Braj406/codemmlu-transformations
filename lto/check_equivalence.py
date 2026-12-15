"""Audit: the batched LTO code must reproduce the notebook's reference implementation.
  1. stage-2 letter probs (batched, padded)  == src_v4 letter_scores (one sequence, KV-cache path)
  2. pooled latent thought (batched, padded) == the same pooling on an unpadded single forward
  3. left-padded batched greedy generation   == unpadded greedy generation of the same prompt
  4. the one-shot CoT prompt contains the demo's gold answer and the target's verbatim CodeMMLU cot template
Run: python lto/check_equivalence.py   (exit code 1 on any failure)
"""
import os, sys, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lto_generate as G

C = G.init(torch.float32)
from transformers import AutoTokenizer, AutoModelForCausalLM
spec = C["MODELS"]["llama3.2-1b"]
tok = AutoTokenizer.from_pretrained(spec["id"])
if tok.pad_token_id is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(spec["id"], torch_dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
reader = G.LetterReader(tok); stop = C["stop_token_ids"](tok, model)
fails = []

ev, pool = G.load_subset("dbms_sql", 3, 8)
ev2, pool2 = G.load_subset("code_repair", 2, 4)
exs = ev + ev2
prompts = [tok(G.cot_prompt(tok, ex, (pool if ex["subset"] == "dbms_sql" else pool2)[i % 4]), add_special_tokens=False).input_ids
           for i, ex in enumerate(exs)]

# 3. padded batched greedy == unpadded greedy
gens_b, _ = G.generate(model, tok, prompts, 40, 0.0, stop, seed=0)
for p, gb in zip(prompts, gens_b):
    gs, _ = G.generate(model, tok, [p], 40, 0.0, stop, seed=0)
    same = sum(a == b for a, b in zip(gs[0], gb)) / max(1, len(gs[0]))
    print(f"[gen] prompt {len(p)} tok: batched vs single greedy token agreement {same:.2f}")
    if same < 0.9: fails.append("generation")      # fp32 padding can flip a near-tie late; 0.9 catches real bugs

# 1 + 2. letter probs and pooling
seqs = []
for ex, p, g in zip(exs, prompts, gens_b):
    trig = tok(C["_trigger"](ex["labels"]), add_special_tokens=False).input_ids
    seqs.append({"ids": p + g + trig, "out_start": len(p), "out_end": len(p) + len(g), "labels": ex["labels"]})
batched = G.score_and_pool(model, reader, seqs)
for s, (pb, mb, hb) in zip(seqs, batched):
    pr, mr = C["letter_scores"](tok, model, s["ids"], s["labels"])
    dp = max(abs(pb[L] - pr[L]) for L in s["labels"]); dm = abs(mb - mr) / max(mr, 1e-12)
    single = G.score_and_pool(model, reader, [s])[0][2]
    dh = (hb.float() - single.float()).abs().max().item() / single.float().abs().max().item()
    print(f"[score] max |dP| {dp:.2e}  rel d(mass) {dm:.2e}  pooled rel diff {dh:.2e}  shape {tuple(hb.shape)}")
    if dp > 1e-3 or dm > 1e-2: fails.append("letter probs")
    if dh > 1e-2: fails.append("pooling")
    assert hb.shape == (model.config.num_hidden_layers, model.config.hidden_size)

# 4. prompt content
ex, demo = ev[0], pool[0]
txt = G.cot_prompt(tok, ex, demo)
assert f"The answer is ({demo['answer']})." in txt and "Let's think step by step." in txt and ex["question"][:50] in txt
assert txt.count("<|begin_of_text|>") == 1, "double BOS"
print("[prompt] one-shot CoT prompt OK; tail:\n" + txt[-300:])

print("FAILURES:", sorted(set(fails)) if fails else "none")
sys.exit(1 if fails else 0)
