"""Equivalence audit for boost/extract.py (GPU, TRAIN_X fold 0 only; never TEST).

  1. extract.py batched readout == src_v4 letter_scores (the notebook reference: unpadded, KV-cache path,
     P(" L") + P(" (L") scored token by token), max |dP| over valid letters;
  2. batched (right-padded, length-mixed) == batch-size-1 extract forward (letter log-probs and h_ans);
  3. rotation view: rotating by s and mapping back gives a valid distribution over ORIGINAL options;
  4. zero-shot letter accuracy on these items is above chance.
Picks 3 items per subset from TRAIN_X fold 0 (long execution_prediction / FIM items included).
Run: python boost/check_equivalence.py --model qwen05   (exit 1 on failure)
"""
import argparse, json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extract as X

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen05"); ap.add_argument("--per_subset", type=int, default=3)
a = ap.parse_args()
X.C = C = X.G.init(torch.float32)
split = X.load_split()
items = X.load_items(split)
uids = X.part_uids(split, "pilot", n_per_subset=a.per_subset)
exs = [items[u] for u in uids]
tok, model = X.load_model(a.model)
reader = X.G.LetterReader(tok)
spec = X.MODELS[a.model]
hooks = X.Hooks(model, spec["layers"], [reader.sp[x] for x in X.LET] + reader.paren, [reader.bare[x] for x in X.LET])
bld = X.Builder(tok, reader)
seqs = [bld.letter_seq(e, want_opt=True, want_span=True) for e in exs]
print(f"{len(exs)} items, prompt lengths {sorted(len(q['ids']) for q in seqs)}")
batched = X.letter_forward(model, hooks, reader, seqs, True, True, tok.pad_token_id)
fails, rows = [], []
for e, q, r in zip(exs, seqs, batched):
    n = len(e["choices"])
    lp, mass = X.readout(r, n)
    ref, ref_mass = C["letter_scores"](tok, model, q["ids"][:-1], e["labels"])         # ids without the ' (' token
    dP = max(abs(float(np.exp(lp[j])) - ref[L]) for j, L in enumerate(e["labels"]))
    r1 = X.letter_forward(model, hooks, reader, [q], True, True, tok.pad_token_id)[0]
    dlp = float(np.abs(X.readout(r1, n)[0][:n] - lp[:n]).max())
    dh = float(np.abs(r1["h_ans"].astype(np.float32) - r["h_ans"].astype(np.float32)).max() /
               np.abs(r1["h_ans"].astype(np.float32)).max())
    dmk = abs(r1["mink20"] - r["mink20"])
    rows.append((e["uid"], len(q["ids"]), dP, dlp, dh, dmk))
    if dP > 1e-3: fails.append(f"ref {e['uid']}")
    if dlp > 1e-3 or dh > 1e-2 or dmk > 1e-3: fails.append(f"bs1 {e['uid']}")
for row in rows:
    print("%-40s len %5d | |dP| vs src_v4 %.2e | dlogp batched-vs-bs1 %.2e | rel dh %.2e | d mink %.2e" % row)
# 3. rotation mapping
e = next(x for x in exs if len(x["choices"]) == 4)
q0 = bld.letter_seq(e); q1 = bld.letter_seq(X.rotated(e, 1))
r0, r1 = X.letter_forward(model, hooks, reader, [q0, q1], False, False, tok.pad_token_id)
disp = X.readout(r1, 4)[0]; orig = np.full(4, -np.inf)
for p in range(4): orig[(p + 1) % 4] = disp[p]
assert abs(np.exp(orig).sum() - 1) < 1e-5
assert X.user_text(X.rotated(e, 1)).count(f"(A) {e['choices'][1]}") == 1
print("rot: shift-1 prompt shows original option B at (A); P_orig =", np.round(np.exp(orig), 3), "direct =",
      np.round(np.exp(X.readout(r0, 4)[0][:4]), 3))
# 4. accuracy
acc = np.mean([X.readout(r, len(e["choices"]))[0].argmax() == e["gold"] for e, r in zip(exs, batched)])
chance = np.mean([1 / len(e["choices"]) for e in exs])
print(f"zero-shot acc on {len(exs)} TRAIN_X fold-0 items: {acc:.3f} (chance {chance:.3f})")
if acc <= chance: fails.append("accuracy at chance")
print("FAILURES:", fails or "none")
json.dump({"model": a.model, "rows": rows, "acc": float(acc), "fails": fails},
          open(os.path.join(X.RES, a.model, f"check_equivalence.json"), "w"), indent=1)
sys.exit(1 if fails else 0)
