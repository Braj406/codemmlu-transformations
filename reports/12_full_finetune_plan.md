# 12 — Full fine-tuning (M6) plan for CodeMMLU boost

Status: PLAN ONLY (draft for user/PI decision). Nothing here is frozen. Nothing was run on the GPU.
TEST gold (results/boost/gold_test.json) was not opened while writing this.
Date: 2026-12-16. Frozen protocol (09, 11, PROTOCOL_FROZEN.json) is unchanged by this plan.
Revised 2026-12-16 after an adversarial review. What changed:
- The B12 bar was recomputed: 1.5B, not 0.5B, is the binding model.
- The 1.5B memory margin was recomputed.
- Timings were rebuilt from the measured LoRA logs.
- The run-dir layout was made compatible with m5_lora.run.
- The Holm caveat in evaluate.py is now handled.
- Dev "better than LoRA" was moved to TEST.
- Unverified literature numbers were dropped.
- Control costs were corrected.
All checks were CPU-only. The GPU and TEST were not touched.

---

## 0. Plain-language summary (10 lines)

1. **What full FT is.** Today's method M5 (LoRA) freezes the model and trains a small add-on (about 9-30M numbers). Full fine-tuning (full FT) lets the training change all 0.5B / 1.5B / 3B numbers in the model.
2. **What "won't fit on the GPU" means.** During training, everything the optimizer needs must sit in the GPU's own 24 GB memory at the same time. With the usual optimizer (AdamW) in fp32 that is 4 numbers per parameter: the weight, its gradient, and two running averages. That is 16 bytes per parameter, before the working memory for the text being processed (activations). So 0.5B needs about 7.4 GiB, 1.5B about 23 GiB and 3B about 46 GiB. The card has 24 GiB, about 22 GiB usable. 1.5B and 3B therefore do not fit the plain way. (Standard mixed precision would not help here: it still needs about 16 bytes per parameter, and on this Pascal card half precision is 64x slower anyway. Only pure 16-bit or 8-bit optimizer states would halve it, and those need bf16 or bitsandbytes, which we do not have.)
3. **Correction:** saying that 0.5B "won't fit" was wrong. 0.5B fits with plain AdamW, using gradient checkpointing (about 9 GiB). Only 1.5B and 3B do not fit the plain way.
4. **How we make them fit (same math, different storage).** For 1.5B we update each weight the moment its gradient is ready, so the full gradient set is never stored. That needs about 20-22 GiB at peak, which is too close to the limit. So the plan budgets for the fallback of keeping the optimizer's running averages in the server's RAM (about 8.5 GiB on the GPU). For 3B we always keep the running averages in RAM (about 16-17.5 GiB on the GPU, and about 46-58 GiB of the 276 GiB of free host RAM). All three models use the same optimizer (fp32 AdamW). Only where its memory lives changes, and a CPU test confirms that the result is the same (max difference 3e-6).
5. **Why it might help.** LoRA has limited capacity. The literature finds that full FT clearly beats low-rank LoRA on large code and math training sets, but the gap is small ("comparable or slightly worse") on small classification tasks. For a narrow one-letter readout task with about 3.6k items, our honest expectation is **+0 to +3 points over M5 on dev**. This is a guess, not a measured number.
6. **Where the bar really is.** On dev, M5 beats B12 by +4.8 (0.5B), **+2.2 (1.5B)** and +3.6 (3B) points. So **1.5B is the binding model**, not 0.5B. Full FT has to add its gain there in particular.
7. **Risk.** Full FT overfits and forgets more than LoRA. Most of the "learn the format" gain is already captured by M5. More training data (3.6k to about 12.8k items) may be a bigger lever than full FT. Choosing the best of 6 settings on dev also inflates the dev number by roughly 1 point.
8. **Cost (rebuilt from the measured LoRA logs).** Stage A (same data as M5, 3 learning rates per model) takes about 9.5-11 GPU-hours, about 12 hours of wall time with margin. The optional Stage B (about 12.8k items) adds about 8-10.5 GPU-hours. The controls cost 2-6 GPU-hours each. All runs are sequential, overnight, in tmux, and start only after tonight's job has finished.
9. **Disk.** Full checkpoints are 2 / 6.2 / 12.3 GB, and 81 GB is free. By default we save no weights and score dev and TEST inside the training process.
10. **Rules and recommendation.** Everything is chosen on lora_dev only. The plan is pre-registered as addendum v2 and hashed before TEST is opened. M5 stays the frozen primary method, and success is judged against B12 on all 3 models. Run Stage A first. Add Stage B and its LoRA-on-B control only if you approve them now, because they must be in the frozen addendum before TEST is opened. M6 is a secondary method that is reported whether it wins or loses.

---

## 1. Goals and success criteria

- **Primary question:** does full-parameter readout-SFT (M6, `m6_fullft`) beat M5 LoRA, and does it clear the honest bar (B12) on **all three** models?
- **Success rule:** identical to protocol 09 §6.2, applied to M6 with no relaxation:
  - conditions 1-5, including the D-B12 condition (gain over B12 with CI), on qwen05, qwen15 and qwen3;
  - the AI-venue rule (5-10 pts) and the NLP-venue rule (4-8 pts) are computed by the unchanged `evaluate.success_rule`.
- **Multiple testing:** M6's three tests against B0 form their own Holm family. The original 6-test Holm family for M3/M5 is not changed.
  - Caveat (verified in evaluate.py:732): for a method outside PRIMARY, `success_rule` condition 2 uses `holm_p.get(..., perm_p_B0)`, which falls back to the **unadjusted** p.
  - So the M6 row of evaluate.py's success-rule table must not be quoted. `addendum_v2_analysis.py` recomputes condition 2 with the M6-family Holm p and reports that value as the M6 verdict.
  - This is safe for M5: Boot shares resample indices across methods (evaluate.py:478-500), so adding an m6 preds file does not change any M5 CI or p.
- **Pre-registered secondary endpoints:**
  - M6 vs M5 paired cluster-bootstrap CI and sign-flip p (B = 10,000, seed 0), on all TEST items, on ndf and on know;
  - mmlu_cs accuracy, as the forgetting/transfer check;
  - the predicted-letter distribution, as a letter-bias check.
- **Wording rule ("better than LoRA").** M6 is called "better than LoRA" only if the pre-registered TEST M6-vs-M5 paired CI excludes 0 on all 3 models. It is not judged on dev, because on dev M6 is the best of 6 configs while M5 was the better of 2 checkpoints, so the dev comparison favours M6 by construction. As a dev-only diagnostic we also report M6 at the **pre-declared default config (lr 1e-5, ckpt_100)** against M5. That comparison has no lr selection, so it is the fair dev comparison.
- **Where the bar sits.** The values are lora_dev (953 items) accuracy. "aug / noaug / lm" are the three M5 training variants, not views. B0 and B12 are one number per model (results/boost/gate2/gate2.md):

  | Model | B0 | B12 | M5 aug | M5 aug − B12 | M5 noaug | M5 lm |
  |---|---|---|---|---|---|---|
  | 0.5B | 29.9 | 49.8 | 54.7 | **+4.8** | 55.6 | 51.9 |
  | 1.5B | 49.8 | 61.7 | 63.9 | **+2.2** | 63.9 | 64.0 |
  | 3B | 59.9 | 65.7 | 69.3 | **+3.6** | 69.4 | pending |

  Gate 2 put the paired CI half-width vs B12 at about 3 points. So M5's margin over B12 is fragile on 1.5B and only moderate on 0.5B and 3B. **1.5B is the binding model for the "all 3 models" rule.** (An earlier draft of this plan compared M5 variants against the wrong models' B12 values. That draft concluded 0.5B was hardest, which is wrong.)

---

## 2. Memory: why it doesn't fit, and the per-model strategy

Parameter counts (tied embeddings, built on the meta device): 0.5B = 494M, 1.5B = 1,544M, 3B = 3,086M.

Bytes per parameter in fp32:

| Component | Bytes/param |
|---|---|
| Weight | 4 |
| Gradient | 4 |
| AdamW m | 4 |
| AdamW v | 4 |
| **Total** | **16** |

Measured LoRA peaks are 14.4 / 19.1 / 13.3 GiB. That is mostly activations, and gradient checkpointing (GC) cuts it to about 1-4.5 GiB.

### GPU GiB by strategy (estimates; activations with GC and a single summed backward per 16-item step)

| Strategy | 0.5B | 1.5B | 3B |
|---|---|---|---|
| Plain fp32 AdamW (16 B/param) | 7.4 static, about **8.9 total, FITS** | 23.0 static, NO | 46.0, NO |
| Frozen embed/lm_head + AdamW | 5.8 | about 22.4, marginal | 42.5, NO |
| AdamW in-backward on GPU (12 B/param + in-flight grad) | about 7.5, FITS | about **20-22, MARGINAL** (0-2 GiB margin; see below) | 35.7, NO |
| AdamW in-backward, m/v/master on CPU (offload) | about 3.5 | about 8.5 | about **16-17.5, FITS** |
| Adafactor in-backward (factored, about 4 B/param; `transformers.optimization.Adafactor` is installed; AdaLomo/`lomo_optim` is **not** installed and would have to be hand-written) | 2.4 | 6.6 | about 16-17.5, FITS (different optimizer) |
| 8-bit Adam (bitsandbytes) | n/a: bitsandbytes, deepspeed, torchao, apex, galore and lomo_optim are all not installed (checked by import), and installing is forbidden | | |

Usable ceiling is about 22 GiB (24 GiB card minus CUDA context and fragmentation).

**1.5B GPU in-backward peak, recomputed (GiB):**

| Item | GiB |
|---|---|
| Weights + m + v | 17.25 |
| Tied embedding grad: held for the whole backward, because the input embedding is the last op | 0.87 |
| Transient second partial grad of the tied weight (lm_head + embedding contributions, before they are summed) | up to 0.87 |
| Non-fused AdamW temporary for the embedding step (only if fused CUDA AdamW fails on sm_61) | up to 0.87 |
| GC checkpoints for ALL micro-batches of the step, because there is a single backward (max 7,033 padded tokens per step × 1536 × 28 layers × 4 B) | 1.13 |
| Working memory for one layer's recompute | about 0.5-1 |
| **Total allocated** | **about 20-22** |

On top of this, the CUDA context (about 0.4 GiB) and allocator fragmentation are not counted in `max_memory_allocated`. So the "20.6, 2-3 GiB margin" in the earlier draft was optimistic. The time budget (§5) therefore assumes the offload fallback for 1.5B.

**Checked on CPU (2026-12-16, torch 2.5.1):**
- `register_post_accumulate_grad_hook` exists.
- `torch.optim.AdamW(fused=True)` runs on CPU.
- A tiny tied-embedding Qwen2 (3 layers) trained 3 steps with non-reentrant GC, 2 micro-batches, ONE summed backward and per-parameter fused AdamW in the hook matches standard per-micro-batch backward + AdamW: max |diff| 2.9e-6 at lr 1e-2, and the weights stay tied.
- Fused **CUDA** AdamW on sm_61 cannot be checked without the GPU. It is a dry-run item.

### Chosen strategy (one optimizer for all sizes, so the optimizer is not a confound)

| Model | Optimizer | Placement | GC | micro_budget | Est. GPU GiB | Host RAM |
|---|---|---|---|---|---|---|
| 0.5B | fp32 AdamW, wd 0 | GPU, in-backward (per-param) | on | 4096 | about 7.5 | small |
| 1.5B | fp32 AdamW, wd 0 | GPU, in-backward, **only if the dry-run `max_memory_reserved` is ≤ 21 GiB on the worst-case step**; otherwise CPU offload (expected) | on | 2048 | about 20-22 (offload: about 8.5) | about 25 GiB if offloaded |
| 3B | fp32 AdamW, wd 0 | m, v on pinned host RAM; fused CPU AdamW inside the grad hook; weights copied back | on | 2048 | about 16-17.5 | about 46 GiB of 276 (about 58 with the ckpt_050 copy) |

The dry-run memory rule (applies to every model):
- Use `torch.cuda.max_memory_reserved()`, not `max_memory_allocated()`. lora_train.py logs only the allocated value.
- The 50 dry-run steps must **include the step with the most padded tokens** (max 7,033 for the 2048 budget, 8,623 for 0.5B, from the LoRA logs). Run that chunk first. The 50 steps are taken in the training order, so a random 50 steps would usually miss it.
- The dry run must cover at least one full optimizer step of the tied embedding.
- Pinned host memory of about 35 GiB is needed for 3B. `ulimit -l` is 64 MiB. cudaHostAlloc is normally not bound by that limit, but the dry run must confirm the allocation.

Why the in-backward pattern is exact:
- Forward all micro-batches of the 16-item chunk under non-reentrant GC, sum the losses, then do ONE backward.
- Each parameter's AdamW step runs in `register_post_accumulate_grad_hook`.
- This was validated on CPU against standard accumulation plus AdamW: max |diff| 1.7e-7 after 3 steps. It was re-checked independently with fused CPU AdamW (2.9e-6 at lr 1e-2).
- The pattern stays exact under GC recompute. A parameter's hook fires only after every use of that parameter (all micro-batches, and both lm_head and embedding for the tied weight) has finished backward. So no later recompute or saved tensor sees an updated weight.
- The cost of this exactness: global gradient clipping is impossible in-backward. M5 also has clipping effectively off (clip at 1e9), so nothing changes.
- The tied embedding/lm_head weight was updated exactly once and stayed tied.

Placement, GC and micro_budget change memory and speed only, not the math. This is declared in the addendum together with the smoke-test thresholds (§6).

All embeddings stay trainable (true full FT). Freezing them would also freeze the tied letter-readout rows, which changes the method, not just the memory.

---

## 3. Data options

| | A: M5 uid set | B: TRAIN minus lora_dev, cleaned |
|---|---|---|
| Items | **3,652** (lora_train minus v1b exclusions) | **12,838** |
| Prompt tokens | 0.80M | 2.91M |
| Purpose | Clean LoRA-vs-full comparison (only the parameterization changes) | Matches B12's label budget (about 11.2k TRAIN_X labels) |
| New leakage work | none (reuses lora_exclude_v1b.json) | new text-only filter `leak_v2_fullft.py` |
| Training steps (1 epoch, 16/step) | 229 | about 803 (3.5x steps; **3.64x tokens**, which drives time) |

How B is built, starting from 13,954 items:
1. Remove 699 near-duplicates of TEST, using the v1b rule widened to the whole pool. It reads TEST question and option text only, never labels.
2. Remove 79 near-duplicates of lora_dev items that the cross-fold grouping missed.
3. Apply the prompt_len ≤ 1024 cap. This leaves 12,838.

B's subset mix is close to TEST's proportions. The rare subsets get almost no new data.

The B counts (699 / 79 / 12,838) come from a draft computation. `leak_v2_fullft.py` must reproduce them, and the addendum records the reproduced numbers and the file sha.

Disclosed note on the M5 items that are near-duplicates of lora_dev items:
- The count depends on the rule. The v1b rule gives 23. The gate-2 E-filter (results/boost/gate2/lora_train_E.json) gives 30: M5's 3,652 minus gate-2's 3,622.
- The direction of any dev bias is **not established**. The gate-2 LoRA, trained without those 30 items (fixed ckpt_100), scored 55.0 / 65.5 / 70.0 on lora_dev, which is not lower than M5's 54.7 / 63.9 / 69.3.
- A keeps these items anyway, so the M5-vs-M6 pairing stays identical. B removes them.

**Recommendation:**
- **Stage A (data A) is the primary M6 (`m6_fullft`).**
- **Stage B is an optional secondary (`m6_fullft_all`).** It runs one config per model, at the lr chosen in Stage A.
- If B is wanted, it must be declared in the addendum now.
- B confounds two things: it changes the data and the parameterization together. Without a matching "LoRA on B" run we cannot tell which one helped. A LoRA-on-B run costs about 5 GPU-h extra (LoRA train time × 3.64, plus scoring); see the decision list.
- LoRA-on-B needs no edit to frozen code: `lora_train.py --train_uids B.json --out results/boost/<model>/lora_all_s0`. Its in-script v1b exclusion is a no-op on B. Its CPU wrapper (`methods/m5_lora_all.py`) is new and hashed in the addendum. The `m5_lora_` prefix makes evaluate.py classify it as a control, which is what it is.

---

## 4. Hyperparameters and pre-registered grid (dev-only selection)

Kept identical to M5 (boost/lora_train.py):
- Readout template, forced-letter loss (-log normalised P(gold)), cyclic option-shift augmentation (key `aug|seed|epoch|uid`).
- Effective batch 16 items, 1 epoch, cosine schedule with 3% warmup, AdamW with weight decay 0.
- Clipping off (clip at 1e9; norm logged only).
- Checkpoints evaluated at 50% and 100%; a tie keeps ckpt_100.

Changes from M5 (unavoidable):
- All parameters trainable.
- Lower learning rate.
- No LoRA dropout (attention dropout is already 0).

**Grid (Stage A, each model, seed 0):**
- lr ∈ {5e-6, 1e-5, 2e-5} × checkpoint ∈ {ckpt_050, ckpt_100}, which gives 6 dev-scored configs per model.
- Run order within a model: 1e-5, then 5e-6, then 2e-5.

**Selection rule:**
- Pick the highest lora_dev accuracy (main view).
- Ties go to the lower lr, then to ckpt_100.
- A NaN or diverged run (loss NaN/inf, or dev accuracy below B0 dev) is invalid and is never retried with other settings.

**Budget-cut rule:**
- If time forces cuts, drop configs in reverse run order (2e-5 first).
- Cuts are based only on throughput measured in the dry runs, never on any accuracy.

**Report:**
- dev optimism (selected minus grid mean);
- all 6 dev numbers per model.

**Stage B:**
- One run per model at the Stage A lr.
- Choose only ckpt_050 vs ckpt_100 on lora_dev.
- Its dev is uncontaminated by B's training data, because the 79 cross-fold duplicates are removed.

**Why this grid:**
- The literature puts full-FT AdamW optimum at 1e-5 to 5e-5 for large data and 7B models, and lower for small data.
- Using 1 epoch, the same schedule and the same checkpoint rule as M5 means only lr is tuned.
- **This comparison is not budget-matched.** M5 used one pre-registered lr (1e-4) and chose between 2 checkpoints. M6 chooses among 6 configs. A reviewer will point this out. Mitigations:
  - (i) The pre-declared default config (lr 1e-5, ckpt_100) is reported next to the selected one, on dev and on TEST (secondary).
  - (ii) Optional LoRA lr-grid control {5e-5, 2e-4} on data A, about 4 GPU-h (decision list).
- Selection-noise scale: the lora_dev SE is about 1.6 pts (binomial, n = 953). Configs are paired on the same items, so their differences are less noisy, but the max over 6 still carries about +0.5-1.5 pts of optimism. Calibrate this against the M5 seed spread from qwen05 lora_s1/s2 (tonight's queue) before quoting it.
- 3B's M5 dev rose from 66.8 (ckpt_050) to 69.3 (ckpt_100), so 1 epoch may under-train 3B. The epoch count stays fixed at 1 to match M5; this is disclosed, not tuned.
- Seeds: seed 0 only by default. 2 extra seeds of the selected config is a decision item (about 6 GPU-h).

---

## 5. Run list, GPU-hour estimates and order

One GPU, strictly sequential. Nothing starts until tonight's `full` tmux queue has finished and nvidia-smi shows the GPU idle.

**Measured LoRA breakdown** (results/boost/<model>/lora_s0/train_log.jsonl, queue_full.out, 2026-12-15):

| Model | LoRA train steps | 2 dev evals | test + mmlu_cs extract | Total wall | GC in LoRA? |
|---|---|---|---|---|---|
| 0.5B | 7.9 min | about 1.8 min | 4.2 min | 14.5 min | no |
| 1.5B | 17.1 min | about 3.8 min | 11.8 min | 34 min | no |
| 3B | 46.2 min | about 6 min | 20.3 min | 74 min | yes |

**Scaling rule.** Counting units of one forward pass F:
- LoRA without GC costs about 2F per step (forward + input-grad backward).
- LoRA with GC costs about 3F.
- Full FT with GC costs about 4F, because it also computes weight grads.
- So full-FT training time is about 2x LoRA's for 0.5B/1.5B, and about 1.33x for 3B.
- CPU offload adds per step a PCIe round trip (grads down, weights up; about 12 GB/s) plus a fused CPU AdamW pass over p, g, m, v. That is about 1-2 s/step for 1.5B and 3.5-5 s/step for 3B when not overlapped (229 steps on data A).
- B multiplies training time by 3.64 (tokens). Scoring time is unchanged.

| Model | Train-only (A) | Per run incl. scoring (A) | Per run (B) |
|---|---|---|---|
| 0.5B | 0.2-0.27 h | 0.3-0.4 h | 0.85-1.1 h |
| 1.5B | 0.57 h (GPU) / 0.7-0.77 h (offload) | 0.85 h / 1.0 h | 2.3-3.1 h |
| 3B | 1.25-1.6 h | 1.7-2.0 h | 5.0-6.3 h |

(The earlier draft listed per-run figures smaller than its own train-only upper bounds for 1.5B and 3B. This table fixes that.)

| # | Step | Device | Est. hours |
|---|---|---|---|
| 0 | Smoke tests on 0.5B (CPU; see §6) and leak_v2 filter (CPU, text-only) | CPU | 0 GPU-h (about 1-2 h CPU) |
| 1 | Dry runs: 50 steps each for 0.5B, 1.5B, 3B, starting with the worst-case (max padded tokens) chunk. Measure `max_memory_reserved`, s/step, offload overlap, fused CUDA AdamW on sm_61, and the pinned allocation; decide 1.5B GPU vs offload by the 21 GiB rule. **No dev or TEST scoring.** | GPU | about 0.7 |
| 2 | **Freeze addendum v2** (hash all new scripts, the exclude file, and the measured placement decisions). The user signs. | — | — |
| 3 | Stage A 0.5B: lr 1e-5, then 5e-6, then 2e-5 | GPU | 0.9-1.2 |
| 4 | Stage A 1.5B: same order | GPU | 2.5-3.0 |
| 5 | Stage A 3B: same order | GPU | 5.1-6.0 |
| 6 | Selection + promotion (CPU), detailed below | CPU | 0 |
| 7 | (opt) Stage B: 0.5B, then 1.5B, then 3B at the Stage A lr | GPU | 8.2-10.5 |
| 8 | (opt) controls from the decision list. Each is pre-registered in the addendum, with a new hashed wrapper script where frozen code lacks the option | GPU | LoRA-on-B about 5; LoRA lr grid about 4; LoRA r=256 about 2-2.5; 2 extra seeds about 6 |
| 9 | Single joint TEST scoring via `eval_v2_preflight.py` (M5 + M6 + any registered controls together) | CPU | — |

**Step 6, selection and promotion:**
- Each run writes to its own flat tag dir, `results/boost/<model>/fullft_lr<lr>_s0/`.
- The CPU promotion script copies the selected run's `direct_test.pt` and `direct_mmlu_cs.pt` into `results/boost/<model>/fullft_s0/`. It also writes a `dev_acc.json` there: the full 6-config grid, `best`, and the selection rule. This is the layout `m5_lora.run()` reads (`<model>/<tag>/dev_acc.json` and `direct_test.pt` with `meta.adapter` set). The earlier draft used nested `fullft/<run_id>/` dirs, which `m5_lora.run` cannot read.
- Only the selected config gets a `preds/m6_fullft.npz`. Non-selected runs must **never** write into `preds/`, because evaluate.py globs and scores every `preds/*.npz`. The pre-declared default config, if it differs from the selected one, is written as `preds/m6_fullft__default.npz`; the `__` makes evaluate.py classify it as an ablation, not a method.

- **Stage A total:** about 9.5-11 GPU-h including the dry runs, about 12 h of wall time with margin. That is one long night, or two short ones.
- **Stage A + B:** about 18-22 GPU-h. **With all controls:** add 2-17 GPU-h.

### Queue mechanics (`boost/queue_fullft.sh`, new file)

- Runs inside a new tmux session `fullft`. It is started by the user, not by an agent, while another job holds the GPU.
- It refuses to start if `nvidia-smi` shows another process on the GPU.
- **Resumable at run granularity.** Each run writes `results/boost/<model>/fullft_lr<lr>_s0/DONE` after its outputs are complete. The queue skips runs with DONE and restarts unfinished runs from scratch, as LoRA does. No optimizer state is saved: weights + m + v would take 8 / 25 / 37 GB, which would breach the 30 GB free-space guard for 3B.
- **Disk guard:** `MIN_FREE_GB=30` is checked before each run and before any weight save. If free space is below the guard, it stops cleanly. It never deletes anything.
  - Checked 2026-12-16: 81 GB free on `/`. The HF cache (141 GB) and results share that disk.
  - Per-run output is small (LoRA 3B run dir: 245 MB, mostly TEST shards). So 9-15 runs use about 2-4 GB, and even saving all three selected checkpoints (20.5 GB) leaves about 55 GB free.
- **Weights:**
  - Default: no checkpoint is written. ckpt_050 is kept in host RAM (≤ 12.3 GB) until both dev evals are done. TEST and mmlu_cs are scored in-process for the dev-chosen checkpoint only.
  - Optional: save the final selected checkpoint per model as fp32 safetensors, 20.5 GB in total, for reproducibility and the extract_full path.
- Stale-shard handling is copied from lora_train.py:328-334.
- Logs: `train_log.jsonl` (loss, grad-norm computed in the hook, peak GiB, s/step), `dev_acc.json`, and a meta block with the addendum sha.

---

## 6. Code to write (new files only; nothing frozen is edited)

| File | Role |
|---|---|
| `boost/full_ft_train.py` | Trainer. `import lora_train as LT` and reuse `LT.build`, `LT.shift_for`, `LT.micro_batches`, `LT.forward_scores`, `LT.item_losses(variant="aug")`, `LT.score`, `LT.acc_of`, `LT.base_decoder`. Copies verbatim (with a unit test asserting equality): the data block (218-246, incl. v1b exclusion and group-overlap assert), the schedule (261-265), and the selection rule (308). New code: single summed backward under non-reentrant GC; per-parameter AdamW in `register_post_accumulate_grad_hook`, with the lr set from the cosine schedule each step; optional CPU offload of m/v (pinned buffers, fused CPU AdamW, grads copied on a side stream); grad-norm logging in the hook. |
| `boost/extract_full.py` | Wrapper: replaces `extract.load_model` with a loader that returns a full-FT model (from a saved directory, or the live in-memory model when called in-process), then calls the unchanged `extract.main`. Output shards are byte-format identical to M5's, and `meta.extract_sha256` still records the frozen extract.py. |
| `boost/methods/m6_fullft.py` | Thin wrapper over m5_lora (like m5_lora_noaug.py): `main(method="m6_fullft", tag_default="fullft_s0", extra_meta=...)`. Writes `preds/m6_fullft.npz` and `preds_mmlu_cs/m6_fullft.npz`. Must NOT be named `m5_lora_*`, or evaluate.py would treat it as a control. |
| `boost/leak_v2_fullft.py` | Copy of the leak_v1b rule (top-50 TF-IDF, cos ≥ 0.8, or 5-shingle Jaccard ≥ 0.8, or whitespace-normalised identical question), widened to the Stage B pool and also run against lora_dev. Uses `extract.load_items` (TEST gold = -1). Writes `results/boost/fullft_exclude_v2.json`. Must reproduce v1b exactly on the lora_train pool, as a self-check. |
| `boost/eval_v2_preflight.py` | Checks `PROTOCOL_ADDENDUM_V2.json`: the hashes of every new file, the hash of PROTOCOL_FROZEN.json, and that all `required_preds_v2` exist. Refuses on any mismatch. Then runs the unchanged `evaluate.py --final_test --models qwen05 qwen15 qwen3` once. |
| `boost/addendum_v2_analysis.py` | Runs after that single scoring and never opens gold_test.json. Reads `eval_results.json` and `predictions.csv`. Computes the M6 Holm family, **re-evaluates success-rule condition 2 for M6 with the M6-family Holm p** (evaluate.py uses the unadjusted p for non-PRIMARY methods), and computes the M6-vs-M5 paired bootstrap (`evaluate.Boot`, B = 10,000, seed 0) for both the selected and the default config. |
| `boost/promote_fullft.py` | CPU. Applies the §4 selection rule to the dev_acc.json files of the 3 lr runs and builds `<model>/fullft_s0/` (§5 step 6). It refuses if any run lacks DONE, and never writes non-selected runs into `preds/`. |
| `boost/methods/m5_lora_all.py`, `boost/lora_r256.py` + `boost/methods/m5_lora_r256.py` | Only if the corresponding controls are approved. LoRA-on-B uses frozen lora_train.py via `--train_uids/--out`. r=256 needs a wrapper that imports lora_train and overrides the LoraConfig rank (lora_train.py hard-codes r=16; it must not be edited). r=256 on 1.5B needs GC on, because the LoRA 1.5B peak is already 19.1 GiB. |
| `boost/queue_fullft.sh` | Queue (§5). |

### How predictions reach evaluate.py (compliant, no edits)

- evaluate.py's `run_full` globs `results/boost/<model>/preds/*.npz` and hashes every file into the `gold_opened` event.
- A name like `m6_fullft` is classified as a method (secondary, not in PRIMARY). It automatically gets `success_rule`, deltas vs B0/CB*/B7/B12 with CIs, the know/ndf/nofim slices, and MMLU-CS.
- What evaluate.py does not give M6 (Holm in its own family, M6-vs-M5) is supplied by `addendum_v2_analysis.py`.
- The frozen run_full.sh EVAL stage is **not** used for the TEST look. Only `eval_v2_preflight.py` is.

### Smoke tests (CPU, 0.5B, before freezing; pass thresholds go into the addendum)

1. Readout at initialisation equals B0 (`dev_logp_init`).
2. Loss on a batch equals `LT.item_losses` (< 1e-6).
3. In-backward AdamW matches reference AdamW over 3 steps (< 1e-5), with and without offload, and the tied weights stay identical.
4. In-process scores equal the extract_full-from-disk scores (< 1e-5).
5. The m5_lora.run `meta.adapter` assertion (line 81) is satisfied by the in-process path. If not, the selected checkpoint must be saved to disk, and the plan uses the optional 20.5 GB save.

---

## 7. Leakage safeguards

- TEST labels are never read. All new scripts load items via `extract.load_items`, which sets TEST gold to -1 and drops the answer. The leak filter reads TEST question and option text only.
- No new script may open `gold_test.json`. `eval_v2_preflight.py` is the only path to it, through unchanged evaluate.py, once.
- All selection (lr, checkpoint, Stage B checkpoint, 1.5B placement) uses lora_dev or throughput only. TEST and MMLU-CS predictions are produced but not looked at until the single joint scoring.
- Stage B removes 699 TEST near-duplicates and 79 lora_dev near-duplicates. Stage A reuses v1b, and its 23-30 lora_dev near-duplicates (the count depends on the rule) are disclosed.
- MMLU-CS gold (`gold_mmlu_cs.json`) is also not read by any training, selection or promotion script. mmlu_cs is a TEST-like endpoint.
- TEST predictions of non-selected configs stay in their run dirs and never enter `preds/`, so evaluate.py cannot score them, and there is no post-hoc choice among configs.
- Tonight's queue (`boost/queue_full.sh`) runs with `EVAL=0` and does not open TEST (checked). The addendum can therefore still be filed as pre-registered after it finishes.
- Other methods are unaffected: B1-B12, CB*, M1-M4 and ROTSUB are separate pipelines. near_dup_free_v1b is computed against all of TRAIN, so the ndf slice stays valid.
- Before freezing, the addendum checks `eval_log.jsonl` and its mirror for any `gold_opened` event. If one exists, the addendum cannot be filed as pre-registered.
- Letter bias: report the predicted-letter distribution. Cyclic shift augmentation is kept.

---

## 8. Pre-registration addendum v2 (text to freeze before TEST is opened)

To be written as `reports/12_protocol_addendum_v2.md`, together with the marker `results/boost/PROTOCOL_ADDENDUM_V2.json` (signed by the user, like PROTOCOL_FROZEN.json):

> **Addendum v2 to the CodeMMLU boost protocol (09/11).**
> 1. *Status.* Date: ____. gold_test.json has not been opened. There is no `gold_opened` event in eval_log.jsonl or its mirror. The M5 lora_dev results (variants aug/noaug/lm: 0.5B 54.7/55.6/51.9, 1.5B 63.9/63.9/64.0, 3B 69.3/69.4/__; B12 49.8/61.7/65.7) were seen and motivate this addendum. The frozen protocol is unchanged, and M5 remains the primary method.
> 2. *Hypothesis.* M6 `m6_fullft` is full-parameter readout-SFT. Its input, loss, augmentation, schedule, epoch count, batch and checkpoint rule are identical to M5 (lora_train.py sha 85ce6be9…). It differs only in: all parameters trainable, learning rate, and no LoRA dropout. [If approved: secondary M6b `m6_fullft_all` on data B.]
> 3. *Data.* A: the M5 uid set (3,652). [B: 12,838 items; fullft_exclude_v2.json sha ____; removed 699 TEST-near-dup / 79 dev-near-dup; prompt_len ≤ 1024.]
> 4. *Grid and selection.* lr {5e-6, 1e-5, 2e-5} × {ckpt_050, ckpt_100}, seed 0. Select by max lora_dev accuracy; ties go to the lower lr, then ckpt_100. A NaN/diverged run is invalid with no retry. Budget cuts follow reverse run order and depend on throughput only. The pre-declared default config (lr 1e-5, ckpt_100) is also reported, as ablation `m6_fullft__default`. Only the selected config enters `preds/m6_fullft.npz`. [B: lr fixed to A's choice; ckpt chosen on dev.]
> 5. *Implementation.* fp32 AdamW for all models. Optimizer-in-backward (exact per-16-item steps). GC on. 3B uses CPU-offloaded m/v. 1.5B placement is ____ (from the dry run). Smoke-test thresholds are as in plan §6. These settings affect memory only, not the math.
> 6. *Endpoints.* The 09 §6.2 success rule (conditions 1-5 incl. D-B12) on all 3 models. A separate 3-test Holm family vs B0. Condition 2 is evaluated with this family's Holm p, by addendum_v2_analysis.py, not with evaluate.py's unadjusted fallback. "Better than LoRA" requires the TEST M6-vs-M5 CI > 0 on all 3 models. Secondary: M6-vs-M5 paired cluster-bootstrap CI and sign-flip p (B = 10,000, seed 0) on all/ndf/know; mmlu_cs; letter distribution. A positive M6 result cannot replace M5's headline. All outcomes are reported, whether positive or negative.
> 7. *Execution.* A single joint TEST scoring of M5 + M6 via eval_v2_preflight.py. No M6 rerun after TEST, except under the 09 bug-fix rule.
> 8. *Hashes.* full_ft_train.py, extract_full.py, methods/m6_fullft.py, promote_fullft.py, leak_v2_fullft.py, eval_v2_preflight.py, addendum_v2_analysis.py, queue_fullft.sh, fullft_exclude_v2.json, any approved control wrappers (methods/m5_lora_all.py, lora_r256.py, methods/m5_lora_r256.py), this file, and PROTOCOL_FROZEN.json. Approved controls are listed by name in `required_preds_v2`.

---

## 9. Honest expectations (literature)

- **LoRA vs full FT gap.**
  - "LoRA Learns Less and Forgets Less" (2405.09673) finds that low-rank LoRA "substantially underperforms" full FT on code/math, with about 100k-example IFT and 20B-token continued pretraining. The exact HumanEval gaps in the earlier draft (−8 to −19) were not re-verified and should be checked in the paper's tables before being quoted.
  - On small classification tasks, the abstracts report LoRA as "comparable or slightly worse" (2405.13181) or even better on some tasks (2308.07282, multilingual news classification). No point gap is quoted here.
  - The earlier "about 5 points on SuperGLUE (BAdam table)" claim was not verified. BAdam (2404.02827) reports MT-bench and math in its abstract. The claim is dropped.
- **Our setting.** We have a one-letter readout and 3.6k items, and most of the gain is format learning (B0 to M5 is +25 points on 0.5B). The expected M6-vs-M5 gain is **about +0 to +3 dev points**. It may also be zero or negative: full FT overfits faster and forgets more (2405.09673, 2410.21228), so watch the lm view and mmlu_cs.
- **Reviewer concern ("training on the test task", 2407.07890).** Gains must be reported over B12, not just B0, because artifact and format learning inflates fine-tuning gains.
- **More data may matter more than full FT.** Data B (3.5x items, 3.64x tokens) is plausibly a larger lever than switching to full FT. No paper isolates this for MCQ.
- **No prior work fine-tunes on CodeMMLU.** The CodeMMLU paper (2410.01999) is evaluation-only, so there is no external anchor for the expected gain.
- **Bottom line.** Full FT is unlikely on its own to lift 1.5B's +2.2-point dev margin over B12 to a clear 5-10-point AI-venue result, and 1.5B is the model that decides "all 3". Its main value is answering the obvious reviewer question: "is LoRA capacity the bottleneck?"

---

## 10. Risks and fallbacks

| Risk | Detection | Fallback (pre-registered) |
|---|---|---|
| 1.5B OOM on GPU in-backward (0-2 GiB margin, recomputed) | Dry-run `max_memory_reserved` > 21 GiB on the worst-case step | CPU offload (same math), decided before freezing; the time budget already assumes it |
| 3B offload too slow or OOM | Dry run s/step > 3x LoRA, or OOM | (a) Report 0.5B/1.5B full FT + 3B with M5 LoRA, labelled as such; M6 success is then judged on 2 models only and cannot claim "all 3". (b) Adafactor in-backward on 3B (`transformers` Adafactor is installed; AdaLomo is not and would need a hand-written, smoke-tested implementation; lr 5e-4 to 1e-3), which uses a different optimizer and must be named in the addendum if wanted |
| Pinned host allocation refused (`ulimit -l` 64 MiB) | Dry run | Pageable host buffers (slower), or offload via non-pinned copies; timing re-measured |
| Fused CUDA AdamW untested on sm_61 | Smoke/dry run | Per-parameter non-foreach AdamW |
| Divergence at 2e-5 | NaN or dev < B0 | Run marked invalid, no retry (rule) |
| Disk fills (81 GB free) | MIN_FREE_GB = 30 guard | No weights saved by default; stop cleanly, never delete |
| Overfit/forgetting | lm view, mmlu_cs | Report; no extra tuning after TEST |
| GPU busy (tonight's queue) | nvidia-smi | Queue refuses to start |
| Dev selection optimism (6 configs, dev SE about 1.6 pts) | Grid mean vs selected; default config vs selected | Report it. The TEST estimate for the selected model stays unbiased, and "better than LoRA" is judged on TEST, not dev |
| Unfair tuning budget (M6 3 lrs, M5 1 lr) | — | Report the default config; optional LoRA lr-grid control |

---

## 11. Decision list for the user

1. **Approve Stage A** (M6 on the M5 data, 3 lrs × 3 models, about 9.5-11 GPU-h, about 12 h of wall time)? *Recommended: yes.*
2. **Include Stage B** (`m6_fullft_all`, about 12.8k items, about 8-10.5 GPU-h) in the addendum now? It cannot be added after TEST is opened. *Recommended: yes, as secondary, if you can spare a second night.*
3. **If B: also run LoRA on B** (`m5_lora_all`, about 5 GPU-h), so the effect of more data can be separated from the effect of full FT? *Recommended: yes if you approve B; otherwise B is uninterpretable on that point.*
4. **Optional LoRA r=256 control** (about 2-2.5 GPU-h; needs a new wrapper because lora_train.py hard-codes r=16). The literature says higher-rank LoRA narrows the gap. *Optional.*
5. **Optional LoRA lr-grid control** ({5e-5, 2e-4} on data A, about 4 GPU-h), so M5 gets the same lr tuning as M6. Without it, the fair comparison is M6's pre-declared default config (reported anyway). *Optional; recommended if a reviewer-proof "LoRA vs full FT" claim matters.*
6. **Seeds:** seed 0 only, or 2 extra seeds for the selected config (about +6 GPU-h)? *Recommended: seed 0 for the TEST claim, and extra seeds on dev only if time allows.*
7. **3B fallback:** if 3B offload fails, choose between (a) reporting 3B with LoRA and claiming only 2 models, or (b) pre-registering Adafactor (installed via transformers) for 3B now. *Recommended: pre-register (b) as a named fallback, with (a) as the final fallback.*
8. **Save weights?** Default: none. Option: save the selected checkpoint per model (20.5 GB in total; disk allows it, about 55 GB would stay free). *Recommended: save 0.5B and 1.5B only (8.2 GB).*
9. **Timing of TEST:** confirm that TEST stays sealed until the M6 runs finish and a single joint M5 + M6 scoring is done. The alternative is to score M5 now and give up M6 as pre-registered. *Recommended: wait.*
10. **Who signs the addendum marker:** the user, after the dry runs and before any Stage A run, as for PROTOCOL_FROZEN.json.
