# boost/ : train/test boosting harness for CodeMMLU (Qwen2.5-Coder 0.5B / 1.5B / 3B)

Protocol: `reports/09_boost_protocol.md` (pre-registered). This folder holds the frozen split, the GPU
feature extractor, and (later) the CPU method modules in `boost/methods/`.

| File | Device | What |
|---|---|---|
| `make_split.py` | CPU | Frozen split `split_v1` (protocol section 1): near-duplicate groups (exact question, question+choices, global MinHash char-5-gram Jaccard >= 0.8 on the template-stripped body), 25% TEST per stratum by group, 5 grouped CV folds, TRAIN_X / ROTSUB / TESTSUB / lora_train / lora_dev flags, refers_letters, Qwen prompt_len, leakage report. ~60 s. |
| `extract.py` | GPU | Scores items and saves readouts and features (protocol section 3). Views: direct, rot, choicesonly, cf, cloze, official, knn/knnrand/kshot; parts: trainx, test, rotsub, testsub, dev, pilot, mmlu_cs. |
| `check_equivalence.py` | GPU | Audit: extract readout == src_v4 `letter_scores` (notebook reference); batched == batch-1; rotation mapping; accuracy above chance. TRAIN_X fold 0 only. |

## Split outputs (`results/boost/`)

- `split_v1.json`: `{version, created, n, tokenizer, subsets, rule_c_threshold, sha256_test_uids, sha256_train_uids, items: {uid: {subset, group, stratum, part, fold, train_x, rotsub, testsub, lora_train, lora_dev, n_opt, refers_letters, prompt_len}}}`. It has NO gold labels. The item order is the canonical "split order": subsets alphabetical, then dataset row order.
- `gold_test.json` `{uid: gold_index}` is read ONLY by `boost/evaluate.py`. `gold_train.json` holds TRAIN gold.
- `test_leak.json`: per TEST uid, `max_cos` (char_wb 3-5 TF-IDF vs ALL of TRAIN), `argmax_uid`, `argmax_subset`, `near_dup_free` (cos < 0.8) and `leak_decile`. Also has a per-subset near_dup_free count.
- `split_log.json`: boilerplate lines, rule (c) statistics, the group histogram, cross-subset groups, the summary table and the sha256 of split_v1.json.

Frozen split, 2026-12-15 (rule c at 0.8; the largest group has 30 items, so the chaining guard was not triggered):
N = 19,877. One dataset item, `others/k10418`, is excluded because its gold 'C' has only 2 options.
TEST has 4,970 items, TRAIN 14,907, TRAIN_X 11,245, ROTSUB 1,581, TESTSUB 1,500, lora_train 3,798, lora_dev 953 and refers_letters 705.
Tokens (Qwen, prompt + " ("): TRAIN_X 2.76M, TEST 1.24M. There are 16,774 groups, 43 of them cross-subset (all among the knowledge subsets).
near_dup_free is 4,274 of 4,970 TEST items (test_leak.json; 4,302 was a typo). After the 2026-12-15 audit, `test_leak_v1b.json` adds an exact-Jaccard / identical-question check: near_dup_free_v1b is 4,272 (boost/leak_v1b.py).

## Feature files (`results/boost/<model>/<tag>/<view>_<part>.pt`)

Each file is a `torch.save` dict of numpy arrays in split uid order. Load it with `torch.load(p, weights_only=False)`.
Invalid letters (index >= n_opt) are -inf. Unused rotation rows are NaN.

Common keys:
- `uids`, `subset` (lists), `n_opt` int16, `gold` int16 (-1 on test / testsub / mmlu_cs)
- `letter_logp` f32[N,10]: the normalised readout log P(L), with P(L) = P(" L"|a) + P(" ("|a)·P("L"|p)
- `lp_sp` f32[N,10], `lp_paren` f32[N], `lp_bare` f32[N,10]
- `letter_mass` f32[N] = P(" (") + Σ_valid P(" L") at a
- `prompt_len` i32, `truncated` u8
- `meta`: model, revision, versions, layers, split / extract sha256, tok/s, peak GB, and the B0 TRAIN accuracy

Here a = n-2 is the last token of the prefill "The answer is", and p = n-1 is the appended " (" token.

`direct` view (adds hidden-state keys unless `--no_hidden`):
- `h_ans`, `h_par` f16[N,6,d]: the 6 selected layers at a and p. Index 0 is the embeddings; the last selected layer is the post-norm `last_hidden_state`.
- `lens_a` f16[N,L+1,11]: logit lens at a, gathered at [" A".." J", " ("].
- `lens_p` f16[N,L+1,10]: logit lens at p, gathered at "A".."J".
- `h_opt` f16[Σn_opt,6,d] with `opt_ptr` i64[N+1], `opt_tok` i32, `opt_spill` u8 and `opt_ok` u8: the option-end token states. `opt_ok` is the ordering assert; it must be 1 everywhere, as checked by the pilot.
- `mink20`, `mean_tok_lp` f32[N]: Min-K% (k = 20%) and the mean next-token log-prob over the user-message span. No extra forward pass is needed.
- Layers: qwen05 [6,12,15,18,21,24], qwen15 [7,14,18,21,24,28], qwen3 [9,18,22,27,32,36], llama1b [4,8,10,12,14,16].

Other views:
- `rot`: `rot_logp` / `rot_logp_disp` f32[N,7,10] and `rot_mass` f32[N,7]. Shift s shows original option (p+s) mod n at displayed position p. Row 0 is copied from `direct_<test|trainx>.pt` when that file exists. refers_letters and n=1 items have no shifts.
- `choicesonly`: the question is emptied (B10).
- `cf`: 3 content-free items per subset, with uids `cf/<subset>/<k>` (B2-iii).
- `cloze`: `cloze_sum` / `cloze_ntok` / `cloze_nchar` f32[N,10]. The user turn is the CodeMMLU template with an empty choices block; the assistant prefill is "The answer is:" + " " + option (B8).
- `official`: `gen_text` and `pred_regex` (-1 means unparsed), from greedy decoding of 256 tokens and the CodeMMLU regex (B0r).
- `knn` / `knnrand` / `kshot`: these read `results/boost/{knn_demos,knn_rand_demos,kshot_demos}.json`, in the form `{target_uid: {"demos": [{"uid", "letter"}|{"uid","shift"}], "cos", "dropped"}}`. They add `demo_uid`, `demo_cos` and `demo_dropped`.
- part `mmlu_cs`: needs `cais/mmlu` (downloaded on first use). Gold goes to `results/boost/gold_mmlu_cs.json`.

Shards (512 uids, split order) go in `.../shards/` and are skipped when present, so a crashed run resumes. Each run appends a log (`<view>_<part>.log`) with tok/s, q/s and peak GB per shard. On OOM a shard is retried at half the token budget.

`--limit N` / `--n_per_subset K` draw only from TRAIN_X fold 0. Use them for development; TEST is never touched by a limited run.

## Checks (all passed, 2026-12-15)
- The pilot (`--part pilot`, 200 TRAIN_X fold-0 items) passes on qwen05, qwen15 and qwen3; see `results/boost/<model>/pilot/pilot_checks_direct.json`. Results: tokens equal `apply_chat_template` + prefill + " (". Batched vs bs1 |Δlogp| <= 8e-5. Lens vs readout 4e-7. opt_ok = 100%. The 0.5B/1.5B/3B tokenizers, chat templates and letter ids are identical. Hook layer L equals last_hidden_state.
- `check_equivalence.py --model qwen05`: |ΔP| vs src_v4 `letter_scores` <= 1.5e-6 on 27 items from all 9 subsets; batched vs bs1 <= 1.2e-5.

## Measured throughput and projection (P6000, fp32, direct view with hooks + lens + Min-K%)

Measured on the dev run: `--part trainx --n_per_subset 40` = 317 TRAIN_X fold-0 items, 65.8k tokens, all 9 subsets.

| model | tok/s | q/s (dev mix) | peak GPU | trainx (2.76M tok) | test (1.24M tok) | total |
|---|---|---|---|---|---|---|
| qwen05 | 4,900 | 23.6 | 3.3 GB | 9.4 min | 4.2 min | 0.23 h |
| qwen15 | 1,675 | 8.1 | 8.6 GB | 27 min | 12 min | 0.66 h |
| qwen3 | 1,006 | 4.8 | 13.3 GB (budget 8192) | 46 min | 21 min | 1.10 h |

Total for direct trainx + test on all three models is about 2.0 GPU-h, plus about 1 min of model load per run.
Disk for the merged files is about 1.5 / 2.5 / 3.4 GB. Shards double that during a run and are deleted after the merge.

## Full-run commands (do not run before the protocol says so)

```bash
cd /home/diversity_project/codemmlu
source /home/diversity_project/atisri/SlothSpeech-main/yes/etc/profile.d/conda.sh && conda activate codemmlu
# one GPU: run the 6 jobs sequentially in ONE background chain (about 2.0 h)
nohup sh -c 'for m in qwen05 qwen15 qwen3; do
  python boost/extract.py --model $m --view direct --part trainx > results/boost/logs/${m}_direct_trainx.out 2>&1 || exit 1
  python boost/extract.py --model $m --view direct --part test   > results/boost/logs/${m}_direct_test.out   2>&1 || exit 1
done' > results/boost/logs/direct_chain.out 2>&1 &
```
Each command resumes from finished shards if it is re-run.

## M3 `boost/methods/m3_stack.py` (CPU)
Conditional-logit stacker (protocol section 5, M3). `--selftest` runs the gradient check, planted-prior PriDe recovery, a synthetic stacker test and a stub on the real `rot_pilot_lim30` smoke file. `--dev --model M` runs 5-fold grouped CV (`common.regroup_folds`) on the dev TRAIN_X file and writes `results/boost/dev/<M>/m3_stack_dev.json`. A full run, with no flags beyond `--model M`, needs `rot_rotsub.pt`, `rot_test.pt`, `direct_trainx.pt` and `direct_test.pt`. It also needs `preds/m1_probe_ans.npz` and `preds/m2_probe_opt.npz`, which must hold `oof_uids` and `oof_logp` covering ROTSUB plus a TEST 5-fold-average key named `logp_foldavg` (`test_logp_foldavg` and `foldavg_logp` are also accepted). If the fold-average key is missing, M3 falls back to the refit `logp` and logs a warning; if a preds file is missing, its feature is dropped and recorded in the meta.

## M4 `m4_knn_icl` (kNN 1-shot ICL, KATE; secondary)

| File | Device | What |
|---|---|---|
| `knn_build.py` | CPU | Demo selection. `--part test` writes `results/boost/knn_demos.json` (TEST, M4), `knn_rand_demos.json` (TESTSUB, B6) and `kshot_demos.json` (TESTSUB, B9; 3 demos, cap 2048). `--part dev` writes `results/boost/dev/*_dev.json` with targets = TRAIN_X fold 0 and pool = TRAIN_X folds 1-4. It takes about 35 s and uses only gold_train. |
| `extra_m4_knn_icl.py` | CPU | Dev-only wrapper around `extract.py` that keeps the model on CPU. It refuses non-limited parts. |
| `methods/m4_knn_icl.py` | CPU | Exposes `fit` / `predict` / `cv_report` / `report`. `--mode dev` reports on TRAIN_X fold 0. `--mode test` writes `preds/m4_knn_icl.npz` and, if `knnrand_testsub.pt` exists, `preds/b6_randdemo.npz`. `--selftest` runs a synthetic stub test. |

Retrieval: char_wb 3-5 TF-IDF (sublinear, min_df 2, 200k features), fit on the pool (TRAIN_X). It picks the top same-subset item with cos < 0.8 whose 1-shot prompt fits 3072 tokens (exact Qwen token count). The demo's options are rotated so its gold sits on the letter `Random(f"demo|{target_uid}")`; refers_letters demos are not rotated.

GPU jobs for the full run (P5), after `python boost/knn_build.py --part test`:
`extract.py --model $m --view knn --part test` and `--view knnrand --part testsub` (and `--view kshot --part testsub` for B9).
Then run `python boost/methods/m4_knn_icl.py --model $m --mode test`.

## M5 LoRA readout-SFT (`lora_train.py` GPU, `methods/m5_lora*.py` CPU)

- `boost/constraints.txt` pins torch 2.5.1+cu121 / transformers 4.57.6 / accelerate 1.15.0; peft 0.13.2 is installed with it.
- `lora_train.py --model M --variant {aug,noaug,lm} [--exclude_subset execution_prediction] [--seed S]` writes
  `results/boost/M/<tag>/` (tag `lora_s0`, `lora_noaug_s0`, `lora_lm_s0`, `lora_noexec_s0`): `adapter/ckpt_050`,
  `adapter/ckpt_100`, `adapter/best` (symlink, higher lora_dev accuracy, tie -> ckpt_100), `dev_acc.json`,
  `dev_logp_*.npz`, `train_log.jsonl`. `--run_test` then runs extract.py on `test` and `mmlu_cs` with `--no_hidden`.
  `--smoke` = peft smoke test (PASSED on qwen05/CPU), `--dry_steps 50` = pilot timing (writes `dry_run.jsonl`).
  `--device cpu --train_uids F --dev_uids F --out DIR` are for CPU development only.
- Input, readout and loss: identical sequence to the `direct` view; loss = -log normalised P(gold) with
  P(L) = P(' L'|a) + P(' ('|a)P('L'|p) (lm_head only at a and p). LoRA r16/a32/drop .05 on q,k,v,o,gate,up,down,
  AdamW 1e-4, wd 0, cosine with 3% warmup, chunks of 16 items per step, length-sorted micro-batches (4096 / 2048 tokens).
- GPU run order per model (protocol P1): `--smoke` (qwen05 only), `--dry_steps 50`, then
  `python boost/lora_train.py --model M --variant aug --run_test`, `--variant noaug --run_test`, `--variant lm --run_test`;
  qwen05 also `--exclude_subset execution_prediction --run_test` and seeds 1, 2 (P6).
- CPU: `python boost/methods/m5_lora.py --model M` (and `m5_lora_noaug.py`, `m5_lora_lm.py`, `m5_lora_noexec.py`)
  write `results/boost/M/preds/<method>.npz` (+ `preds_mmlu_cs/`). `methods/test_m5_lora.py` is a synthetic stub test.
- CPU development check (TRAIN only, qwen05): `results/boost/dev/qwen05/m5_cpu/` -- LoRA on 512 (`aug|noaug|lm/`) and
  1,024 (`n1024/aug|noaug/`) lora_train items, scored on the 317 TRAIN_X fold-0 dev items (`dev_uids_nps40.json`);
  `dev_report.json` per dir from `python boost/methods/m5_lora.py --dev_report DIR --base_file
  results/boost/dev/qwen05/train/direct_trainx_nps40.pt`; combined summary in `dev_summary.json`.
  B0 0.290; n1024 aug 0.379 (+8.8, CI [3.2,14.7]), noaug 0.404 (+11.4); n512 aug 0.290, noaug 0.360, lm 0.293;
  5-fold grouped-CV group x letter bias calibration on the same items 0.369.
- Fixed 2026-12-15: `dev_acc.json` was truncated (LoraConfig target_modules is a set -> json crash after the `best`
  symlink, which also skipped `--run_test`). Now set-safe and atomic. The 512-item `dev_acc.json` files were regenerated
  from `train_log.jsonl`.

## M2 `boost/methods/m2_probe_opt.py` (CPU, secondary)
Listwise per-option probe on `h_opt` (PCA-512 per layer, exact eigh PCA on TRAIN_X rows) + beta * letter_logp.
Full run (background, resumable from `results/boost/<model>/m2_ckpt/`):
`CUDA_VISIBLE_DEVICES="" nohup python boost/methods/m2_probe_opt.py --model qwen05 > results/boost/logs/m2_qwen05.out 2>&1 &`
Dev (train-only, regrouped 5-fold CV): add `--dev`. Writes `preds/m2_probe_opt.{npz,json}`; the npz has `logp`
(refit TEST), `oof_logp` (TRAIN_X), `test_logp_foldavg` (M3 TEST input) and `loso_test_logp`.
If M1's `preds/m1_probe_ans.json` exists, its best single layer at position a is used (else all 6 single layers).

## Shared CPU utilities and methods

- `common.py` (CPU): `load_split`, `load_view` (asserts split order and TEST gold == -1), `MODELS`, `LAYERS`, `SUBSET_GROUP`, `masked_log_softmax`, `cv_folds`, `item_groups`, `regroup_folds` (grouped 5-fold CV for fold-0-only dev files), `write_preds`. Add functions only; do not change existing signatures.
- `methods/m1_probe_ans.py` (CPU, secondary M1): masked multinomial linear probe on letter_logp + combined per-layer logit lens + PCA-512 standardised hidden states (P in {a, n-1}, S in {single, mid3, all6}). L2 grid {1e-4..1e-1} with the grid-edge rule; selection by 5-fold grouped CV on TRAIN_X. Interface: `fit(feats, labels, cfg) -> state`, `predict(state, feats) -> (pred, prob)`.
  - Full: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python boost/methods/m1_probe_ans.py --model qwen05 --jobs 8`. Writes `results/boost/<model>/preds/m1_probe_ans.npz` (TEST refit `logp`, `oof_logp`, `test_logp_foldavg` for M3) and three ablations `m1_probe_ans__abl_{lensonly,hidonly,logpbias}.npz`. Run it in the background (estimated 20-60 min per model on CPU).
  - Dev: `... --dev` uses `results/boost/dev/<model>/train/direct_trainx_nps40.pt` with nested grouped CV and writes `results/boost/dev/<model>/m1_probe_ans_dev.json`.
  - Use single-threaded workers (`OMP_NUM_THREADS=1`). Multi-threaded torch on the shared CPU was about 10x slower.

## Evaluation and reporting (`evaluate.py`, `report.py`, `run_full.sh`; CPU except run_full's GPU stages)
- `evaluate.py` is the ONLY reader of `gold_test.json`. Full mode fits every in-file baseline on TRAIN_X (B0, B1,
  B2-i/ii/iii, B3 from rot_test, B4 PriDe from ROTSUB, B5 surface features, B7 = B0+B5, B11 / B12 artifact
  baselines, CB* chosen by TRAIN_X 5-fold
  grouped CV among {B0, B2-i, B2-ii, B2-iii, B4} and logged to `eval_log.jsonl` before gold is opened), adds the
  TESTSUB baselines (B0r/B6/B8/B9/B10) when their views exist, loads every `results/boost/<m>/preds/*.npz`, and
  scores TEST once (a re-score of identical inputs needs `--rerun_reason`). Stats: paired cluster bootstrap
  (10k, groups within subset strata, seed 0) for micro and macro Delta vs B0 / CB* / B7 / B12, cluster sign-flip
  permutation p (Holm over the 6 primary tests), exact McNemar (descriptive), balanced-letter accuracy, ECE,
  concentration flag, near_dup_free / leak decile / Min-K% quartile breakdowns, MMLU-CS, success rule (with the
  D-B12 condition `CI_vs_B12>0`), D-KNOW slice (`know_*` columns; `know_endpoint` in eval_results.json).
  Outputs: `results/boost/{summary.csv, per_subset.csv, predictions.csv, eval_results.json, eval_log.jsonl}`.
- `evaluate.py --dev` never touches TEST: on the 317 dev items, outer 5-fold grouped CV, every baseline and method
  re-fit per outer fold with its hyperparameters chosen by an inner 4-fold grouped CV (nested). M1/M2 nested via
  their module primitives; M3 is a dev proxy (f1 + group x letter bias + f1 x group); M4 / B6 from the knn / knnrand
  dev views; M5 (qwen05 only) from the CPU LoRA dev runs (n1024, fixed ckpt_100). Outputs in
  `results/boost/dev/eval_dev/`; per-method OOF cache in `results/boost/dev/<m>/eval_cache/` (`--recompute`).
- `evaluate.py --gate` (D-GATE; train only, never opens gold_test.json): nested CV on the FULL TRAIN_X direct
  features `results/boost/<m>/base/direct_trainx.pt` (models without the file are skipped). Outer = the 5 split
  folds, inner = the 4 split folds of each outer training set. B0, B1, B2-i/ii (B2-iii if `cf_all.pt` exists), CB*,
  B5, B7, B11, B12, M1, M2 (nested), M3 restricted to the direct view (`m3_stack_norot`: f1 + nested M1/M2 + f7 +
  interactions) and the ablation `m3_stack__abl_f1f7inter`. Writes `results/boost/gate/{summary.csv,
  per_subset.csv, predictions.csv, eval_results.json, gate.md}` (Delta vs B0 / CB* / B12 with CIs, overall and on
  the 5 knowledge subsets); M1/M2 OOF cache in `results/boost/gate/cache/<m>/` (`--recompute`). Run it in the
  background: `CUDA_VISIBLE_DEVICES="" nohup python boost/evaluate.py --gate --jobs 48 > results/boost/logs/gate.out 2>&1 &`
  (runtime estimate in the protocol, "Changes 2026-12-15"). `--gate_file 'PATH/{model}/...pt'` reads another
  TRAIN_X file instead (code test on the dev files; output in `results/boost/dev/gate_filetest/`). `--outdir`
  overrides the output directory of --dev / --gate.
- `report.py [--dev]` writes the forest plots (gain vs B0, vs CB* and vs B12, 95% CI, 3 models) to `<results>/figs/` and
  `reports/10_boost_results.md` (`reports/10_boost_results_dev.md` for dev), incl. the success rule with the D-B12
  column and the D-KNOW table.
- `run_full.sh` (DO NOT run before the go-ahead): make_split (sha guard) -> GPU extract direct trainx/test for the 3
  models -> LoRA aug/noaug/lm (+ noexec, seeds) -> other views (cf, mmlu_cs, rot, TESTSUB views, knn) -> opted-in
  `boost/extra_*.py` (marker `# RUN_FULL: gpu`) -> CPU methods -> evaluate.py -> report.py, all sequential, logs in
  `results/boost/logs/<step>.out`. Stage switches: `SPLIT DIRECT LORA_DRY CPU_METHODS` default 1; `LORA VIEWS LATE EXTRA EVAL` default 0 and gated (see "Audit fixes" below).

## Critic pass, 2026-12-15 (before any TEST number)
- `run_full.sh` now VERIFIES the frozen split sha instead of re-running `make_split.py` (its `created` timestamp made
  the sha differ, so the old script would have overwritten `split_v1.json` and stopped). It skips steps whose outputs
  exist (safe to re-launch after a crash), runs 50-step LoRA dry runs first, checks free disk (>= 30 GB), and runs
  lora_noexec and seeds 1-2 last (cut first).
- `evaluate.py` adds B11 `b11_textprior` (no model) and B12 `b12_artifact_plus` (B0 + B11): answer-format artifacts
  found on TRAIN (gold option is the only one with trailing whitespace in code_repair / code_completion / FIM;
  execution_prediction answer strings have very unequal gold rates). Every table reports Delta vs B12. Also: M5 vs
  noaug/lm Deltas, lora_noexec on execution_prediction only, artifact diagnostics, test-max sensitivity.
  Full mode was smoke-tested on synthetic features with FAKE test gold in a scratch directory.

## Changes 2026-12-15 (user-approved, before any TEST number; protocol 09, last section)
- D-WS: `extract.strip_choices` removes trailing whitespace from every option before prompting (also in
  `knn_build.load_all`). All dev numbers above that were produced before D-WS (317-item dev features, eval_dev,
  M5 CPU dev runs) still contain the trailing-whitespace cue and are superseded; they are code tests only.
- B11 / B12: the trailing-whitespace flag (constant 0 after D-WS) is replaced by five label-free per-option format
  flags on the stripped options: `leading_ws`, `double_space`, `empty`, `ends_punct`, `has_newline`
  (`evaluate.opt_static`); the out-of-fold option-string prior `tprior` is unchanged. Constant columns get sd = 1.
- D-B12: success rule condition 5, CI lower bound of Delta vs B12 > 0 on every model.
- D-KNOW: Delta vs B0 / B12 (and CB*) with CIs on the 5 knowledge subsets, per model (secondary).
- D-GATE: `evaluate.py --gate` (above), to be run once the DIRECT stage has written `direct_trainx.pt`, before any
  LoRA / other GPU stage.
- dev mode changes: M2's PCA is now fitted per outer fold on the outer training items only (was: all 317 dev
  items, label-free); the M1/M2 cache signature includes a version tag, so old caches are recomputed.


## Audit fixes, 2026-12-15 (before the gate and any TEST number; protocol 09 "Audit fixes 2026-12-15")
- FULL mode is opt-in: `evaluate.py --final_test`. A bare `python boost/evaluate.py` prints usage. FULL refuses,
  before any TEST read, unless all of these hold: `results/boost/PROTOCOL_FROZEN.json` exists (the user writes it:
  `{"frozen_by", "date", "required_preds": [...]}`); `results/boost/gate/gate.md` and `results/boost/test_leak_v1b.json`
  exist; all 3 models are given; every required preds file exists; and no earlier `gold_opened`/`test_scored` event
  is logged (`eval_log.jsonl` or the mirror `ROOT/.boost_eval_log_mirror.jsonl`), unless `--rerun_reason` is given.
  A `gold_opened` event (sha256 of the code and every input) is fsync'd to both logs before gold_test.json is opened.
- `run_full.sh`: LORA/VIEWS/LATE/EXTRA/EVAL default to 0. They need `results/boost/gate/gate.md` and a user-written
  `results/boost/GATE_REVIEWED`. EVAL also needs `I_AM_SCORING_TEST_ONCE=1` and PROTOCOL_FROZEN.json. VIEWS stops
  on kNN demo files built by an older knn_build.py.
- `leak_v1b.py` (CPU, text only) writes `test_leak_v1b.json` (exact 5-shingle Jaccard + identical-question flags;
  `near_dup_free_v1b`, used by FULL mode) and `lora_exclude_v1b.json` (146 lora_train near-duplicates of TEST items,
  dropped by `lora_train.py`).
- B11/B12: new label-free flags `in_q_line` (FIM gold line is in the question), `lead_ws_z`, `blank_inside`,
  `inner_trail_ws`, `ends_colon`, `all_above`, `none_above`, `both_opt`, `none_tok`, `qoverlap`. Every B11 feature is
  pooled and x subset group; B12 adds f1 x group. B11 TRAIN_X CV: 38.0% -> 46.7%.
- New reported slices (Delta vs B0/CB*/B12 with CIs): `know_ndf`, `ndf`, `nofim` (FULL), `nofim` (gate).
- The --dev/--gate guard covers builtins.open, io.open, os.open and numpy's opener, matched by basename, realpath
  and inode. `common.regroup_folds` never splits a group across folds. `make_split.py --minhash v2` gives
  independent hashes for future splits, and it writes gold_test.json only into results/boost.
