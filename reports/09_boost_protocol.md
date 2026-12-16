# 09 - Pre-registered protocol: train/test boosting on CodeMMLU (Qwen2.5-Coder 0.5B / 1.5B / 3B)

Status: PRE-REGISTERED, version 2 (2026-12-15). v1 was written earlier the same day. v2 revises it after an
internal critique, BEFORE any code in boost/ exists and before any model has scored a CodeMMLU item under this
protocol (no `boost/` directory, no `results/boost/` directory at revision time). The changes are listed in
"Changes after critique" (section 11) and logged in the Deviations log. From now on every change goes in
the Deviations log with date, reason and whether it was made before or after any TEST number was seen.
Changes made after seeing TEST numbers can be reported only as exploratory.

Goal (from the PI): split CodeMMLU into train and test, fit methods on train, and report on held-out test.
Target: at least +4 accuracy points (NLP venue; +5 to +10 for an AI venue) over the standard zero-shot
baseline, holding on EACH of Qwen2.5-Coder-0.5B/1.5B/3B-Instruct.

What a gain "over B0" means here (stated up front, and repeated in the paper): part of any gain over the
zero-shot forced-letter baseline B0 is letter-prior recalibration. Small Qwen models have strong letter and
position bias, and the gold letters are skewed. A claim therefore needs to beat B0 AND the best
train-selected calibration baseline (co-primary condition, section 6). A balanced-letter check is also
required.

Inputs used to design this: reports/07, reports/08, lto/README.md, results/lto/AUDIT_README.md, the four
research-agent briefs and the critique of v1. Facts measured on CPU on 2026-12-15 that fix design choices:
- Size and length per subset (rendered zero-shot user prompt, chars: mean / p95). api_frameworks 701 (274/394),
  code_completion 164 (1361/2562), code_repair 76 (1126/2090), dbms_sql 389 (416/863),
  execution_prediction 6006 (1364/4346), fill_in_the_middle 2129 (1371/2203), others 1371 (391/772),
  programming_syntax 6216 (390/701), software_principles 2826 (437/889).
- Token volume, measured with the Qwen tokenizer (chat wrapper + default system prompt + prefill + " ("):
  5.07M tokens for all 19,878 items (not the 6.0M estimated in v1). Per subset: execution_prediction 2.53M
  (mean 421, p95 1201, max 2225), fill_in_the_middle 0.84M (p95 635), programming_syntax 0.87M,
  software_principles 0.43M, others 0.18M, code_completion 68k (p95 748), api_frameworks 67k, dbms_sql 52k,
  code_repair 24k. Only 10 items (all execution_prediction) exceed 2048 tokens zero-shot.
- Option counts range from 1 to 7. Nearly all items have 4; 5-7 options occur in under 0.5% of items. Over all
  options: 1,155 span several lines, 375 have trailing whitespace, 98 are empty.
- Gold letters are mildly skewed (D is under-represented: programming_syntax A/B/C/D = 1752/1711/1568/1153).
- Duplicates. Distinct normalised question texts: software_principles has 2356 of 2826, programming_syntax
  5908 of 6216, execution_prediction 5502 of 6006. The largest exact-question group has 8 items.
- Qwen tokenizer (verified on the 1.5B tokenizer only; the 0.5B/3B tokenizers are re-checked in the pilot):
  " (" = [320]; " (A" = [320, 32] = " (" + "A"; " A" = [362]; "The answer is" = [785, 4226, 374];
  " (A)." = [320, 32, 568]. In the rendered prompt the option lines start with the merged token "(A" (id 4346),
  not a separate "(". Qwen has no BOS; pad = <|endoftext|> 151643. The default chat template inserts the system
  prompt "You are Qwen, created by Alibaba Cloud. You are a helpful assistant." We keep it. User content is
  not stripped by the template. The v4.1 audit found about 1e-5 of the readout mass on " A"; nearly all of it
  goes through " (" followed by the bare letter at position n-1.
- Model configs (num_hidden_layers, hidden_size): 0.5B 24/896, 1.5B 28/1536, 3B 36/2048 (all tie embeddings).
- transformers 4.57.6: `check_model_inputs(tie_last_hidden_states=True)` replaces `hidden_states[-1]` with
  `last_hidden_state`, so `hidden_states[L]` is POST-final-norm. The pre-norm residual of layer L is not exposed.
- Cache: 1.5B is fully cached. The 0.5B and 3B snapshots hold only config.json (no weights, no tokenizer,
  no chat template), so the GPU engineer downloads full snapshots first (about 1 GB and 6.2 GB). MMLU
  (`cais/mmlu`) is not cached and is downloaded for the external check. meta-llama/Llama-3.2-1B-Instruct is
  cached.
- Env: transformers 4.57.6, torch 2.5.1+cu121, accelerate 1.15.0, sklearn 1.9.1. peft and datasketch are NOT
  installed. Do not install datasketch (we use our own MinHash). peft is installed only for M5, with a
  constraints file (section 5, M5).

---------------------------------------------------------------------------------------------------------

## 1. Split (boost/make_split.py, CPU, deterministic, no model except the tokenizer for lengths)

1. Load each of the 9 subsets in alphabetical order (HF `Fsoft-AIC/CodeMMLU`, split `test`). Normalise every
   row with src_v4 `_norm_example` (via `lto_generate.init()`). Set uid = `f"{subset}/{task_id}"` and assert
   it is unique (N = 19,878).
2. Normalise text: `q_norm = re.sub(r"\s+", " ", question.strip().lower())`. `c_norm` is the tuple of sorted,
   normalised choices.
3. Template-stripped body (used for near-duplicate detection and for the leakage report). Split every
   question into lines and normalise each line (strip, collapse whitespace, lower-case). A line is
   BOILERPLATE if its normalised form occurs in at least max(20, 1% of the subset) items of the same subset.
   `body = "\n".join(non-boilerplate lines) + "\n" + "\n".join(sorted normalised choices)`. Log the number of
   boilerplate lines per subset and 3 example lines each.
4. Group near-duplicates with union-find. Union two items if:
   - (a) they have the same q_norm (global, across subsets); or
   - (b) they have the same (q_norm, c_norm) (global); or
   - (c) GLOBAL (across all subsets): both bodies have at least 50 chars and their character 5-gram Jaccard
     on `body` is at least 0.8. Find candidates with our own MinHash over all 19,878 bodies:
     - 128 hashes h_k(x) = (a_k*crc32(x) + b_k) mod (2^61-1), with a, b drawn from np.random.default_rng(0);
     - LSH with 32 bands x 4 rows;
     - verify each candidate pair with exact Jaccard.

   A group's stratum is the most common subset among its members (ties: alphabetical first).
   Before freezing, log: number of groups, size histogram, number of cross-subset groups and their sizes and
   subset pairs (in particular code_completion / code_repair / fill_in_the_middle). Chaining guard, decided
   now and based on structure only: if the largest group has more than 50 items, rule (c) is re-run with
   threshold 0.85, and this is logged. No other change is allowed.
5. Assign TEST (25% per stratum subset, by group). For each subset, shuffle the groups whose stratum is that
   subset with `random.Random(f"split_v1|{subset}")`, then move groups into TEST in that order until the TEST
   item count reaches `round(0.25*n_stratum)`. Everything else is TRAIN. Expected: TEST about 4,970, TRAIN
   about 14,900.
6. Make 5 CV folds inside TRAIN (the same folds for every method). Per subset, shuffle groups with
   `random.Random(f"fold_v1|{subset}")` and assign each group to the fold with the fewest items so far
   (ties go to the lowest index). Store `fold` 0-4 for TRAIN; TEST has -1.
7. TRAIN_X, the training items we extract features for (a GPU budget cap, decided now) = all of TRAIN except:
   - execution_prediction keeps groups in `random.Random(f"trainx_v1|{subset}")` order until it has at least
     2,500 items;
   - programming_syntax does the same until it has at least 3,000 items.

   Expected size about 11,200.
8. ROTSUB, the training items for rotation features. Per subset, take groups of TRAIN_X in
   `random.Random(f"rotsub_v1|{subset}")` order until there are at least 200 items, or the whole subset if
   smaller. Expected about 1,700.
9. TESTSUB: a stratified subset of TEST, sampled per subset with `random.Random(f"testsub_v1|{subset}")`.
   Total 1,500, proportional to TEST sizes, with at least 20 per subset (or the whole subset if smaller).
   Used for the TESTSUB-only baselines (B0r, B6, B8, B9, B10).
10. LoRA flags (deterministic, consumed by lora_train.py and extract.py `--part dev`):
    - `lora_train` = TRAIN_X items with fold != 0, taking groups in `random.Random(f"lora_v1|{subset}")`
      order until 600 per subset (all if smaller), and prompt_len <= 1024;
    - `lora_dev` = TRAIN_X items with fold == 0, groups in `random.Random(f"loradev_v1|{subset}")` order until
      150 per subset (all if smaller).
11. `refers_letters` (option semantics depend on letter order) is set if any choice matches either:
    - `(?i)\b(all|none|both|neither)\s+of\s+(the\s+)?(above|these|them|the\s+options)\b`, or
    - `\b[A-G]\s*(and|&|or|,)\s*[A-G]\b`, or `(?i)\boption\s*\(?[A-G]\)?(?![a-z])`.

    (The v1 pattern matched "optional"; the lookahead fixes it.) Log the count (about 3.5%) and 10 examples.
12. `prompt_len` per uid: the zero-shot chat prompt length with the Qwen2.5-Coder tokenizer (CPU), including
    prefill and " (". Stored in the split file and used for the budget re-projection, LoRA filtering and kNN
    length fitting.
13. Write:
    - `results/boost/split_v1.json` = `{version:"split_v1", created, n, sha256_test_uids, sha256_train_uids,
      items: {uid: {subset, group, part:"train"|"test", fold, train_x, rotsub, testsub, lora_train, lora_dev,
      n_opt, refers_letters, prompt_len}}}`. No gold labels.
    - `results/boost/gold_test.json` = `{uid: gold_index}` for TEST only.
    - `results/boost/gold_train.json` = `{uid: gold_index}` for TRAIN.
    - Print the split summary table, the group log of step 4 and the sha256 of split_v1.json, and paste them
      into the Deviations log as "split frozen".

    Gold index = position of the gold letter in the original option order (0 = A).
14. Leakage report (printed and kept, never used for selection), in `results/boost/test_leak.json`:
    - For each TEST item, the max cosine to ANY TRAIN item (all subsets), with TfidfVectorizer(char_wb,
      ngram (3,5), sublinear_tf) fit on the TRAIN `body` texts (template-stripped, step 3). Also store the
      argmax train uid and its subset.
    - `near_dup_free` = TEST items with max cosine < 0.8. Report its size per subset.
    - `leak_decile` = decile of max cosine over TEST (pre-registered for the Delta-by-decile curve, section 6).

Blinding:
- Only `boost/evaluate.py` reads `gold_test.json`. Feature files store gold = -1 for TEST items.
- `common.load_view` asserts gold == -1 for every TEST uid it returns.
- Method modules must never open `gold_test.json`, the HF dataset or src_v4/lto. The review check is
  `grep -nE "gold_test|load_dataset|answer|src_v4|lto_generate" boost/methods/*.py`, which must return nothing
  (or only lines a reviewer has explained in the review log).

Test is touched once: each method writes its TEST predictions once, from the configuration selected on TRAIN
CV. `evaluate.py` appends every evaluation to `results/boost/eval_log.jsonl`, with a timestamp and the
sha256 of the prediction file.

Bug-fix rule: a rerun after any TEST number has been seen is allowed only for a bug that is DETECTED AND
VERIFIED on TRAIN data or a synthetic check (never by test accuracy). The Deviations log and the paper
appendix then report both the pre-fix and post-fix TEST numbers, with the two eval_log sha256 entries.

---------------------------------------------------------------------------------------------------------

## 2. Baselines (same TEST items, same readout unless stated; inference cost in forward passes per item)

| id | what | test items | cost (fwd/item) |
|---|---|---|---|
| B0 | zero-shot forced-letter readout (PRIMARY reference) | TEST | 1 |
| B0r | official CodeMMLU generation + regex parser | TESTSUB | 1 + generation |
| B1 | per-subset majority gold letter | TEST | 0 |
| B2 | train-fit calibration (i/ii/iii) | TEST | 1 (+ content-free) |
| B3 | cyclic permutation averaging | TEST | n |
| B4 | PriDe prior | TEST | 1 |
| B5 | choices-only surface features, no model | TEST | 0 |
| B6 | 1-shot random demo | TESTSUB | 1 (longer prompt) |
| B7 | artifact-aware stack B0 + B5 | TEST | 1 |
| B8 | cloze option likelihood | TESTSUB | n |
| B9 | 3-shot random demos | TESTSUB | 1 (longer prompt) |
| B10 | choices-only prompt with the model (partial input) | TESTSUB | 1 |

- B0 `b0_zeroshot`: verbatim CodeMMLU zero-shot template, chat format, assistant turn prefilled with
  "The answer is". P(L) = P(" L") + P(" (")*P("L" | " ("), normalised over the item's valid labels, argmax.
  The prefill and readout are fixed now and are not changed after seeing data (see 3.4 on letter_mass).
- B0r `b0r_official`: CodeMMLU's own zero-shot prompt, greedy generation (max_new_tokens 256), CodeMMLU's
  regex answer parser verbatim; unparsed counts as wrong. On TESTSUB, all 3 models. Reported next to B0 so
  our numbers anchor to the paper and leaderboard. Not used for any success decision.
- B1 `b1_prior`: always predict the per-subset majority gold letter in TRAIN_X, restricted to valid labels.
- B2 `b2_calib`: calibration of the B0 letter log-probs. Candidates:
  - (i) Batch Calibration (2309.17249): subtract the per-subset mean of letter_logp over TRAIN_X, per letter;
  - (ii) bias-only vector scaling: per-subset-group letter bias b[g, L] and a global temperature T, fit by
    maximum likelihood on TRAIN_X;
  - (iii) contextual calibration (2102.09690): per subset, the mean letter probability on 3 content-free
    inputs ("N/A", "", "[MASK]" as question and as every choice), from the `cf` view; divide and renormalise.
    No training labels.

  The variant is chosen by 5-fold CV accuracy on TRAIN_X. Subset groups (also used later):
  KNOW = {api_frameworks, dbms_sql, others, programming_syntax, software_principles}, EXEC =
  {execution_prediction}, FIM = {fill_in_the_middle}, GEN = {code_completion, code_repair}.
- B3 `b3_permavg`: cyclic-permutation averaging (2309.03882, 2308.11483) over all n shifts, mapped back to the
  original options; `refers_letters` items use shift 0 only. No training. Costs n forwards.
- B4 `b4_pride`: PriDe (2309.03882). Letter prior from ROTSUB items with n_opt = 4 (all shifts):
  1. ens[o] = mean over shifts of logp_orig_s[o];
  2. r_{s,d} = logp_disp_s[d] - ens[(d+s) mod n];
  3. log prior[d] = log_softmax(mean over items and shifts of r_{s,d}).

  Test score = direct logp[j] - log prior[j] (j < 4; other n use the first n prior entries, renormalised).
  1x test cost. For the TRAIN_X CV accuracy needed by CB* (below), the prior for fold k is estimated on
  ROTSUB items outside fold k and applied to fold k's direct logp.
- B5 `b5_choicesonly`: NO model. Conditional logit over option surface features, fit on TRAIN_X:
  option char length z-scored within the question, length rank, is_shortest, is_longest, mean char-3-gram
  Jaccard to the other options, has_digit, a letter one-hot per subset group.
- B6 `b6_randdemo`: 1-shot prompt with a random same-subset TRAIN_X demo that fits the length cap
  (same fitting rule as M4), on TESTSUB.
- B7 `b7_artifact`: conditional logit on [B0 letter_logp, B5 features], fit on TRAIN_X with L2 chosen by
  5-fold CV. The artifact-aware baseline: every method reports its Delta over B7 (required secondary).
- B8 `b8_cloze` (2210.12353): user = the question text only (no choices block), assistant prefill
  "The answer is:" followed by the option text. Score = mean per-token log-prob of the option text
  (token-length normalised; primary cloze variant, decided now). Unnormalised and char-normalised variants
  are also reported. TESTSUB, all 3 models.
- B9 `b9_kshot`: 3 random same-subset TRAIN_X demos (seed `random.Random(f"kshot|{uid}")`), each rotated
  so its gold is on a seeded uniform letter (as M4), dropping demos from the end until the prompt fits
  2048 tokens; TESTSUB.
- B10 `b10_choicesprompt`: zero-shot template with the question field set to the empty string (choices
  only), same readout; TESTSUB. A partial-input control: accuracy well above chance means the options alone
  give the answer away.

Cheap-baseline references (decided now):
- CB* (CO-PRIMARY reference) = the candidate in {B0, B2-(i), B2-(ii), B2-(iii), B4} with the highest 5-fold
  CV micro accuracy on TRAIN_X, per model. It is chosen on TRAIN only and logged before any TEST evaluation.
- Test-max sensitivity: the best TEST accuracy among B1-B4 and B7 (full TEST), and among those plus B8 and
  B9 on TESTSUB. Reported as a sensitivity check only (it is chosen on test and upward-biased).
- Every results table carries the cost column above, so cost-matched comparisons (1x vs n x) are explicit.

Not run: CoT, self-consistency and CoT plus latent reward (LTO). On Llama-1B, CoT single 38.5 < direct 43.8,
and majority vote 44.8 was not significantly above direct. The CodeMMLU paper reports CoT lowering accuracy,
and k=8 CoT on 3B over the test set would cost more than 30 GPU-hours.

---------------------------------------------------------------------------------------------------------

## 3. GPU harness: boost/extract.py (GPU code besides boost/lora_train.py)

### 3.1 CLI
```
python boost/extract.py --model {qwen05,qwen15,qwen3,llama1b}
                        --view {direct,rot,knn,knnrand,kshot,cf,cloze,choicesonly,official}
                        --part {trainx,test,rotsub,testsub,dev,pilot,mmlu_cs}
                        [--tag base] [--adapter DIR] [--no_hidden] [--limit N]
                        [--token_budget N] [--max_bs 64]
```
- Model registry inside extract.py (do NOT use src_v4 `C["MODELS"]`, which has no Coder 0.5B/3B entries):
  qwen05/qwen15/qwen3 = Qwen/Qwen2.5-Coder-{0.5B,1.5B,3B}-Instruct, llama1b = meta-llama/Llama-3.2-1B-Instruct,
  each with a pinned snapshot revision recorded after download.
- `--adapter` loads a peft LoRA adapter (M5 scoring). `--tag` names the output subfolder (`base`,
  `lora_s0`, `lora_noaug_s0`, `lora_lm_s0`, `lora_noexec_s0`, ...).
- Part `pilot` = the first 200 TRAIN_X items of fold 0 in split order. Part `dev` = `lora_dev` items.
  Part `mmlu_cs` = the external set (section 6.4). Parts `--limit` runs used to build synthetic files for CPU
  development are also drawn from TRAIN_X fold 0. TEST is never scored before the frozen code runs.
- Loading: fp32, `attn_implementation="sdpa"` (fall back to `"eager"` if it errors), eval mode,
  `torch.inference_mode()`.
- Reuses `lto_generate.init()`, `user_prompt(ex,"codemmlu_zeroshot")`, `chat()`, `C["DIRECT_PREFILL"]` and the
  `LetterReader` token checks. Do not modify `lto/`: import from it.
- Feature capture uses forward HOOKS, never `output_hidden_states=True`. Hooks on every decoder layer (and the
  embedding output and `model.norm`) gather only the rows needed: position a, position n-1 and the
  option-end tokens. The per-layer logit lens is computed inside the hook at those 2 positions only.
  `model.model(...)` is called; `lm_head` is applied only at needed positions (and, for Min-K%, in chunks of
  256 positions over the user-question span).
- Token budget per batch: 16384 for qwen05/qwen15/llama1b, 8192 for qwen3. `torch.cuda.max_memory_allocated`
  is logged per shard. On OOM the shard is retried with half the budget, and this is logged.
- Batching: within a shard, sort by length and cut batches by the token budget. Right padding. Append the
  " (" token to every sequence (as `lto_generate.score_and_pool`). The answer position is a = n-2 (last token
  of "The answer is") and the paren position is n-1.
- Length cap: 2048 tokens (3072 for knn/knnrand/kshot views, with the batch budget halved). The src_v4
  `max_prompt_chars = 6000` cut already applies. If a zero-shot sequence still exceeds the cap, cut the
  question text from the end, keep the choices and set `truncated = 1` (about 10 items).
- Shards: contiguous chunks of 512 uids in SPLIT ORDER for the part; length sorting happens only inside a
  shard. Shards are written to `.../shards/<view>_<part>_<k>.pt`; existing shards are skipped. The merge
  asserts that the merged uids equal the split order exactly. tok/s per shard goes to `.../<view>_<part>.log`.

### 3.2 Pilot (mandatory, per model, part `pilot`, view direct, tag `pilot`)
It must assert:
- (a) the tokens equal `apply_chat_template(..., tokenize=True)` + prefill ids + " (";
- (b) letter log-probs from batched and batch-size-1 runs agree within 1e-3 on 20 items;
- (c) the combined last-layer lens readout, log(exp(lens_a[L][" L"]) + exp(lens_a[L][" ("] + lens_p[L]["L"])),
  renormalised over valid letters, equals `letter_logp` within 1e-3;
- (d) the option-end token check (3.3) passes on all 200 items;
- (e) the vocab size, the chat_template string and the LetterReader ids of 0.5B and 3B equal those of 1.5B;
- (f) the hook-captured layer-L state at a equals `last_hidden_state[a]` within 1e-4.

It reports measured tok/s, peak memory and median / p10 `letter_mass` per subset. The budget (section 7) is
re-projected from measured tok/s times the per-part token counts from the split file. These pilot rows are
TRAIN items; nothing in the pilot is used to choose a method.

### 3.3 Selected layers and output format
Layers (index 0 = embedding output, l = output of decoder layer l, L = post-norm `last_hidden_state`;
`final_is_normed = True` in meta):
- qwen05 (L=24): [6, 12, 15, 18, 21, 24]
- qwen15 (L=28): [7, 14, 18, 21, 24, 28]
- qwen3  (L=36): [9, 18, 22, 27, 32, 36]
- llama1b (L=16): [4, 8, 10, 12, 14, 16] (only needed if hidden states are extracted; the replication is
  run with `--no_hidden`).

Outputs go to `results/boost/<model>/<tag>/<view>_<part>.pt` (torch.save of a dict; ragged data uses pointer
arrays), in split uid order.

Conventions: invalid letters (index >= n_opt) are -inf in every logp array. Unused rotation rows are NaN
(whole row). Downstream code uses nanmean over shifts. Loaders call `torch.load(..., weights_only=False)`.

Common keys (every view):
- `uids`: list[str] (N); `subset`: list[str]; `n_opt`: int16[N]
- `gold`: int16[N] (gold index for TRAIN parts; -1 for test, testsub and mmlu_cs)
- `letter_logp`: float32[N, 10], log of the normalised readout P(L) over valid labels, in displayed order for
  the unrotated prompt (= original options).
- `lp_sp`: float32[N, 10], log P(" L") at a; `lp_paren`: float32[N], log P(" (") at a; `lp_bare`:
  float32[N, 10], log P("L") at n-1.
- `letter_mass`: float32[N] (unnormalised P(" (") + sum_L P(" L") at a); `prompt_len`: int32[N];
  `truncated`: uint8[N]
- `meta`: model id, snapshot revision, torch/transformers/peft versions, dtype, layers, sha256 of
  split_v1.json, sha256 of extract.py, wall time, mean tok/s, peak memory.

View `direct` (parts trainx, test, pilot; hidden states unless `--no_hidden`):
- `h_ans`: float16[N, 6, d], state at a for the 6 selected layers.
- `h_par`: float16[N, 6, d], state at n-1 (the " (" token, where the bare letter is predicted).
- `lens_a`: float16[N, L+1, 11], logit lens at a for layers 0..L: `log_softmax(lm_head(norm(h_l)))` gathered
  at [" A".." J", " ("]; at l = L no re-norm.
- `lens_p`: float16[N, L+1, 10], logit lens at n-1 for layers 0..L, gathered at the bare "A".."J" ids.
- `h_opt`: float16[sum n_opt, 6, d], `opt_ptr`: int64[N+1], `opt_tok`: int32[sum n_opt],
  `opt_spill`: uint8[sum n_opt]. Option-end location:
  - The choices block B = `_fmt_choices(labels, choices)` sits at `user.rfind(B)`; the user string's offset
    in the chat string is `chat_str.index(user)`. Tokenise `chat_str` with `return_offsets_mapping=True`.
  - start_j = char offset of option line j; end_j = start_j + len(f"({L}) {c.rstrip()}").
  - The option-end token is the token whose span contains char end_j - 1. For an empty option, it is the
    token holding ")".
  - Assert start_tok_j < end_tok_j < start_tok_{j+1} (and < a for the last option), where start_tok_j is the
    token holding "(" + L (the merged "(A" token).
  - `opt_spill = 1` when the end token's span extends past end_j (for example ".\n" merges; about 20%).
- `mink20`: float32[N], Min-K% (k = 20%, 2310.16789) over the user-question token span (question + choices,
  excluding template boilerplate tokens is NOT attempted): mean of the lowest 20% next-token log-probs.
  `mean_tok_lp`: float32[N], the mean over the same span. No extra forward pass; lm_head in chunks.

  Storage (fp16): about 1.0 / 1.7 / 2.4 GB for qwen05 / qwen15 / qwen3 across trainx and test.

View `rot` (parts test and rotsub; no hidden states):
- For each item and shift s = 1..n-1, displayed position p shows original option (p+s) mod n.
  Map back: `logp_orig_s[(p+s) % n] = logp_disp_s[p]`.
- `refers_letters` items and n_opt = 1 items are NOT run for s >= 1 (rows are NaN).
- `rot_logp`: float32[N, 7, 10] [item, s, ORIGINAL option], row 0 copied from the direct view at merge time;
  `rot_logp_disp`: same in DISPLAYED order (for PriDe); `rot_mass`: float32[N, 7].

Views `knn` (part test), `knnrand`, `kshot` (part testsub):
- Prompts come from `results/boost/knn_demos.json`, `knn_rand_demos.json`, `kshot_demos.json`
  (`boost/knn_build.py`, CPU). Chat turns: for each demo [user: zero-shot template of the demo with its
  choices ROTATED as specified; assistant: "The answer is (X)." with X the rotated gold letter], then the
  target user turn and the prefill "The answer is".
- Demos are chosen so the total fits the 3072-token cap (lengths precomputed in knn_build.py). If no demo
  fits, the item is scored zero-shot with `demo_dropped = 1`.
- Save the common keys plus `demo_uid` (list per item), `demo_cos`, `demo_dropped`.

View `cf` (content-free, for B2-(iii)): per subset, 3 content-free items; saves letter_logp per subset.
View `cloze` (B8, testsub): per item and option, the token-level log-probs of the option text; saves
`cloze_sum`, `cloze_ntok`, `cloze_nchar` float32[N, 10].
View `choicesonly` (B10, testsub): common keys only.
View `official` (B0r, testsub): CodeMMLU prompt, greedy generation, saves the raw generation text and the
regex-parsed letter (CodeMMLU parser imported verbatim, unmodified). Generation batch by token budget,
max_new_tokens 256.

### 3.4 Readout mass
The pilot reports median and p10 `letter_mass` per model and subset. Decided now: if the median is below 0.3
on any model, the readout and prefill stay as they are (B0 is defined by them). We then report results
stratified by letter_mass tercile. The prefill is never switched after seeing data.

---------------------------------------------------------------------------------------------------------

## 4. Shared CPU utilities: boost/common.py

- `load_split()`, `load_view(model, view, part, tag="base")` (weights_only=False; asserts uids equal split
  order, and asserts gold == -1 for every TEST uid).
- `MODELS`, `LAYERS`, `SUBSET_GROUP`.
- `masked_log_softmax(scores, n_opt)` (pads beyond n_opt to -inf).
- `cv_folds(uids)` returns the split's fold ids.
- `write_preds(model, method, test_uids, test_logp, oof_uids=None, oof_logp=None, meta={})` writes
  `results/boost/<model>/preds/<method>.npz` (keys `uids`, `logp` float32[N, 10], optional `oof_uids`,
  `oof_logp`) plus `<method>.json` meta (chosen hyperparameters, train-CV accuracy per candidate, runtime,
  whether the choice is at a grid edge).

Method modules are CPU-only (`CUDA_VISIBLE_DEVICES=""`). Interface: `python boost/methods/<id>.py --model
qwen05`. Hyperparameters are chosen ONLY by 5-fold CV on TRAIN_X with the split's (grouped) folds. Seed 0.
Foreground commands must finish within 9 minutes; longer fits (M1 grid on qwen3, M2) run as background jobs
with per-fold checkpoint files and are resumable.

Grid-edge rule (all methods with an L2 or weight-decay grid): if the CV-selected value is at a grid edge,
the grid is extended by one decade in that direction (CV only, at most twice) and this is logged in meta.

PCA (M1 hidden features, M2): per layer, PCA to 512 dims (or d if smaller), fit on TRAIN_X features only
(unsupervised; no labels), applied to TEST.

---------------------------------------------------------------------------------------------------------

## 5. Methods (pre-registered; 5 methods, two of them primary)

Primary hypotheses, both tested on all 3 models:
- M3 `m3_stack`, the frozen-model method;
- M5 `m5_lora`, the trained method (with mandatory controls; see the framing rule in M5).

M1, M2 and M4 are secondary. No method may be added or substituted after any TEST number is seen.

### M1 `m1_probe_ans`: answer-position multi-layer probe (+ logit lens)
arXiv 2410.02707, 2303.08112, 2309.03883, 2407.15018, 2304.13734.

Inputs: `direct_trainx`, `direct_test` (`h_ans`, `h_par`, `lens_a`, `lens_p`, `letter_logp`).

Masked multinomial linear head over 10 letters (softmax over valid letters only). Features:
- `letter_logp` (10, -inf replaced by -30);
- lens features for every layer l = 0..L: the combined lens readout
  log(exp(lens_a[l][" L"]) + exp(lens_a[l][" ("] + lens_p[l]["L"])), renormalised over valid letters
  (L+1 x 10);
- PCA-512 standardised hidden states for a position P and layer set S.

Grid: P in {a, n-1}; S in {each single layer, mid three (2nd-4th selected), all 6}; L2 in
{1e-4, 1e-3, 1e-2, 1e-1} (mean-loss scale; grid-edge rule applies). Select by 5-fold CV accuracy (cross-entropy
breaks ties). Full-batch LBFGS, max 200 iterations. The final model is refit on all TRAIN_X for M1's own
TEST predictions. For M3, M1's TEST input is the average of the 5 fold models' log-probs (not the refit),
so M3's train and test inputs have the same provenance.

Ablations (TEST, same selected hyperparameters): lens-only, hidden-only, logp + per-letter bias (= B2-(ii)).
Writes OOF TRAIN_X scores.

### M2 `m2_probe_opt`: listwise per-option probe (no explicit letter terms)
arXiv 2410.02707, 2404.08382, 2407.15018, 2304.13734.

Inputs: `direct_trainx`, `direct_test` (`h_opt`, `opt_ptr`, `letter_logp`).

- phi_j = [z(p_j), z(p_j) - mean_k z(p_k)] where p_j is the PCA-512 projection of h_opt_j at layer set S.
- Score s_j = f(phi_j) + beta * letter_logp_j; softmax cross-entropy over the item's own options; no explicit
  per-letter parameters. Note: each option line begins with the token "(A"/"(B"..., so h_opt carries letter
  and position information and M2 CAN learn a letter prior implicitly. We do not claim letter-agnosticism.
- Grid (reduced, decided now): S in {best single layer from M1 (position a), mid three, all 6}; f = linear
  with weight decay in {1e-4, 1e-3, 1e-2, 1e-1}; then f = MLP (1 hidden layer, 256, GELU, dropout 0.1) only
  for the best S, same 4 weight decays. Adam lr 1e-3, 30 epochs, full batch (linear) or minibatch 256 (MLP).
  Selection by 5-fold CV accuracy. Runs as a background job with per-fold checkpoints.
- TEST predictions from the refit model; for M3, the 5-fold-model average (as M1).
- Reports: predicted-letter histogram, balanced-letter accuracy, leave-one-subset-out table (secondary).

### M3 `m3_stack`: conditional-logit stacker (PRIMARY, frozen model)
arXiv 2309.17249, 2102.09690, 2309.03882, 2104.08315, plus M1 and M2.

Per-option features for option j of item i:
- f1: direct `letter_logp_j`;
- f2: rotation-mean logp_j (nanmean over shifts of `rot_logp`; shift 0 only if `refers_letters`);
- f3: rotation std of logp_j (0 if only one shift);
- f4: PriDe-debiased logp_j (prior from B4; on ROTSUB, the prior for fold k excludes fold k);
- f5: M1 log-prob of letter j (OOF on ROTSUB; 5-fold-model average on TEST);
- f6: M2 log-prob of option j (same provenance as f5);
- f7: one-hot of (subset group x letter position), the letter-prior term;
- f1, f2, f5 and f6 each interacted with the subset group (4 groups).

NO surface or length features. L2 conditional logit fit on ROTSUB (the TRAIN items with rotation features).
L2 in {1e-3, 1e-2, 1e-1, 1} by 5-fold CV on ROTSUB (grid-edge rule applies). Predict TEST once. Report M3's
CV accuracy on ROTSUB next to its TEST accuracy.

Fallback (compute-based, decided now): if the `rot` view does not exist for a model because of the cut rule in
section 7, M3 drops f2 and f3 and fits on all of TRAIN_X as `m3_stack_norot`.

Ablation table: f1+f7 only, +f2,f3,f4, +f5, +f6, all. f1+f7 alone is a calibration-only stacker; the
difference "all minus f1+f7" isolates what is not letter-prior correction.

### M4 `m4_knn_icl`: kNN 1-shot demonstration from TRAIN (KATE)
arXiv 2101.06804, 2112.08633.

`boost/knn_build.py` (CPU):
- Retrieval: TfidfVectorizer(analyzer="char_wb", ngram_range=(3,5), sublinear_tf=True, min_df=2,
  max_features=200000), fit on TRAIN_X `body` texts (template-stripped, section 1 step 3).
- For each TEST item, take the most similar same-subset TRAIN_X item with cosine < 0.8 (the leakage threshold;
  primary M4 variant, decided now) whose demo + target length fits the 3072-token cap (Qwen tokenizer lengths
  precomputed). If none fits, zero-shot with demo_dropped = 1.
- Demo rotation: target letter uniform via `random.Random(f"demo|{uid}")` over the demo's labels; cyclic shift
  so the demo's gold lands on it; no shift if the demo has `refers_letters`.
- k = 1, fixed. The random control (B6) uses a seeded random same-subset TRAIN_X demo per TESTSUB item from
  among demos that fit, rotated by the same rule. kshot_demos.json (B9) is built the same way with 3 demos.

`m4_knn_icl.py`: argmax of the `knn` view's `letter_logp`. Reported on full TEST, against B6 on TESTSUB,
binned by retrieval cosine (quintiles), on near_dup_free, and with demo_dropped rate per subset and model.

### M5 `m5_lora`: LoRA readout-SFT with option-permutation augmentation (PRIMARY, trained)
arXiv 2106.09685, 2205.05638, 2305.16938, 2308.11483.

Framing, decided now: training on 75% of CodeMMLU is in-distribution task adaptation, a known recipe. M5 is
reported as a "method" (augmentation + readout loss) only if the mandatory controls below show that its
gain over the controls is positive (secondary CIs). Otherwise it is reported as an in-distribution
fine-tuning upper bound, not as the headline method. Either way the transfer results (held-out subset,
MMLU-CS) are reported.

Software: peft installed with a constraints file `boost/constraints.txt` containing `torch==2.5.1+cu121`,
`transformers==4.57.6`, `accelerate==1.15.0`; `pip install "peft==0.13.2" -c boost/constraints.txt`. The LoRA
pilot smoke-tests get_peft_model, forward/backward, save_pretrained and reload on qwen05. If that fails,
use peft 0.22.0 (also dry-runs cleanly with these pins) or a minimal manual LoRA, logged as a pre-test
deviation.

Data: `lora_train` items (split flag; about 3,900). Dev: `lora_dev` items (about 1,100).

Training (`boost/lora_train.py`, GPU):
- Input identical to the harness `direct` view (template, chat, prefill, appended " ("). Loss = -log of the
  NORMALISED readout P(gold), P(L) = exp(lp_sp[L]) + exp(lp_paren + lp_bare[L]) over valid labels, computed
  from `model.model(...)` with lm_head only at positions a and n-1.
- Augmentation: each epoch, options cyclically shifted by `random.Random(f"aug|{seed}|{epoch}|{uid}")`, gold
  relabelled; `refers_letters` items never shifted.
- Batching: shuffle (seeded), cut into chunks of 16 items (one optimiser step each); inside a chunk, sort by
  length and micro-batch by a token budget (4096 for qwen05, 2048 for qwen15 and qwen3) with gradient
  accumulation. Padded and real token counts are logged.
- LoRA (fixed): r 16, alpha 32, dropout 0.05, targets q,k,v,o,gate,up,down. AdamW lr 1e-4, weight decay 0,
  cosine with 3% warmup, 1 epoch, fp32. Gradient checkpointing for qwen3 only, with
  `enable_input_require_grads()` and `use_reentrant=False`.
- Checkpoints saved at 50% and 100% of the epoch. Dev accuracy is computed inside lora_train.py with the
  readout function imported from extract.py, written to `dev_acc.json`; the better checkpoint is symlinked
  as `best`. Then `extract.py --adapter .../best --view direct --part test --no_hidden --tag lora_s<seed>` is
  run once.
- LoRA pilot per model: 50-step dry run on lora_train items (logs step time, padded/real tokens, peak
  memory); used only for the budget re-projection.

Mandatory runs (seed 0 unless stated), same data, schedule and checkpoint rule:
- `lora_s0` (M5 proper), all 3 models;
- control (a) `lora_noaug_s0`: readout loss, no augmentation, all 3 models;
- control (b) `lora_lm_s0`: standard LM loss with augmentation: token cross-entropy on the assistant target
  " (" + X + ")." after the prefill (no normalisation over valid labels), all 3 models; scored with the same
  readout;
- held-out subset `lora_noexec_s0` (qwen05): trained on lora_train items outside execution_prediction (dev
  likewise), evaluated on the execution_prediction TEST items against B0 and CB* on the same items;
- external check: B0 and every adapter above scored on MMLU-CS (section 6.4), all models;
- variance: seeds 1 and 2 of `lora_s0` on qwen05 (cut first if over budget).

CPU module `boost/methods/m5_lora.py` (and `m5_lora_noaug.py`, `m5_lora_lm.py`, `m5_lora_noexec.py`) reads the
adapter outputs and writes predictions. The primary M5 analysis uses `lora_s0`, decided now.

---------------------------------------------------------------------------------------------------------

## 6. Evaluation: boost/evaluate.py (CPU; the only reader of gold_test.json)

Inputs: `results/boost/<model>/preds/*.npz` (all must cover exactly the TEST uids, except the TESTSUB-only
baselines).

### 6.1 Statistics
- Delta = acc(method) - acc(reference) in absolute points, paired on the same items.
- 95% CI: paired cluster bootstrap, 10,000 resamples of TEST GROUPS, stratified by subset, seed 0,
  percentile interval.
- Inferential p-value: paired cluster-level sign-flip permutation test (10,000 permutations, seed 0): the
  statistic is the sum over groups of (correct_method - correct_reference); each group's contribution is
  sign-flipped. Exact McNemar is reported as descriptive only (it ignores near-duplicate clustering).
- Every "+X" in text is written as "+X points (95% CI lo to hi)"; a threshold is stated as "point estimate
  >= 4", never "improves by 4+".

### 6.2 Primary endpoint and success rule
Primary endpoint: Delta_micro vs B0 over all TEST items (about 4,970), per model.

A primary method (M3 or M5) SUCCEEDS iff on EACH of qwen05, qwen15 and qwen3 all of these hold:
1. point estimate Delta_micro vs B0 >= 4.0;
2. cluster-bootstrap 95% CI lower bound of Delta vs B0 > 0, and the cluster permutation p-value vs B0 < 0.05
   after Holm correction over 6 tests (2 methods x 3 models);
3. CO-PRIMARY: cluster-bootstrap 95% CI lower bound of Delta_micro vs CB* (train-selected, section 2) > 0;
4. balanced-letter check: Delta of balanced-letter accuracy vs B0 >= 0.5 x Delta_micro vs B0.
   Balanced-letter accuracy = mean over gold letters A-D of the per-letter accuracy (items with gold in E-J are
   excluded from this metric).
5. CO-PRIMARY (D-B12, added 2026-12-15 before any TEST number, see "Changes 2026-12-15"): cluster-bootstrap 95%
   CI lower bound of Delta_micro vs B12 (B0 + B11 artifact features) > 0.

Requiring all three models is an intersection-union test, so per-model alpha 0.05 already controls the error
of the joint claim; Holm over 6 is kept as a conservative extra.

"AI-venue strength": on all three models, point estimate >= 5.0 AND CI lower bound vs B0 >= 2.0.

M5 additionally carries the framing rule of section 5. Secondary methods (M1, M2, M4) are judged by the same
rule, labelled secondary, with no multiplicity claim.

If any model misses the bar, the method is reported as failing the pre-registered criterion. We do NOT then
switch the endpoint to macro accuracy, to a subset of models or to a subset of subsets.

### 6.3 Secondary endpoints (all pre-registered)
- macro accuracy (unweighted mean of the 9 subset accuracies), Delta and CI; reported next to micro, together
  with the number of subsets with positive Delta;
- concentration flag: if more than 70% of the micro gain (in correct items) comes from one subset, the result
  is flagged in every table;
- Delta vs CB* (co-primary, above), vs B7 (artifact-aware) and vs the test-max sensitivity baseline;
- per-subset table (code_repair and code_completion have about 19 and 41 TEST items: descriptive only);
- leakage: Delta on near_dup_free, near_dup_free size per subset, and Delta by `leak_decile` (curve);
- contamination: Delta stratified by Min-K% (mink20) quartile of the item under that model, for M3 and M5,
  all three models;
- artifact diagnostics: accuracy and Delta on items where B5's prediction is wrong, and on items where the
  shortest option is not gold; B10 (choices-only prompt) accuracy;
- balanced-letter accuracy and the predicted-letter histogram vs gold, for every method;
- ECE (15 bins); results by letter_mass tercile if section 3.4 triggers;
- M5 decomposition: M5 vs lora_noaug, M5 vs lora_lm (Delta and CI), held-out-subset result, MMLU-CS result,
  seed spread on qwen05;
- M3: ROTSUB CV accuracy vs TEST accuracy, ablation ladder;
- M4: Delta by retrieval-cosine quintile, demo_dropped rate, M4 vs B6 on TESTSUB;
- cost column (forward passes per item) on every table;
- anchors: B0r (official regex), B8 (cloze), B9 (3-shot) next to B0 on TESTSUB.

### 6.4 External and cross-family checks (secondary, not part of the success rule)
- MMLU-CS: `cais/mmlu` test split, subjects college_computer_science, high_school_computer_science,
  computer_security, machine_learning (about 412 items), rendered with the same CodeMMLU zero-shot template
  and readout. B0 vs each LoRA adapter, all three Qwen models. Bootstrap over items.
- Cross-family replication: meta-llama/Llama-3.2-1B-Instruct (already wired up in lto/), direct view on
  trainx and test with `--no_hidden`, B0, CB*, and `lora_s0` (same recipe). Reported as a replication only.

### 6.5 Outputs
`results/boost/summary.csv` (one row per model, method, reference, metric), `per_subset.csv`,
`eval_log.jsonl`, figures under `results/boost/figs/`. Final report: `reports/10_boost_results.md`, which
states for every claimed gain which reference it is measured against and that gains over B0 include
calibration.

---------------------------------------------------------------------------------------------------------

## 7. GPU budget and run order (single P6000)

Token volumes (measured, Qwen tokenizer): all items 5.07M; TRAIN_X about 2.7M; TEST about 1.27M; ROTSUB about
0.36M; TESTSUB about 0.38M; lora_train about 1.0M; lora_dev about 0.28M. Assumed fp32 prompt-forward
throughput (re-measured in the pilots): qwen05 6k, qwen15 2.2k, qwen3 1.0k tok/s (implying 34-46% of fp32
peak; unmeasured so far). That is about 27 min per 1M tokens across the three models. LoRA training is
about 3x forward per token (4x with checkpointing on qwen3), plus about 15% padding.

| Priority | Job | qwen05 | qwen15 | qwen3 | Sum |
|---|---|---|---|---|---|
| P0 | downloads, pilots, LoRA dry runs, peft smoke test, cf view | | | | 0.5 h |
| P0 | direct trainx + test with hooks and Min-K% (4.0M tok, +15%) | 13 min | 35 min | 77 min | 2.1 h |
| P1 | M5 lora_s0: train + 2 dev evals + test | 15 min | 42 min | 112 min | 2.8 h |
| P1 | controls lora_noaug_s0 + lora_lm_s0 | 30 min | 84 min | 224 min | 5.6 h |
| P1 | MMLU-CS scoring, B0 + 3 adapters | | | | 0.2 h |
| P2 | TESTSUB baselines: B8 cloze, B10, B9 3-shot, B0r generation | | | | 1.7 h |
| P3 | rot on TEST (3.7M) and ROTSUB (1.05M) | 13 min | 36 min | 79 min | 2.1 h |
| P4 | lora_noexec_s0 (qwen05) + Llama-3.2-1B replication | | | | 1.0 h |
| P5 | knn on TEST + knnrand on TESTSUB (3.3M) | 9 min | 25 min | 55 min | 1.5 h |
| P6 | lora_s0 seeds 1-2 on qwen05 | | | | 0.5 h |

Planned total about 18.0 GPU-hours (hard cap 21 h, about one day of wall clock on the single GPU). This is up
from 9.9 h in v1 because of the mandatory M5 controls and the added baselines; the PI should know this.

Run order: per model (qwen05, qwen15, qwen3): P0, P1, P3. Then P2 for all models, then P4, P5, P6.

Cut rule (decided now; based only on measured throughput and the LoRA dry runs, never on accuracy). After the
pilots, re-project; if the projection exceeds 21 h, cut in this order until it fits:
1. drop P6;
2. P5: drop knnrand, then knn for qwen3, then knn entirely (M4 not reported);
3. P4: drop the Llama-3.2-1B replication (lora_noexec_s0 stays);
4. P3: replace the 3 shifts by the single shift s = floor(n/2); B3, B4 and M3 use the shifts available;
5. last resort: drop P3, so M3 becomes m3_stack_norot and B3/B4 are not reported.

P0, P1 and P2 are never cut. If P1 controls for a model cannot run, M5 cannot be claimed for that model.

GPU usage is exclusive to the designated GPU engineer. All other agents run with `CUDA_VISIBLE_DEVICES=""`.
Long jobs run in the background with resumable shards; no foreground command exceeds 9 minutes. Disk about
6 GB (fp16).

---------------------------------------------------------------------------------------------------------

## 8. File map (for parallel implementation)

| File | Owner | Device | Depends on |
|---|---|---|---|
| boost/make_split.py | split eng. | CPU | HF dataset, src_v4, Qwen tokenizer |
| boost/common.py | split eng. | CPU | split_v1.json |
| boost/extract.py | GPU eng. | GPU | split, demo jsons (knn/kshot views) |
| boost/knn_build.py | ICL eng. | CPU | split, Qwen tokenizer |
| boost/lora_train.py, boost/constraints.txt | GPU eng. | GPU | split, peft, extract.py readout |
| boost/methods/b0_zeroshot.py, b0r_official.py, b1_prior.py, b2_calib.py, b3_permavg.py, b4_pride.py, b5_choicesonly.py, b6_randdemo.py, b7_artifact.py, b8_cloze.py, b9_kshot.py, b10_choicesprompt.py, cbstar.py | baseline eng. | CPU | views |
| boost/methods/m1_probe_ans.py, m2_probe_opt.py | probe eng. | CPU | direct view |
| boost/methods/m3_stack.py | probe eng. | CPU | B4 prior, M1/M2 OOF + fold-avg test, rot views |
| boost/methods/m4_knn_icl.py | ICL eng. | CPU | knn view |
| boost/methods/m5_lora*.py | GPU eng. | CPU | lora_*/direct_test.pt, mmlu_cs |
| boost/evaluate.py | eval eng. | CPU | gold_test.json, test_leak.json, all preds |

CPU modules are developed against synthetic files built from part `pilot` / `--limit` runs on TRAIN_X
fold 0, or a CPU fake with random tensors of the exact shapes in 3.3. TEST is never used during development.

---------------------------------------------------------------------------------------------------------

## 9. Honest expectations (message for the PI)

- Expected gains over B0 (research-agent estimates, not evidence): B2/B4 +0.5 to +3; B3 +1 to +4 (smaller at
  3B); M1/M2 +2 to +6 at 0.5B, +1 to +4 at 3B; M3 +3 to +7 at 0.5B, +2 to +4 at 3B; M4 -1 to +5; M5 +6 to +15
  at 0.5B, +3 to +8 at 3B.
- Gains over CB* will be smaller than over B0, because part of every gain is letter-prior correction. The
  frozen-model route (M3) meeting +4 over B0 AND beating CB* on 3B is unlikely; prior Llama-1B evidence showed
  1-3 points and nothing beyond majority vote.
- Realistic headline, stated now: either (a) LoRA plus controls, framed as an empirical study of task
  adaptation for small code LMs (with transfer checks), or (b) M3 with probably +2 to +4 at 3B, which misses
  the bar. If 3B misses, it is reported as a miss.
- Contamination is no longer out of budget: Min-K% is computed in the direct pass (section 3.3) and gains are
  stratified by it. It remains a heuristic signal, not proof of (non-)contamination.

---------------------------------------------------------------------------------------------------------

## 10. Optional exploratory work
Only if P0-P5 finish under the cap: the learned CoT hybrid aggregator (2502.06233, 2404.10136), k = 4 concise
CoT on qwen05 and qwen15, on TESTSUB plus 1,500 ROTSUB-style train items. Exploratory, not part of any claim.

---------------------------------------------------------------------------------------------------------

## 11. Changes after critique (v1 -> v2, 2026-12-15, before any code or data)

Blockers:
- Weak primary baseline (calibration can explain +4 over B0): added the CO-PRIMARY condition (CI lower bound
  vs the train-CV-selected CB* > 0) and the required balanced-letter check (>= 50% of micro Delta); B2 gained
  contextual calibration (iii); the paper states that gains over B0 include calibration (sections 2, 6.2).
- M5 is in-distribution fine-tuning: controls (a) no augmentation and (b) standard LM loss are now mandatory
  on all 3 models; a held-out-subset run (execution_prediction, qwen05) and an external MMLU-CS check were
  added; a framing rule decides now when M5 is called a method vs an in-distribution upper bound (section 5).

Majors:
- Cross-subset leakage: rule (c) is now global, on a template-stripped body; cross-subset groups are logged
  before freezing, with a chaining guard; the leakage cosine is against ALL of TRAIN (section 1).
- near_dup_free bias: similarity on the template-stripped body; size per subset reported; Delta-by-leak-decile
  curve pre-registered (sections 1, 6.3).
- Pilot on TEST: pilots and `--limit` synthetic files now use TRAIN_X fold 0 (part `pilot`) (section 3).
- Contamination: Min-K% (k=20%) per item from the direct pass; Delta by Min-K% quartile for M3/M5 on all
  models (sections 3.3, 6.3).
- Missing standard baselines: added B0r (official regex), B8 (cloze), B9 (3-shot), B2-(iii) contextual
  calibration, on TESTSUB where costly (section 2).
- Surface artifacts: added B7 (B0 + B5 stack), accuracy where B5 is wrong / shortest is not gold, and B10
  choices-only prompt control (sections 2, 6.3).
- Plausibility of +4 on 3B for M3: the expectation and the "report a miss as a miss, no endpoint switching,
  no added methods" rule are now explicit (sections 6.2, 9).
- Single model family: Llama-3.2-1B-Instruct replication (B0, CB*, lora_s0) as a secondary (section 6.4).
- Logit lens missed the real readout position: added `lens_p` at n-1 (bare letters) and `h_par`; M1 uses the
  combined lens readout; pilot assert (c) compares it to letter_logp; layer 0 = embeddings stated (3.2, 3.3).
- GPU memory on qwen3: hooks instead of output_hidden_states, token budget 8192 for qwen3, peak memory logged,
  OOM retry at half budget (3.1).
- M5 dev slice undefined: split now writes `lora_train` / `lora_dev`; `--part dev` added; checkpointing, dev
  scoring and `best` symlink specified (sections 1, 3.1, 5).
- LoRA cost: chunked length-sorted micro-batching, lm_head only at a and n-1, checkpointing settings, a 50-step
  dry run per model feeding the budget (section 5).
- M2 grid too large: reduced grid, PCA-512 per layer, background job with per-fold checkpoints (sections 4, 5).

Minors:
- Statistics: cluster sign-flip permutation test is the inferential test, McNemar descriptive; CI next to
  every claim; "point estimate >= 4" wording; AI-venue strength adds CI lower bound >= 2 (6.1, 6.2).
- Micro dominated by two subsets: number of positive subsets, macro CI and a 70% concentration flag (6.3).
- Strongest baseline chosen on test: CB* is train-selected; test-max kept only as sensitivity; cost column
  added (section 2).
- Blinding grep extended; load_view asserts gold == -1 on TEST (section 1).
- Bug-fix backdoor: bugs must be detected and verified on train/synthetic data; pre- and post-fix numbers
  both reported (section 1).
- Stacking/probe over/underfit: grid-edge extension rule; M3 uses 5-fold-average M1/M2 test inputs; M3 CV vs
  test reported (sections 4, 5).
- kNN near-duplicates: demo cosine cap lowered to 0.8; M4 binned by retrieval cosine and on near_dup_free.
- Token volume: re-measured 5.07M; budget re-projected from per-part counts stored in the split.
- 0.5B/3B snapshots and tokenizers: full download, pinned revisions in extract.py's own registry, pilot
  assert (e).
- peft compatibility: constraints file pins torch, transformers and accelerate; smoke test; fallback.
- Option-end ambiguity: end_j defined on the rstripped option text, empty-option rule, ordering asserts,
  `opt_spill` flag.
- M2 not letter-agnostic: claim dropped; letter histogram and balanced-letter accuracy reported.
- kNN length drops: demos chosen to fit a 3072 cap; same rule for B6/B9; demo_dropped per subset reported.
- refers_letters regex false positives fixed; rot view skips shifts for those items.
- Output conventions: NaN vs -inf, shard ordering, merge assertion, weights_only=False (3.1, 3.3).
- hidden_states[L] is post-norm in 4.57.6 (fact replaces "unclear").
- Readout mass: pilot reports median/p10 letter_mass; prefill never switched; strata if median < 0.3 (3.4).

Not adopted: the optional M2 rotation-invariance audit (needs an extra rot run with hidden states); we drop
the letter-agnostic claim instead. B7 is a required secondary reference, not part of the co-primary CB*.

---------------------------------------------------------------------------------------------------------

## Deviations log
- 2026-12-15 (user-approved, before any TEST number): D-WS, D-B12, D-KNOW, D-GATE; see the section
  "Changes 2026-12-15 (user-approved, before any TEST number)" at the end of this file.
- 2026-12-15 (before the gate and before any TEST number; gold_test.json never opened): audit fixes A-ART, A-CC,
  A-POOL, A-MH, A-LORA, A-FULL, A-RUN, A-SIG, A-COPY (+ minors A-KNOW, A-KNOWNDF, A-GUARD, A-FOLDS, A-DEMOS, A-PRIOR);
  see "Audit fixes 2026-12-15" at the end of this file. B11/B12 gained label-free cue flags (incl. the FIM
  gold-line-in-question flag) and per-group weights, so the D-B12 bar is higher. near_dup_free for TEST reporting is
  now near_dup_free_v1b (4,272). lora_train drops 146 near-duplicates of TEST items. FULL mode needs --final_test and
  a user-written PROTOCOL_FROZEN.json. New pre-registered sensitivity slices: know_ndf, ndf, nofim.
- 2026-12-15: v2 of this protocol (section 11), made BEFORE any code, model run or TEST number. GPU budget
  raised from about 9.9 h to about 18 h (hard cap 21 h) because the M5 controls are now mandatory.
- 2026-12-15 (before any TEST number): split frozen. split_v1.json sha256 197ab9c3fa8ef81c5f193692f2c4a35a2c9e754bb4abadbb5ca6442490932ca4; sha256_test_uids
  46d6503ecbf7207b00c2b5d9b0d296538c478c343575d8576101238c98794259. N = 19,877: `others/k10418` is excluded because its gold 'C' is not among its 2 options
  (src_v4 `_check_example` rejects it). Rule (c) at 0.8 (largest group 30, no chaining guard). 16,774 groups, 43
  cross-subset (knowledge subsets only). TEST 4,970, TRAIN 14,907, TRAIN_X 11,245, ROTSUB 1,581, TESTSUB 1,500,
  lora_train 3,798, lora_dev 953, refers_letters 705; near_dup_free 4,274 of 4,970 (corrected 2026-12-15: 4,302 was a typo; test_leak.json and split_log.json both give 4,274). Full log: results/boost/split_log.json.
- 2026-12-15 (before any TEST number): MinHash coefficients a, b are drawn below 2^32 (not below 2^61-1), so the
  uint64 product a*crc32(x) cannot overflow. Pilot check (c) is evaluated on the fp32 lens before the fp16
  cast (fp16 storage of log-probs near -20 has a resolution of about 0.016); the fp16 file is checked in
  probability space (max |dP| 2e-4). extract.py deletes shard files after a successful merge
  (`--keep_shards` keeps them).
- 2026-12-15 (before any TEST number): pilots passed on qwen05/qwen15/qwen3. Measured fp32 direct-view
  throughput (hooks + lens + Min-K%, TRAIN_X fold-0 mix): 4.9k / 1.68k / 1.0k tok/s, against 6k / 2.2k / 1.0k
  assumed. Re-projected P0 direct trainx+test: 0.23 + 0.66 + 1.10 = about 2.0 h (planned 2.1 h). No cut needed.
- 2026-12-15 (before any TEST number; M5 implementation): peft 0.13.2 installed with `pip install "peft==0.13.2" -c boost/constraints.txt`
  (only peft was added; torch 2.5.1+cu121 / transformers 4.57.6 / accelerate 1.15.0 unchanged, CUDA still available).
  `boost/lora_train.py --smoke` on qwen05 (CPU) PASSED: zero-init LoRA readout == base exactly (0.0), all 168 lora_B
  receive gradients, save -> reload -> merge_and_unload (the path extract.py `--adapter` uses) reproduces the live
  scores within 7e-6. Interpretation choices (not specified in section 5): the augmentation shift is uniform over
  s in {0..n-1} (s = 0 included, so each item is seen in its original order with probability 1/n); the LM-loss
  control averages the token CE over its 3 target tokens per item, then over items; gradient clipping is OFF
  (norm logged only); a dev-accuracy tie between ckpt_050 and ckpt_100 keeps ckpt_100. Loss/readout follows T-Few
  (2205.05638) rank classification restricted to letters, without its unlikelihood term (as section 5 specifies).
  A reduced CPU development run (qwen05, 1,024 lora_train items, all 953 lora_dev items, TRAIN only) is reported
  in boost/README.md as a pipeline check; it is NOT the M5 result and changes no M5 setting.
- 2026-12-15 (before any TEST number; critic pass, TRAIN-only evidence): answer-format artifacts found on TRAIN.
  (a) In code_repair (57/57 TRAIN items), code_completion (73/73 items that have one) and fill_in_the_middle (10/10),
  exactly one option has trailing whitespace and it is always the gold option; the verbatim prompt shows a blank line
  after it. (b) execution_prediction options are always 4 of 6 fixed strings with very unequal TRAIN gold rates
  ('Runtime Error' 0.49, 'No abnormally found' 0.35, 'Time Limit Exceeded' 0.34, 'Compile Error' 0.22,
  'Memory Limit Exceeded' 0.005, 'Internal error' 0.000). B5 sees neither. Added two baselines in evaluate.py
  (no change to any existing baseline, method or to the success rule):
  B11 `b11_textprior` (no model; B5 features + trailing-whitespace flag + per-subset smoothed log gold-rate of the
  option string, out-of-fold on TRAIN, strings seen >= 10 times) and B12 `b12_artifact_plus` (B0 letter_logp + B11
  features; conditional logit, L2 by grouped CV). B11 TRAIN_X 5-fold CV accuracy 38.2% (execution_prediction 50.4%,
  code_repair 100%, code_completion 79.7%), vs B5 31.2%. On the 317-item dev set B12 matches or beats M2 on every
  model. Every table now reports Delta vs B12 with a cluster-bootstrap CI (secondary reference, like B7). OPEN
  for the PI before the full run: whether Delta vs B12 CI > 0 becomes a co-primary condition (or B12 joins CB*).
  Also added (secondary, reported only): M5 vs lora_noaug / lora_lm Deltas with CIs; lora_noexec scored on
  execution_prediction TEST items only vs B0 / CB* / M5; artifact diagnostics (B5 wrong, B12 wrong, shortest option
  not gold); test-max sensitivity reference; `m3_stack_norot` counted as M3 in Holm and the success rule; m5_lora_*
  controls and seed runs are labelled `control`, not judged as methods.
  run_full.sh: no longer re-runs make_split.py (its `created` timestamp changes the sha256, so the old script would
  have overwritten the frozen split_v1.json and aborted); it verifies the frozen sha instead. Added LoRA 50-step dry
  runs (protocol P0), skip-if-output-exists resumability, a free-disk guard, P4 noexec and P6 seeds moved after
  the P2/P3/P5 views (cut-first items run last), CPU m5 modules for seeds 1-2.

## Changes 2026-12-15 (user-approved, before any TEST number)
Decided by the user on 2026-12-15, after the TRAIN-only artifact findings of the critic pass (Deviations log) and
before any TEST feature was scored or any TEST number existed. gold_test.json has not been opened.

**D-WS (prompt change).** Trailing whitespace is stripped from every option before prompting
(`boost/extract.py` `strip_choices`, applied in `load_items`; also in `knn_build.load_all`, so kNN demos match).
Reason: in code_repair, code_completion and fill_in_the_middle the single option with trailing whitespace was
always gold on TRAIN, and the verbatim template renders it as a blank line. Trailing whitespace has no code
meaning; leading whitespace / indentation is not touched. A qwen05 pilot passed after the change
(`results/boost/pilot_dws`). Consequences: (i) every feature file must be (re-)extracted after D-WS (the running
DIRECT stage is); (ii) **all dev results produced before D-WS are superseded** (`results/boost/dev/*`, the
317-item dev features, `reports/10_boost_results_dev.md` and the M5 CPU dev runs were extracted with the
trailing-whitespace cue in the prompt; they remain valid only as code tests); (iii) B11's trailing-whitespace flag is
constant 0 and was replaced (below).

**Remaining format cues on TRAIN after D-WS** (unique-in-item feature -> gold rate, TRAIN only). They change code
meaning if removed, so they stay in the prompts and are captured by B11/B12 as label-free per-option features:

| subset | cue (unique in item) | TRAIN items | gold rate |
|---|---|---|---|
| code_completion | the only option with leading whitespace | 8 | 1.00 (8/8) |
| code_repair | the only option containing a double space | 24 | 1.00 (24/24) |
| fill_in_the_middle | the empty option | 31 | 1.00 (31/31) |
| fill_in_the_middle | the only option ending in . ; : , (empty options excluded) | 31 | 0.61 |
| fill_in_the_middle | the only option containing a newline | 52 | 0.00 |
| fill_in_the_middle | longest option / shortest option | - | 0.05 / 0.57 |
| execution_prediction | fixed answer strings | all | .49 / .35 / .34 / .22 / .005 / .000 |
| execution_prediction | shortest option | - | 0.48 |

Note on the FIM "ending in punctuation" row: the figure first quoted (.81 on 62 items) counted an empty option as
ending in punctuation (Python `"" in ".;:,"` is True), i.e. it merged the empty-option cue with the punctuation cue.
With empty options excluded it is 0.61 on 31 items; the empty option is its own flag. Measured with
`evaluate.opt_static` on all 14,907 TRAIN items.

**B11 / B12 features (evaluate.py).** B11 = B5 surface features (len_z, len_rank, is_shortest, is_longest, jacc3,
has_digit) + five label-free per-option format flags computed on the right-stripped options exactly as the model
sees them: `leading_ws` (option starts with whitespace), `double_space` (two consecutive spaces inside the stripped
text), `empty` (strip() == ''), `ends_punct` (last char of the stripped text in . ; : ,), `has_newline` + the option
string prior `tprior` (per-subset smoothed log gold rate of the normalised option string over 1/n, strings seen
>= 10 times; unchanged: out-of-fold over the inner grouped folds for training rows, from all training rows only for
scored rows). Conditional logit, L2 by grouped CV. B12 = B0 letter log-prob + B11 features. A feature that is
constant on the training rows (e.g. a flag that never fires) is standardised with sd = 1 (m3_stack `_stats`), so it
cannot divide by zero and gets weight 0.

**D-B12 (success rule).** Beating B12 becomes a required co-primary condition: a primary method succeeds on a
model only if, in addition to conditions 1-4 of section 6.2, the 95% cluster-bootstrap CI lower bound of
Delta_micro vs B12 on that model is > 0 (condition 5). The rule still requires all three models. Holm (over the 6
tests vs B0) is unchanged. Implemented in `evaluate.success_rule` (key `CI_vs_B12>0`) and `report.py`.

**D-KNOW (secondary endpoint, whitespace/format-artifact-light; renamed by the 2026-12-15 audit, see A-KNOW below).** TEST restricted to the 5 knowledge subsets (software_principles,
dbms_sql, others, programming_syntax, api_frameworks): per model, accuracy and Delta vs B0 and vs B12 (and vs CB*)
with the same paired cluster bootstrap 95% CI (resampled within the 5 subsets) and cluster permutation p. Not part
of the success rule; reported for every method. Outputs: `know_*` columns of summary.csv, `know_endpoint` in
eval_results.json, a D-KNOW table in reports/10_boost_results.md.

**D-GATE (train-only gate before LoRA / other GPU stages).** `python boost/evaluate.py --gate` on the FULL TRAIN_X
direct features (`results/boost/<model>/base/direct_trainx.pt`, written by the DIRECT stage). Outer CV = the 5
split folds of split_v1.json (grouped by near-duplicate group); inner CV = the 4 split folds of each outer training
set; every baseline and method is refit inside each outer training set with its hyperparameters chosen on the inner
folds only (nested). Methods: B0, B1, B2-i, B2-ii (B2-iii only if cf_all.pt exists), CB* (nested selection among
those), B5, B7, B11, B12, M1 (nested, registered grid), M2 (nested, registered grid; PCA per outer fold on the outer
training items' option rows), and M3 restricted to the direct view = `m3_stack_norot` (f1, f5 = nested M1,
f6 = nested M2, f7, and f1/f5/f6 x group interactions; f5/f6 are inner-OOF on outer training rows and the
inner-fold-model average on outer held-out rows; f2/f3/f4 need the rot view and are absent), plus the letter-bias
stack `m3_stack__abl_f1f7inter` as an ablation. Not in the gate: B3, B4, M4, B6, M5, TESTSUB-only baselines.
Outputs `results/boost/gate/{summary.csv, per_subset.csv, predictions.csv, eval_results.json, gate.md}`: Delta vs
B0 / CB* / B12 with 95% cluster-bootstrap CIs, overall and on the knowledge-subset slice, plus a TRAIN preview of
the success rule. The gate never reads TEST features or gold_test.json: every loaded uid must be TRAIN_X with gold
equal to gold_train.json (and any TEST uid would have to carry gold -1), and open() of gold_test.json raises inside
--dev / --gate. A model whose direct_trainx.pt does not exist yet is skipped. The gate informs which GPU stages
are worth running; it changes no pre-registered method, endpoint or TEST rule.
Runtime estimate (CPU, `--jobs 48`, from synthetic timings at full scale: one M1 head fit on 6.7k inner-training
items 5 s (1 layer) to 20 s (6 layers), PCA of 6 layers 17 s at d = 2048; one M2 linear training 5-30 s, PCA of
48k option rows 34 s; MLP 80-95 s; head fits dominate, so d matters little): per outer fold M1 about 256 grid fits
+ 8 PCAs, M2 about 150 trainings, so roughly 30-50 min per model and about 2-2.5 h for the three models in one
sequential run; baselines and
the 10k-resample bootstrap add a few minutes per model. Models can be run as separate processes (each fills its own
cache in results/boost/gate/cache/<model>/), followed by one combined `--gate` run that reuses the caches and
writes the joint tables.


### Audit fixes 2026-12-15 (before the gate, before any TEST number; gold_test.json not opened)
A leakage/blinding/artifact audit of the code and split reported 1 blocker, 8 major and 11 minor findings. Each
blocker/major finding was re-checked independently (scratchpad scripts, TRAIN labels only, or label-free counts on
TEST text). All were confirmed. Fixes:

**A-ART (blocker, artifact): the FIM gold line is in the question.** In fill_in_the_middle the gold line still sits in
the question right after the `_______________` blank. Re-check on FIM TRAIN (N = 1,597): exactly one option equals
a stripped question line in 1,550 items, and it is gold in 1,550/1,550. The label-free rule "the in-question option,
else the shortest" scores 99.5%. In FIM TEST inputs (label-free count) 512/532 items have exactly one such option.
Elsewhere the cue fires in at most 12 items in total. Removing the line would change the prompts and need
re-extraction (user decision), so it stays. B11/B12 now see it: new label-free per-option flag `in_q_line`, plus
FIM-excluded sensitivity slice `nofim` (below).
**A-CC (major, artifact): code_completion cues.** Confirmed on TRAIN: the only option with a blank line inside is gold
in 15/16 items; the only option WITHOUT trailing whitespace on internal lines is gold in 16/17 (D-WS right-strips
only the whole option, not internal lines). New flags: `lead_ws_z` (within-item z-score of the maximal
leading-whitespace width), `blank_inside`, `inner_trail_ws`.
**A-POOL (major, artifact): B11 pooled weights.** Cues flip sign across subsets (double_space is gold 24/24 in
code_repair and 0/19 in FIM). Every B11 feature now gets a pooled column PLUS one column per subset group
(`<feat>@<group>`). B12 adds the f1 x group interaction (as M3 has).
Further minor flags added (cheap): `ends_colon`, `all_above`, `none_above`, `both_opt`, `none_tok`, `qoverlap`
(share of option word tokens found in the question). Full FMT_NAMES list is in evaluate.py. Effect: B11 grouped
5-fold CV on TRAIN_X (split folds) went from 38.0% to 46.7%: fill_in_the_middle 0.997, code_completion 0.593,
code_repair 0.754, execution_prediction 0.508, KNOW subsets 0.30-0.36. B12 (co-primary bar, D-B12) is
correspondingly stronger. On the superseded pre-D-WS 317-item dev features (code test only), B12 is now 49.2 /
56.5 / 62.1% vs M3-norot 45.1 / 57.1 / 62.5%.
**A-KNOW (minor): D-KNOW naming.** The KNOW subsets still carry "all/none of the above", "both" and "None" cues, so
D-KNOW is called "whitespace/format-artifact-light", not "artifact-free". The flags above enter B11/B12.
**A-MH (major, split): the MinHash hash family is weak.** Re-check: with make_split.minhash_candidates, 5 of 200
synthetic pairs at Jaccard 0.905 are not LSH candidates (ideal miss rate about 1e-15). On real data, exact 5-shingle
Jaccard on TF-IDF top-50 candidates gives 26 TRAIN-TEST pairs (19 TEST items), 25 TRAIN cross-fold pairs and 4
other pairs with J >= 0.8 that are not in the same group. These counts match the audit. NOT re-split: TRAIN_X
features already exist on split_v1. Instead `boost/leak_v1b.py` (text only, no label read) writes
`results/boost/test_leak_v1b.json`. Per TEST item it adds `max_jacc5`, `jaccard_ge_0.8` (19 items),
`qnows_eq_train` (question identical to a TRAIN question modulo whitespace; 6 items) and
`near_dup_free_v1b = near_dup_free and not jaccard_ge_0.8 and not qnows_eq_train`: 4,272 of 4,970.
execution_prediction/rt03842 and rt05125 flip to not-free. evaluate.py FULL mode uses near_dup_free_v1b as
`near_dup_free` (v1 kept as `near_dup_free_v1`). The 25 cross-fold TRAIN pairs remain (they affect CV only, not
TEST). make_split.py now has `--minhash v2` (independent blake2b hashes; 0/200 misses) for any future split. The
default `v1_legacy` reproduces split_v1.
**A-LORA (major, split): LoRA trained on near-duplicates of TEST items.** Confirmed: 146 lora_train items have body
TF-IDF cos >= 0.8 or exact Jaccard >= 0.8 to a TEST item (incl. api_frameworks/k00376 ~ TEST k00400). They are
listed in `results/boost/lora_exclude_v1b.json` (built from TEST text only). boost/lora_train.py drops them for every
variant (M5 and its controls), and logs `n_excluded_test_neardup` and the file sha. lora_train goes from 3,798 to
3,652. CPU smoke test passed after the change. In addition, M4/M5 (and all methods) are reported on the
near_dup_free_v1b slice (`ndf`) with CIs (pre-registered here).
**A-KNOWNDF (minor): D-KNOW x near_dup_free.** New reported sensitivity slice `know_ndf` (know & near_dup_free_v1b)
with Delta vs B0 / CB* / B12 and CIs. Also new: `ndf` and `nofim` (FIM excluded). All appear in eval_results.json
know_endpoint and in report.py. They are pre-registered sensitivity rows, not part of the success rule. In --gate, `nofim` is also
reported.
**A-FULL (major, blinding): FULL mode was the default.** evaluate.py now needs `--final_test`; a bare call prints
usage. Before anything is read, `_full_preflight` refuses unless all of these hold:
results/boost/PROTOCOL_FROZEN.json exists (written by the user: frozen_by, date, required_preds);
results/boost/gate/gate.md exists; test_leak_v1b.json exists; all three models are given; every required preds
file and the direct trainx/test files exist; and no earlier `gold_opened` / `test_scored` event is in eval_log.jsonl
or its mirror (unless --rerun_reason is given).
**A-RUN (major, blinding): run_full.sh.** LORA, VIEWS, LATE, EXTRA and EVAL now default to 0. Each aborts unless
results/boost/gate/gate.md and the user-written results/boost/GATE_REVIEWED exist. EVAL additionally needs
I_AM_SCORING_TEST_ONCE=1 and PROTOCOL_FROZEN.json, and calls `evaluate.py --final_test`. The script was replaced by
an atomic rename, so the running DIRECT job keeps reading its original copy.
**A-SIG (major, blinding): weak one-shot refusal.** Before gold_test.json is opened, a `gold_opened` event is written,
flushed and fsync'd to eval_log.jsonl and to an append-only mirror outside results/ (ROOT/.boost_eval_log_mirror.jsonl).
It records the sha256 of evaluate.py, common.py and methods/*.py, of every preds file and every feature .pt of each
model, and of test_leak_v1b.json. Any earlier gold_opened/test_scored event in either file blocks a re-run
regardless of inputs, unless --rerun_reason is given. Tested on synthetic data: a crash right after the event still
blocks; deleting eval_log.jsonl still blocks (mirror).
**A-COPY (major, blinding): scratch copy of TEST gold.** The copy `scratchpad/split_rerun/gold_test.json` existed from
02:04 to about 12:06 on 2026-12-15, left by a make_split.py determinism rerun. Only its size and mtime were read (stat).
It was never opened, then deleted. Other scratch files called gold_test.json were checked as synthetic by
regenerating them from their seeded scripts (fake_res, fakeres) or are tiny decoys (audit, cvleak/guard).
make_split.py now writes gold_test.json only when --out is results/boost (or with --write_test_gold).
**A-GUARD (minor): in-process guard.** The --dev/--gate guard now patches builtins.open, io.open, os.open and numpy's
DataSource opener. It matches on basename, realpath and inode (a hard link under another name is blocked). Decoy
test: builtins/io/pathlib/os.open/numpy.genfromtxt/pandas are all blocked.
**A-FOLDS (minor): regroup_folds.** Each near-duplicate group is now stratified under one subset (its first
member's), so a group cannot cross folds, and an assert checks this. Dev-file folds are unchanged (no
cross-subset group there).
**A-DEMOS (minor): pre-D-WS kNN demo files.** run_full.sh VIEWS now stops if knn_demos/knn_rand_demos/kshot_demos.json
carry a knn_build_sha256 different from the current knn_build.py. The current files (3dd4ea19...) must be moved
aside and rebuilt before VIEWS.
**A-PRIOR (minor): prior exposure.** Reports 01-08 (lto/src_v4 Llama-1B analyses, before the split) read gold for
65 items now in TEST: 64 in results/lto samples and 1 in the v4 smoke csv. No boost artifact uses them; boost/
never imports results/lto.
Not changed (minor, documented): (i) M1/M2 cfg selection on the same inner folds that feed M3's stacking inputs
makes f5/f6 mildly optimistic on outer-training rows. This biases M3 toward over-weighting f5/f6 and does not leak
held-out or TEST labels. (ii) Boot clusters are subset|group, so the 43 cross-subset groups count as separate
clusters, which is slightly anti-conservative. (iii) The M4 demo cosine cap is enforced in the pool TF-IDF space.
M4 is also reported on `ndf`. (iv) No n_opt-aware letter prior in B11.
Tests re-run after the fixes (all CPU; outputs in the scratchpad, nothing under results/ overwritten except the new
v1b files): --dev, --gate on the dev files, synthetic FULL mode (refusals + one scored run on fake gold),
label-permutation test on dev (results in the Deviations log entry below).
