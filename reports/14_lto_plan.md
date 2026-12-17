# 14. LTO on Qwen2.5-Coder: plan for "LTO training with more data"

Status: PLAN ONLY. Nothing here has been run on TEST. Written 2026-12-16, CPU only. Inputs: the LTO paper (arXiv 2509.26314v3, ICLR 2026), a read-only design review of `lto/` and `boost/`, a ~23-minute GPU speed pilot on TRAIN items only, and `results/boost/gate/gate.md`. B-LoRA (report 13) is paused. Revised the same day after an adversarial review (CPU only; see "Review log" at the end).

## Plain-language summary

- **What LTO is.** The language model writes several step-by-step solutions to each question. A small separate network, the "latent reward model" (LRM), reads the model's internal activations for each solution and scores how likely that solution is to be right. LTO then picks one solution, favouring the high-scoring ones (Algorithm 1 in the paper).
- **What "training with more data" means here.** Only the small LRM is trained, now on the CodeMMLU TRAIN split. The Qwen LLM stays frozen: no fine-tuning, no LoRA. This follows the CodeImprove motivation of improving a deployed model without retraining it.
- **Why the earlier run was weak.** The Llama-3.2-1B run trained the LRM on only 288 questions. It could barely tell right from wrong solutions *to the same question*: within-question AUC 0.53, where 0.5 is chance. As a result LTO was no better than majority vote (−2.4 points, CI −8.3 to +3.3). The recommended run uses about 5 times more training questions (1,500 vs 288; 10 times in "Big"), but only 1.7 times more LRM training examples (6,000 vs 3,456), which is still 1/6 to 1/8 of the paper's ~37-49k examples per dataset. Training on all 9,588 POOL questions would match the paper's scale but costs about 111 GPU-hours of generation (decision D11). The hope is that more questions teach the LRM real correctness signals rather than which question is easy. The paper does not test whether more data helps; that rests on a theoretical bound. This plan therefore adds a cheap data-scaling curve (LRM trained on 250 / 500 / 1,000 / 1,500 questions, no extra generation) to test the PI's premise directly.
- **Main risk.** In the small pilot, step-by-step answers were *less* accurate than answering directly for 1.5B and 3B (33% and 38% vs direct 46% and 56% on TRAIN). These pilot numbers come from only 16-32 questions (±15 points), with a different repetition penalty from the planned one. LTO must close that gap before it can beat direct answering.
- **Cost.** Generation is the expensive part: about 1.5 / 3.4 / 5.5 GPU-seconds per solution for 0.5B / 1.5B / 3B, measured with the snapshot repetition penalty, so they need a re-check at the planned 1.0. The recommended configuration (R) needs about 68-70 GPU-hours: about 42 h before the dev gate (including about 6 h of LRM training and selection) and about 27 h after it (TEST plus cheap baselines). That is about 5 GPU nights, or up to 6-7 if the ±30% rate uncertainty goes against us.
- **Statistical power.** On the 1,500-item TEST subsample, the 95% CI half-width is about ±2.5 points for LTO − majority vote and about ±3 points for LTO − direct. "≥ 4 points with CI > 0 on all three models" passes reliably only if the true gain is about 6 points or more on every model (§1.1).
- **Recommendation.** Run the 0.5B model first as a one-night early check, then the full dev gate on all three models, and touch TEST (the pre-defined 1,500-item `testsub` in split_v1) only if the gate passes. Pre-register in two stages: the success rule and analysis plan **before any DEV generation** (P1), then the fitted models and choices before TEST (P2).

## 1. Goals and pre-registered success criterion

PI goal: an improvement of 4-8 points (NLP venue) or 5-10 points (AI venue) on Qwen2.5-Coder 0.5B, 1.5B and 3B, holding on all three models. 7B is out of scope.

Reference accuracies on TRAIN_X (5-fold CV, `results/boost/gate/gate.md`). TEST will differ somewhat.

| model | B0 direct zero-shot | B12 (B0 + format-shortcut features) | CoT stage-2 acc, speed pilot (n=32-64, noisy) |
|---|---|---|---|
| qwen05 | 30.3 | 49.8 | 27 |
| qwen15 | 46.3 | 58.5 | 33 |
| qwen3 | 56.3 | 63.0 | 38 |

The PI must freeze the success rule, endpoints, baseline list and statistics in **P1** (`results/lto_q/LTO_PREREG_P1.json`, written by the PI or user) **before any DEV generation**. If the rule were frozen only before TEST, it could be tuned after seeing the DEV results. P2 (`LTO_PROTOCOL_FROZEN.json`, §7) later adds code hashes, the fitted LRMs and the choices. Proposed:

- **Primary endpoint.** Δ = accuracy(LTO) − accuracy(B0 direct) on the TEST evaluation set, for each of the 3 models. Use a paired cluster bootstrap 95% CI (near-duplicate groups within subset strata, 10k resamples, seed 0, `boost/evaluate.Boot`), a sign-flip p-value, and Holm correction over the 3 models.
  - Because success requires all three models, the intersection-union principle already controls the error rate without a multiplicity correction. Holm is therefore conservative here; the PI may drop it (decision D4).
- **NLP-venue success** requires all of the following on every model:
  1. point Δ ≥ 4
  2. CI lower bound > 0 and p_Holm < 0.05
  3. CI lower bound of Δ(LTO − majority vote) > 0. This shows the gain comes from the latent reward and not just from sampling several times.
  4. the balanced-letter Δ is at least half the micro Δ. This guards against gains that come only from letter bias, as in boost condition 4.
  5. (attribution, decision D12) Δ(LTO − best non-latent selector) is reported with its CI. The non-latent selectors are best-of-N or Algorithm 1 with mean token log-prob, stage-2 letter confidence, or the surface reward S of §5. The words "the *latent* reward helps" are used only if this CI lower bound is > 0. Otherwise the claim is limited to "reward-guided selection helps".
- **AI-venue success.** Point Δ ≥ 5 and CI lower bound ≥ 2 vs B0 on all three models.
- **Honest format-shortcut bar.** Always report Δ(LTO − B12) and Δ(LTO+B12 − B12) with CIs. CodeMMLU has strong shortcuts: trailing whitespace (removed by D-WS), fixed exec-prediction answer strings, and the FIM gold line visible in the question. B12 already gains +19.6 / +12.2 / +6.7 over B0 on TRAIN without any reasoning. Realistically LTO alone will not beat B12. The defensible shortcut claim is "LTO+B12 > B12", meaning the latent signal adds information beyond the shortcuts.
  - **PI decision D3:** make this co-primary (as D-B12 is in boost) or keep it secondary and reported.
- **KNOW slice** (the 5 knowledge subsets) and the near-duplicate-free slice are reported as secondary. Shortcuts matter least on KNOW.
- **Compute is reported next to accuracy.** For each method, report generated tokens and GPU-seconds per question. LTO uses k CoT generations, while B0 uses one forward pass.

### 1.1 Power on the planned sample sizes (added in review)

Half-widths are scaled from the Llama run (LTO − MV half-width ≈ 5.7 points at n = 288 questions, question bootstrap). For LTO − B0 they assume 30-40% of items are discordant between CoT selection and direct readout. Cluster resampling widens them a little.

| comparison | DEV 953 | testsub 1,500 | full TEST 4,970 |
|---|---|---|---|
| LTO − MV, 95% half-width | ≈ ±3.1 | ≈ ±2.5 | ≈ ±1.4 |
| LTO − B0, 95% half-width | ≈ ±3.5-4 | ≈ ±2.8-3.2 | ≈ ±1.5-1.8 |

Consequences, to be read before P1:

- The rule "point Δ ≥ 4" passes only about 50% of the time per model if the true gain is exactly 4. It passes for all three models only about 1/8 of the time.
- On testsub (SE ≈ 1.5), the per-model pass rate is about 0.75 at a true gain of 5 and about 0.9 at a true gain of 6. All three models pass together about 40% of the time at 5 and about 70% at 6.
- Criterion 3 (LTO − MV CI > 0) has about 80% power per model only if the true LTO − MV gain is ≳ 3.5 points. The paper's closest analogue (CSQA) spans +0.4 to +14.9, and our Llama run gave −2.4.
- The AI-venue rule (CI lower bound ≥ 2) needs an observed Δ of about 5 on testsub, and a true Δ of about 7 or more to pass reliably.
- On full TEST, both bars are about 2× easier to clear statistically. If the claim must hold on all three models, prefer full TEST as the final set, or pre-register in P1 that testsub is the final set and accept the lower power (D2).

## 2. Data design on split_v1 (frozen)

| part | definition | size | use |
|---|---|---|---|
| POOL | `blora/train_uids_all.json` ∩ TRAIN_X | 9,588 | LRM training. R uses a seeded, subset-stratified subsample `N_tr` (1,500 in R). |
| DEV | lora_dev (fold-0 subset) | 953 | Run the go/no-go gate and the DEV report, once, after the config and β are chosen on POOL out-of-fold results (X5); also the cap pilot and the scaling curve. Never used to train the LRM or to select its config. |
| TEST | part=test | 4,970 (`testsub` = 1,500) | Evaluated once, after the freeze. `testsub` is the `testsub` flag already in split_v1: a frozen, label-free, roughly proportional per-subset sample (`testsub_v1|{subset}` seeds, report 09). It contains all 19 code_repair items, and 20 of 41 code_completion items. It was fixed before any LTO result, so it cannot be cherry-picked. Report micro accuracy on testsub as-is, plus a secondary estimate reweighted to the full TEST subset proportions. |

- **Why POOL is this set.**
  - `train_uids_all` already removes lora_dev, 699 TEST near-duplicates (including all 146 `lora_exclude_v1b` items), 79 lora_dev near-duplicates, and prompts over 1,024 tokens.
  - Intersecting with TRAIN_X means every POOL item already has a B0 readout (`results/boost/<m>/base/direct_trainx.pt`), so the B12 machinery works unchanged.
- **Subsample.** Keep all of code_completion, code_repair, dbms_sql and api_frameworks, which are small subsets. The rest is proportional to subset size. Seeded; recorded in `results/lto_q/lto_plan_v1.json` with sha256 of every input.
- **Leak asserts**, run on every load:
  - POOL ∩ (TEST ∪ DEV ∪ lora_exclude_v1b) = ∅
  - POOL ⊂ train_uids_all
  - no near-duplicate group spans POOL and DEV/TEST
  - every TEST row has gold = −1
- **One-shot demos come from TRAIN only.**
  - Each (question, sample k) gets its own random demo. The demo comes from `train_uids_all` (12,838 items), from the same subset as the question, has prompt_len ≤ 512, and is never from the question's own near-duplicate group.
  - The seed is `"lq|demo|{uid}|{k}"`, so the assignment is fixed in advance for every POOL, DEV and TEST uid.
  - Every demo uid is asserted to have part == train. Demo answers come from gold_train only.
  - The demo turn has the same form as boost k-shot: `user: <question>`, `assistant: The answer is (X).`
- **DEV is inside TRAIN_X (fold 0).** Any model fitted "on TRAIN_X" (B12, B7, the stacks) must be refit on TRAIN_X minus fold-0 DEV groups before it is scored on DEV. Otherwise DEV B12 is in-sample and the "LTO vs B12" comparison on DEV is biased against LTO. On TEST, B12 is fitted on all of TRAIN_X as in boost FULL.
- **Speed-pilot overlap.** The speed-pilot questions included 2 DEV items (1 for 3B). Only throughput and the overall accuracy were looked at, and nothing was selected on them. This is recorded here for completeness.
- **TEST.** `gold_test.json` stays unopened until the single final evaluation. TEST generation is impossible (the script refuses) until `results/lto_q/LTO_PROTOCOL_FROZEN.json` exists.

## 3. Generation settings

| setting | value | note |
|---|---|---|
| models | qwen05 / qwen15 / qwen3, revisions pinned in `boost/extract.MODELS`, fp32, sdpa | same weights as boost |
| prompt | Qwen chat template with default system prompt; 1-shot TRAIN demo; CodeMMLU CoT template ("Let's think step by step."); D-WS applied | same template family as B0 |
| sampling | temperature 0.7, top_p 1, top_k 0, **repetition_penalty forced to 1.0** | The snapshots set repetition_penalty 1.05 (0.5B, 3B) and 1.1 (1.5B), and `lto_generate.generate` does not override it. Left alone, it would silently differ by model size. **The speed pilot ran with the snapshot penalties.** Its rates, cap-hit fractions and CoT accuracies were therefore measured under different decoding. Without a penalty, small models may loop more, which means more cap hits and slower generation. Step 3 re-measures all three at 1.0 before the budget is committed (deviation X7: the paper does not state its decoding). |
| diversity | random 1-shot demo per sample **and** temperature sampling | The paper uses a random demo for diversity in general LLMs and does not state its decoding settings. Keeping T=0.7 as well matches our Llama run. Deviation X1. |
| samples per question | k = 4 on POOL (LRM training), k = 6 on DEV and TEST | The paper uses 5 per training problem and N = 20 at test. Fewer samples is a compute-driven choice (deviation X2). The paper's Fig. A4 shows LTO beats base already at N = 2 and improves with N. |
| max_new_tokens | pre-registered rule: the smallest of {384, 512, 768} with dev-pilot cap-hit ≤ 15%, same for all models; expected 512 | The Llama run hit the 384 cap 24% of the time. The Qwen pilot at 512 hit it 9-16%. |
| answer readout | Kojima stage 2: append the answer trigger and read the letter distribution (`G.score_and_pool`); also log the CodeMMLU-parser answer and the hit_cap flag | Truncated samples still get a letter. Deviation X3: the paper takes the trajectory's own final answer. The parser answer is logged so that this can be reported as a sensitivity check. |
| latent | one extra forward pass; every layer (1..L = 24 / 28 / 36) mean-pooled over the generated CoT tokens **only**, excluding the prompt, the stage-2 trigger and the forced letter; stored fp16 [L, d] | 42 / 84 / 144 KiB per sample (widths and depths checked against the pinned snapshot configs). Excluding the trigger and letter keeps the LRM from simply reading the forced choice. Which tokens the paper pools for general LLMs is not stated; it defines L as the output tokens. |
| free non-latent scores | in the same forward pass, log the mean and sum of token log-probs of the CoT under the model at T = 1, the stage-2 max letter probability, and the CoT length | Needed for the non-latent best-of-N baselines in §5, at no extra GPU cost |
| latent pass memory | token budget 12,000 per forward pass for 3B | At 24,000 the pilot reserved 25.2 GB on the 24 GB P6000 |

Disk for R (recomputed in review): about 21k samples per model (6,000 POOL + 5,718 DEV + 9,000 testsub + pilots). That gives about 0.9 / 1.8 / 3.1 GB (0.5B / 1.5B / 3B), about 6 GB of latents in total, plus about 0.3 GB of text. The earlier figure of 3.2 / 6.3 / 10.8 GB was about 3.5× too high. Big comes to about 9 GB, full TEST adds about 8.5 GB, and full-POOL training (D11) adds about 10 GB.
- LRM checkpoints are the larger risk. A 3B-width LRM has about 128M parameters, or 0.5 GB fp32. Save only the final model per model plus the out-of-fold *scores*, not every fold × config checkpoint (which would be about 9 GB for 3B).
- 81 GB is free, but the disk is 96% full and shared with other jobs. `lq_generate` should check that at least 10 GB is free before each shard.


### 3b. Keeping reasoning inside the cap (added 2026-12-16 at the project lead's request)

Problem seen in the Llama run and the Qwen pilot: the model keeps reasoning, hits the token cap and never states an answer (Llama: 24% of samples at 384 tokens; Qwen pilot at 512: 9-16%, 25-50% on code_completion, execution_prediction and FIM). A forced letter is still read, but the reasoning is unfinished and its latent is incomplete. Six measures, all required:

1. **Brevity instruction (prompt).** Two prompt variants are pre-registered: (a) the CodeMMLU CoT template ("Let's think step by step."); (b) the same plus "Think briefly and concisely, then finish with: The answer is (X)." The choice is made in the cap pilot (step 3) on **POOL (TRAIN) items, not DEV**, by a fixed rule: use (b) if its cap-hit rate is lower and its CoT stage-2 accuracy is not more than 2 points below (a); otherwise use (a). The 1-shot demo is shown in the same answer format. Deviation X9 (the paper's prompt has no length instruction).
2. **Stop as soon as the answer is stated.** A per-sequence stopping criterion ends generation when the text matches the answer pattern (e.g. "answer is (X)", "answer is X", "Answer: X", X a valid label of the item), so the model does not ramble after answering. The latent is pooled over the generated tokens up to and including that line. The stated answer is logged next to the forced letter (agreement rate reported).
3. **Cap from measured lengths.** max_new_tokens = the smallest of {384, 512, 768, 1024} meeting **both** targets in the cap pilot: overall cap-hit ≤ 5% and ≤ 15% on every subset (stricter than the earlier ≤15% overall rule). If even 1024 misses a subset target, use 1024 and report that subset as truncation-heavy. The budget (§6) is recomputed for the chosen cap before any big run.
4. **Loop detection.** A stopping criterion ends a sequence that is repeating itself (any 8-token n-gram occurring ≥ 4 times in the last 128 generated tokens, or the same line repeated 3 times). Such samples are flagged `looped` and go to step 5.
5. **Forced answer at the cap or loop (budget forcing; Muennighoff et al., s1, arXiv 2501.19393).** For every sample that ends without a stated answer, append "Therefore, among A through X, the answer is" and read the letter distribution (Kojima stage 2), so every sample has an answer.
6. **Track it openly.** Per model × subset: stated-answer rate, cap-hit rate, loop rate, accuracy on stated-answer vs forced samples, and every main result recomputed on finished samples only. Gate rule addition: if the overall cap-hit rate on DEV exceeds 10% for a model, the gate report must flag it.

Code: `lq_generate.py` implements 2 and 4 as `transformers` StoppingCriteria working per sequence in a batch (finished rows are masked out, not re-generated), and records `stop_reason` ∈ {answer, eos, loop, cap} per sample.

## 4. LRM design

**Paper-faithful core** (paper App. E, G.2; `lto/lto_analyze.LRM` already implements it):

- **Input.** The sequence of per-layer latents, mean-pooled over output tokens, treated as "thinking steps" (layer i = step i).
- **Architecture.** Sinusoidal positional encoding, a 2-layer Transformer encoder, mean pooling over layers, then a 2-layer ReLU MLP giving one logit.
- **Width** copied from the host model: 0.5B 896/14 heads/4,864; 1.5B 1,536/12/8,960; 3B 2,048/16/11,008.
- **Loss and training.** Binary cross-entropy on "this sample's final answer is correct", Adam, lr 5e-6, 10 epochs, batch size 32 (the paper does not state its batch size).
- **Reward.** r = LRM probability in [0, 1]. LTO uses Algorithm 1 with acceptance exp((r − r_max)/β), N = k, M = 1.

**Deviations, all pre-registered:**

(Deviations are numbered X1-X8 so they are not confused with the decisions D1-D12 in §10 or boost's D-WS / D-B12 / D-GATE.)

- **X4.** Feature standardisation uses POOL statistics, saved with the model. Needed because fp16 latents of different layers have very different scales.
- **X5. Small hyperparameter grid**: lr ∈ {5e-6 (paper), 2e-5, 1e-4} × epochs ∈ {10, 20}, and β ∈ {0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}. The paper sweeps β from 1e-3 to 1e-1 and does not state its default; 0.3 and 1 are outside its range.
  - **Selection is on POOL out-of-fold results, not on DEV** (changed in review). With 6 LRM configs × 7 β = 42 candidates, picking on DEV and then gating on the same DEV would inflate the DEV gate (winner's curse).
  - The criterion is the out-of-fold LTO − MV at N = 4 on POOL (split_v1 folds, grouped), with within-question AUC as the tie-break. Remaining ties go to the paper config, then to the larger β.
  - DEV is then used once, for the D-GATE and the DEV report, and so is an untouched estimate.
  - The 10-vs-20-epoch choice comes from checkpoints of a single 20-epoch run.
- **X6.** A linear probe reward (`fit_probe`) is a secondary comparison. If a simpler reward does as well, the paper's architecture is not what matters.
- **Out-of-fold scores.** POOL out-of-fold rewards use split_v1 folds, so near-duplicate groups never cross folds. They give honest TRAIN AUCs, the X5 selection, and inputs for the B12+CoT stack.
- **No final retraining.** The final LRM is trained on all of POOL with the selected config; it is not retrained on DEV.
- **X8. Truncated samples** (hit_cap) stay in LRM training and evaluation, as in the Llama run. Their latents cover only the first max_new tokens.
- **Data-scaling curve (added in review; tests the PI's "more data" premise, which the paper never measured).** Train the selected config on nested, seeded, subset-stratified POOL subsamples of 250 / 500 / 1,000 / 1,500 questions (and 3,000 in Big). Report DEV within-question AUC and DEV LTO − MV for each size. This needs no extra generation, only about 4 LRM fits per model. It is descriptive, not a success criterion.
- **Shortcut and identity controls for the reward.**
  - LTO compares samples of the same question, so question or subset identity cannot help it directly. Answer identity can, though. If the latent encodes "this trajectory argues for option X", the LRM can learn per-subset gold-letter priors or the option-text shortcuts B12 exploits (fixed exec-prediction strings, the visible FIM line).
  - Therefore train a **surface reward S** on the same POOL labels and folds. It is a logistic model on non-latent features of each sample: subset × chosen letter, the B12 probability of the chosen option, the stage-2 letter confidence, mean token log-prob, CoT length and hit_cap.
  - Report LTO with S next to LTO with the LRM (criterion 5). Also report the within-question AUC of the LRM after partialling out S (logistic of correctness on [S, r]).
- **Required diagnostic: within-question evaluation.**
  - Pooled AUC mixes "is this question easy?" with "is this solution right?". Only the second helps LTO, because LTO compares solutions to the same question.
  - Report within-question AUC on questions with mixed right/wrong samples, plus the fraction of such questions, overall and per subset.
  - The paper reports only pooled AUC.

## 5. Evaluation design and baselines

Each method is reported on DEV and TEST, per model, per subset, on KNOW, and on the near-duplicate-free slice.

| method | what it is |
|---|---|
| B0 direct | Existing zero-shot readout (`direct_*.pt`). The primary reference. |
| CoT single | Expected accuracy of one random CoT sample (share of the k votes on gold). Also the first sample, and the parser accuracy. |
| Majority vote (MV) | Vote over k; ties broken by summed stage-2 confidence (`vote`). |
| LRM-weighted vote | Votes weighted by r. The paper's Huginn table shows this within about 1 point of LTO. |
| Best-of-N by LRM | argmax r; the β → 0 limit of LTO. |
| **LTO** | Exact Theorem-2 expected accuracy at the chosen β\*, checked against a literal simulation of Algorithm 1; also a deterministic argmax variant. β sensitivity is secondary. |
| Probe-reward LTO | X6, secondary. |
| Best-of-N, mean token log-prob | argmax of the length-normalised CoT log-prob (logged for free). Non-latent scorer, required. |
| Best-of-N, stage-2 confidence | argmax of the max letter probability at readout (self-certainty, cf. the paper's "Self-Correction with Confidence Score" for Huginn). Also the confidence-weighted vote. Required. |
| LTO with surface reward S | Algorithm 1 with S instead of the LRM (§4). Shows whether the LRM adds anything beyond shortcut and answer-identity cues. Required. |
| Verbalized confidence / P(True) | Optional (D12, about +4 GPU-h on DEV + testsub). Adds one forward pass with "Is this answer correct? (A) Yes (B) No" after the CoT, read as a letter distribution. |
| 1-shot direct, demo ensemble | No CoT. The B0 direct readout with the same k sampled demos; majority and mean-probability vote over the k demos. Isolates the effect of the demo from the effect of reasoning plus reward. Prompt-only forward passes, about +2-3 GPU-h on DEV + testsub. Required. (Boost's B6 1-shot random demo on TESTSUB is a single-demo version of this.) |
| B0r official CoT | The boost B0r (official CodeMMLU generation + regex parser) on TESTSUB, if boost FULL produces it. Otherwise the greedy 0-shot CoT is reported from the cap pilot on DEV only. |
| Oracle | Any of the k samples correct. This is LTO's ceiling (92.4% for Llama). |
| B12 | B0 + model-free format-shortcut features. On TEST it is fitted on TRAIN_X exactly as in boost FULL. On DEV it is refitted without fold-0 DEV groups (DEV ⊂ TRAIN_X), so the DEV score is out-of-sample. |
| B12+CoT | The B12 stack plus log MV share, log WV share and log LTO mass, using out-of-fold LRM rewards and out-of-fold B12 scores for POOL rows. Fitted on the POOL subsample with L2 chosen by grouped CV. |

All selection methods operate on the same k samples per question, so their comparisons are paired.

Statistics come from the boost code:

- **Boot.** Paired cluster bootstrap over near-duplicate groups within subset strata.
- **Other tests and metrics.** Sign-flip permutation, Holm correction, McNemar for binary methods, balanced-letter accuracy, ECE.

## 6. Budget, from the measured pilot

Measured GPU-seconds per sample, including the latent forward pass: **0.5B 1.52, 1.5B 3.39, 3B 5.52**.

- **How the rates were derived** (re-derived in review from the scratchpad `lto_pilot/*.json`): the best generation batch plus the latent forward pass at a token budget of 12,000.
  - 0.5B: 1.40 (batch 16) + 0.12
  - 1.5B: 2.99 (batch 16) + 0.40
  - 3B: 4.69 (batch 16, only 32 samples) + 0.83
- **Uncertainty.** About ±30%. The 3B rate is likely 5-10% low because its pilot prompts were shorter (430 vs 452 tokens). All rates were measured with the snapshot repetition penalty (1.05 / 1.1), not the planned 1.0, at max_new = 512. A choice of 768 would raise them.
- **Re-check.** Step 3 re-measures the rates. If any rate is more than 20% above these figures, the budget table is recomputed and shown to the PI before night 1.

All per-stage figures below were recomputed in review as items × k × rate / 3600.

GPU-hours per stage:

| stage | items × k | 0.5B | 1.5B | 3B | all 3 |
|---|---|---|---|---|---|
| checks + cap pilot | ~180 dev × 2 | 0.2 | 0.5 | 0.6 | ~1.5 |
| LRM-train gen, 1,500 q | × 4 | 2.5 | 5.7 | 9.2 | 17.4 |
| LRM-train gen, 3,000 q | × 4 | 5.1 | 11.3 | 18.4 | 34.8 |
| DEV gen, 953 | × 6 | 2.4 | 5.4 | 8.8 | 16.6 |
| DEV gen, 953 | × 8 | 3.2 | 7.2 | 11.7 | 22.1 |
| TEST subsample (testsub), 1,500 | × 6 | 3.8 | 8.5 | 13.8 | 26.1 |
| TEST subsample, 1,500 | × 8 | 5.1 | 11.3 | 18.4 | 34.8 |
| full TEST, 4,970 | × 6 | 12.6 | 28.1 | 45.7 | 86.4 |
| full TEST, 4,970 | × 8 | 16.8 | 37.4 | 61.0 | 115.2 |
| full POOL train gen, 9,588 q (D11) | × 4 | 16.2 | 36.1 | 58.8 | 111.1 |
| LRM training + selection (GPU, fp32) | 3 lr × (5 out-of-fold + 1 full) runs of 20 epochs + scaling curve + surface reward | ~0.5 | ~1.5 | ~3.5 | **~5.5-6** |
| demo-ensemble direct + extra baselines | DEV + testsub, prompt-only | ~0.4 | ~0.8 | ~1.4 | ~2.6 |

A "GPU night" here means one unattended block of about 14 h.

- **LRM training cost.** The earlier estimate of "<1 / <1 / 1-2 h" was too low. It is a FLOP estimate, not a measurement: a 3B-width LRM has about 128M parameters, and 6,000 samples × 36 steps × 20 epochs comes to about 3e15 FLOPs, about 10 min per run on a P6000 in fp32. With 18 runs, the 3B LRM takes about 3.5 h.
- **R total.** Recomputed as 1.5 + 17.4 + 16.6 + 26.1 + ~6 + ~2.6 ≈ 70 GPU-h, which the tables below round to about 68 + 2.

| configuration | contents | GPU-h | nights | comment |
|---|---|---|---|---|
| **R (recommended)** | 3 models; train 1,500 q × 4; DEV 953 × 6; TEST = testsub 1,500 × 6 | **≈ 68 + 2** | **≈ 5** (6-7 at +30%) (pre-gate ≈ 42 h incl. LRM, TEST ≈ 27 h incl. baselines) | 5.2× the Llama run's training questions (288) but only 1.7× its LRM examples (6,000 vs 3,456). testsub gives CI half-widths of about ±2.5 (vs MV) and ±3 (vs B0); see §1.1 for what that can detect. |
| R-fast | R with length bucketing and token-budgeted batches (code-only speedups; pilot suggests 1.3-2× on 0.5B, less on 3B; unmeasured) | ≈ 45-55 | ~3.5-4 | Speedups must pass `lq_check` equivalence first. |
| Big | train 3,000 q × 4; DEV × 8; testsub × 8 | ≈ 100 | ~7 | Better LRM and tighter LTO; over budget. |
| R + full POOL (D11) | R with all 9,588 POOL q × 4 for training (38k LRM examples, the paper's scale) | ≈ 162 | ~12 | The literal "more data" option. Only worth it if the scaling curve on 1,500 q is still rising. |
| F1 | R on 0.5B + 1.5B only | ≈ 31 | 2-3 | Drops 3B, against the "all 3 models" goal. |
| F2 | R with k = 4 on DEV and TEST | ≈ 54 | ~4 | Smaller LTO headroom; the oracle ceiling drops. |
| F3 | R with 3B on 1,000 train q and 3B TEST k = 4 | ≈ 60 | ~4-5 | Mixed k complicates comparisons across models. |
| Early check only | 0.5B: train 1,500 × 4 + DEV × 6 + LRM | ≈ 5.5 | 1 | Run first in every configuration. |
| Full TEST | add 4,970 × 6 instead of testsub | +60 (+ ~5 baselines) | +4-5 | Only if testsub succeeds and the venue requires it. Must be pre-registered in P1 if it is the final claim. |

## 7. Run order, with gates

0. **P1 pre-registration** (PI or user, before any DEV generation): `results/lto_q/LTO_PREREG_P1.json` holds the success rule (§1), the final TEST set (testsub or full), the baseline list (§5), the selection criterion (X5), the gate rule, and the early-check policy.
1. `lq_make_plan` (CPU): subsample, demo assignments, hashes, leak asserts.
2. `lq_check` per model (GPU, DEV items only): prompt parity with B0 (direct readout equals `direct_trainx.pt` to < 1e-3), batched vs single forward, padded vs unpadded greedy, LetterReader on the Qwen tokenizer, repetition_penalty == 1.0, latent shape.
3. Cap and prompt pilot on qwen15, 20 POOL (TRAIN) items per subset (~1-2 h): picks the prompt variant and max_new by the §3b rules. It also measures CoT accuracy vs B0 on DEV, the main risk.
   - It also re-measures the s/sample of all three models at repetition_penalty 1.0, with a short run each.
   - If any rate exceeds the §6 rate by more than 20%, the budget is recomputed and shown to the PI.
4. **Night 1, qwen05.** Generate train and DEV, train the LRM, run `lq_select` (POOL out-of-fold), then `lq_evaluate --dev`.
   - **Early check:** if DEV within-question AUC ≤ 0.55 and LTO − MV < +1, report to the PI before spending about 60 more GPU-hours (policy D8).
   - If the design is changed after the PI sees qwen05 DEV results (prompt, features, grid), log the change. The qwen05 DEV result then counts as adaptive and exploratory, and the gate for qwen05 must say so. The rule for the other two models stays as fixed in P1.
5. **Nights 2-3, qwen15 then qwen3.** Generate train and DEV, train LRMs, select, run the DEV report.
6. **D-GATE (DEV only, binding).** Continue to TEST only if DEV Δ(LTO − MV) has a CI lower bound > 0 on at least 2 of 3 models. Also report DEV Δ(LTO − B0) for each model so the PI sees how likely the success rule is to pass. TEST has not been touched at this point.
   - Power note: the DEV half-width for LTO − MV is about ±3.1. This gate therefore passes reliably only if the true LTO − MV gain is about 4 points or more. It is strict by design; any softer gate must be fixed in P1, not after DEV.
   - Because X5 selects on POOL out-of-fold results, DEV is an untouched estimate at this point.
7. **Freeze (P2).** The PI or user writes `results/lto_q/LTO_PROTOCOL_FROZEN.json`: the P1 file's sha256 (the success rule is unchanged from P1), required predictions, sha256 of all `lto_q/*.py`, LTO_CHOICES.json, the plan and every LRM `model.pt`. An agent does not write this file.
8. **Nights 4-5.** `lq_generate --part test` (testsub) for the 3 models, then `lq_predict_test` (no gold).
9. `lq_evaluate --final_test`, once. A preflight checks the freeze hashes and that all predictions are present. It then logs `gold_opened` (fsync, to two logs) and opens gold once.

## 8. Code to write (all new; existing `lto/*.py` and boost files are only imported)

Code goes in `lto_q/`, outputs in `results/lto_q/`.

- `lq_common.py`: paths, the model registry (from `E.MODELS`), part definitions, leak asserts, gold_train loader, and a TEST-gold guard (`evaluate._guard_test_gold`).
- `lq_make_plan.py`: writes `lto_plan_v1.json`.
- **New CoT prompt builder.** `lto_generate.cot_prompt` reads `demo['answer']`, which `boost/extract.load_items` deletes, so a new builder is required.
- `lq_check.py`: the equivalence audit (step 2).
- `lq_generate.py`: resumable shards of 256 items (`.jsonl` plus fp16 `.lat.npy`). It refuses `--part test` before the freeze. It reuses `G.generate`, `G.score_and_pool` and `G.LetterReader`, with repetition_penalty set to 1.0 at runtime.
- `lq_train_lrm.py`: memory-mapped fp16 latents, the grid, saved `model.pt`/`norm.npz`, out-of-fold POOL scores and DEV scores. Never loads TEST latents.
- `lq_select.py`: choice of LRM config and β on POOL out-of-fold results only (X5), writing `LTO_CHOICES.json`; then a single DEV pass writing `dev/dev_report.md`. It must not read DEV labels before `LTO_CHOICES.json` is written and hashed.
- `lq_surface.py`: the surface reward S, the free non-latent scorers, and the demo-ensemble direct baseline (§5).
- `lq_predict_test.py`: TEST predictions via `C.write_preds`, with no gold.
- `lq_evaluate.py`: `--dev` and `--final_test` modes, the latter mirroring boost's `_full_preflight`. Writes `final/{summary.csv, per_subset.csv, eval_results.json, report.md}`.
- **Not reused from `lto/`:** `load_subset`, `cot_prompt`, `run` (no revision pin), and `fit_lrm`/`load_run` (they never save the model and use too much RAM).

## 9. Risks

1. **CoT may be worse than direct answering.** Pilot CoT accuracy was 27/33/38 vs B0 30/46/56 on TRAIN. The pilot accuracies come from 64 / 64 / 32 samples on 32 / 32 / 16 questions, so each is about ±15 points. The B0 figures are TRAIN_X averages, not the same items. On Llama, CoT was 38.5 vs direct 43.8. Even a perfect pick among weaker samples may not beat B0 by 4 points on 1.5B and 3B. Step 3 measures this on DEV before the big spend.
2. **The LRM may learn question identity or subset, not correctness.** Pooled AUC can look good while within-question AUC stays at chance (Llama: 0.60 vs 0.533). Mitigations: within-question AUC is a required diagnostic, the gate is defined on LTO − MV, and grouped folds are used.
3. **Format shortcuts and answer identity.** Any gain may come from surface cues rather than reasoning. Within a question, the LRM can still exploit *which option* a trajectory argues for, through letter priors or B12-style option cues. Mitigations: D-WS, the B12 and LTO+B12 comparisons, the KNOW slice, balanced-letter accuracy, and the surface reward S with criterion 5 (§4, §5).
4. **Truncation.** 9-16% of samples hit the 512-token cap in the pilot, up to 25-50% on long subsets (code_completion, execution_prediction, FIM). Truncated reasoning may still yield a letter, but its latent is incomplete. Mitigated by §3b (brevity prompt, stop-at-answer, measured cap with ≤5% overall / ≤15% per-subset targets, loop detection, forced answer, full reporting).
5. **Too little headroom.** If the k samples nearly always agree, LTO cannot beat MV (paper Table A3). Report the mixed-question fraction and the oracle.
6. **Compute overrun** (±30%). Stage by model and keep the early check.
7. **Demo leakage.** Demos come from TRAIN only, never from the question's near-duplicate group, enforced by asserts.
8. **Conflict over the one-shot TEST look.** The boost FULL one-shot TEST evaluation has not happened yet (no eval_log). The LTO final evaluation opens the same `gold_test.json`, and the boost preflight cannot see the LTO logs. See decision D7.
9. **Generalisation from the paper.** The paper's smallest model is about 3.5-4B, it has no code multiple-choice results, and on CSQA (closest analogue) gains over MV range from +0.4 to +14.9. The "more data helps" argument is theoretical: no data-scaling experiment is reported. Our scaling curve (§4) is the first measurement of it.
10. **Low power for the all-three-models rule** (§1.1). Even a real 5-point gain on every model fails the testsub rule more often than not. This must be accepted, or the final set changed to full TEST, in P1.
11. **Decoding mismatch with the pilot.** Rates, cap-hit fractions and CoT accuracy were measured with the snapshot repetition penalty. They are re-measured in step 3.

## 10. Decisions for the user / PI

- **D1. Budget and configuration.** R (≈ 68-70 GPU-h, about 5 nights; recommended), R-fast (also write and verify batching speedups), or a fallback: F1 (0.5B + 1.5B, ≈ 31), F2 (k = 4, ≈ 54), F3 (cheaper 3B, ≈ 60).
- **D2. TEST set.** testsub of 1,500 items (recommended for budget, but see the power table in §1.1: all three models pass "≥ 4, CI > 0" reliably only at true gains of about 6) or the full 4,970 (+60 GPU-h, about half the CI width). Whichever set is the final claim must be fixed in P1. A full-TEST run added after a positive testsub result is a second look at the same TEST; report both, with the P1-designated one as primary.
- **D3. Format-shortcut bar.** "LTO+B12 > B12" co-primary (stricter, mirrors boost D-B12) or secondary and always reported.
- **D4. Primary reference and multiplicity.** B0 direct (the PI's "improvement"), with LTO > MV as a required condition (recommended), or MV alone (the paper's comparison, easier to pass). Also choose Holm over the 3 models (conservative) or no correction (valid, because all three must pass).
- **D5. Diversity source.** Random 1-shot demo + T = 0.7 (recommended, as in the Llama run), or demo-only with greedy decoding (paper-literal for general LLMs, possibly less diverse).
- **D6. Sample counts.** k = 4 for training and k = 6 for evaluation (recommended), or k = 8 for evaluation (+15 GPU-h).
- **D7. Order of the one-shot TEST look.** Run the boost FULL and LTO final evaluations together, or record in writing that boost FULL is retired. One of the two is needed before any `gold_test.json` read.
- **D8. Early-check policy.** Whether a weak qwen05 result (within-question AUC ≤ 0.55) stops the run or only triggers a report.
- **D9. Who writes the freeze.** Confirm that the PI or user writes both `LTO_PREREG_P1.json` (before any DEV generation) and `LTO_PROTOCOL_FROZEN.json`, and that agents never generate on TEST before it exists.
- **D10. B-LoRA.** It stays paused. Confirm that its GPU queue is released for LTO.
- **D11. How much "more data".** R's 1,500 questions (6k LRM examples, 1.7× the Llama run's examples, about 1/7 of the paper's scale) is the default. Full POOL (9,588 questions, 38k examples, the paper's scale) costs about +94 GPU-h. Recommended: R first, then extend toward full POOL only if the DEV scaling curve is still rising at 1,500.
- **D12. Attribution bar and optional scorer.** Whether criterion 5 (LTO beats the best non-latent selector) is required for the headline "latent reward" claim (recommended) or only reported. Whether to add the verbalized-confidence / P(True) scorer (about +4 GPU-h).

## Review log (adversarial review, 2026-12-16, CPU only; no TEST label, no frozen file, no existing code touched)

Confirmed and fixed in this file:

1. **Budget.** The per-stage rows were re-derived from the pilot JSONs (1.40+0.12, 2.99+0.40, 4.69+0.83 s) and match within rounding. Corrected:
   - the R total, from ≈ 60-64 to ≈ 68-70 GPU-h;
   - the summary's "34 h pre-gate" and the table's "36 h", which disagreed, to ≈ 42 h;
   - the LRM training cost, from ≈ 3 to ≈ 6 GPU-h;
   - Big from 92 to ≈ 100, F1 from 28 to ≈ 31, F2 from 46 to ≈ 54, F3 from 52 to ≈ 60.
2. **Pilot decoding differed from the plan.** The pilot used the snapshot repetition_penalty 1.05 / 1.1, while the plan forces 1.0. Its rates, cap-hit fractions and CoT accuracies are therefore not directly transferable. A re-measure step and a budget trigger were added.
3. **Disk was overstated about 3.5×.** It is about 6 GB of latents for R, not 20 GB. The real risk is LRM checkpoints (0.5 GB each for 3B), so save only the final models. A free-space check was added.
4. **Winner's curse.** 42 configs were selected on DEV and then gated on the same DEV. Selection now uses POOL out-of-fold results, and DEV stays untouched for the gate.
5. **The success rule could be set after seeing DEV.** It was frozen only before TEST. It is now P1, before any DEV generation.
6. **B12 on DEV was in-sample.** DEV ⊂ TRAIN_X fold 0, and B12 was fitted on all of TRAIN_X. It must be refitted without the DEV groups for DEV numbers.
7. **Missing baselines.**
   - best-of-N by mean token log-prob, and by stage-2 confidence (non-latent);
   - LTO with a surface or shortcut reward;
   - the 1-shot demo-ensemble direct readout (separates the demo effect from the reasoning effect);
   - optional P(True);
   - compute reported per method.
   Self-consistency with the same N (MV) and direct zero-shot (B0) were already present.
8. **Shortcut gaming within a question.** The LRM can reward the option a trajectory argues for (letter priors, B12-style option cues). Added the latent pooling over CoT tokens only, the surface-reward control, and criterion 5.
9. **Statistical power was not analysed.** "±2-2.5" understated the LTO − B0 width. Added §1.1. The "≥ 4 on all three" rule has about 1/8 pass probability at a true +4, and about 40% at a true +5, on testsub.
10. **"5 to 7 times more training data".** The ratio holds for questions only. LRM examples grow just 1.7×, and that is still about 1/7 of the paper's scale. Added the full-POOL option (D11) and the scaling curve.
11. **Deviation numbering clashed with the decision numbering** (D1, D5, D6, D7 were used for both). Deviations are now X1-X8. Unlabelled deviations were added: X3 (forced-letter readout vs the trajectory's answer), X7 (decoding), X8 (truncated samples).
12. **Holm with an all-three rule is conservative.** Noted as part of D4.
13. **The testsub definition was unspecified.** It is now pinned to split_v1's existing frozen `testsub` flag.
14. **Pilot overlap.** The pilot included 2 DEV items. Harmless, now recorded.
15. **3B latent pass memory.** The pilot reserved 25.2 GB at a token budget of 24,000. The plan now uses 12,000.

Checked and refuted, no change needed:

- **TEST leakage into LRM training or demos.** POOL = train_uids_all ∩ TRAIN_X = 9,588, verified, with 0 DEV items. train_uids_all (12,838) excludes TEST near-duplicates, and demos come only from it with labels from gold_train. TEST generation is gated on the freeze.
- **Edits of frozen files.** The plan only imports from boost/ and lto/.
- **Paper-faithfulness claims.**
  - Holds: the LRM architecture, the widths (checked against the pinned snapshot configs: 896/14/4864/24, 1536/12/8960/28, 2048/16/11008/36), lr 5e-6 and 10 epochs, the BCE loss, Algorithm 1 with M = 1, the β range 1e-3 to 1e-1 with no stated default, demo-based diversity, 5 samples per training problem and N = 20, Fig. A4 (N = 2 beats base), and the weighted vote within about 1 point of LTO for Huginn.
  - Correctly flagged: the batch size of 32 is ours, and token pooling for general LLMs is unstated.
- **Pilot items.** They were TRAIN only (asserted in the pilot script).
- **The B12 − B0 gains** (+19.6 / +12.2 / +6.7) match gate.md.

## Implementation deviations (step 1 code, 2026-12-16; CPU-tested only, nothing generated yet)

Recorded while writing `lto_q/` (lq_common, lq_make_plan, lq_generate, lq_check, lq_pilot_report, queue_step1.sh). None of them touches DEV or TEST data beyond recording uid lists.

1. **Plan file.** `results/lto_q/plan.json` (not `lto_plan_v1.json`). POOL = 9,588 as stated.
2. **PILOT carved out first.** 20 POOL items per subset (180) are drawn first and kept disjoint from the LRM-train sample. The "keep all" small subsets therefore keep all *non-pilot* items: api_frameworks 390/410, code_completion 77/97, code_repair 24/44, dbms_sql 199/219. The total stays 1,500 by proportional fill from the large subsets (exec 181, FIM 131, others 75, prog_syntax 250, software_principles 173). Nested 250/500/1,000 subsamples (scaling curve) and a 3,000 superset ("Big") are also recorded.
3. **Pilot and checks on POOL (TRAIN), not DEV.** §7 step 2 said "DEV items only" and step 3 "CoT vs B0 on DEV". Both now use POOL items, so nothing is generated on DEV before P1. The pilot runs all three models (qwen3 on 10 items per subset to keep the queue near 3 GPU-h) with one generation at max_new 1024 and k = 2 per prompt variant; the 384/512/768 results come from forced-letter readouts on the first c CoT tokens of samples longer than c (equivalent to generating at cap c, because generation and stopping are causal).
4. **Rule interpretation (§3b).** Prompt variant: decided on qwen15 at the reference cap 512 ((b) iff its cap-hit is lower and its stage-2 accuracy is at most 2 points below (a)); the other models are shown as sensitivity. Cap: the targets (≤ 5% overall, ≤ 15% per subset) must hold on every piloted model, one cap for all.
5. **Stopping details.** Answer pattern: `answer is (X)`, `answer is X`, `Answer: X` (case-insensitive cue, optional `:`/`**`), X a valid label (case-sensitive). A bare X must be followed by a terminator (space, newline, `.`, `,`, `)`, `*`, `:`, `;`, `!`) so "answer is Always" does not stop. Line-loop rule implemented as 3 *consecutive* identical non-empty lines (right-stripped). The latent includes the token that completes the answer pattern and excludes a final EOS, the trigger and the forced letter.
6. **Own generate / scoring functions.** `G.generate` cannot take StoppingCriteria or override the repetition penalty, so `lq_generate.generate_batch` replaces it. `score_batch` mirrors `G.score_and_pool` and adds CoT token log-probs and an underflow-free letter log-prob; `lq_check` asserts that it matches `G.score_and_pool` and the boost direct readout. transformers 4.57 can silently revert an explicit `repetition_penalty=1.0` to the snapshot value (`use_model_defaults`). We pass `use_model_defaults=False`, and every batch asserts that the logits processors HF actually built are only `TemperatureLogitsWarper`.
7. **Demo turn.** For both variants, the demo user turn is the CodeMMLU zero-shot template (as in boost k-shot), and the demo answer is `The answer is (X).`, which is the answer format variant (b) asks for. Demos are pre-assigned for k ≤ 8 for every POOL, DEV and TEST uid (no labels read; the demo gold is read at generation time from the dataset and cross-checked against gold_train.json).
8. **Pilot rates.** The pilot rates are measured at max_new 1024 and repetition_penalty 1.0. They are projected to the chosen cap by scaling each batch's decode time by min(steps, cap)/steps, which is conservative.
9. **Variant (b) wording (review, GPU smoke on 9 PILOT items, qwen05).** The literal text "…then finish with: The answer is (X)." was copied verbatim by qwen05 in 10/18 samples ("The answer is (X)." with no reasoning and no stated letter). A second wording ("…The answer is (X), where X is the letter of the correct option.") was still copied in 8/18. Variant (b) is now "Think briefly and concisely, then finish with \"The answer is\" followed by the letter of the correct option in parentheses." (0/18 copies, 15/18 stopped on a stated answer). Same intent as §3b measure 1; no pilot result had been produced when it changed. `plan.json` was regenerated only to update the `lq_common.py` hash; every list hash is unchanged.
10. **Answer pattern widened (review).** `**Answer**: X` and `answer is $\boxed{X}$` also stop generation (the first version missed both). A sample that ends with "… the answer is X" directly followed by EOS (no terminator, so the stop rule cannot fire) has its stated answer parsed post hoc and counts as stated in the pilot report.
11. **Pilot report additions (review).** Accuracy on samples without a stated answer (forced answer), the share of CoTs of at most 16 tokens (answered without reasoning), and the share that copy the placeholder "answer is (X)". Float tolerance 1e-9 on the 5% / 15% / 2-point thresholds.
12. **Open issue for the PI, not changed: the bare-answer demo suppresses reasoning.** Because the 1-shot demo's assistant turn is just "The answer is (Y).", qwen05 answered immediately (CoT of 6-7 tokens, no reasoning) in about 40% of smoke samples in both variants (7/18 in (a), 8/18 in (b)). The latent of such a sample is pooled over about 6 tokens. The pilot report now shows this rate per model × variant. If it stays high on qwen15/qwen3, the demo format (§2) needs a decision before the LRM-train generation.
13. **Open issue, not changed: 8-gram loop rule cuts some legitimate execution traces.** One smoke sample (execution_prediction) was stopped as `loop` in the middle of a correct line-by-line trace ("- For `i = 2`, `B[3]` is 5, which is not 1, so `count` remains 0."). The rule follows §3b as written; the pilot report's per-subset loop rate shows how often this happens.
