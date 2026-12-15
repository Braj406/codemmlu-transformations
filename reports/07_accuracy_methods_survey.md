# 07 — Survey: inference-only methods to raise CodeMMLU accuracy for a 1B instruct model

Scope: test-time methods only (no weight updates). Setting: Llama-3.2-1B-Instruct, fp32, single Pascal GPU,
CodeMMLU (2410.01999) 4-option MCQ, pipeline already has (i) direct letter-logit scoring, (ii) sampled CoT
trajectories (12 per question) with Kojima-style answer extraction, (iii) all-layer hidden states mean-pooled over
output tokens feeding an LTO-style (2509.26314) correctness classifier, (iv) option rotation/PriDe, Re2, RaR,
EchoPrompt, GKP, Step-Back, FormatSpread, EigenScore.

Key observations driving the ranking:
- Direct letter scoring beats CoT on knowledge-heavy subsets (api_frameworks 72 vs 58, software_principles 47 vs 36);
  CoT helps on "others" and programming_syntax.
- CoT frequently hits the token cap on code subsets (answer extraction then fails or is noisy).
- We already have hidden states and token log-probs for every trajectory, so methods that reuse them are ~free.

All arXiv IDs and titles below were verified against the arXiv API (export.arxiv.org) on 2026-12-14.
"Evidence" notes describe what the papers report as best I know it; where I am not certain of a detail
I say so. None of these papers evaluated on CodeMMLU, and very few evaluated 1B models, so every item is a
hypothesis to test, not a guaranteed gain.

---

## (a) Ranked shortlist

Cost notation: F = one forward pass over the prompt (letter scoring), G = one sampled CoT generation.
Baselines: direct = 1F; current CoT-SC = 12G.

### 1. Selective CoT: answer directly, escalate to CoT only when needed (confidence/feature routing)

- **2409.12183 — To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning**
- **2404.10136 — Language Model Cascades: Token-level uncertainty and beyond**
- **2310.03094 — Large Language Model Cascades with Mixture of Thoughts Representations for Cost-efficient Reasoning**

Mechanism. 2409.12183 is a meta-analysis (100+ papers) plus experiments on ~14 models showing CoT gains concentrate
on math/symbolic tasks; on MMLU nearly all of the CoT gain comes from questions containing an "=" sign (i.e.
symbolic/computational items), and on knowledge items CoT is neutral or harmful. Cascade papers decide whether to
escalate using the cheap model's own confidence (2404.10136 shows aggregating token-level uncertainty, e.g.
quantiles of per-token log-probs, beats simple sequence probability as a deferral rule; 2310.03094 uses
answer consistency across samples/representations as the escalation signal). Applied here, the "cascade" is
within one model: direct answer first, CoT-SC only for uncertain or computational items.

Cost. 1F for every item + 12G only for the routed fraction (often 30–60% of items), so cheaper than CoT-SC.

Why it fits. It directly attacks the dominant observation: CoT hurts on api_frameworks/software_principles but
helps on others/programming_syntax. Routing rules to test, in increasing sophistication:
(a) per-subset oracle routing on a dev split (upper bound of a static policy);
(b) item-level feature rule from 2409.12183: route to CoT if the question/options contain code that must be
executed/traced (e.g. "=", "print", "return", "output", loops), else direct;
(c) confidence rule: route to CoT if direct max letter prob < tau (tau tuned on dev), or if PriDe-debiased
top-2 margin is small;
(d) combine: final answer = CoT-SC vote only if the vote share exceeds the direct confidence (the two
confidences are on different scales, so calibrate both on dev, e.g. Platt scaling).

Evidence strength. Strong for "CoT helps mainly on symbolic items" (many models, but mostly >=7B). Cascades
evidence is on larger model pairs (e.g. FLAN-T5 / GPT-3.5 to GPT-4), not self-cascades in a 1B model. Expect
the gain to be at least max(direct, CoT) per subset if tau is tuned per subset; risk is mainly dev/test overfit.

Pipeline plug-in. Uses existing letter-scoring readout (confidence) and existing CoT-SC (escalation). No new
model code.

### 2. Read the latent correctness signal at the exact answer tokens (and use it to pick answers)

- **2410.02707 — LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations**
- **2504.05419 — Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification**
- **2412.09563 — Does Representation Matter? Exploring Intermediate Layers in Large Language Models**

Mechanism. 2410.02707 shows truthfulness information is concentrated in the hidden states of the *exact answer
tokens* (not the last token, not a mean over the whole output); linear probes there detect errors much better,
and using the probe to choose among sampled answers raises accuracy above greedy/majority in several cases
(they also find a gap where the model's internal "preferred" answer is right but it generates a wrong one).
2504.05419 probes hidden states at intermediate-answer positions within long CoT and finds correctness is
linearly decodable and well calibrated, enabling early exit. 2412.09563 finds intermediate layers often give
better representations than the final layer for downstream probing.

Cost. Zero extra passes (hidden states are already stored); a small logistic-regression/MLP fit on a held-out split.

Why it fits. Our LTO classifier mean-pools over *all* output tokens; for 1000-token CoTs that hit the cap, the
pool is dominated by reasoning noise and truncation. Pooling at the final-answer letter token (after forced
answer extraction, see #4), or at the last token before it, should be a much sharper signal. Also: on the
*direct* pass, a per-layer probe on the hidden state at the answer position can re-rank options (option-wise
probing: append each option as "Answer: X" and probe; 4F per item).

Evidence strength. 2410.02707: Mistral-7B, Llama-3-8B (+instruct variants), 10 datasets incl. TriviaQA, HotpotQA,
Math, Winobias, IMDB, NLI; probes generalize poorly across tasks (so train per subset or on mixed CodeMMLU).
2504.05419: reasoning models (R1-distill etc.), math. Not shown at 1B; small-model hidden states are probably
less linearly separable, so expect smaller gains.

Pipeline plug-in. Change pooling in the LTO feature extractor: features = concat over layers of h[answer_token]
(+ h[answer_token-1]); select layer by dev AUROC (try middle layers). Use probe score for best-of-12 selection
or as vote weights (#3). Must keep train/test question splits disjoint (CodeMMLU has no official train split;
use k-fold over questions).

### 3. Confidence-weighted self-consistency (replace plain majority vote)

- **2502.06233 — Confidence Improves Self-Consistency in LLMs** (CISC)
- **2508.15260 — Deep Think with Confidence** (DeepConf)
- **2502.18581 — Scalable Best-of-N Selection for Large Language Models via Self-Certainty**

Mechanism. CISC weights each sample's vote by a model-derived confidence (best variants: normalized sequence
probability or a P(True) self-evaluation), with a softmax temperature tuned on dev; reaches SC accuracy with
far fewer samples (they report >40% sample reduction on average) across a range of open models
(I believe 2B–27B, Gemma/Qwen/Mistral/Llama families) on GSM8K, MATH, MMLU-Pro, BBH-style tasks. DeepConf computes
local "group confidence" from token log-probs over sliding windows, filters out the lowest-confidence traces
(offline) or kills them early (online), then votes; large gains on AIME/HMMT with reasoning models (gpt-oss,
DeepSeek-distill, Qwen3). Self-certainty uses KL(uniform || token distribution) averaged over the response as a
reward-free confidence and combines it with Borda voting; evaluated on Llama-3.1-8B / Qwen-family on math,
code and reasoning.

Cost. Zero extra (all from logprobs of existing 12 samples). DeepConf-online can cut generation tokens.

Why it fits. With a 1B model many of the 12 trajectories are degenerate (loops, truncation, no answer); these
have characteristic low/oscillating token confidence. Down-weighting or dropping them is the cheapest possible
improvement over majority voting, and a fair baseline to beat before claiming LTO gains. Also add the
*direct-answer letter distribution* as one extra weighted "voter" (hybrid direct+CoT ensemble), which addresses
the subsets where CoT hurts.

Evidence strength. Moderate; CISC is closest to our setting (open models, MCQ benchmark MMLU-Pro included).
DeepConf is reasoning-model/math-centric. Gains shrink when samples are already mostly correct or mostly wrong.

Pipeline plug-in. For each trajectory compute: mean log-prob, lowest-window mean log-prob (DeepConf "tail/
lowest group"), self-certainty, and P(answer letter) at extraction. Compare majority vs weighted vote vs LTO
classifier vs classifier-weighted vote. These are also good extra features for the LTO classifier.

### 4. Fix truncated CoT: budget forcing + concise/budgeted CoT prompts

- **2501.19393 — s1: Simple test-time scaling** (budget forcing)
- **2412.18547 — Token-Budget-Aware LLM Reasoning**
- **2401.05618 — The Benefits of a Concise Chain of Thought on Problem-Solving in Large Language Models**
- **2412.21187 — Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs**

Mechanism. Budget forcing: when the thinking budget is reached, stop and append an end-of-thinking delimiter plus
"Final Answer:" to force an answer (and optionally "Wait" to extend). Token-budget prompting states an explicit
budget in the prompt ("use fewer than N tokens"), reducing length with small accuracy loss. Concise CoT ("be
concise") roughly halves response length with negligible accuracy change for GPT-3.5/GPT-4 on MCQ exams.
2412.21187 documents overthinking (many redundant solution rounds after the first correct answer).

Cost. Budget forcing: +1F per truncated trajectory (score the letter after appending "Therefore, the answer is (").
Concise prompts reduce G cost.

Why it fits. CoT hitting the cap on code subsets means many votes are currently "no answer" or noisy. Forcing a
letter readout at the cap (and reading letter logits, not generated text) recovers a usable vote from every
trajectory and gives a clean answer-token position for #2. Also try cap-dependent accuracy curves (256/512/1024)
since 1B models often loop, and shorter caps may *raise* accuracy.

Evidence strength. s1's budget forcing was shown on a fine-tuned Qwen2.5-32B; the forcing trick itself is
inference-only and generic. Concise/budget prompts: GPT-3.5/4-class models; 1B models may ignore length
instructions, so measure actual length.

Pipeline plug-in. In the CoT generator, on max_new_tokens hit: append answer-trigger and do letter scoring
(same readout as direct). Store a flag "forced" as a classifier feature.

### 5. Cloze / PMI scoring of option text (for code-valued options)

- **2104.08315 — Surface Form Competition: Why the Highest Probability Answer Isn't Always Right**
- **2210.12353 — Leveraging Large Language Models for Multiple Choice Question Answering**
- **2404.08382 — Look at the Text: Instruction-Tuned Language Models are More Robust Multiple Choice Selectors than You Think**
- **2402.14499 — "My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models**

Mechanism. Cloze scoring = score each option's text as a continuation (length-normalized log-prob); domain-
conditional PMI divides by the option's probability under a generic "Answer:" context, removing surface-form
competition. 2210.12353 shows symbol (letter) scoring wins only when the model has strong "multiple-choice symbol
binding" (MCSB), an ability that grows with scale — smaller models bind letters poorly and do better with
cloze. 2404.08382 / 2402.14499 show first-token letter probabilities can disagree with the model's text answer
and are more sensitive to option order than text answers.

Cost. 4F (one per option; batchable, code options can be long) + 4F for the PMI unconditional term (cacheable).

Why it fits. code_completion, fill_in_the_middle and code_repair have options that are code snippets; scoring
"which completion is most likely after this code" is exactly what a code-pretrained LM does well, independent of
letter binding. For a 1B model MCSB is plausibly weak (our PriDe results should tell: large rotation sensitivity =
weak binding). Likely worse on software_principles-style conceptual items, so route per subset.

Evidence strength. 2104.08315: GPT-2/GPT-3 families on 16 MCQ datasets (zero-shot). 2210.12353: Codex/GPT-3 family,
OPT etc. 2404.08382/2402.14499: 7B+ instruct models. Strong methodological basis; size-dependence is the
reason to try it at 1B.

Pipeline plug-in. New scorer alongside the letter scorer; ensemble (sum of z-scored log-probs) letter + cloze/PMI;
hidden states at the end of each option give option-wise features for #2.

### 6. Layer-contrastive / early-layer readout of the letter (DoLa-style, from stored hidden states)

- **2309.03883 — DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models**
- **2411.02433 — SLED: Self Logits Evolution Decoding for Improving Factuality in Large Language Models**
- **2303.08112 — Eliciting Latent Predictions from Transformers with the Tuned Lens**

Mechanism. DoLa computes next-token logits from the final layer and from a dynamically chosen "premature" layer
(via logit lens: final norm + LM head), and scores tokens by log p_final - log p_premature, amplifying knowledge
that emerges in later layers. SLED instead uses early-layer logits to estimate a latent "true" distribution and
nudges the final distribution toward it. Tuned lens learns per-layer affine translators (a probe, not a weight
change) for better intermediate readouts.

Cost. ~0: the four letter tokens' logits at every layer are a 4 x d matmul per layer on stored hidden states.

Why it fits. A cheap, training-free re-scoring of the direct answer; may help where the final layer is biased by
format/letter priors. Can also be a feature set for the probe (#2): per-layer letter logits (L x 4) are a compact,
interpretable feature.

Evidence strength. DoLa: LLaMA-1 7B–65B, TruthfulQA (incl. MC1/MC2), FACTOR, StrategyQA, GSM8K; gains mostly on
TruthfulQA, small elsewhere; later work reports inconsistent gains on other models. SLED: reports gains across
Llama-2/3 and Gemma families including small sizes (I am not certain the smallest tested is <=2B). Treat as
low-cost exploratory.

Pipeline plug-in. Logit-lens readout of letter tokens from all-layer hidden states at the answer position; grid
over premature layer on dev; compare with plain final-layer letter scoring.

### 7. Calibrating the letter readout (content-free / batch calibration)

- **2309.17249 — Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering**
- **2102.09690 — Calibrate Before Use: Improving Few-Shot Performance of Language Models**
- **2305.19148 — Mitigating Label Biases for In-context Learning** (domain-context calibration)

Mechanism. Contextual calibration estimates the label prior with a content-free input ("N/A") and divides it out;
domain-context calibration uses random in-domain words instead; Batch Calibration simply estimates the
contextual prior as the mean label distribution over the test batch (per subset) and subtracts it in log space.

Cost. BC: 0 extra (post-hoc on stored letter probs). CC/DC: 1–a few F per prompt template.

Why it fits / caveat. Overlaps conceptually with PriDe (which estimates per-letter prior via permutations), so
gains over PriDe may be small; but BC is free to try per subset and composes with any readout (direct, cloze,
DoLa). Useful also as a per-subset prior removal before routing thresholds (#1).

Evidence strength. CC: GPT-2/GPT-3 few-shot classification, large gains in few-shot, smaller for instruct
models. BC: PaLM 2 and CLIP across 10+ NLU/image tasks, consistent but modest gains over CC/DC.

Pipeline plug-in. Post-processing on saved letter log-probs; zero GPU cost.

### 8. Question-only correctness / uncertainty probes as a latent router

- **2509.10625 — No Answer Needed: Predicting LLM Answer Accuracy from Question-Only Linear Probes**
- **2406.15927 — Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs**

Mechanism. 2509.10625 trains linear probes on residual-stream activations at the end of the *question* (before
any answer token) and predicts whether the model will answer correctly; the direction generalizes across several
factual datasets (weaker on math). Semantic entropy probes (SEPs) predict semantic entropy (normally needing many
samples) from a single forward pass's hidden state.

Cost. 0 extra beyond the direct pass (probe on stored prompt-final hidden state).

Why it fits. A learned version of router #1: predict P(direct correct) and P(CoT-SC correct) from the question's
hidden state and pick the better mode per item, or decide whether to spend 12 samples at all. Also a natural
extension of the existing all-layer feature machinery.

Evidence strength. 2509.10625: open models in the ~7B–70B range (I believe Llama-3 family among others), factual
QA plus math; SEPs: Llama-2-7B/70B, Mistral-7B, Phi-3 on QA. Moderate; unknown at 1B.

Pipeline plug-in. Features = all-layer hidden states at last prompt token of the direct pass; labels = (direct
correct, CoT-SC correct) from existing runs; train a 3-way router (direct / CoT / either) with k-fold over items.

### 9. CoT-decoding: branch on top-k first tokens, select by answer margin

- **2402.10200 — Chain-of-Thought Reasoning Without Prompting**

Mechanism. Instead of temperature sampling, branch on the top-k candidates for the first decoding step, decode
each greedily, and pick the path whose final-answer tokens have the highest probability margin (top-1 minus
top-2); paths with CoT tend to have higher answer confidence. Aggregating margins across paths (weighted vote) is
better still.

Cost. k G (k=10 in the paper), comparable to current 12 samples.

Why it fits. Gives a principled answer-confidence (margin of letter probabilities at extraction) to select
trajectories, and greedy continuations reduce the degenerate rambling that temperature sampling causes in small
models. Can be applied with or without the CoT instruction, which matters for subsets where explicit CoT hurts.

Evidence strength. PaLM-2 sizes, Mistral-7B, Gemma-7B on GSM8K, MultiArith, year-parity, some commonsense;
gains even for smaller models in their scaling plots. Not shown on code MCQ.

Pipeline plug-in. Replace sampler with first-token branching; reuse forced letter readout (#4) to compute margins;
compare margin-weighted vote with CISC (#3) and LTO.

### 10. Process of elimination (two-stage MCQ)

- **2310.15575 — POE: Process of Elimination for Multiple Choice Reasoning**

Mechanism. Step 1: score all options and mask those below the average score ("[MASK]" them). Step 2: re-ask the
question with only the remaining options and pick among them.

Cost. 2F.

Why it fits. Cheap; removes distractors that 1B models are drawn to through surface overlap, and reduces the
effective number of options (where small models' letter binding is weakest). Composes with PriDe on the reduced set.

Evidence strength. FLAN-T5-XL (3B) on 8 reasoning MCQ tasks; strongest on logical reasoning, mixed elsewhere;
weaker on some commonsense tasks. Small-model evidence (3B) is a plus.

Pipeline plug-in. Two passes of the existing letter scorer with a masked-option template.

### 11. Retrieved in-context demonstrations (kNN few-shot)

- **2101.06804 — What Makes Good In-Context Examples for GPT-$3$?**

Mechanism. Retrieve the k nearest training examples to the test question in an embedding space and use them as
few-shot demonstrations; semantically similar demos beat random ones.

Cost. Longer prompt (k demos), still 1F; embedding the pool once.

Why it fits. 1B instruct models are often bottlenecked by output format and task framing more than knowledge;
demos from the same subset (with gold answers) fix formatting and may transfer knowledge on API/SQL items.
Requires a demonstration pool disjoint from test items (k-fold within CodeMMLU or an external pool, e.g. other code
MCQ datasets) to avoid leakage; report as a separate few-shot condition, not zero-shot.

Evidence strength. GPT-3 on table-to-text, QA, sentiment; widely replicated since. Not specific to small models.

Pipeline plug-in. Prompt builder + an embedding index (CPU-feasible).

### 12. Execution-simulation prompts for execution_prediction (and a tool-use upper bound)

- **2404.02575 — Language Models as Compilers: Simulating Pseudocode Execution Improves Algorithmic Reasoning in Language Models** (Think-and-Execute)
- **2401.09074 — Code Simulation Challenges for Large Language Models**
- **2312.04474 — Chain of Code: Reasoning with a Language Model-Augmented Code Emulator**

Mechanism. Think-and-Execute writes a task-level pseudocode then asks the model to simulate its execution step by
step with explicit variable states. 2401.09074 proposes "Chain of Simulation" (line-by-line state tracking) and
shows models fail on long/straight-line programs mostly by memorization shortcuts. Chain of Code executes code
with a real interpreter and lets the LM emulate only non-executable lines.

Cost. 1–12G with long outputs (state traces are verbose; hits the cap even more).

Why it fits / caveat. Only relevant to execution_prediction (and partially code_repair). For a 1B model, faithful
multi-step state tracking is unlikely (CRUXEval 2401.03065 / CodeMind 2402.09664 / REval 2403.16437 show even
7B code models are weak), so expect small or negative gains; the honest experiment is a short, structured trace
format ("line | variables") with a tight budget. Running the snippet in a sandboxed interpreter (Chain-of-Code
style) would be an *oracle upper bound*, not a fair benchmark score — report it separately if at all.

Evidence strength. Think-and-Execute: GPT-3.5, CodeLlama-7B/13B, on BBH algorithmic tasks (gains for both).
Chain of Simulation: GPT-4-class models. Weak for 1B.

Pipeline plug-in. New CoT template for execution_prediction only; feed into the same SC/LTO selection.

---

## Methods considered and deprioritized for this setting (and why)

- **ITI (2306.03341) / CAA steering (2312.06681) / ActAdd (2308.10248) / RepE (2310.01405)**: inference-time
  activation edits (weights unchanged). ITI raised TruthfulQA on LLaMA-7B/Alpaca strongly, but the direction is
  "truthfulness", and transfer to code knowledge is unclear; requires probing per head and tuning strength alpha,
  and often trades off fluency. Worth one experiment: derive a "correct vs incorrect" steering vector from probe
  weights (#2) at the best layer and add it during direct letter scoring. Lower expected value than using the
  probe as a selector.
- **CCS (2212.03827)**: unsupervised contrast-consistent probing over "answer is X" vs not; beat zero-shot on
  average with older encoders/decoders, but supervised probes dominate when labels exist (they do here via k-fold).
- **Universal Self-Consistency (2311.17311)**: the LLM itself selects the most consistent response among
  concatenated samples; needs long context and strong reading ability; a 1B model is a poor judge.
- **Self-Refine (2303.17651) / self-correction**: 2310.01798 shows intrinsic self-correction without external
  feedback does not help (often hurts) reasoning; 2404.17140 shows small models need strong (external) verifiers.
- **PRM-guided search (2502.06703, 2408.03314)**: 1B policy + strong PRM beats much larger models on MATH, but
  needs an external (bigger) reward model and step-level structure; not MCQ-aligned.
- **In-context vectors / task vectors / function vectors (2311.06668, 2310.15916, 2310.15213)**: could inject
  few-shot information without long prompts; research-grade, uncertain value over plain kNN demos (#11).
- **Early-stopping SC / Adaptive-Consistency / difficulty-adaptive SC (2401.10480, 2305.11860, 2408.13457,
  2408.17017)**: save samples but do not raise accuracy over full SC; use them once a selection rule is chosen.

---

## (b) Longer table of related papers

| arXiv ID | Title | One line |
|---|---|---|
| 2410.01999 | CodeMMLU: A Multi-Task Benchmark for Assessing Code Understanding & Reasoning Capabilities of CodeLLMs | Target benchmark. |
| 2509.26314 | Latent Thinking Optimization: Your Latent Reasoning Language Model Secretly Encodes Reward Signals in Its Latent Thoughts | Latent classifier for selecting trajectories (current method). |
| 2102.09690 | Calibrate Before Use: Improving Few-Shot Performance of Language Models | Content-free contextual calibration of label priors. |
| 2309.17249 | Batch Calibration: Rethinking Calibration for In-Context Learning and Prompt Engineering | Batch-mean prior removal; zero-cost post-hoc. |
| 2305.19148 | Mitigating Label Biases for In-context Learning | Domain-context calibration with random in-domain words. |
| 2205.10183 | Prototypical Calibration for Few-shot Learning of Language Models | GMM-based decision boundaries on label probs. |
| 2104.08315 | Surface Form Competition: Why the Highest Probability Answer Isn't Always Right | Domain-conditional PMI for cloze MCQ scoring. |
| 2210.12353 | Leveraging Large Language Models for Multiple Choice Question Answering | Letter (MCP) vs cloze scoring; symbol binding scales with size. |
| 2404.08382 | Look at the Text: Instruction-Tuned Language Models are More Robust Multiple Choice Selectors than You Think | Text answers more robust than first-token letter probs. |
| 2402.14499 | "My Answer is C": First-Token Probabilities Do Not Match Text Answers in Instruction-Tuned Language Models | First-token vs generated-answer mismatch. |
| 2402.12483 | Artifacts or Abduction: How Do LLMs Answer Multiple-Choice Questions Without the Question? | Choices-only baselines; useful artifact control. |
| 2406.03009 | Unveiling Selection Biases: Exploring Order and Token Sensitivity in Large Language Models | Order/token selection bias analysis and mitigations. |
| 2409.18857 | Mitigating Selection Bias with Node Pruning and Auxiliary Options | Auxiliary "I don't know" option (inference-only part) + node pruning (weight edit). |
| 2310.07712 | Found in the Middle: Permutation Self-Consistency Improves Listwise Ranking in Large Language Models | Aggregate over permutations; MCQ analogue of option rotation. |
| 2310.15575 | POE: Process of Elimination for Multiple Choice Reasoning | Mask low-scoring options and re-ask. |
| 2203.11171 | Self-Consistency Improves Chain of Thought Reasoning in Language Models | Majority vote over sampled CoTs (baseline). |
| 2311.17311 | Universal Self-Consistency for Large Language Model Generation | LLM-as-selector of most consistent sample. |
| 2502.06233 | Confidence Improves Self-Consistency in LLMs | Confidence-weighted voting (CISC). |
| 2508.15260 | Deep Think with Confidence | Token-confidence filtering/early stop of traces. |
| 2502.18581 | Scalable Best-of-N Selection for Large Language Models via Self-Certainty | KL-from-uniform confidence + Borda voting. |
| 2402.13212 | Soft Self-Consistency Improves Language Model Agents | Replace votes with continuous likelihood scores. |
| 2508.18395 | Latent Self-Consistency for Reliable Majority-Set Selection in Short- and Long-Answer Reasoning | Embedding-based consistency selection (light learned embeddings). |
| 2401.10480 | Escape Sky-high Cost: Early-stopping Self-Consistency for Multi-step Reasoning | Window-based early stop of SC sampling. |
| 2305.11860 | Let's Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs | Stop sampling once vote distribution is stable. |
| 2408.13457 | Make Every Penny Count: Difficulty-Adaptive Self-Consistency for Cost-Efficient Reasoning | Allocate samples by estimated difficulty. |
| 2408.17017 | Reasoning Aware Self-Consistency: Leveraging Reasoning Paths for Efficient LLM Sampling | Weight/stop using reasoning-path quality features. |
| 2402.10200 | Chain-of-Thought Reasoning Without Prompting | Top-k first-token branching + answer-margin selection. |
| 2306.03341 | Inference-Time Intervention: Eliciting Truthful Answers from a Language Model | Shift head activations along truthful directions. |
| 2212.03827 | Discovering Latent Knowledge in Language Models Without Supervision | CCS unsupervised truth probe. |
| 2304.13734 | The Internal State of an LLM Knows When It's Lying | Probe (SAPLMA) on hidden states for statement truth. |
| 2410.02707 | LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations | Exact-answer-token probes; probe-based answer selection. |
| 2504.05419 | Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification | Correctness probes on intermediate answers in CoT. |
| 2509.10625 | No Answer Needed: Predicting LLM Answer Accuracy from Question-Only Linear Probes | Pre-answer correctness probe; router signal. |
| 2406.15927 | Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs | Single-pass probe approximating semantic entropy. |
| 2302.09664 | Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation | Semantic entropy over clustered samples. |
| 2402.03744 | INSIDE: LLMs' Internal States Retain the Power of Hallucination Detection | EigenScore (already implemented). |
| 2410.13640 | Latent Space Chain-of-Embedding Enables Output-free LLM Self-Evaluation | Layer-trajectory geometry of hidden states as correctness signal. |
| 2403.01548 | In-Context Sharpness as Alerts: An Inner Representation Perspective for Hallucination Mitigation | Entropy-of-context-activation signal used in decoding. |
| 2412.09563 | Does Representation Matter? Exploring Intermediate Layers in Large Language Models | Middle layers often best for probing. |
| 2303.08112 | Eliciting Latent Predictions from Transformers with the Tuned Lens | Per-layer readout probes. |
| 2309.03883 | DoLa: Decoding by Contrasting Layers Improves Factuality in Large Language Models | Final-vs-premature-layer contrast. |
| 2411.02433 | SLED: Self Logits Evolution Decoding for Improving Factuality in Large Language Models | Early-layer logits refine final distribution. |
| 2210.15097 | Contrastive Decoding: Open-ended Text Generation as Optimization | Expert-minus-amateur decoding. |
| 2309.09117 | Contrastive Decoding Improves Reasoning in Large Language Models | CD gains on GSM8K/HellaSwag for LLaMA-65B (needs smaller amateur). |
| 2308.10248 | Steering Language Models With Activation Engineering | ActAdd steering vectors. |
| 2312.06681 | Steering Llama 2 via Contrastive Activation Addition | CAA from A/B MCQ contrast pairs. |
| 2310.01405 | Representation Engineering: A Top-Down Approach to AI Transparency | Reading/controlling concept directions. |
| 2311.06668 | In-context Vectors: Making In Context Learning More Effective and Controllable Through Latent Space Steering | ICL as a latent steering vector. |
| 2310.15916 | In-Context Learning Creates Task Vectors | Task vector from demos patched into zero-shot. |
| 2310.15213 | Function Vectors in Large Language Models | Head-derived function vectors. |
| 2504.07986 | SEAL: Steerable Reasoning Calibration of Large Language Models for Free | Steering vector suppressing reflection/transition thoughts in CoT. |
| 2207.05221 | Language Models (Mostly) Know What They Know | P(True)/P(IK) self-evaluation. |
| 2306.13063 | Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs | Verbalized vs sampling confidence. |
| 2409.12183 | To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning | CoT gains concentrated on symbolic items. |
| 2410.21333 | Mind Your Step (by Step): Chain-of-Thought can Reduce Performance on Tasks where Thinking Makes Humans Worse | Task types where CoT hurts. |
| 2404.10136 | Language Model Cascades: Token-level uncertainty and beyond | Token-uncertainty deferral rules. |
| 2310.03094 | Large Language Model Cascades with Mixture of Thoughts Representations for Cost-efficient Reasoning | Consistency-based escalation. |
| 2501.19393 | s1: Simple test-time scaling | Budget forcing. |
| 2412.18547 | Token-Budget-Aware LLM Reasoning | Budget in prompt. |
| 2401.05618 | The Benefits of a Concise Chain of Thought on Problem-Solving in Large Language Models | "Be concise" CoT. |
| 2412.21187 | Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs | Overthinking analysis. |
| 2504.15895 | Dynamic Early Exit in Reasoning Models | Stop CoT when trial answer confidence is high. |
| 2504.09858 | Reasoning Models Can Be Effective Without Thinking | Skipping thinking + parallel sampling. |
| 2201.11903 | Chain-of-Thought Prompting Elicits Reasoning in Large Language Models | CoT emerges with scale; hurts small models. |
| 2205.11916 | Large Language Models are Zero-Shot Reasoners | Zero-shot CoT + answer extraction (implemented). |
| 2305.04091 | Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models | Plan-then-solve zero-shot prompt. |
| 2404.02575 | Language Models as Compilers: Simulating Pseudocode Execution Improves Algorithmic Reasoning in Language Models | Pseudocode + simulated execution. |
| 2401.09074 | Code Simulation Challenges for Large Language Models | Chain-of-Simulation prompting; limits of code tracing. |
| 2312.04474 | Chain of Code: Reasoning with a Language Model-Augmented Code Emulator | Interpreter + LM emulation. |
| 2211.12588 | Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks | Write code, execute externally. |
| 2401.10065 | Code Prompting Elicits Conditional Reasoning Abilities in Text+Code LLMs | Rewrite text problems as code. |
| 2305.06599 | Structured Chain-of-Thought Prompting for Code Generation | Program-structure CoT (sequence/branch/loop). |
| 2304.05128 | Teaching Large Language Models to Self-Debug | Rubber-duck / execution-feedback debugging (codegen). |
| 2207.10397 | CodeT: Code Generation with Generated Tests | Select code by agreement with generated tests. |
| 2112.00114 | Show Your Work: Scratchpads for Intermediate Computation with Language Models | Execution scratchpads (trained). |
| 2404.14662 | NExT: Teaching Large Language Models to Reason about Code Execution | Execution-trace rationales (fine-tuning; for context). |
| 2401.03065 | CRUXEval: A Benchmark for Code Reasoning, Understanding and Execution | Output/input prediction benchmark; small models weak. |
| 2402.09664 | CodeMind: Evaluating Large Language Models for Code Reasoning | Execution-reasoning evaluation. |
| 2403.16437 | Reasoning Runtime Behavior of a Program with LLM: How Far Are We? | REval runtime-behavior reasoning. |
| 2210.01296 | Recitation-Augmented Language Models | Recite relevant knowledge before answering (cf. GKP). |
| 2101.06804 | What Makes Good In-Context Examples for GPT-$3$? | kNN-retrieved demonstrations. |
| 2303.17651 | Self-Refine: Iterative Refinement with Self-Feedback | Self-feedback loop. |
| 2310.01798 | Large Language Models Cannot Self-Correct Reasoning Yet | Intrinsic self-correction does not help. |
| 2404.17140 | Small Language Models Need Strong Verifiers to Self-Correct Reasoning | Small models need external verifiers. |
| 2502.06703 | Can 1B LLM Surpass 405B LLM? Rethinking Compute-Optimal Test-Time Scaling | 1B + PRM search on MATH. |
| 2408.03314 | Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters | Difficulty-adaptive test-time compute. |
| 2502.11569 | Towards Reasoning Ability of Small Language Models | Large-scale evaluation of SLM reasoning. |
| 2407.01082 | Turning Up the Heat: Min-p Sampling for Creative and Coherent LLM Outputs | Min-p sampling; may reduce degenerate samples in SC. |
| 2309.03882 | Large Language Models Are Not Robust Multiple Choice Selectors | PriDe (implemented). |
| 2308.11483 | Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions | Order sensitivity (implemented). |

---

## Suggested experiment order (cheapest first, all reuse stored outputs where possible)

1. Offline, zero GPU: batch calibration (#7), confidence-weighted voting variants (#3), oracle and confidence routing
   (#1), DoLa/logit-lens letter readout from stored hidden states (#6, if the answer-position hidden states are stored).
2. Small GPU: forced letter readout at the CoT cap (#4) and re-pool LTO features at answer tokens (#2);
   question-only router probe (#8).
3. New passes: cloze/PMI on code-option subsets (#5), POE (#10), kNN demos (#11).
4. New generation regimes: CoT-decoding (#9), concise/budgeted CoT (#4), execution-trace template (#12).

Always split by question (k-fold) for anything trained (probes, thresholds, temperature of CISC), and report
the per-subset table since the methods are expected to help different subsets.

---

## (c) Verified IDs

Verified via `https://export.arxiv.org/api/query?id_list=...` on 2026-12-14; returned titles matched those above.

2101.06804, 2102.09690, 2104.08315, 2112.00114, 2201.11903, 2203.11171, 2205.10183, 2205.11916, 2207.05221,
2207.10397, 2210.01296, 2210.12353, 2210.15097, 2211.12588, 2212.03827, 2302.09664, 2303.08112, 2303.17651,
2304.05128, 2304.13734, 2305.04091, 2305.06599, 2305.11860, 2305.19148, 2306.03341, 2306.13063, 2308.10248,
2308.11483, 2309.03882, 2309.03883, 2309.09117, 2309.17249, 2310.01405, 2310.01798, 2310.03094, 2310.07712,
2310.15213, 2310.15575, 2310.15916, 2311.06668, 2311.17311, 2312.04474, 2312.06681, 2401.03065, 2401.05618,
2401.09074, 2401.10065, 2401.10480, 2402.03744, 2402.09664, 2402.10200, 2402.12483, 2402.13212, 2402.14499,
2403.01548, 2403.16437, 2404.02575, 2404.08382, 2404.10136, 2404.14662, 2404.17140, 2406.03009, 2406.15927,
2407.01082, 2408.03314, 2408.13457, 2408.17017, 2409.12183, 2409.18857, 2410.01999, 2410.02707, 2410.13640,
2410.21333, 2411.02433, 2412.09563, 2412.18547, 2412.21187, 2501.19393, 2502.06233, 2502.06703, 2502.11569,
2502.18581, 2504.05419, 2504.07986, 2504.09858, 2504.15895, 2508.15260, 2508.18395, 2509.10625, 2509.26314
