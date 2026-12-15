# ============================================================================
# Cell 12 — RUN (v4). Every transform below follows its paper as written up in
# reports 01-05 (codemmlu/reports/). Deviations are listed in the notebook header.
#   ctrl_formatspread  FormatSpread (Sclar et al. 2024): meaning-preserving prompt-format
#                      changes. CONTROL: any "gain" smaller than this one is noise.
#   option_rotate      PriDe / Pezeshkpour & Hruschka: all n-1 cyclic orders of the options.
#   re2                Re2 (Xu et al. 2024): "Read the question again:" + the whole item.
#   rar_2step          RaR two-step (Deng et al. 2023): the model rephrases, then answers
#                      with original + rephrased question.
#   rar_1step          RaR one-step: "Rephrase and expand the question, and respond."
#   echo_zs            EchoPrompt zero-shot (Mekala et al. 2024): the model first repeats the
#                      question (4 cue wordings), then answers.
#   gkp                Generated Knowledge Prompting (Liu et al. 2022): M=20 sampled statements,
#                      answer = option with the highest probability under any statement.
#   llm_stepback       Step-Back (Zheng et al. 2024): model writes the principles first.
#   ablation_rephrase_only  v3's paraphrase that REPLACES the question (EchoPrompt's
#                      negative ablation). Kept only to compare with RaR.
# Cost: roughly 30-40 model calls per question. The run prints seconds per question for each
# transform at the end, so the next stage can be planned from real numbers.
# Fully resumable: re-run this cell after a disconnect. RUN_STAGE is set in the CONFIG cell.
# ============================================================================
set_seed(SEED)
TRANSFORMS = [
    {"type": "format_jitter",  "k": 3},                                 # control (FormatSpread) -- always keep
    {"type": "option_rotate",  "k": "all"},                             # n-1 cyclic orders
    {"type": "re2"},
    {"type": "rar_2step",      "rephrase_tokens": 384},
    {"type": "rar_1step",      "max_new_tokens": 384},
    {"type": "echo_zs",        "k": 4, "max_new_tokens": 300},
    {"type": "llm_knowledge",  "M": 20, "full_k": 3, "top_p": 0.5, "temperature": 1.0, "max_tokens": 60},
    {"type": "llm_stepback",   "attempts": 2},
    {"type": "llm_paraphrase", "k": 1, "attempts": 3},                  # ablation only
]
RUN_SUBSETS = SUBSETS
if RUN_STAGE == "confirm":
    # Fill these from the pilot's "PILOT SCREEN" block. The control always stays in.
    CONFIRM_TRANSFORMS = ["format_jitter", "option_rotate"]              # by "type"
    CONFIRM_SUBSETS    = SUBSETS
    TRANSFORMS = [t for t in TRANSFORMS if t["type"] in set(CONFIRM_TRANSFORMS) | {"format_jitter"}]
    RUN_SUBSETS = CONFIRM_SUBSETS

# ---- PREVIEW: print the exact prompts for one question before spending GPU time ----------
# Shows what the model will see for every transform that needs no generation, plus the
# stage-1 prompts (RaR rephrase, Step-Back, GKP) that the model will complete.
PREVIEW = RUN_STAGE == "smoke"
if PREVIEW:
    _ex = load_examples(RUN_SUBSETS[:1], 1)[0][0]
    print("=" * 100, "\nORIGINAL\n", codemmlu_user(_ex))
    for _tf in TRANSFORMS:
        if _tf["type"] in NEEDS_LLM: continue
        _u, _m = build_transformed_user(_ex, _tf, None, sample=0, cache={})
        print("=" * 100, f"\n{variant_key(_tf)} (sample 0)  guard={_m.get('guard')}  prefill={_m.get('prefill')!r}\n", _u)
    print("=" * 100, "\nRaR stage-1 prompt\n", RAR_REPHRASE.replace("{q}", _ex["question"]))
    print("=" * 100, "\nGKP stage-1 prompt (tail)\n", (_GKP_HEAD + "...demos...\n" + f"Input: {_ex['question']}\nKnowledge:"))
    print("=" * 100)

recs, path = run_multi(model_key=MODEL_KEY, subsets=RUN_SUBSETS, transforms=TRANSFORMS,
                       n_per_subset=N_PER_SUBSET, out_name=OUT_NAME, resume=True)
