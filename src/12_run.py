# ============================================================================
# Cell 12 — RUN. Transform set mirrors the summer runs, plus the jitter control
# and prose-only typo noise. Rough cost on an L4 with ANSWER_STYLE="letter":
# v3 default (4 subsets x 100, 14 answers per question): roughly 2-3 h on an L4
# for Llama-3.2-1B. Fully resumable: re-run this cell after a disconnect.
# Quick smoke test first: set N_PER_SUBSET = 2 in the CONFIG cell.
# v3 drops char-swap and clarify (no signal at n=20) and adds option rotation.
# ============================================================================
set_seed(SEED)
TRANSFORMS = [
    {"type": "format_jitter",   "k": 3},                               # control (meaning-null)
    {"type": "option_rotate",   "k": 3},                               # all 3 non-identity rotations of 4 options
    {"type": "llm_paraphrase",  "k": 3, "attempts": 3},
    {"type": "llm_knowledge",   "k": 3, "attempts": 3, "n_exemplars": 4},
    {"type": "llm_simplify",    "k": 1, "attempts": 2},
    # {"type": "char", "mode": "swap", "p": 0.3, "k": 3},              # v2 transforms, off by default
    # {"type": "llm_clarify",     "k": 1, "attempts": 2},
]
recs, path = run_multi(model_key=MODEL_KEY, subsets=SUBSETS, transforms=TRANSFORMS,
                       n_per_subset=N_PER_SUBSET, out_name=OUT_NAME, resume=True)
