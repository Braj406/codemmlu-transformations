# ============================================================================
# CONFIG — the only cell you normally need to edit.
# ============================================================================
try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_DIR = "/content/drive/MyDrive/LTO"
except ImportError:                      # running outside Colab
    DRIVE_DIR = "./LTO_out"
os.makedirs(DRIVE_DIR, exist_ok=True)

MODEL_KEY = "qwen3-1.7b"                 # same model as the summer Qwen run
DATASET   = "codemmlu"
OUT_NAME  = "probe_v3"                 # v3: option rotation, letter probabilities, question hidden state

# CodeMMLU subsets (HF: Fsoft-AIC/CodeMMLU, split "test"). Grouped as in the paper:
#   knowledge (mostly natural language): software_principles, dbms_sql, others,
#                                         programming_syntax, api_frameworks
#   real-world (mostly code):             code_completion, fill_in_the_middle,
#                                         code_repair, execution_prediction
ALL_SUBSETS = ["software_principles", "dbms_sql", "others", "programming_syntax", "api_frameworks",
               "code_completion", "fill_in_the_middle", "code_repair", "execution_prediction"]
# v3 focus: the candidates from the n=20 probes (Qwen3-1.7B + Llama-3.2-1B), at n=100.
SUBSETS = ["dbms_sql", "others", "programming_syntax", "execution_prediction"]
N_PER_SUBSET = 100

# How the model is asked to answer.
#   "letter"       -> "Respond with the single letter" (identical to the summer CQA setup)
#   "brief_reason" -> up to ~3 sentences, then "Answer: X". Gives longer trajectories,
#                     so the per-layer metrics (entropy, rank, ID) are not degenerate.
ANSWER_STYLE = "letter"

TAG = f"{MODELS[MODEL_KEY]['short']}__{DATASET}" + (f"__{OUT_NAME}" if OUT_NAME else "")
PT_PATH  = os.path.join(DRIVE_DIR, TAG + ".pt")
CSV_PATH = os.path.join(DRIVE_DIR, TAG + ".csv")

COMPACT_CFG = {
    "max_new_tokens": 32 if ANSWER_STYLE == "letter" else 256,   # letter-probability probe covers truncated answers
    "max_metric_tokens": 500,
    "hidden_pooling": "mean",
    "enable_thinking": False,
    "save_every": 5,
    "inference_temperature": 0.0,   # answer inference is deterministic (greedy argmax)
    "inference_greedy": True,
    "max_prompt_chars": 6000,
    "save_prompt_hidden": True,     # last prompt-token hidden state, all layers (question-only probe)       # very long code questions are truncated (rare)
}
assert COMPACT_CFG["inference_temperature"] == 0.0 and COMPACT_CFG["inference_greedy"]
print("Output ->", PT_PATH)
print(f"{len(SUBSETS)} subsets x {N_PER_SUBSET} = {len(SUBSETS)*N_PER_SUBSET} questions; answer style = {ANSWER_STYLE}")
