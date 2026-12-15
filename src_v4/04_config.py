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

MODEL_KEY = "llama3.2-1b"                # v4.1 default: states its answer early and is faster than Qwen3 (needs HF_TOKEN)
DATASET   = "codemmlu"
# ---- STAGED RUNS: spend compute only on what looks meaningful ------------------------
#   "smoke"   3 questions/subset, every transform. ~15-30 min. Checks the code and table 1 only;
#             its numbers mean nothing. Saved under its own name so fixes start clean.
#   "pilot"   15 questions/subset (60 total), every transform. Screening: drops transforms that
#             clearly do nothing. Read the "PILOT SCREEN" block at the end of the results cell.
#   "confirm" 50 questions/subset, ONLY the transforms and subsets that passed the screen
#             (edit CONFIRM_TRANSFORMS / CONFIRM_SUBSETS in the RUN cell). Reuses the pilot's
#             60 questions (same seeded order), so only the new questions cost compute.
RUN_STAGE = "smoke"
OUT_NAME  = "probe_v4_smoke" if RUN_STAGE == "smoke" else "probe_v4"

# CodeMMLU subsets (HF: Fsoft-AIC/CodeMMLU, split "test"). Grouped as in the paper:
#   knowledge (mostly natural language): software_principles, dbms_sql, others,
#                                         programming_syntax, api_frameworks
#   real-world (mostly code):             code_completion, fill_in_the_middle,
#                                         code_repair, execution_prediction
ALL_SUBSETS = ["software_principles", "dbms_sql", "others", "programming_syntax", "api_frameworks",
               "code_completion", "fill_in_the_middle", "code_repair", "execution_prediction"]
# v4.1 adds code_completion: the CodeMMLU paper (2410.01999) reports its largest answer-position
# swing there, which is exactly what option rotation / PriDe target.
SUBSETS = ["dbms_sql", "others", "programming_syntax", "execution_prediction", "code_completion"]
N_PER_SUBSET = {"smoke": 3, "pilot": 15, "confirm": 50}[RUN_STAGE]

# v4 asks every question with the verbatim CodeMMLU zero-shot template (ends "Answer: ").
# The final answer is then always read with Kojima's stage-2 trigger
# " Therefore, among A through D, the answer is" -> argmax over the letter tokens,
# so every question gets exactly one letter (report 5). ANSWER_STYLE is kept for the
# config file only.
ANSWER_STYLE = "codemmlu_zeroshot"

TAG = f"{MODELS[MODEL_KEY]['short']}__{DATASET}" + (f"__{OUT_NAME}" if OUT_NAME else "")
PT_PATH  = os.path.join(DRIVE_DIR, TAG + ".pt")
CSV_PATH = os.path.join(DRIVE_DIR, TAG + ".csv")

COMPACT_CFG = {
    "max_new_tokens": 128,          # report 5: 128 for the plain template (RaR-1step / Echo set their own)
    "max_metric_tokens": 500,
    "hidden_pooling": "mean",
    "enable_thinking": False,
    "save_every": 5,
    "inference_temperature": 0.0,   # answer inference is deterministic (greedy argmax)
    "inference_greedy": True,
    "max_prompt_chars": 6000,
    "save_prompt_hidden": True,     # last prompt-token hidden state, all layers (question-only probe)
    "ecs_stride": 4,                # earliest-correct-step: parse every 4th token (speed)
}
assert COMPACT_CFG["inference_temperature"] == 0.0 and COMPACT_CFG["inference_greedy"]
print("Stage:", RUN_STAGE, "| output ->", PT_PATH)
print(f"{len(SUBSETS)} subsets x {N_PER_SUBSET} = {len(SUBSETS)*N_PER_SUBSET} questions; answer style = {ANSWER_STYLE}")
