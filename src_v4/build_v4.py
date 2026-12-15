import json, os
C = "/tmp/build/v4"
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(True)}
def md(src):   return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}
def f(n): return open(f"{C}/{n}").read()
cells = [
md("""
# Transformations × CodeMMLU, v4.1: paper-faithful transforms

This notebook runs the summer **Transformations** pipeline on a seeded sample of
[CodeMMLU](https://github.com/FSoft-AI4Code/CodeMMLU) (HF `Fsoft-AIC/CodeMMLU`). The goal (from Ravishka) is
to find **which code tasks fit the approach**, without adapting the model.

**What changed in v4.** Every transform was checked against its source paper (and the authors' code where
it exists) in five research reports (`codemmlu/reports/`). v4 implements those specs:

| Variant key | Paper | What it does |
|---|---|---|
| `ctrl_formatspread` | FormatSpread, Sclar et al. 2024 (2310.11324) | **Control.** Same content, different prompt format (casing, separators, option wrappers). Its spread is the noise floor. |
| `option_rotate` | PriDe, Zheng et al. ICLR 2024 (2309.03882); Pezeshkpour & Hruschka 2024 (2308.11483) | All n−1 cyclic orders of the options. Scored as Cyclic Permutation; PriDe debiasing and the sensitivity gap are computed after the run. |
| `re2` | Re2, Xu et al. EMNLP 2024 (2309.06275) | "Read the question again:" + the whole item. |
| `rar_2step` / `rar_1step` | Rephrase and Respond, Deng et al. 2023 (2311.04205) | The model rephrases and expands the question and keeps the original. Two-step and one-step versions. |
| `echo_zs` | EchoPrompt, Mekala et al. (2309.10687) | The model first repeats the question (4 cue wordings), then answers. |
| `gkp` | Generated Knowledge Prompting, Liu et al. ACL 2022 (2110.08387) | 20 sampled knowledge statements; the answer is the option with the highest probability under any statement, including no statement. |
| `llm_stepback` | Step-Back, Zheng et al. ICLR 2024 (2310.06117) | The model writes the underlying principles first, then answers. |
| `ablation_rephrase_only` | EchoPrompt's negative ablation | v3's paraphrase that **replaces** the question. Kept only to compare with RaR. |

**Final answer (report 5).** Every question uses the verbatim CodeMMLU zero-shot template. After the model's
output, Kojima et al.'s stage-2 trigger (" Therefore, among A through D, the answer is") is appended and the
answer is the most likely letter, scored as " A" or " (A" (v4.1: chat models write "(A)", so scoring only " A"
put almost no probability on any letter). So **every question gets exactly one letter**, and that letter is the
score (`pred`). `probs_first` is a direct-answer probe (assistant turn prefilled with "The answer is", no generation). CodeMMLU's own `parse_answer` is kept as a robustness check (`pred_codemmlu`), and
first-position letter probabilities (`probs_first`) feed PriDe and GKP.

**How to run: three stages, so compute goes only where results look meaningful.** Runtime → L4 GPU.
Set `MODEL_KEY` and `RUN_STAGE` in the CONFIG cell, then *Restart session* and Run all.
1. `RUN_STAGE = "smoke"` (3 questions per subset, about 15 to 30 min). Prints the exact prompts first. Check only
   table 1 (answer health: `letter_mass` well above 0.5) and that nothing was skipped. The accuracy numbers mean nothing yet.
   The end of the run prints **seconds per question for each transform**; use it to estimate the next stage.
2. `RUN_STAGE = "pilot"` (15 per subset, 60 questions). Read the **PILOT SCREEN** block at the end of the results cell.
   It marks each transform KEEP or drop. This is screening, not proof.
3. `RUN_STAGE = "confirm"` (50 per subset), only with the KEEP transforms and the subsets where they helped
   (`CONFIRM_TRANSFORMS`, `CONFIRM_SUBSETS` in the RUN cell). It reuses the pilot's 60 questions.

Why these sizes: at 15 questions per subset a sign test cannot reach p < 0.05 unless about 6 questions flip one
way and none the other, so the pilot pools the 4 subsets (60 questions) and only screens. 50 per subset (200 total)
can confirm an effect of roughly 10 to 15 points in one subset, and smaller effects when subsets are pooled.

**Deviations we could not avoid (documented):**
1. Models are 1 to 2B; the papers used 7B+ or GPT-3/4. Some methods (RaR, Step-Back, GKP) depend on the model writing useful text, so small-model failure is a finding about the method at this size.
2. All models are instruct models, so the CodeMMLU prompt is wrapped in their chat template, and no extra "respond with one letter" line is added.
3. The final answer always uses the stage-2 trigger, also for methods whose papers parse the generated text. The paper-style parse is reported next to it (table 7).
4. Rotation uses cyclic orders (each option sits in each slot once) instead of P&H's 10 random orders. Questions whose options refer to other letters ("Both A and B") are not rotated.
5. PriDe's prior is estimated from α = 5% of a subset, which is a handful of questions at our n; α = 20% and pooled rows are shown too.
6. FormatSpread holds the label set A–D and the "Answer:" cue fixed, so the control does not change how the answer is read.
7. Re2 is inserted into the CodeMMLU frame instead of the paper's "Q:/A:" frame, so the only difference from the original prompt is the re-read.
8. GKP: the same small model generates its own knowledge (the paper used GPT-3); the 5 demonstrations per subset are **our drafts**; options are scored by first-position letter probability instead of summed answer log-likelihood; statements 4 to 20 are scored without generating (no trajectory saved).
9. Step-Back: the 5 exemplars are **our drafts**, adapted to software questions.

**Please review by hand before trusting GKP and Step-Back results:** `GKP_DEMOS` and `STEPBACK_EXEMPLARS` in the rewrites cell.
"""),
code('!pip install -q "transformers>=4.51.0" accelerate bitsandbytes datasets nltk pandas tqdm scikit-learn scipy'),
code('''import nltk
for res in ["wordnet", "omw-1.4", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"]:
    try: nltk.download(res, quiet=True)
    except Exception as e: print("skip", res, e)
print("NLTK data ready (only the legacy synonym transform uses it).")'''),
code(f("03_setup.py")),
md("## Config\nEdit model, subsets and sample size here. Llama models need a Hugging Face token (add `HF_TOKEN` in Colab secrets, or `from huggingface_hub import login; login()`)."),
code(f("04_config.py")),
code(f("05_metrics.py")),
md("## Code-safe masking (used by the legacy rewrite and noise transforms)"),
code(f("06_codesafe_transforms.py")),
md("## CodeMMLU data, verbatim templates, and final-answer extraction (report 5)"),
code(f("07_data.py")),
code(f("08_model.py")),
md("## Transforms (reports 1 to 4)"),
code(f("09_rewrites.py")),
code(f("10_extract.py")),
code(f("11_runner.py")),
md("## Run"),
code(f("12_run.py")),
md("## Results: which tasks fit?\nRead table 1 first. If `letter_mass` is low or the stage-2 letter disagrees a lot with CodeMMLU's parser, look at a few `orig_generated` rows in the CSV before trusting the rest."),
code(f("13_fit_table.py")),
md("## Latent analysis (summer metrics, question-state probe, EigenScore)"),
code(f("14_latent.py")),
code(f("15_save.py")),
md("""
## Reading the results
* **Table 5 (FormatSpread spread)** is the noise floor. A transform's gain must beat it, so `vs_ctrl` > 0.
* **A subset "fits"** when a transform is applied to most of its questions (`applied` ≥ 0.5), `vs_ctrl` > 0,
  wrong→right flips outnumber right→wrong, and the sign test p < 0.05 ("FITS"); without the p-value it is a "hint".
* **Tables 3 and 4 (rotation, PriDe)** say how much of a subset's errors come from answer-position bias.
  If PriDe or Cyclic Permutation beat `first_tok_acc`, the model has a slot bias that can be removed without changing the question.
* `leak_rate` > 0 means a generated text (rephrase, principles, knowledge) quoted an option or a letter; check those rows.
* In the smoke and pilot stages, p-values are hints. Only the confirm stage gives numbers worth reporting.

## Backing this notebook up to GitHub
* **Notebook:** File → *Save a copy in GitHub* → your repo, a path such as `notebooks/codemmlu_transformations_v4.ipynb`.
* **Results:** the small CSVs (`*.fit_table.csv`, `*.pride.csv`, `*.formatspread.csv`, `*.health.csv`) can go in `results/`.
  Keep the `.pt` files on Drive; they are too large for GitHub.
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = "/mnt/project-files/codemmlu/Transformations_CodeMMLU_v4.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print(out, len(cells))
