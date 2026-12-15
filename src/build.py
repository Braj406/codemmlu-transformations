import json, glob, os
C = "/tmp/build/cells"
def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(True)}
def md(src):   return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(True)}
def f(n): return open(f"{C}/{n}").read()
cells = [
md("""
# Transformations × CodeMMLU — which code tasks fit the approach?

This notebook runs the summer **Transformations** pipeline (the Qwen / Llama notebooks) on a small,
seeded sample of [CodeMMLU](https://github.com/FSoft-AI4Code/CodeMMLU) (HF: `Fsoft-AIC/CodeMMLU`),
a multiple-choice benchmark on code. The goal (from Ravishka) is to find **which task types fit the
approach**, not to adapt the model.

**What is the same as summer:** greedy (temperature 0) answer inference, the same transform families
(`llm_paraphrase`, `llm_knowledge`, `llm_simplify`, `llm_clarify`, char noise, `format_jitter` control),
the same per-layer latent metrics (entropy, effective rank, anisotropy, intrinsic dimension),
mean@k / vote@k / pass@k, flip tracking, resumable `.pt` + `.csv` on Drive.

**What is new for CodeMMLU:**
1. **Code-safe masking.** Code (code lines, fenced blocks, tokens like `df.groupby('a')`, `my_col`, `x[0]`)
   is replaced by `[[C0]]`, `[[C1]]` … before any rewrite or noise, and restored after. A rewrite that loses,
   duplicates or invents a placeholder is rejected. Questions that are all code get `guard = "no_prose"`.
2. **Per-subset report** (Cell 13): for each of the 9 subsets × transform, how often the transform could be
   applied, base → vote@k, gain over the jitter control, flips, and a sign test.
3. **Answer extraction (v2):** up to 64 tokens per answer, case-sensitive letter parsing, and a
   forced-choice fallback (letter logits after "Final answer:") when no letter is stated. Cell 13 prints
   how often the fallback was needed. (v1 left 59% of answers unparsed, which deflated accuracy.)
4. **v3 — option rotation:** `option_rotate` shows the same question with the answer options cyclically
   rotated (k=3 covers every order for 4 options); answers are mapped back to the original letters before
   scoring. Cell 13 adds a letter-position-bias table and rotation fragility (does the answer change with order).
5. **v3 — confidence:** every answer stores letter probabilities, so the fit table also reports
   confidence-weighted voting (`wvote@k`) and most-confident-variant (`maxconf@k`).
6. **v3 — question-state probe and EigenScore:** the last prompt-token hidden state (before answering) is
   saved for every answer; Cell 14 probes it for correctness and rotation fragility, and computes
   INSIDE-style EigenScore across each question's variants.
7. **Per-subset latent check** (Cell 14): AUC of the summer metrics for right vs wrong answers, plus a
   grouped-CV logistic regression on the full layers × metrics matrix.

**How to run:** Runtime → Change runtime type → **L4 GPU** (or A100). Run all. For a 2-minute smoke test,
set `N_PER_SUBSET = 2` in the CONFIG cell first. The v3 default (4 subsets × 100 questions) takes roughly
2–3 hours on an L4 and resumes from Drive if Colab disconnects. `ALL_SUBSETS` lists all 9 subsets.
"""),
code('!pip install -q "transformers>=4.51.0" accelerate bitsandbytes datasets nltk pandas tqdm scikit-learn scipy'),
code('''import nltk
for res in ["wordnet", "omw-1.4", "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng", "punkt", "punkt_tab"]:
    try: nltk.download(res, quiet=True)
    except Exception as e: print("skip", res, e)
print("NLTK data ready.")'''),
code(f("03_setup.py")),
md("## Config\nEdit model, subsets, sample size and answer style here. Llama models need a Hugging Face token (`from huggingface_hub import login; login()`); Qwen and CodeMMLU do not."),
code(f("04_config.py")),
code(f("05_metrics.py")),
md("## Code-safe transforms (new)"),
code(f("06_codesafe_transforms.py")),
md("## CodeMMLU data, prompt, parsing (new)"),
code(f("07_data.py")),
code(f("08_model.py")),
code(f("09_rewrites.py")),
code(f("10_extract.py")),
code(f("11_runner.py")),
md("## Run"),
code(f("12_run.py")),
md("## Results: which tasks fit?"),
code(f("13_fit_table.py")),
code(f("14_latent.py")),
code(f("15_save.py")),
md("""
## Reading the results
* **A subset "fits"** when a real transform is applied to most of its questions (`applied` ≥ 0.5),
  beats the `format_jitter` control on vote@k (`vs_ctrl` > 0), and has more wrong→right than right→wrong flips.
* **`no_prose` dominating a subset** (expected for `code_completion`, `fill_in_the_middle`, much of
  `code_repair` / `execution_prediction`) means the question-rewriting idea doesn't transfer there as is;
  only `llm_knowledge` (append a fact) and the control can run. That is a finding, not a bug.
* With 20 questions per subset, treat p-values as hints. Raise `N_PER_SUBSET` for the subsets that look promising.
* If most answers are 1–2 tokens, the latent metrics are near-constant; switch `ANSWER_STYLE` to `"brief_reason"`
  (and `OUT_NAME` to a new name) for the latent analysis.

## Backing this notebook up to GitHub
* **Notebook:** File → *Save a copy in GitHub* → pick your repo (e.g. `Latent-Thinking-Optimization-LTO`),
  a path such as `notebooks/codemmlu_transformations.ipynb`, and a commit message. Tick *Include a link to Colab*.
* **Results:** the small CSVs (`*.fit_table.csv`, `*.latent_table.csv`, `*.csv`) can go in a `results/` folder.
  Keep the `.pt` trajectory files on Drive; they are too large for GitHub.
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = "/mnt/project-files/codemmlu/Transformations_CodeMMLU.ipynb"
json.dump(nb, open(out, "w"), indent=1)
print(out, len(cells))
