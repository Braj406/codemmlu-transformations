# Research thread brief — CodeMMLU transformation fidelity

Each thread writes a report (no code edits; the notebook rebuild happens in the "Run summer approach on CodeMMLU samples" thread) covering:
(a) the paper's exact procedure: prompt templates verbatim, number of samples/variants, decoding, which model rewrites vs answers, aggregation/selection rule, final-answer extraction;
(b) where our code implements it;
(c) every deviation;
(d) a concrete fix spec, or why exact replication is impossible at 1–2B (documented deviation).

Code: /mnt/project-files/codemmlu/src/ (cells 03–15). Notebook v3: /mnt/project-files/codemmlu/Transformations_CodeMMLU.ipynb

1. Option rotation / debiasing — ours: option_rotate (rotate_options + build_transformed_user branch in 09_rewrites.py; map-back in 11_runner.py; rotation voting in 13_fit_table.py). Papers: Zheng et al. 2309.03882 (PriDe), Pezeshkpour & Hruschka 2308.11483. Include PriDe debiasing as a candidate.
2. Rephrasing family — ours: llm_paraphrase, llm_clarify, llm_simplify (_PARAPHRASE_TMPL, _STYLE_DIRECTIVES, _FIXED_STYLE, llm_rewrite in 09_rewrites.py). Papers: Rephrase-and-Respond 2311.04205 (one- and two-step), EchoPrompt 2309.10687; judge whether simplify/clarify have a real source (closest: System 2 Attention 2311.11829).
3. Generated knowledge — ours: llm_knowledge (_KNOW_TMPL + append path in llm_rewrite, 09_rewrites.py; maxconf@k in 13_fit_table.py). Paper: Liu et al. 2110.08387 (number of statements, prompt format, selection rule, generator size).
4. New transforms — Re-Reading (Re2) 2309.06275 and Step-Back 2310.06117. No code yet: write an exact implementation spec for our pipeline (codemmlu_user in 07_data.py, build_transformed_user dispatch in 09_rewrites.py).
5. Final-answer protocol + controls — ours: parse_choice, letter_probs, predict (07_data.py), codemmlu_user prompt, extract_compact (10_extract.py); controls format_jitter (09_rewrites.py), char swap (06_codesafe_transforms.py). Refs: Kojima et al. 2205.11916 two-stage answer extraction, MMLU / lm-eval-harness letter scoring, CodeMMLU's own prompts/eval (github.com/FSoft-AI4Code/CodeMMLU: src/codemmlu/prompts, task_utils.py), FormatSpread 2310.11324, PromptBench 2306.04528. Goal: the model always yields a final answer, extracted identically across variants.
