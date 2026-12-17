# LTO capture comparison - figures

Model Qwen/Qwen2.5-Coder-1.5B-Instruct, prompt variant e, 1500 questions x k=4 sampled answers (6000 samples; 743 questions have both right and wrong samples). Verdict: **WEAK** (within-q AUC 0.6009 >= 0.55 but selection - MV CI [-0.0060, +0.0303] does not exclude 0 from below).
Error bars are 95% bootstrap CIs. Within-question AUC is computed over the mixed questions only.

- `fig1_positions.png` - How well the classifier ranks a right sample above a wrong one for the same question, by where in the sequence the hidden state is read. The primary pipeline scores 0.601 [0.572, 0.629], over the 0.55 bar; the best single position is "Just before answer letter" (0.597 [0.568, 0.625]), while the original average-over-reasoning latent is 0.526 [0.498, 0.552] and the shuffled-label control is 0.476 [0.449, 0.501].
- `fig2_selection.png` - Share of questions answered right when one of the 4 samples is picked. Classifier pick 56.0 [53.3, 58.5]% vs majority vote 54.7 [52.3, 57.1]%; the oracle (78.0%) shows the headroom.
- `fig3_vs_majority.png` - Classifier pick minus majority vote, in percentage points. The primary gain is +1.3 [-0.6, +3.0]: every interval includes zero or lies below it, which is why the verdict is WEAK rather than GO.
- `fig4_subsets.png` - Within-question AUC per CodeMMLU subset (n = mixed questions). Strongest subset for the primary pipeline: Fill in the middle (0.840 [0.775, 0.898]); small subsets have very wide intervals. Per-subset results are exploratory (9 subsets, not pre-registered, no multiplicity correction); do not read them as findings.

Notes: positions are exploratory (5 positions x 3 scorers, no multiplicity correction). "Earlier scale test" in fig1 is the earlier full-mean-only run (verdict NO_GO).

Data sources (read-only):
- `/home/diversity_project/codemmlu/results/lto_q/capture_test/report.json`
- `/home/diversity_project/codemmlu/results/lto_q/capture_test/control_shuffle0/report.json`
- `/home/diversity_project/codemmlu/results/lto_q/scale_test/report.json`

Regenerate: `python lto_q/lq_capture_figs.py` (from /home/diversity_project/codemmlu).
