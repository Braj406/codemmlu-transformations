# CodeMMLU transformations

Prompt-transformation experiments on CodeMMLU (option rotation, rephrasing family, generated knowledge, RE2 / step-back, final-answer protocol). The current notebook is **`Transformations_CodeMMLU_v4.ipynb`**.

| Path | What it is |
|---|---|
| `Transformations_CodeMMLU_v4.ipynb` | Current notebook (v4.1). Run this one. |
| `Transformations_CodeMMLU.ipynb` | Earlier version, kept for reference. |
| `src_v4/` | The v4 notebook's cells as `.py` files; `build_v4.py` rebuilds the notebook from them. |
| `src/` | Same for the earlier notebook. |
| `reports/` | Design notes and the v4 code audit. |
| `research_threads_brief.md` | Short brief of the research threads. |
| `results/` | Put run outputs here (CSV / config JSON). `.pt` files are git-ignored because of size. |

## Running v4 on a Linux machine with a Quadro P6000

The P6000 is a **Pascal** GPU (compute capability 6.1, 24 GB). Two things matter:

- **Use fp16, not bf16.** Pascal has no native bf16. Recent PyTorch can report `is_bf16_supported() == True` on it anyway (emulated, very slow), so force fp16.
- **No flash-attention.** FlashAttention needs Ampere or newer. The notebook already uses `attn_implementation="sdpa"`, which works on Pascal. Do not install `flash-attn`.

### 1. Environment (conda)

```bash
conda create -n codemmlu python=3.11 -y
conda activate codemmlu
# CUDA 12.1 wheel: runs on the CUDA 12.2 driver and still includes Pascal kernels.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python -m ipykernel install --user --name codemmlu
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
# expect: 2.5.1+cu121 True Quadro P6000 (6, 1)
```

(Avoid the newest `cu128` PyTorch wheels: they dropped Pascal support and need a newer driver.)

Optional, keep model downloads off a small home quota:

```bash
export HF_HOME=/path/with/space/hf_cache
```

### 2. Hugging Face token (only for Llama models)

The default model is `llama3.2-1b`, which is gated. Accept the license on its Hugging Face page, then on the machine:

```bash
huggingface-cli login        # paste a read token; it is stored in ~/.cache/huggingface, not in this repo
```

Qwen / SmolLM models need no token.

### 3. Small edits in the notebook

1. **Skip the pip cell** (the first code cell, `!pip install ...`); the environment above already has everything.
2. **Force fp16.** In the setup cell, replace the `DTYPE = ...` line with:

   ```python
   DTYPE = torch.float16      # P6000 / Pascal: no native bf16
   ```

3. (Optional) In the CONFIG cell, outside Colab the outputs go to `./LTO_out`. To write them to the repo's results folder, set `DRIVE_DIR = "results"` in the `except ImportError:` branch.

Choose `MODEL_KEY` and `RUN_STAGE` (`smoke` → `pilot` → `confirm`) in the CONFIG cell as usual.

If you see NaNs or `inf` with fp16 (rare at these sizes), set `DTYPE = torch.float32` for models of 1.7B or smaller; they fit easily in 24 GB.

### 4. Run it

Interactively, through an SSH tunnel:

```bash
jupyter lab --no-browser --port 8888
# on your laptop: ssh -N -L 8888:localhost:8888 <user>@<utd-host>, then open http://localhost:8888
```

Or headless inside `tmux` so it survives a dropped connection:

```bash
tmux new -s codemmlu
conda activate codemmlu
jupyter nbconvert --to notebook --execute Transformations_CodeMMLU_v4.ipynb \
  --output executed_v4.ipynb --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=codemmlu
# detach with Ctrl-b d; reattach with: tmux attach -t codemmlu
```

The runner saves every few questions and resumes from the last `.pt` file if it is restarted.

### 5. Back up results

```bash
git add results/*.csv results/*.json
git commit -m "Results: <model> <stage>"
git push
```

---

## AI usage notice

Parts of the code, analysis scripts and documentation in this repository were written with the help of AI coding assistants (Anthropic's Claude, through Claude Code). The authors directed the research and are responsible for all content, experimental decisions and reported results. All results come from the scripts and logged runs in this repository.
