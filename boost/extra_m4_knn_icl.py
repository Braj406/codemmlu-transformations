"""M4 helper: run extract.py's knn / knnrand / kshot / direct views on CPU, for DEV ONLY.

The GPU-side piece of M4 is already provided by extract.py (views knn / knnrand); the full runs are GPU-engineer
jobs (protocol P5):
    python boost/knn_build.py --part test                                   # CPU, ~1 min
    python boost/extract.py --model $m --view knn     --part test
    python boost/extract.py --model $m --view knnrand --part testsub
This wrapper exists so the ICL engineer can evaluate M4 on TRAIN_X fold 0 WITHOUT touching the GPU (GPU rule):
it monkeypatches extract.load_model to stay on CPU and turns the torch.cuda bookkeeping calls into no-ops.
It refuses any non-limited part, so it can never score TEST.

    CUDA_VISIBLE_DEVICES="" python boost/extra_m4_knn_icl.py --model qwen05 --view knn \
        --part trainx --n_per_subset 40 --out results/boost/dev --tag train --demos results/boost/dev/knn_demos_dev.json
"""
import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "boost"))
import torch  # noqa: E402

assert not torch.cuda.is_available()
assert "--n_per_subset" in sys.argv or "--limit" in sys.argv, "CPU dev runner: limited TRAIN_X fold-0 parts only"
torch.set_num_threads(int(os.environ.get("M4_THREADS", "32")))
for f in ("reset_peak_memory_stats", "empty_cache"):
    setattr(torch.cuda, f, lambda *a, **k: None)
torch.cuda.max_memory_allocated = lambda *a, **k: 0
torch.cuda.get_device_name = lambda *a, **k: "cpu"

import extract as E  # noqa: E402

_orig_load = E.load_model


def load_model_cpu(name, adapter=None):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    spec = E.MODELS[name]
    tok = AutoTokenizer.from_pretrained(spec["id"], revision=spec["rev"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(spec["id"], revision=spec["rev"], torch_dtype=torch.float32,
                                                 attn_implementation="sdpa")
    assert adapter is None
    return tok, model.eval()


E.load_model = load_model_cpu

if __name__ == "__main__":
    E.main()
