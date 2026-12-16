"""boost/methods/m5_lora_noexec.py -- M5 held-out subset: trained without execution_prediction; evaluate on execution_prediction TEST items only.
Thin wrapper over m5_lora.py; reads results/boost/<model>/lora_noexec_s0/, writes preds/m5_lora_noexec.npz."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5_lora import fit, predict, GRID, main  # noqa: E402,F401

if __name__ == "__main__":
    main(method="m5_lora_noexec", tag_default="lora_noexec_s0", extra_meta={"variant": "noexec", "description": "held-out subset: trained without execution_prediction; evaluate on execution_prediction TEST items only", "eval_subset": "execution_prediction"})
