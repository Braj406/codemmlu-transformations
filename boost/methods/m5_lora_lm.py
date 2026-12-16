"""boost/methods/m5_lora_lm.py -- M5 control (b): token-CE LM loss on ' (X).' with augmentation.
Thin wrapper over m5_lora.py; reads results/boost/<model>/lora_lm_s0/, writes preds/m5_lora_lm.npz."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5_lora import fit, predict, GRID, main  # noqa: E402,F401

if __name__ == "__main__":
    main(method="m5_lora_lm", tag_default="lora_lm_s0", extra_meta={"variant": "lm", "description": "control (b): token-CE LM loss on ' (X).' with augmentation"})
