"""boost/methods/m5_lora_noaug.py -- M5 control (a): readout loss, no option augmentation.
Thin wrapper over m5_lora.py; reads results/boost/<model>/lora_noaug_s0/, writes preds/m5_lora_noaug.npz."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m5_lora import fit, predict, GRID, main  # noqa: E402,F401

if __name__ == "__main__":
    main(method="m5_lora_noaug", tag_default="lora_noaug_s0", extra_meta={"variant": "noaug", "description": "control (a): readout loss, no option augmentation"})
