"""Per-model / per-prereg paths of the LTO DEV tests (no side effects: safe to import from GPU and CPU scripts).

  P1 (results/lto_q/LTO_PREREG_P1.json): qwen15 only - the paths are exactly the P1 paths (unchanged).
  P2 (results/lto_q/LTO_PREREG_P2.json): qwen05 and qwen3 - the identical recipe, per-model directories:
       TRAIN gen    results/lto_q/gen/<m>/pool_e_m768_k4
       TRAIN capt   results/lto_q/capture_test/<m>_pool_e
       DEV gen      results/lto_q/gen/<m>/dev_e_m768_k4
       DEV capt     results/lto_q/dev_test_<m>/capture_<m>_dev_e
       DEV report   results/lto_q/dev_test_<m>/report.{json,md}
       classifiers  results/lto_q/classifiers/<m>_e_<pos>_lrm_lrmtrain1500_v1 (+ _SHUFFLED_ctrl_v1)
       freeze file  results/lto_q/classifiers/FROZEN_DEV_P2_<m>.json
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(REPO, "results", "lto_q")
PREREG = {"P1": os.path.join(RES, "LTO_PREREG_P1.json"), "P2": os.path.join(RES, "LTO_PREREG_P2.json")}
PREREG_MODELS = {"P1": ("qwen15",), "P2": ("qwen05", "qwen3")}
# size tag that must appear in the generation meta "model" (HF id) -> e.g. Qwen/Qwen2.5-Coder-0.5B-Instruct
SIZE_TAG = {"qwen05": "0.5B", "qwen15": "1.5B", "qwen3": "3B"}
LONG = {"qwen05": "Qwen2.5-Coder-0.5B-Instruct", "qwen15": "Qwen2.5-Coder-1.5B-Instruct",
        "qwen3": "Qwen2.5-Coder-3B-Instruct"}
ALL_MODELS = ("qwen05", "qwen15", "qwen3")


def check(model, prereg):
    """model / prereg combination allowed? (P1 = qwen15 only; P2 = qwen05, qwen3 only)."""
    assert prereg in PREREG, f"unknown --prereg {prereg}"
    if model not in PREREG_MODELS[prereg]:
        raise SystemExit(f"REFUSED: --model {model} is not covered by {prereg} "
                         f"({os.path.basename(PREREG[prereg])} covers {PREREG_MODELS[prereg]})"
                         + ("; use --prereg P2" if prereg == "P1" else "; use --prereg P1"))


def size_ok(model, hf_id):
    return f"-{SIZE_TAG[model]}-" in hf_id


def paths(model, prereg):
    check(model, prereg)
    cls = os.path.join(RES, "classifiers")
    p = {"prereg": PREREG[prereg], "train_run": os.path.join(RES, "gen", model, "pool_e_m768_k4"),
         "train_cap": os.path.join(RES, "capture_test", f"{model}_pool_e"),
         "dev_gen": os.path.join(RES, "gen", model, "dev_e_m768_k4"), "classifiers": cls}
    if prereg == "P1":                                         # the exact P1 paths
        p.update(dev_out=os.path.join(RES, "dev_test"),
                 dev_cap=os.path.join(RES, "dev_test", "capture_qwen15_dev_e"),
                 frozen_name="FROZEN_DEV_P1.json")
    else:
        p.update(dev_out=os.path.join(RES, f"dev_test_{model}"),
                 dev_cap=os.path.join(RES, f"dev_test_{model}", f"capture_{model}_dev_e"),
                 frozen_name=f"FROZEN_DEV_P2_{model}.json")
    return p


def names(model):
    """classifier name -> spec (role, position, labels); the P1 names for qwen15."""
    return {f"{model}_e_readout_lrm_lrmtrain1500_v1": {"role": "primary", "position": "readout", "labels": "true"},
            f"{model}_e_stated_letter_lrm_lrmtrain1500_v1": {"role": "secondary_exploratory",
                                                              "position": "stated_letter", "labels": "true"},
            f"{model}_e_full_mean_lrm_lrmtrain1500_v1": {"role": "secondary_exploratory", "position": "full_mean",
                                                          "labels": "true"},
            f"{model}_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1": {"role": "negative_control",
                                                                      "position": "readout",
                                                                      "labels": "shuffled_within_question"}}


def primary(model):
    return f"{model}_e_readout_lrm_lrmtrain1500_v1"


def control(model):
    return f"{model}_e_readout_lrm_lrmtrain1500_SHUFFLED_ctrl_v1"
