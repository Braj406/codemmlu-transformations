"""boost/common.py -- shared CPU utilities for boost/methods (protocol reports/09_boost_protocol.md, section 4).

CPU only. Never reads gold_test.json (only boost/evaluate.py does).
Other agents: only ADD functions here; do not change existing signatures.
"""
import hashlib
import json
import os
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "boost")
SPLIT_PATH = os.path.join(RES, "split_v1.json")

MODELS = {
    "qwen05": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "qwen15": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "qwen3": "Qwen/Qwen2.5-Coder-3B-Instruct",
    "llama1b": "meta-llama/Llama-3.2-1B-Instruct",
}
LAYERS = {
    "qwen05": [6, 12, 15, 18, 21, 24],
    "qwen15": [7, 14, 18, 21, 24, 28],
    "qwen3": [9, 18, 22, 27, 32, 36],
    "llama1b": [4, 8, 10, 12, 14, 16],
}
SUBSET_GROUP = {
    "api_frameworks": "KNOW", "dbms_sql": "KNOW", "others": "KNOW", "programming_syntax": "KNOW",
    "software_principles": "KNOW", "execution_prediction": "EXEC", "fill_in_the_middle": "FIM",
    "code_completion": "GEN", "code_repair": "GEN",
}
GROUPS = ["KNOW", "EXEC", "FIM", "GEN"]
NEG = -30.0  # finite stand-in for -inf when a feature needs to be finite

_SPLIT = None


def load_split():
    """split_v1.json (no gold). Items dict is in canonical split order."""
    global _SPLIT
    if _SPLIT is None:
        with open(SPLIT_PATH) as f:
            _SPLIT = json.load(f)
    return _SPLIT


def split_order(pred):
    """uids (split order) whose item dict satisfies pred(item)."""
    return [u for u, it in load_split()["items"].items() if pred(it)]


def view_path(model, view, part, tag="base"):
    return os.path.join(RES, model, tag, f"{view}_{part}.pt")


def load_view(model, view, part, tag="base", path=None):
    """Load a feature file; asserts uid order == split order for the part and blinding of TEST gold."""
    import torch  # local import: CPU-only use
    p = path or view_path(model, view, part, tag)
    d = torch.load(p, weights_only=False)
    items = load_split()["items"]
    uids = list(d["uids"])
    pos = {u: i for i, u in enumerate(items)}
    idx = [pos[u] for u in uids]
    assert all(a < b for a, b in zip(idx, idx[1:])), "uids not in split order"
    if path is None:
        want = {
            "trainx": lambda it: it["train_x"],
            "test": lambda it: it["part"] == "test",
            "rotsub": lambda it: it["rotsub"],
            "testsub": lambda it: it["testsub"],
            "dev": lambda it: it["lora_dev"],
        }.get(part)
        if want is not None:
            assert uids == split_order(want), f"{p}: uids != split order for part {part}"
    gold = np.asarray(d["gold"])
    for i, u in enumerate(uids):
        if items[u]["part"] == "test":
            assert gold[i] == -1, f"blinding violated: gold present for TEST uid {u}"
    return d


def masked_log_softmax(scores, n_opt):
    """Row-wise log-softmax over the first n_opt[i] columns; columns >= n_opt are -inf."""
    s = np.array(scores, dtype=np.float64)
    n_opt = np.asarray(n_opt)
    mask = np.arange(s.shape[1])[None, :] < n_opt[:, None]
    s = np.where(mask, s, -np.inf)
    m = np.max(s, axis=1, keepdims=True)
    z = s - m
    lse = np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    return (z - lse).astype(np.float32)


def cv_folds(uids):
    """The split's grouped CV fold id (0..4) for each TRAIN uid."""
    items = load_split()["items"]
    f = np.array([items[u]["fold"] for u in uids], dtype=np.int64)
    assert (f >= 0).all(), "cv_folds called on non-TRAIN uids"
    return f


def item_groups(uids):
    """Near-duplicate group id string per uid."""
    items = load_split()["items"]
    return [items[u]["group"] for u in uids]


def regroup_folds(uids, k=5, seed=0):
    """Grouped, subset-stratified k folds for a set of uids that all share one split fold
    (e.g. dev files drawn only from TRAIN_X fold 0). Groups never cross folds."""
    import random
    items = load_split()["items"]
    out = np.full(len(uids), -1, dtype=np.int64)
    # audit 2026-12-15: a near-duplicate group can span subsets; stratify each group under ONE subset (the subset of
    # its first member in uid order) so that it can never be split across folds. Identical to the old assignment
    # when no group crosses subsets (e.g. the 317-item dev files).
    gsub = {}
    for u in uids:
        gsub.setdefault(items[u]["group"], items[u]["subset"])
    by_sub = {}
    for i, u in enumerate(uids):
        g = items[u]["group"]
        by_sub.setdefault(gsub[g], {}).setdefault(g, []).append(i)
    for sub in sorted(by_sub):
        gs = sorted(by_sub[sub])
        random.Random(f"regroup|{seed}|{sub}").shuffle(gs)
        for j, g in enumerate(gs):
            out[by_sub[sub][g]] = j % k
    gf = {}
    for i, u in enumerate(uids):
        assert gf.setdefault(items[u]["group"], out[i]) == out[i], "near-duplicate group split across folds"
    return out


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_preds(model, method, test_uids, test_logp, oof_uids=None, oof_logp=None, meta=None, extra=None,
                out_dir=None):
    """results/boost/<model>/preds/<method>.npz (+ .json meta)."""
    d = out_dir or os.path.join(RES, model, "preds")
    os.makedirs(d, exist_ok=True)
    arrs = {"uids": np.array(list(test_uids)), "logp": np.asarray(test_logp, dtype=np.float32)}
    assert arrs["logp"].ndim == 2 and arrs["logp"].shape[1] == 10
    if oof_uids is not None:
        arrs["oof_uids"] = np.array(list(oof_uids))
        arrs["oof_logp"] = np.asarray(oof_logp, dtype=np.float32)
    for k, v in (extra or {}).items():
        arrs[k] = np.asarray(v)
    np.savez(os.path.join(d, f"{method}.npz"), **arrs)
    m = dict(meta or {})
    m.setdefault("written", time.strftime("%Y-%m-%d %H:%M:%S"))
    m["split_sha256"] = sha256_file(SPLIT_PATH)
    with open(os.path.join(d, f"{method}.json"), "w") as f:
        json.dump(m, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return os.path.join(d, f"{method}.npz")
