"""Shared helpers for LTO on Qwen2.5-Coder (reports/14_lto_plan.md). Imports boost/ and lto/ read-only.

Parts (split_v1, frozen):
  POOL    = blora/train_uids_all.json  ∩ TRAIN_X  minus lora_dev            (~9,588, LRM training)
  LRMTRAIN= seeded subset-stratified 1,500 of POOL (plan.json)
  PILOT   = 20 POOL items per subset, disjoint from LRMTRAIN (cap / prompt pilot, plan step 3)
  DEV     = lora_dev (953)          -- generation needs results/lto_q/LTO_PREREG_P1.json
  TEST    = split testsub (1,500)   -- generation needs results/lto_q/LTO_PROTOCOL_FROZEN.json
gold_test.json is never opened by anything in lto_q/ (guard_test_gold() makes any attempt raise).
"""
import hashlib, json, os, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_BOOST = os.path.join(REPO, "results", "boost")
RES = os.path.join(REPO, "results", "lto_q")
P_SPLIT = os.path.join(RES_BOOST, "split_v1.json")
P_TRAIN_ALL = os.path.join(RES_BOOST, "blora", "train_uids_all.json")
P_GOLD_TRAIN = os.path.join(RES_BOOST, "gold_train.json")
P_EXCL_V1B = os.path.join(RES_BOOST, "lora_exclude_v1b.json")
P_PLAN = os.path.join(RES, "plan.json")
P_PREREG = os.path.join(RES, "LTO_PREREG_P1.json")
P_FROZEN = os.path.join(RES, "LTO_PROTOCOL_FROZEN.json")
_REAL_GOLD_TEST = os.path.realpath(os.path.join(RES_BOOST, "gold_test.json"))

for _p in (os.path.join(REPO, "boost"), os.path.join(REPO, "lto")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

LET = "ABCDEFGHIJ"
CAPS = (384, 512, 768, 1024)
SUBSETS = ['api_frameworks', 'code_completion', 'code_repair', 'dbms_sql', 'execution_prediction',
           'fill_in_the_middle', 'others', 'programming_syntax', 'software_principles']
KNOW = ['api_frameworks', 'dbms_sql', 'others', 'programming_syntax', 'software_principles']
# Prompt variants (plan section 3b, measure 1). Appended to the CodeMMLU CoT template's final cue
# "Answer: Let's think step by step. ".
# Review fix (GPU smoke, qwen05): the bare placeholder "(X)" was copied literally in 10/18 variant-(b) samples
# ("The answer is (X)." with no reasoning), so the placeholder is now explained.
# A second wording that still used "(X)" ("..., where X is the letter of the correct option.") was copied in 8/18;
# the placeholder is therefore replaced by a description of the format.
BRIEF = ("Think briefly and concisely, then finish with \"The answer is\" followed by the letter of the correct "
         "option in parentheses.")
VARIANTS = {"a": "", "b": BRIEF}
# Step-1b re-pilot variants (user-approved). Root cause of the bare answers in the a/b pilot: the 1-shot demo's
# assistant turn is just "The answer is (L).", and 51-69% of the 1.5B/3B samples copied it (no reasoning).
# REASON asks for short real reasoning; as for BRIEF, no literal "(X)" placeholder (it gets copied).
REASON = ("Reason step by step in 2-4 short sentences (check the options), then finish with \"The answer is\" "
          "followed by the letter of the correct option in parentheses.")
VARIANTS.update({"c": REASON, "d": REASON, "e": REASON})
#   c: demo kept; the TARGET assistant turn is prefilled with OPENER["c"] (part of the prompt, not of the CoT:
#      latents / cot_len / text exclude it)
#   d: no demo turn at all (zero-shot CoT; plan demos ignored, demo_uid "" recorded). LTO's varying demos are a
#      source of sample diversity; d relies on temperature only.
#   e: demo kept + a min-reasoning logits processor: for the first MIN_REASON["e"] generated tokens the tokens that
#      spell "answer" (see lq_generate.answer_ban_ids) and the stop / EOS ids are banned.
OPENER = {"c": "Let's check the options.\n"}
NO_DEMO = {"d"}
MIN_REASON = {"e": 32}
ALL_VARIANTS = tuple(VARIANTS)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------- TEST gold guard
def _is_test_gold(file):
    if not isinstance(file, (str, bytes, os.PathLike)):
        return False
    f = os.fsdecode(file)
    if os.path.basename(f) == "gold_test.json" or os.path.realpath(f) == _REAL_GOLD_TEST:
        return True
    try:
        st, rt = os.stat(f), os.stat(_REAL_GOLD_TEST)
        return (st.st_ino, st.st_dev) == (rt.st_ino, rt.st_dev)
    except OSError:
        return False


def guard_test_gold():
    """Make builtins.open / io.open / os.open raise for gold_test.json in this process (same logic as
    boost/evaluate._guard_test_gold, re-implemented because importing evaluate hides the GPU)."""
    import builtins, io
    if getattr(builtins.open, "_lq_guard", False):
        return
    real_open, real_os_open = builtins.open, os.open

    def guarded(file, *a, **k):
        if _is_test_gold(file):
            raise PermissionError("lto_q must never open gold_test.json")
        return real_open(file, *a, **k)

    def guarded_os(path, *a, **k):
        if _is_test_gold(path):
            raise PermissionError("lto_q must never open gold_test.json")
        return real_os_open(path, *a, **k)
    guarded._lq_guard = True
    builtins.open = guarded
    io.open = guarded
    os.open = guarded_os


# ---------------------------------------------------------------------------- split / parts
def load_split():
    return json.load(open(P_SPLIT))


def load_train_all():
    return json.load(open(P_TRAIN_ALL))


def load_gold_train():
    return json.load(open(P_GOLD_TRAIN))


def parts(split=None):
    """Return dict of uid lists (split order) for pool / dev / testsub / test, plus groups."""
    split = split or load_split()
    it = split["items"]
    tall = set(load_train_all())
    pool = [u for u in it if u in tall and it[u]["train_x"] and not it[u]["lora_dev"]]
    dev = [u for u in it if it[u]["lora_dev"]]
    testsub = [u for u in it if it[u]["testsub"]]
    test = [u for u in it if it[u]["part"] == "test"]
    return {"pool": pool, "dev": dev, "testsub": testsub, "test": test, "train_all": [u for u in it if u in tall]}


def leak_asserts(split, P, plan=None):
    """Plan section 2 leak asserts. P = parts(split). plan (optional) = plan.json dict."""
    it = split["items"]
    pool, dev, test = set(P["pool"]), set(P["dev"]), set(P["test"])
    tall = set(P["train_all"])
    excl = set(json.load(open(P_EXCL_V1B))["uids"])
    assert not pool & (test | dev | excl), "POOL intersects TEST / DEV / lora_exclude_v1b"
    assert pool <= tall, "POOL not a subset of train_uids_all"
    assert all(it[u]["part"] == "train" for u in pool | dev)
    assert set(P["testsub"]) <= test
    g_pool = {it[u]["group"] for u in pool}
    g_dev = {it[u]["group"] for u in dev}
    g_test = {it[u]["group"] for u in test}
    assert not g_pool & g_dev, "a near-duplicate group spans POOL and DEV"
    assert not g_pool & g_test, "a near-duplicate group spans POOL and TEST"
    assert not tall & (test | dev), "train_uids_all contains TEST / DEV uids"
    if plan is not None:
        lrm, pil = set(plan["lrm_train"]), set(plan["pilot"])
        assert lrm <= pool and pil <= pool and not lrm & pil
        assert plan["dev"] == P["dev"] and plan["testsub"] == P["testsub"]
        for u, ds in plan["demos"].items():
            for d in ds:
                assert d in tall and it[d]["part"] == "train", f"demo {d} for {u} is not TRAIN"
                assert it[d]["group"] != it[u]["group"] and d != u, f"demo {d} shares the group of {u}"
                assert it[d]["subset"] == it[u]["subset"]
    return True


def load_plan(check=True):
    plan = json.load(open(P_PLAN))
    if check:
        split = load_split()
        assert plan["sha256"]["split_v1.json"] == sha256_file(P_SPLIT), "split_v1 changed since the plan"
        leak_asserts(split, parts(split), plan)
    return plan


# ---------------------------------------------------------------------------- models / items
def models():
    import extract as E          # boost/extract.py (read-only import)
    return E.MODELS


def init_cells():
    """src_v4 cells via lto_generate (prompts, CodeMMLU templates, trigger), shared with boost/extract."""
    import torch
    import lto_generate as G
    import extract as E
    C = G.init(torch.float32)
    E.C = C
    return C


def load_items_for(uids, split=None):
    """CodeMMLU items (D-WS applied via boost.extract.load_items) for exactly the given uids; gold index for TRAIN
    items only (-1 for TEST; TEST gold is deleted inside load_items and never read)."""
    import extract as E
    split = split or load_split()
    want = set(uids)
    sub = dict(split)
    sub["items"] = {u: d for u, d in split["items"].items() if u in want}
    items = E.load_items(sub)
    missing = want - set(items)
    assert not missing, f"{len(missing)} uids not found in the dataset, e.g. {sorted(missing)[:3]}"
    return items


def free_gb(path=REPO):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2 ** 30
