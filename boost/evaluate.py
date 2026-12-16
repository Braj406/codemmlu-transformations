"""boost/evaluate.py -- the ONLY reader of gold_test.json (protocol reports/09_boost_protocol.md, section 6). CPU only.

Two modes.

FULL (--final_test; run ONCE, after every GPU job and every method's preds file exists). Refused (before any TEST
  read) unless --final_test, results/boost/PROTOCOL_FROZEN.json (user sign-off, lists required_preds),
  results/boost/gate/gate.md, results/boost/test_leak_v1b.json, all three models and every required preds file exist
  and no earlier gold_opened/test_scored event is logged (eval_log.jsonl or the mirror ROOT/.boost_eval_log_mirror.jsonl)
  unless --rerun_reason. A 'gold_opened' event with the sha256 of the code and of every input is fsync'd to both logs
  BEFORE gold_test.json is opened. A bare `python boost/evaluate.py` only prints usage.
  * loads the harness features of each model (results/boost/<model>/base/direct_{trainx,test}.pt and, when present,
    cf_all.pt, rot_{rotsub,test}.pt and the TESTSUB views official/cloze/choicesonly/knnrand/kshot);
  * fits every in-file baseline on TRAIN_X (hyperparameters by 5-fold grouped CV on the split's folds, TRAIN only):
      B0 zero-shot, B1 per-subset majority, B2-(i) batch calibration, B2-(ii) group-bias + temperature,
      B2-(iii) contextual calibration (cf view), B3 permutation averaging (rot_test), B4 PriDe (ROTSUB prior),
      B5 choices-only surface features, B7 = B0 + B5 stack, CB* = train-CV-selected among {B0, B2-i/ii/iii, B4},
      B11 no-model artifact baseline (B5 + label-free per-option format flags FMT_NAMES, incl. the audit flags
      in_q_line / lead_ws_z / blank_inside / inner_trail_ws / ... + out-of-fold option-string gold-rate prior, each
      pooled and x subset group), B12 = B0 (+ x group) + B11 stack;
    and the TESTSUB-only baselines B0r (official regex), B6 (random demo), B8 (cloze), B9 (3-shot), B10
    (choices-only prompt) when their views exist;
  * CB*'s choice is written to eval_log.jsonl BEFORE gold_test.json is opened;
  * loads every method's TEST predictions from results/boost/<model>/preds/*.npz (key `logp`, TEST uids);
  * predicts TEST once, then scores: micro / macro / balanced-letter accuracy, ECE, Delta vs B0, CB* and B7 with a
    paired cluster bootstrap 95% CI (10,000 resamples of near-duplicate groups, stratified by subset, seed 0), the
    cluster sign-flip permutation p (inferential), exact McNemar p (descriptive), Holm over the 6 primary tests,
    the pre-registered success rule (+ D-B12: CI lower bound of Delta vs B12 > 0 on every model), the D-KNOW
    secondary endpoint (Delta vs B0 / CB* / B12 with CIs on the 5 knowledge subsets), per-subset table,
    near_dup_free and Min-K% quartile breakdowns, MMLU-CS;
  * writes results/boost/{summary.csv, per_subset.csv, predictions.csv, eval_results.json, eval_log.jsonl}.
  near_dup_free = test_leak_v1b.json near_dup_free_v1b; extra slices (Delta vs B0/CB*/B12 with CIs): know_ndf
  (D-KNOW x near_dup_free), ndf, nofim (fill_in_the_middle excluded).

DEV (--dev; never touches TEST or gold_test.json):
  * uses results/boost/dev/<model>/train/direct_trainx_nps40.pt (317 TRAIN_X fold-0 items, TRAIN gold);
  * outer 5-fold grouped CV (common.regroup_folds, seed 0); every baseline and method is re-fit inside each outer
    training fold, with ITS hyperparameters chosen by an inner 4-fold grouped CV on that training fold only
    (nested), so the reported dev accuracy is not selected on the folds it is reported on;
  * methods in dev: M1 (nested, m1_probe_ans primitives), M2 (nested, m2_probe_opt primitives), M3 dev proxy
    (f1 + group x letter bias + group interactions; no rot / M1 / M2 inputs exist in dev), M4 (knn view), B6
    (knnrand view), M5 family (qwen05 CPU LoRA dev runs only: trained on 1,024 lora_train items of folds 1-4, fixed
    ckpt_100, so no selection on the dev items);
  * writes results/boost/dev/eval_dev/{summary.csv, per_subset.csv, predictions.csv, eval_results.json}.
  Per-method dev OOF predictions are cached in results/boost/dev/<model>/eval_cache/ (--recompute to redo).

GATE (--gate; D-GATE, 2026-12-15; never touches TEST or gold_test.json -- builtins.open / io.open / os.open of it
  raise in-process):
  * reads results/boost/<model>/base/direct_trainx.pt (full TRAIN_X); a model whose file does not exist is skipped;
  * outer CV = the 5 split folds of split_v1.json; inner CV = the 4 split folds of each outer training set (nested);
  * B0, B1, B2-i, B2-ii (B2-iii if cf_all.pt exists), CB*, B5, B7, B11, B12, M1, M2, M3 restricted to the direct
    view (= m3_stack_norot: f1 + nested-M1 f5 + nested-M2 f6 + f7 + interactions) and the letter-bias stack
    m3_stack__abl_f1f7inter;
  * writes results/boost/gate/{summary.csv, per_subset.csv, predictions.csv, eval_results.json, gate.md}, cache in
    results/boost/gate/cache/<model>/. --gate_file PATH ('{model}' substituted) reads another TRAIN_X file instead
    (code test on dev files; output in results/boost/dev/gate_filetest/).

Usage:
  CUDA_VISIBLE_DEVICES="" python boost/evaluate.py --dev [--models qwen05 qwen15 qwen3] [--jobs 24]
  CUDA_VISIBLE_DEVICES="" python boost/evaluate.py --gate [--models ...] [--jobs 48]
  CUDA_VISIBLE_DEVICES="" python boost/evaluate.py --final_test   # ONE-SHOT TEST look; see FULL above
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "methods"))
import common as C  # noqa: E402
import m3_stack as M3  # noqa: E402

LET = "ABCDEFGHIJ"
K = 10
B_BOOT = 10000
SEED = 0
ALL_MODELS = ["qwen05", "qwen15", "qwen3"]
PRIMARY = ["m3_stack", "m3_stack_norot", "m5_lora"]   # m3_stack_norot = registered compute fallback of M3
SECONDARY = ["m1_probe_ans", "m2_probe_opt", "m4_knn_icl"]
CB_CANDIDATES = ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs", "b2iii_contextual", "b4_pride"]
# forward passes per item (protocol section 2/5); "n" = number of options
COST = {"b0_zeroshot": "1", "b1_prior": "0", "b2i_batchcal": "1", "b2ii_biasvs": "1", "b2iii_contextual": "1",
        "b3_permavg": "n", "b4_pride": "1", "b5_choicesonly": "0", "b7_artifact": "1", "cbstar": "1",
        "b0r_official": "1+gen", "b6_randdemo": "1 (long)", "b8_cloze": "n", "b9_kshot": "1 (long)",
        "b10_choicesprompt": "1", "b11_textprior": "0", "b12_artifact_plus": "1", "m1_probe_ans": "1", "m2_probe_opt": "1", "m3_stack": "n", "m3_stack_norot": "1",
        "m4_knn_icl": "1 (long)", "m5_lora": "1", "m5_lora_noaug": "1", "m5_lora_lm": "1", "m5_lora_noexec": "1"}
REFS = ["b0_zeroshot", "cbstar", "b7_artifact", "b12_artifact_plus"]


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


# ============================================================================================ tables
def make_table(D, idx=None, gold=None):
    """Row-aligned arrays of a feature file (optionally a subset of rows). gold overrides D['gold']."""
    n = len(D["uids"])
    idx = np.arange(n) if idx is None else np.asarray(idx)
    uids = [D["uids"][i] for i in idx]
    subset = [D["subset"][i] for i in idx]
    T = {"uids": uids, "subset": subset, "sgroup": [C.SUBSET_GROUP[s] for s in subset],
         "n_opt": np.asarray(D["n_opt"])[idx].astype(np.int64),
         "lp": np.asarray(D["letter_logp"], dtype=np.float64)[idx],
         "y": (np.asarray(D["gold"])[idx] if gold is None else np.asarray(gold)).astype(np.int64)}
    if "mink20" in D:
        T["mink20"] = np.asarray(D["mink20"], dtype=np.float64)[idx]
    return T


def sub(T, idx):
    idx = np.asarray(idx)
    out = {}
    for k, v in T.items():
        if isinstance(v, list):
            out[k] = [v[i] for i in idx]
        elif isinstance(v, np.ndarray):
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def b0_logp(T):
    return C.masked_log_softmax(np.where(np.isfinite(T["lp"]), T["lp"], -np.inf), T["n_opt"]).astype(np.float64)


# ============================================================================================ B5 surface features
B5_NAMES = ["len_z", "len_rank", "is_shortest", "is_longest", "jacc3", "has_digit"]


def option_texts(uids, with_questions=False):
    """uid -> list of option strings (no gold), from the HF dataset via extract.load_items (CPU, ~7 s).
    with_questions=True also returns uid -> question text (as in the prompt, before any length truncation)."""
    import torch
    import extract as E
    E.C = E.G.init(torch.float32)
    items = E.load_items(E.load_split())
    ch = {u: items[u]["choices"] for u in uids}
    if with_questions:
        return ch, {u: items[u]["question"] for u in uids}
    return ch


def b5_blocks(choices, n_opt):
    """Per-option surface features [N,10] each (0 on invalid options)."""
    N = len(choices)
    out = {k: np.zeros((N, K)) for k in B5_NAMES}
    for i, ch in enumerate(choices):
        n = int(n_opt[i])
        ch = [str(c) for c in ch[:n]]
        L = np.array([len(c) for c in ch], dtype=np.float64)
        sd = L.std()
        out["len_z"][i, :n] = (L - L.mean()) / sd if sd > 0 else 0.0
        out["len_rank"][i, :n] = (np.argsort(np.argsort(L)) / max(n - 1, 1)) if n > 1 else 0.0
        out["is_shortest"][i, :n] = (L == L.min()).astype(float)
        out["is_longest"][i, :n] = (L == L.max()).astype(float)
        grams = [set(c[j:j + 3] for j in range(max(len(c) - 2, 1))) for c in ch]
        for j in range(n):
            js = [len(grams[j] & grams[o]) / max(len(grams[j] | grams[o]), 1) for o in range(n) if o != j]
            out["jacc3"][i, j] = float(np.mean(js)) if js else 0.0
        out["has_digit"][i, :n] = [float(any(c.isdigit() for c in s)) for s in ch]
    return out


# ============================================================================================ baselines
# fitter(TR, TE, inner_folds, ctx) -> logp [len(TE), 10]; TR has gold, TE gold is never read.
def fit_b0(TR, TE, inner, ctx):
    return b0_logp(TE)


def fit_b1(TR, TE, inner, ctx):
    """Per-subset majority TRAIN gold letter, restricted to the item's valid letters (ties -> earlier letter)."""
    out = np.full((len(TE["uids"]), K), -np.inf)
    cnt = {}
    for s, y in zip(TR["subset"], TR["y"]):
        cnt.setdefault(s, np.zeros(K))[y] += 1
    for i, s in enumerate(TE["subset"]):
        c = cnt.get(s, np.zeros(K)) + 1e-3 * (K - np.arange(K)) / K  # deterministic tie break
        out[i] = np.log(c)
    return C.masked_log_softmax(out, TE["n_opt"]).astype(np.float64)


def fit_b2i(TR, TE, inner, ctx):
    """Batch Calibration (2309.17249): subtract the per-subset TRAIN mean of the letter log-prob, per letter."""
    f_tr = M3.clip_lp(b0_logp(TR), TR["n_opt"])
    m_tr = M3.valid_mask(TR["n_opt"])
    mean = {}
    for s in set(TR["subset"]):
        ix = np.array([x == s for x in TR["subset"]])
        num = (f_tr[ix] * m_tr[ix]).sum(0)
        den = m_tr[ix].sum(0)
        mean[s] = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    adj = np.stack([mean.get(s, np.zeros(K)) for s in TE["subset"]])
    return C.masked_log_softmax(M3.clip_lp(b0_logp(TE), TE["n_opt"]) - adj, TE["n_opt"]).astype(np.float64)


def _cl_feats(T, cont_blocks):
    return {"blocks": cont_blocks, "group": T["sgroup"], "n_opt": T["n_opt"]}


def _cl_fit_predict(TR, TE, blocks_fn, spec, inner, l2=None):
    """Conditional logit (m3_stack engine). l2=None -> chosen by inner grouped CV on TR (grid-edge rule)."""
    Ftr = _cl_feats(TR, blocks_fn(TR))
    Fte = _cl_feats(TE, blocks_fn(TE))
    chosen = l2
    if chosen is None:
        chosen, _, _, _ = M3.select_l2(lambda k: Ftr, TR["y"], inner(TR), spec)
    st = M3.fit(Ftr, TR["y"], dict(spec=spec, l2=chosen))
    _, p = M3.predict(st, Fte)
    return np.log(np.clip(p, 1e-300, None)), chosen


def fit_b2ii(TR, TE, inner, ctx):
    """Bias-only vector scaling: logp/T + b[subset group, letter], max likelihood on TRAIN (fixed tiny L2 1e-3)."""
    lp, _ = _cl_fit_predict(TR, TE, lambda T: {"f1": M3.clip_lp(b0_logp(T), T["n_opt"])},
                            dict(cont=["f1"], f7=True, inter=False), inner, l2=1e-3)
    return lp


def fit_b2iii(TR, TE, inner, ctx):
    """Contextual calibration (2102.09690): divide by the mean letter prob on 3 content-free items per subset.
    cf items have 4 options; letters E..J get the uniform 1/4 (no correction relative to each other)."""
    cf = ctx["cf"]
    adj = np.zeros((len(TE["uids"]), K))
    for i, s in enumerate(TE["subset"]):
        p4 = cf[s]
        adj[i, :4] = np.log(p4)
        adj[i, 4:] = np.log(0.25)
    return C.masked_log_softmax(M3.clip_lp(b0_logp(TE), TE["n_opt"]) - adj, TE["n_opt"]).astype(np.float64)


def fit_b4(TR, TE, inner, ctx):
    """PriDe (2309.03882): letter prior from ROTSUB items whose split fold is among TR's folds."""
    R = ctx["rot"]
    folds = set(C.cv_folds(TR["uids"]).tolist())
    ok = np.array([f in folds for f in C.cv_folds(R["uids"])])
    lprior, n_used = M3.pride_prior(R["rot_logp"], R["rot_logp_disp"], R["n_opt"], np.where(ok)[0])
    return M3.pride_debias(b0_logp(TE), TE["n_opt"], lprior).astype(np.float64)


def _b5_fn(ctx):
    def f(T):
        return {k: ctx["b5"][k][[ctx["b5_pos"][u] for u in T["uids"]]] for k in B5_NAMES}
    return f


def fit_b5(TR, TE, inner, ctx):
    lp, _ = _cl_fit_predict(TR, TE, _b5_fn(ctx), dict(cont=list(B5_NAMES), f7=True, inter=False), inner)
    return lp


def fit_b7(TR, TE, inner, ctx):
    fb5 = _b5_fn(ctx)

    def f(T):
        b = fb5(T)
        b["f1"] = M3.clip_lp(b0_logp(T), T["n_opt"])
        return b
    lp, _ = _cl_fit_predict(TR, TE, f, dict(cont=["f1"] + list(B5_NAMES), f7=True, inter=False), inner)
    return lp


# ---- B11 / B12 (added 2026-12-15, BEFORE any TEST number; see protocol Deviations log and "Changes 2026-12-15"):
# answer-format artifacts found on TRAIN. Since D-WS (extract.strip_choices) every option is right-stripped before
# prompting, so the old trailing-whitespace flag is constant 0 and was replaced by label-free per-option FORMAT FLAGS
# computed on the stripped option strings exactly as the model sees them. Remaining TRAIN cues (unique-in-item
# feature -> gold rate): code_completion leading-whitespace-unique option 8/8; code_repair only option with a
# double space 24/24; fill_in_the_middle empty option 31/31, ending in . ; : , (empty excluded) .61 on 31 items,
# containing a newline .00 on 52;
# execution_prediction fixed answer strings with very unequal gold rates (captured by the text prior `tprior`).
# Audit 2026-12-15 (before the gate and before any TEST number; protocol "Changes 2026-12-15", item A-ART):
# more label-free cues found on TRAIN that the first five flags missed, added as per-option flags:
#   in_q_line     the stripped option equals a stripped non-empty line of the question. fill_in_the_middle questions
#                 still contain the gold line (right after the blank): the unique such option is gold 1550/1550 on
#                 FIM TRAIN; also present in FIM TEST inputs (label-free count 512/532 items with exactly one).
#   lead_ws_z     within-item z-score of the option's maximal leading-whitespace width (code_completion gold uses
#                 4-space indents, distractors 2-space).
#   blank_inside  the option has an empty line inside it (code_completion unique: gold 15/16).
#   inner_trail_ws  some internal line (not the last) has trailing whitespace (D-WS only right-strips the whole
#                 option; the only option WITHOUT it is gold 16/17 in code_completion).
#   ends_colon    the stripped text ends in ':' (FIM unique: gold 10/10).
#   all_above / none_above / both_opt / none_tok: "all of the above", "none of the above/these", options starting
#                 with "both", options containing the token None (KNOW subsets; tprior covers only frequent strings).
#   qoverlap      share of the option's word tokens that occur in the question (continuous).
# B11/B12 give every feature a pooled weight PLUS a per-subset-group weight (_b11_blocks adds "<feat>@<group>"
# copies), because several cues flip sign across subsets (double_space: code_repair 24/24 gold, FIM 0/19).
FMT_NAMES = ["leading_ws", "double_space", "empty", "ends_punct", "has_newline",
             "in_q_line", "lead_ws_z", "blank_inside", "inner_trail_ws", "ends_colon",
             "all_above", "none_above", "both_opt", "none_tok", "qoverlap"]
_RE_ALL = re.compile(r"(?i)\ball\s+of\s+(the\s+)?(above|these|them|the\s+options)\b")
_RE_NONE = re.compile(r"(?i)\bnone\s+of\s+(the\s+)?(above|these|them|the\s+options)\b")
_RE_WORD = re.compile(r"\w+")


def _norm_opt(c):
    return " ".join(str(c).split()).lower()


def _lead_width(c):
    w = [len(x) - len(x.lstrip(" \t")) for x in str(c).split("\n") if x.strip()]
    return max(w) if w else 0


def opt_static(choices, n_opt, questions):
    """Label-free per-option blocks: format flags {name: [N,10]} (0 on invalid options) and normalised option text.
    leading_ws  = the option starts with whitespace; double_space = two consecutive spaces inside the stripped
    text; empty = strip() == ''; ends_punct = last char of the stripped text in . ; : ,; has_newline = contains a
    newline; the audit flags are described above FMT_NAMES. The options come from extract.load_items, which
    right-strips them (D-WS), as in the prompts. questions: the question text of each item (full text; the prompt
    truncates the question tail for 'truncated' items only, so the flag can be 1 where the model saw less, which
    only makes B11/B12 stronger)."""
    N = len(choices)
    assert len(questions) == N
    fmt = {k: np.zeros((N, K)) for k in FMT_NAMES}
    txt = []
    for i, ch in enumerate(choices):
        n = int(n_opt[i])
        ch = [str(c) for c in ch[:n]]
        assert all(c == c.rstrip() for c in ch), "options must be right-stripped as in the prompts (D-WS)"
        q = str(questions[i])
        qlines = {x.strip() for x in q.split("\n") if x.strip()}
        qwords = set(w.lower() for w in _RE_WORD.findall(q))
        lw = np.array([_lead_width(c) for c in ch], dtype=np.float64)
        lsd = lw.std()
        for j, c in enumerate(ch):
            s = c.strip()
            fmt["leading_ws"][i, j] = float(c[:1].isspace())
            fmt["double_space"][i, j] = float("  " in s)
            fmt["empty"][i, j] = float(s == "")
            fmt["ends_punct"][i, j] = float(s[-1:] in (".", ";", ":", ","))
            fmt["has_newline"][i, j] = float("\n" in c)
            fmt["in_q_line"][i, j] = float(s != "" and s in qlines)
            fmt["lead_ws_z"][i, j] = (lw[j] - lw.mean()) / lsd if lsd > 0 else 0.0
            inner = s.split("\n")
            fmt["blank_inside"][i, j] = float(any(x.strip() == "" for x in inner[1:-1]))
            fmt["inner_trail_ws"][i, j] = float(any(x != x.rstrip() for x in c.split("\n")[:-1]))
            fmt["ends_colon"][i, j] = float(s[-1:] == ":")
            fmt["all_above"][i, j] = float(bool(_RE_ALL.search(s)))
            fmt["none_above"][i, j] = float(bool(_RE_NONE.search(s)))
            fmt["both_opt"][i, j] = float(s.lower().startswith("both"))
            fmt["none_tok"][i, j] = float(bool(re.search(r"\bNone\b", s)))
            ow = [w.lower() for w in _RE_WORD.findall(s)]
            fmt["qoverlap"][i, j] = float(np.mean([w in qwords for w in ow])) if ow else 0.0
        txt.append([_norm_opt(c) for c in ch])
    return fmt, txt


def _tprior_counts(subsets, txts, ys):
    app, gold = {}, {}
    for s, t, y in zip(subsets, txts, ys):
        for j, x in enumerate(t):
            app[(s, x)] = app.get((s, x), 0) + 1
            gold[(s, x)] = gold.get((s, x), 0) + int(j == y)
    return app, gold


def _tprior_apply(subsets, txts, n_opt, app, gold, min_app=10, alpha=4.0):
    """log of the smoothed TRAIN gold rate of the option string (per subset) over the uniform rate 1/n;
    0 for strings seen < min_app times (so only recurring answer strings carry a prior)."""
    out = np.zeros((len(txts), K))
    for i, (s, t) in enumerate(zip(subsets, txts)):
        p0 = 1.0 / max(int(n_opt[i]), 1)
        for j, x in enumerate(t):
            a = app.get((s, x), 0)
            if a >= min_app:
                out[i, j] = np.log((gold.get((s, x), 0) + alpha * p0) / (a + alpha)) - np.log(p0)
    return out


def _b11_blocks(TR, TE, inner, ctx):
    """B11 blocks for TR (text prior out-of-fold over inner(TR) folds, so no item sees its own label) and TE
    (text prior from all of TR)."""
    pos = ctx["b5_pos"]
    txt = lambda T: [ctx["opt_txt"][pos[u]] for u in T["uids"]]  # noqa: E731
    rows = lambda T: [pos[u] for u in T["uids"]]  # noqa: E731
    ttr, tte = txt(TR), txt(TE)
    folds = inner(TR)
    tp_tr = np.zeros((len(TR["uids"]), K))
    for k in np.unique(folds):
        a = np.where(folds != k)[0]
        b = np.where(folds == k)[0]
        app, gold = _tprior_counts([TR["subset"][i] for i in a], [ttr[i] for i in a], TR["y"][a])
        tp_tr[b] = _tprior_apply([TR["subset"][i] for i in b], [ttr[i] for i in b], TR["n_opt"][b], app, gold)
    app, gold = _tprior_counts(TR["subset"], ttr, TR["y"])
    tp_te = _tprior_apply(TE["subset"], tte, TE["n_opt"], app, gold)
    fb5 = _b5_fn(ctx)
    btr, bte = fb5(TR), fb5(TE)
    for k in FMT_NAMES:
        btr[k], bte[k] = ctx["opt_fmt"][k][rows(TR)], ctx["opt_fmt"][k][rows(TE)]
    btr["tprior"], bte["tprior"] = tp_tr, tp_te
    return btr, bte


# constant columns (e.g. a flag that never fires in a training fold) are safe: m3_stack._stats uses sd = 1 when the
# training sd is < 1e-8, so they standardise to a constant, which a conditional logit ignores (and L2 sets to 0).
B11_BASE = list(B5_NAMES) + FMT_NAMES + ["tprior"]
# audit 2026-12-15: every B11 feature also gets one column per subset group (value x [item in group]), so cues that
# flip sign across subsets are not cancelled by a single pooled weight. A copy is constant within an item outside its
# group, which a conditional logit ignores. B12 additionally interacts f1 with the group (m3_stack INTERACT), as M3.
B11_CONT = B11_BASE + [f"{k}@{g}" for k in B11_BASE for g in C.GROUPS]


def _add_group_copies(T, blocks):
    gm = {g: np.array([x == g for x in T["sgroup"]], dtype=np.float64)[:, None] for g in C.GROUPS}
    for k in B11_BASE:
        for g in C.GROUPS:
            blocks[f"{k}@{g}"] = blocks[k] * gm[g]
    return blocks


def _fit_b11_common(TR, TE, inner, ctx, with_b0):
    btr, bte = _b11_blocks(TR, TE, inner, ctx)
    btr, bte = _add_group_copies(TR, btr), _add_group_copies(TE, bte)
    cont = list(B11_CONT)
    if with_b0:
        btr["f1"], bte["f1"] = M3.clip_lp(b0_logp(TR), TR["n_opt"]), M3.clip_lp(b0_logp(TE), TE["n_opt"])
        cont = ["f1"] + cont
    spec = dict(cont=cont, f7=True, inter=with_b0)
    Ftr, Fte = _cl_feats(TR, btr), _cl_feats(TE, bte)
    l2, _, _, _ = M3.select_l2(lambda k: Ftr, TR["y"], inner(TR), spec)
    st = M3.fit(Ftr, TR["y"], dict(spec=spec, l2=l2))
    _, p = M3.predict(st, Fte)
    return np.log(np.clip(p, 1e-300, None))


def fit_b11(TR, TE, inner, ctx):
    """B11 no-model artifact baseline: B5 features + 5 format flags + option-string gold-rate prior."""
    return _fit_b11_common(TR, TE, inner, ctx, with_b0=False)


def fit_b12(TR, TE, inner, ctx):
    """B12 artifact-aware stack: B0 letter log-prob + B11 features (B7 plus format flags and text prior)."""
    return _fit_b11_common(TR, TE, inner, ctx, with_b0=True)


def fit_m3dev(TR, TE, inner, ctx):
    """DEV proxy of M3: f1 + f7 (group x letter) + f1 x group interactions, L2 by inner CV."""
    lp, _ = _cl_fit_predict(TR, TE, lambda T: {"f1": M3.clip_lp(b0_logp(T), T["n_opt"])},
                            dict(cont=["f1"], f7=True, inter=True), inner)
    return lp


FITTERS = {"b0_zeroshot": fit_b0, "b1_prior": fit_b1, "b2i_batchcal": fit_b2i, "b2ii_biasvs": fit_b2ii,
           "b2iii_contextual": fit_b2iii, "b4_pride": fit_b4, "b5_choicesonly": fit_b5, "b7_artifact": fit_b7,
           "b11_textprior": fit_b11, "b12_artifact_plus": fit_b12}


def cv_oof(fitter, T, folds, inner, ctx):
    out = np.full((len(T["uids"]), K), -np.inf)
    for k in np.unique(folds):
        tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
        out[te] = fitter(sub(T, tr), sub(T, te), inner, ctx)
    return out


def acc_of(lp, y):
    return float(np.mean(np.argmax(lp, 1) == y))


def fit_cbstar(TR, TE, inner, ctx, cands):
    """CB*: the candidate with the highest grouped-CV accuracy on TR (ties -> listed order). Returns (logp, info)."""
    folds = inner(TR)
    cv = {c: acc_of(cv_oof(FITTERS[c], TR, folds, inner, ctx), TR["y"]) for c in cands}
    best = max(cands, key=lambda c: (round(cv[c], 12), -cands.index(c)))
    return FITTERS[best](TR, TE, inner, ctx), {"chosen": best, "cv_acc": cv}


# ============================================================================================ statistics
class Boot:
    """Paired cluster bootstrap (clusters = near-duplicate group within subset; resampled within subset strata)
    and cluster sign-flip permutation test. Resample indices are shared by every comparison on the same items."""

    def __init__(self, subsets, groups, B=B_BOOT, seed=SEED):
        keys = [f"{s}|{g}" for s, g in zip(subsets, groups)]
        uk, self.cl = np.unique(np.array(keys), return_inverse=True)
        self.nc = len(uk)
        self.cl_n = np.bincount(self.cl, minlength=self.nc).astype(np.float64)
        cl_sub = {}
        for c, s in zip(self.cl, subsets):
            cl_sub[c] = s
        self.strata = {}
        rng = np.random.default_rng(seed)
        for s in sorted(set(subsets)):
            cs = np.array(sorted(c for c in range(self.nc) if cl_sub[c] == s))
            idx = rng.integers(0, len(cs), (B, len(cs))).astype(np.int32)
            self.strata[s] = (cs, idx, self.cl_n[cs][idx].sum(1))
        prng = np.random.default_rng(seed + 1)
        self.signs = (prng.integers(0, 2, (B, self.nc), dtype=np.int8) * 2 - 1).astype(np.float32)
        self.B = B

    def delta(self, d):
        """d: per-item difference (method - reference), 0/1/-1. Returns micro/macro point, lo, hi in points."""
        cs = np.bincount(self.cl, weights=d, minlength=self.nc)
        tot, n, macro = 0.0, 0.0, []
        for s, (c, idx, nsum) in self.strata.items():
            ss = cs[c][idx].sum(1)
            tot = tot + ss
            n = n + nsum
            macro.append(ss / nsum)
        micro_b = tot / n
        macro_b = np.mean(macro, axis=0)
        subs = list(self.strata)
        pt_macro = np.mean([cs[self.strata[s][0]].sum() / self.cl_n[self.strata[s][0]].sum() for s in subs])
        pct = lambda a: (100 * float(np.percentile(a, 2.5)), 100 * float(np.percentile(a, 97.5)))  # noqa: E731
        lo, hi = pct(micro_b)
        mlo, mhi = pct(macro_b)
        return {"delta": 100 * float(d.mean()), "lo": lo, "hi": hi, "delta_macro": 100 * float(pt_macro),
                "lo_macro": mlo, "hi_macro": mhi}

    def perm_p(self, d):
        cs = np.bincount(self.cl, weights=d, minlength=self.nc).astype(np.float32)
        obs = abs(float(cs.sum()))
        null = np.abs(self.signs @ cs)
        return float((1 + np.sum(null >= obs - 1e-6)) / (self.B + 1))


def mcnemar_p(ca, cb):
    from scipy.stats import binomtest
    b = int(np.sum(ca & ~cb))
    c = int(np.sum(~ca & cb))
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)


def balanced_letter(pred, y):
    """Mean over gold letters A-D of per-letter accuracy (gold E-J excluded)."""
    v = [np.mean(pred[y == L] == L) for L in range(4) if np.any(y == L)]
    return float(np.mean(v)) if v else float("nan")


def ece15(prob_max, correct):
    if prob_max is None:
        return float("nan")
    bins = np.minimum((prob_max * 15).astype(int), 14)
    e = 0.0
    for b in range(15):
        m = bins == b
        if m.any():
            e += m.mean() * abs(correct[m].mean() - prob_max[m].mean())
    return float(e)


def holm(pvals):
    """dict key -> p  ->  dict key -> Holm-adjusted p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


KNOW_SUBSETS = sorted(s for s, g in C.SUBSET_GROUP.items() if g == "KNOW")   # D-KNOW slice (5 subsets)
SLICE_REFS = ["b0_zeroshot", "cbstar", "b12_artifact_plus"]
TAGS = {"b0_zeroshot": "B0", "cbstar": "CBstar", "b7_artifact": "B7", "b12_artifact_plus": "B12",
        "m5_lora_noaug": "M5noaug", "m5_lora_lm": "M5lm"}


def score_model(model, ev, preds, kinds, extra_masks=None, B=B_BOOT, slices=None):
    """ev: eval table (uids, subset, y, group, ...); preds: name -> (pred[N] int (-1 = no answer) or None rows,
    prob_max[N] or None, covered bool[N]). slices: {name: bool[N]} item slices (e.g. D-KNOW 'know') that get
    acc and Delta vs B0 / CB* / B12 with their own cluster-bootstrap CI and permutation p (row keys
    '<slice>_n', '<slice>_acc', '<slice>_d_<TAG>', '<slice>_lo_<TAG>', '<slice>_hi_<TAG>', '<slice>_perm_p_<TAG>').
    Returns (rows, per_subset rows, details)."""
    y = ev["y"]
    subsets = np.array(ev["subset"])
    boots = {}

    def boot_for(mask):
        key = mask.tobytes()
        if key not in boots:
            ix = np.where(mask)[0]
            boots[key] = (ix, Boot([ev["subset"][i] for i in ix], [ev["group"][i] for i in ix], B=B))
        return boots[key]

    rows, per_sub, details = [], [], {}
    for name, (pred, pmax, cov) in preds.items():
        ix, bt = boot_for(cov)
        corr = (pred[ix] == y[ix])
        r = {"model": model, "method": name, "kind": kinds.get(name, "method"), "items": "ALL" if cov.all() else
             ("TESTSUB" if extra_masks is not None and "testsub" in extra_masks and
              np.array_equal(cov, extra_masks["testsub"]) else f"subset{int(cov.sum())}"),
             "n": int(cov.sum()), "cost": COST.get(name.split("__")[0], "?"),
             "acc": 100 * float(corr.mean()),
             "acc_macro": 100 * float(np.mean([corr[subsets[ix] == s].mean() for s in sorted(set(subsets[ix]))])),
             "bal_letter_acc": 100 * balanced_letter(pred[ix], y[ix]),
             "ece": ece15(None if pmax is None else pmax[ix], corr.astype(float)),
             "pred_hist": np.bincount(np.clip(pred[ix], 0, K - 1), minlength=K)[:4].tolist(),
             "unanswered": int(np.sum(pred[ix] < 0))}
        extra_refs = ["m5_lora_noaug", "m5_lora_lm"] if name == "m5_lora" else []   # M5 decomposition (6.3)
        for ref in REFS + extra_refs:
            if ref not in preds or ref == name:
                continue
            rp = preds[ref][0]
            cr = (rp[ix] == y[ix])
            d = corr.astype(float) - cr.astype(float)
            st = bt.delta(d)
            tag = TAGS[ref]
            r[f"d_{tag}"] = st["delta"]; r[f"lo_{tag}"] = st["lo"]; r[f"hi_{tag}"] = st["hi"]
            r[f"dmacro_{tag}"] = st["delta_macro"]; r[f"lomacro_{tag}"] = st["lo_macro"]
            r[f"himacro_{tag}"] = st["hi_macro"]
            r[f"perm_p_{tag}"] = bt.perm_p(d)
            r[f"mcnemar_p_{tag}"] = mcnemar_p(corr, cr)
            if ref == "b0_zeroshot":
                r["bal_letter_d_B0"] = r["bal_letter_acc"] - 100 * balanced_letter(rp[ix], y[ix])
                gains, pos = {}, 0
                for s in sorted(set(subsets[ix])):
                    m = subsets[ix] == s
                    gains[s] = float(d[m].sum())
                    pos += int(d[m].sum() > 0)
                tot = float(d.sum())
                r["n_subsets_pos"] = pos
                r["max_subset_gain_share"] = (max(gains.values()) / tot) if tot > 0 else float("nan")
                r["concentration_flag"] = bool(tot > 0 and max(gains.values()) / tot > 0.7)
        for sname, smask in (slices or {}).items():
            mm = cov & smask
            if not mm.any():
                continue
            ixs, bts = boot_for(mm)
            cs_ = pred[ixs] == y[ixs]
            r[f"{sname}_n"] = int(mm.sum())
            r[f"{sname}_acc"] = 100 * float(cs_.mean())
            for ref in SLICE_REFS:
                if ref not in preds or ref == name:
                    continue
                d = cs_.astype(float) - (preds[ref][0][ixs] == y[ixs]).astype(float)
                st = bts.delta(d)
                tag = TAGS[ref]
                r[f"{sname}_d_{tag}"] = st["delta"]
                r[f"{sname}_lo_{tag}"] = st["lo"]
                r[f"{sname}_hi_{tag}"] = st["hi"]
                r[f"{sname}_perm_p_{tag}"] = bts.perm_p(d)
        rows.append(r)
        # per-subset
        b0p = preds["b0_zeroshot"][0] if "b0_zeroshot" in preds else None
        for s in sorted(set(subsets[ix])):
            m = ix[subsets[ix] == s]
            row = {"model": model, "method": name, "subset": s, "n": int(len(m)),
                   "acc": 100 * float(np.mean(pred[m] == y[m]))}
            if b0p is not None:
                row["acc_B0"] = 100 * float(np.mean(b0p[m] == y[m]))
                row["d_B0"] = row["acc"] - row["acc_B0"]
            per_sub.append(row)
        # breakdowns
        det = {}
        if b0p is not None and extra_masks:
            for mname, mk in extra_masks.items():
                if mname == "testsub":
                    continue
                if mk.dtype == bool:
                    mm = mk & cov
                    if mm.sum() > 0:
                        det[mname] = {"n": int(mm.sum()), "acc": 100 * float(np.mean(pred[mm] == y[mm])),
                                      "d_B0": 100 * float(np.mean((pred[mm] == y[mm]).astype(float) -
                                                                  (b0p[mm] == y[mm])))}
                else:  # integer strata (quartile / decile)
                    det[mname] = {}
                    for q in sorted(set(mk[cov].tolist())):
                        mm = (mk == q) & cov
                        det[mname][str(q)] = {"n": int(mm.sum()), "d_B0": 100 * float(np.mean(
                            (pred[mm] == y[mm]).astype(float) - (b0p[mm] == y[mm])))}
        if name == "m5_lora_noexec":   # held-out subset: judged only on execution_prediction items (section 5)
            mex = cov & (subsets == "execution_prediction")
            if mex.any():
                ixe, bte = boot_for(mex)
                ce = pred[ixe] == y[ixe]
                det["heldout_execution_prediction"] = {"n": int(mex.sum()), "acc": 100 * float(ce.mean())}
                for ref in ("b0_zeroshot", "cbstar", "m5_lora"):
                    if ref in preds:
                        d = ce.astype(float) - (preds[ref][0][ixe] == y[ixe]).astype(float)
                        st = bte.delta(d)
                        det["heldout_execution_prediction"][f"vs_{ref}"] = {
                            "d": st["delta"], "lo": st["lo"], "hi": st["hi"], "perm_p": bte.perm_p(d)}
        details[name] = det
    return rows, per_sub, details


RULE_KEYS = ["pt>=4", "CI>0&p_holm<.05", "CI_vs_CB*>0", "balanced_letter", "CI_vs_B12>0"]


def know_endpoint(results_by_model):
    """D-KNOW secondary endpoint (pre-registered 2026-12-15): Delta vs B0 and vs B12 (95% cluster-bootstrap CI) on
    the 5 knowledge subsets only, per model and method (whitespace/format-artifact-light slice; not part of the success rule) plus the audit sensitivity slices."""
    out = {}
    for model, rows in results_by_model.items():
        for r in rows:
            if "know_n" not in r:
                continue
            e = {}
            # know = D-KNOW; know_ndf = D-KNOW x near_dup_free_v1b (sensitivity, audit 2026-12-15); ndf / nofim =
            # near_dup_free_v1b and FIM-excluded slices (sensitivity)
            for sl in ("know", "know_ndf", "ndf", "nofim"):
                if f"{sl}_n" not in r:
                    continue
                d = {"n": r[f"{sl}_n"], "acc": r[f"{sl}_acc"]}
                for tag in ("B0", "CBstar", "B12"):
                    if f"{sl}_d_{tag}" in r:
                        d[f"d_{tag}"] = r[f"{sl}_d_{tag}"]
                        d[f"ci_{tag}"] = [r[f"{sl}_lo_{tag}"], r[f"{sl}_hi_{tag}"]]
                        d[f"perm_p_{tag}"] = r[f"{sl}_perm_p_{tag}"]
                if sl == "know":
                    e.update(d)
                else:
                    e[sl] = d
            out.setdefault(model, {})[r["method"]] = e
    return {"subsets": KNOW_SUBSETS, "per_model": out}


def success_rule(results_by_model, holm_p):
    """Pre-registered rule (section 6.2) per method across the 3 models, plus the D-B12 co-primary condition
    (2026-12-15, before any TEST number): on every model the 95% CI lower bound of Delta vs B12 must be > 0."""
    out = {}
    methods = set()
    for rows in results_by_model.values():
        methods |= {r["method"] for r in rows if r["kind"] == "method"}
    for m in sorted(methods):
        per = {}
        for model, rows in results_by_model.items():
            r = next((x for x in rows if x["method"] == m), None)
            if r is None or "d_B0" not in r:
                per[model] = None
                continue
            c1 = r["d_B0"] >= 4.0
            c2 = r["lo_B0"] > 0 and holm_p.get((model, m), r["perm_p_B0"]) < 0.05
            c3 = r.get("lo_CBstar", float("nan")) > 0
            c4 = r["bal_letter_d_B0"] >= 0.5 * r["d_B0"]
            c5 = r.get("lo_B12", float("nan")) > 0     # D-B12 (2026-12-15): must also beat B0 + artifact features
            ai = r["d_B0"] >= 5.0 and r["lo_B0"] >= 2.0
            per[model] = {"pt>=4": bool(c1), "CI>0&p_holm<.05": bool(c2), "CI_vs_CB*>0": bool(c3),
                          "balanced_letter": bool(c4), "CI_vs_B12>0": bool(c5), "ai_venue": bool(ai)}
        allm = [per.get(mm) for mm in ALL_MODELS]
        ok = all(p is not None and all(v for k, v in p.items() if k != "ai_venue") for p in allm)
        out[m] = {"per_model": per, "success": bool(ok),
                  "ai_venue": bool(all(p is not None and p["ai_venue"] for p in allm)),
                  "label": "primary" if m in PRIMARY else "secondary"}
    return out


# ============================================================================================ nested method providers
CACHE_VERSION = "v2-2026-12-15"   # bump to invalidate cached OOF (v2: per-outer-fold M2 PCA, M3 stacking inputs)


_REAL_GOLD = os.path.realpath(os.path.join(C.RES, "gold_test.json"))


def _is_test_gold(file):
    if not isinstance(file, (str, bytes, os.PathLike)):
        return False
    f = os.fsdecode(file)
    if os.path.basename(f) == "gold_test.json" or os.path.realpath(f) == _REAL_GOLD:
        return True
    try:   # a hard link / copy-by-link under another name: same inode as the real file
        st, rt = os.stat(f), os.stat(_REAL_GOLD)
        return (st.st_ino, st.st_dev) == (rt.st_ino, rt.st_dev)
    except OSError:
        return False


def _guard_test_gold():
    """dev / gate modes must never open gold_test.json: builtins.open, io.open, os.open (and so pathlib, numpy and
    pandas readers built on them) raise in this process (and forked workers) for any path whose basename is
    gold_test.json, whose realpath is the real file, or that shares its inode; on top of the explicit asserts on
    what is loaded. (Audit 2026-12-15: the first version patched builtins.open only.)"""
    import builtins
    import io
    if getattr(builtins.open, "_boost_guard", False):
        return
    real_open, real_os_open = builtins.open, os.open

    def guarded(file, *a, **k):
        if _is_test_gold(file):
            raise PermissionError("evaluate.py --dev/--gate must never open gold_test.json")
        return real_open(file, *a, **k)

    def guarded_os(path, *a, **k):
        if _is_test_gold(path):
            raise PermissionError("evaluate.py --dev/--gate must never open gold_test.json")
        return real_os_open(path, *a, **k)
    guarded._boost_guard = True
    builtins.open = guarded
    io.open = guarded
    os.open = guarded_os
    try:   # numpy.genfromtxt / loadtxt / DataSource keep their own reference to io.open
        from numpy.lib import _datasource as _ds
        if _ds._file_openers._file_openers.get(None) is real_open:
            _ds._file_openers._file_openers[None] = guarded
    except Exception:   # noqa: BLE001 -- other numpy versions: the explicit asserts still hold
        pass


def _remap(f):
    return np.unique(np.asarray(f), return_inverse=True)[1].astype(np.int64)


def nested_m1(D, folds, inner_fn, jobs):
    """Nested M1 (m1_probe_ans primitives). For each outer fold the registered grid is selected by grouped CV on
    the outer training items only (inner_fn(uids) -> inner fold ids), the chosen cfg is refit on the outer training
    items and scores the outer held-out fold. Also returns the M3 stacking input stack[o] (o = outer fold): inner-OOF
    log-probs on the outer training rows and the renormalised mean of the inner-fold models on the outer held-out
    rows (the full-run convention: oof_logp on TRAIN, test_logp_foldavg on TEST)."""
    import m1_probe_ans as M1
    uids = list(D["uids"])
    f = M1.load_feats(D)
    y = np.asarray(D["gold"]).astype(int)
    n_opt = np.asarray(D["n_opt"]).astype(np.int64)
    ks = sorted(set(folds.tolist()))
    logp = np.full((len(y), K), -np.inf, dtype=np.float32)
    stack = np.full((len(ks), len(y), K), -np.inf, dtype=np.float32)
    chosen = []
    for o, k in enumerate(ks):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        ftr, fva = M1.take(f, tr), M1.take(f, va)
        icv = M1.CV(ftr, y[tr], inner_fn([uids[i] for i in tr]), log=lambda *a: None)
        ib, _, _ = M1.select(icv, log=lambda *a: None, n_jobs=jobs)
        chosen.append(M1.cfg_name(ib["cfg"]))
        st = M1.fit(ftr, y[tr], ib["cfg"])
        logp[va] = M1.predict_logp(st, fva)
        oof, states = icv.oof(ib["cfg"])
        fa = np.mean([M1.predict_logp(s_, fva) for s_ in states], axis=0)
        stack[o, tr] = oof
        stack[o, va] = C.masked_log_softmax(np.nan_to_num(fa, neginf=-1e9), n_opt[va])
        log(f"  m1 outer fold {k}: {chosen[-1]} inner acc {ib['acc']:.3f}")
    return logp, {"chosen_per_fold": chosen}, stack


_M2CTX = None


def _m2_task(t):
    """(cfg, train idx, [eval idx, ...]) -> [log-probs on each eval index set]; single-threaded worker."""
    import m2_probe_opt as M2
    import torch
    torch.set_num_threads(1)
    cfg, tr, evs = t
    z, ptr, n_opt, ll, y = _M2CTX
    rows = lambda ix: np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in ix])  # noqa: E731
    phi_tr = M2.make_phi(z[rows(tr)], n_opt[tr], cfg["S"])
    mdl = M2.train_scorer(phi_tr, n_opt[tr], ll[tr], y[tr], cfg["kind"], cfg["wd"], threads=1)
    return [M2.score_scorer(mdl, M2.make_phi(z[rows(e)], n_opt[e], cfg["S"]), n_opt[e], ll[e]) for e in evs]


def nested_m2(D, folds, inner_fn, jobs):
    """Nested M2 (m2_probe_opt primitives). Per outer fold: PCA-512 fitted on the option rows of the outer TRAINING
    items only (label-free; as in the full run, where PCA sees TRAIN_X rows and never the scored items), the
    registered grid (linear over S x wd + grid-edge, then MLP on the best S) selected by inner grouped CV on the
    outer training items, refit on all outer training items -> outer held-out fold. Returns the M3 stacking input
    like nested_m1."""
    import multiprocessing as mp
    import m2_probe_opt as M2
    global _M2CTX
    uids = list(D["uids"])
    M2.check_view(D)
    y = np.asarray(D["gold"]).astype(np.int64)
    n_opt = np.asarray(D["n_opt"]).astype(np.int64)
    ptr = np.asarray(D["opt_ptr"], dtype=np.int64)
    H = np.asarray(D["h_opt"])
    ll = np.asarray(D["letter_logp"])
    rows = lambda ix: np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in ix])  # noqa: E731
    S_list = [[l] for l in range(6)] + [[1, 2, 3], [0, 1, 2, 3, 4, 5]]
    ks = sorted(set(folds.tolist()))
    out = np.full((len(y), K), -np.inf, dtype=np.float32)
    stack = np.full((len(ks), len(y), K), -np.inf, dtype=np.float32)
    chosen = []
    for o, k in enumerate(ks):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        inner = _remap(inner_fn([uids[i] for i in tr]))
        nk = int(inner.max()) + 1
        _M2CTX = (M2.PCAZ().fit(H[rows(tr)]).transform(H), ptr, n_opt, ll, y)
        pool = mp.get_context("fork").Pool(jobs)   # forked after _M2CTX is set, so workers see this fold's PCA

        def cv_many(cfgs):
            tasks = [(c, tr[inner != j], [tr[inner == j]]) for c in cfgs for j in range(nk)]
            res = pool.map(_m2_task, tasks, chunksize=1)
            rowsout = []
            for ci, c in enumerate(cfgs):
                lp = np.full((len(tr), K), -np.inf, dtype=np.float32)
                for j in range(nk):
                    lp[inner == j] = res[ci * nk + j][0]
                rowsout.append({**c, "cv_acc": acc_of(lp, y[tr]),
                                "cv_ce": float(-np.mean(lp[np.arange(len(tr)), y[tr]]))})
            return rowsout

        def stage(Ss, kind):
            best = M2.select(cv_many([{"S": S, "kind": kind, "wd": wd} for S in Ss for wd in M2.WD_GRID]))
            lo, hi = min(M2.WD_GRID), max(M2.WD_GRID)
            for _ in range(2):
                if best["wd"] <= lo + 1e-15:
                    lo = new = lo / 10
                elif best["wd"] >= hi - 1e-15:
                    hi = new = hi * 10
                else:
                    break
                best = M2.select([best, cv_many([{"S": best["S"], "kind": kind, "wd": new}])[0]])
            return best

        try:
            bl = stage(S_list, "linear")
            bm = stage([bl["S"]], "mlp")
            best = M2.select([bl, bm])
            cfg = {"S": best["S"], "kind": best["kind"], "wd": best["wd"]}
            chosen.append(M2.cfg_key(cfg))
            tasks = [(cfg, tr, [va])] + [(cfg, tr[inner != j], [tr[inner == j], va]) for j in range(nk)]
            res = pool.map(_m2_task, tasks, chunksize=1)
        finally:
            pool.close()
            pool.join()
        out[va] = res[0][0]
        fa = []
        for j in range(nk):
            stack[o, tr[inner == j]] = res[1 + j][0]
            fa.append(res[1 + j][1])
        stack[o, va] = C.masked_log_softmax(np.nan_to_num(np.mean(fa, axis=0), neginf=-1e9), n_opt[va])
        log(f"  m2 outer fold {k}: {chosen[-1]} inner acc {best['cv_acc']:.3f}")
    _M2CTX = None
    return out, {"chosen_per_fold": chosen, "pca": "per outer fold, outer-training option rows only"}, stack


M3_GATE_NOTE = ("M3 restricted to the direct view = the registered compute fallback m3_stack_norot: f1 (B0 letter "
                "log-prob), f5 (nested M1), f6 (nested M2), f7 (subset group x letter) and f1/f5/f6 x group "
                "interactions; f2/f3 (rotation mean/std) and f4 (PriDe) need the rot view and are absent. f5/f6 on the "
                "outer training rows are inner-OOF predictions and on the outer held-out rows the inner-fold-model "
                "average; L2 by inner grouped CV.")


def nested_m3_norot(T, folds, inner, stacks):
    """M3 (direct view only) per outer fold from the nested M1/M2 stacking inputs (see M3_GATE_NOTE)."""
    out = np.full((len(T["uids"]), K), -np.inf)
    l2s = []
    feats = sorted(stacks)
    spec = dict(cont=["f1"] + feats, f7=True, inter=True)
    for o, k in enumerate(sorted(set(folds.tolist()))):
        tr, va = np.where(folds != k)[0], np.where(folds == k)[0]
        TR, TE = sub(T, tr), sub(T, va)

        def blocks(T_, ix):
            b = {"f1": M3.clip_lp(b0_logp(T_), T_["n_opt"])}
            for fn in feats:
                b[fn] = M3.clip_lp(stacks[fn][o][ix], T_["n_opt"])
            return b
        Ftr, Fte = _cl_feats(TR, blocks(TR, tr)), _cl_feats(TE, blocks(TE, va))
        l2, _, _, _ = M3.select_l2(lambda kk: Ftr, TR["y"], inner(TR), spec)
        st = M3.fit(Ftr, TR["y"], dict(spec=spec, l2=l2))
        _, p = M3.predict(st, Fte)
        out[va] = np.log(np.clip(p, 1e-300, None))
        l2s.append(l2)
    return out, {"features": ["f1"] + feats + ["f7", "inter"], "l2_per_fold": l2s, "note": M3_GATE_NOTE}


def dev_view(model, view):
    import torch
    p = os.path.join(C.RES, "dev", model, "train", f"{view}_trainx_nps40.pt")
    if not os.path.exists(p):
        return None
    V = torch.load(p, weights_only=False)
    return dict(zip(V["uids"], C.masked_log_softmax(np.where(np.isfinite(V["letter_logp"]), V["letter_logp"],
                                                                -np.inf), V["n_opt"])))


def dev_m5(model, uids):
    """qwen05 CPU LoRA dev runs (lora_train items of folds 1-4 -> scored on the dev items); fixed ckpt_100."""
    root = os.path.join(C.RES, "dev", model, "m5_cpu")
    srcs = {"m5_lora": "n1024/aug", "m5_lora_noaug": "n1024/noaug", "m5_lora_lm": "lm"}
    out = {}
    for m, d in srcs.items():
        p = os.path.join(root, d, "dev_logp_ckpt_100.npz")
        if os.path.exists(p):
            z = np.load(p)
            mp_ = dict(zip([str(u) for u in z["uids"]], z["logp"]))
            if all(u in mp_ for u in uids):
                out[m] = (np.stack([mp_[u] for u in uids]), {"src": p, "n_train": 512 if d == "lm" else 1024})
    return out


# ============================================================================================ DEV / GATE driver
def kind_of(n):
    if "__" in n:
        return "ablation"
    if n.startswith(("b", "cb")):
        return "baseline"
    return "control" if n.startswith("m5_lora_") else "method"


def run_cv(args, gate):
    """--dev: 317 dev items (fold 0 only), outer = regrouped 5 folds, inner = regrouped 4 folds.
    --gate (D-GATE): full TRAIN_X direct features, outer = the 5 split folds of split_v1.json, inner = the 4 split
    folds of the outer training items. Neither mode reads TEST features or gold_test.json."""
    import torch
    _guard_test_gold()
    items = C.load_split()["items"]
    gold_train = json.load(open(os.path.join(C.RES, "gold_train.json")))
    if gate:
        outdir = args.outdir or (os.path.join(C.RES, "dev", "gate_filetest") if args.gate_file
                                 else os.path.join(C.RES, "gate"))
    else:
        outdir = args.outdir or os.path.join(C.RES, "dev", "eval_dev")
    os.makedirs(outdir, exist_ok=True)
    all_rows, all_sub, all_det, all_preds, info, skipped = {}, [], {}, [], {}, []
    for model in args.models:
        t0 = time.time()
        if gate:
            path = args.gate_file.format(model=model) if args.gate_file else C.view_path(model, "direct", "trainx")
        else:
            path = os.path.join(C.RES, "dev", model, "train", "direct_trainx_nps40.pt")
        if not os.path.exists(path):
            if gate:
                log(f"[{model}] SKIP: {path} does not exist yet")
                skipped.append(model)
                continue
            raise FileNotFoundError(path)
        if gate and not args.gate_file:
            D = C.load_view(model, "direct", "trainx")   # asserts uid order == TRAIN_X split order, TEST gold == -1
        else:
            D = torch.load(path, weights_only=False)
        uids = list(D["uids"])
        g = np.asarray(D["gold"])
        # leakage guards: TRAIN_X items only (so no TEST item and no TEST label can be present); every label equals
        # gold_train.json; any TEST uid would have to carry gold -1 (blinding)
        assert all(g[i] == -1 for i, u in enumerate(uids) if items[u]["part"] == "test"), "TEST gold must be -1"
        assert all(items[u]["train_x"] and items[u]["part"] == "train" for u in uids), "items must be TRAIN_X"
        assert all(int(gold_train[u]) == int(g[i]) for i, u in enumerate(uids)), "gold != gold_train.json"
        T = make_table(D)
        assert (T["y"] >= 0).all()
        T["group"] = C.item_groups(uids)
        fold_note = None
        if gate and len(set(C.cv_folds(uids).tolist())) == 5:
            folds = C.cv_folds(uids)
            inner = lambda TT: C.cv_folds(TT["uids"])  # noqa: E731
            fold_note = "outer = split_v1 folds 0-4; inner = the 4 split folds of each outer training set"
        else:
            assert not gate or args.gate_file, "gate: full TRAIN_X must span the 5 split folds"
            folds = C.regroup_folds(uids, k=5, seed=0)
            inner = lambda TT: C.regroup_folds(TT["uids"], k=4, seed=1)  # noqa: E731
            fold_note = ("outer = regroup_folds(k=5, seed=0), inner = regroup_folds(k=4, seed=1)" +
                         (" [CODE TEST via --gate_file on a single-split-fold file]" if gate else ""))
        inner_u = lambda us: inner({"uids": us})  # noqa: E731
        ctx = {}
        ch, qs = option_texts(uids, with_questions=True)
        b5 = b5_blocks([ch[u] for u in uids], T["n_opt"])
        ctx["b5"], ctx["b5_pos"] = b5, {u: i for i, u in enumerate(uids)}
        ctx["opt_fmt"], ctx["opt_txt"] = opt_static([ch[u] for u in uids], T["n_opt"], [qs[u] for u in uids])
        cands = ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs"]
        cf_paths = ([C.view_path(model, "cf", "all")] if gate else
                    [os.path.join(C.RES, "dev", model, "train", "cf_all.pt"),
                     os.path.join(C.RES, "dev", model, "smoke", "cf_all.pt")])
        for cfp in cf_paths:
            if os.path.exists(cfp):
                ctx["cf"] = load_cf(cfp)
                cands.append("b2iii_contextual")
                break
        names = ["b0_zeroshot", "b1_prior", "b2i_batchcal", "b2ii_biasvs"] + \
            (["b2iii_contextual"] if "cf" in ctx else []) + ["b5_choicesonly", "b7_artifact", "b11_textprior",
                                                         "b12_artifact_plus"]
        logps, minfo = {}, {}
        for n in names:
            logps[n] = cv_oof(FITTERS[n], T, folds, inner, ctx)
        # CB*: nested selection inside each outer training fold
        cb = np.full((len(uids), K), -np.inf)
        cb_choice = []
        for k in sorted(set(folds.tolist())):
            tr, te = np.where(folds != k)[0], np.where(folds == k)[0]
            lp, inf = fit_cbstar(sub(T, tr), sub(T, te), inner, ctx, cands)
            cb[te] = lp
            cb_choice.append(inf["chosen"])
        logps["cbstar"] = cb
        minfo["cbstar"] = {"candidates": cands, "chosen_per_fold": cb_choice}
        minfo["b11_textprior"] = {"features": B11_CONT}
        log(f"[{model}] baselines done ({time.time() - t0:.0f}s); CB* per fold {cb_choice}")
        # methods (cached OOF)
        cache = os.path.join(outdir, "cache", model) if gate else os.path.join(C.RES, "dev", model, "eval_cache")
        os.makedirs(cache, exist_ok=True)
        sig = f"{os.path.getsize(path)}:{D['meta'].get('created')}:{CACHE_VERSION}:{'gate' if gate else 'dev'}"
        stacks = {}

        def cached(name, fn):
            p = os.path.join(cache, f"{name}.npz")
            if os.path.exists(p) and not args.recompute:
                z = np.load(p, allow_pickle=True)
                if str(z["sig"]) == sig and list(z["uids"]) == uids and np.array_equal(z["folds"], folds):
                    return z["logp"], json.loads(str(z["info"])), (z["stack"] if "stack" in z.files else None)
            t = time.time()
            r = fn()
            lp, inf, stk = (r + (None,))[:3]
            inf["runtime_s"] = time.time() - t
            extra = {} if stk is None else {"stack": stk}
            np.savez(p, uids=np.array(uids), folds=folds, logp=lp, sig=sig, info=json.dumps(inf, default=str), **extra)
            return lp, inf, stk

        m3p = "m3_stack__abl_f1f7inter" if gate else "m3_stack"
        logps[m3p], minfo[m3p], _ = cached(
            "m3_stack_proxy", lambda: (cv_oof(fit_m3dev, T, folds, inner, ctx),
                                       {"note": "f1 + f7 + f1 x group (letter-bias stack, no M1/M2/rot inputs)"}))
        if "m1" in args.methods:
            logps["m1_probe_ans"], minfo["m1_probe_ans"], stacks["f5"] = cached(
                "m1_probe_ans", lambda: nested_m1(D, folds, inner_u, args.jobs))
            log(f"[{model}] m1 done ({time.time() - t0:.0f}s)")
        if "m2" in args.methods:
            logps["m2_probe_opt"], minfo["m2_probe_opt"], stacks["f6"] = cached(
                "m2_probe_opt", lambda: nested_m2(D, folds, inner_u, args.jobs))
            log(f"[{model}] m2 done ({time.time() - t0:.0f}s)")
        stacks = {k: v for k, v in stacks.items() if v is not None}
        if gate and stacks:
            logps["m3_stack_norot"], minfo["m3_stack_norot"] = nested_m3_norot(T, folds, inner, stacks)
            log(f"[{model}] m3_stack_norot done ({time.time() - t0:.0f}s)")
        if not gate:
            for view, name in (("knn", "m4_knn_icl"), ("knnrand", "b6_randdemo")):
                mp_ = dev_view(model, view)
                if mp_ is not None and all(u in mp_ for u in uids):
                    logps[name] = np.stack([mp_[u] for u in uids])
                    minfo[name] = {"src": f"{view}_trainx_nps40.pt", "note": "no trainable parameters"}
            for m, (lp, inf) in dev_m5(model, uids).items():
                logps[m], minfo[m] = lp, inf
        del D
        # score
        preds, kinds = {}, {}
        for n, lp in logps.items():
            lp = np.asarray(lp, dtype=np.float64)
            preds[n] = (np.argmax(lp, 1), np.exp(lp.max(1)), np.ones(len(uids), bool))
            kinds[n] = kind_of(n)
        know = np.array([s in KNOW_SUBSETS for s in T["subset"]])
        fim = np.array([s == "fill_in_the_middle" for s in T["subset"]])
        rows, per_sub, det = score_model(model, T, preds, kinds, B=args.boot, slices={"know": know, "nofim": ~fim})
        all_rows[model] = rows
        all_sub += per_sub
        all_det[model] = det
        info[model] = {"n": len(uids), "n_know": int(know.sum()), "file": path, "folds": fold_note,
                       "method_info": minfo, "runtime_s": time.time() - t0}
        for i, u in enumerate(uids):
            r = {"model": model, "uid": u, "subset": T["subset"][i], "group": T["group"][i], "fold": int(folds[i]),
                 "gold": LET[T["y"][i]]}
            for n, (p, _, _) in preds.items():
                r[n] = LET[p[i]]
            all_preds.append(r)
        log(f"[{model}] scored ({time.time() - t0:.0f}s)")
    if not all_rows:
        log("nothing to evaluate (no feature file found)" + (f"; skipped {skipped}" if skipped else ""))
        return
    pv = {(m, r["method"]): r["perm_p_B0"] for m, rows in all_rows.items() for r in rows
          if r["method"] in PRIMARY and "perm_p_B0" in r}
    hp = holm(pv)
    for m, rows in all_rows.items():
        for r in rows:
            if (m, r["method"]) in hp:
                r["perm_p_B0_holm"] = hp[(m, r["method"])]
    rule = success_rule(all_rows, hp)
    kn = know_endpoint(all_rows)
    extra = {"mode": "gate" if gate else "dev", "info": info, "details": all_det, "success_rule_preview": rule,
             "know_endpoint": kn, "boot": args.boot, "skipped_models": skipped,
             "gate_file": args.gate_file if gate else None}
    if not gate:
        extra["success_rule"] = rule   # report.py --dev reads this key (preview only)
    write_outputs(outdir, all_rows, all_sub, all_preds, extra)
    if gate:
        write_gate_md(outdir, all_rows, info, rule, skipped, args)
    print_table(all_rows, mode="gate" if gate else "dev")


def _ci(r, pre, tag):
    k = f"{pre}d_{tag}"
    return "" if k not in r else f"{r[k]:+.1f} [{r[f'{pre}lo_{tag}']:+.1f}, {r[f'{pre}hi_{tag}']:+.1f}]"


def write_gate_md(outdir, all_rows, info, rule, skipped, args):
    """results/boost/gate/gate.md: the D-GATE train-only table (no TEST item or label was used)."""
    L = ["# D-GATE: train-only gate on full TRAIN_X direct features" +
         (" (CODE TEST on --gate_file, not a gate result)" if args.gate_file else ""), "",
         f"Created {time.strftime('%F %T')} by `boost/evaluate.py --gate`"
         + (f" --gate_file {args.gate_file}" if args.gate_file else "") + ". TEST features and gold_test.json "
         "were not read (open() of gold_test.json is blocked in this mode; every loaded uid is TRAIN_X and its label "
         "equals gold_train.json).", "",
         "Nested CV: every baseline and method is re-fit inside each outer training set, with hyperparameters chosen "
         "by an inner grouped CV on that training set only. Deltas are accuracy points (method - reference) on the "
         "same items with a paired cluster bootstrap 95% CI (near-duplicate groups within subset strata, "
         f"{args.boot} resamples). KNOW = the 5 knowledge subsets ({', '.join(KNOW_SUBSETS)}).", "",
         "Methods: B0, B1, B2-i, B2-ii (B2-iii only if `cf_all.pt` exists), CB* (nested selection among those), B5, "
         "B7, B11, B12, M1 (nested), M2 (nested), M3 restricted to the direct view (`m3_stack_norot`), and the "
         "letter-bias stack `m3_stack__abl_f1f7inter` as an ablation. Not in the gate: B3/B4 and M3 f2-f4 (need "
         "the rot view), M4/B6 (knn views), M5 (LoRA), TESTSUB-only baselines.", "", M3_GATE_NOTE, ""]
    if skipped:
        L += [f"Skipped (direct_trainx.pt not written yet): {', '.join(skipped)}", ""]
    for m, rows in all_rows.items():
        inf = info[m]
        L += [f"## {m} (n = {inf['n']}, KNOW n = {inf['n_know']}; {inf['folds']}; {inf['runtime_s'] / 60:.1f} min)",
              "", "| method | kind | acc | Δ vs B0 [95% CI] | Δ vs CB* [95% CI] | Δ vs B12 [95% CI] | KNOW acc | "
              "KNOW Δ vs B0 | KNOW Δ vs CB* | KNOW Δ vs B12 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: ({"method": 0, "ablation": 1}.get(r["kind"], 2), r["method"])):
            L.append(f"| {r['method']} | {r['kind']} | {r['acc']:.1f} | {_ci(r, '', 'B0')} | {_ci(r, '', 'CBstar')} | "
                     f"{_ci(r, '', 'B12')} | {r.get('know_acc', float('nan')):.1f} | {_ci(r, 'know_', 'B0')} | "
                     f"{_ci(r, 'know_', 'CBstar')} | {_ci(r, 'know_', 'B12')} |")
        mi = inf["method_info"]
        L += ["", f"- CB* per outer fold: {mi['cbstar']['chosen_per_fold']}"]
        for meth in ("m1_probe_ans", "m2_probe_opt", "m3_stack_norot"):
            if meth in mi:
                v = mi[meth]
                L.append(f"- {meth}: " + "; ".join(f"{k}={v[k]}" for k in ("chosen_per_fold", "features",
                                                                           "l2_per_fold", "runtime_s") if k in v))
        L.append("")
    L += ["## Success-rule preview on TRAIN (not the TEST rule; incl. D-B12)", "",
          "| method | all models pass | per model: " + " / ".join(RULE_KEYS) + " |", "|---|---|---|"]
    for meth, v in sorted(rule.items()):
        pm = "; ".join(f"{m}: " + ("n/a" if p is None else "/".join("Y" if p[k] else "n" for k in RULE_KEYS))
                       for m, p in v["per_model"].items())
        L.append(f"| {meth} | {'YES' if v['success'] else 'no'} | {pm} |")
    L += ["", "A model missing from the gate counts as n/a, so no method can pass the preview until all three "
          "models are in."]
    with open(os.path.join(outdir, "gate.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    log(f"wrote {outdir}/gate.md")


def load_cf(p):
    import torch
    V = torch.load(p, weights_only=False)
    out = {}
    for s in sorted(set(V["subset"])):
        ix = [i for i, x in enumerate(V["subset"]) if x == s]
        pr = np.exp(C.masked_log_softmax(np.asarray(V["letter_logp"])[ix][:, :4], np.full(len(ix), 4)))
        out[s] = pr.mean(0)
    return out


# ============================================================================================ FULL driver
# Append-only mirror of eval_log.jsonl OUTSIDE results/ (audit 2026-12-15): deleting results/boost/eval_log.jsonl
# does not remove the record that TEST gold was opened.
EVAL_LOG_MIRROR = os.path.join(C.ROOT, ".boost_eval_log_mirror.jsonl")


def _full_preflight(args):
    """FULL mode opens gold_test.json (the one-shot TEST look). Refuse unless everything the protocol requires is in
    place (audit 2026-12-15): explicit --final_test, the user's frozen marker, the D-GATE report, all three models,
    every pre-registered preds file listed in the marker, and no earlier gold_opened event (in the log or its
    mirror) unless --rerun_reason is given. Returns the parsed marker."""
    problems = []
    if not args.final_test:
        problems.append("--final_test not given")
    mk = os.path.join(C.RES, "PROTOCOL_FROZEN.json")
    marker = None
    if not os.path.exists(mk):
        problems.append(f"{mk} missing (written by the user when the protocol is frozen: "
                        '{"frozen_by": ..., "date": ..., "required_preds": [method names]})')
    else:
        marker = json.load(open(mk))
        for k in ("frozen_by", "date", "required_preds"):
            if k not in marker:
                problems.append(f"PROTOCOL_FROZEN.json lacks '{k}'")
    if not os.path.exists(os.path.join(C.RES, "gate", "gate.md")):
        problems.append("results/boost/gate/gate.md missing (D-GATE must run first)")
    if os.path.realpath(C.RES) == os.path.realpath(os.path.join(C.ROOT, "results", "boost")) and \
            sorted(args.models) != sorted(ALL_MODELS):
        problems.append(f"--models must be all of {ALL_MODELS} (TEST is scored once, jointly)")
    if not os.path.exists(os.path.join(C.RES, "test_leak_v1b.json")):
        problems.append("results/boost/test_leak_v1b.json missing (run boost/leak_v1b.py)")
    for model in args.models:
        for v, part in (("direct", "trainx"), ("direct", "test")):
            if not os.path.exists(C.view_path(model, v, part)):
                problems.append(f"{C.view_path(model, v, part)} missing")
        for m in (marker or {}).get("required_preds", []):
            if not os.path.exists(os.path.join(C.RES, model, "preds", f"{m}.npz")):
                problems.append(f"{model}/preds/{m}.npz missing")
    prev = []
    for lp in (os.path.join(C.RES, "eval_log.jsonl"), EVAL_LOG_MIRROR):
        if os.path.exists(lp):
            prev += [json.loads(x) for x in open(lp) if x.strip()]
    if any(r.get("event") in ("gold_opened", "test_scored") for r in prev) and not args.rerun_reason:
        problems.append("TEST gold was already opened (eval_log.jsonl or its mirror); pass --rerun_reason to re-score")
    if problems:
        raise SystemExit("evaluate.py FULL mode refused (gold_test.json NOT opened):\n  - " + "\n  - ".join(problems))
    return marker


def run_full(args):
    import torch
    marker = _full_preflight(args)
    out = C.RES
    logp_path = os.path.join(out, "eval_log.jsonl")

    def elog(rec):
        rec["time"] = time.strftime("%F %T")
        line = json.dumps(rec, default=str) + "\n"
        for lp in (logp_path, EVAL_LOG_MIRROR):
            with open(lp, "a") as f:
                f.write(line)
                f.flush()
                os.fsync(f.fileno())

    items = C.load_split()["items"]
    all_rows, all_sub, all_det, all_preds, info = {}, [], {}, [], {}
    evals = {}
    ev_len = {}
    input_shas = {}
    # ---------------- phase 1: everything that needs no TEST gold --------------------------------------
    for model in args.models:
        t0 = time.time()
        Dtr = C.load_view(model, "direct", "trainx")
        TR = make_table(Dtr)
        del Dtr
        Dte = C.load_view(model, "direct", "test")
        assert (np.asarray(Dte["gold"]) == -1).all()
        TE = make_table(Dte)
        test_meta = Dte["meta"]
        del Dte
        TR["group"], TE["group"] = C.item_groups(TR["uids"]), C.item_groups(TE["uids"])
        inner = lambda TT: C.cv_folds(TT["uids"])  # noqa: E731
        ctx = {}
        ch, qs = option_texts(TR["uids"] + TE["uids"], with_questions=True)
        allu = TR["uids"] + TE["uids"]
        ctx["b5"] = b5_blocks([ch[u] for u in allu], np.concatenate([TR["n_opt"], TE["n_opt"]]))
        ctx["b5_pos"] = {u: i for i, u in enumerate(allu)}
        ctx["opt_fmt"], ctx["opt_txt"] = opt_static([ch[u] for u in allu], np.concatenate([TR["n_opt"], TE["n_opt"]]),
                                                    [qs[u] for u in allu])
        ev_len[model] = np.array([[len(str(c)) for c in ch[u][:K]] + [0] * (K - len(ch[u][:K])) for u in TE["uids"]],
                                 dtype=np.float64)
        cands = ["b0_zeroshot", "b2i_batchcal", "b2ii_biasvs"]
        cfp = C.view_path(model, "cf", "all")
        if os.path.exists(cfp):
            ctx["cf"] = load_cf(cfp)
            cands.append("b2iii_contextual")
        if os.path.exists(C.view_path(model, "rot", "rotsub")):
            R = C.load_view(model, "rot", "rotsub")
            ctx["rot"] = {k: np.asarray(R[k]) for k in ("rot_logp", "rot_logp_disp", "n_opt")}
            ctx["rot"]["uids"] = list(R["uids"])
            cands.append("b4_pride")
        logps, minfo = {}, {}
        names = ["b0_zeroshot", "b1_prior", "b2i_batchcal", "b2ii_biasvs"] + \
            [c for c in ("b2iii_contextual", "b4_pride") if c in cands] + ["b5_choicesonly", "b7_artifact",
                                                                            "b11_textprior", "b12_artifact_plus"]
        for n in names:
            logps[n] = FITTERS[n](TR, TE, inner, ctx)
        logps["cbstar"], cbinfo = fit_cbstar(TR, TE, inner, ctx, cands)
        minfo["cbstar"] = cbinfo
        elog({"event": "cbstar_selected", "model": model, **cbinfo})
        log(f"[{model}] CB* = {cbinfo['chosen']} (TRAIN_X CV {cbinfo['cv_acc']})")
        if os.path.exists(C.view_path(model, "rot", "test")):
            Rt = C.load_view(model, "rot", "test")
            assert list(Rt["uids"]) == TE["uids"]
            f2, _ = M3.rot_feats(Rt["rot_logp"], TE["n_opt"])
            logps["b3_permavg"] = C.masked_log_softmax(np.where(M3.valid_mask(TE["n_opt"]), f2, -np.inf),
                                                       TE["n_opt"]).astype(np.float64)
        # TESTSUB-only baselines (pred, prob or None) keyed by uid
        tsub = {}
        p = C.view_path(model, "official", "testsub")
        if os.path.exists(p):
            V = C.load_view(model, "official", "testsub")
            tsub["b0r_official"] = dict(zip(V["uids"], np.asarray(V["pred_regex"]).astype(int)))
        p = C.view_path(model, "cloze", "testsub")
        if os.path.exists(p):
            V = C.load_view(model, "cloze", "testsub")
            sc = np.asarray(V["cloze_sum"], np.float64) / np.maximum(np.asarray(V["cloze_ntok"], np.float64), 1)
            sc = np.where(M3.valid_mask(V["n_opt"]), sc, -np.inf)
            tsub["b8_cloze"] = dict(zip(V["uids"], sc.argmax(1)))
        for view, name in (("choicesonly", "b10_choicesprompt"), ("knnrand", "b6_randdemo"), ("kshot", "b9_kshot")):
            p = C.view_path(model, view, "testsub")
            if os.path.exists(p):
                V = C.load_view(model, view, "testsub")
                lp = np.where(np.isfinite(V["letter_logp"]), V["letter_logp"], -np.inf)
                tsub[name] = dict(zip(V["uids"], C.masked_log_softmax(lp, V["n_opt"]).argmax(1)))
        # method preds files
        mfiles = sorted(glob.glob(os.path.join(C.RES, model, "preds", "*.npz")))
        sha = {}
        teset = set(TE["uids"])
        for f in mfiles:
            name = os.path.basename(f)[:-4]
            z = np.load(f)
            u = [str(x) for x in z["uids"]]
            sha[name] = C.sha256_file(f)
            if set(u) == teset:
                mp_ = dict(zip(u, z["logp"]))
                logps[name] = np.stack([mp_[x] for x in TE["uids"]]).astype(np.float64)
            elif u and all(items.get(x, {}).get("testsub") for x in u):
                tsub[name] = dict(zip(u, np.asarray(z["logp"]).argmax(1)))
            else:
                log(f"[{model}] SKIP {f}: covers {len(u)} uids, not TEST/TESTSUB")
            mj = f[:-4] + ".json"
            if os.path.exists(mj):
                minfo[name] = {k: v for k, v in json.load(open(mj)).items() if not isinstance(v, (dict, list))}
        for f in sorted(glob.glob(os.path.join(C.RES, model, "*", "*.pt"))):   # every feature file of the model
            sha["feat:" + os.path.relpath(f, C.RES)] = C.sha256_file(f)
        inputs_sig = hashlib.sha256(json.dumps(sha, sort_keys=True).encode()).hexdigest()
        evals[model] = (TE, logps, tsub, minfo, inputs_sig, test_meta, t0)
        input_shas[model] = sha
    # ---------------- phase 2: open gold_test.json and score ------------------------------------------
    # log (fsync'd, mirrored outside results/) BEFORE the open, so a crash after it still leaves a trace
    code = {os.path.relpath(f, C.ROOT): C.sha256_file(f) for f in
            [os.path.abspath(__file__), os.path.join(HERE, "common.py")] + sorted(glob.glob(os.path.join(HERE, "methods", "*.py")))}
    elog({"event": "gold_opened", "models": list(evals), "rerun_reason": args.rerun_reason, "code_sha256": code,
          "input_sha256": input_shas, "protocol_frozen": marker,
          "test_leak_v1b_sha256": C.sha256_file(os.path.join(C.RES, "test_leak_v1b.json"))})
    gold = json.load(open(os.path.join(C.RES, "gold_test.json")))
    leak = json.load(open(os.path.join(C.RES, "test_leak_v1b.json")))["items"]
    for model, (TE, logps, tsub, minfo, sig, test_meta, t0) in evals.items():
        TE["y"] = np.array([int(gold[u]) if not isinstance(gold[u], str) else LET.index(gold[u])
                            for u in TE["uids"]], dtype=np.int64)
        N = len(TE["uids"])
        ts_mask = np.array([items[u]["testsub"] for u in TE["uids"]])
        masks = {"testsub": ts_mask,
                 # v1b (audit 2026-12-15): TF-IDF cos < 0.8 AND exact 5-shingle Jaccard < 0.8 AND question not
                 # identical (modulo whitespace) to a TRAIN question
                 "near_dup_free": np.array([bool(leak[u]["near_dup_free_v1b"]) for u in TE["uids"]]),
                 "near_dup_free_v1": np.array([bool(leak[u]["near_dup_free"]) for u in TE["uids"]]),
                 "leak_decile": np.array([int(leak[u]["leak_decile"]) for u in TE["uids"]])}
        if "mink20" in TE:
            q = np.quantile(TE["mink20"], [0.25, 0.5, 0.75])
            masks["mink20_quartile"] = np.searchsorted(q, TE["mink20"])
        preds, kinds = {}, {}
        for n, lp in logps.items():
            preds[n] = (np.argmax(lp, 1), np.exp(np.max(lp, 1)), np.ones(N, bool))
        for n, mp_ in tsub.items():
            pr = np.array([int(mp_[u]) if u in mp_ else -1 for u in TE["uids"]])
            preds[n] = (pr, None, ts_mask.copy())
        for n in preds:
            kinds[n] = "ablation" if "__" in n else ("baseline" if n.startswith(("b", "cb")) else
                                                         ("control" if n.startswith("m5_lora_") else "method"))
        # artifact diagnostics (protocol 6.3): items where B5 / B12 is wrong, items whose shortest option is not gold
        for bn, mn in (("b5_choicesonly", "b5_wrong"), ("b12_artifact_plus", "b12_wrong")):
            if bn in preds:
                masks[mn] = preds[bn][0] != TE["y"]
        sh = np.where(M3.valid_mask(TE["n_opt"]), ev_len[model], np.inf).argmin(1)
        masks["shortest_not_gold"] = sh != TE["y"]
        know = np.array([s_ in KNOW_SUBSETS for s_ in TE["subset"]])   # D-KNOW secondary endpoint slice
        ndf = masks["near_dup_free"]
        fim = np.array([s_ == "fill_in_the_middle" for s_ in TE["subset"]])
        # pre-registered 2026-12-15 (audit, before any TEST number): ndf = near_dup_free_v1b slice (M4/M5 claims are
        # also reported there), know_ndf = D-KNOW x near_dup_free, nofim = FIM-excluded view (FIM gold line in the
        # question), each with Delta vs B0 / CB* / B12 and cluster-bootstrap CIs
        rows, per_sub, det = score_model(model, TE, preds, kinds, extra_masks=masks, B=args.boot,
                                         slices={"know": know, "know_ndf": know & ndf, "ndf": ndf, "nofim": ~fim})
        # test-max sensitivity reference (section 2): chosen ON TEST, upward-biased, reported only
        tm = [r for r in rows if r["method"] in ("b1_prior", "b2i_batchcal", "b2ii_biasvs", "b2iii_contextual",
                                                "b3_permavg", "b4_pride", "b7_artifact") and r["items"] == "ALL"]
        if tm:
            best = max(tm, key=lambda r: r["acc"])
            det["_test_max_sensitivity"] = {"method": best["method"], "acc": best["acc"],
                                            "d_vs_testmax": {r["method"]: r["acc"] - best["acc"] for r in rows
                                                             if r["kind"] == "method" and r["items"] == "ALL"}}
        all_rows[model], all_det[model] = rows, det
        all_sub += per_sub
        info[model] = {"n_test": N, "inputs_sig": sig, "method_info": minfo, "test_feature_meta": test_meta,
                       "mmlu_cs": mmlu_cs(model)}
        for i, u in enumerate(TE["uids"]):
            r = {"model": model, "uid": u, "subset": TE["subset"][i], "group": TE["group"][i],
                 "gold": LET[TE["y"][i]], "testsub": bool(ts_mask[i]), "near_dup_free": bool(masks["near_dup_free"][i])}
            for n, (p, _, cov) in preds.items():
                r[n] = LET[p[i]] if cov[i] and p[i] >= 0 else ""
            all_preds.append(r)
        elog({"event": "test_scored", "model": model, "inputs_sig": sig, "rerun_reason": args.rerun_reason,
              "methods": sorted(preds)})
        log(f"[{model}] scored ({time.time() - t0:.0f}s)")
    pv = {(m, r["method"]): r["perm_p_B0"] for m, rows in all_rows.items() for r in rows
          if r["method"] in PRIMARY and "perm_p_B0" in r}
    hp = holm(pv)
    for m, rows in all_rows.items():
        for r in rows:
            if (m, r["method"]) in hp:
                r["perm_p_B0_holm"] = hp[(m, r["method"])]
    rule = success_rule(all_rows, hp)
    write_outputs(out, all_rows, all_sub, all_preds, {"mode": "full", "info": info, "details": all_det,
                                                      "success_rule": rule, "know_endpoint": know_endpoint(all_rows),
                                                      "boot": args.boot})
    print_table(all_rows, mode="full")


def mmlu_cs(model):
    """External check: B0 vs every preds_mmlu_cs/*.npz (item bootstrap)."""
    import torch
    p0 = C.view_path(model, "direct", "mmlu_cs")
    gp = os.path.join(C.RES, "gold_mmlu_cs.json")
    files = sorted(glob.glob(os.path.join(C.RES, model, "preds_mmlu_cs", "*.npz")))
    if not (os.path.exists(p0) and os.path.exists(gp)):
        return None
    g = json.load(open(gp))
    V = torch.load(p0, weights_only=False)
    uids = list(V["uids"])
    y = np.array([g[u] for u in uids])
    c0 = np.argmax(np.where(np.isfinite(V["letter_logp"]), V["letter_logp"], -np.inf), 1) == y
    res = {"n": len(uids), "b0_acc": 100 * float(c0.mean())}
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(uids), (B_BOOT, len(uids)))
    for f in files:
        z = np.load(f)
        mp_ = dict(zip([str(u) for u in z["uids"]], z["logp"]))
        if not all(u in mp_ for u in uids):
            continue
        c = np.argmax(np.stack([mp_[u] for u in uids]), 1) == y
        d = c.astype(float) - c0
        bd = d[idx].mean(1)
        res[os.path.basename(f)[:-4]] = {"acc": 100 * float(c.mean()), "d_B0": 100 * float(d.mean()),
                                         "lo": 100 * float(np.percentile(bd, 2.5)),
                                         "hi": 100 * float(np.percentile(bd, 97.5))}
    return res


# ============================================================================================ outputs
def write_outputs(outdir, all_rows, all_sub, all_preds, extra):
    import csv
    os.makedirs(outdir, exist_ok=True)

    def wcsv(p, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    rows = [r for m in all_rows for r in all_rows[m]]
    wcsv(os.path.join(outdir, "summary.csv"), rows)
    wcsv(os.path.join(outdir, "per_subset.csv"), all_sub)
    wcsv(os.path.join(outdir, "predictions.csv"), all_preds)
    res = {"created": time.strftime("%F %T"), "split_sha256": C.sha256_file(C.SPLIT_PATH), "summary": rows,
           "per_subset": all_sub, **extra}
    with open(os.path.join(outdir, "eval_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"wrote {outdir}/{{summary.csv, per_subset.csv, predictions.csv, eval_results.json}}")


def print_table(all_rows, mode):
    hdr = f"{'model':7s} {'method':24s} {'kind':8s} {'n':>5s} {'acc':>6s} {'macro':>6s} {'balL':>6s} " \
          f"{'dB0 [95% CI]':>22s} {'p_perm':>7s} {'dCB* [95% CI]':>22s} {'dB7':>6s} {'dB12 [95% CI]':>22s} " \
          f"{'KNOW dB0 [95% CI]':>22s} {'KNOW dB12 [95% CI]':>22s}"
    print({"dev": "DEV (nested 5-fold grouped CV on TRAIN_X fold-0 dev items)",
           "gate": "GATE (nested CV on TRAIN_X; train only)", "full": "TEST"}[mode] + "\n" + hdr)
    for m, rows in all_rows.items():
        for r in sorted(rows, key=lambda r: (r["kind"] != "baseline", r["method"])):
            f = lambda t, p="": (f"{r[p + 'd_' + t]:+5.1f} [{r[p + 'lo_' + t]:+5.1f},{r[p + 'hi_' + t]:+5.1f}]"  # noqa: E731
                                 if p + "d_" + t in r else "")
            print(f"{m:7s} {r['method']:24s} {r['kind']:8s} {r['n']:5d} {r['acc']:6.1f} {r['acc_macro']:6.1f} "
                  f"{r['bal_letter_acc']:6.1f} {f('B0'):>22s} {r.get('perm_p_B0', float('nan')):7.4f} "
                  f"{f('CBstar'):>22s} {r.get('d_B7', float('nan')):+6.1f} {f('B12'):>22s} "
                  f"{f('B0', 'know_'):>22s} {f('B12', 'know_'):>22s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="nested grouped CV on the train-only dev features")
    ap.add_argument("--gate", action="store_true",
                    help="D-GATE: nested CV over the 5 split folds on full TRAIN_X direct features (train only)")
    ap.add_argument("--gate_file", default=None,
                    help="gate: read this file instead of <model>/base/direct_trainx.pt ('{model}' is substituted); "
                         "for code tests on the dev files; output goes to results/boost/dev/gate_filetest/")
    ap.add_argument("--outdir", default=None, help="dev/gate: output directory override")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS)
    ap.add_argument("--methods", nargs="+", default=["m1", "m2"],
                    help="dev/gate: which expensive nested methods to run ('none' for baselines only)")
    ap.add_argument("--jobs", type=int, default=24)
    ap.add_argument("--boot", type=int, default=B_BOOT)
    ap.add_argument("--recompute", action="store_true", help="dev/gate: ignore cached method OOF")
    ap.add_argument("--rerun_reason", default=None, help="full: required to re-score TEST after any earlier open")
    ap.add_argument("--final_test", action="store_true",
                    help="FULL mode (opens gold_test.json ONCE): required explicitly, plus results/boost/"
                         "PROTOCOL_FROZEN.json and results/boost/gate/gate.md")
    a = ap.parse_args()
    if not (a.dev or a.gate or a.final_test):
        ap.print_usage()
        raise SystemExit("choose --dev, --gate or --final_test (the last scores TEST once; see the docstring)")
    if a.final_test and (a.dev or a.gate):
        ap.error("--final_test excludes --dev / --gate")
    if a.dev and a.gate:
        ap.error("--dev and --gate are exclusive")
    if a.gate_file and not a.gate:
        ap.error("--gate_file needs --gate")
    if a.dev or a.gate:
        run_cv(a, gate=a.gate)
    else:
        run_full(a)


if __name__ == "__main__":
    main()
