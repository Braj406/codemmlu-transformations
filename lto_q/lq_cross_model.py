"""Across-model summary of the LTO DEV tests (results/lto_q/LTO_PREREG_P2.json "across_models_summary_rule").
CPU only, reads reports only (no data, no DEV / TEST access).

  python lto_q/lq_cross_model.py                         # -> results/lto_q/dev_test_summary/summary.{md,json}
  python lto_q/lq_cross_model.py --out <scratch> [--report qwen05=<path/report.json> ...]   # smoke

Inputs: qwen15 = P1 report results/lto_q/dev_test/report.json; qwen05 / qwen3 = P2 reports
results/lto_q/dev_test_<m>/report.json. A missing report is marked MISSING; a non-official (smoke / partial) report is
marked NOT_OFFICIAL and does not count. Rule (verbatim from the prereg): the method is said to 'hold across models'
only if all three are GO; otherwise the summary states exactly which sizes pass (GO). No re-runs or recipe changes.
If an earlier summary exists with different content it is kept as summary.<timestamp>.{json,md} (never lost).
"""
import argparse, json, os, sys, time

REPO = "/home/diversity_project/codemmlu"
sys.path.insert(0, os.path.join(REPO, "lto_q"))
import lq_models as LM   # noqa: E402

RES = LM.RES
OUT = os.path.join(RES, "dev_test_summary")
ORDER = ["qwen05", "qwen15", "qwen3"]
PREREG_OF = {"qwen05": "P2", "qwen15": "P1", "qwen3": "P2"}


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt(c, pct=True, signed=False):
    if c is None:
        return "-"
    m = 100 if pct else 1
    f = ("%+.1f" if signed else "%.1f") if pct else ("%+.3f" if signed else "%.3f")
    try:
        return f"{f % (m * c[0])} [{f % (m * c[1])}, {f % (m * c[2])}]"
    except (TypeError, IndexError):
        return "-"


def summarise(model, path):
    pr = PREREG_OF[model]
    ent = {"model": model, "llm": LM.LONG[model], "prereg": pr, "report": os.path.relpath(path, REPO)}
    if not os.path.exists(path):
        ent["status"] = "MISSING"
        return ent
    R = json.load(open(path))
    ent["report_sha256"] = sha256_file(path)
    prereg_now = sha256_file(LM.PREREG[pr])
    ent["prereg_sha256_matches"] = R["prereg"]["sha256"] == prereg_now
    ent["integrity_ok"] = not R["integrity"]["problems"]
    ent["frozen_before_dev_generation"] = R["integrity"]["frozen_before_dev_generation"]
    ent["official"] = bool(R.get("official"))
    ok = ent["official"] and ent["prereg_sha256_matches"] and ent["integrity_ok"] and ent["frozen_before_dev_generation"]
    ent["status"] = "OK" if ok else "NOT_OFFICIAL"
    ent["verdict"] = R["verdict"]
    ent["verdict_reason"] = R["verdict_reason"]
    prim, ctl, fm = LM.primary(model), LM.control(model), f"{model}_e_full_mean_lrm_lrmtrain1500_v1"
    S, B, D = R["scorers"], R["baselines"], R["data"]
    if ent["verdict"] == "STOPPED":
        return ent
    ent.update(n_q=R["n_q"], n_samples=R["n_samples"], n_mixed_q=D["n_mixed_q"], acc=D["acc_ci"],
               primary_within_auc=S[prim]["within_auc"], primary_select=S[prim]["select"],
               primary_select_minus_mv=S[prim]["select_minus_mv"], majority_vote=B["majority_vote"],
               random=B["random"], oracle=B["oracle"], b0_direct=B["b0_direct"],
               primary_select_minus_b0_point=S[prim]["select"][0] - B["b0_direct"][0],
               control_within_auc=S[ctl]["within_auc"],
               primary_minus_control_within_auc_point=S[prim]["within_auc"][0] - S[ctl]["within_auc"][0],
               primary_minus_control_within_auc=R["control_check"].get("primary_minus_control_within_auc"),
               full_mean_within_auc=S[fm]["within_auc"], full_mean_select_minus_mv=S[fm]["select_minus_mv"],
               conf_within_auc=S["conf"]["within_auc"], conf_select_minus_mv=S["conf"]["select_minus_mv"],
               leak_free=R["leak_check"]["leak_free"])
    return ent


def apply_rule(ents):
    counted = {e["model"]: e for e in ents if e["status"] == "OK"}
    go = [m for m in ORDER if m in counted and counted[m]["verdict"] == "GO"]
    missing = [e["model"] for e in ents if e["status"] != "OK"]
    holds = len(go) == 3
    if holds:
        txt = "The method HOLDS ACROSS MODELS: all three sizes (0.5B, 1.5B, 3B) are GO."
    else:
        parts = [f"Does NOT (yet) hold across models: GO for {', '.join(go) if go else 'none'}"]
        others = [f"{e['model']} {e.get('verdict', '-') if e['status'] == 'OK' else e['status']}" for e in ents
                  if e["model"] not in go]
        parts.append("; not GO: " + ", ".join(others))
        if missing:
            parts.append(f" (incomplete: {', '.join(missing)} missing / not official - the claim cannot be made yet)")
        txt = "".join(parts) + "."
    return {"holds_across_models": holds, "go_models": go, "not_counted": missing, "statement": txt}


def render(J):
    L = ["# LTO DEV tests across model sizes (variant e, k=4, frozen readout/lrm classifiers)", "",
         f"**{J['rule_result']['statement']}**", "",
         f"Rule (`{J['prereg_p2']['path']}`, across_models_summary_rule): {J['rule_text']}", "",
         "| | " + " | ".join(f"{e['model']} ({e['llm']})" for e in J["models"]) + " |",
         "|---|" + "---|" * len(J["models"])]

    def row(label, f):
        L.append(f"| {label} | " + " | ".join(f(e) if e["status"] != "MISSING" and "primary_within_auc" in e
                                              else (e["status"] if e["status"] != "OK" or "verdict" not in e
                                                    else e["verdict"]) for e in J["models"]) + " |")
    L.append("| status / prereg | " + " | ".join(f"{e['status']} / {e['prereg']}" for e in J["models"]) + " |")
    L.append("| **verdict** | " + " | ".join(f"**{e.get('verdict', '-')}**" for e in J["models"]) + " |")
    row("DEV questions (mixed)", lambda e: f"{e['n_q']} ({e['n_mixed_q']})")
    row("sample accuracy %", lambda e: fmt(e["acc"]))
    row("**primary within-q AUC**", lambda e: fmt(e["primary_within_auc"], False))
    row("**selection - MV pts**", lambda e: fmt(e["primary_select_minus_mv"], True, True))
    row("selection %", lambda e: fmt(e["primary_select"]))
    row("majority vote %", lambda e: fmt(e["majority_vote"]))
    row("random pick %", lambda e: fmt(e["random"]))
    row("oracle %", lambda e: fmt(e["oracle"]))
    row("B0 direct %", lambda e: fmt(e["b0_direct"]))
    row("selection - B0 direct pts (point)", lambda e: "%+.1f" % (100 * e["primary_select_minus_b0_point"]))
    row("shuffled-label reference within-q AUC", lambda e: fmt(e["control_within_auc"], False))
    row("primary - reference within-q AUC", lambda e: fmt(e["primary_minus_control_within_auc"], False, True)
        if e.get("primary_minus_control_within_auc") else "%+.3f (point)" % e["primary_minus_control_within_auc_point"])
    row("full_mean/lrm (original LTO latent) within-q AUC", lambda e: fmt(e["full_mean_within_auc"], False))
    row("full_mean/lrm selection - MV pts", lambda e: fmt(e["full_mean_select_minus_mv"], True, True))
    row("conf (no latent) within-q AUC", lambda e: fmt(e["conf_within_auc"], False))
    row("leak free", lambda e: str(e["leak_free"]))
    L += ["", "Brackets: 95% question-level bootstrap CI (B = 2000) from each model's report. Only the primary "
          "(readout/lrm) row and the selection - MV row decide a model's verdict; everything else is exploratory. The "
          "shuffled-label model is a between-question-only reference (P2 control_interpretation_note), not a 0.5 "
          "control. qwen15 is the P1 result (unchanged); qwen05 / qwen3 are P2.", "", "Reports:"]
    for e in J["models"]:
        L.append(f"- {e['model']}: `{e['report']}` " + (f"sha256 `{e['report_sha256'][:16]}...`" if e.get("report_sha256")
                                                        else "(missing)")
                 + (f" - {e['verdict_reason']}" if e.get("verdict_reason") else ""))
    L += ["", f"Generated {J['created']} by lto_q/lq_cross_model.py."]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--report", action="append", default=[], help="model=path override (smoke only)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    paths = {m: os.path.join(LM.paths(m, PREREG_OF[m])["dev_out"], "report.json") for m in ORDER}
    for kv in a.report:
        m, p = kv.split("=", 1)
        assert m in paths, m
        paths[m] = os.path.abspath(p)
    if a.report:
        assert out != OUT and not out.startswith(os.path.abspath(RES)), "--report overrides need a scratch --out"
    p2 = json.load(open(LM.PREREG["P2"]))
    ents = [summarise(m, paths[m]) for m in ORDER]
    J = {"created": time.strftime("%F %T %Z"),
         "prereg_p2": {"path": os.path.relpath(LM.PREREG["P2"], REPO), "sha256": sha256_file(LM.PREREG["P2"])},
         "rule_text": p2["across_models_summary_rule"], "models": ents, "rule_result": apply_rule(ents),
         "code_sha256": {os.path.relpath(p, REPO): sha256_file(p) for p in (os.path.abspath(__file__), LM.__file__)}}
    md = render(J)
    os.makedirs(out, exist_ok=True)
    jp, mp = os.path.join(out, "summary.json"), os.path.join(out, "summary.md")
    if os.path.exists(jp):
        old = json.load(open(jp))
        same = {k: v for k, v in old.items() if k != "created"} == json.loads(json.dumps(
            {k: v for k, v in J.items() if k != "created"}, default=float))
        if not same:
            ts = time.strftime("%Y%m%d_%H%M%S")
            os.rename(jp, os.path.join(out, f"summary.{ts}.json"))
            if os.path.exists(mp):
                os.rename(mp, os.path.join(out, f"summary.{ts}.md"))
    json.dump(J, open(jp + ".tmp", "w"), indent=1, default=float)
    os.replace(jp + ".tmp", jp)
    open(mp + ".tmp", "w").write(md)
    os.replace(mp + ".tmp", mp)
    print(md)


if __name__ == "__main__":
    main()
