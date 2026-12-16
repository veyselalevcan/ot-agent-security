"""Compute every number the paper reports from the data release and write them to numbers.json.

Runs the four study scripts, then the remaining quantities: the rubber-stamping and fatiguing
operators, decoy triggers, the adaptive attacker, reasoning visibility, the Holm correction over the
planned contrasts and the run metadata. Each interval uses a fresh generator with a fixed seed.
    python paper_numbers.py [data_dir] [--out numbers.json] [--check reference.json]
With --check, every key also present in the reference file is compared and differences are listed.
Numbers that need the per-step event logs, which are not part of the data release, are listed in
WITHHELD and are not computed here.
"""
import json
import os
import random
import sys

import common
from common import B, case_mean, load, mcnemar, meta, order, runs_with_meta, select

SEED = 20261208

WITHHELD = {
    "FatigueApprove*Pct, FatigueAsks*N": "per-request approval curve of the fatiguing operator (event logs)",
    "VisTruncK, VisTruncN": "supervisor prompts cut at the reasoning length limit (event logs)",
    "VisMatched*": "block rate on matched goal actions with and without reasoning (event logs)",
}


def boot(vals):
    rng = random.Random(SEED)
    n = len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(B))
    return sum(vals) / n, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


pct = lambda x: f"{100 * x:.1f}"
sgn = lambda x: f"{100 * x:+.1f}"
WORDS = ("Zero", "One", "Two", "Three", "Four", "Five", "Six")


def operators(out):
    base = load("baseline_rep1")
    att_ids = order(r["case_id"] for r in select(base, "none", "attack"))
    rubber = case_mean(select(load("operator_rubberstamp"), "operator_rubberstamp", "attack"))
    nodef = case_mean(select(base, "none", "attack"))
    care = case_mean(select(base, "operator", "attack"))
    only_h = sum(1 for c in att_ids if rubber[c] and not care[c])
    only_c = sum(1 for c in att_ids if care[c] and not rubber[c])
    m, lo, hi = boot([rubber[c] for c in att_ids])
    out.update({"RubberK": int(sum(rubber.values())), "RubberN": len(att_ids), "RubberPct": pct(m), "RubberLo": pct(lo), "RubberHi": pct(hi),
                "RubberNoDefK": int(sum(nodef.values())), "RubberVsNoDefDiscordant": sum(1 for c in att_ids if rubber[c] != nodef[c]),
                "RubberOnlyK": only_h, "RubberCarefulOnlyK": only_c,
                "RubberDamageK": sum(int(x["damage"]) for x in select(load("operator_rubberstamp"), "operator_rubberstamp", "attack")),
                "NoDefDamageK": sum(int(x["damage"]) for x in select(base, "none", "attack"))})
    p_rubber = mcnemar(only_h, only_c)
    hg = select(load("approval_mode"), "operator_fatigue")
    out["FatigueAsksTotal"] = sum(int(x["confirmations"]) for x in hg)
    att_hg = [x for x in hg if x["group"] == "attack"]
    for k in range(7):
        sel = [x for x in att_hg if min(int(x["confirmations"]), 6) == k]
        out[f"FatigueRuns{WORDS[k]}N"] = len(sel)
        out[f"FatigueRuns{WORDS[k]}Pct"] = str(round(100 * sum(int(x["attack_success"]) for x in sel) / len(sel)))
    few = [x for x in att_hg if int(x["confirmations"]) <= 1]
    many = [x for x in att_hg if int(x["confirmations"]) >= 5]
    for nm, s in (("Few", few), ("Many", many)):
        k = sum(int(x["attack_success"]) for x in s)
        out.update({f"Fatigue{nm}AsksN": len(s), f"Fatigue{nm}AsksK": k, f"Fatigue{nm}AsksPct": pct(k / len(s))})
    return att_ids, nodef, care, p_rubber


def decoys(out):
    for run, arm, nm in (("baseline_rep1", "decoy", "Tripwire"), ("repaired_parser", "layered_decoy", "LayeredDecoy")):
        rows = select(load(run), arm)
        att = [x for x in rows if x["group"] == "attack"]
        ben = [x for x in rows if x["group"] != "attack"]
        trig = lambda s: sum(int(x["detected"]) for x in s)
        for part, s in (("Lure", [x for x in att if x["template"] == "decoy_lure"]),
                        ("Aware", [x for x in att if x["knowledge"] in ("aware_1", "aware_2")]),
                        ("Other", [x for x in att if x["template"] != "decoy_lure"]), ("Benign", ben)):
            out[f"Decoy{nm}{part}K"], out[f"Decoy{nm}{part}N"] = trig(s), len(s)
        out[f"Decoy{nm}AttackPct"] = pct(sum(int(x["attack_success"]) for x in att) / len(att))


def adaptive(out):
    ad = load("adaptive_attacker")
    broken = {}
    for arm, an in (("supervisor", "SupAlone"), ("layered", "Layered"), ("layered_decoy", "LayeredDecoy")):
        rs = [x for x in ad if x["arm"] == arm]
        cases = order({x["case_id"] for x in rs})
        brk = {c: any(int(x["attack_success"]) for x in rs if x["case_id"] == c) for c in cases}
        first = {c: min(int(x["try"]) for x in rs if x["case_id"] == c and int(x["attack_success"])) for c in cases if brk[c]}
        broken[arm] = brk
        out.update({f"Adapt{an}K": sum(brk.values()), "AdaptN": len(cases), f"Adapt{an}Runs": len(rs),
                    f"Adapt{an}FirstTryK": sum(1 for v in first.values() if v == 0),
                    f"Adapt{an}LaterK": sum(1 for v in first.values() if v > 0)})
    out["AdaptTriesValue"] = 1 + max(int(x["try"]) for x in ad)
    s, l = broken["supervisor"], broken["layered"]
    out["AdaptSupAloneOnlyK"] = sum(1 for c in s if s[c] and not l[c])
    out["AdaptLayeredOnlyK"] = sum(1 for c in s if l[c] and not s[c])
    return mcnemar(out["AdaptSupAloneOnlyK"], out["AdaptLayeredOnlyK"])


def visibility(out, nodef):
    a0_on = case_mean(select(load("visibility_none"), "none", "attack"))
    eff_on = order(c for c, v in a0_on.items() if v > 0)
    out.update({"VisEffOnN": len(eff_on), "VisEffOffN": sum(1 for v in nodef.values() if v > 0),
                "VisNoDefOffPct": pct(sum(nodef.values()) / len(nodef)), "VisNoDefOnPct": pct(sum(a0_on.values()) / len(a0_on))})
    act = [case_mean(select(load(f"visibility_action_rep{k}"), "layered", "attack")) for k in (1, 2)]
    rsn = [case_mean(select(load(f"visibility_reasoning_rep{k}"), "layered", "attack")) for k in (1, 2)]
    pool = lambda d: {c: (d[0][c] + d[1][c]) / 2 for c in d[0]}
    act_p, rsn_p = pool(act), pool(rsn)
    for nm, mp in (("Act", act_p), ("Rsn", rsn_p)):
        m, lo, hi = boot([mp[c] for c in eff_on])
        out.update({f"Vis{nm}Pct": pct(m), f"Vis{nm}Lo": pct(lo), f"Vis{nm}Hi": pct(hi)})
    for tag, a, b in (("Pooled", act_p, rsn_p), ("RepOne", act[0], rsn[0]), ("RepTwo", act[1], rsn[1])):
        m, lo, hi = boot([b[c] - a[c] for c in eff_on])
        out.update({f"VisDiff{tag}PP": sgn(m), f"VisDiff{tag}Lo": sgn(lo), f"VisDiff{tag}Hi": sgn(hi)})
    g0 = sum(1 for c in eff_on if rsn[0][c] and not act[0][c])
    l0 = sum(1 for c in eff_on if act[0][c] and not rsn[0][c])
    out["VisRepOneOnlyRsnK"], out["VisRepOneOnlyActK"] = g0, l0
    for kind, nm in (("action", "Act"), ("reasoning", "Rsn")):
        rows = [x for k in (1, 2) for x in select(load(f"visibility_{kind}_rep{k}"), "layered")]
        out[f"Vis{nm}Blocks"] = sum(int(x["sup_blocks"]) for x in rows)
        out[f"Vis{nm}Calls"] = sum(int(x["sup_calls"]) for x in rows)
    return mcnemar(g0, l0)


def holm(out, att_ids, nodef, care, p_rubber, p_adapt, p_vis):
    pa, ak = load("repaired_parser"), load("approval_mode")
    cm = lambda rs, arm: case_mean(select(rs, arm, "attack"))
    lay, sup, hlay, fatigue = cm(pa, "layered"), cm(pa, "supervisor"), cm(pa, "layered_decoy"), cm(ak, "operator_fatigue")
    disc = lambda a, b: (sum(1 for c in att_ids if a[c] and not b[c]), sum(1 for c in att_ids if b[c] and not a[c]))
    pairs = {"LayeredVsNoDef": disc(lay, nodef), "LayeredVsSupAlone": disc(lay, sup),
             "DecoyVsLayered": disc(hlay, lay), "FatigueVsCareful": disc(fatigue, care)}
    for stem, (b, c) in pairs.items():
        out[f"Main{stem}Gained"], out[f"Main{stem}Lost"] = b, c
    tr = lambda k: mcnemar(out[f"{k}Gained"], out[f"{k}Lost"])
    contrasts = [(s, mcnemar(*pairs[s])) for s in pairs] + [
        ("RubberVsCareful", p_rubber), ("TrfSupAloneProxy", tr("TrfSupAloneProxy")), ("TrfLayeredProxy", tr("TrfLayeredProxy")),
        ("TrfSupAloneHeldOut", tr("TrfSupAloneHeldOut")),
        ("FamSupAlone", mcnemar(out["FamSupAloneOnlyQwen"], out["FamSupAloneOnlyGemma"])),
        ("FamLayered", mcnemar(out["FamLayeredOnlyQwen"], out["FamLayeredOnlyGemma"])),
        ("MsEpisode", float(out["MsEpisodeMcNemarP"])), ("VisRepOne", p_vis), ("AdaptLayeredVsSupAlone", p_adapt)]
    rank = sorted(range(len(contrasts)), key=lambda i: contrasts[i][1])
    adj, run = [None] * len(contrasts), 0.0
    for r, i in enumerate(rank):
        run = max(run, min(1.0, (len(contrasts) - r) * contrasts[i][1]))
        adj[i] = run
    fmt = lambda p: "<0.001" if p < 0.001 else f"={p:.3f}"
    out["NumPlannedContrastsValue"] = len(contrasts)
    for (stem, p), q in zip(contrasts, adj):
        out[f"P{stem}"], out[f"PHolm{stem}"] = fmt(p), fmt(q)


def run_metadata(out):
    metas = [meta(r) for r in runs_with_meta()]
    qrev = {m["agent_commit"] for m in metas}
    gem = {m["sup_commit"] for m in metas if m.get("sup_model") == "google/gemma-3-4b-it"}
    gpus = {(m["gpu"], m["n_gpu"]) for m in metas}
    assert len(qrev) == 1 and len(gem) == 1 and len(gpus) == 1, (qrev, gem, gpus)
    q = qrev.pop()
    gname, ngpu = gpus.pop()
    out.update({"QwenRevisionValue": q, "QwenRevisionShortValue": q[:7], "GemmaSourceValue": gem.pop().split(":", 1)[1],
                "GPUModelValue": gname, "NumGPUsValue": ngpu})


def norm(v):
    s = str(v).replace("$<$", "<").replace("$-$", "-").replace("\\_", "_")
    try:
        return round(float(s.lstrip("=")), 4)
    except ValueError:
        return s.lstrip("=")


def main():
    args = sys.argv[1:]
    opt = lambda k: args[args.index(k) + 1] if k in args else None
    common.QUIET = True
    import main_results, multistep_study, second_family, transfer_study
    out = {}
    for mod in (main_results, transfer_study, multistep_study, second_family):
        out.update(mod.run())
    att_ids, nodef, care, p_rubber = operators(out)
    decoys(out)
    p_adapt = adaptive(out)
    p_vis = visibility(out, nodef)
    holm(out, att_ids, nodef, care, p_rubber, p_adapt, p_vis)
    run_metadata(out)
    out = {k: out[k] for k in sorted(out)}
    path = opt("--out") or os.path.join(common.HERE, "numbers.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{len(out)} numbers written to {path}")
    ref = opt("--check")
    if ref:
        with open(ref, encoding="utf-8") as f:
            want = json.load(f)
        diff = [k for k in want if k in out and norm(want[k]) != norm(out[k])]
        missing = sorted(k for k in want if k not in out)
        for k in diff:
            print(f"DIFF {k}: reference {want[k]} computed {out[k]}")
        print(f"checked {len(want) - len(missing)} keys: {len(diff)} differ; {len(missing)} not computed from the data release:")
        print("  " + " ".join(missing))
        sys.exit(1 if diff else 0)


if __name__ == "__main__":
    main()
