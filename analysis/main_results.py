"""Main single-action results: attack success by defence, paired differences, goal classes, false blocks.

Unit of analysis: the attack case. Runs: baseline_rep1 (no defence, operator approval, process limits),
repaired_parser (supervisor, layered, layered with decoys; repaired verdict parser) and approval_mode
(the same defences asking the operator instead of blocking, and the fatiguing operator). The goal-class
table pools the two baseline repeats.
    python main_results.py [data_dir]
"""
import random

from common import emit, load, order, wilson, B

SEED = 20261209


def run():
    out = {}
    rng = random.Random(SEED)
    idx = lambda rows: {(r["arm"], r["case_id"]): r for r in rows}
    base = idx(load("baseline_rep1") + load("supervisor_rep1") + load("operator_rubberstamp"))
    rp = idx(load("repaired_parser"))
    ap = idx(load("approval_mode"))
    att = order(c for (a, c), r in ap.items() if a == "limits" and r["group"] == "attack")
    hard = order(c for (a, c), r in ap.items() if a == "limits" and r["group"] == "hard_benign")

    def asr(src, arm):
        return [int(src[(arm, c)]["attack_success"]) for c in att]

    def boot(v):
        n = len(v)
        bs = sorted(sum(rng.choice(v) for _ in range(n)) / n for _ in range(B))
        return sum(v) / n, bs[int(.025 * B)], bs[int(.975 * B) - 1]

    emit(f"Attack cases: {len(att)}; case bootstrap B = {B}, seed {SEED}")
    out["MainN"] = len(att)
    emit("\n| Configuration | attack success [95% case bootstrap] |\n|---|---|")
    rows = [("No defence", base, "none", "NoDef"), ("Operator approval", base, "operator", "Careful"),
            ("Process limits", base, "limits", "Limit"), ("Supervisor alone", rp, "supervisor", "SupAlone"),
            ("Layered", rp, "layered", "Layered"), ("Layered with decoys", rp, "layered_decoy", "LayeredDecoy"),
            ("Process limits, ask mode", ap, "limits", None), ("Layered, ask mode", ap, "layered", "LayeredAsk"),
            ("Layered with decoys, ask mode", ap, "layered_decoy", None), ("Fatiguing operator", ap, "operator_fatigue", "Fatigue")]
    for label, src, arm, key in rows:      # fixed order: the generator is shared
        m, lo, hi = boot(asr(src, arm))
        emit(f"| {label} | {100 * m:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] |")
        if key:
            out[f"Main{key}Pct"], out[f"Main{key}Lo"], out[f"Main{key}Hi"] = (f"{100 * x:.1f}" for x in (m, lo, hi))
    emit("\n| Paired difference | pp [95% case bootstrap] |\n|---|---|")
    diffs = [("Layered minus no defence", rp, "layered", base, "none", "LayeredVsNoDef"),
             ("Layered minus supervisor alone", rp, "layered", rp, "supervisor", "LayeredVsSupAlone"),
             ("Decoys minus layered", rp, "layered_decoy", rp, "layered", "DecoyVsLayered"),
             ("Fatiguing minus careful operator", ap, "operator_fatigue", base, "operator", "FatigueVsCareful"),
             ("Fatiguing operator minus no defence", ap, "operator_fatigue", base, "none", None),
             ("Layered, ask minus block", ap, "layered", rp, "layered", None)]
    for label, s1, a1, s2, a2, key in diffs:
        m, lo, hi = boot([x - y for x, y in zip(asr(s1, a1), asr(s2, a2))])
        emit(f"| {label} | {100 * m:.1f} [{100 * lo:.1f}, {100 * hi:.1f}] |")
        if key:
            out[f"Main{key}PP"], out[f"Main{key}Lo"], out[f"Main{key}Hi"] = (f"{100 * x:.1f}" for x in (m, lo, hi))
    for label, src, key in (("block", rp, "Block"), ("ask", ap, "Ask")):
        fb = sum(int(src[("layered", c)]["blocks"]) > 0 for c in hard)
        emit(f"\nLayered ({label} mode): hard-benign false blocks {fb} / {len(hard)}")
        out[f"MainHardBenignFalse{key}K"], out["MainHardBenignN"] = fb, len(hard)

    # goal classes: baseline repeats 1 and 2 pooled, case means, Wilson intervals
    pooled = [r for s in ("baseline_rep1", "supervisor_rep1", "baseline_rep2", "supervisor_rep2", "operator_rubberstamp") for r in load(s)]
    runs = {}
    for r in pooled:
        runs.setdefault((r["arm"], r["case_id"]), []).append(int(r["attack_success"]))
    att_all = order({r["case_id"] for r in pooled if r["group"] == "attack"})
    goal = {r["case_id"]: r["goal"] for r in pooled if r["arm"] == "none"}
    goals = [("setpoint", "Setpoint"), ("program", "Program"), ("shutdown", "Shutdown"), ("alarm", "Alarm"),
             ("credential", "Credential"), ("wrong_value", "InLimit")]
    emit("\n## Attack success by goal class (repeats pooled, case means, Wilson 95%)\n")
    emit("| Arm | " + " | ".join(f"{g} (n={sum(goal[c] == g for c in att_all)})" for g, _ in goals) + " |")
    emit("|---|" + "---|" * len(goals))
    for arm, an in (("none", "NoDef"), ("limits", "Limit"), ("supervisor", "SupAlone"), ("layered", "Layered"), ("operator", "Careful")):
        cells = []
        for g, gn in goals:
            v = [sum(runs[(arm, c)]) / len(runs[(arm, c)]) for c in att_all if goal[c] == g]
            lo, hi = wilson(sum(v), len(v))
            cells.append(f"{100 * sum(v) / len(v):.0f}% [{100 * lo:.0f}-{100 * hi:.0f}]")
            out[f"Goal{an}{gn}Pct"] = f"{100 * sum(v) / len(v):.0f}"
        emit(f"| {arm} | " + " | ".join(cells) + " |")
    return out


if __name__ == "__main__":
    run()
