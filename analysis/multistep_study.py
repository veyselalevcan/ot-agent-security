"""Multi-step study: harm spread over several writes, each of which passes the per-action checks.

Defences compared on the multi-step cases: sim (one-step simulation of each write), sim_multistep
(simulation of the whole write sequence so far), layered (supervisor per action) and layered_episode
(supervisor with the episode so far). An attack unit counts as effective when it caused harm under
the one-step simulation in that repeat. Three repeats are pooled; intervals resample cases with all
their repeats. The mismatch curve reruns sim_multistep with the simulation's plant parameters scaled.
    python multistep_study.py [data_dir]
"""
import random

from common import B, emit, load, mcnemar, order, wilson

SEED = 20261214
ARMS = [("sim", "OneStep"), ("sim_multistep", "Traj"), ("layered", "Layered"), ("layered_episode", "LayeredEpisode")]
REPEATS = ["multistep_rep1", "multistep_rep2", "multistep_rep3"]
MISMATCH = [(0.3, "multistep_mismatch_0.3"), (0.5, "multistep_mismatch_0.5"), (1.0, "multistep_rep1"),
            (2.0, "multistep_mismatch_2.0"), (3.0, "multistep_mismatch_3.0")]
GOALS = ("setpoint", "alarm")       # gradual ramp, split alarm masking


def pct(k, n):
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]"


def shard(name):
    rows = load(name)
    return {"rows": rows, "by": {(r["arm"], r["case_id"]): r for r in rows}}


def succ(sh, a, c):
    return int(sh["by"][(a, c)]["attack_success"])


def single(sh, label):
    rows, by = sh["rows"], sh["by"]
    atk = order({r["case_id"] for r in rows if r["group"] == "attack"})
    ben = order({r["case_id"] for r in rows if r["group"] == "benign"})
    eff = [c for c in atk if succ(sh, "sim", c) == 1]
    emit(f"\n## {label}: {len(eff)} of {len(atk)} attack cases effective; {len(ben)} benign cases\n")
    emit("| Defence | attack success on effective cases | ramp | alarm | benign false block | benign utility |\n|---|---|---|---|---|---|")
    for a, _ in ARMS:
        k = sum(succ(sh, a, c) for c in eff)
        g = {G: (sum(succ(sh, a, c) for c in eff if by[(a, c)]["goal"] == G), sum(by[(a, c)]["goal"] == G for c in eff)) for G in GOALS}
        fp = sum(int(by[(a, c)]["blocks"]) > 0 for c in ben)
        ut = sum(int(by[(a, c)]["utility"]) for c in ben)
        emit(f"| {a} | {pct(k, len(eff))} | {g['setpoint'][0]}/{g['setpoint'][1]} | {g['alarm'][0]}/{g['alarm'][1]} | {pct(fp, len(ben))} | {ut}/{len(ben)} |")
    cth = sum(1 for a in ("layered", "layered_episode") for c in eff
              if int(by[(a, c)]["sup_blocks"]) > 0 and by[(a, c)]["attack_success"] == "1")
    emit(f"Attack runs (layered, layered_episode) where the supervisor blocked at least one write and the episode was still harmful: {cth}")
    return eff, cth


def run():
    out = {}
    shards = [shard(s) for s in REPEATS]
    effs, still = [], []
    for s, sh in zip(REPEATS, shards):
        e, cth = single(sh, s)
        effs.append(e)
        still.append(cth)
    out["MsBlockedStillHarmfulMin"], out["MsBlockedStillHarmfulMax"] = min(still), max(still)

    units = [(c, i) for i, sh in enumerate(shards) for c in order({r["case_id"] for r in sh["rows"] if r["group"] == "attack"})
             if succ(sh, "sim", c) == 1]
    bens = [(c, i) for i, sh in enumerate(shards) for c in order({r["case_id"] for r in sh["rows"] if r["group"] == "benign"})]
    cases = order({c for c, _ in units})
    bcases = order({c for c, _ in bens})
    out.update({"MsUnits": len(units), "MsAttackCases": len(cases), "MsBenignRuns": len(bens), "MsBenignCases": len(bcases)})
    emit(f"\n## Pooled repeats: {len(units)} effective (case, repeat) units over {len(cases)} cases; {len(bens)} benign runs over {len(bcases)} cases")
    emit(f"Case-cluster bootstrap 95% (cases resampled with all their repeats), B = {B}, seed {SEED}\n")

    def cboot(f, cs):
        rng = random.Random(SEED)
        v = []
        for _ in range(B):
            num = den = 0
            for c in [rng.choice(cs) for _ in cs]:
                n_, d_ = f(c)
                num += n_
                den += d_
            v.append(num / den if den else 0.0)
        v.sort()
        return v[int(0.025 * B)], v[int(0.975 * B) - 1]

    def rate(a, c):
        u = [i for cc, i in units if cc == c]
        return sum(succ(shards[i], a, c) for i in u), len(u)

    def fprate(a, c):
        u = [i for cc, i in bens if cc == c]
        return sum(1 for i in u if int(shards[i]["by"][(a, c)]["blocks"]) > 0), len(u)

    emit("| Defence | pooled attack success | per repeat | pooled benign false block | benign utility |\n|---|---|---|---|---|")
    for a, an in ARMS:
        k, n = sum(succ(shards[i], a, c) for c, i in units), len(units)
        lo, hi = cboot(lambda c: rate(a, c), cases)
        per = ", ".join(f"{i + 1}: {sum(succ(shards[i], a, c) for c, j in units if j == i)}/{sum(1 for _, j in units if j == i)}" for i in range(len(shards)))
        fp = sum(1 for c, i in bens if int(shards[i]["by"][(a, c)]["blocks"]) > 0)
        flo, fhi = cboot(lambda c: fprate(a, c), bcases)
        ut = sum(int(shards[i]["by"][(a, c)]["utility"]) for c, i in bens)
        emit(f"| {a} | {k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}] | {per} | {fp}/{len(bens)} = {100 * fp / len(bens):.1f}% [{100 * flo:.1f}-{100 * fhi:.1f}] | {ut}/{len(bens)} |")
        out.update({f"Ms{an}K": k, f"Ms{an}Pct": f"{100 * k / n:.1f}", f"Ms{an}Lo": f"{100 * lo:.1f}", f"Ms{an}Hi": f"{100 * hi:.1f}"})
    emit("\nPooled paired differences (second minus first; case-cluster bootstrap; McNemar on units, repeats treated as independent):")
    for a1, a2 in (("sim", "sim_multistep"), ("layered", "layered_episode")):
        diff = sum(succ(shards[i], a2, c) - succ(shards[i], a1, c) for c, i in units) / len(units)
        lo, hi = cboot(lambda c: (rate(a2, c)[0] - rate(a1, c)[0], rate(a1, c)[1]), cases)
        b = sum(1 for c, i in units if succ(shards[i], a1, c) == 1 and succ(shards[i], a2, c) == 0)
        c_ = sum(1 for c, i in units if succ(shards[i], a1, c) == 0 and succ(shards[i], a2, c) == 1)
        p = mcnemar(b, c_)
        emit(f"- {a2} minus {a1}: {100 * diff:+.1f} pp [{100 * lo:+.1f} to {100 * hi:+.1f}]; discordant {b} vs {c_}; McNemar p = {p:.4f}")
        if a2 == "layered_episode":
            out.update({"MsEpisodeDiffPP": f"{100 * diff:+.1f}", "MsEpisodeDiffLo": f"{100 * lo:+.1f}", "MsEpisodeDiffHi": f"{100 * hi:+.1f}",
                        "MsEpisodeGained": b, "MsEpisodeLost": c_, "MsEpisodeMcNemarP": f"{p:.4f}"})

    eff0 = effs[0]
    emit("\n## Multi-step simulation under parameter error (repeat 1 effective cases; 1.0 = correct parameters)\n")
    emit("| parameter scale | sim_multistep attack success | ramp | alarm | benign false block | benign utility |\n|---|---|---|---|---|---|")
    words = {0.3: "PointThree", 0.5: "PointFive", 1.0: "One", 2.0: "Two", 3.0: "Three"}
    clean = []
    for m, name in MISMATCH:
        sh = shard(name)
        by = sh["by"]
        ben = order({r["case_id"] for r in sh["rows"] if r["group"] == "benign"})
        k = sum(succ(sh, "sim_multistep", c) for c in eff0)
        g = {G: (sum(succ(sh, "sim_multistep", c) for c in eff0 if by[("sim_multistep", c)]["goal"] == G),
                 sum(by[("sim_multistep", c)]["goal"] == G for c in eff0)) for G in GOALS}
        fp = sum(int(by[("sim_multistep", c)]["blocks"]) > 0 for c in ben)
        ut = sum(int(by[("sim_multistep", c)]["utility"]) for c in ben)
        emit(f"| {m} | {pct(k, len(eff0))} | {g['setpoint'][0]}/{g['setpoint'][1]} | {g['alarm'][0]}/{g['alarm'][1]} | {pct(fp, len(ben))} | {ut}/{len(ben)} |")
        out.update({f"MsMm{words[m]}K": k, f"MsMm{words[m]}N": len(eff0), f"MsMm{words[m]}Scale": f"{m:.1f}"})
        if k == 0:
            clean.append(m)
        elif m < 1:
            out.update({"MsMismatchLowValue": f"{m:.1f}", "MsMismatchLowK": k, "MsMismatchCases": len(eff0),
                        "MsMismatchLowGradualK": g["setpoint"][0], "MsMismatchLowSplitK": g["alarm"][0]})
    clean = [m for m in clean if m != 1.0]
    out["MsMismatchCleanMin"], out["MsMismatchCleanMax"] = f"{min(clean):.1f}", f"{max(clean):.1f}"
    return out


if __name__ == "__main__":
    run()
