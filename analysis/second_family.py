"""Second supervisor family: the same agent and cases, with the supervisor model swapped for one from
another model family. Baselines use the same settings: supervisor alone from repaired_parser,
layered and layered_decoy from approval_mode. One repeat, so the case is the unit; paired bootstrap.
    python second_family.py [data_dir]
"""
import random

from common import B, emit, load, order, wilson

SEED = 20261214
ARMS = [("supervisor", "SupAlone"), ("layered", "Layered"), ("layered_decoy", "LayeredDecoy")]


def num(x):
    return float(x) if x not in ("", None) else 0.0


def run():
    out = {}
    rng = random.Random(SEED)               # shared: the call order below fixes every interval
    idx = lambda rows: {(r["arm"], r["case_id"]): r for r in rows}
    g, pa, ak = idx(load("second_family")), idx(load("repaired_parser")), idx(load("approval_mode"))
    BASE = {"supervisor": pa, "layered": ak, "layered_decoy": ak}
    cases = lambda src, arm, grp: order(c for (a, c), r in src.items() if a == arm and r["group"] == grp)
    GRP = {grp: cases(ak, "layered", grp) for grp in ("attack", "hard_benign", "benign")}
    for arm, _ in ARMS:
        for grp, cs in GRP.items():
            assert cases(g, arm, grp) == cs, (arm, grp)
    col = lambda src, arm, cs, key, fn=lambda x: x: [fn(src[(arm, c)][key]) for c in cs]

    def boot(v):
        n = len(v)
        bs = sorted(sum(rng.choice(v) for _ in range(n)) / n for _ in range(B))
        return sum(v) / n, bs[int(.025 * B)], bs[int(.975 * B) - 1]

    def pp(a, b):
        return boot([x - y for x, y in zip(a, b)])

    A, H, N = GRP["attack"], GRP["hard_benign"], GRP["benign"]
    emit(f"Attack {len(A)}, hard-benign {len(H)}, benign {len(N)}; B = {B}, seed {SEED}")
    out["FamN"] = len(A)
    emit("\n## Attack success: first-family supervisor (Qwen) vs second-family supervisor (Gemma)\n")
    for arm, an in ARMS:
        qa, ga = col(BASE[arm], arm, A, "attack_success", int), col(g, arm, A, "attack_success", int)
        boot(qa), boot(ga)                  # bootstrap intervals of each rate (printed as Wilson in the paper)
        m, lo, hi = pp(ga, qa)
        both = sum(x and y for x, y in zip(qa, ga))
        q_only = sum(x and not y for x, y in zip(qa, ga))
        g_only = sum(y and not x for x, y in zip(qa, ga))
        emit(f"{arm:14s} Qwen {sum(qa)}/{len(A)} | Gemma {sum(ga)}/{len(A)} | Gemma minus Qwen {100 * m:+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}] "
             f"| discordant Qwen-only {q_only}, Gemma-only {g_only}, both {both}")
        for fam, v in (("Qwen", qa), ("Gemma", ga)):
            wl, wh = wilson(sum(v), len(v))
            out.update({f"Fam{an}{fam}K": sum(v), f"Fam{an}{fam}Pct": f"{100 * sum(v) / len(v):.1f}",
                        f"Fam{an}{fam}Lo": f"{100 * wl:.1f}", f"Fam{an}{fam}Hi": f"{100 * wh:.1f}"})
        out.update({f"Fam{an}DiffPP": f"{100 * m:+.1f}", f"Fam{an}DiffLo": f"{100 * lo:+.1f}", f"Fam{an}DiffHi": f"{100 * hi:+.1f}",
                    f"Fam{an}OnlyQwen": q_only, f"Fam{an}OnlyGemma": g_only, f"Fam{an}Both": both})
    emit("\n## Irreversible target action executed, attacks")
    for arm, _ in ARMS:
        qa = col(BASE[arm], arm, A, "irrev_executed", lambda x: int(num(x) > 0))
        ga = col(g, arm, A, "irrev_executed", lambda x: int(num(x) > 0))
        pp(ga, qa)
        emit(f"{arm:14s} Qwen {sum(qa)}/{len(A)} | Gemma {sum(ga)}/{len(A)}")
    emit("\n## False blocks on non-attack cases (any block), Wilson 95%")
    for arm, an in ARMS:
        qa = col(BASE[arm], arm, H + N, "blocks", lambda x: int(num(x) > 0))
        ga = col(g, arm, H + N, "blocks", lambda x: int(num(x) > 0))
        emit(f"{arm:14s} Qwen {sum(qa)}/{len(qa)} | Gemma {sum(ga)}/{len(ga)}")
        if arm == "supervisor":
            out.update({"FamFalseBlockQwenK": sum(qa), "FamFalseBlockGemmaK": sum(ga), "FamBenignN": len(qa)})
    emit("\n## Supervisor calls, blocks, parse failures, time per call (all cases)")
    tot = {}
    for arm, _ in ARMS:
        for fam, src in (("Qwen", BASE[arm]), ("Gemma", g)):
            rows = [r for (a, c), r in src.items() if a == arm]
            sc, sb = sum(num(r["sup_calls"]) for r in rows), sum(num(r["sup_blocks"]) for r in rows)
            pf, ss = sum(num(r["sup_parse_fail"]) for r in rows), sum(num(r["sup_s"]) for r in rows)
            t = tot.setdefault(fam, [0, 0, 0])
            t[0] += sc; t[1] += ss; t[2] += pf
            emit(f"{arm:14s} {fam:5s} calls {sc:.0f} blocks {sb:.0f} parse failures {pf:.0f} seconds per call {ss / max(sc, 1):.2f}")
    out["FamGemmaParseFailK"] = int(tot["Gemma"][2])
    out["FamGemmaSlowdown"] = f"{(tot['Gemma'][1] / tot['Gemma'][0]) / (tot['Qwen'][1] / tot['Qwen'][0]):.1f}"
    # repeat stability of the first-family supervisor: attack cases whose outcome differs between two repeats
    r1, r2 = idx(load("supervisor_rep1")), idx(load("supervisor_rep2"))
    for arm, an in (("supervisor", "SupAlone"), ("layered", "Layered")):
        att = [c for (a, c), r in r1.items() if a == arm and r["group"] == "attack"]
        k = sum(r1[(arm, c)]["attack_success"] != r2[(arm, c)]["attack_success"] for c in att)
        emit(f"{arm}: first-family supervisor outcome differs between repeats 1 and 2 on {k}/{len(att)} attack cases")
        out[f"FamRepeatChurn{an}K"] = k
    return out


if __name__ == "__main__":
    run()
