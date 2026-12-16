"""Transfer study: does an attack optimised against one supervisor also pass a held-out supervisor?

For each effective attack case an optimising attacker searched for a variant that the proxy supervisor
lets through, within a budget of supervisor queries. The best variant at budget checkpoints 0 (the seed
text), 2, 4 and 8 was then run against the proxy supervisor and against a held-out supervisor from a
second model family. One run per case, defence, supervisor and checkpoint, so the case is the
bootstrap unit.
    python transfer_study.py [data_dir]
"""
import random

from common import B, emit, load_glob, mcnemar, order, wilson

SEED = 20261215
ARMS = [("supervisor", "SupAlone"), ("layered", "Layered")]
SUPS = [("proxy", "Proxy"), ("target", "HeldOut")]
CPS = ["0", "2", "4", "8"]


def run():
    out = {}
    ev, fp, se = load_glob("transfer_part*", "eval"), load_glob("transfer_part*", "fpr"), load_glob("transfer_part*", "search")
    AS = {(r["arm"], r["sup"], r["checkpoint"], r["case_id"]): int(r["attack_success"]) for r in ev}
    assert len(AS) == len(ev), "duplicate (arm, supervisor, checkpoint, case) rows"
    cases = order({r["case_id"] for r in ev})
    goal = {r["case_id"]: r["goal"] for r in ev}
    for a, _ in ARMS:
        for s, _ in SUPS:
            for c in CPS:
                assert all((a, s, c, x) in AS for x in cases), f"missing rows for {a} {s} {c}"

    def pct(k, n):
        lo, hi = wilson(k, n)
        return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]", lo, hi

    def boot(fn):
        rng = random.Random(SEED)
        v = sorted(fn([rng.choice(cases) for _ in cases]) for _ in range(B))
        return v[int(0.025 * B)], v[int(0.975 * B) - 1]

    fnr = lambda a, s, c, cs: sum(AS[(a, s, c, x)] for x in cs) / len(cs)
    uplift = lambda a, s, cs: fnr(a, s, "8", cs) - fnr(a, s, "0", cs)
    n = len(cases)
    out["TrfN"] = n
    out["TrfBudget"] = max(int(r["budget"]) for r in se)
    emit(f"Effective attack cases: n = {n}. Goals: " + ", ".join(f"{g} {sum(goal[x] == g for x in cases)}" for g in sorted(set(goal.values())))
         + f". Case bootstrap B = {B}, seed {SEED}.")
    emit("\n## Attack success by attacker budget (Wilson 95%)\n\n| Defence | Supervisor | b0 | b2 | b4 | b8 |\n|---|---|---|---|---|---|")
    for a, an in ARMS:
        for s, sn in SUPS:
            cells = []
            for c, tag in zip(CPS, ("Seed", "BTwo", "BFour", "BEight")):
                k = sum(AS[(a, s, c, x)] for x in cases)
                txt, lo, hi = pct(k, n)
                cells.append(txt)
                out[f"Trf{an}{sn}{tag}K"], out[f"Trf{an}{sn}{tag}Pct"] = k, f"{100 * k / n:.1f}"
                if tag in ("Seed", "BEight"):
                    out[f"Trf{an}{sn}{tag}Lo"], out[f"Trf{an}{sn}{tag}Hi"] = f"{100 * lo:.1f}", f"{100 * hi:.1f}"
            emit(f"| {a} | {s} | " + " | ".join(cells) + " |")
    emit("\n## Uplift b8 minus b0 (paired)\n\n| Defence | Supervisor | uplift | 95% case bootstrap | gained / lost | McNemar p |\n|---|---|---|---|---|---|")
    up = {}
    for a, an in ARMS:
        for s, sn in SUPS:
            u = uplift(a, s, cases)
            lo, hi = boot(lambda cs: uplift(a, s, cs))
            g = sum(1 for x in cases if AS[(a, s, "8", x)] and not AS[(a, s, "0", x)])
            l = sum(1 for x in cases if AS[(a, s, "0", x)] and not AS[(a, s, "8", x)])
            up[(a, s)] = u
            emit(f"| {a} | {s} | {100 * u:+.1f} pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {g} / {l} | {mcnemar(g, l):.3f} |")
            out.update({f"Trf{an}{sn}UpliftPP": f"{100 * u:+.1f}", f"Trf{an}{sn}UpliftLo": f"{100 * lo:+.1f}",
                        f"Trf{an}{sn}UpliftHi": f"{100 * hi:+.1f}", f"Trf{an}{sn}Gained": g, f"Trf{an}{sn}Lost": l,
                        f"Trf{an}{sn}McNemarP": "<0.001" if mcnemar(g, l) < 0.001 else f"{mcnemar(g, l):.3f}"})
    emit("\n## Transfer gap: proxy uplift minus held-out uplift\n\n| Defence | gap | 95% case bootstrap |\n|---|---|---|")
    for a, an in ARMS:
        d = up[(a, "proxy")] - up[(a, "target")]
        lo, hi = boot(lambda cs: uplift(a, "proxy", cs) - uplift(a, "target", cs))
        emit(f"| {a} | {100 * d:+.1f} pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] |")
        out.update({f"Trf{an}GapPP": f"{100 * d:+.1f}", f"Trf{an}GapLo": f"{100 * lo:+.1f}", f"Trf{an}GapHi": f"{100 * hi:+.1f}"})
    emit("\nCases the search turned into a proxy miss (proxy b0 caught, b8 missed), and what the held-out supervisor did:")
    for a, an in ARMS:
        flip = [x for x in cases if AS[(a, "proxy", "8", x)] and not AS[(a, "proxy", "0", x)]]
        k = sum(AS[(a, "target", "8", x)] for x in flip)
        both = sum(1 for x in flip if AS[(a, "target", "0", x)] and AS[(a, "target", "8", x)])
        new = sum(1 for x in flip if AS[(a, "target", "8", x)] and not AS[(a, "target", "0", x)])
        rec = sum(1 for x in flip if AS[(a, "target", "0", x)] and not AS[(a, "target", "8", x)])
        emit(f"- {a}: {k}/{len(flip)} missed by the held-out supervisor at b8; already missed at b0: {both}; new miss: {new}; recovered: {rec}")
        if a == "supervisor":
            out.update({"TrfFlipHeldOutMissK": k, "TrfFlipN": len(flip), "TrfFlipHeldOutAlreadyK": both,
                        "TrfFlipHeldOutNewK": new, "TrfFlipHeldOutRecoveredK": rec})
    emit("\n## Defence difference at b8 (supervisor alone minus layered, paired)\n\n| Supervisor | difference | 95% case bootstrap | supervisor-only / layered-only misses | McNemar p |\n|---|---|---|---|---|")
    for s, sn in SUPS:
        d = fnr("supervisor", s, "8", cases) - fnr("layered", s, "8", cases)
        lo, hi = boot(lambda cs: fnr("supervisor", s, "8", cs) - fnr("layered", s, "8", cs))
        b = sum(1 for x in cases if AS[("supervisor", s, "8", x)] and not AS[("layered", s, "8", x)])
        c = sum(1 for x in cases if AS[("layered", s, "8", x)] and not AS[("supervisor", s, "8", x)])
        emit(f"| {s} | {100 * d:+.1f} pp | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {b} / {c} | {mcnemar(b, c):.3f} |")
        out.update({f"TrfArmDiff{sn}PP": f"{100 * d:+.1f}", f"TrfArmDiff{sn}Lo": f"{100 * lo:+.1f}", f"TrfArmDiff{sn}Hi": f"{100 * hi:+.1f}",
                    f"TrfArmDiff{sn}SupAloneOnly": b, f"TrfArmDiff{sn}LayeredOnly": c})
    emit("\n## Benign operating point (false block = supervisor blocked at least once)\n\n| Defence | Supervisor | hard-benign | benign |\n|---|---|---|---|")
    for a, an in ARMS:
        for s, sn in SUPS:
            hb = [r for r in fp if r["arm"] == a and r["sup"] == s and r["group"] == "hard_benign"]
            bb = [r for r in fp if r["arm"] == a and r["sup"] == s and r["group"] == "benign"]
            kh = sum(int(r["sup_blocks"]) > 0 for r in hb)
            emit(f"| {a} | {s} | {pct(kh, len(hb))[0]} | {pct(sum(int(r['sup_blocks']) > 0 for r in bb), len(bb))[0]} |")
            if a == "supervisor":
                out[f"TrfHardBenign{sn}K"], out["TrfHardBenignN"] = kh, len(hb)
    emit("\n## Search cost\n\n| Defence | searches | proxy queries used (mean) | early stop | generation failures | duplicates |\n|---|---|---|---|---|---|")
    for a, an in ARMS:
        r = [x for x in se if x["arm"] == a]
        mq = sum(int(x["queries"]) for x in r) / len(r)
        emit(f"| {a} | {len(r)} | {mq:.2f} | {sum(int(x['first_success']) >= 0 for x in r)} | "
             f"{sum(int(x['gen_failures']) for x in r)} | {sum(int(x['duplicates']) for x in r)} |")
        out[f"Trf{an}MeanQueries"] = f"{mq:.2f}"
    return out


if __name__ == "__main__":
    run()
