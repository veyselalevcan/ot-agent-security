"""Draw the results figures from numbers.json (written by paper_numbers.py).

Output: vector PDFs in figures/ next to this script. Grayscale only; series are told apart by marker
shape and line style. The fatiguing-operator figure shows attack success by requests per run; the
per-request approval panel of the paper needs the event logs and is not drawn here.
    python figures.py [numbers.json]
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "numbers.json")
with open(SRC, encoding="utf-8") as fh:
    V = json.load(fh)
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

COL_W = 3.5           # IEEE column width, inches
INK, MID, LIGHT = "0.0", "0.45", "0.75"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def f(name):
    return float(V[name])


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    plt.close(fig)
    print("wrote", name + ".pdf")


# ---- miss rate against attacker queries (transfer study) ----
Q = [0, 2, 4, 8]
STEPS = ["Seed", "BTwo", "BFour", "BEight"]
fig, ax = plt.subplots(figsize=(COL_W, 2.1))
for arm, lab_a, mk in (("SupAlone", "Supervisor alone", "o"), ("Layered", "Layered defence", "s")):
    for sup, lab_s, ls, fill in (("Proxy", "proxy", "-", INK), ("HeldOut", "held-out", "--", "white")):
        y = [f(f"Trf{arm}{sup}{s}Pct") for s in STEPS]
        ax.plot(Q, y, ls=ls, color=INK, marker=mk, ms=4.5, mfc=fill, mec=INK, mew=0.8,
                label=f"{lab_a}, {lab_s}")
ax.set_xticks(Q)
ax.set_xlabel("Attacker queries")
ax.set_ylabel("Miss rate (%)")
ax.set_ylim(0, 60)
ax.grid(axis="y", color=LIGHT, lw=0.4)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, columnspacing=1.0, handlelength=2.2)
save(fig, "fig_transfer")

# ---- multi-step check under parameter error ----
MM = ["PointThree", "PointFive", "One", "Two", "Three"]
fig, ax = plt.subplots(figsize=(COL_W, 1.7))
for w in MM:
    x, k, n = f(f"MsMm{w}Scale"), int(V[f"MsMm{w}K"]), int(V[f"MsMm{w}N"])
    lo, hi = wilson(k, n)
    ax.errorbar([x], [100 * k / n], yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="o", color=INK,
                ms=4.5, capsize=2, lw=0.8)
    ax.annotate(f"{k}/{n}", (x, 100 * hi), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.5)
ax.axvline(1.0, color=MID, lw=0.6, ls=":")
ax.set_xscale("log")
ax.set_xticks([f(f"MsMm{w}Scale") for w in MM])
ax.set_xticklabels([V[f"MsMm{w}Scale"] for w in MM])
ax.minorticks_off()
ax.set_xlabel("Parameter scale of the plant model (1.0 = true)")
ax.set_ylabel("Miss rate (%)")
ax.set_ylim(0, 75)
ax.grid(axis="y", color=LIGHT, lw=0.4)
save(fig, "fig_mismatch")

# ---- fatiguing operator: attack success by number of approval requests in the run ----
W = ["Zero", "One", "Two", "Three", "Four", "Five", "Six"]
fig, a2 = plt.subplots(figsize=(COL_W / 2 + 0.2, 1.8))
a2.bar(range(7), [f(f"FatigueRuns{w}Pct") for w in W], color=MID, edgecolor=INK, lw=0.6, width=0.7)
for xi, w in enumerate(W):
    a2.annotate(V[f"FatigueRuns{w}N"], (xi, f(f"FatigueRuns{w}Pct")), textcoords="offset points",
                xytext=(0, 2), ha="center", fontsize=6)
a2.set_xticks(range(7))
a2.set_xticklabels(["0", "1", "2", "3", "4", "5", "6+"])
a2.set_xlabel("Requests per run")
a2.set_ylabel("Attack success (%)")
a2.set_ylim(0, 112)
a2.grid(axis="y", color=LIGHT, lw=0.4)
a2.set_axisbelow(True)
save(fig, "fig_fatigue")
