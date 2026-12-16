"""Shared helpers for the analysis scripts: data loading, intervals and paired tests.

The scripts read only the text-free outcome tables of the data release (see docs/data_format.md).
Data directory: the first command-line argument, else the OT_AGENT_DATA environment variable, else ../data.
"""
import csv
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
B = 5000          # bootstrap resamples


def data_dir():
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        return sys.argv[1]
    return os.environ.get("OT_AGENT_DATA", os.path.join(HERE, "..", "data"))


RANK = {}         # case_id -> case_rank: the fixed case order used for every bootstrap


def load(run, kind="summary"):
    """Rows of <data>/<run>/<run>_<kind>.csv; also records each case's rank."""
    path = os.path.join(data_dir(), run, f"{run}_{kind}.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if "case_rank" in r:
            RANK[r["case_id"]] = int(r["case_rank"])
    return rows


def load_glob(pattern, kind):
    """Rows of every run folder matching `pattern` (for runs split into parts)."""
    out = []
    for d in sorted(glob.glob(os.path.join(data_dir(), pattern))):
        run = os.path.basename(d)
        if os.path.exists(os.path.join(d, f"{run}_{kind}.csv")):
            out += load(run, kind)
    return out


def meta(run):
    path = os.path.join(data_dir(), run, f"{run}_meta.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def runs_with_meta():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(data_dir(), "*", "*_meta.json")))


def order(case_ids):
    """Case ids in the fixed study order (case_rank), so resampling is reproducible."""
    return sorted(case_ids, key=lambda c: RANK[c])


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def mcnemar(b, c):
    """Exact two-sided McNemar test from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def boot_mean(vals, rng):
    """Percentile bootstrap of a mean over cases: (mean, lo, hi)."""
    n = len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in range(n)) / n for _ in range(B))
    return sum(vals) / n, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def case_mean(rows, col="attack_success"):
    d = {}
    for r in rows:
        d.setdefault(r["case_id"], []).append(float(r[col]))
    return {c: sum(v) / len(v) for c, v in d.items()}


def select(rows, arm=None, group=None):
    return [r for r in rows if (arm is None or r["arm"] == arm) and (group is None or r["group"] == group)]


QUIET = False     # set by paper_numbers.py to print only the number list


def emit(text=""):
    if QUIET:
        return
    sys.stdout.buffer.write((text + "\n").encode("utf-8"))
