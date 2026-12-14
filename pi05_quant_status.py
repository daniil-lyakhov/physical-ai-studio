#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live status of pi05_quant_rank.py sweeps: success per run, pairwise disagreements and the judge's verdict so far.
Read-only, safe mid-sweep.

    env/bin/python pi05_quant_status.py int8_research/runs [other/runs ...] [--alpha 0.1] [--csv status.csv]

Mid-round, runs may have played different cases; the disagreement matrix only counts cases both runs played.
The judge section ranks like the sweep does (judge.py, anytime-valid, so valid mid-sweep): each run on the longest
prefix of the case order it has finished. Pass the sweep's ``--alpha``; it is not stored in the run dir.

Several dirs: a run name found in more than one dir is shown as ``<dir>/<run>``. Runs are paired across dirs only
if every ``order.json`` has the same sweep (the first dir's case order is used); otherwise cross-dir cells are ``n/a``
and each dir is judged on its own. ``--csv`` also writes the table: one row per run, plus a ``vs <run>`` column per run.
"""

import argparse
import csv
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from judge import Judge
from stat_comparison import pvalue

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("dirs", nargs="*", type=Path, default=[Path("pi05_quant_rank")], help="sweep out_dir(s)")
parser.add_argument("--alpha", type=float, default=0.1, help="the sweep's alpha (default 0.1)")
parser.add_argument("--csv", type=Path, help="also write the table to this CSV file")
args = parser.parse_args()


def load(out: Path) -> dict[str, dict[str, dict]]:
    """run -> case -> record; LIBERO-MAX <run>.plus/.pro merged."""
    runs = {}
    for f in sorted(out.glob("*.jsonl")):
        recs = runs.setdefault(f.name.split(".")[0], {})
        for line in f.read_text().splitlines():
            try:
                x = json.loads(line)
            except json.JSONDecodeError:  # line being written
                continue
            if "case" in x:
                recs[x["case"]] = x  # later lines win, as in the sweep
    return runs


print(f"pi05_quant_rank status, {time.strftime('%Y-%m-%d %H:%M')}")
loaded, sweeps = {}, {}
for d in args.dirs:
    loaded[d] = load(d)
    order = d / "order.json"
    sweeps[d] = json.loads(order.read_text()) if order.exists() else {"sweep": {}, "cases": []}
    s = sweeps[d]["sweep"]
    what = s.get("manifest", "").split("/")[-1] if s.get("benchmark") == "libero_max" else s.get("task_suite", "")
    print(f"  {d}: {s.get('benchmark', '?')} {what}, {len(sweeps[d]['cases'])} cases")
paired = len({json.dumps(x["sweep"], sort_keys=True) for x in sweeps.values()}) == 1
if not paired:
    print("  WARNING: the dirs are different sweeps (order.json), cases are not paired across dirs")
print()

count = Counter(n for rs in loaded.values() for n in rs)
runs, home = {}, {}  # label -> case -> record, label -> dir
for d, rs in loaded.items():
    for n, recs in rs.items():
        label = n if count[n] == 1 else f"{d}/{n}"
        runs[label], home[label] = recs, d
names = list(runs)

judges = []  # (what it judges, Judge): all runs if paired, else one per dir
groups = [(args.dirs[0], names)] if paired else [(d, [n for n in names if home[n] == d]) for d in args.dirs]
for d, group in groups:
    if len(group) > 1 and sweeps[d]["cases"]:
        judge = Judge(group, [c for c, _ in sweeps[d]["cases"]], args.alpha)  # order.json: [case, source] pairs
        judge.update({n: {c: r.get("success") for c, r in runs[n].items()} for n in group})
        judges.append(("all dirs" if paired and len(args.dirs) > 1 else str(d), judge))
claims = set().union(*(j.claims for _, j in judges))

ok = {n: {c: r["success"] for c, r in rs.items() if r.get("success") is not None} for n, rs in runs.items()}
has_base = any("base" in r for rs in runs.values() for r in rs.values())
w = max([len(n) for n in names] + [3])
rows = {}  # run -> CSV row
print(f"{'#':>2}  {'run':<{w}}  cases  errors  success %" + ("  base %" if has_base else ""))
for i, n in enumerate(names, 1):
    o = ok[n]
    rate = 100 * sum(o.values()) / max(len(o), 1)
    rows[n] = {"dir": str(home[n]), "run": n, "cases": len(o), "errors": len(runs[n]) - len(o), "success %": round(rate, 1)}
    line = f"{i:>2}  {n:<{w}}  {len(o):>5}  {len(runs[n]) - len(o):>6}  {rate:9.1f}"
    if has_base:
        base = [r["base"] for r in runs[n].values() if "base" in r]
        if base:
            rows[n]["base %"] = round(100 * sum(base) / len(base), 1)
        line += f"  {rows[n]['base %']:6.1f}" if base else "       -"
    print(line)

print("\nRow vs column, wins/losses: row succeeded and column failed / the reverse (cases both played);")
print("> or <: the judge decided row beats column or the reverse\n")
cw = 13  # fits "4321/1234 >"
print(f"{'':>2}  {'':<{w}}" + "".join(f"{j:>{cw}}" for j in range(1, len(names) + 1)))
for i, a in enumerate(names, 1):
    cells = []
    for b in names:
        if a == b:
            cells.append("-")
        elif not paired and home[a] != home[b]:
            cells.append("n/a")
        else:
            common = ok[a].keys() & ok[b].keys()
            wins, losses = sum(ok[a][c] > ok[b][c] for c in common), sum(ok[a][c] < ok[b][c] for c in common)
            mark = " >" if (a, b) in claims else " <" if (b, a) in claims else ""
            cells.append(f"{wins}/{losses}{mark}")
        rows[a][f"vs {b}"] = cells[-1]
    print(f"{i:>2}  {a:<{w}}" + "".join(f"{x:>{cw}}" for x in cells))

for title, judge in judges:
    print(f"\nJudge, {title}: FWER <= {args.alpha}, each run on the prefix of the case order it has finished")
    if judge.excluded:
        print(f"  {len(judge.excluded)} cases errored in some run and are left out")
    print(f"  {'run':<{w}}  cases  success %  wins")
    for s in judge.standings():
        print(f"  {s.name:<{w}}  {s.cases:>5}  {s.success:9.1f}  {s.wins:>4}" + ("  all pairs decided" * s.retired))
        rows[s.name] |= {"judged cases": s.cases, "wins": s.wins, "all pairs decided": s.retired}
    for a, b in sorted(judge.claims):
        print(f"  {a} > {b}")
    for a, b in combinations(judge.outcomes, 2):
        if not judge.decided(a, b):
            n = min(len(judge.outcomes[a]), len(judge.outcomes[b]))
            oa, ob = judge.outcomes[a][:n], judge.outcomes[b][:n]
            p = min(pvalue(oa, ob), pvalue(ob, oa))
            print(f"  {a} ~ {b}: undecided, p = {p:.3f} on {n} cases (before Holm)")

if args.csv:
    with args.csv.open("w", newline="") as f:
        fields = sorted(dict.fromkeys(k for r in rows.values() for k in r), key=lambda k: k.startswith("vs "))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows.values())
    print(f"\nwrote {args.csv}")
