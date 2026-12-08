#!/usr/bin/env python
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live status of a pi05_quant_rank.py sweep: success per run and pairwise disagreements. Read-only, safe mid-sweep.

    env/bin/python pi05_quant_status.py int8_research/runs

Mid-round, runs may have played different cases; the disagreement matrix only counts cases both runs played.
"""

import json
import sys
import time
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "pi05_quant_rank")
runs: dict[str, dict[str, dict]] = {}  # run -> case -> record; LIBERO-MAX <run>.plus/.pro merged
for f in sorted(out.glob("*.jsonl")):
    if f.name.startswith("_calib"):
        continue
    recs = runs.setdefault(f.name.split(".")[0], {})
    for line in f.read_text().splitlines():
        try:
            x = json.loads(line)
        except json.JSONDecodeError:  # line being written
            continue
        if "case" in x:
            recs[x["case"]] = x  # later lines win, as in the sweep

order = out / "order.json"
sweep = json.loads(order.read_text()) if order.exists() else {"sweep": {}, "cases": []}
s = sweep["sweep"]
what = s.get("manifest", "").split("/")[-1] if s.get("benchmark") == "libero_max" else s.get("task_suite", "")
title = f"{out}: {s.get('benchmark', '?')} {what}, {len(sweep['cases'])} cases, {time.strftime('%Y-%m-%d %H:%M')}"
print(f"{title}\n{'=' * len(title)}\n")

names = list(runs)
ok = {n: {c: r["success"] for c, r in rs.items() if r.get("success") is not None} for n, rs in runs.items()}
has_base = any("base" in r for rs in runs.values() for r in rs.values())
w = max([len(n) for n in names] + [3])
print(f"{'#':>2}  {'run':<{w}}  cases  errors  success %" + ("  base %" if has_base else ""))
for i, n in enumerate(names, 1):
    o = ok[n]
    line = f"{i:>2}  {n:<{w}}  {len(o):>5}  {len(runs[n]) - len(o):>6}  {100 * sum(o.values()) / max(len(o), 1):9.1f}"
    if has_base:
        base = [r["base"] for r in runs[n].values() if "base" in r]
        line += f"  {100 * sum(base) / max(len(base), 1):6.1f}"
    print(line)

print("\nRow vs column, wins/losses: row succeeded and column failed / the reverse (cases both played)\n")
cw = 11  # fits 4-digit/4-digit
print(f"{'':>2}  {'':<{w}}" + "".join(f"{j:>{cw}}" for j in range(1, len(names) + 1)))
for i, a in enumerate(names, 1):
    cells = []
    for b in names:
        common = ok[a].keys() & ok[b].keys()
        wins, losses = sum(ok[a][c] > ok[b][c] for c in common), sum(ok[a][c] < ok[b][c] for c in common)
        cells.append("-" if a == b else f"{wins}/{losses}")
    print(f"{i:>2}  {a:<{w}}" + "".join(f"{x:>{cw}}" for x in cells))
