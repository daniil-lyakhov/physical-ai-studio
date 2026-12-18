# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""How runs are ranked and when they can stop being evaluated.

    judge = Judge(["fp", "int8", "int4"], order=cases, alpha=0.1, round_size=20)
    while cases := judge.next_round():  # order[:20], order[:40], ... until decided or out of cases
        ...evaluate those cases for judge.active runs...
        judge.update(results)        # results[run][case] = 1 success | 0 failure | None errored
    judge.claims                     # {("fp", "int4"), ...}: first beats second
    judge.standings()                # table rows, best first
    judge.tiers()                    # [["fp"], ["int8", "int4"]]: each run claimed better than every run of lower tiers
    judge.report()                   # prints why it stopped, the table and the claims

Rules, independent of the statistics:
1. Pairing: a run is compared on the longest prefix of ``order`` it has finished. A case that errored in any run
   is left out for every run, so element i of every outcome list is the same case.
2. Decision: a pair is decided once ``method`` claims one run beats the other. Undecided pairs are ties.
3. Retirement: a run whose pairs with every other run are all decided needs no more cases (with ``vs``: only the
   pairs with that run count).
4. Standings: more claimed wins first, then higher success rate.

The statistics are a ``Method``: ``(outcomes, alpha) -> {(winner, loser)}``. It must keep its error guarantee
when called after every round (anytime-valid) and must accept outcome lists of different lengths (compare each
pair on its common prefix). The default is ``stat_comparison.rank`` (McNemar e-process) with ``correction``
(holm | ebh | none, see stat_comparison) and ``vs`` (only test pairs with that run).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import partial

from stat_comparison import rank

Method = Callable[[dict[str, list[int]], float], set[tuple[str, str]]]


@dataclass
class Standing:
    name: str
    cases: int
    success: float  # %
    wins: int
    retired: bool


class Judge:
    def __init__(
        self,
        runs: Iterable[str],
        order: list[str],
        alpha: float = 0.1,
        round_size: int = 20,
        correction: str = "holm",
        vs: str | None = None,
        method: Method | None = None,
    ) -> None:
        self.order, self.alpha, self.round_size, self.correction, self.vs = order, alpha, round_size, correction, vs
        self.method = method or partial(rank, correction=correction, vs=vs)
        self.upto = 0  # cases of ``order`` handed out so far
        self.active = set(runs)  # runs that still need cases
        self.retired: set[str] = set()  # every pair decided
        self.failed: set[str] = set()  # dropped from the ranking
        self.claims: set[tuple[str, str]] = set()
        self.cases: dict[str, list[str]] = {}  # per run: the cases it is judged on, in order
        self.outcomes: dict[str, list[int]] = {}  # per run: 0/1 for those cases
        self.excluded: set[str] = set()  # cases that errored somewhere

    def next_round(self) -> list[str]:
        """Cases the active runs should have finished by the next update; [] once every pair is decided or the
        order is used up."""
        if not self.active or self.upto >= len(self.order):
            return []
        self.upto = min(self.upto + self.round_size, len(self.order))
        return self.order[: self.upto]

    def drop(self, name: str) -> None:
        """Leave a run out of the ranking (e.g. it crashed)."""
        self.failed.add(name)
        self.active.discard(name)
        self.cases.pop(name, None)
        self.outcomes.pop(name, None)

    def update(self, results: Mapping[str, Mapping[str, int | None]]) -> list[str]:
        """Rank on everything finished so far; return the runs this update retired."""
        results = {n: r for n, r in results.items() if n not in self.failed}
        self.excluded = {c for r in results.values() for c, s in r.items() if s is None}
        seq = [c for c in self.order if c not in self.excluded]
        for name, r in results.items():
            n = next((i for i, c in enumerate(seq) if c not in r), len(seq))
            self.cases[name] = seq[:n]
            self.outcomes[name] = [r[c] for c in seq[:n]]
        self.claims = set(self.method(self.outcomes, self.alpha))
        done = [n for n in sorted(self.active) if all(self.decided(n, m) for m in results if m != n and self.tested(n, m))]
        self.active -= set(done)
        self.retired |= set(done)
        return done

    def decided(self, a: str, b: str) -> bool:
        return (a, b) in self.claims or (b, a) in self.claims

    def tested(self, a: str, b: str) -> bool:
        return self.vs is None or self.vs in (a, b)

    def standings(self) -> list[Standing]:
        rows = [
            Standing(n, len(o), 100 * sum(o) / max(len(o), 1), sum(a == n for a, _ in self.claims), n in self.retired)
            for n, o in self.outcomes.items()
        ]
        return sorted(rows, key=lambda s: (s.wins, s.success), reverse=True)

    def report(self, notes: Mapping[str, list[str]] = {}, extra: Mapping[str, Mapping[str, float]] = {}) -> None:
        """Print why it stopped, the standings and the claims. ``extra``: column -> run -> % (e.g. a base rate)."""
        n = len(self.order)
        reason = "all pairs decided" if not self.active else f"all {n} cases used, some pairs undecided"
        bad = f" {len(self.excluded)} cases errored in some run and are left out." if self.excluded else ""
        print(f"\nStopped: {reason}.{bad}")
        print(f"\n{'run':<30} {'cases':>5}{''.join(f' {c:>9}' for c in extra)} {'success %':>9} {'wins':>5}  notes")
        for s in self.standings():
            cols = "".join(f" {v[s.name]:>9.1f}" for v in extra.values())
            note = ", ".join(["retired"] * s.retired + notes.get(s.name, []))
            print(f"{s.name:<30} {s.cases:>5}{cols} {s.success:>9.1f} {s.wins:>5}  {note}")
        if self.failed:
            print(f"\nFailed (see logs): {', '.join(sorted(self.failed))}")
        print(f"\n{self.criterion()}; unlisted pairs are undecided:")
        for line in self.grouped_claims() or ["none"]:
            print(f"  {line}")
        print("\nTiers (every run beats every run of a lower tier):")
        for i, tier in enumerate(self.tiers(), 1):
            print(f"  {i}: {', '.join(tier)}")

    def tiers(self) -> list[list[str]]:
        """Finest split of the runs into tiers, best first, such that every run of a tier has a claim over every
        run of every lower tier. Runs within a tier are in standings order. One tier if no such split exists.

        Such splits are nested (two crossing cuts would need a > b and b > a), and a run above a cut has more wins
        than any run below it, so the cuts are prefixes of the standings: check each one.
        """
        names = [s.name for s in self.standings()]
        out, start = [], 0
        for k in range(1, len(names) + 1):
            if k == len(names) or all((a, b) in self.claims for a in names[start:k] for b in names[k:]):
                out.append(names[start:k])
                start = k
        return out

    def grouped_claims(self) -> list[str]:
        """Claims as few lines like ``a > [b, c]`` / ``d < [a, b]``; a pair may appear twice.

        Greedy cover: each line is one run with all its wins (>) or all its losses (<);
        repeatedly take the line covering the most not-yet-shown pairs.
        """
        rank_of = {s.name: i for i, s in enumerate(self.standings())}  # best first
        lines: dict[tuple[str, str], set[tuple[str, str]]] = {}
        for a, b in self.claims:
            lines.setdefault((a, ">"), set()).add((a, b))
            lines.setdefault((b, "<"), set()).add((a, b))
        left, out = set(self.claims), []
        while left:
            (run, sign), pairs = max(lines.items(), key=lambda kv: (len(kv[1] & left), kv[0][1] == ">", -rank_of[kv[0][0]]))
            left -= pairs
            others = sorted((b if sign == ">" else a for a, b in pairs), key=rank_of.get)
            out.append(f"{run} {sign} [{', '.join(others)}]")
        return out

    def criterion(self) -> str:
        """What the claims guarantee, e.g. ``holm (P(any claim wrong) <= 0.1)``."""
        what = {"holm": "P(any claim wrong)", "ebh": "expected share of wrong claims", "none": "P(a pair's claim wrong)"}
        vs = f", only pairs with {self.vs}" if self.vs else ""
        return f"{self.correction} ({what.get(self.correction, 'error')} <= {self.alpha}{vs})"
