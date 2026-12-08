"""Anytime-valid ranking of policies from paired success/failure outcomes.

Method: paired McNemar e-process (Beta-mixture likelihood ratio) + Holm.
See policy_comparison_statistics.md for the derivation and assumptions.

Usage:
    from stat_comparison import rank, pvalue

    claims = rank({"fp32": s_fp32, "int8": s_int8, "int4": s_int4}, alpha=0.1)
    # e.g. {("fp32", "int4"), ("int8", "int4")}: each pair means "first beats second".
    # P(any returned claim is wrong) <= alpha, no matter when you call it.

Element t of every outcome array must come from the same initial state.
"""

from collections.abc import Mapping, Sequence
from itertools import permutations

import numpy as np
from scipy.special import betainc, betaln


def pvalue(a: Sequence[int], b: Sequence[int], prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """Anytime-valid p-value for H0: policy `a` is not better than policy `b`.

    a, b:  paired 0/1 outcomes; index t = same initial state for both.
    prior: Beta parameters of the prior over q = P(a wins | a and b disagree),
           truncated to (1/2, 1). (1, 1) = uniform. Must be fixed before seeing data.
    """
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"expected two 1-D arrays of equal length, got {a.shape} and {b.shape}")
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("outcomes must be 0/1")

    wins = (a > b)[a != b]  # discordant episodes only
    if wins.size == 0:
        return 1.0
    pa, pb = prior
    s = np.cumsum(wins)
    n = np.arange(1, wins.size + 1)
    with np.errstate(divide="ignore"):  # log(0) -> -inf is fine: zero evidence
        log_e = (
            n * np.log(2)
            + betaln(s + pa, n - s + pb) + np.log1p(-betainc(s + pa, n - s + pb, 0.5))
            - betaln(pa, pb) - np.log1p(-betainc(pa, pb, 0.5))
        )
    return float(min(1.0, np.exp(-log_e.max())))


def rank(
    outcomes: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    alpha: float = 0.1,
    prior: tuple[float, float] = (1.0, 1.0),
) -> set[tuple]:
    """Pairs (i, j) meaning "policy i beats policy j", with FWER <= alpha at any stopping time.

    outcomes: {name: 0/1 array} or a (K, N) array; all arrays aligned by initial state.
              Lengths may differ (e.g. a policy dropped early): each pair uses its common prefix.
    Pairs not returned are undecided (statistical ties).
    """
    if isinstance(outcomes, Mapping):
        names, rows = list(outcomes), list(outcomes.values())
    else:
        rows = list(outcomes)
        names = list(range(len(rows)))

    def p_pair(i: int, j: int) -> float:
        n = min(len(rows[i]), len(rows[j]))
        return pvalue(rows[i][:n], rows[j][:n], prior)

    hyps = list(permutations(range(len(rows)), 2))
    p = [p_pair(i, j) for i, j in hyps]
    claims = set()
    for k, idx in enumerate(np.argsort(p, kind="stable")):  # Holm
        if p[idx] > alpha / (len(hyps) - k):
            break
        i, j = hyps[idx]
        claims.add((names[i], names[j]))
    return claims


if __name__ == "__main__":
    # Self-test: closed form vs. numerical integral, then synthetic FWER and power.
    from scipy.integrate import quad
    from scipy.stats import beta

    s, n, pa, pb = 16, 20, 20.0, 20.0
    z = 1 - beta.cdf(0.5, pa, pb)
    e_num = quad(lambda q: beta.pdf(q, pa, pb) / z * 2**n * q**s * (1 - q) ** (n - s), 0.5, 1)[0]
    # Losses first, so the running max of e is reached at the last episode.
    assert np.isclose(1 / pvalue([0] * (n - s) + [1] * s, [1] * (n - s) + [0] * s, (pa, pb)), e_num)
    assert np.isclose(pvalue([0] * 4 + [1] * 16, [1] * 4 + [0] * 16), 0.049, atol=1e-3)

    rng = np.random.default_rng(0)

    def sim(rates, n_episodes, reps=500, alpha=0.1):
        rates = np.asarray(rates)
        truth = {(i, j) for i in range(len(rates)) for j in range(len(rates)) if rates[i] > rates[j]}
        wrong = full = 0
        for _ in range(reps):
            u = rng.random(n_episodes)  # shared per-episode difficulty
            succ = (0.5 * rng.random((len(rates), n_episodes)) + 0.5 * u < rates[:, None]).astype(int)
            claims = rank(succ, alpha)
            wrong += bool(claims - truth)
            full += claims == truth
        return wrong / reps, full / reps

    fwer, _ = sim([0.6] * 5, 200)
    assert fwer <= 0.1, fwer
    fwer, full = sim([0.9, 0.7, 0.5, 0.3, 0.1], 200)
    assert fwer <= 0.1 and full > 0.95, (fwer, full)
    print("ok")
