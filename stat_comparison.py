"""Anytime-valid ranking of policies from paired success/failure outcomes.

Method: paired McNemar e-process (Beta-mixture likelihood ratio) + a multiple-comparison correction (Holm by default).
See policy_comparison_statistics.md for the derivation and assumptions.

Usage:
    from stat_comparison import rank, pvalue

    claims = rank({"fp32": s_fp32, "int8": s_int8, "int4": s_int4}, alpha=0.1)
    # e.g. {("fp32", "int4"), ("int8", "int4")}: each pair means "first beats second".
    # P(any returned claim is wrong) <= alpha, no matter when you call it.

Corrections (``rank(..., correction=...)``), from strict to loose:
    holm  P(any claim is wrong) <= alpha. Gets stricter with every added run.
    ebh   expected share of wrong claims <= alpha (e-BH on the current e-values). Depends far less on the run count.
    none  P(a given pair's claim is wrong) <= alpha, whatever the run count; no guarantee for the list as a whole.
``vs="fp"`` tests only the pairs with that run (fewer comparisons, so a looser bar for holm and ebh).

Element t of every outcome array must come from the same initial state.
"""

from collections.abc import Mapping, Sequence
from itertools import permutations

import numpy as np
from scipy.special import betainc, betaln


CORRECTIONS = ("holm", "ebh", "none")


def pvalue(a: Sequence[int], b: Sequence[int], prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """Anytime-valid p-value for H0: policy `a` is not better than policy `b`.

    a, b:  paired 0/1 outcomes; index t = same initial state for both.
    prior: Beta parameters of the prior over q = P(a wins | a and b disagree),
           truncated to (1/2, 1). (1, 1) = uniform. Must be fixed before seeing data.
    """
    return float(min(1.0, np.exp(-_log_e(a, b, prior).max())))


def evalue(a: Sequence[int], b: Sequence[int], prior: tuple[float, float] = (1.0, 1.0)) -> float:
    """Current value of the e-process behind ``pvalue`` (an e-value at any stopping time)."""
    return float(np.exp(_log_e(a, b, prior)[-1]))


def peak(a: Sequence[int], b: Sequence[int], prior: tuple[float, float] = (1.0, 1.0)) -> tuple[int, int, float]:
    """(a wins, b wins, p) up to where the evidence for "a beats b" peaked, i.e. the score ``pvalue`` is based on."""
    log_e = _log_e(a, b, prior)
    k = int(log_e.argmax())
    a, b = np.asarray(a), np.asarray(b)
    wins = (a > b)[a != b][: k + 1]
    return int(wins.sum()), int(wins.size - wins.sum()), float(min(1.0, np.exp(-log_e[k])))


def _log_e(a: Sequence[int], b: Sequence[int], prior: tuple[float, float]) -> np.ndarray:
    """log e-process after each discordant episode ([0.0] if there is none)."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"expected two 1-D arrays of equal length, got {a.shape} and {b.shape}")
    if not (np.isin(a, (0, 1)).all() and np.isin(b, (0, 1)).all()):
        raise ValueError("outcomes must be 0/1")

    wins = (a > b)[a != b]  # discordant episodes only
    if wins.size == 0:
        return np.zeros(1)
    pa, pb = prior
    s = np.cumsum(wins)
    n = np.arange(1, wins.size + 1)
    with np.errstate(divide="ignore"):  # log(0) -> -inf is fine: zero evidence
        return (
            n * np.log(2)
            + betaln(s + pa, n - s + pb) + np.log1p(-betainc(s + pa, n - s + pb, 0.5))
            - betaln(pa, pb) - np.log1p(-betainc(pa, pb, 0.5))
        )


def rank(
    outcomes: Mapping[str, Sequence[int]] | Sequence[Sequence[int]],
    alpha: float = 0.1,
    prior: tuple[float, float] = (1.0, 1.0),
    correction: str = "holm",
    vs: str | int | None = None,
) -> set[tuple]:
    """Pairs (i, j) meaning "policy i beats policy j", at level alpha (see ``correction``) at any stopping time.

    outcomes: {name: 0/1 array} or a (K, N) array; all arrays aligned by initial state.
              Lengths may differ (e.g. a policy dropped early): each pair uses its common prefix.
    vs:       only test the pairs with this policy.
    Pairs not returned are undecided (statistical ties).
    """
    if isinstance(outcomes, Mapping):
        names, rows = list(outcomes), list(outcomes.values())
    else:
        rows = list(outcomes)
        names = list(range(len(rows)))
    hyps = [(i, j) for i, j in permutations(range(len(rows)), 2) if vs is None or vs in (names[i], names[j])]
    m = len(hyps)

    def pair(i: int, j: int) -> tuple:
        n = min(len(rows[i]), len(rows[j]))
        return rows[i][:n], rows[j][:n], prior

    if correction == "holm":
        p = [pvalue(*pair(i, j)) for i, j in hyps]
        keep = []
        for k, idx in enumerate(np.argsort(p, kind="stable")):
            if p[idx] > alpha / (m - k):
                break
            keep.append(idx)
    elif correction == "ebh":
        e = [evalue(*pair(i, j)) for i, j in hyps]
        top = np.argsort(e, kind="stable")[::-1]
        k = max((r for r in range(1, m + 1) if e[top[r - 1]] >= m / (alpha * r)), default=0)
        keep = list(top[:k])
    elif correction == "none":  # alpha / 2 per direction: a pair of equal policies is wrongly decided w.p. <= alpha
        keep = [k for k, (i, j) in enumerate(hyps) if pvalue(*pair(i, j)) <= alpha / 2]
    else:
        msg = f"correction must be one of {CORRECTIONS}, got {correction!r}"
        raise ValueError(msg)
    return {(names[hyps[k][0]], names[hyps[k][1]]) for k in keep}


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

    def sim(rates, n_episodes, reps=500, alpha=0.1, correction="holm"):
        rates = np.asarray(rates)
        truth = {(i, j) for i in range(len(rates)) for j in range(len(rates)) if rates[i] > rates[j]}
        wrong = full = fdp = 0
        for _ in range(reps):
            u = rng.random(n_episodes)  # shared per-episode difficulty
            succ = (0.5 * rng.random((len(rates), n_episodes)) + 0.5 * u < rates[:, None]).astype(int)
            claims = rank(succ, alpha, correction=correction)
            wrong += bool(claims - truth)
            full += claims == truth
            fdp += len(claims - truth) / max(len(claims), 1)
        return wrong / reps, full / reps, fdp / reps

    fwer, _, _ = sim([0.6] * 5, 200)
    assert fwer <= 0.1, fwer
    fwer, full, _ = sim([0.9, 0.7, 0.5, 0.3, 0.1], 200)
    assert fwer <= 0.1 and full > 0.95, (fwer, full)
    _, _, fdr = sim([0.6, 0.6, 0.6, 0.5, 0.4], 200, correction="ebh")
    assert fdr <= 0.1, fdr
    wrong, _, _ = sim([0.6, 0.6], 200, correction="none")
    assert wrong <= 0.1, wrong
    print("ok")
