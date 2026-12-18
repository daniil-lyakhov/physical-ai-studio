# Statistical Ranking of Robot Policies from Success/Failure Trials

## 1. Overview

**Goal.** Rank $K$ policies (e.g. an fp32 model and its quantized variants) using only binary outcomes: success or failure per episode.

**Guarantee.** With probability at least $1-\alpha$, **every** claim of the form "policy $i$ is better than policy $j$" is true. This holds at any time, so results can be inspected after every episode, and evaluation can stop as soon as the ranking is clear.

**Method in one line.** Run all policies on the same initial states, compare each pair only on the episodes where they disagree (McNemar), turn that into an anytime-valid p-value (a Beta-mixture likelihood ratio plus Ville's inequality), and correct for multiple comparisons with Holm.

**Properties**

| Property | Value |
|---|---|
| Input | $K \times N$ matrix of 0/1 outcomes; column $t$ uses the same initial state for all policies |
| Output | Set of pairs $(i, j)$ meaning "$i$ beats $j$"; undecided pairs are statistical ties |
| Error control | Family-wise error rate (FWER) $\le \alpha$, valid at any stopping time |
| Dependencies | NumPy and SciPy (both BSD) |
| Code size | About 25 lines |
| Novelty | None claimed. Each component is textbook (McNemar 1947, Robbins 1970, Ville 1939, Holm 1979). The only design choice made here is the prior (Section 3.3). |

---

## 2. Background

### 2.1 p-value

A test starts from a **null hypothesis** $H_0$ that we try to reject. Here $H_0$ is "policy $A$ is not better than $B$".

The **p-value** is the probability, computed assuming $H_0$ is true, of seeing data at least as extreme as the data observed. If we claim "$A > B$" only when $p \le \alpha$, then false claims happen at most a fraction $\alpha$ of the time when $H_0$ is true. A false claim of this kind is a **Type I error**.

A p-value is **not**:
- the probability that $H_0$ is true;
- the probability that $A$ is better;
- a measure of effect size.

### 2.2 Two pitfalls

| Pitfall | Effect | Remedy |
|---|---|---|
| **Multiple comparisons** | With $m$ tests each at level $\alpha$, the chance of at least one false claim can approach $\min(1, m\alpha)$. For 20 independent tests at 0.05 it is about 64%. | Control the **FWER** (chance of *any* false claim) with Holm's procedure. |
| **Peeking (optional stopping)** | A classical p-value is valid only at one pre-planned sample size. Checking repeatedly and stopping when $p \le \alpha$ pushes the false-claim rate toward 1. | Use an **anytime-valid** p-value: $\Pr_{H_0}(\exists t: p_t \le \alpha) \le \alpha$. |

### 2.3 e-values and Ville's inequality

An **e-process** $e_t$ is a non-negative sequence that starts at $e_0 = 1$ and, under $H_0$, does not grow in expectation. Formally it is a non-negative supermartingale. Intuitively it is the wealth of a gambler betting against $H_0$ in a game that is fair or unfavourable when $H_0$ holds.

**Ville's inequality:** $\Pr_{H_0}\big(\sup_t e_t \ge 1/\alpha\big) \le \alpha$.

Hence $p_t = 1 / \max_{s \le t} e_s$ is an anytime-valid p-value.

### 2.4 Prior

A **prior** is a weighting over possibilities, fixed **before** seeing the data. It states which possibilities we consider more likely, or want to be most sensitive to.

In Bayesian statistics the prior is combined with the data to produce a posterior belief. **Neither method in this document is Bayesian.** Here a prior is only a *weighting device* inside a frequentist test, with these consequences:

- **Validity (FWER $\le \alpha$) holds for any prior**, correct or not, as long as it is fixed before the data are seen.
- **Power** (how quickly true differences are detected) depends on the prior. A prior that matches reality detects differences sooner; a badly chosen one only costs extra episodes.
- **Choosing or changing the prior after looking at the data breaks validity**, because the prior then depends on the data.

Two different priors appear in this document.

| | Prior over effect size (this method, Section 3.2) | Prior over ordering (AnyRank, Section 4.1) |
|---|---|---|
| What it weights | Possible values of $q$, the probability that $A$ wins a disagreement | Possible rankings of the policies |
| Question it answers | "If $A$ is better, by how much?" | "Which pairs are we most likely to be able to separate?" |
| Where it acts | Inside a single pairwise test: averages likelihood ratios over $q$ | In the multiple-testing step: splits the error budget $\alpha$ across pairs |
| Default here | Uniform on $(\tfrac{1}{2}, 1)$: no effect size is favoured | $\gamma = 0$ (Holm): every pair gets an equal share of $\alpha$ |
| Benefit of an informative choice | Faster detection when the true effect is near the prior's mass | Faster ranking when the expected order (e.g. fp32 > int8 > int4) is right |

**Example (ordering prior).** We expect fp32 ≥ int8 ≥ int4, so the comparison fp32 > int4 is the most likely to be decided. An informative ordering prior gives that hypothesis a larger share of $\alpha$ (say $0.5\alpha$ instead of $\alpha/6$), so it is decided with fewer episodes. If the expectation is wrong, the other comparisons get less budget and take longer, but no false claims are added.

---

## 3. Method

### 3.1 Setup and hypotheses

Every policy is run on the same sequence of initial states. For a pair $(A, B)$, each episode $t$ gives one of four outcomes:

| $A$ | $B$ | Information about which policy is better |
|---|---|---|
| ✓ | ✓ | None |
| ✗ | ✗ | None |
| ✓ | ✗ | Evidence for $A$ |
| ✗ | ✓ | Evidence for $B$ |

Let $b$ = Pr(A ✓, B ✗) and $c$ = Pr(A ✗, B ✓). Then

$$
p_A - p_B = b - c
$$

so "A has a higher success rate than B" is equivalent to $b > c$. Among **discordant** episodes (the two policies disagree), $A$ wins with probability $q = b/(b+c)$. Therefore

$$
H_0^{(A,B)}: \quad p_A \le p_B \iff q \le \tfrac{1}{2}
$$

Concordant episodes carry no information about this hypothesis and are dropped. This is McNemar's test. Pairing on the initial state removes the variance caused by some scenes being easier than others, which is why it needs far fewer trials than comparing two independent success rates.

### 3.2 Anytime-valid pairwise test

After $n$ discordant episodes with $s$ wins for $A$, define

$$
e_n = \int_{1/2}^{1} 2 \cdot \frac{q^{s}(1-q)^{n-s}}{(1/2)^{n}} dq
$$

The factor 2 is the prior density: uniform on $(\tfrac{1}{2}, 1)$, see Section 3.3. In closed form:

$$
e_n = 2^{n+1} \cdot B(s+1, n-s+1) \cdot \big[1 - I_{1/2}(s+1, n-s+1)\big]
$$

where:
- $B$ is the Beta function;
- $I_x$ is the regularized incomplete Beta function (`scipy.special.betainc`).

The p-value is $p_n = \min\big(1, 1/\max_{k \le n} e_k\big)$.

**Interpretation.** $e_n$ is a likelihood ratio: "A wins disagreements at some rate $q > \tfrac{1}{2}$" versus "A wins exactly half". It is averaged over all $q \in (\tfrac{1}{2}, 1)$ with a uniform prior, so the size of the effect does not need to be guessed in advance.

**Why it is valid.**
For a fixed $q' \ge \tfrac{1}{2}$, each discordant episode multiplies the ratio by $2q'$ (if A wins) or $2(1-q')$ (if B wins). Under any $q \le \tfrac{1}{2}$, the expected factor is

$$
2\big(q q' + (1-q)(1-q')\big) = 2\big(q(2q'-1) + 1 - q'\big) \le 2\big(\tfrac{1}{2}(2q'-1) + 1 - q'\big) = 1
$$

Therefore:

1. Each fixed-$q'$ ratio is a non-negative supermartingale starting at 1.
2. A mixture of such supermartingales, with prior weights summing to 1, is again one.
3. By Ville's inequality, $p_n$ is anytime-valid for the composite null $q \le \tfrac{1}{2}$.
4. Skipping concordant episodes does not affect validity. Conditional on an episode being discordant, the win indicator is Bernoulli($q$) whatever happened before.

**Worked examples**

| Disagreements $n$ | Wins for $A$ ($s$) | $e_n$ | $p = 1/e_n$ |
|---|---|---|---|
| 20 | 12 | 0.6 | 1 (no evidence) |
| 20 | 16 | 20.5 | 0.049 |
| 40 | 30 | 63.2 | 0.016 |

**Approximate number of disagreements needed**, assuming $A$ wins a steady fraction of them:

| Fraction won by $A$ | $e \ge 10$ ($p \le 0.1$) | $e \ge 20$ ($p \le 0.05$) | $e \ge 200$ ($p \le 0.005$) |
|---|---|---|---|
| 0.6 | ~196 | ~236 | ~361 |
| 0.7 | ~38 | ~48 | ~78 |
| 0.8 | ~16 | ~17 | ~32 |
| 0.9 | ~9 | ~11 | ~15 |
| 1.0 | 5 | 7 | 11 |

With $K = 5$ and $\alpha = 0.1$, the strictest Holm threshold is $\alpha / 20 = 0.005$, so the last column is the relevant one.

### 3.3 Design choices

**Prior over $q$ (see Section 2.4): uniform on $(\tfrac{1}{2}, 1)$.** This is the factor 2 in the formula of Section 3.2: a density that is flat on $(\tfrac{1}{2}, 1)$ and integrates to 1. It is a neutral default that needs no tuning.

General form, for a $\mathrm{Beta}(a, b)$ prior truncated to $(\tfrac{1}{2}, 1)$:

$$
e_n = 2^{n} \cdot \frac{B(s+a, n-s+b) \cdot \big[1 - I_{1/2}(s+a, n-s+b)\big]}{B(a, b) \cdot \big[1 - I_{1/2}(a, b)\big]}
$$

- **Special case.** Setting $a = b = 1$ recovers Section 3.2.
- **Trade-off.** Mass near $\tfrac{1}{2}$ (e.g. $a = b = 20$) detects small differences, such as int4 vs int8, sooner but large differences later. Mass near 1 does the opposite.
- **Validity** holds for every choice, provided the prior is fixed **before** looking at the data.

**One-sided, ordered pairs.** Both $(i, j)$ and $(j, i)$ are tested. Equal policies then produce no claim, rather than a forced direction.

### 3.4 Multiple-comparison correction (Holm)

There are $m = K(K-1)$ ordered pairs, giving p-values $p_{(1)} \le \dots \le p_{(m)}$ in sorted order.

- Reject $H_{(k)}$ while $p_{(k)} \le \alpha / (m - k + 1)$.
- Stop at the first failure; all remaining pairs are left undecided.

Holm controls the FWER at $\alpha$ for **any** dependence between the p-values. Each $p_t$ is valid at any stopping time, so the combined procedure is also valid at any stopping time.

Holm is AnyRank with $\gamma = 0$, called AnyRank₀ (Section 4.1).

### 3.5 Implementation

```python
import numpy as np
from itertools import permutations
from scipy.special import betaln, betainc


def pvalue(a, b):
    """Anytime-valid p for H0: policy a is not better than b. a, b: paired 0/1 arrays."""
    d = a.astype(int) - b.astype(int)
    d = d[d != 0]                                   # discordant episodes only
    if len(d) == 0:
        return 1.0
    s = np.cumsum(d > 0)
    n = np.arange(1, len(d) + 1)
    with np.errstate(divide="ignore"):
        loge = (n + 1) * np.log(2) + betaln(s + 1, n - s + 1) + np.log1p(-betainc(s + 1, n - s + 1, 0.5))
    return min(1.0, np.exp(-loge.max()))


def rank(succ, alpha=0.1):
    """succ: (K, N) 0/1 array; column t = same initial state for all policies.
    Returns {(i, j): i beats j}. P(any returned pair is wrong) <= alpha at any stopping time."""
    hyps = list(permutations(range(len(succ)), 2))
    p = [pvalue(succ[i], succ[j]) for i, j in hyps]
    out = set()
    for k, idx in enumerate(np.argsort(p)):         # Holm
        if p[idx] > alpha / (len(hyps) - k):
            break
        out.add(hyps[idx])
    return out
```

`max` over the running e-process makes repeated calls on a growing `succ` consistent. Calling `rank` after every batch of episodes is safe.

### 3.6 Evaluation protocol (LIBERO)

1. Fix the list of initial states per task (LIBERO provides them) and **shuffle the episode order once** with a recorded seed. This keeps episodes exchangeable, so hard scenes are not clustered at the start.
2. Run every policy on episode $t$ before moving to $t+1$, or in batches, so that columns line up.
3. Fix $\alpha$ and the prior before collecting data.
4. Call `rank()` after each batch. Stop when the ranking is complete, or when the budget is reached.
5. Report the claimed pairs, $\alpha$, the number of episodes, and the per-policy success rates. Add per-policy confidence intervals if needed, e.g. Clopper–Pearson via `scipy.stats.binomtest(k, n).proportion_ci()`. These intervals are fixed-$N$ and need their own multiplicity correction if they are used for claims.

### 3.7 Assumptions

| Assumption | Why it matters | If violated |
|---|---|---|
| Same initial state for all policies in column $t$ | Pairing (Step 3.1) | Use an unpaired two-proportion test (Section 4.5) |
| Episodes independent across $t$ (pairs i.i.d.) | Supermartingale argument | Shuffle the order; avoid shared mutable simulator state between episodes |
| Binary outcome | Bernoulli model | For partial-credit scores, use a bounded-mean betting test (Section 4.4) |
| $\alpha$ and prior fixed in advance | Validity | Changing them after seeing data invalidates the guarantee |

Policy stochasticity (e.g. flow-matching noise) is allowed. It is part of the Bernoulli outcome.

### 3.8 Synthetic validation

Setup: 5 policies, $\alpha = 0.1$, 2,000 repetitions. Each episode has a shared difficulty $u \sim U(0,1)$. Policy $i$ succeeds if $0.5u + 0.5\varepsilon_i < p_i$, with independent noise $\varepsilon_i \sim U(0,1)$.

| True success rates | Episodes / policy | Observed FWER | Correct full ranking |
|---|---|---|---|
| 0.6 ×5 (all equal) | 200 | 0.040 | 0.96 (correctly no claims) |
| 0.9 / 0.7 / 0.5 / 0.3 / 0.1 | 200 | 0.000 | 0.999 |
| 0.8 / 0.7 / 0.6 / 0.5 / 0.4 | 500 | 0.000 | 0.977 |

The FWER stays below $\alpha$. Power depends on how correlated the policies' outcomes are across initial states. This simulation has strong correlation, so real-world power may be lower.

### 3.9 Limitations

- **Not peer-reviewed as a combination.** Each component is standard. The combination has been checked only on synthetic data.
- **No prior knowledge, no active sampling, no transitive inference.** These are the efficiency features of AnyRank (Section 4.1).
- **Holm is conservative** for $K(K-1)$ ordered pairs. For large $K$, consider the graphical procedure or closed testing.
- **Partial order only.** Close policies may stay tied within any reasonable budget.

---

## 4. Related methods and research

### 4.1 AnyRank

*Badithela, Snyder et al., CoRL 2026* ([arXiv 2610.14603](https://arxiv.org/abs/2610.14603))

AnyRank is a sequential graphical multiple-testing procedure (Bretz et al. 2009) built on anytime-valid pairwise tests.

| Component | Description |
|---|---|
| Pairwise test | STEP (binary outcomes) or N-SCORE (bounded scores), both from TRI |
| Graph initialization | Softmax prior over expected orderings with strength $\gamma$ (Eq. 5). $\gamma = 0$ gives Holm (AnyRank₀); $\gamma = \infty$ gives a fixed-sequence test (AnyRank∞). |
| Risk recycling | After a rejection, its $\alpha$ share is redistributed along graph edges (Eq. 2) |
| Active sampling | Chooses which pair to evaluate next (Eqs. 3–4) |
| Transitive closure | Infers additional pairs from rejected ones (Corollary 1) |
| Output modes | `ranking` and `ranking_no_ties` (default) |

**Licensing**

| Component | License | Implication |
|---|---|---|
| Paper | CC BY 4.0 | Free to read, implement from, and cite |
| `irom-princeton/AnyRank` code | MIT | Fine, but it does not run without the two packages below |
| `statistical-comparison-core` (TRI; N-SCORE, MirroredTestMixin) | CC BY-NC 4.0 | Non-commercial only |
| `sequentialized-barnard-tests` (TRI; STEP) | CC BY-NC 4.0 | Non-commercial only |

- **"Evaluation only" does not settle it.** NC terms restrict the purpose of use, not only distribution. Work done as an employee is arguably commercial, even on an open-source project.
- **CC licenses were not written for software**, which adds ambiguity.
- **Options:**
  1. Clean-room implementation from the papers, without reading the TRI code.
  2. Ask TRI for permission.
  3. Get legal review.
- **Never** add the NC packages to `pyproject.toml` or the lockfiles.
- Patent status is unknown. Ask Legal.

### 4.2 STEP (sequentialized Barnard test)

*Snyder et al., RSS 2025* ([arXiv 2503.10966](https://arxiv.org/abs/2503.10966); CC BY 4.0). AnyRank reference [47].

**How it works**
- Binary outcomes only, **unpaired**. The state after $n$ trials per policy is $(s_0, s_1, n)$, with $(n+1)^2$ possible states at step $n$.
- **Worst-case nulls:** $p_0 = p_1 = p$ on a grid of about 100 points in $(\epsilon, 1-\epsilon)$.
- **Offline, for each $n \le N_{max}$:**
  - Propagate the occupancy of not-yet-stopped states under each null (Eq. 8).
  - Solve the LP: $\max \mathbf 1^\top w$ s.t. $P_n w \le \sum_{k \le n} f(k)$, $0 \le w \le 1$ (Eq. 10), with a uniform budget $f(n) = \alpha^*/N_{max}$.
- **Online:** look up the current state in the precomputed rejection table.
- **Reported gain:** up to about 32% fewer trials than SAVI-type tests on hard pairs; about equal on easy pairs.

**Reimplementation estimate:** moderate, about 100–150 lines of NumPy plus `scipy.optimize.linprog` (HiGHS, BSD).

| Part | Effort | Notes |
|---|---|---|
| State propagation | Easy | Convolution with two Bernoulli trials |
| LP per step | Easy up to $N_{max} \approx 200$ | About 250k variables per step at $N_{max} = 500$; feasible with sparse HiGHS, but slow |
| Null grid and $\epsilon$ | Moderate | Supplement X-F2 only sketches it; pick $\epsilon$ conservatively and verify numerically |
| Monte Carlo Type I check | Easy | Mandatory: a bug silently breaks the guarantee |

**Risks**
1. **Eq. 9 is ambiguous** (cumulative versus incremental error budget). The Monte Carlo check resolves it.
2. **Randomized decisions:** fractional $w$ requires a seeded RNG.
3. **No p-value.** STEP is calibrated for one $\alpha$ and one $N_{max}$, while Holm and graphical procedures need decisions at the levels $\alpha/m, \alpha/(m-1), \dots$. Workaround: precompute one table per level, which is valid only if the rejection regions are nested.
4. **Binary only.**

When outcomes are paired (same initial state), the McNemar test in Section 3 uses information that STEP ignores. It can then need fewer trials than STEP, despite being simpler.

### 4.3 N-SCORE

AnyRank reference [44]. N-SCORE extends the STEP idea to bounded partial-credit scores. It is implemented only in the NC-licensed `statistical-comparison-core`. No open-source implementation is known, and it is not needed for binary outcomes.

### 4.4 Earlier prototype: betting on score differences

This works for any outcome in $[0, 1]$, including partial credit. It is based on Waudby-Smith & Ramdas (2023), uses paired differences $d_t = r_i - r_j \in [-1, 1]$, and applies Holm on top.

```python
def pvalue(d):
    """Anytime-valid p-value for H0: E[d] <= 0, d in [-1, 1]."""
    w = best = 1.0; s = s2 = 0.0
    for x in d:
        lam = min(max(s / (s2 + 1.0), 0.0), 0.5)  # bet size uses only past samples
        w *= 1 + lam * x
        best = max(best, w)
        s += x; s2 += x * x
    return min(1.0, 1.0 / best)
```

Synthetic results (5 policies, 500 Bernoulli rollouts each, $\alpha = 0.1$, 200 runs):

| True means | FWER | Correct full ranking |
|---|---|---|
| .1 .3 .5 .7 .9 | 0.000 | 98.5% |
| .2 .35 .45 .65 .9 | 0.000 | 38.5% |
| .2 .4 .4 .6 .8 (tie) | 0.005 | n/a (ties cannot be fully ranked) |

For binary outcomes, the McNemar version (Section 3) is preferred: its likelihood ratio is tailored to the Bernoulli model and it uses only informative episodes.

### 4.5 Open-source components

| Need | Option | License | Notes |
|---|---|---|---|
| Anytime-valid test for bounded scores | [`confseq`](https://github.com/gostevehoward/confseq) (Python/C++; Howard, Waudby-Smith, Ramdas) | MIT | Betting confidence sequences, always-valid p-values, beta-binomial mixtures. The README says it is early-stage. Compiled (Boost). |
| Anytime-valid test, two independent proportions | [`safestats`](https://CRAN.R-project.org/package=safestats) (R; Turner, Ly, Grünwald) | LGPL-3 | Safe 2×2 / two-proportion tests; the "SAVI" baseline in the STEP paper. R only. |
| Holm | [`statsmodels` `multipletests`](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html) | BSD-3 | Or the 5 lines in Section 3.5 |
| Graphical procedures (Bretz) | [`graphicalMCP`](https://CRAN.R-project.org/package=graphicalMCP), `gMCP` (R) | Not verified | Batch only. The update rule is about 20 lines to write. |
| Fixed-$N$ exact test, unpaired | `scipy.stats.barnard_exact`, `scipy.stats.boschloo_exact` | BSD-3 | Valid only at one pre-planned $N$ |
| Fixed-$N$ exact test, paired | `scipy.stats.binomtest` on the discordant counts (exact McNemar) | BSD-3 | Valid only at one pre-planned $N$ |
| STEP, N-SCORE | None known | — | Only the NC-licensed TRI packages exist |

### 4.6 Alternatives to the method as a whole

| Approach | What it does | Anytime-valid | Full ranking | Gap |
|---|---|---|---|---|
| **This method** (Section 3) | Paired McNemar e-process + Holm | Yes | Yes (partial order) | No prior, no active sampling |
| **AnyRank** | Graphical testing + STEP/N-SCORE | Yes | Yes | Depends on NC-licensed code |
| **Successive elimination / LUCB** (best-arm identification) | Drop arms that are clearly worse, using anytime confidence intervals | Yes | No (finds best / top-$k$) | Goal is the winner, not the order |
| **Racing** (Hoeffding races, F-race; [`irace`](https://CRAN.R-project.org/package=irace)) | Eliminate inferior candidates during evaluation | Hoeffding: yes; F-race: heuristic | No | Built for algorithm configuration; GPL ≥ 2 |
| **[`csranks`](https://CRAN.R-project.org/package=csranks)** (Mogstad, Romano, Shaikh, Wilhelm) | Simultaneous confidence sets for ranks | No (fixed $N$) | Yes | No early stopping; license not verified |
| **Fixed-$N$ pairwise tests + Holm** | Exact McNemar / Boschloo + Holm | No | Yes | Must fix $N$ in advance |
| **Online FDR** (LORD, SAFFRON; `onlineFDR`) | Sequential multiple testing | Yes | Indirectly | Controls the false discovery rate (FDR), not the FWER |
| **Elo / Bradley–Terry + bootstrap** | Leaderboard scores | No | Yes | No error guarantee |

### 4.7 Comparison summary

| | AnyRank | Betting prototype (4.4) | Paired McNemar (Section 3) |
|---|---|---|---|
| Outcome type | Binary (STEP) or bounded (N-SCORE) | Bounded $[0,1]$ | Binary |
| Data requirement | Independent episodes | Episodes paired by index | Same initial states across policies |
| Pairwise test | STEP / N-SCORE | Betting on differences | Beta-mixture on discordant pairs |
| Multiple testing | Graphical, with prior $\gamma$ | Holm | Holm |
| Active sampling | Yes | No | No |
| Transitive closure | Yes | No | No |
| Anytime-valid FWER $\le \alpha$ | Yes | Yes (synthetic check) | Yes (proof sketch + synthetic check) |
| Sample efficiency | Best for unpaired data | Lowest | Can beat AnyRank when outcomes are correlated across initial states |
| Peer-reviewed | Yes | Components only | Components only |
| License | MIT + CC BY-NC dependencies | Own code | Own code; SciPy (BSD) |

**Recommendation**
- **Simulation (LIBERO):** use Section 3. Episodes are cheap, so the missing efficiency features rarely matter.
- **Real robots with controllable resets:** use Section 3. Add a Bretz graph or active sampling only if the trial count is the bottleneck.
- **Real robots without pairing:** use `safestats`-style two-proportion e-values with Holm, or implement STEP from the paper (Section 4.2).

---

## 5. References

**Foundations**
- Wasserstein & Lazar (2016). *The ASA statement on p-values.* [doi:10.1080/00031305.2016.1154108](https://doi.org/10.1080/00031305.2016.1154108)
- [Family-wise error rate (Wikipedia)](https://en.wikipedia.org/wiki/Family-wise_error_rate)

**Components used**
- McNemar (1947). *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika. [doi:10.1007/BF02295996](https://doi.org/10.1007/BF02295996) · [Wikipedia](https://en.wikipedia.org/wiki/McNemar%27s_test)
- Ville (1939). *Étude critique de la notion de collectif.* [PDF](http://www.numdam.org/item/THESE_1939__218__1_0.pdf) · [Wikipedia](https://en.wikipedia.org/wiki/Ville%27s_inequality)
- Robbins (1970). *Statistical methods related to the law of the iterated logarithm.* Ann. Math. Statist. [doi:10.1214/aoms/1177696786](https://doi.org/10.1214/aoms/1177696786)
- Holm (1979). *A simple sequentially rejective multiple test procedure.* Scand. J. Statist. [JSTOR 4615733](https://www.jstor.org/stable/4615733) · [Wikipedia](https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method)

**Anytime-valid inference**
- Johari, Pekelis, Walsh. *Always valid inference: bringing sequential analysis to A/B testing.* [arXiv:1512.04922](https://arxiv.org/abs/1512.04922). The most practical introduction to the peeking problem.
- Ramdas, Grünwald, Vovk, Shafer (2023). *Game-theoretic statistics and safe anytime-valid inference.* Statistical Science. [arXiv:2210.01948](https://arxiv.org/abs/2210.01948)
- Ramdas & Wang (2025). *Hypothesis testing with e-values.* Foundations and Trends in Statistics. [arXiv:2410.23614](https://arxiv.org/abs/2410.23614)
- Howard, Ramdas, McAuliffe, Sekhon (2021). *Time-uniform, nonparametric, nonasymptotic confidence sequences.* Ann. Statist. [arXiv:1810.08240](https://arxiv.org/abs/1810.08240)
- Waudby-Smith & Ramdas (2023). *Estimating means of bounded random variables by betting.* JRSS-B. [arXiv:2010.09686](https://arxiv.org/abs/2010.09686)
- [e-values (Wikipedia)](https://en.wikipedia.org/wiki/E-values)

**Policy ranking**
- Badithela, Snyder et al. (2026). *AnyRank.* CoRL. [arXiv:2610.14603](https://arxiv.org/abs/2610.14603)
- Snyder et al. (2025). *STEP.* RSS. [arXiv:2503.10966](https://arxiv.org/abs/2503.10966)
- Bretz, Maurer, Brannath, Posch (2009). *A graphical approach to sequentially rejective multiple test procedures.* Statistics in Medicine. [doi:10.1002/sim.3495](https://doi.org/10.1002/sim.3495)
- Mogstad, Romano, Shaikh, Wilhelm (2024). *Inference for ranks with applications to mobility across neighbourhoods and academic achievement across countries.* Rev. Econ. Stud. [doi:10.1093/restud/rdad006](https://doi.org/10.1093/restud/rdad006)

**Software**
- [`scipy.special.betainc`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.betainc.html) · [`statsmodels` `multipletests`](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html) · [`confseq`](https://github.com/gostevehoward/confseq) · [`safestats`](https://CRAN.R-project.org/package=safestats) · [`graphicalMCP`](https://CRAN.R-project.org/package=graphicalMCP) · [`irace`](https://CRAN.R-project.org/package=irace) · [`csranks`](https://CRAN.R-project.org/package=csranks)
