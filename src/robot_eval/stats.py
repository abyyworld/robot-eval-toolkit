"""Statistics for comparing two policies evaluated on the same episodes.

Every function here assumes a matched-pairs design: episode ``i`` was run with
the same seed (same start state, same goal) for both policies. That is what
lets the comparison ignore episode difficulty, and it is why the functions take
two aligned arrays rather than two success rates.

What is here and why:

* ``mcnemar_exact``: exact two-sided McNemar test. Only discordant pairs
  (one policy succeeded, the other failed) carry information about which policy
  is better.
* ``newcombe_paired_diff``: Newcombe's (1998) score interval for a difference
  of paired proportions, his method 10 (Wilson intervals combined with a
  continuity-corrected correlation term). The default interval in
  ``compare``, because its coverage stays close to nominal at the sample sizes
  robot benchmarks actually use. ``examples/stats_calibration.py`` measures
  this rather than asserting it.
* ``paired_bootstrap_diff``: percentile bootstrap over pairs. Kept because it
  works for any per-episode metric (path length, time to success), not only
  binary success, and as the comparison the calibration study runs against.
* ``holm_adjust``: Holm (1979) step-down adjustment for testing several tasks at
  once.
* ``mcnemar_sample_size`` and ``noninferiority_sample_size``: how many paired
  episodes a study needs, from the expected rate of discordant pairs.
* ``two_proportion_sample_size``: the unpaired formula, kept only so the
  example can show how much pairing saves.

References
----------
McNemar, Q. (1947). Psychometrika 12(2), 153-157.
Newcombe, R. G. (1998). Improved confidence intervals for the difference
    between binomial proportions based on paired data. Statistics in Medicine
    17, 2635-2650.
Holm, S. (1979). A simple sequentially rejective multiple test procedure.
    Scandinavian Journal of Statistics 6(2), 65-70.
Connor, R. J. (1987). Sample size for testing differences in proportions for
    the paired-sample design. Biometrics 43(1), 207-211.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, lgamma, sqrt
from statistics import NormalDist

import numpy as np


def z_quantile(q: float) -> float:
    """Standard normal quantile."""
    return NormalDist().inv_cdf(q)


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0.0 or self.high < 0.0

    @property
    def width(self) -> float:
        return self.high - self.low

    def __str__(self) -> str:
        return f"{self.point:+.4f} [{self.low:+.4f}, {self.high:+.4f}]"


@dataclass(frozen=True)
class PairedCounts:
    """The 2x2 table of paired binary outcomes.

    ``both``: both succeeded. ``baseline_only``: only the baseline succeeded
    (a loss for the candidate). ``candidate_only``: only the candidate
    succeeded (a win). ``neither``: both failed.
    """

    both: int
    baseline_only: int
    candidate_only: int
    neither: int

    @property
    def n(self) -> int:
        return self.both + self.baseline_only + self.candidate_only + self.neither

    @property
    def discordant(self) -> int:
        return self.baseline_only + self.candidate_only

    @staticmethod
    def from_outcomes(baseline: np.ndarray, candidate: np.ndarray) -> PairedCounts:
        b = np.asarray(baseline).astype(bool)
        c = np.asarray(candidate).astype(bool)
        if b.shape != c.shape:
            raise ValueError(f"paired comparison needs equal lengths, got {b.shape} and {c.shape}")
        return PairedCounts(
            both=int(np.sum(b & c)),
            baseline_only=int(np.sum(b & ~c)),
            candidate_only=int(np.sum(~b & c)),
            neither=int(np.sum(~b & ~c)),
        )


# --------------------------------------------------------------------------
# intervals
# --------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: np.ndarray, n_samples: int = 10_000, seed: int = 17, alpha: float = 0.05
) -> Interval:
    """Percentile bootstrap CI for a mean."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return Interval(float("nan"), float("nan"), float("nan"))
    if values.size == 1:
        v = float(values[0])
        return Interval(v, v, v)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_samples, values.size))
    draws = values[idx].mean(axis=1)
    lo, hi = np.percentile(draws, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return Interval(float(values.mean()), float(lo), float(hi))


def paired_bootstrap_diff(
    baseline: np.ndarray,
    candidate: np.ndarray,
    n_samples: int = 10_000,
    seed: int = 17,
    alpha: float = 0.05,
) -> Interval:
    """Percentile bootstrap CI for mean(candidate) - mean(baseline).

    Resamples pairs, never the two arms independently: resampling the arms
    separately would throw away the pairing and put episode difficulty back
    into the interval.
    """
    baseline = np.asarray(baseline, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if baseline.shape != candidate.shape:
        raise ValueError(
            f"paired comparison needs equal lengths, got {baseline.shape} and {candidate.shape}"
        )
    return bootstrap_mean_ci(candidate - baseline, n_samples=n_samples, seed=seed, alpha=alpha)


def wilson_interval(successes, n, alpha: float = 0.05):
    """Wilson score interval for a binomial proportion. Accepts scalars or arrays."""
    z = z_quantile(1 - alpha / 2)
    k = np.asarray(successes, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n_arr
        denom = 1 + z * z / n_arr
        centre = (p + z * z / (2 * n_arr)) / denom
        half = z * np.sqrt(p * (1 - p) / n_arr + z * z / (4 * n_arr * n_arr)) / denom
    low = np.where(n_arr > 0, np.maximum(0.0, centre - half), 0.0)
    high = np.where(n_arr > 0, np.minimum(1.0, centre + half), 1.0)
    if low.ndim == 0:
        return (float(low), float(high))
    return low, high


def newcombe_paired_table(a, b, c, d, alpha: float = 0.05, correct_phi: bool = True):
    """Vectorised Newcombe (1998) interval for p_candidate - p_baseline.

    ``a``: both succeeded, ``b``: baseline only, ``c``: candidate only,
    ``d``: neither. Accepts scalars or equal-shape arrays and returns
    ``(theta, low, high)``.

    Square-and-add of the two Wilson intervals, corrected for the correlation
    between the paired outcomes. ``correct_phi=True`` is Newcombe's method 10:
    the numerator of the phi coefficient, ad - bc, is replaced by
    max(ad - bc - n/2, 0) when positive. ``correct_phi=False`` is his method 8,
    whose minimum coverage he reports as poor (0.64 at some parameter points).
    Checked against Newcombe's Table III in ``tests/test_stats.py``.
    """
    a, b, c, d = (np.asarray(x, dtype=np.float64) for x in (a, b, c, d))
    n = a + b + c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = (a + c) / n  # candidate
        p2 = (a + b) / n  # baseline
    l1, u1 = (np.asarray(x) for x in wilson_interval(a + c, n, alpha))
    l2, u2 = (np.asarray(x) for x in wilson_interval(a + b, n, alpha))

    # Phi coefficient of the 2x2 table, set to zero where a margin is empty.
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    numerator = a * d - b * c
    if correct_phi:
        numerator = np.where(numerator > 0, np.maximum(numerator - n / 2, 0.0), numerator)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(margins > 0, numerator / np.sqrt(np.where(margins > 0, margins, 1)), 0.0)

    theta = p1 - p2
    lower_sq = (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    upper_sq = (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    low = np.maximum(theta - np.sqrt(np.maximum(lower_sq, 0.0)), -1.0)
    high = np.minimum(theta + np.sqrt(np.maximum(upper_sq, 0.0)), 1.0)
    return theta, low, high


def newcombe_paired_diff_counts(
    counts: PairedCounts, alpha: float = 0.05, correct_phi: bool = True
) -> Interval:
    """Newcombe interval from a ``PairedCounts`` table. See ``newcombe_paired_table``."""
    if counts.n == 0:
        return Interval(float("nan"), float("nan"), float("nan"))
    theta, low, high = newcombe_paired_table(
        counts.both,
        counts.baseline_only,
        counts.candidate_only,
        counts.neither,
        alpha=alpha,
        correct_phi=correct_phi,
    )
    return Interval(float(theta), float(low), float(high))


def newcombe_paired_diff(
    baseline: np.ndarray, candidate: np.ndarray, alpha: float = 0.05, correct_phi: bool = True
) -> Interval:
    """Newcombe's paired interval for mean(candidate) - mean(baseline), binary outcomes."""
    counts = PairedCounts.from_outcomes(baseline, candidate)
    return newcombe_paired_diff_counts(counts, alpha, correct_phi)


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------


def binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided p-value for k successes out of n under p = 0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2.0 * tail))


def mcnemar_exact(baseline: np.ndarray, candidate: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary outcomes.

    Returns ``(wins, losses, p_value)``, where a win is an episode the candidate
    solved and the baseline did not.

    Exact binomial rather than the chi-squared approximation: benchmark suites
    often produce fewer than 25 discordant pairs, which is where the
    approximation is unreliable. With no discordant pairs the p-value is 1.0;
    the data say nothing about which policy is better.
    """
    counts = PairedCounts.from_outcomes(baseline, candidate)
    wins, losses = counts.candidate_only, counts.baseline_only
    return wins, losses, binomial_two_sided_p(wins, wins + losses)


def holm_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values (controls the familywise error rate).

    Reject hypothesis i at level alpha iff ``adjusted[i] <= alpha``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


# --------------------------------------------------------------------------
# sample size
# --------------------------------------------------------------------------


def mcnemar_sample_size(
    discordant_rate: float, difference: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Paired episodes needed for McNemar's test to detect ``difference``.

    Connor (1987). ``discordant_rate`` is the expected share of episodes on which
    the two policies disagree (p01 + p10); ``difference`` is p01 - p10, the
    change in success rate. The discordant rate is what makes pairing pay: two
    policies that fail on the same hard episodes disagree rarely, and few
    episodes are needed.
    """
    psi, delta = float(discordant_rate), abs(float(difference))
    if delta <= 0:
        raise ValueError("difference must be non-zero")
    if not delta <= psi <= 1:
        raise ValueError("need |difference| <= discordant_rate <= 1")
    za, zb = z_quantile(1 - alpha / 2), z_quantile(power)
    n = (za * sqrt(psi) + zb * sqrt(psi - delta**2)) ** 2 / delta**2
    return int(np.ceil(n))


def mcnemar_exact_power(
    n: int, p_baseline_only: float, p_candidate_only: float, alpha: float = 0.05
) -> float:
    """Exact power of the exact two-sided McNemar test with ``n`` paired episodes.

    Sums over every (losses, wins) outcome. Use it to check a ``mcnemar_sample_size``
    answer: because the exact test is conservative, the normal-approximation
    sample size usually delivers somewhat less than the requested power.
    """
    p10, p01 = float(p_baseline_only), float(p_candidate_only)
    if n <= 0:
        return 0.0
    lf = np.array([lgamma(k + 1) for k in range(n + 1)])
    # p-value of k wins among m discordant pairs, for every m <= n.
    p_table = np.ones((n + 1, n + 1))
    for m in range(1, n + 1):
        k = np.arange(m + 1)
        pmf = np.exp(lf[m] - lf[k] - lf[m - k] - m * np.log(2.0))
        cdf = np.cumsum(pmf)
        p_table[: m + 1, m] = np.minimum(1.0, 2.0 * cdf[np.minimum(k, m - k)])
    losses, wins = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
    keep = losses + wins <= n
    losses, wins = losses[keep], wins[keep]
    rest = n - losses - wins
    log_w = lf[n] - lf[losses] - lf[wins] - lf[rest]
    for count, prob in ((losses, p10), (wins, p01), (rest, 1 - p10 - p01)):
        log_w = log_w + (count * np.log(prob) if prob > 0 else np.where(count > 0, -np.inf, 0.0))
    weights = np.exp(log_w)
    return float(np.sum(weights * (p_table[wins, losses + wins] <= alpha)))


def noninferiority_sample_size(
    discordant_rate: float, margin: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Paired episodes needed to show the candidate is no worse than ``margin``.

    Normal approximation, assuming the two policies are in truth equally good:
    the interval half-width must shrink below the margin. Approximate on
    purpose; its job is to say whether a run is anywhere near big enough.
    """
    psi = max(float(discordant_rate), 1e-6)
    za, zb = z_quantile(1 - alpha / 2), z_quantile(power)
    return int(np.ceil((za + zb) ** 2 * psi / margin**2))


def two_proportion_sample_size(
    baseline_rate: float, difference: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Episodes per arm for two independent samples. For contrast with the paired design."""
    p1 = float(np.clip(baseline_rate, 1e-6, 1 - 1e-6))
    p2 = float(np.clip(baseline_rate + difference, 1e-6, 1 - 1e-6))
    p_bar = 0.5 * (p1 + p2)
    za, zb = z_quantile(1 - alpha / 2), z_quantile(power)
    numerator = za * sqrt(2 * p_bar * (1 - p_bar)) + zb * sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return int(np.ceil((numerator / max(abs(p2 - p1), 1e-9)) ** 2))
