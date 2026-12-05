"""Tests for the statistics that the promotion decision rests on."""

from __future__ import annotations

import numpy as np
import pytest

from robot_eval.stats import (
    PairedCounts,
    bootstrap_mean_ci,
    holm_adjust,
    mcnemar_exact,
    mcnemar_exact_power,
    mcnemar_sample_size,
    newcombe_paired_diff,
    newcombe_paired_diff_counts,
    noninferiority_sample_size,
    paired_bootstrap_diff,
    two_proportion_sample_size,
    wilson_interval,
)


def test_mcnemar_ignores_concordant_pairs():
    """Episodes both policies solved carry no information about which is better.

    A test that counted them would report the same p-value for 5-vs-0 out of 10
    as for 5-vs-0 out of 10,000, which is exactly backwards.
    """
    baseline = np.array([True] * 5 + [False] * 5)
    candidate = np.array([True] * 5 + [True] * 5)
    wins, losses, p_small = mcnemar_exact(baseline, candidate)
    assert (wins, losses) == (5, 0)

    padding = np.array([True] * 1000)
    _, _, p_padded = mcnemar_exact(
        np.concatenate([baseline, padding]), np.concatenate([candidate, padding])
    )
    assert p_padded == pytest.approx(p_small), "concordant pairs changed the p-value"


def test_mcnemar_identical_policies_are_not_significant():
    outcomes = np.array([True, False, True, True, False] * 20)
    wins, losses, p = mcnemar_exact(outcomes, outcomes)
    assert (wins, losses) == (0, 0)
    # No disagreement is not evidence of equality; 1.0 is the honest answer.
    assert p == 1.0


def test_mcnemar_matches_the_binomial_by_hand():
    """10 discordant pairs, all won by the candidate: p = 2 * (1/2)^10."""
    baseline = np.array([False] * 10)
    candidate = np.array([True] * 10)
    wins, losses, p = mcnemar_exact(baseline, candidate)
    assert (wins, losses) == (10, 0)
    assert p == pytest.approx(2 * 0.5**10)


def test_mcnemar_is_symmetric():
    rng = np.random.default_rng(0)
    a = rng.random(200) > 0.4
    b = rng.random(200) > 0.5
    wins_ab, losses_ab, p_ab = mcnemar_exact(a, b)
    wins_ba, losses_ba, p_ba = mcnemar_exact(b, a)
    assert (wins_ab, losses_ab) == (losses_ba, wins_ba)
    assert p_ab == pytest.approx(p_ba)


def test_pairing_narrows_the_interval():
    """The point of paired evaluation, demonstrated.

    Episodes differ wildly in difficulty. Pairing removes that variance from the
    comparison; treating the two runs as independent samples leaves it in, and
    the interval is correspondingly wider for the same data.
    """
    rng = np.random.default_rng(7)
    difficulty = rng.normal(0, 1.0, 300)  # shared across both policies
    baseline = difficulty + rng.normal(0, 0.1, 300)
    candidate = difficulty + 0.15 + rng.normal(0, 0.1, 300)

    paired = paired_bootstrap_diff(baseline, candidate, n_samples=2000, seed=1)
    paired_width = paired.high - paired.low

    # Unpaired: bootstrap each arm separately and add the variances.
    a = bootstrap_mean_ci(baseline, n_samples=2000, seed=1)
    b = bootstrap_mean_ci(candidate, n_samples=2000, seed=1)
    unpaired_width = (b.high - b.low) + (a.high - a.low)

    assert paired_width < unpaired_width / 3
    assert paired.excludes_zero(), "a real 0.15 effect should be detected"


def test_paired_bootstrap_centres_on_the_true_difference():
    baseline = np.zeros(200)
    candidate = np.ones(200) * 0.2
    interval = paired_bootstrap_diff(baseline, candidate, n_samples=1000, seed=3)
    assert interval.point == pytest.approx(0.2)
    assert interval.low == pytest.approx(0.2)


def test_paired_bootstrap_rejects_unequal_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap_diff(np.zeros(10), np.zeros(11))


def test_no_difference_interval_contains_zero():
    rng = np.random.default_rng(11)
    outcomes = rng.random(400) > 0.5
    interval = paired_bootstrap_diff(outcomes.astype(float), outcomes.astype(float), n_samples=1000)
    assert not interval.excludes_zero()


def test_bootstrap_handles_degenerate_input():
    assert np.isnan(bootstrap_mean_ci(np.array([])).point)
    single = bootstrap_mean_ci(np.array([0.5]))
    assert single.point == single.low == single.high == 0.5


# -- Newcombe interval ---------------------------------------------------------

# Newcombe (1998), Statistics in Medicine 17:2635, Table III. Cells are
# (e, f, g, h) = (both, first only, second only, neither), the interval is for
# p_first - p_second. Method 8: no correction; method 10: corrected phi.
NEWCOMBE_TABLE_III = [
    ((36, 12, 2, 0), (0.0569, 0.3404), (0.0569, 0.3404)),
    ((20, 12, 2, 16), (0.0618, 0.3242), (0.0562, 0.3292)),
    ((18, 12, 2, 18), (0.0618, 0.3239), (0.0562, 0.3290)),
    ((36, 14, 0, 0), (0.1528, 0.4167), (0.1528, 0.4167)),
]


@pytest.mark.parametrize("cells,method8,method10", NEWCOMBE_TABLE_III)
def test_newcombe_matches_the_published_table(cells, method8, method10):
    e, f, g, h = cells
    # "first" is the candidate: candidate_only = f, baseline_only = g.
    counts = PairedCounts(both=e, baseline_only=g, candidate_only=f, neither=h)
    m8 = newcombe_paired_diff_counts(counts, correct_phi=False)
    m10 = newcombe_paired_diff_counts(counts, correct_phi=True)
    assert (m8.low, m8.high) == pytest.approx(method8, abs=5e-5)
    assert (m10.low, m10.high) == pytest.approx(method10, abs=5e-5)


def test_newcombe_from_outcomes_matches_counts():
    rng = np.random.default_rng(5)
    base = rng.random(120) < 0.7
    cand = base & (rng.random(120) < 0.9) | (~base & (rng.random(120) < 0.3))
    direct = newcombe_paired_diff(base, cand)
    via_counts = newcombe_paired_diff_counts(PairedCounts.from_outcomes(base, cand))
    assert direct == via_counts
    assert direct.point == pytest.approx(cand.mean() - base.mean())


def test_newcombe_is_antisymmetric_under_swapping_the_arms():
    rng = np.random.default_rng(9)
    a = rng.random(80) < 0.6
    b = rng.random(80) < 0.5
    ab, ba = newcombe_paired_diff(a, b), newcombe_paired_diff(b, a)
    assert ab.low == pytest.approx(-ba.high)
    assert ab.high == pytest.approx(-ba.low)


def test_newcombe_stays_inside_minus_one_to_one():
    worst = newcombe_paired_diff_counts(PairedCounts(0, 0, 10, 0))
    assert -1.0 <= worst.low <= worst.high <= 1.0
    assert worst.point == 1.0


def test_wilson_matches_a_hand_calculation():
    # 3/10 at 95%: the standard textbook value.
    low, high = wilson_interval(3, 10)
    assert low == pytest.approx(0.1078, abs=1e-4)
    assert high == pytest.approx(0.6032, abs=1e-4)


# -- multiplicity ------------------------------------------------------------


def test_holm_by_hand():
    # Sorted p: 0.01, 0.03, 0.04, 0.2 -> 4*0.01, 3*0.03, max(2*0.04, prev), 0.2
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.2])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.2])


def test_holm_is_never_below_raw_and_never_above_one():
    rng = np.random.default_rng(2)
    p = rng.random(10) ** 3
    adjusted = holm_adjust(p)
    assert np.all(adjusted >= p)
    assert np.all(adjusted <= 1.0)


# -- sample size -------------------------------------------------------------


def test_connor_sample_size_by_hand():
    # psi = 0.2, delta = 0.1: n = (1.96*sqrt(.2) + 0.8416*sqrt(.19))^2 / 0.01
    expected = (1.959964 * 0.2**0.5 + 0.841621 * 0.19**0.5) ** 2 / 0.01
    assert mcnemar_sample_size(0.2, 0.1) == int(np.ceil(expected))


def test_pairing_needs_fewer_episodes_when_policies_agree_often():
    paired = mcnemar_sample_size(discordant_rate=0.1, difference=0.05)
    unpaired = two_proportion_sample_size(baseline_rate=0.6, difference=0.05)
    assert paired < unpaired / 3


def test_exact_power_is_close_to_but_below_the_target_at_connors_n():
    """The exact test is conservative, so the approximation over-promises a little."""
    n = mcnemar_sample_size(0.2, 0.1)
    power = mcnemar_exact_power(n, p_baseline_only=0.05, p_candidate_only=0.15)
    assert 0.70 < power < 0.80
    assert mcnemar_exact_power(4 * n, 0.05, 0.15) > 0.99


def test_exact_power_under_the_null_is_the_size():
    size = mcnemar_exact_power(60, 0.1, 0.1)
    assert 0.0 < size <= 0.05


def test_noninferiority_size_grows_as_the_margin_shrinks():
    assert noninferiority_sample_size(0.1, 0.02) > 4 * noninferiority_sample_size(0.1, 0.05) - 5


def test_sample_size_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        mcnemar_sample_size(0.05, 0.1)
