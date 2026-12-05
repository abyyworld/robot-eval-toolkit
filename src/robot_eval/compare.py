"""Paired comparison of two benchmark runs, with a non-inferiority gate.

The question the gate answers: *is the candidate worse than the baseline by
more than ``tolerance``?* It is answered with a confidence interval on the
paired difference in success rate, not with the two point estimates.

Decision rule (overall), with ``[low, high]`` the two-sided 1 - alpha interval
for ``candidate - baseline``:

* ``FAIL`` if ``high < -tolerance``: even the optimistic end of the interval is
  a regression larger than the tolerance.
* ``PASS`` if ``low > -tolerance``: the interval rules out a regression larger
  than the tolerance (a standard non-inferiority test at level alpha / 2).
* ``INCONCLUSIVE`` otherwise. The run is too small to tell, and the report
  says roughly how many paired episodes would be needed.

Per-task checks run on top, because a candidate can hold its overall rate while
collapsing on one task. With ``k`` tasks, each per-task interval is computed at
level ``alpha / k`` (Bonferroni), so the chance that *any* task is falsely
flagged stays at or below alpha. Per-task McNemar p-values are reported with
Holm's adjustment for the same reason. A task counts as regressed only when its
adjusted interval lies entirely below ``-task_tolerance``. Any regressed task
fails the gate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np

from .benchmark import BenchmarkResult
from .stats import (
    Interval,
    PairedCounts,
    holm_adjust,
    mcnemar_exact,
    newcombe_paired_diff,
    noninferiority_sample_size,
    paired_bootstrap_diff,
)

Verdict = Literal["PASS", "FAIL", "INCONCLUSIVE"]
IntervalMethod = Literal["newcombe", "bootstrap"]


@dataclass
class TaskComparison:
    task_id: str
    n_episodes: int
    baseline_rate: float
    candidate_rate: float
    difference: float
    ci_low: float
    ci_high: float
    ci_level: float
    wins: int
    losses: int
    p_value: float
    p_holm: float
    regressed: bool


@dataclass
class Comparison:
    benchmark: str
    baseline_policy: str
    candidate_policy: str
    verdict: Verdict
    reasons: list[str] = field(default_factory=list)

    interval_method: str = "newcombe"
    alpha: float = 0.05
    n_episodes: int = 0
    baseline_rate: float = 0.0
    candidate_rate: float = 0.0
    difference: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    wins: int = 0
    losses: int = 0
    p_value: float = 1.0
    significant: bool = False

    tolerance: float = 0.0
    task_tolerance: float = 0.0
    tasks: list[TaskComparison] = field(default_factory=list)
    suggested_episodes: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tasks"] = [asdict(t) for t in self.tasks]
        return data

    def headline(self) -> str:
        return (
            f"{self.candidate_policy} vs {self.baseline_policy}: "
            f"{self.candidate_rate:.1%} vs {self.baseline_rate:.1%} "
            f"({self.difference:+.1%}, {1 - self.alpha:.0%} CI "
            f"[{self.ci_low:+.1%}, {self.ci_high:+.1%}]) -> {self.verdict}"
        )


def _check_paired(baseline: BenchmarkResult, candidate: BenchmarkResult) -> None:
    """Refuse to compare runs that are not actually paired."""
    if baseline.benchmark != candidate.benchmark:
        raise ValueError(f"different benchmarks: {baseline.benchmark!r} vs {candidate.benchmark!r}")
    if baseline.keys() != candidate.keys():
        raise ValueError(
            "the two runs did not evaluate the same (task, seed) episodes, so a "
            "paired comparison is invalid. Re-run both against the same suite."
        )


def paired_interval(
    baseline: np.ndarray,
    candidate: np.ndarray,
    *,
    alpha: float,
    method: IntervalMethod,
    bootstrap_samples: int = 10_000,
    seed: int = 17,
) -> Interval:
    if method == "newcombe":
        return newcombe_paired_diff(baseline, candidate, alpha=alpha)
    if method == "bootstrap":
        return paired_bootstrap_diff(
            baseline.astype(float),
            candidate.astype(float),
            n_samples=bootstrap_samples,
            seed=seed,
            alpha=alpha,
        )
    raise ValueError(f"unknown interval method {method!r}")


def compare(
    baseline: BenchmarkResult,
    candidate: BenchmarkResult,
    *,
    tolerance: float = 0.05,
    task_tolerance: float = 0.10,
    alpha: float = 0.05,
    interval_method: IntervalMethod = "newcombe",
    bootstrap_samples: int = 10_000,
    seed: int = 17,
) -> Comparison:
    """Paired comparison of two runs on the same suite, with a gate verdict."""
    _check_paired(baseline, candidate)

    base = baseline.success_vector
    cand = candidate.success_vector
    interval = paired_interval(
        base,
        cand,
        alpha=alpha,
        method=interval_method,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    wins, losses, p_value = mcnemar_exact(base, cand)

    result = Comparison(
        benchmark=baseline.benchmark,
        baseline_policy=baseline.policy,
        candidate_policy=candidate.policy,
        verdict="INCONCLUSIVE",
        interval_method=interval_method,
        alpha=alpha,
        n_episodes=int(base.size),
        baseline_rate=float(base.mean()),
        candidate_rate=float(cand.mean()),
        difference=float(cand.mean() - base.mean()),
        ci_low=interval.low,
        ci_high=interval.high,
        wins=wins,
        losses=losses,
        p_value=p_value,
        significant=p_value < alpha,
        tolerance=tolerance,
        task_tolerance=task_tolerance,
    )

    # -- per task, Bonferroni-adjusted intervals and Holm-adjusted p-values -----
    base_by_task = {t.task_id: t for t in baseline.tasks}
    k = max(len(candidate.tasks), 1)
    task_alpha = alpha / k
    raw: list[tuple[str, np.ndarray, np.ndarray, Interval, int, int, float]] = []
    for task in candidate.tasks:
        b = np.array([e.success for e in base_by_task[task.task_id].episodes], dtype=bool)
        c = np.array([e.success for e in task.episodes], dtype=bool)
        ci = paired_interval(
            b,
            c,
            alpha=task_alpha,
            method=interval_method,
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        t_wins, t_losses, t_p = mcnemar_exact(b, c)
        raw.append((task.task_id, b, c, ci, t_wins, t_losses, t_p))

    adjusted = holm_adjust([r[-1] for r in raw])
    for (task_id, b, c, ci, t_wins, t_losses, t_p), p_holm in zip(raw, adjusted, strict=True):
        result.tasks.append(
            TaskComparison(
                task_id=task_id,
                n_episodes=int(b.size),
                baseline_rate=float(b.mean()),
                candidate_rate=float(c.mean()),
                difference=float(c.mean() - b.mean()),
                ci_low=ci.low,
                ci_high=ci.high,
                ci_level=1 - task_alpha,
                wins=t_wins,
                losses=t_losses,
                p_value=t_p,
                p_holm=float(p_holm),
                regressed=ci.high < -task_tolerance,
            )
        )

    # -- verdict ----------------------------------------------------------
    level = f"{1 - alpha:.0%} CI"
    if interval.high < -tolerance:
        result.verdict = "FAIL"
        result.reasons.append(
            f"overall success rate fell {-result.difference:.1%}; the {level} upper "
            f"bound {interval.high:+.1%} is below the -{tolerance:.0%} tolerance"
        )
    for task in result.tasks:
        if task.regressed:
            result.verdict = "FAIL"
            result.reasons.append(
                f"task `{task.task_id}` fell {-task.difference:.1%}; its "
                f"{task.ci_level:.1%} CI upper bound {task.ci_high:+.1%} is below the "
                f"-{task_tolerance:.0%} per-task tolerance"
            )

    if result.verdict != "FAIL":
        if interval.low > -tolerance:
            result.verdict = "PASS"
            result.reasons.append(
                f"the {level} [{interval.low:+.1%}, {interval.high:+.1%}] rules out a "
                f"drop larger than {tolerance:.0%}, and no task regressed beyond "
                f"{task_tolerance:.0%}"
            )
        else:
            counts = PairedCounts.from_outcomes(base, cand)
            # Plan with the discordance actually observed, floored at one pair, so
            # a run with no disagreements still gets a finite suggestion.
            psi = max(counts.discordant, 1) / counts.n
            result.suggested_episodes = noninferiority_sample_size(psi, tolerance, alpha=alpha)
            result.reasons.append(
                f"the {level} [{interval.low:+.1%}, {interval.high:+.1%}] neither rules "
                f"out nor confirms a drop larger than {tolerance:.0%}: this run cannot "
                f"resolve the question. At the observed discordance rate ({psi:.1%}), "
                f"about {result.suggested_episodes} paired episodes would give 80% power."
            )

    return result
