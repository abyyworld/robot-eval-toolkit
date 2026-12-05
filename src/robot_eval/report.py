"""Markdown rendering for benchmark runs and comparisons."""

from __future__ import annotations

from .benchmark import BenchmarkResult
from .compare import Comparison
from .stats import wilson_interval

CAVEAT = (
    "Toy kinematic environment with a placeholder forward-kinematics map. "
    "These are results about the evaluation harness, not about robots."
)


def render_run(result: BenchmarkResult) -> str:
    lines = [
        f"### `{result.policy}` on `{result.benchmark}`",
        "",
        "| Task | Episodes | Success | 95% Wilson CI | Mean steps (successes) |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for task in result.tasks:
        n = len(task.episodes)
        k = sum(e.success for e in task.episodes)
        lo, hi = wilson_interval(k, n)
        steps = task.mean_steps_on_success
        lines.append(
            f"| `{task.task_id}` | {n} | {k / n:.1%} | [{lo:.1%}, {hi:.1%}] | "
            f"{'' if steps is None else f'{steps:.1f}'} |"
        )
    n = len(result.episodes)
    k = int(result.success_vector.sum())
    lo, hi = wilson_interval(k, n)
    lines.append(f"| **overall** | {n} | **{k / n:.1%}** | [{lo:.1%}, {hi:.1%}] | |")
    lines += ["", f"_{CAVEAT}_", ""]
    return "\n".join(lines)


def render_comparison(c: Comparison) -> str:
    lines = [
        f"### {c.verdict}: `{c.candidate_policy}` vs `{c.baseline_policy}`",
        "",
        f"- Paired episodes: {c.n_episodes}",
        f"- Success: {c.candidate_rate:.1%} (candidate) vs {c.baseline_rate:.1%} (baseline)",
        f"- Difference: {c.difference:+.1%}, {1 - c.alpha:.0%} CI "
        f"[{c.ci_low:+.1%}, {c.ci_high:+.1%}] ({c.interval_method})",
        f"- McNemar exact: {c.wins} wins, {c.losses} losses, p = {c.p_value:.3g}",
        f"- Tolerance: overall -{c.tolerance:.0%}, per task -{c.task_tolerance:.0%}",
        "",
        "**Reasons**",
        "",
    ]
    lines += [f"- {r}" for r in c.reasons]
    if c.tasks:
        level = c.tasks[0].ci_level
        lines += [
            "",
            f"**Per task** (CIs at {level:.1%}, Bonferroni; p-values Holm-adjusted)",
            "",
            "| Task | Baseline | Candidate | Diff | CI | W/L | p (Holm) | Regressed |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | :---: |",
        ]
        for t in c.tasks:
            lines.append(
                f"| `{t.task_id}` | {t.baseline_rate:.1%} | {t.candidate_rate:.1%} | "
                f"{t.difference:+.1%} | [{t.ci_low:+.1%}, {t.ci_high:+.1%}] | "
                f"{t.wins}/{t.losses} | {t.p_holm:.3g} | {'yes' if t.regressed else ''} |"
            )
    lines += ["", f"_{CAVEAT}_", ""]
    return "\n".join(lines)
