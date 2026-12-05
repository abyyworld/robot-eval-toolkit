"""Environment invariants and the end-to-end regression gate.

The gate tests are the ones that matter: they inject a degradation of known
magnitude and assert the gate reaches the right verdict. Without them,
"the harness catches regressions" is an untested claim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robot_eval.benchmark import BenchmarkSpec, run_benchmark, run_episode
from robot_eval.compare import compare
from robot_eval.env import Environment, TaskSpec
from robot_eval.policies import build_policy

BENCHMARK = Path(__file__).resolve().parents[1] / "conf" / "reach_v1.yaml"


@pytest.fixture(scope="module")
def spec():
    return BenchmarkSpec.load(BENCHMARK)


@pytest.fixture(scope="module")
def fast_spec(spec):
    """A cut-down suite so the gate tests stay quick without losing the point."""
    return BenchmarkSpec(
        name=spec.name,
        episodes_per_task=25,
        seed_base=spec.seed_base,
        tasks=spec.tasks,
    )


# -- environment ------------------------------------------------------------


def test_same_seed_gives_an_identical_episode():
    """Determinism is what makes paired comparison valid."""
    task = TaskSpec(task_id="t")
    a, b = Environment(task), Environment(task)
    first, second = a.reset(42), b.reset(42)

    for key in first:
        assert np.array_equal(first[key], second[key]), f"{key} differed"
    assert a.goal_xyz.tolist() == b.goal_xyz.tolist()


def test_different_seeds_give_different_episodes():
    env = Environment(TaskSpec(task_id="t"))
    assert not np.array_equal(env.reset(1)["q"], env.reset(2)["q"])


def test_goals_respect_the_distance_band(spec):
    """An episode must never begin already solved."""
    for task in spec.tasks:
        env = Environment(task)
        distances = []
        for seed in spec.seeds_for(task):
            env.reset(seed)
            distances.append(env.start_distance)
        distances = np.array(distances)
        assert distances.min() > task.position_tolerance * 2, (
            f"{task.task_id}: closest goal was {distances.min():.3f} m, within "
            f"reach of a policy that does nothing"
        )


def test_actions_are_clipped_to_the_rig_limit():
    """A policy must not be able to teleport to the goal."""
    task = TaskSpec(task_id="t", action_limit=0.08)
    env = Environment(task)
    env.reset(0)
    before = env.q.copy()
    env.step(np.concatenate([np.full(7, 100.0), [1.0]]))
    assert np.all(np.abs(env.q - before) <= 0.08 + 1e-9)


def test_success_requires_holding_the_goal():
    """Touching the tolerance ball for one step is not a success."""
    task = TaskSpec(task_id="t", settle_steps=5)
    env = Environment(task)
    env.reset(0)
    # Teleport-free: drive straight to the goal with an oracle, then confirm the
    # first in-tolerance step does not immediately end the episode.
    policy = build_policy("scripted")
    policy.reset()
    observation = env.observation()
    first_reached_step = None
    for _ in range(task.max_steps):
        result = env.step(policy.act(observation))
        observation = result.observation
        if result.info["reached"] and first_reached_step is None:
            first_reached_step = result.info["steps"]
            assert not result.success, "success latched on first touch"
        if result.done:
            break
    assert first_reached_step is not None
    assert result.success
    assert result.info["steps"] >= first_reached_step + task.settle_steps - 1


# -- baselines --------------------------------------------------------------


def test_doing_nothing_scores_zero(fast_spec):
    """If this is above zero, the benchmark is measuring the environment."""
    result = run_benchmark(fast_spec, build_policy("zero"))
    assert result.overall_success_rate == 0.0


def test_random_barely_scores(fast_spec):
    result = run_benchmark(fast_spec, build_policy("random"))
    assert result.overall_success_rate < 0.05


def test_the_oracle_solves_every_task(fast_spec):
    """A task the oracle cannot solve makes every other score on it meaningless."""
    result = run_benchmark(fast_spec, build_policy("scripted"))
    for task in result.tasks:
        assert task.success_rate == 1.0, f"{task.task_id} unsolvable at {task.success_rate:.0%}"


# -- pairing ----------------------------------------------------------------


def test_two_runs_evaluate_identical_episodes(fast_spec):
    a = run_benchmark(fast_spec, build_policy("scripted"))
    b = run_benchmark(fast_spec, build_policy("random"))
    assert a.keys() == b.keys()


def test_seeds_are_stable_across_processes(spec):
    """Seeds must not depend on Python's per-process hash randomisation.

    This was a real bug: `seeds_for` used the builtin `hash()`, which Python
    salts per process. Within one process everything looked fine and the tests
    passed; across two CLI invocations every seed differed, so no two runs were
    ever comparable. Invisible in-process, which is why this test shells out.
    """
    import subprocess
    import sys

    script = (
        "from robot_eval.benchmark import BenchmarkSpec;"
        f"s=BenchmarkSpec.load({str(BENCHMARK)!r});"
        "print([s.seeds_for(t)[0] for t in s.tasks])"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(3)
    }
    assert len(runs) == 1, f"seeds differed between processes: {runs}"


def test_distinct_tasks_get_distinct_seeds(spec):
    """Otherwise per-task scores are correlated and the breakdown misleads."""
    firsts = [spec.seeds_for(t)[0] for t in spec.tasks]
    assert len(set(firsts)) == len(firsts)


def test_comparison_refuses_unpaired_runs(fast_spec, spec):
    """Different episode counts mean the pairing is a lie. Refuse, don't guess."""
    a = run_benchmark(fast_spec, build_policy("scripted"))
    smaller = BenchmarkSpec(
        name=spec.name, episodes_per_task=5, seed_base=spec.seed_base, tasks=spec.tasks
    )
    b = run_benchmark(smaller, build_policy("scripted"))

    with pytest.raises(ValueError, match="same"):
        compare(a, b)


def test_noisy_policy_noise_is_independent_across_episodes():
    """Regression test: noise used to restart from the same sequence every episode.

    That made each noise seed behave like a different policy, so a null
    comparison (same noise level, different seed) failed the gate by 20 points.
    """
    policy = build_policy("scripted+noise:0.1")
    obs = Environment(TaskSpec(task_id="t")).reset(0)
    policy.reset(1)
    first = policy.act(obs)
    policy.reset(2)
    second = policy.act(obs)
    policy.reset(1)
    again = policy.act(obs)
    assert not np.allclose(first, second)
    assert np.allclose(first, again)


# -- the gate ---------------------------------------------------------------


def test_identical_policy_passes(fast_spec):
    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted"))
    result = compare(baseline, candidate)

    assert result.verdict == "PASS"
    assert result.difference == 0.0
    assert (result.wins, result.losses) == (0, 0)
    # Newcombe gives a non-degenerate interval even with no disagreements.
    assert result.ci_low < 0 < result.ci_high


def test_a_real_regression_is_caught(fast_spec):
    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted+noise:0.12"))
    result = compare(baseline, candidate, tolerance=0.05)

    assert result.verdict == "FAIL"
    assert result.difference < -0.2
    assert result.ci_high < -0.05
    assert result.significant
    assert any("overall success rate fell" in r for r in result.reasons)


def test_a_per_task_collapse_is_caught_behind_a_loose_overall_tolerance(fast_spec):
    """A gate that only watched the average would wave this through."""
    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted+noise:0.08"))
    result = compare(baseline, candidate, tolerance=0.40, task_tolerance=0.10)

    assert result.ci_high > -0.40, "overall drop should be inside the loose tolerance"
    assert result.verdict == "FAIL"
    assert any(t.regressed for t in result.tasks)
    assert all(t.ci_level == pytest.approx(1 - 0.05 / 4) for t in result.tasks)


def _synthetic_run(policy: str, outcomes: list[bool], task_ids: tuple[str, ...] = ("reach_near",)):
    """A BenchmarkResult with explicit outcomes, split evenly across ``task_ids``."""
    from robot_eval.benchmark import BenchmarkResult, EpisodeResult, TaskResult

    chunks = np.array_split(np.array(outcomes, dtype=bool), len(task_ids))
    tasks = []
    for task_id, chunk in zip(task_ids, chunks, strict=True):
        episodes = [
            EpisodeResult(
                task_id=task_id,
                seed=1000 + i,
                success=bool(s),
                steps=50,
                final_distance=0.01 if s else 0.4,
                path_efficiency=0.9 if s else 0.0,
                timed_out=not s,
            )
            for i, s in enumerate(chunk)
        ]
        tasks.append(TaskResult(task_id=task_id, episodes=episodes))
    return BenchmarkResult(benchmark="reach_v1", policy=policy, tasks=tasks)


def test_underpowered_comparison_is_inconclusive_not_pass():
    """Eight episodes, one disagreement each way: the point estimate is zero, but
    the interval cannot rule out a 5-point drop."""
    baseline = _synthetic_run("baseline", [True, True, True, False, True, True, False, True])
    candidate = _synthetic_run("candidate", [True, True, False, True, True, True, False, True])
    result = compare(baseline, candidate, tolerance=0.05)

    assert result.verdict == "INCONCLUSIVE"
    assert result.ci_low < -0.05 < result.ci_high
    assert result.suggested_episodes and result.suggested_episodes > result.n_episodes
    assert any("cannot resolve" in r for r in result.reasons)


def test_a_clear_improvement_passes_on_a_small_sample():
    baseline = _synthetic_run("baseline", [False] * 20 + [True] * 5)
    candidate = _synthetic_run("candidate", [True] * 25)
    result = compare(baseline, candidate, tolerance=0.05)
    assert result.verdict == "PASS"
    assert result.difference > 0.5
    assert result.significant


def test_a_significant_but_small_drop_passes_non_inferiority():
    """Worse, and detectably so, but by less than the tolerance: that is a PASS."""
    base = [True] * 1000
    cand = [True] * 985 + [False] * 15
    result = compare(_synthetic_run("b", base), _synthetic_run("c", cand), tolerance=0.05)
    assert result.significant
    assert result.ci_high < 0
    assert result.verdict == "PASS"


def test_an_interval_straddling_the_tolerance_is_not_a_pass():
    """The old rule passed any interval narrower than twice the tolerance that
    excluded zero, even when its lower end was beyond the tolerance."""
    base = [True] * 400
    cand = [True] * 380 + [False] * 20  # -5%, interval straddles -5%
    result = compare(_synthetic_run("b", base), _synthetic_run("c", cand), tolerance=0.05)
    assert result.ci_low < -0.05 < result.ci_high
    assert result.verdict == "INCONCLUSIVE"


def test_bootstrap_interval_option_still_works(fast_spec):
    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted+noise:0.12"))
    result = compare(baseline, candidate, interval_method="bootstrap", bootstrap_samples=2000)
    assert result.interval_method == "bootstrap"
    assert result.verdict == "FAIL"


def test_holm_p_values_are_reported_per_task(fast_spec):
    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted+noise:0.12"))
    result = compare(baseline, candidate)
    for task in result.tasks:
        assert task.p_holm >= task.p_value


def test_results_round_trip_through_disk(tmp_path, fast_spec):
    from robot_eval.benchmark import BenchmarkResult

    original = run_benchmark(fast_spec, build_policy("scripted"))
    path = original.save(tmp_path / "run.json")
    reloaded = BenchmarkResult.load(path)

    assert reloaded.keys() == original.keys()
    assert reloaded.overall_success_rate == original.overall_success_rate
    assert len(reloaded.episodes) == len(original.episodes)


def test_reruns_are_byte_identical(tmp_path, fast_spec):
    """Committed results must be reproducible exactly, so nothing time-dependent is saved."""
    a = run_benchmark(fast_spec, build_policy("scripted+noise:0.08")).save(tmp_path / "a.json")
    b = run_benchmark(fast_spec, build_policy("scripted+noise:0.08")).save(tmp_path / "b.json")
    assert a.read_bytes() == b.read_bytes()


def test_report_renders(fast_spec):
    from robot_eval.report import render_comparison, render_run

    baseline = run_benchmark(fast_spec, build_policy("scripted"))
    candidate = run_benchmark(fast_spec, build_policy("scripted+noise:0.12"))
    markdown = render_comparison(compare(baseline, candidate))
    assert "FAIL" in markdown
    assert "Per task" in markdown
    assert "McNemar" in markdown
    assert "Wilson" in render_run(baseline)


def test_run_episode_terminates_on_a_stuck_policy():
    task = TaskSpec(task_id="t", max_steps=30)
    outcome = run_episode(Environment(task), build_policy("zero"), seed=0)
    assert outcome.steps == 30
    assert not outcome.success
    assert outcome.timed_out
