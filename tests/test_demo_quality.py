"""Each test injects one defect into a hand-built clean demonstration and checks
that the metric meant to catch it responds. The control case is built by hand,
not drawn from the generator, so it provably has none of the defects."""

from __future__ import annotations

import numpy as np
import pytest

from robot_eval import demo_quality as dq
from robot_eval.synthetic_demos import DEFECTS, TARGET_METRIC, make_corpus, make_demo

CFG = dq.QualityConfig()
J = 7


def clean_demo(n_steps: int = 200) -> dq.Demo:
    t = np.arange(n_steps) * CFG.dt
    phase = np.linspace(0, 2 * np.pi, n_steps)
    q = np.column_stack([0.3 * np.sin(phase + j) for j in range(J)])
    act = np.vstack([np.diff(q, axis=0), np.zeros((1, J))])
    grip = np.where(np.arange(n_steps) < n_steps // 2, 1.0, 0.0)
    return dq.Demo(t=t, q=q, act=act, grip=grip, episode_id="clean", task_id="t")


def score(demo: dq.Demo, durations=None) -> dq.QualityReport:
    return dq.score_demo(demo, CFG, np.full(5, demo.duration_s) if durations is None else durations)


def test_clean_demo_scores_gold_with_no_flags():
    report = score(clean_demo())
    assert report.tier == "gold", report
    assert report.flags == []


def test_dropped_rows_are_counted_from_timestamp_gaps():
    d = clean_demo()
    rng = np.random.default_rng(0)
    keep = np.ones(d.n_steps, dtype=bool)
    keep[rng.choice(np.arange(1, d.n_steps - 1), size=24, replace=False)] = False
    d = dq.Demo(t=d.t[keep], q=d.q[keep], act=d.act[keep], grip=d.grip[keep], task_id="t")
    assert dq.dropped_frame_rate(d, CFG) == pytest.approx(24 / 200, abs=0.01)
    assert "dropped_frame_rate" in score(d).flags


def test_nan_rows_count_as_dropped_and_hard_reject_when_severe():
    d = clean_demo()
    d.q[:60, 2] = np.nan  # 30% of rows missing one joint
    report = score(d)
    assert report.tier == "reject"
    assert any("dropped_frame_rate" in r for r in report.hard_reject_reasons)


def test_timing_jitter_detected():
    d = clean_demo()
    rng = np.random.default_rng(1)
    d.t = d.t + rng.normal(0, 0.3 * CFG.dt, d.n_steps)
    d.t = np.maximum.accumulate(d.t) + 1e-6 * np.arange(d.n_steps)
    assert dq.timing_jitter(d, CFG) > dq.timing_jitter(clean_demo(), CFG) + 0.1


def test_idle_stretch_detected():
    d = clean_demo()
    d.q[80:] = d.q[80]  # operator stops for 60% of the episode
    assert dq.idle_fraction(d, CFG) > 0.5
    assert "idle_fraction" in score(d).flags


def test_action_saturation_detected():
    d = clean_demo()
    d.act[:] = CFG.action_limit
    assert dq.action_saturation(d, CFG) == pytest.approx(1.0)
    assert "action_saturation" in score(d).flags


def test_gripper_chatter_detected_and_noise_ignored():
    d = clean_demo()
    d.grip = np.tile([0.0, 1.0], d.n_steps // 2)
    assert dq.gripper_chatter_hz(d) > 1.0
    assert "gripper_chatter_hz" in score(d).flags

    noisy = clean_demo()
    noisy.grip = 0.5 + np.random.default_rng(1).normal(0, 0.03, noisy.n_steps)
    assert dq.gripper_chatter_hz(noisy) == 0.0


def test_tracking_error_responds_to_follower_lag():
    d = clean_demo()
    d.act = d.act * 3.0  # the follower realised a third of each command
    assert dq.tracking_error(d, CFG) > 10 * (dq.tracking_error(clean_demo(), CFG) + 1e-6)


def test_jerk_spike_responds_to_a_glitch():
    d = clean_demo()
    base = dq.jerk_spike_rate(d, CFG)
    d.act[100] = 0.5
    assert dq.jerk_spike_rate(d, CFG) > base


def test_duration_outlier():
    typical = np.asarray([8.0, 8.2, 7.9, 8.1, 8.3, 7.8])
    assert dq.duration_zabs(8.0, typical) < 1.0
    assert dq.duration_zabs(30.0, typical) > 5.0
    assert dq.duration_zabs(8.0, np.asarray([8.0, 9.0])) == 0.0


def test_penalty_is_clamped_and_handles_degenerate_anchors():
    assert dq.penalty_from(-5.0, 0.0, 1.0) == 0.0
    assert dq.penalty_from(0.5, 0.0, 1.0) == pytest.approx(0.5)
    assert dq.penalty_from(99.0, 0.0, 1.0) == 1.0
    assert dq.penalty_from(1.0, 2.0, 2.0) == 0.0
    assert dq.penalty_from(3.0, 2.0, 2.0) == 1.0


def test_robust_scale_ignores_outliers():
    rng = np.random.default_rng(0)
    clean = rng.normal(0.0, 1.0, 1000)
    contaminated = np.concatenate([clean, np.full(10, 1e6)])
    assert dq.robust_scale(clean) == pytest.approx(1.0, rel=0.1)
    assert dq.robust_scale(contaminated) == pytest.approx(dq.robust_scale(clean), rel=0.05)


# -- the synthetic generator ---------------------------------------------------


def test_generator_is_deterministic():
    a = make_demo(np.random.default_rng(3), "idle")
    b = make_demo(np.random.default_rng(3), "idle")
    assert np.array_equal(a.t, b.t) and np.array_equal(a.q, b.q, equal_nan=True)


def test_generator_clean_demos_raise_no_flags():
    corpus = make_corpus(20, seed=1)
    reports = dq.score_corpus([d for _, d in corpus])
    clean = [r for (k, _), r in zip(corpus, reports, strict=True) if k == "clean"]
    assert all(r.flags == [] for r in clean)


@pytest.mark.parametrize("defect", [d for d in DEFECTS if d != "clean"])
def test_each_defect_moves_its_target_metric(defect):
    """Weaker than "is flagged": some defects sit below their flag threshold
    (see results/demo_quality.md). This only checks the metric moves."""
    rng = np.random.default_rng(11)
    clean = [make_demo(rng, "clean") for _ in range(20)]
    bad = [make_demo(rng, defect) for _ in range(20)]
    reports = dq.score_corpus(clean + bad)
    metric = TARGET_METRIC[defect]
    clean_med = np.median([r.values[metric] for r in reports[:20]])
    bad_med = np.median([r.values[metric] for r in reports[20:]])
    assert bad_med > clean_med
