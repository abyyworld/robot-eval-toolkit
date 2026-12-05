"""Synthetic teleoperation demonstrations with one labelled defect each.

Used to test that each quality metric responds to the defect it targets, and to
measure how much the metrics respond to defects they do not target. Every
episode carries exactly one injected defect (or none), so detection rates and
false-flag rates can be read off directly.

This is a consistency check of the metrics against a generator written by the
same author, not evidence about real teleoperation data. The motion model is a
minimum-jerk reach between random joint waypoints plus smoothed tremor.
"""

from __future__ import annotations

import numpy as np

from .demo_quality import Demo, QualityConfig

N_JOINTS = 7
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])

DEFECTS = [
    "clean",
    "dropped_frames",
    "timing_jitter",
    "sensor_nan",
    "idle",
    "saturation",
    "tracker_glitch",
    "gripper_chatter",
    "follower_lag",
    "duration_outlier",
]

# The metric each defect is meant to trip. "clean" has none.
TARGET_METRIC = {
    "dropped_frames": "dropped_frame_rate",
    "timing_jitter": "timing_jitter",
    "sensor_nan": "nan_fraction",
    "idle": "idle_fraction",
    "saturation": "action_saturation",
    "tracker_glitch": "jerk_spike_rate",
    "gripper_chatter": "gripper_chatter_hz",
    "follower_lag": "tracking_error",
    "duration_outlier": "duration_zabs",
}

# Typical peak per-step displacement, as a fraction of the action limit.
NOMINAL_SPEED_FRACTION = 0.22


def _minimum_jerk(s: np.ndarray) -> np.ndarray:
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def _trajectory(rng: np.random.Generator, n_steps: int, action_limit: float) -> np.ndarray:
    n_waypoints = int(rng.integers(3, 6))
    n_segments = n_waypoints - 1
    segment_steps = max(n_steps // n_segments, 1)
    # Min-jerk peaks at 1.875x its mean velocity.
    displacement = NOMINAL_SPEED_FRACTION * action_limit * segment_steps / 1.875

    mid = 0.5 * (JOINT_LOWER + JOINT_UPPER)
    waypoints = np.empty((n_waypoints, N_JOINTS))
    waypoints[0] = np.clip(mid + rng.normal(0, 0.3, N_JOINTS), JOINT_LOWER, JOINT_UPPER)
    for i in range(1, n_waypoints):
        waypoints[i] = np.clip(
            waypoints[i - 1] + rng.normal(0, displacement, N_JOINTS), JOINT_LOWER, JOINT_UPPER
        )

    q = np.empty((n_steps, N_JOINTS))
    for i, seg in enumerate(np.array_split(np.arange(n_steps), n_segments)):
        if seg.size:
            s = _minimum_jerk(np.linspace(0, 1, seg.size))[:, None]
            q[seg] = waypoints[i] * (1 - s) + waypoints[i + 1] * s

    tremor = rng.normal(0, 0.004, size=(n_steps, N_JOINTS))
    kernel = np.ones(9) / 9
    for j in range(N_JOINTS):
        tremor[:, j] = np.convolve(tremor[:, j], kernel, mode="same")
    return np.clip(q + tremor, JOINT_LOWER, JOINT_UPPER)


def _gripper(rng: np.random.Generator, n_steps: int, chatter: bool) -> np.ndarray:
    g = np.ones(n_steps)
    close_at = int(n_steps * rng.uniform(0.25, 0.45))
    open_at = int(n_steps * rng.uniform(0.70, 0.90))
    g[close_at:open_at] = 0.0
    g = np.convolve(g, np.ones(5) / 5, mode="same")
    g[:2] = 1.0  # avoid the convolution's edge artefact at the start
    if chatter:
        # Indecision before the grasp: several aborted closes and re-opens.
        for _ in range(int(rng.integers(3, 8))):
            start = int(rng.integers(max(close_at - 40, 1), max(close_at, 2)))
            g[start : start + int(rng.integers(2, 5))] = rng.choice([0.0, 1.0])
    return np.clip(g, 0.0, 1.0)


def make_demo(
    rng: np.random.Generator,
    defect: str = "clean",
    cfg: QualityConfig | None = None,
    task_id: str = "reach_task",
    episode_id: str = "",
) -> Demo:
    """One demonstration with ``defect`` injected (see ``DEFECTS``)."""
    if defect not in DEFECTS:
        raise ValueError(f"unknown defect {defect!r}")
    cfg = cfg or QualityConfig()
    dt, limit = cfg.dt, cfg.action_limit

    duration = rng.uniform(5.0, 10.0)
    if defect == "duration_outlier":
        duration *= rng.choice([0.3, 3.0])
    n_steps = max(int(duration / dt), 25)

    q = _trajectory(rng, n_steps, limit)

    if defect == "idle":
        # The operator stops for 1 to 3 pauses covering 40% to 70% of the episode.
        share = rng.uniform(0.4, 0.7)
        n_pauses = int(rng.integers(1, 4))
        lengths = rng.multinomial(int(share * n_steps), np.ones(n_pauses) / n_pauses)
        starts = np.sort(rng.choice(n_steps - max(lengths), size=n_pauses, replace=False))
        new_q = []
        cursor = 0
        for start, length in zip(starts, lengths, strict=True):
            start = max(start, cursor)
            new_q.append(q[cursor:start])
            new_q.append(np.repeat(q[start : start + 1], length, axis=0))
            cursor = start
        new_q.append(q[cursor:])
        q = np.concatenate(new_q)[:n_steps]

    if defect == "tracker_glitch":
        # A discontinuous pose jump partway through: the tracker lost and
        # re-acquired the leader arm.
        idx = int(rng.integers(n_steps // 4, 3 * n_steps // 4))
        q[idx:] = np.clip(q[idx:] + rng.normal(0, 0.12, N_JOINTS), JOINT_LOWER, JOINT_UPPER)

    commanded = np.vstack([np.diff(q, axis=0), np.zeros((1, N_JOINTS))])
    if defect == "saturation":
        # The operator demanded more than the rig passes; the rig clips it, and
        # the follower executes the clipped command.
        commanded = np.clip(commanded * rng.uniform(3.0, 6.0), -limit, limit)
        q = q[0] + np.vstack([np.zeros((1, N_JOINTS)), np.cumsum(commanded[:-1], axis=0)])
        q = np.clip(q, JOINT_LOWER, JOINT_UPPER)
    commanded = np.clip(commanded, -limit, limit)
    # Small follower error on every demo: commanded and achieved never match exactly.
    commanded = commanded + rng.normal(0, 0.0005, commanded.shape)
    if defect == "follower_lag":
        # The follower realised only part of each command.
        commanded = np.clip(commanded / (1 - rng.uniform(0.3, 0.6)), -limit, limit)

    grip = _gripper(rng, n_steps, chatter=(defect == "gripper_chatter"))

    # A healthy rig still has a little timing noise.
    jitter = rng.uniform(0.25, 0.45) if defect == "timing_jitter" else 0.02
    t = np.arange(n_steps) * dt + rng.normal(0, jitter * dt, n_steps)
    t = np.maximum.accumulate(t) + 1e-6 * np.arange(n_steps)

    if defect == "sensor_nan":
        j = int(rng.integers(0, N_JOINTS))
        length = int(rng.uniform(0.05, 0.15) * n_steps)
        start = int(rng.integers(0, n_steps - length))
        q = q.copy()
        q[start : start + length, j] = np.nan

    if defect == "dropped_frames":
        keep = rng.random(n_steps) > rng.uniform(0.08, 0.20)
        keep[[0, -1]] = True
        t, q, commanded, grip = t[keep], q[keep], commanded[keep], grip[keep]

    return Demo(
        t=t,
        q=q,
        act=commanded,
        grip=grip,
        episode_id=episode_id,
        task_id=task_id,
        operator_id=defect,
    )


def make_corpus(
    n_per_defect: int, seed: int = 0, cfg: QualityConfig | None = None
) -> list[tuple[str, Demo]]:
    """``n_per_defect`` demos for every entry of ``DEFECTS``, all in one task."""
    rng = np.random.default_rng(seed)
    corpus = []
    for defect in DEFECTS:
        for i in range(n_per_defect):
            corpus.append((defect, make_demo(rng, defect, cfg, episode_id=f"{defect}_{i:03d}")))
    return corpus
