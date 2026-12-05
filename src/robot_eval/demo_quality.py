"""Signal-quality checks for teleoperated demonstrations.

Most of what makes a teleoperation demonstration unusable for behaviour cloning
can be measured from the logged trajectory alone. Each metric targets one
recognisable failure:

``dropped_frame_rate``
    Share of expected frames that are missing, either never logged (a gap in the
    timestamps) or logged with NaN in a joint or action channel.
``timing_jitter``
    Standard deviation of the logged control period, divided by the nominal
    period, over intervals that are not gaps. A compute-starved control loop
    makes every recorded velocity and delta wrong.
``nan_fraction``
    Share of missing cells in the channels this rig records.
``idle_fraction``
    Share of steps with the arm essentially stationary (the operator pausing).
``action_saturation``
    Share of steps with a commanded delta pinned at the rig's clip limit, so
    the recorded action is a censored version of what the operator wanted.
``jerk_spike_rate``
    Share of steps with a discontinuity in the commanded delta, thresholded
    against the episode's own median absolute deviation.
``gripper_chatter_hz``
    Hysteresis-debounced gripper open/close transitions per second.
``tracking_error``
    Mean absolute gap (rad) between the commanded joint delta and the delta the
    follower arm actually achieved.
``duration_zabs``
    Robust z-score of the episode's length against other episodes of its task.

Each value maps to a penalty in [0, 1] by linear interpolation between ``good``
and ``bad`` anchors; the score is ``100 * (1 - weighted mean penalty)`` and sets
a tier (gold, silver, reject). Hard-reject conditions apply independently of
the score. The anchors in ``DEFAULT_METRICS`` were hand-set against a synthetic
generator and have not been calibrated on real teleoperation data.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class MetricSpec:
    weight: float
    good: float
    bad: float
    flag_at: float


DEFAULT_METRICS: dict[str, MetricSpec] = {
    "dropped_frame_rate": MetricSpec(2.0, 0.00, 0.10, 0.05),
    "timing_jitter": MetricSpec(1.0, 0.05, 0.40, 0.30),
    "nan_fraction": MetricSpec(2.0, 0.00, 0.05, 0.01),
    "idle_fraction": MetricSpec(1.5, 0.10, 0.60, 0.50),
    "action_saturation": MetricSpec(1.5, 0.02, 0.30, 0.20),
    "jerk_spike_rate": MetricSpec(1.0, 0.00, 0.05, 0.03),
    "gripper_chatter_hz": MetricSpec(1.0, 0.05, 1.00, 0.60),
    "tracking_error": MetricSpec(2.0, 0.002, 0.030, 0.020),
    "duration_zabs": MetricSpec(0.5, 0.50, 3.00, 2.50),
}


@dataclass
class QualityConfig:
    control_hz: float = 20.0
    action_limit: float = 0.08  # rad per step
    idle_speed_eps: float = 0.02  # rad/s, L2 over joints
    jerk_spike_k: float = 12.0  # MAD multiples
    gap_factor: float = 1.5  # an interval longer than this many periods is a gap
    metrics: dict[str, MetricSpec] = field(default_factory=lambda: dict(DEFAULT_METRICS))
    gold: float = 85.0
    silver: float = 65.0
    max_nan_fraction: float = 0.10
    max_dropped_frame_rate: float = 0.25
    min_steps: int = 20

    @property
    def dt(self) -> float:
        return 1.0 / self.control_hz


@dataclass
class Demo:
    """One demonstration as logged: rows are control steps, possibly irregular.

    ``t``: (T,) timestamps in seconds. ``q``: (T, J) joint positions.
    ``act``: (T, J) commanded joint deltas per step. ``grip``: (T,) gripper
    opening in [0, 1], optional.
    """

    t: np.ndarray
    q: np.ndarray
    act: np.ndarray
    grip: np.ndarray | None = None
    episode_id: str = ""
    task_id: str = ""
    operator_id: str = ""

    @property
    def n_steps(self) -> int:
        return int(self.t.size)

    @property
    def duration_s(self) -> float:
        return float(self.t[-1] - self.t[0]) if self.t.size > 1 else 0.0


@dataclass
class QualityReport:
    episode_id: str
    task_id: str
    operator_id: str
    values: dict[str, float]
    penalties: dict[str, float]
    flags: list[str]
    hard_reject_reasons: list[str]
    score: float
    tier: str


def robust_scale(x: np.ndarray) -> float:
    """Median absolute deviation scaled to match a standard deviation.

    MAD rather than std because the outliers being detected would otherwise
    inflate their own threshold.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------


def _intervals(demo: Demo, cfg: QualityConfig) -> tuple[np.ndarray, np.ndarray]:
    dt = np.diff(np.asarray(demo.t, dtype=np.float64))
    regular = dt <= cfg.gap_factor * cfg.dt
    return dt, regular


def dropped_frame_rate(demo: Demo, cfg: QualityConfig) -> float:
    if demo.n_steps < 2:
        return 1.0
    dt, regular = _intervals(demo, cfg)
    missing_in_gaps = float(np.sum(np.maximum(np.round(dt[~regular] / cfg.dt) - 1, 0)))
    expected = demo.n_steps + missing_in_gaps
    bad_rows = ~np.isfinite(demo.q).all(axis=1) | ~np.isfinite(demo.act).all(axis=1)
    return float((missing_in_gaps + bad_rows.sum()) / expected)


def timing_jitter(demo: Demo, cfg: QualityConfig) -> float:
    dt, regular = _intervals(demo, cfg)
    dt = dt[regular]
    if dt.size < 2:
        return 0.0
    return float(np.std(dt) / cfg.dt)


def nan_fraction(demo: Demo) -> float:
    channels = [demo.q, demo.act] + ([demo.grip[:, None]] if demo.grip is not None else [])
    cells = np.concatenate([np.asarray(c, dtype=np.float64) for c in channels], axis=1)
    recorded = ~np.isnan(cells).all(axis=0)  # ignore channels the rig never records
    if not recorded.any():
        return 1.0
    return float(np.isnan(cells[:, recorded]).mean())


def _regular_velocity(demo: Demo, cfg: QualityConfig) -> np.ndarray:
    """Joint velocity over regular, fully observed intervals only."""
    dt, regular = _intervals(demo, cfg)
    dq = np.diff(demo.q, axis=0) / dt[:, None]
    ok = regular & np.isfinite(dq).all(axis=1)
    return dq[ok]


def idle_fraction(demo: Demo, cfg: QualityConfig) -> float:
    dq = _regular_velocity(demo, cfg)
    if dq.shape[0] == 0:
        return 1.0
    return float(np.mean(np.linalg.norm(dq, axis=1) < cfg.idle_speed_eps))


def action_saturation(demo: Demo, cfg: QualityConfig) -> float:
    peak = np.nanmax(np.abs(demo.act), axis=1) if demo.act.size else np.array([])
    peak = peak[np.isfinite(peak)]
    if peak.size == 0:
        return 0.0
    return float(np.mean(peak >= 0.98 * cfg.action_limit))


def jerk_spike_rate(demo: Demo, cfg: QualityConfig) -> float:
    """Share of steps containing a discontinuity in commanded motion.

    The threshold is per episode and per joint (median + k * MAD of the
    absolute change in commanded delta), so a fast demonstration and a slow one
    are held to the same relative smoothness.
    """
    act = np.asarray(demo.act, dtype=np.float64)
    if act.shape[0] < 3:
        return 0.0
    jerk = np.abs(np.diff(act, axis=0))
    spikes = np.zeros(jerk.shape[0], dtype=bool)
    for j in range(jerk.shape[1]):
        col = jerk[:, j]
        scale = robust_scale(col)
        if scale <= 0:
            continue
        spikes |= np.nan_to_num(col) > float(np.nanmedian(col)) + cfg.jerk_spike_k * scale
    return float(np.mean(spikes))


def gripper_chatter_hz(demo: Demo) -> float:
    """Gripper transitions per second, with hysteresis at 0.4 and 0.6."""
    if demo.grip is None or demo.duration_s <= 0:
        return 0.0
    g = np.asarray(demo.grip, dtype=np.float64)
    g = g[np.isfinite(g)]
    if g.size < 2:
        return 0.0
    state, transitions = g[0] > 0.5, 0
    for value in g[1:]:
        if state and value < 0.4:
            state, transitions = False, transitions + 1
        elif not state and value > 0.6:
            state, transitions = True, transitions + 1
    return float(transitions / demo.duration_s)


def tracking_error(demo: Demo, cfg: QualityConfig) -> float:
    """Mean |achieved delta - commanded delta| (rad) over regular intervals."""
    if demo.n_steps < 2:
        return 0.0
    _, regular = _intervals(demo, cfg)
    achieved = np.diff(demo.q, axis=0)
    err = np.abs(achieved - demo.act[:-1])[regular]
    err = err[np.isfinite(err)]
    return float(err.mean()) if err.size else 0.0


def duration_zabs(duration_s: float, task_durations: np.ndarray) -> float:
    """|robust z| of this episode's duration within its task. 0 with fewer than 3 episodes."""
    task_durations = np.asarray(task_durations, dtype=np.float64)
    if task_durations.size < 3:
        return 0.0
    scale = robust_scale(task_durations)
    if scale <= 0:
        return 0.0
    return float(abs(duration_s - float(np.median(task_durations))) / scale)


def compute_metrics(demo: Demo, cfg: QualityConfig, task_durations: np.ndarray) -> dict:
    return {
        "dropped_frame_rate": dropped_frame_rate(demo, cfg),
        "timing_jitter": timing_jitter(demo, cfg),
        "nan_fraction": nan_fraction(demo),
        "idle_fraction": idle_fraction(demo, cfg),
        "action_saturation": action_saturation(demo, cfg),
        "jerk_spike_rate": jerk_spike_rate(demo, cfg),
        "gripper_chatter_hz": gripper_chatter_hz(demo),
        "tracking_error": tracking_error(demo, cfg),
        "duration_zabs": duration_zabs(demo.duration_s, task_durations),
    }


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def penalty_from(value: float, good: float, bad: float) -> float:
    """Linear map from a raw metric value to a penalty in [0, 1]."""
    if bad == good:
        return 0.0 if value <= good else 1.0
    return float(np.clip((value - good) / (bad - good), 0.0, 1.0))


def score_demo(
    demo: Demo, cfg: QualityConfig | None = None, task_durations: np.ndarray | None = None
) -> QualityReport:
    cfg = cfg or QualityConfig()
    durations = np.asarray([] if task_durations is None else task_durations, dtype=np.float64)
    values = compute_metrics(demo, cfg, durations)

    penalties, flags = {}, []
    total_w = weighted = 0.0
    for name, spec in cfg.metrics.items():
        value = values[name]
        penalties[name] = penalty_from(value, spec.good, spec.bad)
        if value >= spec.flag_at:
            flags.append(name)
        total_w += spec.weight
        weighted += spec.weight * penalties[name]
    score = 100.0 * (1.0 - weighted / total_w) if total_w else 0.0

    reasons = []
    if values["nan_fraction"] > cfg.max_nan_fraction:
        reasons.append(f"nan_fraction={values['nan_fraction']:.3f}")
    if values["dropped_frame_rate"] > cfg.max_dropped_frame_rate:
        reasons.append(f"dropped_frame_rate={values['dropped_frame_rate']:.3f}")
    if demo.n_steps < cfg.min_steps:
        reasons.append(f"n_steps={demo.n_steps}")

    if reasons or score < cfg.silver:
        tier = "reject"
    elif score >= cfg.gold:
        tier = "gold"
    else:
        tier = "silver"

    return QualityReport(
        episode_id=demo.episode_id,
        task_id=demo.task_id,
        operator_id=demo.operator_id,
        values=values,
        penalties=penalties,
        flags=flags,
        hard_reject_reasons=reasons,
        score=round(score, 2),
        tier=tier,
    )


def score_corpus(demos: list[Demo], cfg: QualityConfig | None = None) -> list[QualityReport]:
    """Score every demo; ``duration_zabs`` compares each against its own task."""
    cfg = cfg or QualityConfig()
    by_task: dict[str, list[float]] = defaultdict(list)
    for d in demos:
        by_task[d.task_id].append(d.duration_s)
    return [score_demo(d, cfg, np.asarray(by_task[d.task_id])) for d in demos]
