"""A toy, deterministic, closed-loop reach task for a 7-joint arm.

**What this is.** A kinematic environment: joints integrate commanded deltas
subject to joint limits and a per-step rate cap. There are no contacts, no
dynamics and no friction, and the forward-kinematics map below is a smooth
placeholder, not the kinematic chain of any real robot. Success rates from it
are results about the evaluation harness, not about robots.

**Why it is still useful.** It is closed-loop: the policy's action changes the
state, the next observation depends on that action, and errors compound over
an episode. That is the property offline action-error metrics cannot measure.
It is also deterministic given (task, seed), which is what makes paired
comparison valid.

Swapping in a physics simulator means implementing ``reset`` and ``step`` with
the same signatures; nothing in ``benchmark``, ``stats`` or ``compare`` depends
on what is behind them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_JOINTS = 7

# Joint limits (rad), taken from the published Franka Emika Panda limits so the
# state space has realistic ranges. Nothing else here models that robot.
JOINT_LOWER = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
JOINT_UPPER = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])


def forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Smooth, deterministic joint-space to Cartesian map (metres).

    A placeholder, not a real forward-kinematics chain. Only joints 0, 1 and 3
    move the end effector, and the map is compressive: large joint motions can
    produce small Cartesian motions. Task difficulty is therefore set in
    Cartesian distance (see ``TaskSpec``), not in joint space.
    """
    return np.array(
        [
            0.30 + 0.25 * np.sin(q[0]) * np.cos(q[1]),
            0.25 * np.sin(q[1]) * np.sin(q[0]),
            0.40 + 0.20 * np.cos(q[1] + q[3]),
        ]
    )


@dataclass
class TaskSpec:
    """One benchmark task. Difficulty is expressed in the tolerances, not in code."""

    task_id: str
    position_tolerance: float = 0.05  # metres to count as reached
    max_steps: int = 150
    requires_grasp: bool = False  # must also close the gripper at the target
    grasp_threshold: float = 0.3  # gripper opening below this counts as closed
    action_limit: float = 0.08  # rad per step

    # Difficulty is set by how far the goal is, in metres of end-effector travel.
    #
    # Specified in Cartesian space rather than as a joint-space offset because
    # the joint -> Cartesian map here is strongly compressive and saturating: a
    # 0.35 rad joint offset produces a median of only ~0.05 m of end-effector
    # motion, and three of the seven joints barely move the tip at all. Setting
    # difficulty in joint space therefore does not control difficulty, and it
    # was silently producing episodes that began already solved.
    goal_distance_min: float = 0.15
    goal_distance_max: float = 0.30

    # The policy must *hold* the goal for this many consecutive steps.
    #
    # Without it, success latches the instant the tolerance ball is touched, and
    # a policy emitting uniform noise wanders into it often enough to score 40%
    # on a suite it should score ~0% on. It also matches what a robot actually
    # needs to do: arriving at a grasp pose and immediately leaving is not a
    # successful grasp.
    settle_steps: int = 5

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class StepResult:
    observation: dict[str, np.ndarray]
    success: bool
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class Environment:
    """Deterministic given (task, seed). Same seed ⇒ byte-identical episode.

    Determinism is not a nicety here: it is what makes paired comparison between
    two checkpoints valid. Both policies must face the *same* problems, or the
    difference between them is partly the difference between their luck.
    """

    def __init__(self, task: TaskSpec) -> None:
        self.task = task
        self._rng = np.random.default_rng(0)
        self.reset(0)

    # -- lifecycle ---------------------------------------------------------

    def reset(self, seed: int) -> dict[str, np.ndarray]:
        self._rng = np.random.default_rng(seed)
        centre = 0.5 * (JOINT_LOWER + JOINT_UPPER)
        spread = 0.15 * (JOINT_UPPER - JOINT_LOWER)

        self.q = np.clip(
            centre + self._rng.uniform(-1, 1, N_JOINTS) * spread, JOINT_LOWER, JOINT_UPPER
        )
        self.dq = np.zeros(N_JOINTS)
        self.grip = 1.0
        self.prev_action = np.zeros(N_JOINTS + 1)
        self.steps = 0
        self.succeeded = False
        self.consecutive_in_tolerance = 0

        # Rejection-sample a goal whose end-effector distance from the start
        # falls in the task's band. Goals are drawn as full joint configurations
        # so they are reachable by construction: sampling a Cartesian point and
        # inverting would need a real IK solver, and an unreachable goal makes a
        # benchmark that measures nothing.
        start_xyz = self.ee_position
        goal_q, goal_xyz, best_error = None, None, np.inf
        lo, hi = self.task.goal_distance_min, self.task.goal_distance_max

        for _ in range(2000):
            candidate_q = self._rng.uniform(JOINT_LOWER, JOINT_UPPER)
            candidate_xyz = forward_kinematics(candidate_q)
            distance = float(np.linalg.norm(start_xyz - candidate_xyz))
            if lo <= distance <= hi:
                goal_q, goal_xyz = candidate_q, candidate_xyz
                break
            # Keep the closest near-miss, so an over-tight band degrades to the
            # best available goal rather than to an arbitrary one.
            error = max(lo - distance, distance - hi)
            if error < best_error:
                best_error, goal_q, goal_xyz = error, candidate_q, candidate_xyz

        self.goal_q = goal_q
        self.goal_xyz = goal_xyz
        self.start_distance = float(np.linalg.norm(start_xyz - self.goal_xyz))
        self.path_length = 0.0
        return self.observation()

    def step(self, action: np.ndarray) -> StepResult:
        """`action` is [7 joint deltas, gripper target]."""
        action = np.asarray(action, dtype=np.float64).ravel()
        if action.size != N_JOINTS + 1:
            raise ValueError(f"expected {N_JOINTS + 1} action dims, got {action.size}")

        # The rig clips commands; so does the environment. A policy that emits
        # enormous actions must not be able to teleport to the goal.
        delta = np.clip(action[:N_JOINTS], -self.task.action_limit, self.task.action_limit)
        previous_xyz = self.ee_position

        new_q = np.clip(self.q + delta, JOINT_LOWER, JOINT_UPPER)
        self.dq = (new_q - self.q) * 20.0  # control runs at 20 Hz
        self.q = new_q
        self.grip = float(np.clip(action[N_JOINTS], 0.0, 1.0))
        self.prev_action = np.concatenate([delta, [self.grip]])
        self.steps += 1
        self.path_length += float(np.linalg.norm(self.ee_position - previous_xyz))

        distance = float(np.linalg.norm(self.ee_position - self.goal_xyz))
        reached = distance <= self.task.position_tolerance
        grasped = (not self.task.requires_grasp) or self.grip <= self.task.grasp_threshold

        # Holding the goal is the success condition, not touching it. The
        # counter resets the moment either condition lapses, so a policy that
        # oscillates through the tolerance ball never accumulates a success.
        if reached and grasped:
            self.consecutive_in_tolerance += 1
        else:
            self.consecutive_in_tolerance = 0
        self.succeeded = self.consecutive_in_tolerance >= self.task.settle_steps

        done = self.succeeded or self.steps >= self.task.max_steps
        return StepResult(
            observation=self.observation(),
            success=self.succeeded,
            done=done,
            info={
                "distance": distance,
                "steps": self.steps,
                "reached": reached,
                "grasped": grasped,
                "settled_for": self.consecutive_in_tolerance,
            },
        )

    # -- state -------------------------------------------------------------

    @property
    def ee_position(self) -> np.ndarray:
        return forward_kinematics(self.q)

    def observation(self) -> dict[str, np.ndarray]:
        """Named observation channels.

        A dict rather than a flat vector, so a policy adapter selects channels
        by name and a mismatch fails loudly instead of silently feeding the
        wrong number into a slot.
        """
        half = 0.5 * self.q[5]
        quat = np.array([np.sin(half), 0.0, 0.0, np.cos(half)])
        quat = quat / np.linalg.norm(quat)
        return {
            "q": self.q.copy(),
            "dq": self.dq.copy(),
            "ee_pos": self.ee_position,
            "ee_quat": quat,
            "grip": np.array([self.grip]),
            "prev_act_q": self.prev_action[:N_JOINTS].copy(),
            "prev_act_grip": self.prev_action[N_JOINTS : N_JOINTS + 1].copy(),
            # Goal channels. A policy that ignores them cannot know where to go,
            # and should score near zero on this suite.
            "goal_pos": self.goal_xyz.copy(),
            "goal_q": self.goal_q.copy(),
        }

    def path_efficiency(self) -> float:
        """Straight-line distance over distance actually travelled, in [0, 1].

        Distinguishes a policy that reaches the goal directly from one that
        wanders into it. Both score 1.0 on success rate.
        """
        if self.path_length <= 1e-9:
            return 0.0
        return float(min(self.start_distance / self.path_length, 1.0))
