"""The picture at the top of the README: the same controller, run twice with different noise.

    pip install -e . pillow
    python scripts/make_luck.py render      # writes media/luck.webp and media/luck.mp4 (needs ffmpeg)

Every done / not done comes from results/closed_loop/, in the order stored there. The verdicts come
from robot_eval.compare on those files. The hand paths in the first seconds are re-run from the toy
environment and checked against the same files; the arm drawn behind the hand is only a drawing
(the toy model has a hand position, not link shapes). Fonts are the macOS ones named in visual_kit.py."""

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from robot_eval.benchmark import BenchmarkResult, BenchmarkSpec  # noqa: E402
from robot_eval.compare import compare  # noqa: E402
from robot_eval.env import Environment  # noqa: E402
from robot_eval.policies import build_policy  # noqa: E402
from visual_kit import *  # noqa: E402, F403

RUNS = ROOT / "results" / "closed_loop"
CLEAN = BenchmarkResult.load(RUNS / "scripted.json")
A = BenchmarkResult.load(RUNS / "scripted_noise_0.08.json")
B = BenchmarkResult.load(RUNS / "scripted_noise_0.08_1.json")
LUCK = compare(A, B, tolerance=0.05)
WORSE = compare(CLEAN, A, tolerance=0.05)
assert LUCK.verdict == "INCONCLUSIVE" and WORSE.verdict == "FAIL"
OK = [A.success_vector, B.success_vector]
N = len(OK[0])
PER = len(A.tasks[0].episodes)
TASKS = {"reach_near": "reach close", "reach_far": "reach far",
         "reach_precise": "reach exactly", "reach_and_close": "reach, then close the hand"}

# ---- one real test, replayed for the opening shot
TASK, EPISODE = 1, 4
spec = BenchmarkSpec.load(ROOT / "conf" / "reach_v1.yaml")
PATHS = []
for run in (A, B):
    stored = run.tasks[TASK].episodes[EPISODE]
    env, policy = Environment(spec.tasks[TASK]), build_policy(run.policy)
    obs = env.reset(stored.seed)
    policy.reset(stored.seed)
    path = [env.ee_position]
    while True:
        step = env.step(policy.act(obs))
        obs = step.observation
        path.append(env.ee_position)
        if step.done:
            break
    assert step.success == stored.success and len(path) - 1 == stored.steps
    PATHS.append(np.array(path))
    GOAL, TOL = env.goal_xyz, spec.tasks[TASK].position_tolerance

PX = (60, 680)          # left edge of each robot's half
PW = 540
NAMES = ("robot a", "robot b")
FILL_A, FILL_B, FILL_C = 2.3, 3.8, 8.0     # first half ticks fast, second half slower
ASK, REVEAL, TOOL, END = 8.3, 10.2, 12.4, 16.0


def words(s, x, y, text, size=30, color=INK, bold=False, anchor="mm", a=1.0):
    """Text that can fade (the kit's text ignores transparency, so blend with the background)."""
    if a > 0.02:
        s.text(x, y, text, size, mix(BG, color, min(a, 1)), bold, anchor=anchor)


def shown(t):
    """How many of the tests have ticked in at time t."""
    if t < FILL_B:
        return int(np.clip((t - FILL_A) / (FILL_B - FILL_A), 0, 1) * (N // 2))
    return N // 2 + int(np.clip((t - FILL_B) / (FILL_C - FILL_B), 0, 1) * (N // 2))


def mark(s, x, y, ok, a=1.0):
    if ok:
        s.dot(x, y, 9.5, BLUE, a)
    else:
        for d in (-1, 1):
            s.line([(x - 8, y - 8 * d), (x + 8, y + 8 * d)], ORANGE, 5, a)


def arm(s, i, t, a):
    """Side view: the hand follows the real path, the two arm pieces are drawn to meet it."""
    scale = 780
    bx, by = PX[i] + 160, 560

    def screen(p):
        return np.array([bx + (p[0] - 0.02) * scale, by - (p[2] - 0.12) * scale])

    path = PATHS[i]
    k = float(np.clip((t - 0.05) / 1.85, 0, 1)) * (len(path) - 1)
    j = min(int(k), len(path) - 2)
    hand = screen(path[j] + (path[j + 1] - path[j]) * (k - j))
    goal = screen(GOAL)
    s.dot(*goal, TOL * scale, None, a, outline=YELLOW, width=4)
    words(s, goal[0] + TOL * scale + 14, goal[1], "goal", 28, YELLOW, anchor="lm", a=a)
    trail = [screen(p) for p in path[: j + 1]] + [hand]
    s.line(trail, BLUE, 4, 0.55 * a)
    base = np.array([bx, by])
    v = hand - base
    d = float(np.linalg.norm(v))
    L = 265.0
    mid = base + v / 2
    n = np.array([v[1], -v[0]]) / d
    elbow = mid + n * np.sqrt(max(L * L - (d / 2) ** 2, 0))
    if elbow[1] > mid[1]:
        elbow = mid - n * np.sqrt(max(L * L - (d / 2) ** 2, 0))
    s.rect(bx - 44, by - 4, 88, 26, LINE, 8, a)
    for p, q, w in ((base, elbow, 26), (elbow, hand, 20)):
        s.line([tuple(p), tuple(q)], MUTED, w, a)
    for p, r in ((base, 19), (elbow, 17), (hand, 14)):
        s.dot(*p, r, INK, a)
    u = (hand - elbow) / np.linalg.norm(hand - elbow)
    w = np.array([-u[1], u[0]])
    for side in (-1, 1):
        root = hand + w * side * 13
        s.line([tuple(hand), tuple(root), tuple(root + u * 28)], INK, 7, a)


def grid(s, i, t, a):
    n = shown(t)
    x0 = PX[i] + 13
    for e in range(N):
        col, row = e % 20, e // 20
        x, y = x0 + col * 27, 196 + row * 27 + (row // 3) * 11
        if e < n:
            mark(s, x, y, OK[i][e], a)
        else:
            s.dot(x, y, 4, LINE, a)
    done = int(OK[i][:n].sum())
    big = f"{done}"
    words(s, PX[i], 604, big, 60, INK, True, "ls", a)
    words(s, PX[i] + s.width(big, 60, True) + 14, 604, f"of {n} done", 32, MUTED, anchor="ls", a=a)
    if n == N:
        words(s, PX[i] + PW, 604, f"{done / N:.0%}", 60, INK, True, "rs", a)


def draw(s, t):
    out = 1 - ramp(t, END - 0.35, END)
    if t >= TOOL:
        title = "so what does the tool say?"
    else:
        title = "which one is better?" if t >= ASK else "two robots. the same 240 tests."
    words(s, 640, 70, title, 54, bold=True, a=out)
    intro = 1 - ramp(t, 2.0, 2.3)
    board = ramp(t, 2.15, 2.4)
    dim = (1 - 0.88 * ramp(t, REVEAL - 0.1, REVEAL + 0.25)) * (1 - ramp(t, TOOL - 0.2, TOOL))
    for i in (0, 1):
        words(s, PX[i] + PW / 2, 145, NAMES[i], 40, bold=True, a=dim)
    if dim > 0:
        s.line([(640, 130), (640, 610)], LINE, 2, dim)
    if t < 2.3:
        for i in (0, 1):
            arm(s, i, t, intro)
        words(s, 640, 645, "one of the tests: get the hand into the ring", 30, MUTED, a=intro)
    if t >= 2.15 and dim > 0:
        for i in (0, 1):
            grid(s, i, t, board * dim)
    if FILL_A <= t < ASK:
        task = A.tasks[min(max(shown(t) - 1, 0) // PER, 3)].task_id
        words(s, 640, 645, f"now: {TASKS[task]}", 30, MUTED)
    if ASK <= t < REVEAL:
        low = round((LUCK.baseline_rate - LUCK.candidate_rate) * 100)
        words(s, 640, 645, f"robot b scored {low} points lower", 36, ORANGE, True,
              a=ramp(t, ASK, ASK + 0.3))
    if REVEAL <= t < TOOL:
        words(s, 640, 300, "same robot.", 100, bold=True, a=ramp(t, REVEAL, REVEAL + 0.25))
        words(s, 640, 420, "it was luck.", 100, YELLOW, True,
              a=ramp(t, REVEAL + 0.55, REVEAL + 0.8))
        words(s, 640, 535, "one program, run twice. only the random noise changed.", 34, MUTED,
              a=ramp(t, REVEAL + 0.9, REVEAL + 1.2))
    if t >= TOOL:
        a = ramp(t, TOOL, TOOL + 0.3) * out
        lo, hi = -LUCK.ci_low * 100, LUCK.ci_high * 100
        s.rect(90, 135, 1100, 235, CARD, 18, a)
        if a > 0.5:
            s.text(640, 180, "robot a against robot b", 32, MUTED, anchor="mm")
            s.text(640, 255, "? not enough proof", 66, YELLOW, True, anchor="mm")
            s.text(640, 328, f"b could be {lo:.1f} points worse, or {hi:.1f} points better", 32,
                   INK, anchor="mm")
        b = ramp(t, TOOL + 1.3, TOOL + 1.6) * out
        if b > 0:
            s.rect(90, 400, 1100, 235, CARD, 18, b)
        if b > 0.5:
            clean, noisy = int(CLEAN.success_vector.sum()), int(A.success_vector.sum())
            s.text(640, 445, "a change that really is worse: adding the noise at all", 32, MUTED,
                   anchor="mm")
            mark_w = s.width("fail. caught.", 66, True)
            x = 640 - (mark_w + 66) / 2
            for d in (-1, 1):
                s.line([(x, 520 - 20 * d), (x + 40, 520 + 20 * d)], RED, 11)
            s.text(x + 66, 520, "fail. caught.", 66, RED, True, anchor="lm")
            s.text(640, 593, f"without noise {clean} of {N} done, with it {noisy}: "
                   f"{-WORSE.difference * 100:.0f} points lower", 32, INK, anchor="mm")
    s.note("toy simulation, no real robot. results from results/. arm shape is a drawing.")
    if t < TOOL:
        mark(s, 1018, 690, True)
        s.text(1036, 690, "done", 26, MUTED, anchor="lm")
        mark(s, 1125, 690, False)
        s.text(1143, 690, "not done", 26, MUTED, anchor="lm")


if __name__ == "__main__":
    ticks = [(FILL_A + i * 0.19, "tick") for i in range(30) if FILL_A + i * 0.19 < FILL_C]
    main(draw, seconds=END, name="luck", out=ROOT / "media",
         sounds=ticks + [(ASK, "pop"), (REVEAL + 0.55, "bell"), (TOOL + 1.3, "thud")])
