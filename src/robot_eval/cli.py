"""Command line: run a suite, compare two runs, plan a study, score demonstrations.

robot-eval run scripted --suite conf/reach_v1.yaml --out results/scripted.json
robot-eval compare results/a.json results/b.json --tolerance 0.05
robot-eval power --discordant 0.2 --difference 0.1
robot-eval score-demos demos/*.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .benchmark import BenchmarkResult, BenchmarkSpec, run_benchmark
from .compare import compare
from .demo_quality import Demo, QualityConfig, score_corpus
from .policies import build_policy
from .report import render_comparison, render_run
from .stats import (
    mcnemar_exact_power,
    mcnemar_sample_size,
    noninferiority_sample_size,
    two_proportion_sample_size,
)


def _cmd_run(args: argparse.Namespace) -> int:
    spec = BenchmarkSpec.load(args.suite)
    result = run_benchmark(spec, build_policy(args.policy))
    if args.out:
        result.save(Path(args.out))
    print(render_run(result))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare(
        BenchmarkResult.load(args.baseline),
        BenchmarkResult.load(args.candidate),
        tolerance=args.tolerance,
        task_tolerance=args.task_tolerance,
        alpha=args.alpha,
        interval_method=args.interval,
    )
    if args.json:
        print(json.dumps(comparison.to_dict(), indent=2))
    else:
        print(render_comparison(comparison))
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}[comparison.verdict]


def _cmd_power(args: argparse.Namespace) -> int:
    psi, delta = args.discordant, args.difference
    n = mcnemar_sample_size(psi, delta, args.alpha, args.power)
    exact = mcnemar_exact_power(n, (psi - delta) / 2, (psi + delta) / 2, args.alpha)
    print(f"paired episodes for McNemar (Connor 1987): {n}  (exact power at n: {exact:.3f})")
    print(
        f"paired episodes to show non-inferiority within {delta:.0%}: "
        f"{noninferiority_sample_size(psi, delta, args.alpha, args.power)}"
    )
    if args.baseline_rate is not None:
        unpaired = two_proportion_sample_size(args.baseline_rate, delta, args.alpha, args.power)
        print(f"unpaired episodes per arm, for comparison: {unpaired}")
    return 0


def load_demo_csv(path: Path) -> Demo:
    """CSV with columns t, q_0..q_{J-1}, act_q_0..act_q_{J-1}, optional grip.

    Optional ``task_id`` and ``operator_id`` columns are read from the first row.
    """
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    names = list(data.dtype.names or ())
    q_cols = sorted((c for c in names if c.startswith("q_")), key=lambda c: int(c[2:]))
    a_cols = sorted((c for c in names if c.startswith("act_q_")), key=lambda c: int(c[6:]))
    if "t" not in names or not q_cols or len(q_cols) != len(a_cols):
        raise ValueError(f"{path}: need columns t, q_0.., act_q_0.. (same count)")
    to_f = lambda cols: np.column_stack([data[c].astype(float) for c in cols])  # noqa: E731
    return Demo(
        t=data["t"].astype(float),
        q=to_f(q_cols),
        act=to_f(a_cols),
        grip=data["grip"].astype(float) if "grip" in names else None,
        episode_id=path.stem,
        task_id=str(data["task_id"][0]) if "task_id" in names else "default",
        operator_id=str(data["operator_id"][0]) if "operator_id" in names else "",
    )


def _cmd_score_demos(args: argparse.Namespace) -> int:
    cfg = QualityConfig(control_hz=args.hz, action_limit=args.action_limit)
    demos = [load_demo_csv(Path(p)) for p in args.paths]
    print("| Episode | Score | Tier | Flags |")
    print("| --- | ---: | --- | --- |")
    for r in score_corpus(demos, cfg):
        flags = ", ".join(r.flags + r.hard_reject_reasons)
        print(f"| {r.episode_id} | {r.score:.1f} | {r.tier} | {flags} |")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="robot-eval", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run a reference policy on a suite")
    p.add_argument("policy", help="zero | random | scripted | scripted+noise:SIGMA[:SEED]")
    p.add_argument("--suite", default="conf/reach_v1.yaml")
    p.add_argument("--out", help="write per-episode results to this JSON file")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("compare", help="paired comparison of two saved runs")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--tolerance", type=float, default=0.05)
    p.add_argument("--task-tolerance", type=float, default=0.10)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--interval", choices=["newcombe", "bootstrap"], default="newcombe")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser("power", help="paired sample size for a planned comparison")
    p.add_argument("--discordant", type=float, required=True, help="expected p01 + p10")
    p.add_argument("--difference", type=float, required=True, help="p01 - p10 to detect")
    p.add_argument("--baseline-rate", type=float, help="also show the unpaired n")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--power", type=float, default=0.8)
    p.set_defaults(func=_cmd_power)

    p = sub.add_parser("score-demos", help="quality checks for demonstration CSV files")
    p.add_argument("paths", nargs="+")
    p.add_argument("--hz", type=float, default=20.0, help="nominal control rate")
    p.add_argument("--action-limit", type=float, default=0.08, help="rad per step")
    p.set_defaults(func=_cmd_score_demos)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
