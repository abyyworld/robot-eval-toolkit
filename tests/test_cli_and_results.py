"""The command line, and a check that the committed results can be regenerated."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_eval.benchmark import BenchmarkSpec, run_benchmark
from robot_eval.cli import main
from robot_eval.policies import build_policy
from robot_eval.synthetic_demos import make_demo

ROOT = Path(__file__).resolve().parents[1]
SUITE = str(ROOT / "conf" / "reach_v1.yaml")


@pytest.fixture(scope="module")
def small_suite(tmp_path_factory):
    path = tmp_path_factory.mktemp("suite") / "small.yaml"
    text = (
        (ROOT / "conf" / "reach_v1.yaml")
        .read_text()
        .replace("episodes_per_task: 60", "episodes_per_task: 10")
    )
    path.write_text(text)
    return str(path)


def test_run_and_compare_exit_codes(tmp_path, small_suite, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    assert main(["run", "scripted", "--suite", small_suite, "--out", str(a)]) == 0
    assert main(["run", "scripted+noise:0.12", "--suite", small_suite, "--out", str(b)]) == 0
    assert main(["compare", str(a), str(b)]) == 1  # FAIL
    assert main(["compare", str(a), str(a)]) == 2  # 40 episodes cannot resolve 5 points
    assert main(["compare", str(a), str(a), "--tolerance", "0.2", "--json"]) == 0
    out = capsys.readouterr().out
    assert '"verdict": "PASS"' in out


def test_power_command(capsys):
    assert (
        main(["power", "--discordant", "0.2", "--difference", "0.1", "--baseline-rate", "0.6"]) == 0
    )
    out = capsys.readouterr().out
    assert "155" in out and "unpaired" in out


def test_score_demos_reads_csv(tmp_path, capsys):
    demo = make_demo(np.random.default_rng(0), "saturation")
    cols = ["t"] + [f"q_{j}" for j in range(7)] + [f"act_q_{j}" for j in range(7)] + ["grip"]
    data = np.column_stack([demo.t, demo.q, demo.act, demo.grip])
    path = tmp_path / "ep_000.csv"
    np.savetxt(path, data, delimiter=",", header=",".join(cols), comments="")
    assert main(["score-demos", str(path)]) == 0
    assert "action_saturation" in capsys.readouterr().out


def test_cli_entry_point_runs_as_a_module():
    out = subprocess.run(
        [sys.executable, "-m", "robot_eval.cli", "--help"], capture_output=True, text=True
    )
    assert out.returncode == 0 and "compare" in out.stdout


# -- committed results ---------------------------------------------------------


def test_committed_closed_loop_run_regenerates():
    """Re-run one committed policy run and compare episode by episode."""
    committed = json.loads(
        (ROOT / "results" / "closed_loop" / "scripted_noise_0.08.json").read_text()
    )
    fresh = run_benchmark(BenchmarkSpec.load(SUITE), build_policy("scripted+noise:0.08")).to_dict()
    for t_old, t_new in zip(committed["tasks"], fresh["tasks"], strict=True):
        for e_old, e_new in zip(t_old["episodes"], t_new["episodes"], strict=True):
            assert e_old["seed"] == e_new["seed"]
            assert e_old["success"] == e_new["success"]
            assert e_old["steps"] == e_new["steps"]
            assert e_old["final_distance"] == pytest.approx(e_new["final_distance"], abs=1e-9)


def test_committed_demo_quality_table_regenerates(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "examples"))
    try:
        import demo_quality_check as example
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(example, "OUT", tmp_path)
    example.main()
    fresh = json.loads((tmp_path / "demo_quality.json").read_text())
    committed = json.loads((ROOT / "results" / "demo_quality.json").read_text())
    for defect, row in committed["by_defect"].items():
        assert fresh["by_defect"][defect]["flag_rate"] == pytest.approx(row["flag_rate"])
        assert fresh["by_defect"][defect]["tiers"] == row["tiers"]
