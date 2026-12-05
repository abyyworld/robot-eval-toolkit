"""Check the statistics against their stated error rates.

Everything here is computed exactly, by enumerating every possible 2x2 table of
paired outcomes and weighting it by its multinomial probability, except the
bootstrap (resampled, B = 2000 per table) and the Holm family-wise error rate
(Monte Carlo). No policies are run; the inputs are true cell probabilities.

Writes results/stats_calibration.json and results/stats_calibration.md.
Runs in about a minute on a laptop CPU.
"""

from __future__ import annotations

import json
import sys
import time
from itertools import product
from math import lgamma, sqrt
from pathlib import Path

import numpy as np

from robot_eval.stats import (
    holm_adjust,
    mcnemar_exact_power,
    mcnemar_sample_size,
    newcombe_paired_table,
    two_proportion_sample_size,
    z_quantile,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
ALPHA = 0.05
BOOT_B = 2000


# --------------------------------------------------------------------------
# enumeration helpers
# --------------------------------------------------------------------------


def cell_probs(p_base: float, p_cand: float, rho: float) -> tuple[float, float, float, float]:
    """(both, baseline only, candidate only, neither) with outcome correlation rho."""
    sd = sqrt(p_base * (1 - p_base) * p_cand * (1 - p_cand))
    p11 = p_base * p_cand + rho * sd
    p10 = p_base - p11
    p01 = p_cand - p11
    p00 = 1 - p11 - p10 - p01
    cells = (p11, p10, p01, p00)
    if min(cells) < -1e-12:
        raise ValueError(f"invalid cell probabilities {cells}")
    return tuple(max(c, 0.0) for c in cells)


def all_tables(n: int) -> tuple[np.ndarray, ...]:
    """Every (a, b, c, d) with a + b + c + d = n."""
    a_list, b_list, c_list = [], [], []
    for a in range(n + 1):
        for b in range(n - a + 1):
            c = np.arange(n - a - b + 1)
            a_list.append(np.full(c.size, a))
            b_list.append(np.full(c.size, b))
            c_list.append(c)
    a = np.concatenate(a_list)
    b = np.concatenate(b_list)
    c = np.concatenate(c_list)
    return a, b, c, n - a - b - c


def log_factorials(n: int) -> np.ndarray:
    return np.array([lgamma(k + 1) for k in range(n + 1)])


def multinomial_pmf(counts: list[np.ndarray], probs: tuple[float, ...], n: int) -> np.ndarray:
    lf = log_factorials(n)
    logp = np.full(counts[0].shape, lf[n])
    for k, p in zip(counts, probs, strict=True):
        logp -= lf[k]
        if p > 0:
            logp += k * np.log(p)
        else:
            logp = np.where(k > 0, -np.inf, logp)
    return np.exp(logp)


def mcnemar_p_table(n: int) -> np.ndarray:
    """P[k, m]: exact two-sided McNemar p-value for k wins among m discordant pairs."""
    lf = log_factorials(n)
    table = np.ones((n + 1, n + 1))
    for m in range(1, n + 1):
        k = np.arange(m + 1)
        pmf = np.exp(lf[m] - lf[k] - lf[m - k] - m * np.log(2.0))
        cdf = np.cumsum(pmf)
        table[: m + 1, m] = np.minimum(1.0, 2.0 * cdf[np.minimum(k, m - k)])
    return table


def wald_interval(a, b, c, d):
    n = a + b + c + d
    theta = (c - b) / n
    var = ((b + c) / n - theta**2) / n
    half = z_quantile(1 - ALPHA / 2) * np.sqrt(np.maximum(var, 0))
    return theta, theta - half, theta + half


def bootstrap_interval_bc(b: int, c: int, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap over pairs; for binary outcomes only (b, c, n) matter."""
    if b + c == 0:
        return 0.0, 0.0
    draws = rng.multinomial(n, [b / n, c / n, 1 - (b + c) / n], size=BOOT_B)
    diff = (draws[:, 1] - draws[:, 0]) / n
    lo, hi = np.percentile(diff, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(lo), float(hi)


# --------------------------------------------------------------------------
# studies
# --------------------------------------------------------------------------


def coverage_study() -> list[dict]:
    rows = []
    grid = product([30, 60, 240], [0.6, 0.9], [0.0, -0.05, -0.15], [0.2, 0.6])
    tables: dict[int, tuple[np.ndarray, ...]] = {}
    for n, p_base, diff, rho in grid:
        p_cand = p_base + diff
        try:
            probs = cell_probs(p_base, p_cand, rho)
        except ValueError:
            continue  # this correlation is impossible for these two rates
        if n not in tables:
            tables[n] = all_tables(n)
        a, b, c, d = tables[n]
        w = multinomial_pmf([a, b, c, d], probs, n)

        def cover(low, high, diff=diff, w=w):
            return float(np.sum(w * ((low <= diff + 1e-12) & (diff - 1e-12 <= high))))

        _, lo10, hi10 = newcombe_paired_table(a, b, c, d, ALPHA, correct_phi=True)
        _, lo8, hi8 = newcombe_paired_table(a, b, c, d, ALPHA, correct_phi=False)
        _, low_w, high_w = wald_interval(a, b, c, d)

        # Bootstrap: depends on (b, c) only. Enumerate (b, c) with non-negligible mass.
        keys = b * (n + 1) + c
        mass = np.bincount(keys, weights=w, minlength=(n + 1) ** 2)
        rng = np.random.default_rng(17)
        boot_cov = 0.0
        for key in np.nonzero(mass > 1e-9)[0]:
            bb, cc = divmod(int(key), n + 1)
            lo, hi = bootstrap_interval_bc(bb, cc, n, rng)
            if lo <= diff + 1e-12 and diff - 1e-12 <= hi:
                boot_cov += mass[key]

        rows.append(
            {
                "n": n,
                "p_baseline": p_base,
                "p_candidate": round(p_cand, 4),
                "difference": diff,
                "rho": rho,
                "discordant_rate": round(probs[1] + probs[2], 4),
                "newcombe10": cover(lo10, hi10),
                "newcombe8": cover(lo8, hi8),
                "wald": cover(low_w, high_w),
                "bootstrap": boot_cov,
            }
        )
        print(f"  coverage n={n} p_base={p_base} diff={diff} rho={rho}", file=sys.stderr)
    return rows


def mcnemar_size_study() -> list[dict]:
    """Exact type-I error of the exact McNemar test when the policies are equal."""
    rows = []
    for n in (30, 60, 240):
        ptab = mcnemar_p_table(n)
        a, b, c, d = all_tables(n)
        for psi in (0.05, 0.2):
            probs = (0.7 - psi / 2, psi / 2, psi / 2, 0.3 - psi / 2)
            w = multinomial_pmf([a, b, c, d], probs, n)
            reject = ptab[c, b + c] <= ALPHA
            rows.append({"n": n, "discordant_rate": psi, "type_I_error": float(np.sum(w * reject))})
    return rows


def power_study() -> list[dict]:
    """Connor's sample size vs the exact power of the exact McNemar test at that size."""
    rows = []
    for psi, delta, p_base in [
        (0.2, 0.1, 0.6),
        (0.1, 0.05, 0.6),
        (0.3, 0.1, 0.5),
        (0.12, 0.1, 0.8),
    ]:
        n = mcnemar_sample_size(psi, delta, ALPHA, 0.8)
        p01 = (psi + delta) / 2  # candidate only
        p10 = (psi - delta) / 2  # baseline only
        power = mcnemar_exact_power(n, p10, p01, ALPHA)
        rows.append(
            {
                "discordant_rate": psi,
                "difference": delta,
                "baseline_rate": p_base,
                "paired_n_connor": n,
                "exact_power_at_that_n": power,
                "unpaired_n_per_arm": two_proportion_sample_size(p_base, delta, ALPHA, 0.8),
            }
        )
    return rows


def gate_oc_study() -> list[dict]:
    """P(PASS / INCONCLUSIVE / FAIL) of the overall gate, by true difference."""
    rows = []
    n, tol, p_base, rho = 240, 0.05, 0.9, 0.5
    a, b, c, d = all_tables(n)
    _, low, high = newcombe_paired_table(a, b, c, d, ALPHA, correct_phi=True)
    for diff in (0.02, 0.0, -0.02, -0.05, -0.08, -0.12):
        w = multinomial_pmf([a, b, c, d], cell_probs(p_base, p_base + diff, rho), n)
        fail = high < -tol
        passed = (low > -tol) & ~fail
        rows.append(
            {
                "n": n,
                "tolerance": tol,
                "p_baseline": p_base,
                "rho": rho,
                "true_difference": diff,
                "P_pass": float(np.sum(w * passed)),
                "P_inconclusive": float(np.sum(w * ~(passed | fail))),
                "P_fail": float(np.sum(w * fail)),
            }
        )
    return rows


def multiplicity_study() -> dict:
    """Family-wise error over 4 tasks of 60 paired episodes each."""
    k, n, task_tol = 4, 60, 0.10
    a, b, c, d = all_tables(n)
    out: dict = {"tasks": k, "episodes_per_task": n}

    # (1) Per-task regression flag at the boundary of the per-task tolerance:
    # every task truly 10 points worse. A flag here is a false alarm.
    probs = cell_probs(0.8, 0.8 - task_tol, 0.5)
    w = multinomial_pmf([a, b, c, d], probs, n)
    for label, level in (("unadjusted", ALPHA), ("bonferroni", ALPHA / k)):
        _, _, high = newcombe_paired_table(a, b, c, d, level, correct_phi=True)
        r = float(np.sum(w * (high < -task_tol)))
        out[f"regression_flag_{label}"] = {"per_task": r, "any_task": 1 - (1 - r) ** k}

    # (2) McNemar on 4 tasks where the policies are truly equal.
    probs0 = cell_probs(0.7, 0.7, 0.5)
    rng = np.random.default_rng(3)
    reps = 20_000
    ptab = mcnemar_p_table(n)
    any_raw = any_holm = 0
    draws = rng.multinomial(n, probs0, size=(reps, k))
    for rep in range(reps):
        bs, cs = draws[rep, :, 1], draws[rep, :, 2]
        p = ptab[cs, bs + cs]
        any_raw += bool((p <= ALPHA).any())
        any_holm += bool((holm_adjust(p) <= ALPHA).any())
    out["mcnemar_any_task_raw"] = any_raw / reps
    out["mcnemar_any_task_holm"] = any_holm / reps
    out["mcnemar_monte_carlo_reps"] = reps
    return out


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def render(results: dict) -> str:
    cov = results["coverage"]
    lines = [
        "# Calibration of the paired statistics",
        "",
        "Generated by `examples/stats_calibration.py`. Exact enumeration over all",
        "2x2 tables unless noted. Nominal level 95% / alpha = 0.05.",
        "",
        "## 1. Coverage of 95% intervals for a paired difference in success rate",
        "",
        "Grid: baseline rate {0.6, 0.9} x true difference {0, -0.05, -0.15} x outcome",
        "correlation {0.2, 0.6}, at each n, skipping combinations where that correlation",
        "is impossible for the two rates. Bootstrap is the percentile bootstrap over",
        f"pairs with B = {BOOT_B} resamples per table.",
        "",
        "| n | Grid cells | Newcombe m10 mean (min) | Newcombe m8 mean (min) | Wald mean (min) | Bootstrap mean (min) |",
        "| ---: | ---: | --- | --- | --- | --- |",
    ]
    for n in sorted({r["n"] for r in cov}):
        sub = [r for r in cov if r["n"] == n]
        cells = []
        for m in ("newcombe10", "newcombe8", "wald", "bootstrap"):
            v = [r[m] for r in sub]
            cells.append(f"{np.mean(v):.3f} ({np.min(v):.3f})")
        lines.append(f"| {n} | {len(sub)} | " + " | ".join(cells) + " |")
    worst = min(cov, key=lambda r: r["bootstrap"])
    lines += [
        "",
        f"Worst bootstrap cell: n = {worst['n']}, baseline {worst['p_baseline']}, "
        f"difference {worst['difference']}, rho {worst['rho']} "
        f"(discordant rate {worst['discordant_rate']}): coverage {worst['bootstrap']:.3f}.",
        "",
        "## 2. Exact McNemar test: type-I error when the policies are equal",
        "",
        "| n | Discordant rate | P(p <= 0.05) |",
        "| ---: | ---: | ---: |",
    ]
    for r in results["mcnemar_size"]:
        lines.append(f"| {r['n']} | {r['discordant_rate']} | {r['type_I_error']:.4f} |")
    lines += [
        "",
        "## 3. Sample size: Connor's formula vs exact power, and what pairing saves",
        "",
        "| Discordant rate | Difference | Paired n (Connor) | Exact power at that n | Unpaired n per arm |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results["power"]:
        lines.append(
            f"| {r['discordant_rate']} | {r['difference']} | {r['paired_n_connor']} | "
            f"{r['exact_power_at_that_n']:.3f} | {r['unpaired_n_per_arm']} "
            f"(baseline {r['baseline_rate']}) |"
        )
    oc = results["gate_oc"]
    lines += [
        "",
        f"## 4. Gate operating characteristic (n = {oc[0]['n']}, tolerance {oc[0]['tolerance']}, "
        f"baseline {oc[0]['p_baseline']}, rho {oc[0]['rho']})",
        "",
        "| True difference | P(PASS) | P(INCONCLUSIVE) | P(FAIL) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for r in oc:
        lines.append(
            f"| {r['true_difference']:+.2f} | {r['P_pass']:.3f} | "
            f"{r['P_inconclusive']:.3f} | {r['P_fail']:.3f} |"
        )
    m = results["multiplicity"]
    lines += [
        "",
        f"## 5. Multiplicity over {m['tasks']} tasks x {m['episodes_per_task']} episodes",
        "",
        "| Quantity | Unadjusted | Adjusted |",
        "| --- | ---: | ---: |",
        f"| P(any task flagged as regressed), every task exactly at the -10 point boundary "
        f"| {m['regression_flag_unadjusted']['any_task']:.4f} "
        f"| {m['regression_flag_bonferroni']['any_task']:.4f} (Bonferroni) |",
        f"| P(any task McNemar p <= 0.05), policies equal "
        f"| {m['mcnemar_any_task_raw']:.4f} | {m['mcnemar_any_task_holm']:.4f} (Holm; "
        f"Monte Carlo, {m['mcnemar_monte_carlo_reps']} reps) |",
        "",
    ]
    return "\n".join(lines)


def _rounded(obj, digits: int = 6):
    """Round floats so the JSON does not change with the numpy or Python build.

    Exact enumeration sums many terms; the summation order (and so the last
    digits) differs between numpy versions, and so does the resampling behind
    the bootstrap (seen at the seventh significant digit). Six significant
    digits keep every reported number, keep tiny probabilities visible, and
    remove that noise.
    """
    if isinstance(obj, float):
        return float(f"{obj:.{digits}g}")
    if isinstance(obj, dict):
        return {k: _rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_rounded(v, digits) for v in obj]
    return obj


def main() -> None:
    t0 = time.time()
    results = {
        "coverage": coverage_study(),
        "mcnemar_size": mcnemar_size_study(),
        "power": power_study(),
        "gate_oc": gate_oc_study(),
        "multiplicity": multiplicity_study(),
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "stats_calibration.json").write_text(json.dumps(_rounded(results), indent=2) + "\n")
    (OUT / "stats_calibration.md").write_text(render(results))
    print(f"wrote results/stats_calibration.* in {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
