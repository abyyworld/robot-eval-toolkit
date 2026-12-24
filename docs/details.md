# robot-eval-toolkit

Paired statistical comparison of robot policies, a toy closed-loop reach task to
exercise it on, and signal-quality checks for teleoperated demonstrations.

**Scope, stated plainly.** Everything evaluated here is a reference controller
(do nothing, random, a goal-seeing proportional controller, and that controller
with Gaussian noise on its commands) on a toy kinematic 7-joint arm with a
placeholder forward-kinematics map and no contact or dynamics. No learned
policy, no vision-language-action model and no real robot data are evaluated.
The statistics are general; the success rates are results about the harness,
not about robots.

```bash
git clone https://github.com/abyyworld/robot-eval-toolkit
cd robot-eval-toolkit
make install      # venv + numpy, pyyaml, pytest, ruff
make test         # 80 tests, about 10 s
make results      # regenerates everything in results/, under a minute on a laptop CPU
```

Python 3.10 or newer. Runtime dependencies are numpy and pyyaml only.

Regenerated results are byte-identical to the committed ones; this was checked
with Python 3.10 / numpy 2.2 and Python 3.12 / numpy 2.5. The calibration JSON is
rounded to six significant digits because the last digits of long sums vary
between numpy builds.

## What is in it

| Module | What it does |
| --- | --- |
| `stats.py` | Exact McNemar test; Newcombe (1998) paired score interval for a difference in success rate; paired percentile bootstrap; Wilson interval; Holm adjustment; Connor (1987) paired sample size, exact McNemar power, a non-inferiority sample size |
| `compare.py` | Paired comparison of two runs with a three-way non-inferiority gate (PASS / FAIL / INCONCLUSIVE) and per-task checks corrected for multiplicity |
| `env.py`, `benchmark.py`, `policies.py` | The toy closed-loop reach suite: deterministic given (task, seed), so every policy faces identical episodes and runs can be compared pairwise |
| `demo_quality.py` | Nine per-episode signal-quality metrics for teleoperated demonstrations (dropped frames, timing jitter, missing values, idling, command saturation, jerk spikes, gripper chatter, tracking error, duration outliers), a composite score and tiers |
| `synthetic_demos.py` | Synthetic demonstrations with one labelled injected defect each, to test the metrics |
| `cli.py` | `robot-eval run / compare / power / score-demos` |

## The gate

Both runs must cover the same (task, seed) episodes; `compare` refuses otherwise.
With `[low, high]` the 95% Newcombe interval for candidate minus baseline
success rate and `tolerance` the largest acceptable drop:

| Verdict | Rule |
| --- | --- |
| `FAIL` | `high < -tolerance`, or any task regressed (below) |
| `PASS` | `low > -tolerance` and no task regressed: a non-inferiority test at one-sided level 2.5% |
| `INCONCLUSIVE` | otherwise; the report gives the number of paired episodes that would give 80% power at the observed disagreement rate |

A task counts as regressed when its own interval, computed at level
`alpha / k` for `k` tasks (Bonferroni), lies entirely below `-task_tolerance`.
Per-task McNemar p-values are reported Holm-adjusted.

```bash
robot-eval run scripted --out a.json
robot-eval run scripted+noise:0.08 --out b.json
robot-eval compare a.json b.json --tolerance 0.05   # exit code 0 PASS, 1 FAIL, 2 INCONCLUSIVE
robot-eval power --discordant 0.2 --difference 0.1 --baseline-rate 0.6
```

## Worked example and results

Three scripts, all deterministic, all committed with their output. Full tables
are in `results/*.md`, raw numbers in `results/*.json`, and every episode of
every policy run in `results/closed_loop/`.

### 1. Are the statistics calibrated? (`examples/stats_calibration.py`)

Computed exactly, by enumerating every possible 2x2 table of paired outcomes
and weighting it by its probability (the bootstrap uses 2000 resamples per
table). 11 parameter settings per sample size: baseline rate {0.6, 0.9}, true
difference {0, -0.05, -0.15}, outcome correlation {0.2, 0.6}, minus impossible
combinations. Full table: [`results/stats_calibration.md`](../results/stats_calibration.md).

Coverage of nominal 95% intervals, mean (minimum) over the settings:

| Paired episodes | Newcombe method 10 (default) | Newcombe method 8 | Wald | Percentile bootstrap |
| ---: | --- | --- | --- | --- |
| 30 | 0.970 (0.950) | 0.948 (0.922) | 0.933 (0.878) | 0.935 (0.878) |
| 60 | 0.958 (0.946) | 0.952 (0.939) | 0.943 (0.917) | 0.957 (0.954) |
| 240 | 0.952 (0.950) | 0.950 (0.948) | 0.948 (0.946) | 0.956 (0.952) |

The percentile bootstrap, which the earlier version of this code used, falls to
88% coverage at 30 episodes when the policies rarely disagree. Newcombe's
method 10 stays at or above 94.6% everywhere checked, so it is the default; the
bootstrap remains available (`--interval bootstrap`) because it also works for
non-binary per-episode metrics. The implementation reproduces Newcombe's
published Table III to four decimals (`tests/test_stats.py`).

Other checks in the same file:

- **The exact McNemar test is conservative.** With equal policies, its type-I
  error at alpha = 0.05 is between 0.0001 and 0.036 across the settings checked.
- **Connor's sample-size formula slightly over-promises** for the exact test:
  at the n it recommends for 80% power, exact power is 0.76 to 0.78.
  `stats.mcnemar_exact_power` lets you check a plan directly.
- **Pairing saves episodes when policies tend to fail together.** Detecting a
  5-point improvement from a 60% baseline needs 312 paired episodes when the
  policies disagree on 10% of episodes, against 1471 per arm unpaired.
- **The gate's error rates are what it claims.** At n = 240 and tolerance 5
  points, a candidate exactly 5 points worse passes with probability 0.024
  (bound 0.025); one 2 points better passes with probability 0.955.
- **Multiplicity matters even with four tasks.** With every task exactly at the
  10-point per-task boundary, the chance that some task is flagged is 0.062
  without correction and 0.013 with Bonferroni. With four equal tasks, the
  chance that some McNemar p falls below 0.05 is 0.096 raw and 0.020 after Holm.

### 2. Closed-loop comparisons on the toy suite (`examples/closed_loop_suite.py`)

`conf/reach_v1.yaml`: four reach tasks (near, far, precise tolerance, reach and
close the gripper), 60 seeds each, 240 paired episodes per policy. Full table:
[`results/closed_loop.md`](../results/closed_loop.md).

Sanity anchors: doing nothing scores 0.0% and random actions 0.8% (95% CI
[0.2%, 3.0%]); the goal-seeing controller scores 100.0% on every task. Adding
noise to its commands degrades it as expected (98.3% at sigma 0.05, 71.7% at
0.08, 55.0% at 0.12).

Gate verdicts, tolerance 5 points overall and 10 points per task:

| Baseline | Candidate | Difference, 95% CI (240 episodes) | Verdict, 240 episodes | Verdict, 60 episodes |
| --- | --- | --- | --- | --- |
| scripted | noise 0.02 | +0.0% [-1.6, +1.6] | PASS | INCONCLUSIVE |
| scripted | noise 0.06 | -5.0% [-8.5, -2.4] | INCONCLUSIVE | INCONCLUSIVE |
| scripted | noise 0.08 | -28.3% [-34.3, -22.8] | FAIL (2 tasks) | FAIL (1 task) |
| noise 0.05 | noise 0.05, other seed | +0.0% [-2.6, +2.6] | PASS | INCONCLUSIVE |
| noise 0.08 | noise 0.08, other seed | -5.0% [-10.3, +0.3] | INCONCLUSIVE | INCONCLUSIVE |

The last two rows are null comparisons: the same policy with a different noise
draw. Neither fails. With 60 episodes nothing short of a large regression can
be resolved in either direction, which is the point of the INCONCLUSIVE verdict.

On these runs pairing narrows the interval only when both policies have
failures to share: by 35% for the noise-0.08 null comparison (width 0.106 vs
0.164 if the pairing is ignored), and not at all when the baseline succeeds
every time.

### 3. What do the demonstration checks catch? (`examples/demo_quality_check.py`)

100 synthetic demonstrations per row, each with one injected defect, scored
with the default thresholds. Thresholds were carried over unchanged from the
earlier project and not adjusted after seeing this table. Share flagged by the
metric that targets the defect:

| Injected defect | Target metric | Flagged | Clean demos flagged |
| --- | --- | ---: | ---: |
| dropped frames (8 to 20%) | `dropped_frame_rate` | 0.95 | 0.00 |
| timing jitter (25 to 45% of the period) | `timing_jitter` | 0.97 | 0.00 |
| command saturation | `action_saturation` | 0.95 | 0.00 |
| duration outlier (x0.3 or x3) | `duration_zabs` | 0.83 | 0.00 |
| gripper chatter | `gripper_chatter_hz` | 0.69 | 0.00 |
| idling (40 to 70% of the episode) | `idle_fraction` | 0.47 | 0.00 |
| one joint missing for 5 to 15% of steps | `nan_fraction` | 0.00 | 0.00 |
| tracker glitch (one pose jump) | `jerk_spike_rate` | 0.00 | 0.00 |
| follower lag (30 to 60% of each command) | `tracking_error` | 0.00 | 0.00 |

No clean demonstration raised any flag. Three checks miss their defect
entirely, and the reasons are informative:

- `tracking_error` separates lagging from clean demonstrations by a factor of 14
  (median 0.0056 vs 0.0004 rad), but its flag threshold, 0.02 rad, is larger
  than a typical per-step motion. An absolute threshold cannot work across
  motion speeds; it should be relative to the commanded step.
- `jerk_spike_rate` is a rate. A single glitch is 1 to 2 spiking steps in 100 to
  200 (median 0.013 against a 0.03 threshold). A count or maximum would catch it.
- `nan_fraction` averages over all 15 channels, so one missing joint is diluted
  below its threshold. `dropped_frame_rate`, which counts rows with any missing
  channel, catches 98% of these instead.

There is also cross-talk: strong timing jitter produces intervals longer than
1.5 control periods, which the dropped-frame check counts as gaps (99% of
jittery demos also flagged as dropped), and short episodes raise
`gripper_chatter_hz` (54% of duration outliers) because chatter is measured per
second. These metrics are kept as they were, with their failures documented,
rather than re-tuned on the same generator they would then be evaluated on.

## Limitations

- **Toy environment.** Kinematic, placeholder forward kinematics, no contact.
  `reach_and_close` has no object; it tests gripper timing only. Its collapse at
  high noise comes from the reference controller's rule for closing the
  gripper (joint-space error over all 7 joints below 0.15 rad, which noise in
  joints that do not move the end effector prevents), not from the task.
- **Reference policies only.** No learned policy is evaluated here. The
  `Policy` protocol (`reset(episode_seed)`, `act(observation)`) is what a
  learned model would implement; that has not been done in this repository.
- **Per-episode independence is assumed.** The intervals treat episodes as
  independent pairs. Episodes that share a scene or an initial condition
  family would need a cluster-level analysis.
- **Demonstration checks are unvalidated on real data.** All evidence above is
  synthetic, from a generator written alongside the metrics.
- **Sample-size helpers are normal approximations.** Use
  `mcnemar_exact_power` to check a plan.

## Changes from the code this was merged from

This repository merges the substantive, tested parts of four earlier
repositories by the same author (5 Dec 2026):

- From `vla-evals`: the paired statistics, the gate and the toy suite. Changed:
  (1) the gate passed any interval that excluded zero and was narrower than
  twice the tolerance, even if its lower end was beyond the tolerance; it is now
  a standard non-inferiority rule; (2) the default interval is Newcombe's
  method 10 instead of the percentile bootstrap, after the calibration study
  above; (3) per-task checks are now multiplicity-corrected; (4) the noisy
  reference policy re-seeded its noise identically at every episode, so two
  noise seeds behaved like two different policies (a null comparison failed
  the gate by 20 points); noise is now seeded per episode; (5) the sample-size
  function used the unpaired formula and is replaced by paired ones. Dropped:
  the checkpoint registry and the adapter for one specific checkpoint format,
  which depended on the training pipeline below, and the standalone binaries.
- From `teleop-pipeline`: the nine quality metrics, rewritten on plain arrays
  without pandas, with timing measured from raw timestamps. Dropped: ingest,
  DVC and Prefect orchestration, the recorder, training, the browser app.
- `robot-fleet-loop` (a simulated fleet with over-the-air updates) and
  `edge-policy-runtime` (signed model bundles and quantisation for devices)
  were dropped entirely. They are infrastructure demonstrations on toy data,
  not evaluation methods, and nothing in them was needed here.

## References

- McNemar, Q. (1947). Note on the sampling error of the difference between
  correlated proportions or percentages. *Psychometrika* 12(2), 153-157.
- Newcombe, R. G. (1998). Improved confidence intervals for the difference
  between binomial proportions based on paired data. *Statistics in Medicine*
  17, 2635-2650.
- Wilson, E. B. (1927). Probable inference, the law of succession, and
  statistical inference. *JASA* 22, 209-212.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure.
  *Scandinavian Journal of Statistics* 6(2), 65-70.
- Connor, R. J. (1987). Sample size for testing differences in proportions for
  the paired-sample design. *Biometrics* 43(1), 207-211.

## Citation and licence

MIT licence. If this is useful, please cite it as:

```
Juraev, A. (2026). robot-eval-toolkit: paired statistical evaluation of robot
policies. https://github.com/abyyworld/robot-eval-toolkit
```
