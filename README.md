# robot-eval-toolkit

Tools for telling whether one robot controller really does better than another, or the difference could be luck.

[![Animation: toy robots a and b take the same 240 tests, shown as dots (done) and crosses (not done). a finishes 172, b 160. "Which one is better?" Then: same robot, it was luck. The tool says not enough proof. A really worse setting is marked fail.](media/luck.webp)](media/luck.mp4)

Robot b scored 5 points lower than robot a. Both are the same controller with a different draw of random noise. The tool does not call b worse. It answers INCONCLUSIVE: not enough proof. ([video with sound](media/luck.mp4))

**Everything here runs on a toy.** The arm is a simple 7-joint model with a placeholder position formula and no contact or physics. The controllers are hand-written reference ones (do nothing, random, one that heads for the goal, and that one with noise added). No learned model and no real robot data are tested. The success rates below say something about these tools, not about robots.

## The result

Both controllers face the same 240 episodes, so they are compared pair by pair. The "gate" answers PASS (not worse than the allowed 5 points, and no single task clearly worse), FAIL, or INCONCLUSIVE.

| Baseline | Candidate | Difference (95% interval) | 240 episodes | 60 episodes |
| --- | --- | --- | --- | --- |
| scripted | noise 0.02 | +0.0% [-1.6, +1.6] | PASS | INCONCLUSIVE |
| scripted | noise 0.06 | -5.0% [-8.5, -2.4] | INCONCLUSIVE | INCONCLUSIVE |
| scripted | noise 0.08 | -28.3% [-34.3, -22.8] | FAIL (2 tasks) | FAIL (1 task) |
| noise 0.05 | noise 0.05, other seed | +0.0% [-2.6, +2.6] | PASS | INCONCLUSIVE |
| noise 0.08 | noise 0.08, other seed | -5.0% [-10.3, +0.3] | INCONCLUSIVE | INCONCLUSIVE |

The last two rows compare a controller with itself. Neither fails.

The repo also has checks for recorded human demonstrations, tried only on made-up ones with one planted fault each. They caught dropped frames (95%), but missed every case of three faults: a missing joint, a tracker jump and a lagging arm. The missing joint was mostly caught by the dropped-frame check instead.

## How to run it

Needs Python 3.10 or newer. Tested on a Mac with Python 3.14.

```bash
git clone https://github.com/abyyworld/robot-eval-toolkit
cd robot-eval-toolkit
make install     # makes .venv and installs
make test        # 80 tests
make results     # regenerates results/, under a minute here
. .venv/bin/activate
robot-eval run scripted --out a.json
robot-eval run scripted+noise:0.08 --out b.json
robot-eval compare a.json b.json --tolerance 0.05   # exit code 0 PASS, 1 FAIL, 2 INCONCLUSIVE
robot-eval power --discordant 0.2 --difference 0.1 --baseline-rate 0.6
```

In this test the regenerated results matched the committed files exactly, and the compare step printed FAIL. To rebuild the picture (macOS, needs ffmpeg): `pip install pillow`, then `python scripts/make_luck.py render`.

## What is real and what isn't

- **Real:** the statistics code. Tests check it against a published table (Newcombe 1998).
- **Toy or made up:** the arm, the tasks, the controllers and the demonstrations. The demonstration generator was written alongside the checks.
- **In the picture:** done and not done come from [results/closed_loop/](results/closed_loop/). Hand paths are replayed in the toy simulation. The arm shape is only a drawing.
- **Not done:** no learned policy, no real robot, no real demonstration data.
- `reach_and_close` has no object. It only tests gripper timing, and its collapse under noise comes from the reference controller's own gripper rule.
- The intervals assume episodes are independent. The sample-size helpers are approximations.

Full method, all tables, what changed from earlier code, and references: [docs/details.md](docs/details.md). Raw numbers: [results/](results/).

## Credits and licence

MIT licence, see [LICENSE](LICENSE). To cite:

```
Juraev, A. (2026). robot-eval-toolkit: paired statistical evaluation of robot
policies. https://github.com/abyyworld/robot-eval-toolkit
```
