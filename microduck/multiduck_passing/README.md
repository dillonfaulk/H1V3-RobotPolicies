# Microduck multi-duck passing (rung 8, Stage 1)

<p align="center">
  <img src="../../images/microduck_multiduck_passing_demo.gif" alt="Two identical Microducks on a checkered floor in the MuJoCo viewer passing an orange ball back and forth, a green disc marking where each pass should arrive" width="70%" />
</p>
<p align="center"><em>Scored episode 102 at 1.0 m, replayed exactly and shown at 2× speed: ten good alternating kicks (five round trips) with no reset, finished at 119 s. The green disc is the 75 mm receive zone, fixed when the ball is kicked.</em></p>

Two exact clones of the Microduck pass a ball back and forth under a script-level supervisor. **No new policy.** It runs on the frozen soccer stack:
- VelStand 4250, with the neck clip on both ducks;
- PrecisionStep v2;
- BallKick v3 right (`--calib v3`).

This is a coordination layer on top of the policies, and **sim only**. Both ducks get ground-truth world state; perception is a separate stage.

## Results (scored batteries, fresh seeds; the supervisor was developed on other seeds)

The bar, set by Dillon: **a chain of 10 good alternating kicks (5 full round trips, no reset inside the chain) in at least 3 of 10 episodes.**

A kick counts as good only if the ball first enters a 75 mm disc around its target at no more than 0.25 m/s. The target sits 0.2 m in front of the receiver and is fixed at the kick.

| Battery | Episodes with a 10-kick chain | Median chain | Good arrivals per kick | Falls | Duck-duck contacts |
|---|---|---|---|---|---|
| **1.0 m** (seeds 100–109) | **10/10, met** | 10 | 104/107 (97%) | 0 | 0 |
| 1.5 m, target ≤ 0.85 m from the ball (seeds 100–109) | 1/10, not met | 4 | 111/128 (87%) | 0 | 0 |
| **1.5 m, target ≤ 0.70 m from the ball** (seeds 200–209) | **7/10, met** | 9 | 108/110 (98%) | 2 | 0 |

- **1.5 m at the 0.85 m cap:** every failed pass stopped short. The kick rolls about 0.97 m before stopping under the assumed 0.03 m/s² floor drag, and its short tail falls below 0.85 m. At about 14 s per pass, the 180 s episode cap also leaves no room to rebuild a broken chain.
- **1.5 m at the 0.70 m cap:** the pass is about as long as the 1.0 m one, so kick reach is no longer tested. The battery tests the receiver's 0.54 m step-up toward an incoming ball and the longer walk back to 1.5 m spacing.
  - The two falls were the kicking duck inside the kick mission's own fallback alignment step, with the ball at rest and the other duck idle. They're kick-pipeline events, not coordination failures.
- **Kicker bias:** none visible. The two clones have bit-identical physics, and the first kicker alternates by episode.
- **Left foot** (BallKick v2 left, unscored): as accurate as the right at 1.0 m (60/60 into the zone), but it rolls about 15% shorter.

## How it works

1. **Two clones, one world** (`code/duo_world.py`).
   - **Scene:** `config/scene_field4_world.xml` is the 4 m field without a robot.
   - **Clones:** two copies of `robot_allcollisions.xml` are attached with name prefixes `d0_` / `d1_`, with one BAM actuator controller per duck. Each duck gets a `KickSim`-shaped view, so the existing kick-mission code drives it unchanged.
   - **Stepping:** the world steps both ducks' policies, then the shared physics.
   - **Prefixing:** `PolicyInference` gained a `body_prefix` (`code/infer_policy.py`). The single-duck path is bit-identical.
2. **Preflight** (`code/rung8_preflight.py`, `results/preflight/`). Before any result counted, this proved:
   - each clone equals the single-duck model;
   - observations and actions stay inside their own duck;
   - the neck clip fires per duck;
   - separate worlds don't interact;
   - ducks do collide with each other and the ball in the same world;
   - building twice is stable, and unknown names fail loud.
3. **Supervisor** (`code/rung8_chain.py`, a task-level script). It owns possession, targets, the 15 s kick clock (started when the ball enters the zone) and the chain-break rules:
   - bad arrival;
   - ball out of the field;
   - the wrong duck touching the ball;
   - timeout or mission abort;
   - a fall.

   The positioning it needed, each fix from a measured failure:
   - **Support spot:** after kicking, a duck walks back to the battery's spacing. Kick walk-ups otherwise shrink the gap every pass.
   - **Settle wait:** the next kick waits for the ball to be at rest. The kick mission assumes a still ball.
   - **Back-off:** the duck backs off at −0.15 m/s from a ball resting against its feet. −0.125 m/s sits inside VelStand's backward dead band.
   - **Line-up:** the duck walks to the kick mission's own line-up point before the mission starts. The mission's two built-in walk legs take about 4 s each and overran the clock.
   - **Step-up:** the receiver steps up to meet the target after the kick.

## Run it (from the microduck_rl repo root)

```bash
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_preflight.py                    # plumbing proof
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_chain.py --dist 1.0             # scored battery
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_chain.py --dist 1.5 --target-cap 0.70 --seed-base 200
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_chain.py --viewer --dist 1.0 --seed-ep 102   # viewer (no PRIME prefix)
```

## Files

| Path | What it is |
|---|---|
| `code/duo_world.py` | The two-clone world, per-duck views, world stepping |
| `code/rung8_chain.py` | Passing-chain supervisor, scored batteries, viewer |
| `code/rung8_preflight.py` | Stage 0 plumbing preflight |
| `code/rung8_pass_smoke.py` | Unscored one-way-pass smoke (right / left foot) |
| `code/infer_policy.py` | The policy runner with `body_prefix` and per-duck BAM controllers |
| `code/test_duo_world.py` | Tests: per-duck scoping, friction lookup, fail-loud, clone = single duck, chain geometry |
| `config/scene_field4_world.xml` | The 4 m field scene without a robot |
| `results/` | Preflight receipt, smokes, the three scored chain batteries (`CHAIN.txt` and per-kick JSON) |

`code/` and `config/` are a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers), commits `48c6eb95`, `a8412f53`, `193a0930`, `67673f49`, `d28a1396`.

## Known limits and notes

- **Sim only, ground truth only.** No perception, and no hardware.
- **Kick reach at 1.5 m:** limited under the assumed floor drag, which stays unknown until the real duck's floor is measured.
- **BAM friction quirk.** The CPU harness's BAM friction code compares DOF ids against joint ids, so in the single-duck sim 9 of 14 motors read another joint's friction force. Training (`bam.mjlab`) does it correctly.
  - The two-duck world gives each duck the single-duck-equivalent lookup, so the clones stay identical to the single-duck sim and can't read each other.
  - The quirk itself is deliberately left in place for now, so CPU baselines stay comparable. Dillon plans to revisit it before sim-to-real calibration.
- **Not started:** Stage 2 (chase assignment, support, fall recovery) and Stage 3 (four ducks).

## License and attribution

Code builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0, see `LICENSE_UPSTREAM_APACHE-2.0`). Credit Pollen Robotics.
