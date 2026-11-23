# Microduck VelStand (mjlab): walks and gets up, one policy

**Trained in mjlab (MuJoCo Warp), not Isaac Lab.** Sim-validated only; this policy has never run on the physical robot.

Microduck is Pollen Robotics' ~800 g open-source biped. VelStand is a single policy that follows velocity commands and gets back up after a fall. It was trained with [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) using our own teachers. The full code, every training run and the eval scripts are in [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers).

<p align="center">
  <img src="../../images/microduck_velstand_headjam_drive.gif" alt="Microduck VelStand HeadJamRecover policy driven live by keyboard in the MuJoCo viewer" width="80%" />
  <br>
  <em>HeadJamRecover (iteration 4250) driven live by keyboard in the MuJoCo viewer, 2x speed (60 s real time). mjlab-trained, sim only.</em>
</p>

## Files

| File | What it is |
|---|---|
| `velstand_headjam_model_4250.onnx` | **Current policy** (HeadJamRecover, iteration 4250). **Needs the neck clip below.** |
| `velstand_round3_model_3999.onnx` | Round 3 (iteration 3999), the previous policy; kept for lineage |
| `velstand_remap_model_6750.onnx` | Round 2 (iteration 6750), kept for lineage |
| `velstand_model_3000.onnx` | Round 1 (iteration 3000), kept for lineage |
| `metadata.json` | Contract, lineage, checksums, measured results, known weaknesses |
| `config/microduck_velstand_env_cfg.py`, `config/microduck_standup_env_cfg.py`, `config/distill.py`, `config/mdp_head_under.py` | Task configs (VelStand, stand teacher), the distillation code and the head-under spawn, as of the HeadJamRecover commits. `config/microduck_velocity_env_cfg.py` is the walk teacher (round 3). |
| `config/headjam_velstand_run/`, `config/headjam_standup_run/`, `config/round3_run/`, `config/round2_remap_run/`, `config/chunk1_run/` | `agent.yaml` (RSL-RL PPO config) and `env.yaml`, exactly as each run saved them |
| `code/headjam/` | The HeadJamRecover battery, sweeps, regression, odometry drift and SCAN clearance scripts, plus the tests |
| `results/headjam_2026-11-22/` | Raw eval output for HeadJamRecover |

## Contract

- Observation `[1, 61]` → action `[1, 14]`, 50 Hz (physics 5 ms × decimation 4).
- The observation normalizer is **baked into the ONNX** (exported with microduck_rl's `scripts/export.py`). Feed raw observations. Each ONNX was checked against its PyTorch checkpoint (max difference 7e-7 to 6e-6).
- The gravity input is **projected gravity**, not the raw accelerometer.
- **Neck clip (HeadJamRecover only).** Clip the neck_pitch position target (action index 5, after the default offset is added) to **[−1.5208, +0.9972] rad**. That's the joint range, −90° to +60°, with 0.05 rad of margin. The policy trained with this clip. Its observation still carries the raw action, so the 61→14 contract doesn't change. In microduck_rl, set `MICRODUCK_NECK_CLIP=1`.

## Drive it (CPU MuJoCo viewer)

```bash
cd microduck_rl
MICRODUCK_NECK_CLIP=1 uv run python scripts/infer_policy.py --new-cmd-obs \
  --scene src/mjlab_microduck/robot/microduck/scene_allcollisions.xml \
  --walking /path/to/velstand_headjam_model_4250.onnx
```

The all-collisions scene is required: the policy trained with neck, head and upper-leg collisions. For round 3, leave out `MICRODUCK_NECK_CLIP=1`.

## HeadJamRecover (current, iteration 4250)

**The problem.** In 4 m soccer runs the duck sometimes landed nose-down with its head folded under, its jaw jammed against its own legs. Round 3 then drove the neck toward −3.4 to −3.8 rad, far past the joint's −1.57 limit, and stayed stuck at about 42° of tilt until something pushed it. Its stand teacher had the same stall.

**The fix**, in two short fine-tunes:

1. **Stage A: stand teacher.** The spin-capped StandUp expert (`model_11000`) was resumed to iteration 12499 with two changes. The neck_pitch target is clipped inside the joint range. 10% of resets start in a head-under pose drawn around the measured stall: nose down 25–60°, neck folded under, head turned, legs within ±0.15 rad of the stall pose and mirrored left/right half the time.
2. **Stage B: VelStand.** Round 3 (`model_3999`) was resumed with the same clip and spawns, cloning the stage-A teacher on fallen frames and walk v2 on upright frames. Checkpoints 4250 to 5498 all cleared the head-under battery. 4250 was the only one that kept every get-up and turning number.

### Measured

| | Round 3 (`3999`) | **HeadJamRecover (`4250`)** |
|---|---|---|
| Head-under starts, CPU sim (200) | 174/200 | **200/200** |
| The exact measured stall | stuck | **up in 0.3 s** |
| Starts near the stall (50) | 14/50 | **50/50** |
| CPU sim get-ups (48 fallen starts) | 48/48 | 48/48 |
| Training-sim prone get-ups | 99.3 / 100% | 99.5 / 100% |
| Knocked over while walking → back up | 96.4% | 97.5% |
| Face-up rise, peak trunk spin (median) | 9.4 rad/s | 9.6 rad/s |
| Falls during a 4 m soccer mission (420 scripted) | — | **0 get-up failures** |
| 4 m soccer, 4 rows × 30 runs, with SCAN clearance: goals | 368 | **372** |
| … goal-post contacts | 4 | 3 |
| … runs ending more than 250 mm off | 1/120 | 2/120 (max 307 mm) |
| Leg-odometry stride bias, straight walk | −1.87 to −1.99% | −1.63 to −1.70% |

No falls in any walking test in either sim. Walking speeds in the CPU sim: forward 0.30 → 0.30 m/s, back 0.20 → 0.24, strafe 0.15 → 0.13, turn ±1.0 → 1.06 / −1.22 rad/s.

**How walking was judged.** The walking response was compared against round 3's own measurement spread, not a flat ±10% per command row. Measured twice against itself, round 3 already had 15 of 109 rows outside ±10%, the worst at 31%. 4250 falls inside that spread.

**SCAN clearance.** 4250's in-place pivot sweeps about 14 mm wider than round 3's. In the soccer mission's search spin, that meant 88 goal-post bumps over the four rows (round 3: 34), and 15 of 120 runs ended more than 250 mm off. The mission now backs away from a mapped post before it pivots (on by default on the 4 m field, `--no-scan-clear` to turn it off). That cut the bumps to 3 and helped round 3 too (34 → 4).

## How round 3 was trained

1. **Rounds 1–2 → `model_6750`.** VelStand warm-started from our first velocity walk (`model_4750`), cloned our StandUp expert (`supportgate/model_3500`) on fallen frames and the walk on upright frames. The walk had speed dead zones, so round 2 fed it a command lookup table during training.
2. **Walk v2 (new walk teacher).** The first walk ignored slow commands because its speed reward was too forgiving at Microduck speeds: standing still at 0.1 m/s still earned 90% of it. Walk v2 was retrained from scratch with sharper speed and turn rewards added next to the stock ones (ramped in after the gait forms) and in-place turn commands down to 0.1 rad/s. 8,000 iterations → `model_7998`.
3. **Gentle stand teacher.** The StandUp expert was resumed with a penalty on trunk spin above 6 rad/s, introduced only after the get-up skill already existed. Face-up rises went from 13.7 to 9.7 rad/s peak with get-ups still 100% → `model_11000`.
4. **Round 3 → `model_3999`.** 4,000 iterations of VelStand on both new teachers, with a new lookup table measured on walk v2.

| | Round 2 (`6750`) | Round 3 (`3999`) |
|---|---|---|
| CPU sim get-ups (48 fallen starts) | 46/48 | 48/48 |
| Training sim prone get-ups | 99.0 / 99.5% | 99.3 / 100% |
| Face-up rise, peak trunk spin (median) | 13.6 rad/s | 9.4 rad/s |
| Back 0.20 m/s (CPU / training sim) | 0.12 / 0.13 | 0.23 / 0.23 |
| Strafe (CPU 0.15 / training sim 0.10) | 0.08 / 0.03 | 0.13 / 0.11 |
| Turn right 0.5 rad/s (CPU) | 0 | 0.48 |
| Forward 0.30 m/s (CPU) | 0.26 | 0.31 |
| Turn ±1.0 rad/s (CPU) | 1.09 / −1.08 | 1.03 / −1.19 |

## Known weaknesses (current policy)

- It needs the neck clip. Without it the neck target can still reach about −3 rad.
- 0.10 m/s forward or backward does nothing. In the CPU sim, 0.15 m/s forward from a standstill also does nothing.
- Turns in place at 0.4 rad/s or slower do nothing; a left turn at 0.5 rad/s reaches only 0.32 in the CPU sim.
- In-place pivots sweep wider than round 3's (see SCAN clearance above).
- Rising from a sitting start still peaks around 14 rad/s.

## License and attribution

Trained with [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) by Pollen Robotics. The upstream code is Apache-2.0, and the config snapshots in `config/` and scripts in `code/` are derived from it and keep that license (see `LICENSE_UPSTREAM_APACHE-2.0`). Pollen's 3D mesh files (`.stl`) are CC-BY-NC-SA-4.0. None are included here, but the policies were trained in simulation on the robot those meshes describe.

**The policy files (`*.onnx`) are released under [CC-BY-NC-SA-4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).** That's my choice, matching the terms Pollen uses for the Microduck's 3D models; Pollen's licenses don't require it. Credit Pollen Robotics ([pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)) and this repo, use them non-commercially only, and share adaptations under the same license.
