# Microduck BallKick v2 (both feet)

<p align="center">
  <img src="../../images/microduck_ballkick_v2_right_demo.gif" alt="Microduck walking up to an orange ball, stepping onto a green stance disk and kicking the ball with its right foot along a yellow arrow, in the MuJoCo viewer" width="49%" />
  <img src="../../images/microduck_ballkick_v2_left_demo.gif" alt="Microduck walking up to an orange ball, stepping onto a green stance disk and kicking the ball with its left foot along a yellow arrow, in the MuJoCo viewer" width="49%" />
</p>
<p align="center"><em>Right foot (iteration 1250) and left foot (iteration 500), from Dillon's live 30-mission viewer runs.</em></p>

> **2026-11-22: the right foot is superseded by [BallKick v3](../ballkick_v3/README.md)**, whose kick direction no longer depends on where the ball sits sideways (+1.59 → +0.07°/mm). The left foot here stays current.

Softer kick policies for both feet, retrained from scratch. They replace [v1 right](../ballkick/README.md) and [v1 left](../ballkick_left/README.md), and they're drop-in: same contract, same mission (VelStand → [PrecisionStep v2](../precision_step_v2/README.md) → kick → VelStand). Each foot has its own calibration. **Sim only**; nothing here has run on the physical robot.

## Results

### Dillon's live viewer, 30 missions back to back per foot

| | Right foot (iteration 1250) | Left foot (iteration 500) |
|---|---|---|
| Kicked / missed / aborted / falls | **30/30** / 0 / 0 / 0 | **30/30** / 0 / 0 / 0 |
| Kick direction, + = left (median, range) | **−1.0°** (−8 to +6) | **0.0°** (−4 to +7) |
| Within ±5° | 26/30 | 28/30 |
| Peak ball speed, median (target 0.25 m/s) | 0.35 m/s (1.40×) | 0.36 m/s (1.44×) |
| Kicks over 0.40 m/s (1.6×) | 0 | 1 (0.41) |
| Ball distance 4 s after the kick, median* | 0.84 m | 0.78 m |

A second viewer run of each foot reproduced the event logs byte for byte.

\* **Correction (2026-11-14):** this row used to say "ball roll", but it isn't where the ball stops. The mission records the ball's distance about 4 s after the kick starts. The sim ball is frictionless: after a kick it rolls on at a constant ~0.22 m/s and never stops. The distance therefore measures kick speed, not range. See [GoalKick v0](../goalkick/README.md), which uses it.

### Headless missions vs v1 (2 × 30, seeds 0 and 1, both through PrecisionStep v2)

| | Right v1 (1000) | **Right v2 (1250)** | Left v1 (1250) | **Left v2 (500)** |
|---|---|---|---|---|
| Kicked / bumps / falls | 60/60 / 0 / 0 | **60/60** / 0 / 0 | 60/60 / 0 / 0 | **60/60** / 0 / 0 |
| Direction median (spread, std) | +0.6° (1.6) | −0.1° (3.2) | +0.9° (1.9) | −0.1° (2.4) |
| Peak ball speed, median | 0.47 m/s (1.87×) | **0.37 m/s (1.46×)** | 0.42 m/s (1.69×) | **0.37 m/s (1.46×)** |
| Missions over 0.40 m/s | 60/60 | **1/60** | 53/60 | **4/60** |
| Ball distance at 4 s, median* | 1.21 m | 0.87 m | 1.17 m | 0.81 m |

### Against the brief's bars

| Bar | Result |
|---|---|
| Viewer 30/30 per foot, median within ±2° | **Met** (−1.0°, 0.0°) |
| No overfitting: missions hold to the last checkpoint | **Met.** 60/60 at every checkpoint, 500 to 1499, on both feet. v1 fell to 42/60 by its last. |
| Median speed ≤ 1.3×, none over 1.6× | **Missed.** 1.40–1.46×, and a few kicks just over 1.6×. Much closer than v1's 1.7–1.9×. Dillon accepted it. |
| Direction spread tighter than v1 | **Missed.** Std is 3.2 vs 1.6 on the right and 2.4 vs 1.9 on the left. The spread follows PrecisionStep's sideways placement (corr about +0.55). |

### Batteries (50 episodes each)

| | Standing | Handoff from VelStand | Push at 1.0 s | Push at 3.5 s |
|---|---|---|---|---|
| Right 1250 | 46/50 | 49/50 | 49/50 | 49/50 |
| Left 500 | 50/50 | 50/50 | 50/50 | 50/50 |

No battery had a fall. The misses are episodes where no kick happened in the window. The right foot's 46/50 on the standing battery is its weakest number.

## What changed from v1

The changes are behind `MICRODUCK_BALLKICK_V2=1`; unset, the code is v1.

- **Overshoot penalty −4 → −8.** The reward pays +12 per m/s below the 0.25 m/s target but charged only 4 per m/s above it. With kick-to-kick noise, landing about 75% of kicks over the target was optimal, which is the 1.7–1.9× v1 kicked at. At −8 that drops to about 60%. Kicking still beats not kicking up to 0.625 m/s.
- **Start-stance joint noise ±0.05 → ±0.08 rad.** That's PrecisionStep's own range, because v1 showed that an arrival stance has to be the next policy's start stance.
- **Training:** from scratch, 4,096 envs, 1,500 iterations per foot on GPU0 (2.2 s/iteration, about 57 min each). No reward term changed sign on any readout, and `nan_state` was 0.

## Why these checkpoints

Every checkpoint went 60/60 in missions, so the sweep was decided on speed. Dillon picked the softest kick on each foot.

| Uncalibrated, 2 × 30 | 500 | 750 | 1000 | 1250 | 1499 |
|---|---|---|---|---|---|
| Right: drift / peak speed / over 1.6× | +9.0° / 0.47 / 60 | +7.2° / 0.43 / 56 | +6.2° / 0.44 / 54 | **+6.7° / 0.37 / 3** | +14.3° / 0.41 / 42 |
| Left: drift / peak speed / over 1.6× | **−12.2° / 0.36 / 4** | −15.4° / 0.40 / 27 | −16.7° / 0.42 / 52 | −18.6° / 0.43 / 55 | −18.7° / 0.41 / 45 |

## Calibration (each checkpoint's own)

A kick's drift belongs to the checkpoint, and nothing carries over between feet or kick generations. Both feet drift by the same amount at every ball distance:

| | Uncalibrated drift (median, std) | By ball-distance thirds | Stance shift | Aim offset |
|---|---|---|---|---|
| Right 1250 | +6.7° left (3.1) | +6.8 / +6.8 / +6.3 | 0 mm | **−6.7°** |
| Left 500 | −12.2° right (2.8) | −12.8 / −12.2 / −11.3 | 0 mm | **+12.2°** |

Moving the stance closer was measured too (right +7 mm, left +9 mm). It kicks faster, tighter and further, but puts nearly every kick over 1.6× (31/60 and 57/60). Dillon chose stance 0 on both feet. Both calibrations are stored in `kick_mission.py` as `--calib v2`; `--calib v1` (the default) keeps v1's values.

## The policies

| | |
|---|---|
| Files | `ballkick_v2_right_model_1250.onnx`, `ballkick_v2_left_model_500.onnx` |
| Contract | `[1, 61]` → `[1, 14]`, 50 Hz, normalizer baked in, ball not in the observation. Command slots are zero during the kick. Same as v1. |
| ONNX check | max abs diff vs the PyTorch actor: right 1.9e-6, left 3.3e-6 (1,000 random inputs) |

## Run it (from the microduck_rl repo root)

```bash
V=logs/rsl_rl/velstand/2026-11-03_10-56-19_round3/velstand_round3_model_3999.onnx
P=<precision_step_v2_model_2500.onnx>

uv run python scripts/kick_mission.py $V <ballkick_v2_right_model_1250.onnx> --foot right --calib v2 --precision $P --viewer --auto 30
uv run python scripts/kick_mission.py $V <ballkick_v2_left_model_500.onnx>   --foot left  --calib v2 --precision $P --viewer --auto 30

# train it again (left: MICRODUCK_KICK_FOOT=left)
MICRODUCK_BALLKICK_V2=1 MICRODUCK_KICK_FOOT=right MICRODUCK_BALL_TARGET_SPEED=0.25 \
  uv run train Mjlab-BallKick-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 1500 --video True
```

## Files

| Path | What it is |
|---|---|
| `ballkick_v2_right_model_1250.onnx`, `ballkick_v2_left_model_500.onnx` | The policies |
| `metadata.json` | Hashes, contract, training settings, calibrations, measured results |
| `config/` | Task config with the v2 switch; each run's `agent.yaml` / `env.yaml` (records overshoot −8 and ±0.08) |
| `code/` | `kick_mission.py` (`--calib v1\|v2`), `mission_stats.py`, cfg tests, `verify_onnx.py` |
| `results/eval_2026-11-13/` | `SUMMARY.txt`, uncalibrated sweeps, stance and aim calibration missions, batteries |
| `results/viewer_auto30_2026-11-14_{right,left}/` | Dillon's viewer runs (event logs) |

`code/` and `config/` are a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers), commits `8129bf3e`, `3479c169`, `0d88415c` (code) and `2a321528` (runs, evals, viewer runs, 720p clips).

## Known limits

- **Still too strong:** 1.4–1.46× the target instead of ≤ 1.3×.
- **Wider direction spread than v1.** It follows PrecisionStep's sideways placement.
- **Slower ball:** 0.8–0.9 m covered at 4 s vs v1's ~1.2 m. That's the cost of the softer kick. *(Corrected 2026-11-14: this used to read "shorter roll". The frictionless sim ball never stops, so the softer kick doesn't limit range in sim, only speed.)*
- **Calibrated at stance 0 only.** Moving the stance changes the drift.
- **Sim only, ground-truth pose and ball.**

## License and attribution

The policy files are Apache-2.0, like the rest of this repository (see `LICENSE` at the repo root). The task builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0, see `LICENSE_UPSTREAM_APACHE-2.0`). Credit Pollen Robotics.
