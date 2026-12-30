# Microduck BallKick v3 (right foot)

<p align="center">
  <img src="../../images/microduck_ballkick_v3_right_demo.gif" alt="Microduck walking up to an orange ball, stepping onto a green stance disk and kicking the ball with its right foot straight along a yellow arrow, in the MuJoCo viewer" width="70%" />
</p>
<p align="center"><em>Right foot, iteration 1875, first mission of a 60 s viewer recording. It is byte-identical to Dillon's 30-mission viewer run.</em></p>

A right-foot kick whose direction no longer depends on where the ball sits sideways. It replaces the [v2 right kick](../ballkick_v2/README.md); the v2 left kick stays current. It's drop-in: same contract, same mission (VelStand → [PrecisionStep v2](../precision_step_v2/README.md) → kick → VelStand), with its own calibration (`--calib v3`). **Sim only**; nothing here has run on the physical robot.

## Why v3
- **v2's problem:** the v2 right kick's direction followed the ball's sideways placement, **+1.59° per mm** (R² 0.93).
- **Why that mattered:**
  - Under the estimated stack the true placement spreads about 4 mm. The error enters in PrecisionStep's last ~0.2 m, where the camera can't see the ball.
  - That alone gave about 6° of scatter, against a goal half-angle of about 4–5°.
  - The left v2 kick is about 3× less sensitive.
- **The cause:** the task's forward-speed reward pays only the forward component of ball speed. The policy can't see the ball, so nothing told it where the ball should go.

## Results

### Dillon's live viewer, 30 missions back to back (`--calib v3`)

| | Right v3 (1875) | Right v2 (1250), for reference |
|---|---|---|
| Kicked / missed / aborted / falls | **30/30** / 0 / 0 / 0 | 30/30 / 0 / 0 / 0 |
| Kick direction, + = left (median, range) | **0°** (−5 to +5) | −1.0° (−8 to +6) |
| Within ±5° | **30/30** | 26/30 |
| Peak ball speed, median (target 0.25 m/s) | 0.39 m/s (1.56×) | 0.35 m/s (1.40×) |
| Kicks over 0.40 m/s (1.6×) | 2 (0.41) | 0 |
| Ball distance 4 s after the kick, median | 0.95 m | 0.84 m |

### Sensitivity to sideways ball placement

Missions with the stance shifted −8, −4, 0, +4, +8 mm sideways, 20 each, ground-truth pose. Kick direction is regressed on true sideways placement:

| | °/mm [95% CI] | R² |
|---|---|---|
| v2 right 1250 | +1.59 [+1.50, +1.68] | 0.93 |
| v2 left 500 | +0.47 [+0.37, +0.57] | 0.49 |
| **v3 right 1875** | **+0.07 [+0.00, +0.14]** | **0.04** |

On the GoalKick battery with the full estimated stack (camera ball and goal, mapd pose, 3.9 mm natural sideways spread): +0.10°/mm, R² 0.03.

### Where it counts

| | v2 right 1250 | **v3 right 1875** |
|---|---|---|
| GoalKick, goal 0.8 m, 50 kicks, ground truth | 43/50 | **50/50** |
| GoalKick, goal 0.8 m, 50 kicks, full estimated stack | 27/50 | **49/50** |
| 4 m soccer, 30 × 240 s, right, odom (goals) | 78 | **92** |
| 4 m soccer, 30 × 240 s, right, mapd (goals) | 77 | **95** |
| 4 m soccer, near-post battery (goals) | 89 | **152** |

Soccer rows use the near-post aim defaults (NP1), the same seeds, and the v2 left kick unchanged. 0 own goals in every row.

### Headless missions and batteries

| | v2 right 1250 | **v3 right 1875** |
|---|---|---|
| Missions, calibrated, 2 × 30 | 60/60, −0.1° (std 3.2) | **60/60, +0.5° (std 2.0)** |
| Peak speed, median / missions over 1.6× | 0.37 m/s (1.46×) / 1 | 0.39 m/s (1.55×) / 8 |
| Batteries (50 each): standing / handoff / push 1.0 s / push 3.5 s | 46 / 49 / 49 / 49 | **49 / 49 / 49 / 49** |

No falls anywhere. Every battery miss is a kick that didn't happen within the window.

### Against the brief's bars

| Bar | Result |
|---|---|
| Sideways sensitivity ≤ 0.16°/mm | **Met:** +0.07 |
| Direction std ≤ 2.4° (left v2) | **Met:** 2.0° headless; viewer −5..+5 |
| Missions 60/60, 0 falls | **Met** |
| Batteries 50/50 | 49/50 ×4, the same as v2 or better |
| Speed no worse than v2 (≤ 1.46×, ≤ 1/60 over 1.6×) | **Missed:** 1.55×, 8/60. **Dillon accepted it as a plus:** he wanted the kicks a little harder. |
| Viewer 30/30, median within ±2° | **Met:** 0° |

## What changed from v2 (one variable)
The change sits behind `MICRODUCK_BALLKICK_V3=1`, which implies the v2 recipe. Unset, v2 and v1 are byte-reproducible.

- **A new reward term, `ball_lateral_velocity` (weight −8, the overshoot's slope):**
  - It is the absolute ball speed perpendicular to the kick direction (`code/mdp_ball_lateral_velocity_penalty.py`).
  - The training spawn already randomizes the ball ±15 mm sideways, so the cheapest way to avoid the penalty is a swing whose ball direction doesn't depend on that offset.
- **Training:**
  - a fine-tune from v2 right `model_1250`, as a plain resume, so curricula stay at their final stage;
  - iterations 1250 → 2000, saved every 125;
  - 4,096 envs on GPU0, 28 min 53 s, no NaN.
  - The sideways share of ball speed fell steadily, 0.28 → 0.17, with the forward payoff flat.

## Why this checkpoint
Uncalibrated, 2 × 30 missions, plus the sideways sweep:

| Checkpoint | Drift | Std | Peak m/s | Over 1.6× | °/mm |
|---|---|---|---|---|---|
| 1375 | +9.7° | 2.8 | 0.288 | 0 | +0.80 |
| 1500 | +8.9° | 2.2 | 0.388 | 5 | +1.16 |
| 1625 | +11.7° | 2.0 | 0.390 | 8 | +0.83 |
| 1750 | +10.1° | 1.8 | 0.398 | 24 | +0.27 |
| **1875** | **+4.3°** | **2.1** | **0.385** | **12** | **+0.07** |
| 1999 | +4.9° | 2.2 | 0.382 | 14 | +0.01 |

1875 and 1999 both meet the sensitivity bar.
- **1875 won on:**
  - fewer over-speed kicks after calibration (8 vs 18 of 60);
  - GoalKick full stack (49 vs 48);
  - the same battery results.

## Calibration (its own)

| | Uncalibrated drift | Stance shift | Aim offset |
|---|---|---|---|
| Right 1875 | +4.3° left (std 2.1, flat) | 0 mm | **−4.3°** |

This is stored in `kick_mission.py` as `--calib v3`: right (0 m, −4.3°), left = v2's (0 m, +12.2°).

## The policy

| | |
|---|---|
| File | `ballkick_v3_right_model_1875.onnx` |
| Contract | `[1, 61]` → `[1, 14]`, 50 Hz, normalizer baked in, ball not in the observation. Same as v1/v2. |
| ONNX check | max abs diff vs the PyTorch actor 6.0e-7 (300 random inputs; `code/onnx_check.py`) |

## Run it (from the microduck_rl repo root)

```bash
V=logs/rsl_rl/velstand/2026-11-03_10-56-19_round3/velstand_round3_model_3999.onnx
P=<precision_step_v2_model_2500.onnx>

uv run python scripts/kick_mission.py $V <ballkick_v3_right_model_1875.onnx> --foot right --calib v3 --precision $P --viewer --auto 30

# train it again: fine-tune from v2 right model_1250 (plain resume; do NOT set MICRODUCK_WARM_START)
MICRODUCK_BALLKICK_V3=1 MICRODUCK_BALL_TARGET_SPEED=0.25 \
  uv run train Mjlab-BallKick-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 750 \
  --agent.resume True --agent.load-run <v2 right run> --agent.load-checkpoint model_1250.pt
```

## Files

| Path | What it is |
|---|---|
| `ballkick_v3_right_model_1875.onnx` | The policy |
| `metadata.json` | Hashes, contract, training, calibration, measured results |
| `config/` | Task config with the v3 switch; the run's `agent.yaml` / `env.yaml` (they record `ball_lateral_velocity` −8) |
| `code/` | `kick_mission.py` (`--calib v3`, eval-only `KICK_LATERAL_SHIFT`), the new reward term, cfg tests, `onnx_check.py`, the sweep scripts and report |
| `results/eval_2026-11-22/` | `SWEEP.txt` / `REF.txt`, per-checkpoint missions and sideways sweeps, finalists' calibration, batteries, GoalKick |
| `results/viewer_auto30_2026-11-22_right/` | Dillon's viewer run (event logs) |
| `results/soccer_4m_2026-11-22/` | 4 m soccer rows, v3 vs v2 (same seeds) |

`code/` and `config/` are a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers), commits `b1ad414c`, `b1f41ef1`, `375289ab`, `f612baa7`.

## Known limits
- **Harder than the original target:** 1.55×. Accepted, since Dillon wanted a little more kick.
- **Right foot only.** The left v2 kick measures +0.47°/mm on the same wide sweep; a left v3 is a separate call.
- **Right-foot near-post misfires** (the duck within 0.25 m of a post) were 28% with v2. They haven't been re-measured separately with v3; the near-post battery's goals went 89 → 152.
- **Calibrated at stance 0 only.**
- **Sim only.**

## License and attribution
The policy file is Apache-2.0, like the rest of this repository (see `LICENSE` at the repo root). The task builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0, see `LICENSE_UPSTREAM_APACHE-2.0`). Credit Pollen Robotics.
