# Microduck BallKick arm B (right foot): the hard-kick gear

A harder right-foot kick for shots on goal. It's [BallKick v3](../ballkick_v3/README.md) retrained to twice the ball speed, with v3's direction stability kept. In the soccer stack it's the **hard gear**: shots use arm B, and passes stay on v3 (the soft gear). Same contract and mission as v3 (VelStand → [PrecisionStep v2](../precision_step_v2/README.md) → kick → VelStand), with its own calibration. **Sim only**; nothing here has run on the physical robot.

## Why arm B

The [1v1 goalie](../goalie_1v1/README.md) saved **40 of 40** v3 shots on the development set: v3's ball (about 0.39 m/s) gives a sidestepping goalie seconds to walk across. Dillon chose to rebalance by **kicking harder, not handicapping the goalie**. A speed sweep put the balanced 20–80% scoring band at about 0.6–0.9 m/s of shot speed. v3 has no speed input, so arm B retrains it with one variable changed: the training target ball speed, 0.25 → **0.50 m/s**.

## Results

### The six acceptance bars (locked by Dillon before evaluation)

Protocol: v3's, on today's soccer stack (VelStand 4250 with the neck clip). Plan committed before any evaluation. Finalist chosen by a pre-committed rule.

| # | Bar | Arm B 2624 | |
|---|---|---|---|
| 1 | Peak ball speed median 0.65–0.85 m/s | **0.667 m/s** (60 calibrated missions; v3 0.385) | Pass |
| 2 | Sideways placement sensitivity ≤ 0.16°/mm | **+0.004°/mm** (95% CI −0.04 to +0.05; v3 +0.10 on the same protocol) | Pass |
| 3 | Direction std ≤ 2.4°, calibrated median within ±2° | **1.37°**, median **−0.30°** | Pass |
| 4 | Missions 60/60 with 0 falls; batteries ≥ 49/50 (standing / handoff / push 1.0 s / push 3.5 s) | **60/60, 0 falls; 50 / 49 / 49 / 49** (3 clean whiffs, duck standing) | Pass |
| 5 | Three-zone goal: ≥ 90% in the chosen zone at 0.8 m | **150/150**, and 150/150 at 1.2 m | Pass |
| 6 | 1v1 goalie development set: scoring 20–80% | **24/40 = 60%** | Pass |

### The scored 1v1 goalie battery (fresh seeds 3400–3699, run once)

| | Goals | Rate |
|---|---|---|
| All | 186/300 | **62.0%** (95% CI 56–67%) |
| Goal 0.8 m past the ball | 125/150 | 83.3% |
| Goal 1.2 m past the ball | 61/150 | 40.7% |

- **The goalie still meets all its bars:** positioning median 5.3 mm, 0 own-goals, 0 falls in 300.
- **Same development shots, other kicks:** v3 0/40; v3 with a closer stance (0.52 m/s) 9/40; a third-party hard kick (1.25 m/s, not hosted here) 35/36.

### Training

- **Run:** a fine-tune (plain resume) from v3 right `model_1875`, iterations 1875 → 2624, 4,096 envs, about 37 min on one GPU, no NaNs. The reward weights are unchanged from v3.
- **Every saved checkpoint** (2000–2624) kicked 160/160 with 0 falls in the sweep; 2624 had the lowest sideways sensitivity.

## Calibration and use

| | |
|---|---|
| File | `ballkick_armB_right_model_2624.onnx` (sha256 `a4f5d9fa…2260`) |
| Contract | `[1, 61]` → `[1, 14]`, 50 Hz, normalizer baked in, ball-blind |
| Calibration | aim offset **−2.3°** (uncalibrated drift +2.3° left), stance 0: `CALIBRATIONS["armB"]` |
| Gear | `kick_mission.KICK_GEARS["hard"]`; `gear_for("shot") == "hard"`; per-mission calibration `Mission(..., calib="armB")` |

```bash
# from the microduck_rl repo root (fork branch local/velstand-own-teachers)
MICRODUCK_NECK_CLIP=1 KICK_STANCE_SHIFT=0 KICK_AIM_OFFSET_DEG=-2.3 \
  uv run python scripts/kick_mission.py <velstand_4250.onnx> <ballkick_armB_right_model_2624.onnx> --foot right \
  --precision <precision_step_v2.onnx> --viewer
```

The soccer wiring was regression-checked: the passing stages reproduce bit for bit (Stage 1 10/10, Stage 2 20/20). The hard gear through the registry reproduces 20/20 scored goalie episodes (`results/kick_gears_2026-12-31/`).

## Known weaknesses

- **Right foot only.** The left foot stays on BallKick v2 left.
- **It rolls far:** a 0.67 m/s ball travels about 2.4 m in 5 s, so expect more overshoot and out-of-bounds on the 4 m field than with v3. That's why passes stay on v3.
- **Speed:** 1.33× its 0.50 target, by design (the balance bracket asked for 0.6–0.9 m/s).
- **Sim only.**

## Files

| Path | What it is |
|---|---|
| `ballkick_armB_right_model_2624.onnx` | The policy |
| `metadata.json` | Provenance, hashes, calibration, every bar and battery number |
| `config/` | The task config (`MICRODUCK_BALL_TARGET_SPEED`) and the run's `agent.yaml` / `env.yaml` |
| `code/` | `kick_mission.py` (gears, `--calib`, per-mission calibration), the evaluation scripts, `onnx_check.py`, `test_kick_gears.py` |
| `results/eval_2026-12-29/` | Plan, the stage 1 sweep (every checkpoint + the v3 reference), and stage 2 (missions, batteries, three-zone goal, goalie development set) |
| `results/stage3b_scored_2026-12-30/` | The scored 1v1 goalie battery and its plan |
| `results/kick_gears_2026-12-31/` | The soccer-gear wiring regression |

**License:** Apache-2.0, like the rest of this repository. The task builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0). Credit Pollen Robotics.
