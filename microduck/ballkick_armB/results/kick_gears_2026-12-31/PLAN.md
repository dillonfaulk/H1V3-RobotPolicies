# Kick gears wiring (H1V3-MSG-71 item 1): change and regression plan (committed with the code, before the regression ran)

Dillon 2026-12-30: arm B 2624 (calibrated -2.3 deg) is the soccer stack's hard-kick gear; BallKick v3 stays the soft
/ passing gear. Wire the selection; report exactly what changed and the regression.

## What changes

- `scripts/kick_mission.py`:
  - `CALIBRATIONS["armB"]` = right (stance 0, aim -2.3 deg), left = v3's (arm B is right-foot only).
  - `KICK_GEARS`: soft = v3 right 1875 (`ballkick_v3_right_model_1875.onnx`, calib v3), hard = arm B 2624
    (`logs/rsl_rl/ball_kick_v3_right/2026-12-29_19-21-30_armB_t050/armB_t050_model_2624.onnx`, calib armB).
  - `gear_for(kind)`: pass -> soft, shot -> hard.
  - `Mission(..., calib=None)`: a per-mission calibration. None = the module-wide calibration, exactly as before.
- `scripts/rung8_chain.py`: `_world()` loads both gears; `kick_gear(kind)`. Stage 1 (chain) and Stage 2 (loose) kicks
  are passes, so they now ask for `kick_gear("pass")`: the same v3 bytes and the same v3 calibration as before.
- Unchanged: closed-stage records (3a / 3b harnesses and their env overrides), `play.py` (takes its kick on the
  command line; no default exists to change), the VelStand / PrecisionStep defaults.

## Regression (`regress.py`; reproduces reported runs, no new claims)

- R1 Stage 1 chain 1.0 m seeds 100-109: bit-identical to the reported run (pass path).
- R2 Stage 2 scored seeds 100-119 (Stage 2 switches): bit-identical on every recorded field (pass path).
- R3 hard gear: 20 of the 3b scored episodes (0.8 m seeds 3400-3409, 1.2 m seeds 3550-3559) through the gear registry's
  ONNX and `Mission(calib="armB")` with NO environment calibration: identical to the scored battery (which used the
  eval-copy ONNX and env `KICK_AIM_OFFSET_DEG=-2.3`). Proves the registry and the per-mission calibration ARE the
  evaluated configuration. Spent seeds, re-run for reproduction only.
- Unit tests: `tests/test_kick_gears.py` (rule, files, the hard gear's bytes = the evaluated finalist, calibration,
  per-mission vs module fallback) + the full suite.
