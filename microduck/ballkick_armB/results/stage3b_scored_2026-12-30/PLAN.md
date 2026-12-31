# Stage 3b scored battery, plan (committed BEFORE the run, 2026-12-30)

Order: Dillon (relayed by the coordinating agent), H1V3-MSG-68 (2026-12-30). Run once, on arm B finalist `model_2624` as calibrated (aim offset
-2.3 deg, stance 0), spending the reserved scored seeds 3400-3699. Same locked 3b setup and counting definitions as the
development set. No retraining, recalibration or seed substitution. Pass/fail per bar; no summary verdict, no closure
call. Stop after the report.

## Setup (unchanged from the development runs)

- Harness `logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py`. Since the arm B development run (fork 33b5027b), the
  only change is the viewer-exit fix (2aa2568e, viewer path only; the battery path is untouched).
- Shooter: Stage 3a's ground-truth GoalKick mission with `STAGE3B_KICK` = arm B 2624 ONNX
  (`logs/evals/ballkick/armB_t050_eval_2026-12-29/onnx/armB_model_2624.onnx`), `KICK_AIM_OFFSET_DEG=-2.3`,
  `KICK_STANCE_SHIFT=0`, kick hold 2.0 s (mission default), PrecisionStep v2, VelStand 4250, neck clip on.
- Goalie: the locked script (0.10 m in front of the line, tracks the ball's lateral clamped to +-0.205 m, sidesteps on
  VelStand, faces the field), unhandicapped; reaction-delay switch unset.
- Geometry: triple goal 0.8 or 1.2 m past the ball, ball lateral +-0.20 m, approach angles cycled 0 / +-45 / +-90.

## Seeds and cells

- **0.8 m: seeds 3400-3549 (150 shots). 1.2 m: seeds 3550-3699 (150 shots).** `--seed-base 3400 --n 150 --dists 0.8,1.2`.
- Zones are chosen by the shooter (farthest from the goalie at decision time), so per-zone counts are reported as they fall.

## Locked bars and counting (Dillon, 2026-12-26 / 2026-12-27)

| Bar | Counting |
|---|---|
| Scoring rate 20-80% (balanced) | goals / shots kicked; overall, plus by distance and by zone |
| Goalie positioning error median <= 30 mm, ball still | goalie's sideways distance from its target, every tick from the 3 s hold until the kick while the ball is still |
| Own-goals = 0 | went in after a goalie touch although the pre-touch line was missing the mouth |
| Goalie unforced falls <= 1 per 20 episodes | goalie fall with no duck-to-duck contact in the second before it |

Also reported: saves, misses with no goalie touch, referee outcomes, aborts, shooter falls, duck-to-duck contact,
ghost-post contacts, peak ball speed.
