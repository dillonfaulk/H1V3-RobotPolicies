# Microduck GoalKick v0 (both feet)

<p align="center">
  <img src="../../images/microduck_goalkick_right_demo.gif" alt="Microduck lining up behind an orange ball and kicking it with its right foot along a yellow arrow through a two-post goal 0.8 m away, in the MuJoCo viewer" width="49%" />
  <img src="../../images/microduck_goalkick_left_demo.gif" alt="Microduck lining up behind an orange ball and kicking it with its left foot along a yellow arrow through a two-post goal 0.8 m away, in the MuJoCo viewer" width="49%" />
</p>
<p align="center"><em>Right foot and left foot, goal 0.8 m past the ball, from Dillon's live 30-mission viewer runs.</em></p>

The duck walks to a ball, lines up so the kick line runs through the centre of a goal, and kicks it in. GoalKick v0 is a **mission feature, not a new policy**: it adds a goal and a referee to the kick mission. Every policy is the published one, unchanged:
- [VelStand round 3](../velstand/README.md) walks in;
- [PrecisionStep v2](../precision_step_v2/README.md) steps onto the stance;
- [BallKick v2](../ballkick_v2/README.md) kicks with its per-foot `--calib v2` aim.

Nothing was trained and no new constants were added. **Sim only.**

This is a step toward Dillon's long-term goal of a 2v2 duck soccer match in sim. The goal geometry and the referee are built to be reused for that.

## Results

### Dillon's live viewer, 30 missions per foot, goal 0.8 m past the ball

| | Goals | Post hits | Misses | Short | Falls |
|---|---|---|---|---|---|
| Right foot (BallKick v2 iteration 1250) | **26** | 4 (1 still went in) | 0 | 0 | 0 |
| Left foot (BallKick v2 iteration 500) | **29** | 1 (went in) | 0 | 0 | 0 |

### Headless battery, 50 missions per row

The approach angle (the duck's walk-in vs the ball-to-goal line) is cycled through 0°, ±45° and ±90°, 10 missions each.

| Goal distance | Right: goals / post hits (in) | Left: goals / post hits (in) | Time to the goal line (R / L) |
|---|---|---|---|
| 0.5 m | **50** / 0 | **50** / 0 | 2.4 / 2.5 s |
| 0.8 m | **43** / 7 (4) | **49** / 1 (1) | 3.8 / 3.9 s |
| 1.1 m (stretch) | **38** / 12 (5) | **44** / 6 (5) | 5.2 / 5.4 s |

On every row, all 50 kicks were taken, with 0 misses, 0 balls stopping short, 0 bumps, 0 falls and 0 times the duck touched a post.

- **Every off-target kick hit a post; none went wide.** A 210 mm goal sits right at the kick's accuracy limit, so goals and post hits both show up.
- **The result was predicted before the build.** Using the kick's measured direction spread, the expected clean-goal rates were 88% / 77% (right, 0.8 / 1.1 m) and 93% / 88% (left). The battery measured 86% / 76% and 98% / 88%.
- **The right foot drifts slightly:** it lands 12–17 mm right of centre at every distance, about −1° on top of its calibrated aim. It's recorded here but not re-calibrated; that's a separate decision.

## The goal

| | |
|---|---|
| Opening | **210 mm clear = 3 ball widths** (Dillon's choice) |
| Posts | 20 mm diameter, 120 mm tall, full collision with the ball and the duck; no crossbar |
| Defined in | `config/goal.xml`: two goals as mocap bodies, placed per mission. The referee reads the dimensions back from the compiled model, so nothing is copied by hand. |
| Scene | `config/scene_allcollisions_ball_goal.xml`. The ball scene is untouched, so every earlier published number stays reproducible. |

## Scoring (`code/soccer_referee.py`)

Pure logic, with no simulator imports, so a future match referee can reuse it. Covered by 10 unit tests.

- **Goal:** the ball's centre crosses the goal line between the posts with no post contact. A clean goal needs the ball within ±70 mm of centre.
- **Post:** any ball–post contact. It's recorded on its own line, with a flag for whether the ball still went in.
- **Miss:** the ball crosses the goal line's extension outside the posts.
- **Short:** the ball never reaches the goal line within 10 s.
- **Signed lateral distance at the line:** + = left of centre, as the kicker sees it.
- **Out of bounds:** the module also has the out-of-bounds rule (the whole ball over the line) for the 2v2 field. GoalKick doesn't use it.

## Run it (from the microduck_rl repo root)

```bash
V=logs/rsl_rl/velstand/2026-11-03_10-56-19_round3/velstand_round3_model_3999.onnx
P=<precision_step_v2_model_2500.onnx>

# live viewer, goal 0.8 m past the ball
uv run python scripts/kick_mission.py $V <ballkick_v2_right_model_1250.onnx> --foot right --calib v2 --precision $P --goal-dist 0.8 --viewer --auto 30

# headless battery (cycles the approach angles)
uv run python scripts/kick_mission.py $V <ballkick_v2_left_model_500.onnx> --foot left --calib v2 --precision $P --goal-dist 0.8 --runs 50 --seed 0
```

Without `--goal-dist`, `kick_mission.py` behaves exactly as before. That was checked byte for byte against the published BallKick v2 runs.

## A rendering bug, found and fixed

Dillon's first viewer runs showed blocky shadows and black lines at the horizon.
- **Cause:** to keep the second goal out of the way, both goals were parked 50 m off. That made MuJoCo size the scene as 100 m across instead of 0.4 m, and it scales its shadow map and depth range to that size.
- **Why the first fix didn't take:** pinning the size in the XML wasn't enough, because the motor-model setup recomputes it.
- **Fix:** the mission restores the size in code.
- **Physics untouched:** rendering is the only thing that uses this setting, and the missions were byte-identical before and after.

## Known limits

- **Frictionless sim ball.** It rolls on at about 0.22 m/s after a kick and never stops. Distance only adds sideways spread and time, so nothing comes up short in sim. On a real floor it would slow down. Ball friction is a separate item.
- **No approach from behind the goal.** Go-to-point v0 has no obstacle avoidance and would walk through the posts.
- **Ground-truth pose and ball.** A camera or pose provider is the next rung.
- **Sim only.**

## Files

| Path | What it is |
|---|---|
| `metadata.json` | Goal size, scoring rules, battery grid, per-foot numbers, findings |
| `config/` | `goal.xml`, `scene_allcollisions_ball_goal.xml` |
| `code/` | `kick_mission.py` (`--goal-dist`), `soccer_referee.py`, `kick_battery.py` (scene entry), `mission_stats.py`, `test_soccer_referee.py` |
| `results/eval_2026-11-14/` | `SUMMARY.txt` and the six battery runs (2 feet × 3 distances) |
| `results/viewer_auto30_2026-11-14_{right,left}/` | Dillon's viewer runs (event logs) |

The code is a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers), commits `3285303d` (goal, referee, `--goal-dist`), `652ecaaa` and `cafebe8e` (render fix), and `bf15c0ad` (evals, viewer runs, 720p clips).

## License and attribution

No new policy files. The code builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0, see `LICENSE_UPSTREAM_APACHE-2.0`). Credit Pollen Robotics.
