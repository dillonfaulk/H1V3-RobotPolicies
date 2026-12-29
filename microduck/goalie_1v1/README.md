# Microduck 1v1 goalie (rung 8, Stage 3b): lead-up to a dive-save goalie

<table>
<tr>
<td width="50%"><a href="../../images/microduck_stage3b_goalie_goal_seed3900.mp4"><img src="../../images/microduck_stage3b_goalie_goal_seed3900.jpg" alt="Two Microducks in the MuJoCo viewer: the ball has rolled past the goalie into the left zone of a three-zone goal, near the left post" /></a></td>
<td width="50%"><a href="../../images/microduck_stage3b_goalie_save_seed3915.mp4"><img src="../../images/microduck_stage3b_goalie_save_seed3915.jpg" alt="Two Microducks in the MuJoCo viewer: the goalie has sidestepped in front of the green aim disc as the orange ball rolls toward it" /></a></td>
</tr>
<tr>
<td><em><b>Goal</b> (<a href="../../images/microduck_stage3b_goalie_goal_seed3900.mp4">MP4, 18.6 s</a>): seed 3900, goal 0.8 m past the ball, shooter aiming at the left zone. The goalie doesn't get across in time.</em></td>
<td><em><b>Save</b> (<a href="../../images/microduck_stage3b_goalie_save_seed3915.mp4">MP4, 23.3 s</a>): seed 3915, goal 0.8 m past the ball, shooter aiming at the right zone. The goalie sidesteps about 0.2 m and blocks a shot that was on target; the ball stops short.</em></td>
</tr>
</table>

Both clips use the same setup: the shooter on BallKick v3 right with its stance 30 mm closer to the ball (a harder kick, about 0.52 m/s), against the scripted goalie below. They're development seeds, replayed exactly in the MuJoCo viewer at real time. **Sim only, ground-truth world state.**

**No new policy.** This is the first goalie in the rung 8 soccer ladder: a script that positions a frozen walking policy. It's the lead-up to the next policy, a **dive-save goalie** that throws itself onto the ground to block a shot it can't walk to.

## The setup

Two exact clones of the Microduck share one MuJoCo world (`code/duo_world.py`, from the passing stage) on the frozen soccer stack:
- VelStand 4250 (with the neck clip);
- PrecisionStep v2;
- BallKick v3 right (`--calib v3`).

- **Goal:** the Stage 3a triple goal (`config/goal_triple.xml`).
  - Solid outer posts give a 670 mm mouth.
  - Two ghost inner posts, which the ball passes through, split it into left / centre / right zones.
  - Scene: `config/scene_goal3_world.xml`, with no robot; the clones are attached at build time.
- **Shooter:** Stage 3a's ground-truth GoalKick mission. It waits 3 s while the goalie takes position, then aims at the centre of the zone **farthest from the goalie**.
  - The goal is placed 0.8 or 1.2 m past the ball.
  - The ball sits up to ±0.20 m to either side of the goal's centre line, so the goalie has to move.
- **Goalie (script, locked design):**
  - stands 0.10 m in front of the goal line, facing the field;
  - tracks the ball's sideways position, clamped to ±0.205 m, by sidestepping on VelStand (top speed about 0.13 m/s);
  - gets up on VelStand if it falls.

## What the measurements say (development seeds 3900–3939, 20 shots per distance)

Locked bars, with counting definitions locked by Dillon:

| Bar | Locked goalie vs v3 as is |
|---|---|
| Goalie positioning error with the ball still, median ≤ 30 mm | **5.5 mm** (p90 17.6) |
| Own-goals = 0 | **0** |
| Goalie unforced falls ≤ 1 per 20 episodes | **0 of 40** |
| Scoring rate 20–80% (balanced) | **0/40: the goalie saves everything** |

v3's shot takes seconds to reach the goal, so a goalie tracking the rolling ball just walks across in front of it. Dillon chose to rebalance by **kicking harder, not handicapping the goalie**. The scoring rate against shot speed, with the goalie unchanged:

| Shot | Peak ball speed | Goals at 0.8 m | Goals at 1.2 m | Overall |
|---|---|---|---|---|
| v3 right (standard stance) | 0.39 m/s | 0/20 | 0/20 | 0% |
| v3, stance 10 mm closer | 0.44 | 2/20 | 0/20 | 5% |
| v3, stance 20 mm closer | 0.48 | 5/20 | 1/20 | 15% |
| **v3, stance 30 mm closer (the clips)** | **0.52** | **8/20** | **1/20** | **22.5%** |
| v3, stance 40 mm closer | 0.60 | | | 34/40 aborted: the duck bumps the ball stepping in |
| Third-party hard kick ([witcheer/microduck-kick-right](https://huggingface.co/witcheer/microduck-kick-right), calibrated; **not hosted here**) | 1.25 | 17/17 kicked | 18/19 kicked | 97% (4 whiffs) |

- Every row: 0 own-goals, 0 falls, 0 ghost-post contacts, positioning 5.5 mm.
- The balanced band sits between about 0.6 and 0.9 m/s of shot speed. That's the target for the next kick (a faster BallKick) and for the dive-save goalie's design.
- Other levers were measured and set aside: slower goalie sidesteps, a goalie that freezes at the kick, aiming nearer the post, and a goalie reaction delay. Dillon chose not to handicap the goalie. The delay curve is kept in `results/balance_probes/`.

Episodes replay exactly: a December fix made every reset leave the simulator as freshly loaded (`code/goto_point.py` `DuckSim.reset`, `code/duo_world.py`; pinned by `code/test_reset_isolation.py`).

## Run it (from the microduck_rl repo root, branch `local/velstand-own-teachers` at `c5c04735` or later)

```bash
# the two clips (no PRIME prefix; orange disc = goalie's target, green disc = shooter's aim point)
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 KICK_STANCE_SHIFT=0.030 uv run python logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py --viewer --dist 0.8 --seed 3900
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 KICK_STANCE_SHIFT=0.030 uv run python logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py --viewer --dist 0.8 --seed 3915
# a 40-shot development battery
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 KICK_STANCE_SHIFT=0.030 uv run python logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py --seed-base 3900 --n 20 --dists 0.8,1.2 --out /tmp/goalie_dev
```

## Files

| Path | What it is |
|---|---|
| `code/goalie_1v1.py` | The 1v1 harness: shooter mission, goalie script, locked counting, batteries, viewer, probe switches (all off by default) |
| `code/duo_world.py` | The two-clone world (now takes the scene as an argument), with the episode-isolating reset |
| `code/goto_point.py` | `DuckSim`, with the episode-isolating reset |
| `code/triple_goal.py` | Triple-goal zones and aim points |
| `code/test_reset_isolation.py`, `code/test_triple_goal.py` | Tests: reused simulator = fresh simulator; ghost posts phase, solid posts don't |
| `config/goal_triple.xml`, `config/scene_goal3_world.xml` | The triple goal and the robot-free world scene |
| `results/measure_first/` | The locked goalie against v3 as is |
| `results/kick_harder/` | The shot-speed sweep above (v3 stance shifts, calibrated third-party hard kick) |
| `results/balance_probes/` | The other levers (goalie sidestep cap, reaction delay, freeze, near-post aim) |

The kick-mission code, referee and policies these use are in their own entries (`../goalkick/`, `../ballkick_v3/`, `../precision_step_v2/`, `../velstand/`) and in the fork. Raw per-episode JSON stays in the fork (`logs/evals/rung8_2026-12-27/stage3b/`).

**License:** the code derives from Pollen Robotics' Apache-2.0 [microduck_rl](https://github.com/pollen-robotics/microduck_rl) and keeps that license (`LICENSE_UPSTREAM_APACHE-2.0`). The clips are my own recordings of the simulation.
