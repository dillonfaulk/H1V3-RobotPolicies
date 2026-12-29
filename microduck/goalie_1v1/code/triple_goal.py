"""Triple goal (rung 8 Stage 3a, 2026-12-23): zone geometry and aiming. Pure functions, no simulator imports.

The model is src/mjlab_microduck/robot/microduck/goal_triple.xml: solid outer posts at lateral +-0.345 m, ghost inner
posts (the ball passes through) at +-0.115 m. A soccer_referee.Goal built from the OUTER posts (kick_mission.place_goal
with goal name "goal_t") scores goal / post / miss / no_cross for the whole 670 mm mouth; the zone comes from the
lateral position where the ball crossed the line. Lateral sign as soccer_referee: + = left facing into the goal.
"""
import math

GHOST_Y = 0.115           # ghost-post centres (= the 210 mm module's post centres)
MODULE_STEP = 0.230       # module centre to module centre (210 mm opening + one 20 mm post)
ZONES = ("left", "centre", "right")
ZONE_AIM = {"left": +MODULE_STEP, "centre": 0.0, "right": -MODULE_STEP}


def zone_of(lateral_m):
    """Zone a goal went in, from the crossing lateral (m, goal frame)."""
    if lateral_m > GHOST_Y:
        return "left"
    if lateral_m < -GHOST_Y:
        return "right"
    return "centre"


def aim_point(goal, zone):
    """World xy of the zone's centre on the goal line (goal: soccer_referee.Goal)."""
    off = ZONE_AIM[zone]
    # goal frame +y is left facing INTO the goal: world = centre + off * (-sin yaw, cos yaw)
    return goal.cx - off * math.sin(goal.yaw), goal.cy + off * math.cos(goal.yaw)
