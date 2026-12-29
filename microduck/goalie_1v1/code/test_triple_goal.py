import math
import os
import sys

import mujoco

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import triple_goal as tg  # noqa: E402
from soccer_referee import Goal, GoalReferee  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCENE = os.path.join(REPO, "src/mjlab_microduck/robot/microduck/scene_allcollisions_ball_goal3.xml")


def test_model_ghosts_do_not_collide_and_mouth_is_670_mm():
    m = mujoco.MjModel.from_xml_path(SCENE)
    for n in ("goal_t_ghost_left", "goal_t_ghost_right"):
        g = m.geom(n)
        assert g.contype[0] == 0 and g.conaffinity[0] == 0
    for n in ("goal_t_post_left", "goal_t_post_right"):
        assert m.geom(n).contype[0] == 1
    ly, ry, r = m.geom("goal_t_post_left").pos[1], m.geom("goal_t_post_right").pos[1], m.geom("goal_t_post_left").size[0]
    assert abs((ly - ry) - 2 * r - 0.670) < 1e-9
    assert abs(m.geom("goal_t_ghost_left").pos[1] - tg.GHOST_Y) < 1e-9


def test_zones_and_aim_points():
    assert [tg.zone_of(v) for v in (0.3, 0.12, 0.0, -0.11, -0.3)] == ["left", "left", "centre", "centre", "right"]
    g = Goal(1.0, 2.0, 0.0, 0.335, 0.010)            # facing +x: left = +y
    assert tg.aim_point(g, "left") == (1.0, 2.0 + tg.MODULE_STEP)
    g = Goal(0.0, 0.0, math.pi / 2, 0.335, 0.010)    # facing +y: left = -x
    x, y = tg.aim_point(g, "left")
    assert abs(x + tg.MODULE_STEP) < 1e-12 and abs(y) < 1e-12


def test_referee_counts_a_goal_through_a_ghost_zone():
    g = Goal(0.0, 0.0, 0.0, 0.335, 0.010)
    ref = GoalReferee(g)
    for k, x in enumerate((-0.2, -0.1, 0.0, 0.1)):
        res = ref.update(0.1 * k, x, 0.25)            # a ball at lateral +0.25 m: through the left module
    assert res["goal_outcome"] == "goal" and tg.zone_of(res["goal_lateral_mm"] / 1000) == "left"


def test_ball_phases_through_ghost_posts_but_not_outer_posts():
    """Roll the ball straight at each post (goal placed at the origin, facing +x): ghosts let it through untouched,
    the solid outer posts stop or deflect it."""
    import numpy as np
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    gb = m.body("goal_t")
    ball_j = m.joint("ball_free")
    qa, va = m.jnt_qposadr[ball_j.id], m.jnt_dofadr[ball_j.id]
    res = {}
    for name in ("goal_t_ghost_left", "goal_t_ghost_right", "goal_t_post_left", "goal_t_post_right"):
        mujoco.mj_resetData(m, d)
        d.mocap_pos[gb.mocapid[0]] = [0.0, 0.0, 0.0]
        d.mocap_quat[gb.mocapid[0]] = [1, 0, 0, 0]
        y = m.geom(name).pos[1]
        d.qpos[qa:qa + 7] = [-0.20, y, 0.035, 1, 0, 0, 0]
        d.qvel[va:va + 6] = [0.6, 0, 0, 0, 0, 0]
        touched = False
        gid = m.geom(name).id
        for _ in range(400):
            mujoco.mj_step(m, d)
            touched |= any(gid in (int(c.geom1), int(c.geom2)) for c in d.contact[:d.ncon])
        res[name] = (touched, float(d.qpos[qa]))
    for g in ("goal_t_ghost_left", "goal_t_ghost_right"):
        assert not res[g][0] and res[g][1] > 0.045, res       # through and fully past the post (radius 0.010 + ball 0.035)
    for g in ("goal_t_post_left", "goal_t_post_right"):
        assert res[g][0], res                                   # the solid posts are hit
