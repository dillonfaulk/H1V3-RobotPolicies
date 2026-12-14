"""Rung 8 (2026-12-12): two exact clones in one CPU MuJoCo world (scripts/duo_world.py) + PolicyInference body_prefix.
The full plumbing proof is scripts/rung8_preflight.py; these pin the properties that must never regress."""
import contextlib
import io
import math
import os
import sys

import mujoco
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import duo_world as dw  # noqa: E402
import infer_policy as ip  # noqa: E402


@pytest.fixture(scope="module")
def world():
    with contextlib.redirect_stdout(io.StringIO()):
        return dw.DuoWorld(2)


def test_per_body_scoping(world):
    b0, b1 = world.bodies
    assert world.model.nu == 28
    for b in world.bodies:
        assert b.policy.n_joints == 14 and len(b.bam.actuator) == 14
        assert all(world.model.actuator(a).name.startswith(b.prefix) for a in b.policy.actuator_ids)
        assert all(world.model.actuator(n).id in b.policy.actuator_ids for n in b.bam.actuator)
    assert not set(b0.policy.joint_qpos_indices) & set(b1.policy.joint_qpos_indices)
    assert b0.policy is not b1.policy and b0.bam is not b1.bam and b0.policy.last_action is not b1.policy.last_action
    assert world.model.nexclude == 2


def test_friction_lookup_ids_stay_inside_each_body(world):
    """bam.mujoco matches friction rows (DOF ids) against joint_indexes; each body's ids must be its own DOFs,
    at the single-duck harness's offset (dof_base + (joint - trunk_joint))."""
    for b in world.bodies:
        own = set(b.dof_ids)
        assert set(b.bam.joint_indexes) <= own
        fj = world.model.joint(b.prefix + "trunk_base_freejoint").id
        d0 = int(world.model.jnt_dofadr[fj])
        assert list(b.bam.joint_indexes) == [d0 + i for i in range(1, 15)]


def test_fail_loud(world):
    onnx = dw.DEFAULT_VELSTAND
    with pytest.raises(KeyError), contextlib.redirect_stdout(io.StringIO()):
        ip.PolicyInference(world.model, world.data, walking_onnx_path=onnx, new_cmd_obs=True, body_prefix="d9_")
    with pytest.raises(KeyError), contextlib.redirect_stdout(io.StringIO()):
        ip.PolicyInference(world.model, world.data, walking_onnx_path=onnx, new_cmd_obs=True)   # no prefix
    with pytest.raises(KeyError):
        world.bodies[0].site_local("nope")
    with pytest.raises(RuntimeError):
        world.bodies[0].step()
    with pytest.raises(KeyError), contextlib.redirect_stdout(io.StringIO()):
        ip.load_mujoco_with_bam_spec(dw.build_spec(2), ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0), 0.005, 0.1,
                                     ip.BAM_VIN_MIN, body_prefixes=("d0_",))


def test_clone_matches_single_duck():
    """A clone (other duck 2.5 m away) follows the single-duck harness trajectory for 1.5 s of stand + walk."""
    import goto_point as gp
    with contextlib.redirect_stdout(io.StringIO()):
        w = dw.DuoWorld(2)
        s = gp.DuckSim(dw.DEFAULT_VELSTAND, scene=dw.SINGLE_XML)
    w.bodies[0].reset(-1.25, 0.0, 0.0)
    w.bodies[1].reset(1.25, 0.0, math.pi)
    w.place_ball(0.0, 1.5)
    w.reset_clock()
    s.reset(-1.25, 0.0, 0.0)
    a = s.policy.ball_qpos_adr
    s.data.qpos[a:a + 7] = [0.0, 1.5, ip.BALL_RADIUS, 1, 0, 0, 0]
    mujoco.mj_forward(s.model, s.data)
    me = w.bodies[0]
    dq = 0.0
    for k in range(75):
        tw = (0.2, 0.0, 0.0) if k >= 25 else (0.0, 0.0, 0.0)
        me.set_twist(tw)
        s.set_twist(tw)
        w.step()
        s.step()
        qa = w.data.qpos[[me.qa + i for i in range(7)] + me.policy.joint_qpos_indices]
        qb = s.data.qpos[[s.qa + i for i in range(7)] + s.policy.joint_qpos_indices]
        dq = max(dq, float(np.max(np.abs(qa - qb))))
    assert dq < 1e-6, dq


def test_chain_target_and_lineup_geometry(world):
    """rung8_chain: T = 0.2 m in front of the receiver, capped at 0.85 m from the ball (Dillon decision 3); the
    owner's line-up spot is km.Mission's own first waypoint (stance - LINE_UP_M on the AIM line)."""
    import kick_mission as km
    import rung8_chain as rc
    km.apply_calibration("v3")
    ball = np.array([0.0, 0.0])
    T, step = rc.target_for(np.array([1.0, 0.0]), ball)            # 1.0 m: plain 0.2 m in front, no step-up
    assert np.allclose(T, [0.8, 0.0]) and step < 1e-9
    T, step = rc.target_for(np.array([1.5, 0.0]), ball)            # 1.5 m: capped at 0.85 m, receiver steps up
    assert np.allclose(T, [0.85, 0.0]) and abs(step - 0.45) < 1e-9
    lu, kh = rc.lineup_point(km, ball, np.array([0.8, 0.3]))
    from goto_point import RunLog
    b0 = world.bodies[0]
    km.set_feet(b0, "right")
    m = km.Mission(b0, None, math.atan2(0.3, 0.8), RunLog(echo=False), foot="right")
    assert abs(m.kh - kh) < 1e-12                                  # aim heading incl. the --calib v3 offset
    want = m.stance_point(ball) - km.LINE_UP_M * np.array([math.cos(m.kh), math.sin(m.kh)])
    assert np.allclose(lu, want)
