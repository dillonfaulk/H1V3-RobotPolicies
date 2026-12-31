"""Kick gears (Dillon 2026-12-30, H1V3-MSG-71): soft = BallKick v3 right (passes), hard = arm B 2624 (shots)."""
import hashlib
import math
import os
import sys
import types

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import kick_mission as km  # noqa: E402

ARMB_EVALUATED = "logs/evals/ballkick/armB_t050_eval_2026-12-29/onnx/armB_model_2624.onnx"


def _sha(p):
    return hashlib.sha256(open(os.path.join(REPO, p), "rb").read()).hexdigest()


def test_gear_rule():
    assert km.gear_for("pass") == "soft" and km.gear_for("shot") == "hard"
    assert km.KICK_GEARS["soft"]["calib"] == "v3" and km.KICK_GEARS["hard"]["calib"] == "armB"


def test_gear_files_exist_and_hard_is_the_evaluated_finalist():
    for g in km.KICK_GEARS.values():
        assert os.path.exists(os.path.join(REPO, g["onnx"])), g["onnx"]
    if os.path.exists(os.path.join(REPO, ARMB_EVALUATED)):      # the eval copy is local-only
        assert _sha(km.KICK_GEARS["hard"]["onnx"]) == _sha(ARMB_EVALUATED)


def test_armB_calibration():
    assert km.CALIBRATIONS["armB"]["right"] == (0.0, -2.3)
    assert km.CALIBRATIONS["armB"]["left"] == km.CALIBRATIONS["v3"]["left"]      # arm B is right-foot only


def test_per_mission_calibration_and_fallback():
    m = types.SimpleNamespace(foot="right", calib="armB")
    assert math.isclose(km.Mission.aim_offset(m), math.radians(-2.3))
    assert km.Mission.stance_shift(m) == 0.0
    m.calib = None                                                                # module-wide, as before
    assert km.Mission.aim_offset(m) == km.KICK_AIM_OFFSET["right"]
    assert km.Mission.stance_shift(m) == km.PRECISE_STANCE_SHIFT_M["right"]
