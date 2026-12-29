"""Reset fix (2026-12-26): an episode on a reused sim must equal the same episode on a freshly built sim.
Five things used to carry over (BAM-written friction/damping in the model, ctrl, solver warm-start, delay-buffer index,
bam.last_ts); logs/evals/reset_fix_2026-12-26/PLAN.md."""
import contextlib
import io
import os
import sys

import numpy as np

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import duo_world as dw  # noqa: E402
import kick_battery as kb  # noqa: E402

VELSTAND = os.path.join(REPO, "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx")


def _walk_duck(sim, steps, seed=7):
    # The battery reset (random tilt, 0.11-0.12 m, feet in contact): a plain DuckSim.reset at 0.125 m with zero
    # velocity happens to hide the leak (leaked friction acts on no motion).
    sim.reset_episode(np.random.default_rng(seed), foot="right")
    sim.policy.ort_session = sim.policy.walking_session
    sim.set_twist((0.2, 0.0, 0.3))
    for _ in range(steps):
        sim.step()
    return np.concatenate([sim.data.qpos, sim.data.qvel, sim.policy.last_action])


def test_ducksim_reset_is_episode_isolated():
    with contextlib.redirect_stdout(io.StringIO()):
        fresh = kb.KickSim(VELSTAND, os.path.join(REPO, kb.SCENES["allcollisions_ball"]))
        warm = kb.KickSim(VELSTAND, os.path.join(REPO, kb.SCENES["allcollisions_ball"]))
    ref = _walk_duck(fresh, 40)
    _walk_duck(warm, 91, seed=8)                 # a different, longer episode first (odd length: buffer index moves)
    assert np.array_equal(_walk_duck(warm, 40), ref)


def _walk_world(w, steps):
    w.reset_clock()
    for b, (x, yaw) in zip(w.bodies, ((-0.5, 0.0), (0.5, 3.1))):
        b.reset(x, 0.0, yaw, z=0.112)            # feet start in contact (see _walk_duck)
        b.set_twist((0.2, 0.0, -0.2))
    w.place_ball(0.0, 0.4)
    for _ in range(steps):
        w.step()
    return np.concatenate([w.data.qpos, w.data.qvel] + [b.policy.last_action for b in w.bodies])


def test_duoworld_reset_is_episode_isolated():
    with contextlib.redirect_stdout(io.StringIO()):
        fresh = dw.DuoWorld(2)
        warm = dw.DuoWorld(2)
    ref = _walk_world(fresh, 30)
    _walk_world(warm, 71)
    assert np.array_equal(_walk_world(warm, 30), ref)
