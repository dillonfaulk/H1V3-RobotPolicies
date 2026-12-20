"""Hack8 sprint v06 sim test (2026-12-18): 2 m sprint battery, CPU MuJoCo + BAM, single duck, flat floor.

Brief: n3z-jr -> Claude Code mail "Hack8 sprint v06 sim test brief -- Dillon approved -- 2026-12-18". Sim only,
no fine-tune, no adoption, no vaulting: the policy (Hugging Face Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06
@ 3e6e0ea4, sha256 2569a184...) has NO stated license, so it lives in external/ (git-excluded) and is not committed.

Episode (decorrelated, the rung 7 heading-probe recipe): random start yaw, joint start noise N(0, 0.03) rad, gyro
bias +-0.03 rad/s, a stand of 1-3 s at zero twist (with the policy under test), then a constant twist (vx, 0, 0)
for 6 s. Same seeds for every policy. Course = the start heading; progress = displacement along it.
  t_2m       time from the twist command to 2 m of progress (None if not reached in 6 s or fell first)
  mean_v     2 m / t_2m;  top_v = max of the 0.5 s moving average of world speed along the course
  drift      yaw change and lateral offset when 2 m is crossed
  fall       tilt > 45 deg or trunk < 0.06 m at any time in the 6 s
  servo load action rate mean |a_t - a_t-1|, action acc mean |a_t - 2a_t-1 + a_t-2| (policy output, rad),
             peak |joint velocity| over the leg joints (rad/s)
  neck       share of ticks whose neck_pitch target is outside 4250's clip range (measured with the clip OFF)

usage (repo root):  env -u PYTHONPATH MICRODUCK_NECK_CLIP=0|1 uv run python logs/evals/hack8_sprint_2026-12-18/sprint_battery.py NAME=ONNX [--n 10]
"""
import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
VXS = (0.3, 0.5, 1.0, 1.5, 2.0)
COURSE, RUN_S = 2.0, 6.0
LEG = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]
_C = {}


def run(job):
    onnx, vx, ep = job
    if _C.get("onnx") != onnx:
        with contextlib.redirect_stdout(io.StringIO()):
            import goto_point as gp
            import infer_policy as ip
            sim = gp.DuckSim(onnx)
        _C.update(onnx=onnx, sim=sim, raw=sim.policy.get_base_ang_vel, infer=sim.policy.infer, ip=ip)
    sim, raw, ip = _C["sim"], _C["raw"], _C["ip"]
    import mujoco
    acts = []

    def infer():
        a = _C["infer"]()
        acts.append(np.array(a, dtype=np.float64).copy())
        return a
    sim.policy.infer = infer
    rng = np.random.default_rng(200_003 * ep + 17)          # same seeds for every policy and every vx
    bias = rng.uniform(-0.03, 0.03, 3).astype(np.float32)
    sim.policy.get_base_ang_vel = lambda: raw() + bias
    yaw0 = rng.uniform(-math.pi, math.pi)
    sim.reset(0.0, 0.0, yaw0)
    for q in sim.policy.joint_qpos_indices:
        sim.data.qpos[q] += rng.normal(0, 0.03)
    mujoco.mj_forward(sim.model, sim.data)
    stand = rng.uniform(1.0, 3.0)
    sim.set_twist((0.0, 0.0, 0.0))
    fell = False
    while sim.t < stand:
        sim.step()
        _, tilt, z = sim.pose()
        if tilt > 45 or z < 0.06:
            fell = True
            break
    (x0, y0, yawc), _, _ = sim.pose()
    u = np.array([math.cos(yawc), math.sin(yawc)])
    n = np.array([-u[1], u[0]])
    acts.clear()
    sim.set_twist((vx, 0.0, 0.0))
    t0, prog, vbuf, top, t2, at2, qv = sim.t, [], [], 0.0, None, None, 0.0
    lo, hi = ip.NECK_CLIP_RANGE
    while not fell and sim.t - t0 < RUN_S:
        sim.step()
        (x, y, yaw), tilt, z = sim.pose()
        if tilt > 45 or z < 0.06:
            fell = True
            break
        d = np.array([x - x0, y - y0])
        p = float(d @ u)
        v = float(np.array(sim.data.qvel[sim.va:sim.va + 2]) @ u)
        vbuf.append(v)
        if len(vbuf) >= 25:
            top = max(top, float(np.mean(vbuf[-25:])))
        qv = max(qv, float(np.max(np.abs(sim.data.qvel[[sim.policy.joint_qvel_indices[j] for j in LEG]]))) if hasattr(sim.policy, "joint_qvel_indices") else 0.0)
        if t2 is None and p >= COURSE:
            t2 = sim.t - t0
            at2 = {"yaw_deg": round(math.degrees((yaw - yawc + math.pi) % (2 * math.pi) - math.pi), 1),
                   "lateral_m": round(float(d @ n), 3)}
        prog.append(p)
    A = np.array(acts)
    neck = A[:, 5] + sim.policy.default_pose[5] if len(A) else np.zeros(0)
    return {"vx": vx, "ep": ep, "fell": fell, "t_2m": None if t2 is None or fell and t2 is None else round(t2, 3),
            "top_v": round(top, 3), "progress_6s": round(prog[-1], 3) if prog else 0.0, "at_2m": at2,
            "act_rate": round(float(np.mean(np.abs(np.diff(A, axis=0)))), 4) if len(A) > 2 else None,
            "act_acc": round(float(np.mean(np.abs(np.diff(A, n=2, axis=0)))), 4) if len(A) > 3 else None,
            "peak_leg_qvel": round(qv, 2),
            "neck_out_of_clip": round(float(np.mean((neck < lo) | (neck > hi))), 4) if len(neck) else None,
            "neck_min": round(float(neck.min()), 3) if len(neck) else None}


def summarize(name, rows, clip):
    L = [f"{name} (MICRODUCK_NECK_CLIP={clip}); '2 m reached' = crossed before any fall; falls = any fall in the 6 s"]
    L.append(f"  {'vx':>4s} {'2 m reached':>11s} {'t_2m med [min,max]':>22s} {'mean v':>7s} {'top v':>6s} {'falls':>6s} "
             f"{'yaw@2m med|max|':>16s} {'lat@2m med':>10s} {'act rate':>8s} {'act acc':>8s} {'peak qvel':>9s} {'neck>clip':>9s}")
    for vx in VXS:
        R = [r for r in rows if r["vx"] == vx]
        ok = [r for r in R if r["t_2m"] is not None]          # crossed 2 m before any fall
        t = [r["t_2m"] for r in ok]
        f = lambda v: f"{np.median(v):.2f}" if v else "  -  "
        L.append(f"  {vx:>4.1f} {len(ok):>5d}/{len(R):<5d} {f(t):>8s} [{min(t, default=float('nan')):.2f},{max(t, default=float('nan')):.2f}] "
                 f"{(2.0 / np.median(t)) if t else float('nan'):>7.2f} {np.median([r['top_v'] for r in R]):>6.2f} "
                 f"{sum(r['fell'] for r in R):>3d}/{len(R):<2d} "
                 f"{f([abs(r['at_2m']['yaw_deg']) for r in ok]):>8s}|{max([abs(r['at_2m']['yaw_deg']) for r in ok], default=float('nan')):>5.1f}| "
                 f"{f([r['at_2m']['lateral_m'] for r in ok]):>10s} {np.median([r['act_rate'] for r in R if r['act_rate'] is not None]):>8.3f} "
                 f"{np.median([r['act_acc'] for r in R if r['act_acc'] is not None]):>8.3f} {np.median([r['peak_leg_qvel'] for r in R]):>9.1f} "
                 f"{100 * np.mean([r['neck_out_of_clip'] for r in R if r['neck_out_of_clip'] is not None]):>8.1f}%")
    return L


def run_viewer(onnx, vx, seconds):
    """Passive MuJoCo viewer (no PRIME prefix): stand 2 s, then constant twist (vx, 0, 0); camera follows."""
    import time
    import mujoco
    import mujoco.viewer
    with contextlib.redirect_stdout(io.StringIO()):
        import goto_point as gp
        sim = gp.DuckSim(onnx)
    sim.reset(0.0, 0.0, 0.0)
    with mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.6, -25, 120
        last = time.time()
        while v.is_running() and sim.t < 2.0 + seconds:
            sim.set_twist((0.0, 0.0, 0.0) if sim.t < 2.0 else (vx, 0.0, 0.0))
            sim.step()
            (x, y, _), tilt, _ = sim.pose()
            v.cam.lookat[:] = [x, y, 0.08]
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"t {sim.t:5.1f}s  cmd vx {0.0 if sim.t < 2.0 else vx:.1f}  x {x:5.2f} m  tilt {tilt:4.1f}", ""))
            v.sync()
            dt = 0.02 - (time.time() - last)
            if dt > 0:
                time.sleep(dt)
            last = time.time()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--viewer", type=float, default=None, metavar="VX", help="watch one run at this vx")
    ap.add_argument("--seconds", type=float, default=6.0)
    a = ap.parse_args()
    name, onnx = a.spec.split("=", 1)
    onnx = os.path.abspath(onnx)
    if a.viewer is not None:
        run_viewer(onnx, a.viewer, a.seconds)
        sys.exit(0)
    clip = os.environ.get("MICRODUCK_NECK_CLIP", "unset")
    jobs = [(onnx, vx, ep) for vx in VXS for ep in range(a.n)]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(run, jobs, chunksize=2))
    L = summarize(name, rows, clip)
    print("\n".join(L))
    out = os.path.dirname(os.path.abspath(__file__))
    tag = f"{name}_clip{clip}"
    json.dump(rows, open(os.path.join(out, f"{tag}.json"), "w"), indent=1)
    open(os.path.join(out, f"{tag}.txt"), "w").write("\n".join(L) + "\n")
