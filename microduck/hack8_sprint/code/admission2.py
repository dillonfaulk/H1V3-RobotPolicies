"""Hack8 sprint v06 -- admission test 2 (2026-12-18): steering, sprint<->VelStand hand-off, fall / get-up.

Brief: n3z-jr -> Claude Code mail "Hack8 sprint admission test 2 -- Dillon approved -- 2026-12-18". Measurement battery:
the bars in the brief are CANDIDATES (not locked) and are printed as such. Sim only, CPU MuJoCo + BAM, single duck,
flat floor, frozen policies (Hack8 sprint v06 + VelStand 4250), MICRODUCK_NECK_CLIP=1 for every run (applies to
whichever policy is driving). The sprint policy has no license: it stays in external/ (git-excluded).

Episodes are decorrelated as in sprint_battery.py (random start yaw, joint noise 0.03 rad, gyro bias +-0.03 rad/s,
a 1-3 s stand at zero twist with the policy that starts), on FRESH seeds (different seed formula from battery 1).
  A  steering   twist (vx, 0, wz) for 4 s from a stand, sprint at vx 0.5/1.0/1.5 and 4250 at 0.5/1.0, wz in
                {-0.6,-0.3,0,+0.3,+0.6}. Achieved wz = mean yaw rate from 1 s to 4 s. Heading error at 2 m of path
                = heading change minus wz x (time to 2 m). Lateral drift at 2 m (wz = 0 cells). Top speed = max 0.5 s
                mean of trunk speed. Falls in the 4 s.
  B  hand-off   sprint toward a target 2.5 m ahead (vx 1.0 / 1.5, heading steered to the target, |wz| <= 0.6); at
                0.5 / 0.3 / 0.15 m from it the supervisor swaps to 4250 at zero twist and watches 4 s. Falls, overshoot
                past the target along the run line, settle time to |v| < 0.05 m/s, final distance, peak |action acc|
                in the 0.5 s after the swap (vs the sprint's own median before it).
     reverse    4250 standing -> swap to sprint at (vx, 0, 0) from standstill: time to 0.5 m/s (0.25 s mean),
                falls in 4 s, heading change by then.
  C  get-up     sprint at vx 1.0 / 1.5; 1.5 s in, push sideways at 2 m/s (again after 1.5 s, up to 3) until it falls
                (tilt > 35 deg or trunk < 0.06 m). Route "sprint": the sprint keeps driving at zero twist. Route
                "4250": swap to VelStand at zero twist on the fall. Recovered = upright (tilt < 25, trunk > 0.09 m)
                held 1 s within 10 s; time to standing; falls again within 3 s after standing.

usage (repo root): env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python logs/evals/hack8_sprint_2026-12-18/admission2.py [--n 10]
                   ... --video OUT.mp4 [--vx 1.0 --swap 0.3]    (render one hand-off episode offscreen, MUJOCO_GL=egl)
                   ... --viewer [--vx 1.0 --swap 0.3]           (watch it live; no PRIME prefix)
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
SPRINT = os.path.join(REPO, "external/hack8_sprint_v06/policy.onnx")
VELSTAND = os.path.join(REPO, "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx")
WZS = (-0.6, -0.3, 0.0, 0.3, 0.6)
FALL_TILT, FALL_Z, UP_TILT, UP_Z, UP_HOLD = 35.0, 0.06, 25.0, 0.09, 1.0
TARGET_M, SWAP_DS = 2.5, (0.5, 0.3, 0.15)
# B's heading steer toward the target is capped here: the sprint falls on any |wz| >= 0.1 (measured: A grid, and a
# 0.02-0.2 probe -- |wz| <= 0.05 holds, 0.1 falls in 1.4-3.3 s, 0.2 in 0.6-0.7 s). First B run used 0.6 (all fell).
STEER_MAX = float(os.environ.get("SPRINT_STEER_MAX", "0.05"))
_C = {}


def _sim():
    if "sim" not in _C:
        import onnxruntime as ort
        with contextlib.redirect_stdout(io.StringIO()):
            import goto_point as gp
            sim = gp.DuckSim(VELSTAND)
        _C.update(sim=sim, vel=sim.policy.ort_session, spr=ort.InferenceSession(SPRINT),
                  raw=sim.policy.get_base_ang_vel, infer=sim.policy.infer)
    return _C["sim"]


def _episode(seed, start):
    """Reset with decorrelated noise; stand 1-3 s with `start` ('spr' or 'vel'). Returns (sim, acts list, ok)."""
    import mujoco
    sim = _sim()
    acts = []

    def infer():
        a = _C["infer"]()
        acts.append(np.array(a, dtype=np.float64).copy())
        return a
    sim.policy.infer = infer
    rng = np.random.default_rng(seed)
    bias = rng.uniform(-0.03, 0.03, 3).astype(np.float32)
    sim.policy.get_base_ang_vel = lambda: _C["raw"]() + bias
    sim.reset(0.0, 0.0, rng.uniform(-math.pi, math.pi))
    sim.t = 0.0
    sim.policy.ort_session = _C[start]
    for q in sim.policy.joint_qpos_indices:
        sim.data.qpos[q] += rng.normal(0, 0.03)
    mujoco.mj_forward(sim.model, sim.data)
    sim.set_twist((0.0, 0.0, 0.0))
    stand = rng.uniform(1.0, 3.0)
    while sim.t < stand:
        sim.step()
        if _fallen(sim):
            return sim, acts, rng, False
    return sim, acts, rng, True


def _fallen(sim):
    _, tilt, z = sim.pose()
    return tilt > FALL_TILT or z < FALL_Z


def _up(sim):
    _, tilt, z = sim.pose()
    return tilt < UP_TILT and z > UP_Z


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _fwd_speed(sim):
    return float(np.linalg.norm(sim.data.qvel[sim.va:sim.va + 2]))


# ---------------------------------------------------------------------------------------------------------- A
def steer(job):
    pol, vx, wz, ep = job
    sim, acts, rng, ok = _episode(300_007 * ep + 11, pol)
    if not ok:
        return {"pol": pol, "vx": vx, "wz": wz, "ep": ep, "fell": True, "stand_fall": True}
    (x0, y0, yaw0), _, _ = sim.pose()
    u = np.array([math.cos(yaw0), math.sin(yaw0)])
    n = np.array([-u[1], u[0]])
    sim.set_twist((vx, 0.0, wz))
    t0, path, last, w, sp, top, at2 = sim.t, 0.0, np.array([x0, y0]), [], [], 0.0, None
    fell = False
    while sim.t - t0 < 4.0:
        sim.step()
        if _fallen(sim):
            fell = True
            break
        (x, y, yaw), _, _ = sim.pose()
        p = np.array([x, y])
        path += float(np.linalg.norm(p - last))
        last = p
        sp.append(_fwd_speed(sim))
        if len(sp) >= 25:
            top = max(top, float(np.mean(sp[-25:])))
        if sim.t - t0 >= 1.0:
            w.append(float(sim.data.qvel[sim.va + 5]))
        if at2 is None and path >= 2.0:
            tt = sim.t - t0
            at2 = {"t": round(tt, 2), "head_err_deg": round(math.degrees(_wrap((yaw - yaw0) - wz * tt)), 1),
                   "lateral_m": round(float((p - [x0, y0]) @ n), 3)}
    return {"pol": pol, "vx": vx, "wz": wz, "ep": ep, "fell": fell, "wz_ach": float(np.mean(w)) if w and not fell else None,
            "top_v": round(top, 3), "at2": at2}


# ---------------------------------------------------------------------------------------------------------- B
def handoff(job, trace=None):
    vx, dswap, ep = job
    sim, acts, rng, ok = _episode(400_009 * ep + 23, "spr")
    if not ok:
        return {"vx": vx, "d": dswap, "ep": ep, "stand_fall": True, "fell": True}
    (x0, y0, yaw0), _, _ = sim.pose()
    u = np.array([math.cos(yaw0), math.sin(yaw0)])
    T = np.array([x0, y0]) + u * TARGET_M
    t0, swapped, t_sw, n_sw, fell, settle = sim.t, False, None, None, False, None
    vbuf = []
    while sim.t - t0 < 12.0:
        (x, y, yaw), _, _ = sim.pose()
        d = float(np.linalg.norm(T - [x, y]))
        if not swapped:
            eh = _wrap(math.atan2(T[1] - y, T[0] - x) - yaw)
            sim.set_twist((vx, 0.0, float(np.clip(1.5 * eh, -STEER_MAX, STEER_MAX))))
            if d <= dswap or float((np.array([x, y]) - T) @ u) > 0:
                sim.policy.ort_session = _C["vel"]
                sim.set_twist((0.0, 0.0, 0.0))
                swapped, t_sw, n_sw = True, sim.t, len(acts)
                v_sw, d_sw = _fwd_speed(sim), d
        sim.step()
        if trace is not None:
            trace(sim, swapped)
        if _fallen(sim):
            fell = True
            break
        if swapped:
            vbuf.append(_fwd_speed(sim))
            if settle is None and len(vbuf) >= 5 and max(vbuf[-5:]) < 0.05:
                settle = sim.t - t_sw
            if sim.t - t_sw >= 4.0:
                break
    if not swapped:
        return {"vx": vx, "d": dswap, "ep": ep, "fell": fell, "never_swapped": True}
    (x, y, _), _, _ = sim.pose()
    A = np.array(acts)
    acc = np.abs(np.diff(A, n=2, axis=0)).max(axis=1)          # per tick, worst joint
    pre = acc[max(0, n_sw - 100):n_sw - 2]
    post = acc[n_sw - 2:n_sw + 25]
    return {"vx": vx, "d": dswap, "ep": ep, "fell": fell, "v_at_swap": round(v_sw, 3), "d_at_swap": round(d_sw, 3),
            "overshoot_m": round(max(0.0, float((np.array([x, y]) - T) @ u)), 3),
            "final_d_m": round(float(np.linalg.norm(T - [x, y])), 3), "settle_s": None if settle is None else round(settle, 2),
            "post_acc_peak": round(float(post.max()), 3) if len(post) else None,
            "pre_acc_median": round(float(np.median(pre)), 3) if len(pre) else None}


def handoff_brake(job, trace=None):
    """EXTRA (not in the brief): the sprint itself is commanded (0, 0, 0) at d_brake from the target (its idle twist),
    and the swap to 4250 (zero twist) happens once trunk speed < 0.15 m/s held 0.2 s, or 3 s after braking."""
    vx, dbrake, ep = job
    sim, acts, rng, ok = _episode(400_009 * ep + 23, "spr")          # same seeds as B
    if not ok:
        return {"vx": vx, "d": dbrake, "ep": ep, "stand_fall": True, "fell": True}
    (x0, y0, yaw0), _, _ = sim.pose()
    u = np.array([math.cos(yaw0), math.sin(yaw0)])
    T = np.array([x0, y0]) + u * TARGET_M
    t0, t_br, t_sw, fell, slow, where = sim.t, None, None, False, 0, None
    while sim.t - t0 < 14.0:
        (x, y, yaw), _, _ = sim.pose()
        d = float(np.linalg.norm(T - [x, y]))
        v = _fwd_speed(sim)
        if t_br is None:
            eh = _wrap(math.atan2(T[1] - y, T[0] - x) - yaw)
            sim.set_twist((vx, 0.0, float(np.clip(1.5 * eh, -STEER_MAX, STEER_MAX))))
            if d <= dbrake or float((np.array([x, y]) - T) @ u) > 0:
                t_br, v_br = sim.t, v
                sim.set_twist((0.0, 0.0, 0.0))
        elif t_sw is None:
            slow = slow + 1 if v < 0.15 else 0
            if slow >= 10 or sim.t - t_br >= 3.0:
                sim.policy.ort_session = _C["vel"]
                sim.set_twist((0.0, 0.0, 0.0))
                t_sw, v_sw = sim.t, v
        sim.step()
        if trace is not None:
            trace(sim, t_sw is not None)
        if _fallen(sim):
            fell = True
            where = "before_swap" if t_sw is None else "after_swap"
            break
        if t_sw is not None and sim.t - t_sw >= 3.0:
            break
    (x, y, _), _, _ = sim.pose()
    return {"vx": vx, "d": dbrake, "ep": ep, "fell": fell, "fell_where": where,
            "v_at_brake": round(v_br, 3) if t_br else None,
            "brake_to_swap_s": None if t_sw is None else round(t_sw - t_br, 2),
            "v_at_swap": None if t_sw is None else round(v_sw, 3),
            "overshoot_m": round(max(0.0, float((np.array([x, y]) - T) @ u)), 3),
            "final_d_m": round(float(np.linalg.norm(T - [x, y])), 3)}


def reverse(job):
    vx, ep = job
    sim, acts, rng, ok = _episode(500_011 * ep + 29, "vel")
    if not ok:
        return {"vx": vx, "ep": ep, "stand_fall": True, "fell": True}
    (_, _, yaw0), _, _ = sim.pose()
    sim.policy.ort_session = _C["spr"]
    sim.set_twist((vx, 0.0, 0.0))
    t0, sp, t05, h05, fell = sim.t, [], None, None, False
    while sim.t - t0 < 4.0:
        sim.step()
        if _fallen(sim):
            fell = True
            break
        sp.append(_fwd_speed(sim))
        if t05 is None and len(sp) >= 12 and np.mean(sp[-12:]) >= 0.5:
            t05 = sim.t - t0
            h05 = math.degrees(_wrap(sim.pose()[0][2] - yaw0))
    return {"vx": vx, "ep": ep, "fell": fell, "t_to_0.5": None if t05 is None else round(t05, 2),
            "heading_at_0.5_deg": None if h05 is None else round(h05, 1)}


# ---------------------------------------------------------------------------------------------------------- C
def getup(job):
    vx, route, ep = job
    sim, acts, rng, ok = _episode(600_013 * ep + 31, "spr")
    if not ok:
        return {"vx": vx, "route": route, "ep": ep, "stand_fall": True}
    sim.set_twist((vx, 0.0, 0.0))
    t0, pushes, t_push, t_fall = sim.t, 0, None, None
    while sim.t - t0 < 8.0 and t_fall is None:
        if sim.t - t0 >= 1.5 and pushes < 3 and (t_push is None or sim.t - t_push >= 1.5):
            yaw = sim.pose()[0][2]
            a = yaw + math.pi / 2 * (1 if pushes % 2 == 0 else -1)
            sim.data.qvel[sim.va], sim.data.qvel[sim.va + 1] = 2.0 * math.cos(a), 2.0 * math.sin(a)
            pushes, t_push = pushes + 1, sim.t
        sim.step()
        if _fallen(sim):
            t_fall = sim.t
    if t_fall is None:
        return {"vx": vx, "route": route, "ep": ep, "fell": False, "pushes": pushes}
    if route == "4250":
        sim.policy.ort_session = _C["vel"]
    sim.set_twist((0.0, 0.0, 0.0))
    up_since, t_up, again = None, None, False
    while sim.t - t_fall < 13.0:
        sim.step()
        if t_up is None:
            up_since = (up_since if up_since is not None else sim.t) if _up(sim) else None
            if up_since is not None and sim.t - up_since >= UP_HOLD:
                t_up = sim.t
            if sim.t - t_fall >= 10.0 and t_up is None:
                break
        else:
            if _fallen(sim):
                again = True
                break
            if sim.t - t_up >= 3.0:
                break
    return {"vx": vx, "route": route, "ep": ep, "fell": True, "pushes": pushes, "recovered": t_up is not None,
            "t_to_standing_s": None if t_up is None else round(t_up - t_fall, 2), "fell_again_3s": again}


# ---------------------------------------------------------------------------------------------------------- report
def _med(v):
    return f"{np.median(v):.2f}" if len(v) else "-"


def _rng(v):
    return f"[{min(v):.2f}, {max(v):.2f}]" if len(v) else ""


def report(A, B, R, C, n):
    L = [f"Hack8 sprint v06 admission test 2 (CPU MuJoCo + BAM, MICRODUCK_NECK_CLIP=1, {n} episodes per cell, fresh seeds)",
         "Bars below are the brief's CANDIDATES (not locked by Dillon); shown for reference, not pass/fail.", "",
         "A. Steering: twist (vx, 0, wz) for 4 s. achieved wz = mean yaw rate 1-4 s (median [min,max]); ratio = median/command;",
         "   heading error at 2 m of path = heading change - wz x t; lateral at 2 m (wz = 0 only); candidate: within +-30 % at vx <= 1.0, falls <= 1/10",
         f"   {'policy':7s} {'vx':>4s} {'wz':>5s} {'falls':>6s} {'achieved wz':>24s} {'ratio':>6s} {'head err@2m':>12s} {'lat@2m':>7s} {'top v':>6s}"]
    for pol, vxs in (("spr", (0.5, 1.0, 1.5)), ("vel", (0.5, 1.0))):
        for vx in vxs:
            for wz in WZS:
                rr = [r for r in A if r["pol"] == pol and r["vx"] == vx and r["wz"] == wz]
                w = [r["wz_ach"] for r in rr if r.get("wz_ach") is not None]
                he = [r["at2"]["head_err_deg"] for r in rr if r.get("at2")]
                la = [r["at2"]["lateral_m"] for r in rr if r.get("at2")]
                ratio = f"{np.median(w) / wz:.2f}" if w and wz else "  -"
                L.append(f"   {'sprint' if pol == 'spr' else '4250':7s} {vx:>4.1f} {wz:>+5.1f} {sum(r['fell'] for r in rr):>3d}/{len(rr):<2d} "
                         f"{_med(w):>7s} {_rng(w):>16s} {ratio:>6s} {_med(he):>12s} {(_med(la) if wz == 0 else ''):>7s} "
                         f"{_med([r['top_v'] for r in rr if 'top_v' in r]):>6s}")
    L += ["", f"B. Hand-off sprint -> 4250 (target {TARGET_M} m ahead, steer |wz| <= {STEER_MAX}, swap at distance d (or on passing it), 4250 at zero twist 4 s); "
          "candidate: falls 0/10 at the chosen d, overshoot <= 0.15 m median",
          f"   {'vx':>4s} {'d':>5s} {'falls':>6s} {'speed at swap':>13s} {'overshoot med [max]':>20s} {'final dist':>10s} {'settle s':>9s} {'acc peak after / sprint med':>27s}"]
    for vx in (1.0, 1.5):
        for d in SWAP_DS:
            rr = [r for r in B if r["vx"] == vx and r["d"] == d]
            ok = [r for r in rr if "overshoot_m" in r]
            L.append(f"   {vx:>4.1f} {d:>5.2f} {sum(r['fell'] for r in rr):>3d}/{len(rr):<2d} {_med([r['v_at_swap'] for r in ok]):>13s} "
                     f"{_med([r['overshoot_m'] for r in ok]):>10s} [{max([r['overshoot_m'] for r in ok], default=float('nan')):.2f}]      "
                     f"{_med([r['final_d_m'] for r in ok]):>10s} {_med([r['settle_s'] for r in ok if r['settle_s'] is not None]):>9s} "
                     f"{_med([r['post_acc_peak'] for r in ok if r['post_acc_peak'] is not None]):>13s} / "
                     f"{_med([r['pre_acc_median'] for r in ok if r['pre_acc_median'] is not None]):<10s}")
    L += ["", "   reverse 4250 (standing) -> sprint at (vx, 0, 0): time to 0.5 m/s, falls in 4 s, heading change by then",
          f"   {'vx':>4s} {'falls':>6s} {'reached 0.5':>11s} {'t to 0.5 m/s':>22s} {'heading by then':>16s}"]
    for vx in (1.0, 1.5):
        rr = [r for r in R if r["vx"] == vx]
        t = [r["t_to_0.5"] for r in rr if r.get("t_to_0.5") is not None]
        h = [abs(r["heading_at_0.5_deg"]) for r in rr if r.get("heading_at_0.5_deg") is not None]
        L.append(f"   {vx:>4.1f} {sum(r['fell'] for r in rr):>3d}/{len(rr):<2d} {len(t):>5d}/{len(rr):<5d} {_med(t):>8s} {_rng(t):>13s} {_med(h):>12s} deg")
    L += ["", "C. Get-up after an induced fall while sprinting (push 2 m/s sideways, up to 3); candidate: a named route >= 8/10",
          f"   {'vx':>4s} {'route':>6s} {'fell':>6s} {'recovered':>10s} {'t to standing med [range]':>28s} {'fell again <3 s':>16s}"]
    for vx in (1.0, 1.5):
        for route in ("sprint", "4250"):
            rr = [r for r in C if r["vx"] == vx and r["route"] == route]
            f = [r for r in rr if r.get("fell")]
            rec = [r for r in f if r.get("recovered")]
            t = [r["t_to_standing_s"] for r in rec]
            L.append(f"   {vx:>4.1f} {route:>6s} {len(f):>3d}/{len(rr):<2d} {len(rec):>5d}/{len(f):<4d} {_med(t):>8s} {_rng(t):>18s} "
                     f"{sum(r['fell_again_3s'] for r in rec):>8d}/{len(rec)}")
    return L


# ---------------------------------------------------------------------------------------------------------- video / viewer
def watch(a):
    sim = _sim()
    frames = []
    if a.video:
        import mujoco
        sim.model.vis.global_.offwidth, sim.model.vis.global_.offheight = 1280, 720
        r = mujoco.Renderer(sim.model, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 1.8, -22, 120

        def trace(s, swapped):
            if int(round(s.t / 0.02)) % 2:
                return
            cam.lookat[:] = [*s.pose()[0][:2], 0.08]
            r.update_scene(s.data, cam)
            frames.append(r.render().copy())
        res = (handoff_brake if a.brake else handoff)((a.vx, a.swap, a.seed_ep), trace=trace)
        import subprocess
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                              "-r", "25", "-i", "-", "-pix_fmt", "yuv420p", a.video], stdin=subprocess.PIPE)
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        p.wait()
        print(json.dumps(res), "->", a.video, len(frames), "frames")
        return
    import time
    import mujoco
    import mujoco.viewer
    with mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 1.8, -22, 120
        st = {"last": time.time()}

        def trace(s, swapped):
            if not v.is_running():
                raise SystemExit
            v.cam.lookat[:] = [*s.pose()[0][:2], 0.08]
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"t {s.t:5.1f}s  {'VelStand 4250 (stop)' if swapped else 'Hack8 sprint'}  vx {a.vx}  {'brake' if a.brake else 'swap'} at {a.swap} m", ""))
            v.sync()
            dt = 0.02 - (time.time() - st["last"])
            if dt > 0:
                time.sleep(dt)
            st["last"] = time.time()
        print(json.dumps((handoff_brake if a.brake else handoff)((a.vx, a.swap, a.seed_ep), trace=trace)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--video", default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--vx", type=float, default=1.0)
    ap.add_argument("--swap", type=float, default=0.3)
    ap.add_argument("--seed-ep", type=int, default=0)
    ap.add_argument("--brake", action="store_true", help="EXTRA: brake-then-swap hand-off variant only")
    ap.add_argument("--parts", default="ABRC", help="subset of A B R C to run (others are kept from admission2.json)")
    a = ap.parse_args()
    if os.environ.get("MICRODUCK_NECK_CLIP") != "1":
        sys.exit("run with MICRODUCK_NECK_CLIP=1 (the brief's setting)")
    if a.video or a.viewer:
        watch(a)
        sys.exit(0)
    if a.brake:
        jK = [(vx, d, ep) for vx in (1.0, 1.5) for d in (1.2, 0.8, 0.5) for ep in range(a.n)]
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            K = list(ex.map(handoff_brake, jK, chunksize=2))
        L = [f"EXTRA (not in the brief) brake-then-swap: sprint commanded (0,0,0) at d_brake from a target {TARGET_M} m ahead "
             f"(steer |wz| <= {STEER_MAX}); swap to 4250 (zero twist) at speed < 0.15 m/s held 0.2 s or 3 s after braking; watch 3 s",
             f"   {'vx':>4s} {'d_brake':>7s} {'falls (before/after swap)':>26s} {'v at brake':>10s} {'brake->swap s':>13s} {'v at swap':>9s} "
             f"{'overshoot med [max]':>20s} {'final dist':>10s}"]
        for vx in (1.0, 1.5):
            for d in (1.2, 0.8, 0.5):
                rr = [r for r in K if r["vx"] == vx and r["d"] == d]
                ok = [r for r in rr if not r.get("stand_fall")]
                L.append(f"   {vx:>4.1f} {d:>7.2f} {sum(r['fell'] for r in rr):>8d}/{len(rr):<3d} "
                         f"({sum(r.get('fell_where') == 'before_swap' for r in rr)}/{sum(r.get('fell_where') == 'after_swap' for r in rr)})       "
                         f"{_med([r['v_at_brake'] for r in ok if r['v_at_brake'] is not None]):>10s} "
                         f"{_med([r['brake_to_swap_s'] for r in ok if r['brake_to_swap_s'] is not None]):>13s} "
                         f"{_med([r['v_at_swap'] for r in ok if r['v_at_swap'] is not None]):>9s} "
                         f"{_med([r['overshoot_m'] for r in ok]):>10s} [{max([r['overshoot_m'] for r in ok], default=float('nan')):.2f}]      "
                         f"{_med([r['final_d_m'] for r in ok]):>10s}")
        print("\n".join(L))
        open(os.path.join(HERE, "ADMISSION2_EXTRA_brake.txt"), "w").write("\n".join(L) + "\n")
        json.dump(K, open(os.path.join(HERE, "admission2_extra_brake.json"), "w"), indent=1)
        sys.exit(0)
    if a.video or a.viewer:
        watch(a)
        sys.exit(0)
    n = a.n
    jA = [(p, vx, wz, ep) for p, vxs in (("spr", (0.5, 1.0, 1.5)), ("vel", (0.5, 1.0))) for vx in vxs for wz in WZS for ep in range(n)]
    jB = [(vx, d, ep) for vx in (1.0, 1.5) for d in SWAP_DS for ep in range(n)]
    jR = [(vx, ep) for vx in (1.0, 1.5) for ep in range(n)]
    jC = [(vx, route, ep) for vx in (1.0, 1.5) for route in ("sprint", "4250") for ep in range(n)]
    prev = json.load(open(os.path.join(HERE, "admission2.json"))) if a.parts != "ABRC" else {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        A = list(ex.map(steer, jA, chunksize=4)) if "A" in a.parts else prev["A"]
        B = list(ex.map(handoff, jB, chunksize=2)) if "B" in a.parts else prev["B"]
        R = list(ex.map(reverse, jR, chunksize=2)) if "R" in a.parts else prev["reverse"]
        C = list(ex.map(getup, jC, chunksize=2)) if "C" in a.parts else prev["C"]
    L = report(A, B, R, C, n)
    print("\n".join(L))
    if a.parts == "B" and STEER_MAX != 0.05:
        open(os.path.join(HERE, f"ADMISSION2_B_steer{STEER_MAX}.txt"), "w").write("\n".join(L) + "\n")
        json.dump(B, open(os.path.join(HERE, f"admission2_B_steer{STEER_MAX}.json"), "w"), indent=1)
        sys.exit(0)
    open(os.path.join(HERE, "ADMISSION2.txt"), "w").write("\n".join(L) + "\n")
    json.dump({"A": A, "B": B, "reverse": R, "C": C}, open(os.path.join(HERE, "admission2.json"), "w"), indent=1)
