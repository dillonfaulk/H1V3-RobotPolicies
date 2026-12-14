"""Rung 8 Stage 1 a-b smoke (2026-12-12, UNSCORED): single-kick accuracy and a one-way pass to a stationary receiver,
two exact clones in one world (duo_world.py), frozen stack, GT, ball drag 0.03 m/s^2 (play.py's), BallKick v3
right (--calib v3) + PrecisionStep v2 + VelStand 4250 -- as the soccer stack runs them.

Brief: A2A microduck-rung8-multi-duck-brief-2026-12-11.md. Purpose: measure kick roll, arrival error and arrival
speed so Dillon can set the receive-zone and arrival-speed bars. Nothing here is scored against a bar.

Episode (randomized per the brief's defaults; first kicker alternates d0/d1 by episode):
  separation D (1.0 / 1.5 m) +-0.2 m center-to-center, lateral offset +-0.3 m, both headings +-20 deg off facing
  each other, the pair placed at a random field direction; the ball 0.3 m (+-3 cm) in front of the kicker.
  Provisional target T = 0.2 m in front of the receiver's trunk on the receiver->kicker line (NOT its body
  centre). The kicker runs a normal kick mission (navigate, PrecisionStep, kick) aimed at T.
  row a: receiver parked standing in a far corner (static target: kick accuracy only)
  row b: receiver standing still at its spot (stationary receiver)
Measured from the kick strike (target fixed at strike): the ball's crossing of the line through T perpendicular to
the kick line (lateral error, speed, time), closest approach to T (distance, speed), roll at 4 s, rest distance,
ball-on-receiver contact (time, ball speed), falls per body, duck-duck contacts.

Run: env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_pass_smoke.py [--episodes 20] [--out DIR]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KICK_R = os.path.join(REPO, "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx")
KICK_L = os.path.join(REPO, "logs/rsl_rl/ball_kick_v2_left/2026-11-13_19-50-52_v2_left_chunk1/2026-11-13_19-50-52_v2_left_chunk1_model_500.onnx")
FOOT = os.environ.get("RUNG8_SMOKE_FOOT", "right")   # left = BallKick v2 left model_500 (--calib v3 carries its v2 calibration)
PRECISION = os.path.join(REPO, "logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx")
BALL_DECEL = 0.03
TARGET_AHEAD = 0.20          # provisional receive-zone centre: 0.2 m in front of the receiver's trunk
BALL_AHEAD, BALL_NOISE = 0.30, 0.03
SEP_NOISE, LAT_NOISE, HEAD_NOISE = 0.2, 0.3, math.radians(20)
FIELD_HALF = 1.5             # keep the pair inside the 4 m field
PARK = (1.75, 1.75)          # row a: receiver parked here
MISSION_CAP_S, AFTER_KICK_S = 35.0, 10.0
ZONE_RADII_MM = (50, 75, 100, 150)
_W = {}


def _world():
    if "w" not in _W:
        import onnxruntime as ort
        import duo_world as dw
        import kick_mission as km
        import play as pl
        with contextlib.redirect_stdout(io.StringIO()):
            w = dw.DuoWorld(2)
        km.apply_calibration("v3")
        _W.update(w=w, km=km, kick=ort.InferenceSession(KICK_R if FOOT == "right" else KICK_L), prec=ort.InferenceSession(PRECISION),
                  drag=pl.BallDrag(w, BALL_DECEL))
    return _W["w"], _W["km"], _W["kick"], _W["prec"], _W["drag"]


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def run(job):
    row, D, ep = job
    import mujoco
    from goto_point import RunLog
    w, km, kick, prec, drag = _world()
    rng = np.random.default_rng(1_000 * ep + int(D * 100) + (0 if row == "a" else 500))
    ki = ep % 2                                    # first kicker alternates by episode
    K, R = w.bodies[ki], w.bodies[1 - ki]
    sep = D + rng.uniform(-SEP_NOISE, SEP_NOISE)
    lat = rng.uniform(-LAT_NOISE, LAT_NOISE)
    psi = rng.uniform(-math.pi, math.pi)          # pair direction on the field
    u = np.array([math.cos(psi), math.sin(psi)])
    n = np.array([-u[1], u[0]])
    mid = rng.uniform(-0.3, 0.3, 2)
    k_xy = mid - u * sep / 2
    r_xy = mid + u * sep / 2 + n * lat
    k_xy = np.clip(k_xy, -FIELD_HALF, FIELD_HALF)
    r_xy = np.clip(r_xy, -FIELD_HALF, FIELD_HALF)
    true_sep = float(np.linalg.norm(r_xy - k_xy))
    to_r = (r_xy - k_xy) / max(true_sep, 1e-9)
    k_yaw = math.atan2(to_r[1], to_r[0]) + rng.uniform(-HEAD_NOISE, HEAD_NOISE)
    r_yaw = math.atan2(-to_r[1], -to_r[0]) + rng.uniform(-HEAD_NOISE, HEAD_NOISE)
    T = r_xy - to_r * TARGET_AHEAD                 # receive-zone centre (provisional)
    ball0 = k_xy + to_r * BALL_AHEAD + rng.uniform(-BALL_NOISE, BALL_NOISE, 2)
    for b in w.bodies:                             # per-episode policy state: walking session, no head command
        b.policy.ort_session = b.policy.walking_session
        b.policy.head_offset[:] = 0.0
    K.reset(*k_xy, k_yaw)
    if row == "a":
        R.reset(*PARK, math.radians(225))
    else:
        R.reset(*r_xy, r_yaw)
    w.place_ball(*ball0)
    w.reset_clock()
    km.set_feet(K, FOOT)
    kh = math.atan2(*(T - ball0)[::-1])
    log = RunLog(echo=False)
    m = km.Mission(K, kick, kh, log, foot=FOOT, precision_session=prec)
    r_geoms = R.geoms
    falls = {0: None, 1: None}
    dd_contacts, ball_r_contact = 0, None
    strike_t, strike_ball, track = None, None, []
    while w.t < MISSION_CAP_S:
        if m.state not in ("DONE",):
            K.set_twist(m.tick())
        else:
            K.set_twist((0.0, 0.0, 0.0))
        R.set_twist((0.0, 0.0, 0.0))
        drag.apply()
        w.step()
        bxy, bv = w.ball()
        if strike_t is None and m.state in ("KICK", "SETTLE", "DONE") and np.linalg.norm(bv) > 0.05:
            strike_t, strike_ball = w.t, bxy.copy()
        if strike_t is not None:
            track.append((w.t - strike_t, float(bxy[0]), float(bxy[1]), float(bv[0]), float(bv[1])))
        for b in w.bodies:
            _, tilt, z = b.pose()
            if falls[b.index] is None and (tilt > 45 or z < 0.06):
                falls[b.index] = round(w.t, 2)
        for c in range(w.data.ncon):
            con = w.data.contact[c]
            g = {int(con.geom1), int(con.geom2)}
            if g & K.geoms and g & R.geoms:
                dd_contacts += 1
            if ball_r_contact is None and strike_t is not None and w.ball_geom in g and g & r_geoms:
                ball_r_contact = (round(w.t - strike_t, 2), round(float(np.linalg.norm(bv)), 3))
        if strike_t is not None and (w.t - strike_t > AFTER_KICK_S or
                                     (w.t - strike_t > 1.0 and np.linalg.norm(bv) < 0.005)):
            break
    res = {"row": row, "D": D, "ep": ep, "kicker": f"d{ki}", "true_sep": round(true_sep, 3), "lat": round(lat, 3),
           "mission_state": m.state, "falls": {f"d{k}": v for k, v in falls.items()}, "duck_duck_contact_ticks": dd_contacts,
           "kick_dir_err_deg": m.result.get("kick_dir_err_deg"), "peak_ball_fwd": m.result.get("peak_ball_fwd"),
           "approach_mode": m.result.get("approach_mode"), "kicked": strike_t is not None,
           "t_strike": None if strike_t is None else round(strike_t, 2)}
    if strike_t is not None and track:
        tr = np.array(track)
        dvec = T - strike_ball
        L = float(np.linalg.norm(dvec))
        e = dvec / L
        nn = np.array([-e[1], e[0]])
        rel = tr[:, 1:3] - strike_ball
        along, side = rel @ e, rel @ nn
        speed = np.linalg.norm(tr[:, 3:5], axis=1)
        dist_T = np.linalg.norm(tr[:, 1:3] - T, axis=1)
        cross = np.flatnonzero(along >= L)
        i4 = int(np.searchsorted(tr[:, 0], 4.0))
        res.update(target_dist=round(L, 3),
                   crossed=bool(cross.size),
                   cross_t=round(float(tr[cross[0], 0]), 2) if cross.size else None,
                   cross_lat_mm=round(float(side[cross[0]]) * 1000, 1) if cross.size else None,
                   cross_speed=round(float(speed[cross[0]]), 3) if cross.size else None,
                   closest_mm=round(float(dist_T.min()) * 1000, 1),
                   closest_speed=round(float(speed[int(dist_T.argmin())]), 3),
                   shortfall_mm=None if cross.size else round(float(L - along.max()) * 1000, 1),
                   roll_4s=round(float(np.linalg.norm(rel[min(i4, len(rel) - 1)])), 3),
                   rest_dist=round(float(np.linalg.norm(rel[-1])), 3), rest_speed=round(float(speed[-1]), 3),
                   rest_to_target_mm=round(float(dist_T[-1]) * 1000, 1),
                   ball_receiver_contact=ball_r_contact)
        for r_mm in ZONE_RADII_MM:                  # first entry into a disc of radius r around T: time, speed
            ins = np.flatnonzero(dist_T <= r_mm / 1000)
            res[f"enter_{r_mm}"] = None if not ins.size else [round(float(tr[ins[0], 0]), 2), round(float(speed[ins[0]]), 3)]
    return res


def summarize(rows):
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    p90 = lambda v: float(np.percentile(v, 90)) if len(v) else float("nan")
    L = []
    for row in ("a", "b"):
        for D in (1.0, 1.5):
            x = [r for r in rows if r["row"] == row and r["D"] == D]
            if not x:
                continue
            k = [r for r in x if r["kicked"]]
            c = [r for r in k if r.get("crossed")]
            lat = [abs(r["cross_lat_mm"]) for r in c]
            spd = [r["cross_speed"] for r in c]
            L.append(f"row {row} ({'receiver parked far: static target' if row == 'a' else 'stationary receiver'}), "
                     f"D {D} m (true sep median {med([r['true_sep'] for r in x]):.2f}, target {med([r['target_dist'] for r in k]):.2f} m "
                     f"from the ball), n={len(x)}")
            L.append(f"  kicked {len(k)}/{len(x)}; mission states {dict((s, sum(r['mission_state'] == s for r in x)) for s in set(r['mission_state'] for r in x))}")
            L.append(f"  reached the target line {len(c)}/{len(k)}; stopped short {len(k) - len(c)} "
                     f"(shortfall median {med([r['shortfall_mm'] for r in k if r.get('shortfall_mm') is not None]):.0f} mm)")
            L.append(f"  at the target line: |lateral error| median {med(lat):.0f} mm, p90 {p90(lat):.0f} mm, max {max(lat, default=float('nan')):.0f} mm; "
                     f"speed median {med(spd):.3f}, p90 {p90(spd):.3f}, max {max(spd, default=float('nan')):.3f} m/s; "
                     f"time after strike median {med([r['cross_t'] for r in c]):.1f} s")
            L.append(f"  closest approach to target: median {med([r['closest_mm'] for r in k]):.0f} mm (speed there median "
                     f"{med([r['closest_speed'] for r in k]):.3f} m/s); kick direction error median "
                     f"{med([abs(r['kick_dir_err_deg']) for r in k if r['kick_dir_err_deg'] is not None]):.1f} deg; peak ball speed median "
                     f"{med([r['peak_ball_fwd'] for r in k if r['peak_ball_fwd']]):.3f} m/s")
            L.append(f"  roll at 4 s median {med([r['roll_4s'] for r in k]):.2f} m; rest distance median {med([r['rest_dist'] for r in k]):.2f} m")
            for r_mm in ZONE_RADII_MM:
                ent = [r[f"enter_{r_mm}"] for r in k if r.get(f"enter_{r_mm}")]
                sp = [e[1] for e in ent]
                L.append(f"  zone r={r_mm} mm around the target: entered {len(ent)}/{len(k)}; entry speed median {med(sp):.3f}, "
                         f"max {max(sp, default=float('nan')):.3f} m/s; <=0.15 {sum(v <= 0.15 for v in sp)}, <=0.20 {sum(v <= 0.20 for v in sp)}, "
                         f"<=0.25 {sum(v <= 0.25 for v in sp)}")
            L.append(f"  ball at rest: distance to target median {med([r['rest_to_target_mm'] for r in k]):.0f} mm, "
                     f"p90 {p90([r['rest_to_target_mm'] for r in k]):.0f} mm")
            br = [r["ball_receiver_contact"] for r in k if r.get("ball_receiver_contact")]
            L.append(f"  ball touched the receiver {len(br)}/{len(k)}" + (f" (ball speed at touch median {med([b[1] for b in br]):.3f} m/s)" if br else ""))
            L.append(f"  falls: kicker {sum(r['falls'][r['kicker']] is not None for r in x)}, receiver "
                     f"{sum(r['falls']['d1' if r['kicker'] == 'd0' else 'd0'] is not None for r in x)}; duck-duck contact episodes "
                     f"{sum(r['duck_duck_contact_ticks'] > 0 for r in x)}; first kicker d0/d1 {sum(r['kicker'] == 'd0' for r in x)}/{sum(r['kicker'] == 'd1' for r in x)}")
            L.append("")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--foot", choices=("right", "left"), default="right")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    os.environ["RUNG8_SMOKE_FOOT"] = a.foot          # spawn workers re-import this module and read it
    global FOOT
    FOOT = a.foot
    a.out = a.out or os.path.join(REPO, "logs/evals/rung8_2026-12-12", "stage1_ab_smoke" + ("" if a.foot == "right" else "_left"))
    jobs = [(row, D, ep) for row in ("a", "b") for D in (1.0, 1.5) for ep in range(a.episodes)]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(run, jobs, chunksize=2, timeout=3600))
    kick_name = "BallKick v3 right" if FOOT == "right" else "BallKick v2 left model_500"
    lines = [f"Rung 8 Stage 1 a-b SMOKE (unscored), {FOOT} foot: two clones, frozen stack (VelStand 4250, PrecisionStep v2, "
             f"{kick_name}, --calib v3), GT, ball drag 0.03 m/s^2, CPU MuJoCo + BAM",
             f"  {a.episodes} episodes per row/distance; provisional target {TARGET_AHEAD} m in front of the receiver; "
             f"ball {BALL_AHEAD} m in front of the kicker; randomized sep +-{SEP_NOISE}, lateral +-{LAT_NOISE} m, "
             f"heading +-{math.degrees(HEAD_NOISE):.0f} deg; first kicker alternates", ""] + summarize(rows)
    print("\n".join(lines))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "SMOKE.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(a.out, "smoke.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
