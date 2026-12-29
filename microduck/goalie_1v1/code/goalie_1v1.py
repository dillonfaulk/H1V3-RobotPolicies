"""Rung 8 Stage 3b: 1v1, one shooter against one goalie, on the triple goal (Stage 3a geometry + a goalie).

Two clones in one CPU MuJoCo world (duo_world, scene_goal3_world.xml), frozen stack, ground truth, neck clip on.
  shooter d0  Stage 3a's GoalKick ground-truth mission (km.Mission: navigate, PrecisionStep v2, BallKick v3 right
              --calib v3), aimed at the centre of the zone FARTHEST from the goalie, decided when it starts.
  goalie  d1  script (Dillon-locked design, 2026-12-21 proposal): stand GK_DEPTH in front of the goal line, track the
              ball's lateral position clamped to the mouth by sidestepping (VelStand), face the field; when down,
              zero twist (VelStand gets up).
Episode: both ducks spawn; the shooter stands HOLD_S while the goalie takes position; then the shooter picks the zone
and its mission runs; the episode ends when the mission's referee decides the shot (ball crosses the goal line, or
10 s after the kick) or at TIMEOUT_S.

Counting (PLAN.md): positioning error = |goalie trunk lateral - its target lateral| in the goal frame, every tick
from HOLD_S until the kick while the ball is still (< BALL_STILL m/s); save = goalie touched the ball and it did not go
in; own-goal = went in after a goalie touch although the ball's pre-touch line crossed the goal line outside the mouth
(or was not heading in); unforced fall = goalie fall with no duck-duck contact in the 1.0 s before it.

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 uv run python logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py \
      --seed-base S --n N --dists 0.8,1.2 --out DIR
  ... --viewer --dist 0.8 --seed S          (watch one; no PRIME prefix)
"""
import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(REPO, "scripts"))
os.chdir(REPO)
KICK = os.environ.get("STAGE3B_KICK", "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx")
KICK_HOLD = os.environ.get("STAGE3B_KICK_HOLD")   # probe: kick-policy hold, s (None = the mission's 2.0 s, v3's design)
PRECISION = "logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx"
WORLD = "src/mjlab_microduck/robot/microduck/scene_goal3_world.xml"
TIMEOUT_S = 90.0
HOLD_S = 3.0                 # the shooter waits while the goalie takes position
BALL_LAT_MAX = 0.20          # ball offset from the goal's centre line (goal frame), uniform +-
BALL_STILL = 0.02            # m/s
# goalie script
GK_DEPTH = 0.10              # m in front of the goal line
GK_LAT_MAX = 0.205           # target clamp: a goalie facing the shot blocks +-0.095 m, so this covers to the clean edge (0.300)
GK_K, GK_K_YAW = 1.5, 1.5    # 1/s
GK_VX, GK_VY, GK_WZ = 0.10, 0.15, 0.6
GK_DEAD_LAT, GK_DEAD_DEPTH, GK_DEAD_YAW = 0.010, 0.015, math.radians(3)
FALL_TILT, FALL_Z, UP_TILT, UP_Z = 35.0, 0.06, 25.0, 0.09
# balance LEVER PROBES (measure-first only; defaults = the locked design, nothing changes unless set):
GK_VY = float(os.environ.get("STAGE3B_GK_VY", GK_VY))            # goalie sidestep command cap, m/s
GK_DELAY_S = float(os.environ.get("STAGE3B_GK_DELAY", 0.0))      # goalie sees the ball this late, s
GK_HOLD_AT_KICK = os.environ.get("STAGE3B_GK_HOLD", "0") == "1"  # goalie stops tracking once the ball moves
AIM_SIDE = float(os.environ.get("STAGE3B_AIM_SIDE", 0.0))        # side-zone aim lateral (0 = zone centre, 0.230)
_C = {}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def setup():
    if "w" not in _C:
        import onnxruntime as ort
        import duo_world as dw
        import kick_mission as km
        import triple_goal as tg
        with contextlib.redirect_stdout(io.StringIO()):
            w = dw.DuoWorld(2, world_xml=os.path.join(REPO, WORLD))
        shooter, goalie = w.bodies
        shooter.scene_path = os.path.join(REPO, km.SCENES["allcollisions_ball_goal3"])   # setup_goal's render pins
        km.setup_goal(shooter, name="goal_t")
        km.apply_calibration("v3")                   # env KICK_STANCE_SHIFT / KICK_AIM_OFFSET_DEG / KICK_LATERAL_SHIFT win
        if KICK_HOLD is not None:
            km.KICK_HOLD_S = float(KICK_HOLD)
        m = w.model
        _C.update(w=w, km=km, tg=tg, ghosts={m.geom("goal_t_ghost_left").id, m.geom("goal_t_ghost_right").id},
                  kick=ort.InferenceSession(os.path.join(REPO, KICK)), prec=ort.InferenceSession(os.path.join(REPO, PRECISION)))
    return _C


def goalie_target(goal, ball_xy):
    """(world xy, goal-frame lateral) of the goalie's spot for this ball."""
    _, lat = goal.to_frame(*ball_xy)
    lat = max(-GK_LAT_MAX, min(GK_LAT_MAX, lat))
    c, s = math.cos(goal.yaw), math.sin(goal.yaw)
    return np.array([goal.cx - c * GK_DEPTH - s * lat, goal.cy - s * GK_DEPTH + c * lat]), lat


def goalie_twist(body, goal, ball_xy):
    (x, y, yaw), tilt, z = body.pose()
    tgt, _ = goalie_target(goal, ball_xy)
    ex, ey = tgt[0] - x, tgt[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    fx, fy = c * ex + s * ey, -s * ex + c * ey           # body frame
    eh = _wrap(goal.yaw + math.pi - yaw)                 # face the field
    vx = 0.0 if abs(fx) < GK_DEAD_DEPTH else max(-GK_VX, min(GK_VX, GK_K * fx))
    vy = 0.0 if abs(fy) < GK_DEAD_LAT else max(-GK_VY, min(GK_VY, GK_K * fy))
    wz = 0.0 if abs(eh) < GK_DEAD_YAW else max(-GK_WZ, min(GK_WZ, GK_K_YAW * eh))
    return (vx, vy, wz)


def _line_lateral(goal, p, v):
    """Lateral where the straight line p + v t crosses the goal line heading in, or None (not heading in)."""
    a0, l0 = goal.to_frame(*p)
    a1, l1 = goal.to_frame(p[0] + v[0], p[1] + v[1])
    va, vl = a1 - a0, l1 - l0
    if va <= 1e-6 or a0 >= 0:
        return None
    return l0 + vl * (-a0 / va)


def run(job, step_hook=None):
    dist, seed = job
    C = setup()
    w, km, tg = C["w"], C["km"], C["tg"]
    sh, gk = w.bodies
    from goto_point import RunLog
    import mujoco
    rng = np.random.default_rng(seed)
    w.reset_clock()
    sh.reset(0.0, 0.0, rng.uniform(-math.pi, math.pi))
    bd, bb = rng.uniform(1.0, 1.8), rng.uniform(-math.pi, math.pi)
    approach = km.GOAL_APPROACH_DEG[seed % len(km.GOAL_APPROACH_DEG)]
    ball = np.array([bd * math.cos(bb), bd * math.sin(bb)])
    kc = km.wrap_angle(bb + math.radians(approach))
    blat = rng.uniform(-BALL_LAT_MAX, BALL_LAT_MAX)      # ball's goal-frame lateral
    u, n = np.array([math.cos(kc), math.sin(kc)]), np.array([-math.sin(kc), math.cos(kc)])
    goal = km.place_goal(sh, tuple(ball + dist * u - blat * n), kc)
    home = np.array([goal.cx, goal.cy]) - GK_DEPTH * u
    gk.reset(*home, kc + math.pi)
    for b in w.bodies:
        b.policy.ort_session = b.policy.walking_session
        b.policy.head_offset[:] = 0.0
        b.set_twist((0.0, 0.0, 0.0))
    w.place_ball(*ball)
    km.set_feet(sh, "right")                         # home foot sites, read at the reset stand (as Stage 2)
    gk_geoms, sh_geoms, bg = gk.geoms, sh.geoms, w.ball_geom
    ghosts = C["ghosts"]
    m, zone, kick_t = None, None, None
    pos_err, gk_touch_t, pre_touch_v, ghost_contacts = [], None, None, 0
    gk_down, gk_falls, gk_unforced, sh_falls, sh_down, last_dd = False, 0, 0, 0, False, -1e9
    dd_ticks, gk_ball_ticks, prev_bv = 0, 0, np.zeros(2)
    hist, held = [], None
    while w.t < TIMEOUT_S:
        bxy, bv = w.ball()
        if m is None and w.t >= HOLD_S - 1e-9:
            _, glat = goal.to_frame(*gk.pose()[0][:2])
            zone = max(tg.ZONES, key=lambda z: abs(tg.ZONE_AIM[z] - glat))
            ax, ay = tg.aim_point(goal, zone)
            if AIM_SIDE and zone != "centre":           # lever probe: aim nearer the outer post
                off = math.copysign(AIM_SIDE, tg.ZONE_AIM[zone])
                ax, ay = goal.cx - math.sin(goal.yaw) * off, goal.cy + math.cos(goal.yaw) * off
            kh = math.atan2(ay - ball[1], ax - ball[0])
            m = km.Mission(sh, C["kick"], kh, RunLog(echo=False), foot="right", precision_session=C["prec"], goal=goal)
            decide = {"goalie_lat_mm": round(glat * 1000, 1), "aim": (ax, ay), "aim_lat_mm": round(goal.to_frame(ax, ay)[1] * 1000, 1)}
        if m is not None:
            if m.state in ("DONE", "OVER"):
                break
            sh.set_twist(m.tick())
        hist.append(bxy.copy())
        seen = hist[max(0, len(hist) - 1 - int(round(GK_DELAY_S / 0.02)))]
        if GK_HOLD_AT_KICK and kick_t is not None:
            seen = held if held is not None else seen
            held = seen
        gk.set_twist((0.0, 0.0, 0.0) if gk_down else goalie_twist(gk, goal, seen))
        w.step()
        bxy, bv = w.ball()
        dd = ball_gk = False
        for c in range(w.data.ncon):
            g1, g2 = int(w.data.contact[c].geom1), int(w.data.contact[c].geom2)
            if (g1 in gk_geoms and g2 in sh_geoms) or (g2 in gk_geoms and g1 in sh_geoms):
                dd = True
            if (g1 == bg and g2 in gk_geoms) or (g2 == bg and g1 in gk_geoms):
                ball_gk = True
            if g1 in ghosts or g2 in ghosts:
                ghost_contacts += 1
        if dd:
            last_dd, dd_ticks = w.t, dd_ticks + 1
        if ball_gk:
            gk_ball_ticks += 1
            if gk_touch_t is None:
                gk_touch_t, pre_touch_v = w.t, prev_bv.copy()
                pre_touch_p = bxy.copy()
        prev_bv = bv.copy()
        if kick_t is None and m is not None and np.linalg.norm(bv) > BALL_STILL and not ball_gk:
            kick_t = w.t
        if m is not None and kick_t is None and np.linalg.norm(bv) < BALL_STILL:
            _, glat_now = goal.to_frame(*gk.pose()[0][:2])
            _, tlat = goalie_target(goal, bxy)
            pos_err.append(abs(glat_now - tlat))
        _, gtilt, gz = gk.pose()
        if not gk_down and (gtilt > FALL_TILT or gz < FALL_Z):
            gk_down, gk_falls = True, gk_falls + 1
            gk_unforced += (w.t - last_dd) > 1.0
        elif gk_down and gtilt < UP_TILT and gz > UP_Z:
            gk_down = False
        _, stilt, szz = sh.pose()
        if not sh_down and (stilt > FALL_TILT or szz < FALL_Z):
            sh_down, sh_falls = True, sh_falls + 1
        elif sh_down and stilt < UP_TILT and szz > UP_Z:
            sh_down = False
        if step_hook is not None:
            step_hook(w, m, goal, zone)
    r = m.result if m is not None else {}
    went_in = bool(r.get("goal_went_in"))
    lat = r.get("goal_lateral_mm")
    pre_lat = None if gk_touch_t is None else _line_lateral(goal, pre_touch_p, pre_touch_v)
    pre_on_target = pre_lat is not None and abs(pre_lat) < goal.half_opening
    return {"dist": dist, "seed": seed, "approach_deg": approach, "ball_lat_mm": round(blat * 1000, 1),
            "zone": zone, "goalie_lat_at_decision_mm": decide["goalie_lat_mm"] if m is not None else None,
            "aim_lat_mm": decide["aim_lat_mm"] if m is not None else None, "kick_policy": os.path.basename(os.path.dirname(KICK)) if "external" in KICK else os.path.basename(KICK),
            "outcome": r.get("goal_outcome"), "went_in": went_in, "lateral_mm": lat,
            "scored_zone": tg.zone_of(lat / 1000) if (went_in and lat is not None) else None,
            "kicked": (r.get("peak_ball_fwd") or 0) > 0.05, "peak": r.get("peak_ball_fwd"),
            "aborted": r.get("aborted") or (None if m is None or m.state == "DONE" else f"timeout_in:{m.state}"),
            "goalie_touch": gk_touch_t is not None, "goalie_touch_t": None if gk_touch_t is None else round(gk_touch_t, 2),
            "save": gk_touch_t is not None and not went_in,
            "pre_touch_lateral_mm": None if pre_lat is None else round(pre_lat * 1000, 1), "pre_touch_on_target": bool(pre_on_target),
            "own_goal": went_in and gk_touch_t is not None and not pre_on_target,
            "pos_err_mm": [round(e * 1000, 1) for e in pos_err],
            "goalie_falls": gk_falls, "goalie_unforced_falls": gk_unforced, "shooter_falls": sh_falls,
            "duck_duck_ticks": dd_ticks, "goalie_ball_ticks": gk_ball_ticks, "ghost_contacts": ghost_contacts,
            "t_end": round(w.t, 2)}


def pct(a, b):
    return f"{a}/{b} = {100 * a / b:.1f}%" if b else f"{a}/0"


def summarize(R, dists):
    L = []
    allerr = [e for r in R for e in r["pos_err_mm"]]
    ep_med = [float(np.median(r["pos_err_mm"])) for r in R if r["pos_err_mm"]]
    L += [f"BAR goalie positioning error, ball still (locked: median <= 30 mm): pooled median {np.median(allerr):.1f} mm over "
          f"{len(allerr)} ticks in {len(ep_med)} episodes (p90 {np.percentile(allerr, 90):.1f}); per-episode medians: median "
          f"{np.median(ep_med):.1f}, worst {max(ep_med):.1f} mm -> {'MET' if np.median(allerr) <= 30 else 'NOT MET'}"]
    og = sum(r["own_goal"] for r in R)
    L.append(f"BAR own-goals (locked: 0): {og} -> {'MET' if og == 0 else 'NOT MET'}   (goals after a goalie touch: "
             f"{sum(r['went_in'] and r['goalie_touch'] for r in R)}; on-target before the touch: {sum(r['went_in'] and r['goalie_touch'] and r['pre_touch_on_target'] for r in R)})")
    uf = sum(r["goalie_unforced_falls"] for r in R)
    L.append(f"BAR goalie unforced falls (locked: <= 1 per 20 episodes): {uf} in {len(R)} episodes (limit {len(R) // 20}) -> "
             f"{'MET' if uf * 20 <= len(R) else 'NOT MET'}   (all goalie falls {sum(r['goalie_falls'] for r in R)}; shooter falls "
             f"{sum(r['shooter_falls'] for r in R)}; duck-duck contact in {sum(r['duck_duck_ticks'] > 0 for r in R)} episodes)")
    k = [r for r in R if r["kicked"]]
    g = sum(r["went_in"] for r in k)
    L.append(f"BAR balance (locked: scoring rate 20-80%): {pct(g, len(k))} of kicked shots -> {'MET' if 0.2 * len(k) <= g <= 0.8 * len(k) else 'NOT MET'}"
             f"   (not kicked {len(R) - len(k)}, aborted {sum(bool(r['aborted']) for r in R)})")
    L.append(f"ghost-post contacts {sum(r['ghost_contacts'] for r in R)} (3a bar, kept)")
    for d in dists:
        q = [r for r in k if r["dist"] == d]
        L += ["", f"== goal {d} m past the ball: {len(q)} kicked shots: goals {pct(sum(r['went_in'] for r in q), len(q))}, saves "
              f"{pct(sum(r['save'] for r in q), len(q))}, misses without a goalie touch {sum(not r['went_in'] and not r['goalie_touch'] for r in q)}"]
        for z in ("left", "centre", "right"):
            s = [r for r in q if r["zone"] == z]
            if not s:
                L.append(f"  aim {z:6s}: 0 shots")
                continue
            oc = {o: sum(r["outcome"] == o for r in s) for o in ("goal", "post", "miss", "no_cross")}
            L.append(f"  aim {z:6s}: {len(s):3d} shots; goals {sum(r['went_in'] for r in s)} (in the chosen zone {sum(r['scored_zone'] == z for r in s)}), "
                     f"saves {sum(r['save'] for r in s)}, referee goal/post/miss/short {oc['goal']}/{oc['post']}/{oc['miss']}/{oc['no_cross']}; "
                     f"goalie lateral at decision median {np.median([r['goalie_lat_at_decision_mm'] for r in s]):+.0f} mm")
    return L


def viewer(a):
    import mujoco
    import mujoco.viewer
    C = setup()
    w = C["w"]
    with mujoco.viewer.launch_passive(w.model, w.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.4, -40, 90
        v.opt.geomgroup[1] = 1
        st = {"last": time.time()}

        def hook(world, m, goal, zone):
            if not v.is_running():
                raise SystemExit
            bxy, _ = world.ball()
            v.cam.lookat[:] = [(bxy[0] + goal.cx) / 2, (bxy[1] + goal.cy) / 2, 0.05]
            v.user_scn.ngeom = 0
            tgt, _ = goalie_target(goal, bxy)
            discs = [(tgt, (1.0, 0.5, 0.1, 0.7))] + ([(C["tg"].aim_point(goal, zone), (0.1, 0.9, 0.2, 0.7))] if zone else [])
            for pos, rgba in discs:
                mujoco.mjv_initGeom(v.user_scn.geoms[v.user_scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.03, 0.03, 0.0008]),
                                    np.array([pos[0], pos[1], 0.001]), np.eye(3).flatten(), np.array(rgba, np.float32))
                v.user_scn.ngeom += 1
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"t {world.t:5.1f}s  shooter {'waiting' if m is None else m.state}  aim {zone or '-'}", ""))
            v.sync()
            dt = 0.02 / a.speed - (time.time() - st["last"])
            if dt > 0:
                time.sleep(dt)
            st["last"] = time.time()

        r = run((a.dist, a.seed), step_hook=hook)
        print(json.dumps({k: v_ for k, v_ in r.items() if k != "pos_err_mm"}, default=str))
        time.sleep(2.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=3900)
    ap.add_argument("--n", type=int, default=20, help="episodes per distance")
    ap.add_argument("--dists", default="0.8")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default=os.path.join(HERE, "dev"))
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--dist", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=3900)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    if a.viewer:
        viewer(a)
        sys.exit(0)
    dists = [float(x) for x in a.dists.split(",")]
    jobs = [(d, a.seed_base + i * a.n + k) for i, d in enumerate(dists) for k in range(a.n)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(run, jobs, chunksize=1))
    L = [f"Rung 8 Stage 3b 1v1 (shooter vs goalie) on the triple goal: BallKick v3 right --calib v3, PrecisionStep v2, VelStand 4250 "
         f"+ neck clip, ground truth; seeds {jobs[0][1]}..{jobs[-1][1]}; ball lateral +-{BALL_LAT_MAX} m; goalie depth {GK_DEPTH} m, "
         f"clamp +-{GK_LAT_MAX} m; kick {KICK} hold {KICK_HOLD or 'mission default 2.0'} s, stance shift {os.environ.get('KICK_STANCE_SHIFT', '0 (v3 calib)')}, lateral shift {os.environ.get('KICK_LATERAL_SHIFT', '0')}, aim offset {os.environ.get('KICK_AIM_OFFSET_DEG', 'v3 calib -4.3')} deg; levers: vy cap {GK_VY}, delay {GK_DELAY_S} s, hold-at-kick {GK_HOLD_AT_KICK}, side aim {AIM_SIDE or 'zone centre'} ({time.time() - t0:.0f} s wall)", ""] + summarize(R, dists)
    print("\n".join(L))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "GOALIE_1V1.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(a.out, "goalie_1v1.json"), "w"), default=str)
