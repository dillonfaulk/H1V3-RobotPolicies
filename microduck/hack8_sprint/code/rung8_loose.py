"""Rung 8 Stage 2 (2026-12-17; support spot + counting LOCKED by Dillon 2026-12-17): a LOOSE ball, two exact clones, a task-level script supervisor that decides who
chases, who supports, and what happens when one falls.

Brief: A2A microduck-rung8-stage2-brief-draft-2026-12-15.md (bars locked by Dillon 2026-12-17; the support-spot
definition comes back for his lock BEFORE the scored battery). Frozen stack as Stage 1 (VelStand 4250 + neck clip,
PrecisionStep v2, BallKick v3 RIGHT --calib v3), GT world state, CPU MuJoCo + BAM (duo_world.py), ball drag
0.03 m/s^2. Stage 1's scripted passing mode (rung8_chain.py) is untouched and is the regression harness.

Roles (one per duck, every tick): CHASE (exactly one standing duck), SUPPORT, RECOVER (fallen, or up < 1 s).
  chase cost  the supervisor's own: distance trunk->ball + BEARING_W x |bearing error to the ball| (metres).
  assignment  the current chaser keeps the role unless the other standing duck is cheaper by > MARGIN_M and the
              last flip is >= DWELL_S old. A chaser that falls hands the role over AT ONCE (a transfer; it is not
              subject to the dwell). A RECOVER duck gets no chase role until its health gate clears.
  oracle      independent of the cost (separate code, separate model): the go-to-point control law's time to
              reach this duck's kick line-up point (pivot at the measured rate if the heading error > 60 deg,
              then walk the path, with the kick mission's side detour around the ball, at the measured walk
              speed). Logged per decision next to the assignment; never used to assign.
  possession  the chaser's kick mission (km.Mission) has started. The chaser walks to its line-up point first
              (Stage 1's line-up lesson); the mission starts there on a ball at rest.
  support     the other duck walks to the support spot S (PROPOSED, see support_spot) and holds it.
  episode     ends when the kick is struck (+1 s), on the 90 s cap, or when both ducks are down.
  falls       induced in most episodes: the chaser is pushed sideways at 2 m/s while it chases, again after 1.5 s
              up to 3 pushes until it falls (play.py's FallScript rule). Fall = tilt > 35 deg or trunk < 0.06 m;
              up = tilt < 25 deg and trunk > 0.09 m held 1 s (GotoConfig's rule, play.py).

Run (repo root):
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_loose.py [--episodes 20] [--seed-base 100]
  ... --viewer --seed-ep 0      (passive MuJoCo viewer, one episode; no PRIME prefix)
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rung8_chain as rc   # noqa: E402  (Stage 1: world, target_for, lineup_point, goto_twist -- unchanged)

REPO = rc.REPO
FOOT = rc.FOOT
DT = 0.02
EPISODE_CAP_S = 90.0
AFTER_STRIKE_S = 1.0
FIELD = rc.FIELD                         # ball out beyond +-2 m
INSIDE = 1.5                             # spawns and support spots stay inside this
# spawn family = Stage 1's (separation 1.0 +-0.2 m, lateral +-0.3 m, facing each other +-20 deg, random direction),
# plus a loose ball at a random spot 0.4-1.2 m from the pair's midpoint
SPAWN_D = 1.0
BALL_R_MIN, BALL_R_MAX = 0.4, 1.2
# chase assignment (supervisor)
DECIDE_DT = 0.2
BEARING_W = 0.12                         # m per rad of bearing error
MARGIN_M, DWELL_S = 0.25, 3.0
# oracle model (go-to-point law, measured on VelStand: goto v0 results 2026-11-08)
OR_WALK_V, OR_PIVOT_W, OR_PIVOT_DEG = 0.20, 0.85, 60.0
# possession: chaser at its line-up point (Stage 1 tolerances) on a ball at rest
POSS_TOL_M, POSS_TOL_RAD, POSS_NEAR_M, POSS_NEAR_MAX_S, POSS_BALL_V = 0.05, 0.20, 0.15, 3.0, 0.02
DETOUR_CLEAR, DETOUR_SIDE = 0.25, 0.35   # km.Mission's DETOUR_CLEAR_M, side offset
# support spot (PROPOSAL, for Dillon's lock): see support_spot()
SUPPORT_R = 0.93                         # from the ball: T = 0.73 m from the ball, 0.2 m in front of S -- the 1.0 m
                                         # battery's geometry (97 % good arrivals, receiver step-up 0)
SUPPORT_ANG = 0.0                        # (first version: 35 deg off the chaser->ball line; dropped, see support_spot)
SUPPORT_MOVE = 0.15                      # hysteresis: the spot only moves when the new one is this far away
SUPPORT_TOL, CHASER_KEEP = 0.25, 0.40    # the brief's spacing bar (locks with the spot)
SUPPORT_AVOID_DUCK, SUPPORT_AVOID_BALL = 0.55, 0.30
# falls
FALL_TILT, FALL_Z, UP_TILT, UP_Z, UP_HOLD_S = 35.0, 0.06, 25.0, 0.09, 1.0
PUSH_V, PUSH_GAP_S, PUSH_MAX = 2.0, 1.5, 3
PUSH_AFTER_S = (1.5, 4.0)                # into the chase
PUSH_BALL_CLEAR = 0.40                   # never push a chaser this close to the ball
# sprint gear (OPTION, default OFF; Dillon 2026-12-19, brief section 2): Hack8 sprint v06 as a straight-line booster on the
# chaser's approach only. No upstream license: the file stays in external/ (git-excluded), never in the fork or vault.
# Limits from the 2026-12-18 admission tests: |wz| <= 0.05 (falls at 0.1), vx <= 1.5, start from a standing VelStand,
# brake with the sprint's own idle twist, hand to VelStand only when slow (an abrupt swap fell 57/60).
SPRINT_ONNX = os.path.join(REPO, "external/hack8_sprint_v06/policy.onnx")
SPRINT_VX, SPRINT_WZ_MAX = 1.0, 0.05
SPRINT_MIN_LEG = 0.70                    # shortest leg worth a stop + sprint + brake
SPRINT_EH = 0.12                         # rad: heading error allowed at engagement
SPRINT_EH_ABORT, SPRINT_TGT_MOVED = 0.35, 0.25
SPRINT_BALL_CLEAR, SPRINT_DUCK_CLEAR, SPRINT_EXTEND = 0.20, 0.45, 0.15   # ball: tuned on dev seeds 0-29
SPRINT_SLOW_V, SPRINT_SLOW_S, SPRINT_BRAKE_MAX_S = 0.15, 0.2, 3.0
SPRINT_STOP_V, SPRINT_STOP_S, SPRINT_STOP_MAX_S, SPRINT_COOL_S = 0.10, 0.1, 1.0, 0.5
SPRINT_BRAKE_PAD = 0.05
WALK_MIN, WALK_MAX, TURN_MIN, TURN_MAX = rc.WALK_MIN, rc.WALK_MAX, rc.TURN_MIN, rc.TURN_MAX


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _seg_dist(a, b, p):
    ab = b - a
    t = 0.0 if float(ab @ ab) < 1e-12 else min(1.0, max(0.0, float((p - a) @ ab) / float(ab @ ab)))
    return float(np.linalg.norm(a + t * ab - p))


def via_point(start, goal, obstacle, clear, side):
    """A side waypoint if the straight path start->goal passes within `clear` of `obstacle`, else None."""
    if _seg_dist(start, goal, obstacle) >= clear or float(np.linalg.norm(goal - obstacle)) < clear:
        return None
    u = _unit(goal - start)
    n = np.array([-u[1], u[0]])
    sgn = 1.0 if float((start - obstacle) @ n) >= 0 else -1.0
    return obstacle + n * sgn * side


# ------------------------------------------------------------------------------------------------------------------
# supervisor pieces (pure functions, unit-tested)
# ------------------------------------------------------------------------------------------------------------------
def chase_cost(pose, ball_xy):
    """The supervisor's chase cost (m): trunk->ball distance + BEARING_W x |bearing error|."""
    x, y, yaw = pose
    d = math.hypot(ball_xy[0] - x, ball_xy[1] - y)
    return d + BEARING_W * abs(_wrap(math.atan2(ball_xy[1] - y, ball_xy[0] - x) - yaw))


def assign(chaser, costs, healthy, t, last_flip_t):
    """-> (new_chaser, raw_pref, kind). kind: 'hold' / 'flip' / 'override' (hysteresis kept the current chaser
    against the raw preference) / 'transfer' (current chaser not healthy) / 'none' (nobody healthy)."""
    cand = [i for i in (0, 1) if healthy[i]]
    if not cand:
        return None, None, "none"
    raw = min(cand, key=lambda i: costs[i])
    if chaser is None or not healthy[chaser]:
        return raw, raw, "transfer" if chaser is not None else "flip"
    if raw == chaser:
        return chaser, raw, "hold"
    if costs[chaser] - costs[raw] > MARGIN_M and t - last_flip_t >= DWELL_S:
        return raw, raw, "flip"
    return chaser, raw, "override"


def oracle_time(pose, lineup_xy, lineup_heading, ball_xy):
    """INDEPENDENT oracle: seconds for the go-to-point control law to bring this duck to its kick line-up point.
    Pivot (heading error to the first leg > 60 deg) at OR_PIVOT_W, then the path (side detour around the ball as
    km.Mission plans it) at OR_WALK_V, then the final turn onto the kick heading at OR_PIVOT_W."""
    p = np.array(pose[:2])
    via = via_point(p, np.asarray(lineup_xy), np.asarray(ball_xy), DETOUR_CLEAR, DETOUR_SIDE)
    pts = [p] + ([via] if via is not None else []) + [np.asarray(lineup_xy)]
    first = pts[1] - pts[0]
    t = 0.0
    if float(np.linalg.norm(first)) > 0.05:
        e = abs(_wrap(math.atan2(first[1], first[0]) - pose[2]))
        if e > math.radians(OR_PIVOT_DEG):
            t += e / OR_PIVOT_W
        last = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
    else:
        last = pose[2]
    t += sum(float(np.linalg.norm(pts[k + 1] - pts[k])) for k in range(len(pts) - 1)) / OR_WALK_V
    t += abs(_wrap(lineup_heading - last)) / OR_PIVOT_W
    return t


def support_spot(chaser_xy, ball_xy, sup_xy, prev=None):
    """PROPOSED support spot (for Dillon's lock): on the SUPPORTER'S OWN bearing from the ball, SUPPORT_R out --
    the passing lane is the open line ball -> supporter, and the receive geometry is Stage 1's 1.0 m battery
    (T 0.73 m from the ball, receiver step-up 0). It does not depend on the chaser's position (a first version
    set it off the chaser->ball line: the chaser lines up toward the spot, so the spot and the line-up chased
    each other round the ball and no episode reached possession). If the spot would fall outside the field, the
    bearing is rotated by the smallest angle (15 deg steps) that brings it inside; if it would sit within
    CHASER_KEEP + 0.1 m of the chaser, likewise. Hysteresis: the previous spot is kept unless the new one is
    > SUPPORT_MOVE away."""
    ball_xy = np.asarray(ball_xy, float)
    u = _unit(np.asarray(sup_xy, float) - ball_xy)
    S = None
    for a in [0.0] + [math.radians(k) * s for k in range(15, 181, 15) for s in (1, -1)]:
        c = ball_xy + _rot(u, a) * SUPPORT_R
        if abs(c[0]) <= INSIDE and abs(c[1]) <= INSIDE and \
                float(np.linalg.norm(c - np.asarray(chaser_xy, float))) > CHASER_KEEP + 0.1:
            S = c
            break
    if S is None:
        S = np.clip(ball_xy + u * SUPPORT_R, -INSIDE, INSIDE)
    if prev is not None and float(np.linalg.norm(S - prev)) <= SUPPORT_MOVE:
        return np.array(prev, float)
    return S


def sprint_stop_dist(v):
    """Sprint stopping distance (m) from speed v at vx 1.0 (BRAKE_PROBE.txt, 2026-12-19: 180 stops, 0 falls)."""
    v = min(max(v, 0.0), 1.45)
    return 0.873 * v - 0.294 * v * v


def sprint_leg_ok(pose, tgt, ball_xy, other_xy):
    """May the chaser sprint from pose to tgt? Long enough, facing it, and the line actually run (its heading,
    SPRINT_EXTEND past the end) clear of the ball and the other duck and inside the field."""
    p, yaw = np.array(pose[:2]), pose[2]
    d = np.asarray(tgt, float) - p
    leg = float(np.linalg.norm(d))
    if leg < SPRINT_MIN_LEG or abs(_wrap(math.atan2(d[1], d[0]) - yaw)) > SPRINT_EH:
        return False
    end = p + np.array([math.cos(yaw), math.sin(yaw)]) * (leg + SPRINT_EXTEND)
    return _seg_dist(p, end, np.asarray(ball_xy, float)) >= SPRINT_BALL_CLEAR and \
        _seg_dist(p, end, np.asarray(other_xy, float)) >= SPRINT_DUCK_CLEAR and bool((np.abs(end) <= FIELD - 0.1).all())


def walk_twist(body, P, face_xy, far=0.30, cap=None):
    """cap: forward-speed cap (m/s), default WALK_MAX = 0.20. Far from P: walk forward toward it (pivot if > 60 deg off); near: rc.goto_twist (strafes, faces face_xy)."""
    (x, y, yaw), _, _ = body.pose()
    d = math.hypot(P[0] - x, P[1] - y)
    if d < far:
        tw, at = rc.goto_twist(body, P, face_xy)
        if cap is not None and tw[0] >= WALK_MAX - 1e-9:      # forward only: the same 1.5 x distance ramp, higher cap
            bx = math.cos(yaw) * (P[0] - x) + math.sin(yaw) * (P[1] - y)
            tw = (min(bx * 1.5, cap), tw[1], tw[2])
        return tw, at
    eh = _wrap(math.atan2(P[1] - y, P[0] - x) - yaw)
    wz = 0.0 if abs(eh) < 0.1 else math.copysign(min(max(abs(eh) * 1.5, TURN_MIN), TURN_MAX), eh)
    vx = 0.0 if abs(eh) > math.radians(60) else (WALK_MAX if cap is None else cap)
    return (vx, 0.0, wz), False


# ------------------------------------------------------------------------------------------------------------------
def _sprint_session():
    if "sprint" not in rc._W:
        import onnxruntime as ort
        if not os.path.exists(SPRINT_ONNX):
            raise FileNotFoundError(f"{SPRINT_ONNX}: the Hack8 sprint policy is local only (no license); see the A2A brief")
        rc._W["sprint"] = ort.InferenceSession(SPRINT_ONNX)
    return rc._W["sprint"]


class Loose:
    def __init__(self, ep, viewer=None, induce=None, gear="walk", spawn="stage2", walk_cap=None):
        """gear: "walk" (Stage 2, the default) or "sprint" (the chaser may sprint). spawn: "stage2" or "long" (ball
        1.5-2.6 m from both ducks). walk_cap: forward walking cap of the CHASER only (None = 0.20, Stage 2)."""
        self.walk_cap = walk_cap
        self.gear_opt, self.spawn_kind = gear, spawn
        self.sprint_sess = _sprint_session() if gear == "sprint" else None
        self.w, self.km, self.kick_sess, self.prec, self.drag = rc._world()
        self.ep, self.viewer = ep, viewer
        self.rng = np.random.default_rng(70_000 + 991 * ep)
        self.induce = (ep % 4 != 3) if induce is None else induce          # 15 of every 20 episodes
        self.push_after = float(self.rng.uniform(*PUSH_AFTER_S))
        self.ev, self.decisions = [], []
        self.role_ticks = {"both_chase": 0, "phys_both_toward": 0, "support": 0, "support_in_tol": 0,
                           "support_after_reach": 0, "support_after_reach_in_tol": 0}
        self.support_min_to_chaser = []
        self.dd_contact_ticks = 0
        self.sup_ball_touch = 0
        self.lu_pass, self.lu_over = None, None
        self.ball_moved = None                  # ball displacement from its spawn at first possession (a bump en route)
        self.close = []

    def _e(self, kind, **kw):
        self.ev.append({"t": round(self.w.t, 2), "ev": kind, **kw})

    def _spawn(self):
        w, rng = self.w, self.rng
        sep = SPAWN_D + rng.uniform(-rc.SEP_NOISE, rc.SEP_NOISE)
        lat = rng.uniform(-rc.LAT_NOISE, rc.LAT_NOISE)
        psi = rng.uniform(-math.pi, math.pi)
        u = np.array([math.cos(psi), math.sin(psi)])
        n = np.array([-u[1], u[0]])
        mid = rng.uniform(-0.3, 0.3, 2)
        a_xy = np.clip(mid - u * sep / 2, -INSIDE, INSIDE)
        b_xy = np.clip(mid + u * sep / 2 + n * lat, -INSIDE, INSIDE)
        to_b = _unit(b_xy - a_xy)
        for b in w.bodies:
            b.policy.ort_session = b.policy.walking_session
            b.policy.head_offset[:] = 0.0
        w.bodies[0].reset(*a_xy, math.atan2(to_b[1], to_b[0]) + rng.uniform(-rc.HEAD_NOISE, rc.HEAD_NOISE))
        w.bodies[1].reset(*b_xy, math.atan2(-to_b[1], -to_b[0]) + rng.uniform(-rc.HEAD_NOISE, rc.HEAD_NOISE))
        for _ in range(100):
            r, a = rng.uniform(BALL_R_MIN, BALL_R_MAX), rng.uniform(-math.pi, math.pi)
            ball = (a_xy + b_xy) / 2 + r * np.array([math.cos(a), math.sin(a)])
            if (np.abs(ball) <= INSIDE).all() and min(np.linalg.norm(ball - a_xy), np.linalg.norm(ball - b_xy)) > 0.30:
                break
        if self.spawn_kind == "long":        # long chase: the pair shifted toward one side, the ball far from both
            for _ in range(5000):
                sh = rng.uniform(-1.3, 1.3, 2)
                A, B, ball = a_xy + sh, b_xy + sh, rng.uniform(-INSIDE, INSIDE, 2)
                dd = (np.linalg.norm(ball - A), np.linalg.norm(ball - B))
                if (np.abs(np.r_[A, B]) <= INSIDE).all() and min(dd) >= 1.5 and max(dd) <= 2.6:
                    break
            else:
                raise RuntimeError(f"no long spawn found for ep {self.ep}")
            for b, xy in zip(w.bodies, (A, B)):
                _, _, yaw = b.pose()[0]
                b.reset(*xy, yaw)
            a_xy, b_xy = A, B
        w.place_ball(*ball)
        for b in w.bodies:
            self.km.set_feet(b, FOOT)
        self.spawn = {"d0": [round(float(v), 3) for v in a_xy], "d1": [round(float(v), 3) for v in b_xy],
                      "ball": [round(float(v), 3) for v in ball],
                      "ball_dist": [round(float(np.linalg.norm(ball - a_xy)), 3), round(float(np.linalg.norm(ball - b_xy)), 3)]}

    # -- per-duck health ------------------------------------------------------------------------------------------
    def _health(self):
        for i, b in enumerate(self.w.bodies):
            _, tilt, z = b.pose()
            if not self.down[i] and (tilt > FALL_TILT or z < FALL_Z):
                self.down[i], self.up_since[i] = True, None
                self.falls[i] += 1
                self._e("FALL", duck=f"d{i}", role=self.role_of(i), tilt=round(tilt, 1), induced=self.push_pending == i)
                if self.mission is not None and self.chaser == i:
                    self._e("MISSION_CANCEL", duck=f"d{i}", state=self.mission.state, why="fall")
                    self.mission = None
                if self.gear[i] is not None:
                    self._e("SPRINT_FALL", duck=f"d{i}", state=self.gear[i]["state"], induced=self.push_pending == i)
                    self._gear_set(i, None)
                b.policy.ort_session = b.policy.walking_session     # VelStand gets it up (kick or sprint policy off)
                b.policy.head_offset[:] = 0.0
                if self.push_pending == i:
                    self.push_pending, self.push_done = None, True
            elif self.down[i]:
                up = tilt < UP_TILT and z > UP_Z
                self.up_since[i] = (self.up_since[i] if self.up_since[i] is not None else self.w.t) if up else None
                if up and self.w.t - self.up_since[i] >= UP_HOLD_S:
                    self.down[i] = False
                    self._e("HEALTH_OK", duck=f"d{i}", down_s=round(self.w.t - self._fall_t(i), 2))

    def _fall_t(self, i):
        return max(e["t"] for e in self.ev if e["ev"] == "FALL" and e["duck"] == f"d{i}")

    def role_of(self, i):
        if self.down[i]:
            return "RECOVER"
        return "CHASE" if self.chaser == i else "SUPPORT"

    # -- sprint gear (default off) -------------------------------------------------------------------------------
    def _gear_set(self, i, state, **kw):
        b = self.w.bodies[i]
        self.gear[i] = None if state is None else {"state": state, "t": self.w.t, "slow": 0, **kw}
        b.policy.ort_session = self.sprint_sess if state in ("SPRINT", "BRAKE") else b.policy.walking_session
        b.policy.head_offset[:] = 0.0
        if state is None:
            self.gear_cool[i] = self.w.t + SPRINT_COOL_S

    def _gear_tick(self, i, tgt):
        """One tick of duck i's sprint gear. tgt: its live chase waypoint, or None when it is not the approaching chaser.
        Returns the twist to use instead of the walking one, or None (no sprint: walk)."""
        w, g = self.w, self.gear[i]
        b = w.bodies[i]
        pose = b.pose()[0]
        other = w.bodies[1 - i].pose()[0][:2]
        bxy = w.ball()[0]
        v = float(np.linalg.norm(w.data.qvel[b.va:b.va + 2]))
        zero = (0.0, 0.0, 0.0)
        if g is None:
            if tgt is None or w.t < self.gear_cool[i] or not sprint_leg_ok(pose, tgt, bxy, other):
                return None
            self._gear_set(i, "STOP")
            return zero
        if g["state"] == "STOP":                       # VelStand to a stand first (the tested hand-off is from standing)
            g["slow"] = g["slow"] + 1 if v < SPRINT_STOP_V else 0
            if tgt is None or (g["slow"] * DT < SPRINT_STOP_S and w.t - g["t"] > SPRINT_STOP_MAX_S):
                self._gear_set(i, None)
                return None
            if g["slow"] * DT >= SPRINT_STOP_S - 1e-9:
                if not sprint_leg_ok(pose, tgt, bxy, other):
                    self._gear_set(i, None)
                    return None
                leg = float(np.linalg.norm(np.asarray(tgt) - pose[:2]))
                self._gear_set(i, "SPRINT", tgt=np.array(tgt, float), start=np.array(pose[:2]), leg=leg, vmax=0.0)
                self._e("SPRINT_START", duck=f"d{i}", leg_m=round(leg, 3))
                g = self.gear[i]
            else:
                return zero
        d = g["tgt"] - pose[:2]
        if g["state"] == "SPRINT":
            g["vmax"] = max(g["vmax"], v)
            eh = _wrap(math.atan2(d[1], d[0]) - pose[2])
            u = np.array([math.cos(pose[2]), math.sin(pose[2])])
            rem = float(d @ u)                         # distance left along the line being run
            ahead = np.array(pose[:2]) + u * (max(rem, 0.0) + SPRINT_EXTEND)
            why = "arrive" if rem <= sprint_stop_dist(v) + SPRINT_BRAKE_PAD else \
                "not_chaser" if tgt is None else \
                "target_moved" if float(np.linalg.norm(np.asarray(tgt) - g["tgt"])) > SPRINT_TGT_MOVED else \
                "heading" if abs(eh) > SPRINT_EH_ABORT else \
                "blocked" if _seg_dist(np.array(pose[:2]), ahead, np.asarray(other)) < SPRINT_DUCK_CLEAR - 0.1 else None
            if why is None:
                return (SPRINT_VX, 0.0, float(np.clip(1.5 * eh, -SPRINT_WZ_MAX, SPRINT_WZ_MAX)))
            g.update(state="BRAKE", why=why, t_run=w.t - g["t"], t=w.t, slow=0)
            return zero
        g["slow"] = g["slow"] + 1 if v < SPRINT_SLOW_V else 0      # BRAKE: the sprint stops itself, then VelStand
        if g["slow"] * DT >= SPRINT_SLOW_S - 1e-9 or w.t - g["t"] >= SPRINT_BRAKE_MAX_S:
            line = _unit(g["tgt"] - g["start"])
            self._e("SPRINT_END", duck=f"d{i}", why=g["why"], leg_m=round(g["leg"], 3), run_s=round(g["t_run"], 2),
                    brake_s=round(w.t - g["t"], 2), vmax=round(g["vmax"], 2), v_swap=round(v, 3),
                    final_dist_m=round(float(np.linalg.norm(d)), 3), overshoot_m=round(max(0.0, -float(d @ line)), 3))
            self._gear_set(i, None)
        return zero

    # -- chase target / possession ---------------------------------------------------------------------------------
    def _lineup(self, i, ball_xy):
        """Line-up point + aim heading for duck i kicking the ball to the support spot (the other duck's)."""
        S = self.S if self.S is not None else np.asarray(self.w.bodies[1 - i].pose()[0][:2])
        T, _ = rc.target_for(S, ball_xy)
        return rc.lineup_point(self.km, ball_xy, T)

    def _decide(self):
        w = self.w
        bxy, _ = w.ball()
        poses = [b.pose()[0] for b in w.bodies]
        healthy = [not d for d in self.down]
        costs = [chase_cost(p, bxy) for p in poses]
        prev = self.chaser
        new, raw, kind = assign(prev, costs, healthy, w.t, self.last_flip_t)
        orc = []
        for i in (0, 1):
            if not healthy[i]:
                orc.append(float("inf"))
                continue
            lu, kh = self._lineup(i, bxy)
            orc.append(oracle_time(poses[i], lu, kh, bxy))
        oracle = None if not any(healthy) else int(np.argmin(orc))
        self.decisions.append({"t": round(w.t, 2), "assigned": new, "raw": raw, "oracle": oracle, "kind": kind,
                               "costs": [round(c, 3) for c in costs],
                               "oracle_s": [None if math.isinf(o) else round(o, 2) for o in orc],
                               "forced": not all(healthy)})
        if new != prev:
            if kind == "transfer":
                self._e("TRANSFER", frm=f"d{prev}", to=None if new is None else f"d{new}",
                        latency_s=round(w.t - self._fall_t(prev), 3))
            else:
                self._e("FLIP", frm=None if prev is None else f"d{prev}", to=f"d{new}", since_last_s=round(w.t - self.last_flip_t, 2))
            self.chaser, self.last_flip_t = new, w.t
            self.near_since = None

    def run(self):
        w, km = self.w, self.km
        w.reset_clock()
        self._spawn()
        self.down, self.up_since, self.falls = [False, False], [None, None], [0, 0]
        self.chaser, self.last_flip_t, self.S, self.mission = None, -1e9, None, None
        self.possession_t, self.strike_t, self.end, self.near_since = None, None, None, None
        self.push_pending, self.push_done, self.pushes, self.t_push, self.chase_t0 = None, False, 0, None, 0.0
        self.gear, self.gear_cool = [None, None], [0.0, 0.0]
        next_decide = 0.0
        from goto_point import RunLog
        while self.end is None:
            if w.t >= EPISODE_CAP_S:
                self.end = "timeout"
                break
            self._health()
            if all(self.down):
                self.end = "both_down"
                break
            bxy, bv = w.ball()
            bspeed = float(np.linalg.norm(bv))
            # chase assignment: at DECIDE_DT before possession; at once on a fall (transfer)
            if self.mission is None and (w.t >= next_decide - 1e-9 or (self.chaser is not None and self.down[self.chaser])):
                prev = self.chaser
                self._decide()
                next_decide = w.t + DECIDE_DT
                if self.chaser != prev:
                    self.chase_t0 = w.t
            elif self.mission is not None and self.chaser is not None and self.down[self.chaser]:
                self._decide()
            C = self.chaser
            chase_tgt = None
            tw = {0: (0.0, 0.0, 0.0), 1: (0.0, 0.0, 0.0)}
            # support spot (for the non-chaser), frozen while the chaser's kick mission runs (it is the pass target)
            if C is not None and self.mission is None:
                Sup = 1 - C
                self.S = support_spot(w.bodies[C].pose()[0][:2], bxy, w.bodies[Sup].pose()[0][:2], self.S)
            # chaser
            if C is not None and not self.down[C]:
                K = w.bodies[C]
                if self.mission is None:
                    lu, kh = self._lineup(C, bxy)
                    p = np.array(K.pose()[0][:2])
                    via = via_point(p, lu, bxy, DETOUR_CLEAR, DETOUR_SIDE)
                    tgt = via if via is not None else lu
                    face = lu + np.array([math.cos(kh), math.sin(kh)]) if via is None else tgt
                    tw[C], at = walk_twist(K, tgt, face, cap=self.walk_cap)
                    chase_tgt = tgt
                    d_lu = float(np.linalg.norm(p - lu))
                    if self.lu_pass is not None and self.lu_pass[0] != C:
                        self.lu_pass = None
                    if self.lu_pass is None and d_lu < POSS_NEAR_M and via is None and self.possession_t is None:
                        self.lu_pass = (C, lu.copy(), _unit(w.data.qvel[K.va:K.va + 2].copy()))   # approach direction
                        self.lu_over = 0.0
                    if self.lu_pass is not None and self.possession_t is None:    # metric only: distance past the line-up
                        self.lu_over = max(self.lu_over, float((p - self.lu_pass[1]) @ self.lu_pass[2]))
                    self.near_since = (self.near_since if self.near_since is not None else w.t) if d_lu < POSS_NEAR_M else None
                    eh = abs(_wrap(kh - K.pose()[0][2]))
                    ready = (d_lu < POSS_TOL_M and eh < POSS_TOL_RAD) or \
                            (self.near_since is not None and w.t - self.near_since >= POSS_NEAR_MAX_S)
                    if ready and via is None and bspeed < POSS_BALL_V and self.gear[C] is None:
                        K.policy.ort_session = K.policy.walking_session
                        K.policy.head_offset[:] = 0.0
                        T, _ = rc.target_for(self.S, bxy)
                        khT = math.atan2(T[1] - bxy[1], T[0] - bxy[0])
                        self.mission = km.Mission(K, self.kick_sess, khT, RunLog(echo=False), foot=FOOT,
                                                  precision_session=self.prec)
                        self.mission_owner = C
                        if self.possession_t is None:
                            self.possession_t = w.t
                            self.ball_moved = round(float(np.linalg.norm(bxy - self.spawn["ball"])), 3)
                        self._e("POSSESSION", duck=f"d{C}", d_lineup_m=round(d_lu, 3), S=[round(float(v), 3) for v in self.S])
                        tw[C] = (0.0, 0.0, 0.0)
                else:
                    tw[C] = self.mission.tick()
                    if self.strike_t is None and self.mission.state in ("KICK", "SETTLE") and bspeed > 0.05:
                        self.strike_t = w.t
                        self._e("STRIKE", duck=f"d{C}")
                    if self.mission.state in ("DONE", "OVER") and self.strike_t is None:
                        self._e("MISSION_ABORT", duck=f"d{C}", why=str(self.mission.result.get(
                            "aborted", self.mission.result.get("precise_fail", "no_kick"))))
                        self.mission = None
            # supporter
            if C is not None and not self.down[1 - C]:
                R = w.bodies[1 - C]
                p = np.array(R.pose()[0][:2])
                cxy = np.array(w.bodies[C].pose()[0][:2])
                via = via_point(p, self.S, cxy, SUPPORT_AVOID_DUCK, SUPPORT_AVOID_DUCK + 0.1)
                if via is None:
                    via = via_point(p, self.S, bxy, SUPPORT_AVOID_BALL, SUPPORT_AVOID_BALL + 0.1)
                tgt = self.S if via is None else via
                tw[1 - C], _ = walk_twist(R, tgt, bxy if via is None else tgt)
                if float(np.linalg.norm(p - cxy)) < CHASER_KEEP + 0.1:     # too close: step straight away first
                    tw[1 - C], _ = rc.goto_twist(R, p + _unit(p - cxy) * 0.3, bxy)
                # spacing log (support role, both standing)
                if not self.down[C]:
                    in_tol = float(np.linalg.norm(p - self.S)) <= SUPPORT_TOL
                    stint = (1 - C, max([e["t"] for e in self.ev if e["ev"] in ("FLIP", "TRANSFER", "HEALTH_OK")], default=0.0))
                    if stint != getattr(self, "_stint", None):
                        self._stint, self._reached = stint, False
                    self._reached = self._reached or in_tol
                    self.role_ticks["support"] += 1
                    self.role_ticks["support_in_tol"] += int(in_tol)
                    self.role_ticks["support_after_reach"] += int(self._reached)
                    self.role_ticks["support_after_reach_in_tol"] += int(self._reached and in_tol)
                    dcs = float(np.linalg.norm(p - cxy))
                    self.support_min_to_chaser.append(dcs)
                    if dcs < CHASER_KEEP:
                        last = max([e["t"] for e in self.ev if e["ev"] in ("FLIP", "TRANSFER", "HEALTH_OK")], default=0.0)
                        self.close.append({"t": round(w.t, 2), "d": round(dcs, 3), "since_role_change_s": round(w.t - last, 2),
                                           "chaser_phase": "chase" if self.mission is None else self.mission.state,
                                           "sup_to_S": round(float(np.linalg.norm(p - self.S)), 3)})
            if self.sprint_sess is not None:            # sprint gear: overrides the walking twist while it is engaged
                for i in (0, 1):
                    if not self.down[i] and not (self.mission is not None and i == C):
                        gt = self._gear_tick(i, chase_tgt if i == C else None)
                        tw[i] = tw[i] if gt is None else gt
            # induced fall: push the chaser sideways while it chases
            if self.induce and not self.push_done and C is not None and self.mission is None and not self.down[C]:
                K = w.bodies[C]
                pk = np.array(K.pose()[0][:2])
                if self.push_pending is None and w.t - self.chase_t0 >= self.push_after and \
                        float(np.linalg.norm(pk - bxy)) > PUSH_BALL_CLEAR:
                    self.push_pending = C
                if self.push_pending == C and (self.t_push is None or w.t - self.t_push >= PUSH_GAP_S):
                    if self.pushes >= PUSH_MAX:
                        self.push_done, self.push_pending = True, None
                        self._e("PUSH_NO_FALL", duck=f"d{C}")
                    else:
                        yaw = K.pose()[0][2]
                        a = yaw + math.pi / 2 * (1 if self.pushes % 2 == 0 else -1)
                        K.push(PUSH_V * math.cos(a), PUSH_V * math.sin(a))
                        self.pushes += 1
                        self.t_push = w.t
                        self._e("PUSH", duck=f"d{C}", n=self.pushes)
            # metrics: both-chase (by role: only one chaser variable exists, so this counts a fault), physical
            toward = []
            for i, b in enumerate(w.bodies):
                (x, y, _), _, _ = b.pose()
                v = w.data.qvel[b.va:b.va + 2]
                toward.append(not self.down[i] and float(v @ _unit(bxy - np.array([x, y]))) > 0.05)
            self.role_ticks["phys_both_toward"] += int(all(toward))
            for i, b in enumerate(w.bodies):
                b.set_twist(tw[i] if not self.down[i] else (0.0, 0.0, 0.0))
            self.drag.apply()
            w.step()
            for c in range(w.data.ncon):
                con = w.data.contact[c]
                g = {int(con.geom1), int(con.geom2)}
                if g & w.bodies[0].geoms and g & w.bodies[1].geoms:
                    self.dd_contact_ticks += 1
                if w.ball_geom in g and C is not None and g & w.bodies[1 - C].geoms:
                    self.sup_ball_touch += 1
            if abs(bxy[0]) > FIELD or abs(bxy[1]) > FIELD:
                self.end = "ball_out"
            if self.strike_t is not None and w.t - self.strike_t >= AFTER_STRIKE_S:
                self.end = "kicked"
            if self.viewer is not None:
                self.viewer(self)
        return self.result()

    def result(self):
        tr = [e for e in self.ev if e["ev"] == "TRANSFER"]
        return {"ep": self.ep, "gear": self.gear_opt, "spawn_kind": self.spawn_kind, "walk_cap": self.walk_cap, "end": self.end, "t_end": round(self.w.t, 2), "induce": self.induce, "spawn": self.spawn,
                "possession_t": None if self.possession_t is None else round(self.possession_t, 2),
                "strike_t": None if self.strike_t is None else round(self.strike_t, 2),
                "falls": {"d0": self.falls[0], "d1": self.falls[1]},
                "flips": sum(e["ev"] == "FLIP" and e["frm"] is not None for e in self.ev), "transfers": tr,
                "decisions": self.decisions, "events": self.ev, "role_ticks": self.role_ticks,
                "support_min_to_chaser_m": None if not self.support_min_to_chaser else round(min(self.support_min_to_chaser), 3),
                "ball_moved_before_possession_m": self.ball_moved,
                "lineup_overshoot_m": None if self.lu_over is None else round(self.lu_over, 3), "close_to_chaser": self.close[:400], "dd_contact_ticks": self.dd_contact_ticks, "support_ball_touch_ticks": self.sup_ball_touch}


def run(job):
    """job: an episode seed, or (seed, {Loose options})."""
    ep, kw = job if isinstance(job, tuple) else (job, {})
    return Loose(ep, **kw).run()


def summarize(rows):
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    p95 = lambda v: float(np.percentile(v, 95)) if len(v) else float("nan")
    L = []
    dec = [d for r in rows for d in r["decisions"]]
    nonforced = [d for d in dec if not d["forced"] and d["kind"] != "none"]
    over = [d for d in nonforced if d["kind"] == "override"]
    nono = [d for d in nonforced if d["kind"] != "override"]
    agree = sum(d["assigned"] == d["oracle"] for d in nono)
    L.append(f"  assignment decisions: {len(dec)} ({len(dec) - len(nonforced)} forced: one duck down)")
    L.append(f"  oracle agreement on non-override decisions: {agree}/{len(nono)} = {100 * agree / max(len(nono), 1):.1f} %   (bar >= 90 %)")
    oa = sum(d["assigned"] == d["oracle"] for d in over)
    L.append(f"  margin/dwell overrides (own line, not errors): {len(over)}; of these the oracle sided with the held chaser {oa}")
    flips = [r["flips"] for r in rows]
    L.append(f"  role flips per episode (cost flips + transfers): median {med([f + len(r['transfers']) for f, r in zip(flips, rows)]):.1f}; "
             f"cost flips only: median {med(flips):.1f}, max {max(flips, default=0)}   (bar: median <= 2)")
    inside = []
    for r in rows:
        ft = [e["t"] for e in r["events"] if e["ev"] == "FLIP" and e["frm"] is not None]
        all_t = sorted(ft + [e["t"] for e in r["events"] if e["ev"] in ("FLIP", "TRANSFER")])
        for t in ft:
            prev = [x for x in all_t if x < t]
            if prev and t - prev[-1] < DWELL_S - 1e-6:
                inside.append((r["ep"], t))
    L.append(f"  cost flips inside the {DWELL_S:.0f} s dwell window (verified from events): {len(inside)} {inside[:5]}")
    T = sum(r["t_end"] for r in rows)
    bc = sum(r["role_ticks"]["both_chase"] for r in rows) * DT
    pb = sum(r["role_ticks"]["phys_both_toward"] for r in rows) * DT
    L.append(f"  both-chase time (both under chase roles): {bc:.1f} s of {T:.0f} s = {100 * bc / T:.2f} %   (bar < 5 %); "
             f"physical, both standing ducks closing on the ball > 0.05 m/s: {100 * pb / T:.1f} %")
    st = sum(r["role_ticks"]["support"] for r in rows)
    si = sum(r["role_ticks"]["support_in_tol"] for r in rows)
    mins = [r["support_min_to_chaser_m"] for r in rows if r["support_min_to_chaser_m"] is not None]
    L.append(f"  support spacing (spot LOCKED 2026-12-17; clock from role assignment, transit counts): within {SUPPORT_TOL} m "
             f"of the spot {100 * si / max(st, 1):.1f} % of support time ({si * DT:.0f} of {st * DT:.0f} s)   (bar >= 80 %)")
    # 0.4 m keep-out with Dillon's WIDE transfer exception (2026-12-17): from a role change (cost flip or transfer)
    # until the new chaser's possession starts, approaches are excepted
    breach, excused = [], []
    for r in rows:
        changes = [e["t"] for e in r["events"] if (e["ev"] == "FLIP" and e["frm"] is not None) or e["ev"] == "TRANSFER"]
        poss = [e["t"] for e in r["events"] if e["ev"] == "POSSESSION"]
        wins = [(c, min([p for p in poss if p >= c], default=float("inf"))) for c in changes]
        for x in r["close_to_chaser"]:
            (excused if any(a <= x["t"] <= b for a, b in wins) else breach).append((r["ep"], x["t"], x["d"]))
    L.append(f"  0.4 m chaser keep-out: closest approach overall {min(mins, default=float('nan')):.2f} m (per-episode median "
             f"{med(mins):.2f} m); ticks under {CHASER_KEEP} m outside the transfer exception: {len(breach)} in "
             f"{len({b[0] for b in breach})} episodes {sorted({b[0] for b in breach})} (bar: zero); inside it (excused): "
             f"{len(excused)} ticks in {len({b[0] for b in excused})} episodes")
    sa = sum(r["role_ticks"]["support_after_reach"] for r in rows)
    sai = sum(r["role_ticks"]["support_after_reach_in_tol"] for r in rows)
    L.append(f"    of which walking to the spot (support role entered, spot not yet reached): {100 * (st - sa) / max(st, 1):.1f} % "
             f"of support time; once the spot is reached, within {SUPPORT_TOL} m {100 * sai / max(sa, 1):.1f} %")
    tr = [t for r in rows for t in r["transfers"]]
    lat = [t["latency_s"] for t in tr]
    falls = sum(r["falls"]["d0"] + r["falls"]["d1"] for r in rows)
    ind = sum(any(e["ev"] == "FALL" and e.get("induced") for e in r["events"]) for r in rows)
    L.append(f"  transfer latency (fall -> other duck's chase command): median {med(lat):.3f} s, p95 {p95(lat):.3f} s over "
             f"{len(lat)} transfers; induced falls {ind} (bar >= 10, median <= 1.0 s)")
    early = 0
    for r in rows:
        for d in r["decisions"]:
            pass
        down = {}
        for e in r["events"]:
            if e["ev"] == "FALL":
                down[e["duck"]] = e["t"]
            if e["ev"] == "HEALTH_OK":
                down.pop(e["duck"], None)
            if e["ev"] in ("FLIP", "TRANSFER") and e.get("to") in down:
                early += 1
    L.append(f"  chase assignments to a duck before its health gate cleared: {early}   (bar: hard zero)")
    L.append(f"  falls per body: d0 {sum(r['falls']['d0'] for r in rows)}, d1 {sum(r['falls']['d1'] for r in rows)} (all falls {falls}); "
             f"duck-duck contact episodes {sum(r['dd_contact_ticks'] > 0 for r in rows)}; supporter touched the ball in "
             f"{sum(r['support_ball_touch_ticks'] > 0 for r in rows)} episodes")
    ends = {}
    for r in rows:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    L.append(f"  episode ends: {ends}")
    for r in rows:
        L.append(f"    ep {r['ep']:3d} {'push' if r['induce'] else '    '} ball {r['spawn']['ball_dist']} m: end {r['end']} at "
                 f"{r['t_end']:.1f} s; possession {r['possession_t']} s; flips {r['flips']}, transfers "
                 f"{[t['latency_s'] for t in r['transfers']]}; falls {r['falls']}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=0, help="0-9 = development seeds; the scored battery uses 100+")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--gear", choices=("walk", "sprint"), default="walk", help="chaser gear; sprint = OPTION, default off")
    ap.add_argument("--spawn", choices=("stage2", "long"), default="stage2")
    ap.add_argument("--walk-cap", type=float, default=None, help="chaser's forward walking cap, m/s (default 0.20)")
    ap.add_argument("--no-push", action="store_true", help="no induced falls")
    ap.add_argument("--seed-ep", type=int, default=0)
    a = ap.parse_args()
    if a.viewer:
        return run_viewer(a)
    out = a.out or os.path.join(REPO, "logs/evals/rung8_2026-12-12", f"stage2_loose_seeds{a.seed_base}")
    eps = list(range(a.seed_base, a.seed_base + a.episodes))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        kw = {"gear": a.gear, "spawn": a.spawn, "walk_cap": a.walk_cap, **({"induce": False} if a.no_push else {})}
        rows = list(ex.map(run, [(ep, kw) for ep in eps], timeout=7200))
    lines = [f"Rung 8 Stage 2 loose-ball battery: two clones, frozen stack (VelStand 4250 + neck clip, PrecisionStep v2, "
             f"BallKick v3 right --calib v3), GT, CPU MuJoCo + BAM; seeds {eps[0]}..{eps[-1]} ({time.time() - t0:.0f} s wall)",
             f"  supervisor: cost = dist + {BEARING_W} m/rad x bearing; margin {MARGIN_M} m, dwell {DWELL_S} s, decide every "
             f"{DECIDE_DT} s; support spot (LOCKED): {SUPPORT_R} m from the ball on the supporter's own bearing, "
             f"hysteresis {SUPPORT_MOVE} m", ""] + summarize(rows)
    print("\n".join(lines))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "LOOSE.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(out, "loose.json"), "w"), indent=1, default=str)


def run_viewer(a):
    import mujoco
    import mujoco.viewer
    c = Loose(a.seed_ep, gear=a.gear, spawn=a.spawn, walk_cap=a.walk_cap, **({"induce": False} if a.no_push else {}))
    w = c.w

    def disc(scn, pos, rgba, r):
        if scn.ngeom >= scn.maxgeom:
            return
        mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r, r, 0.0008]),
                            np.array([pos[0], pos[1], 0.001]), np.eye(3).flatten(), np.array(rgba, np.float32))
        scn.ngeom += 1

    with mujoco.viewer.launch_passive(w.model, w.data, show_left_ui=False, show_right_ui=False) as v:
        v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.6, -45, 90
        state = {"last": time.time()}

        def draw(ch):
            if not v.is_running():
                raise SystemExit
            v.cam.lookat[:] = [*np.mean([b.pose()[0][:2] for b in w.bodies] + [w.ball()[0]], axis=0), 0.05]
            v.user_scn.ngeom = 0
            if ch.S is not None:
                disc(v.user_scn, ch.S, (0.2, 0.4, 1.0, 0.5), SUPPORT_TOL)
            roles = " ".join(f"d{i}:{ch.role_of(i)}" for i in (0, 1))
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"t {w.t:5.1f}s  {roles}  {'possession' if ch.mission is not None else 'chase'}  "
                         f"{' '.join(f'd{i} ' + g['state'] for i, g in enumerate(ch.gear) if g)}", ""))
            v.sync()
            dt = DT - (time.time() - state["last"])
            if dt > 0:
                time.sleep(dt)
            state["last"] = time.time()

        c.viewer = draw
        r = c.run()
    print(json.dumps({k: r[k] for k in ("end", "t_end", "possession_t", "strike_t", "falls", "flips")}, default=str))


if __name__ == "__main__":
    main()
