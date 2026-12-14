"""Rung 8 Stage 1 c-d (2026-12-12): passing chains between two exact clones under a task-level script supervisor.

Briefs: A2A microduck-rung8-multi-duck-brief-2026-12-11.md + microduck-rung8-stage1-decisions-brief-2026-12-12.md
(Dillon's bars). Frozen stack (VelStand 4250 + neck clip, PrecisionStep v2, BallKick v3 RIGHT --calib v3), GT world
state, two clones in one CPU MuJoCo + BAM world (duo_world.py), ball drag 0.03 m/s^2 (play.py's).

Supervisor (all counting rules live here, not emergent):
  possession  one owner at a time. The owner runs a normal kick mission (km.Mission: navigate, PrecisionStep,
              kick) aimed at the target T.
  target T    0.2 m in front of the receiver's trunk, on the receiver->ball line, capped at 0.85 m from the ball
              (Dillon decision 3: the receiver steps up to meet it). Fixed at kick-strike.
  receiver    stands still until the strike, then repositions to just behind T facing the ball (floors: walk
              >= 0.125 m/s, turn >= 0.3 rad/s) and plays the ball as it arrives -- no trapping requirement.
  arrival     the ball's first entry into the 75 mm disc around T, at <= 0.25 m/s = a GOOD kick (decisions 1-2).
              Possession passes to the receiver and the 15 s clock starts at that entry (the first kick's
              clock starts at the supervisor's go).
  chain break bad arrival (entered too fast / came to rest outside the zone / never entered within 12 s =
              a recovery), ball out of the 4 m field, wrong duck touches the ball (the non-owner before the
              strike, or the kicker > 1 s after its strike before the arrival), 15 s timeout or mission abort,
              a fall (tilt > 45 deg or trunk < 0.06 m). Duck-duck contact is LOGGED, breaks only via a fall.
  reset       after a break: a teleport to a fresh randomized start = a NEW chain (printed with its cause).
  episode     success = a chain of 10 good alternating kicks (5 full round trips, no reset inside); cap 180 s;
              first kicker alternates by episode; asymmetric randomized starts (separation +-0.2 m, lateral
              +-0.3 m, headings +-20 deg, random direction on the field).

Run (repo root):
  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_chain.py --dist 1.0 [--episodes 10] [--out DIR]
  ... --viewer --dist 1.0 --seed-ep 0      (passive MuJoCo viewer, one episode; no PRIME prefix)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KICK_R = os.path.join(REPO, "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx")
PRECISION = os.path.join(REPO, "logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx")
FOOT = "right"
BALL_DECEL = 0.03
ZONE_R, SPEED_CAP = 0.075, 0.25            # Dillon 2026-12-12
# target cap: 0.85 m (decision 3, the scored 2026-12-12 batteries); 0.70 m for the 1.5 m re-run (closeout brief
# 2026-12-12). Env var so spawn workers (which re-import this module) see the same value.
TARGET_AHEAD = 0.20
TARGET_MAX_FROM_BALL = float(os.environ.get("RUNG8_TARGET_CAP", "0.85"))
CLOCK_S, EPISODE_CAP_S, CHAIN_GOAL = 15.0, 180.0, 10
FLIGHT_MAX_S, REST_V, REST_HOLD_S = 12.0, 0.005, 0.5
FIELD = 2.0                                  # 4 m field: ball out beyond +-2 m
SEP_NOISE, LAT_NOISE, HEAD_NOISE = 0.2, 0.3, math.radians(20)
# plan the next kick only on a ball AT REST: km.Mission assumes a static ball (it aborts "ball_lost" if the ball
# creeps > 1 cm and still moves > 0.02 m/s after its wait); capped inside the 15 s clock
SETTLE_V, SETTLE_HOLD_S, SETTLE_MAX_S = 0.005, 0.3, 6.0
SUPPORT_FIELD = 1.6                                       # support spots stay inside the field
# a received ball usually comes to rest AGAINST the new owner's feet (it absorbs the pass); km.Mission was built and
# measured on a clear ball (0.3 m ahead) and bumps a ball at its feet -> "ball_lost". So the owner first backs off
# (walk straight back at the 0.125 m/s floor, facing the ball) to BACKOFF_CLEAR between trunk and ball (<= 2 s).
# (-0.15 m/s: VelStand 4250's backward start-up is dead inside ~-0.13 m/s from standstill -- FineTurn sweep)
BACKOFF_NEAR, BACKOFF_CLEAR, BACKOFF_MAX_S, BACKOFF_V, BACKOFF_START_V = 0.20, 0.22, 2.0, 0.15, 0.02
# then the owner walks to km.Mission's own LINE-UP waypoint (stance - LINE_UP_M on the aim line, ~0.49 m behind the
# ball) before the mission starts: the mission's first GO_TO leg then ends at once (measured: two ~4 s legs otherwise,
# which alone overran the 15 s clock). The first kicker of a chain is spawned at its line-up point the same way.
LINEUP_TOL_M, LINEUP_TOL_RAD, LINEUP_MAX_S = 0.04, 0.15, 5.0
BALL_AHEAD, BALL_NOISE = 0.30, 0.03
FALL_TILT, FALL_Z = 45.0, 0.06
WALK_MIN, WALK_MAX, LAT_MAX, TURN_MIN, TURN_MAX = 0.125, 0.20, 0.15, 0.3, 0.6
_W = {}


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _world():
    if "w" not in _W:
        import onnxruntime as ort
        import duo_world as dw
        import kick_mission as km
        import play as pl
        with contextlib.redirect_stdout(io.StringIO()):
            w = dw.DuoWorld(2)
        km.apply_calibration("v3")
        _W.update(w=w, km=km, kick=ort.InferenceSession(KICK_R), prec=ort.InferenceSession(PRECISION),
                  drag=pl.BallDrag(w, BALL_DECEL))
    return _W["w"], _W["km"], _W["kick"], _W["prec"], _W["drag"]


def target_for(receiver_xy, ball_xy):
    """T: 0.2 m in front of the receiver toward the ball, at most 0.85 m from the ball (decision 3).
    Returns (T, step_up_m): how far the receiver must walk to stand 0.2 m behind T."""
    to_ball = ball_xy - receiver_xy
    u = to_ball / max(float(np.linalg.norm(to_ball)), 1e-9)
    T = receiver_xy + u * TARGET_AHEAD
    if float(np.linalg.norm(T - ball_xy)) > TARGET_MAX_FROM_BALL:
        T = ball_xy - u * TARGET_MAX_FROM_BALL
    P = T - u * TARGET_AHEAD                       # receiver's trunk spot: 0.2 m behind T, seen from the ball
    return T, float(np.linalg.norm(P - receiver_xy))


def lineup_point(km, ball_xy, T):
    """km.Mission's first waypoint for a kick from ball_xy toward T: stance (ball at the Aligner's trained offset when
    facing the AIM heading = kick heading + KICK_AIM_OFFSET) minus LINE_UP_M along the aim line."""
    kh = math.atan2(T[1] - ball_xy[1], T[0] - ball_xy[0]) + km.KICK_AIM_OFFSET[FOOT]
    c, s = math.cos(kh), math.sin(kh)
    ox, oy = km.Aligner(FOOT).target
    stance = np.asarray(ball_xy) - np.array([c * ox - s * oy, s * ox + c * oy])
    return stance - km.LINE_UP_M * np.array([c, s]), kh


def reposition_twist(body, T, ball_from):
    """After the strike: walk the receiver's trunk to P = just behind T (0.2 m, seen from the ball), face the ball."""
    e_dir = (T - ball_from) / max(float(np.linalg.norm(T - ball_from)), 1e-9)
    return goto_twist(body, T + e_dir * TARGET_AHEAD, ball_from)


def goto_twist(body, P, face_xy):
    """Body-frame walk to trunk position P while turning to face face_xy (floors: 0.125 m/s, 0.3 rad/s)."""
    (x, y, yaw), _, _ = body.pose()
    face = math.atan2(face_xy[1] - y, face_xy[0] - x)
    ex, ey = P[0] - x, P[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    bx, by = c * ex + s * ey, -s * ex + c * ey
    eh = _wrap(face - yaw)
    if math.hypot(bx, by) < 0.04 and abs(eh) < 0.15:
        return (0.0, 0.0, 0.0), True
    vx = 0.0 if abs(bx) < 0.03 else math.copysign(min(max(abs(bx) * 1.5, WALK_MIN), WALK_MAX), bx)
    vy = 0.0 if abs(by) < 0.03 else math.copysign(min(max(abs(by) * 1.5, 0.10), LAT_MAX), by)
    wz = 0.0 if abs(eh) < 0.15 else math.copysign(min(max(abs(eh) * 1.5, TURN_MIN), TURN_MAX), eh)
    return (vx, vy, wz), False


class Chain:
    """One episode: chains of alternating passes until success (10 good kicks) or the 180 s cap."""

    def __init__(self, D, ep, viewer=None):
        self.w, self.km, self.kick_sess, self.prec, self.drag = _world()
        self.D, self.ep, self.viewer = D, ep, viewer
        self.rng = np.random.default_rng(50_000 + 997 * ep + int(D * 100))
        self.chains, self.kicks, self.resets = [], [], []
        self.falls = {"d0": 0, "d1": 0}
        self.dd_contact_ticks, self.both_moving_ticks = 0, 0
        self.success_t = None

    # -- episode setup ------------------------------------------------------------------------------------------
    def _new_chain(self, first_kicker, why):
        w, rng = self.w, self.rng
        if why != "start":
            self.resets.append({"t": round(w.t, 2), "why": why})
        sep = self.D + rng.uniform(-SEP_NOISE, SEP_NOISE)
        lat = rng.uniform(-LAT_NOISE, LAT_NOISE)
        psi = rng.uniform(-math.pi, math.pi)
        u = np.array([math.cos(psi), math.sin(psi)])
        n = np.array([-u[1], u[0]])
        mid = rng.uniform(-0.3, 0.3, 2)
        k_xy = np.clip(mid - u * sep / 2, -1.5, 1.5)
        r_xy = np.clip(mid + u * sep / 2 + n * lat, -1.5, 1.5)
        to_r = (r_xy - k_xy) / max(float(np.linalg.norm(r_xy - k_xy)), 1e-9)
        K, R = self.w.bodies[first_kicker], self.w.bodies[1 - first_kicker]
        for b in w.bodies:
            b.policy.ort_session = b.policy.walking_session
            b.policy.head_offset[:] = 0.0
        K.reset(*k_xy, math.atan2(to_r[1], to_r[0]) + rng.uniform(-HEAD_NOISE, HEAD_NOISE))
        R.reset(*r_xy, math.atan2(-to_r[1], -to_r[0]) + rng.uniform(-HEAD_NOISE, HEAD_NOISE))
        # ball placed so the kicker stands at the mission's line-up point for a kick toward T (+-3 cm noise)
        ball = k_xy + to_r * 0.49
        for _ in range(3):
            T0, _ = target_for(r_xy, ball)
            lu, _ = lineup_point(self.km, ball, T0)
            ball = ball + (k_xy - lu)
        w.place_ball(*(ball + rng.uniform(-BALL_NOISE, BALL_NOISE, 2)))
        for b in w.bodies:
            self.km.set_feet(b, FOOT)
        self.chain = {"start_t": round(w.t, 2), "first_kicker": f"d{first_kicker}",
                      "spawn_sep": round(float(np.linalg.norm(r_xy - k_xy)), 3), "good_kicks": 0, "break": None}
        self.missions = {0: None, 1: None}
        self.fallen = {0: False, 1: False}
        self.S = np.array(r_xy)
        self._start_turn(first_kicker, clock_start=w.t)

    def _start_turn(self, owner, clock_start):
        """Plan the owner's kick toward the receiver's SUPPORT spot self.S (where it is, or is walking to)."""
        w = self.w
        self.owner = owner
        K, R = w.bodies[owner], w.bodies[1 - owner]
        bxy, _ = w.ball()
        self.T_plan, step_up = target_for(self.S, bxy)
        self.R_at_plan = np.array(self.S)
        kh = math.atan2(self.T_plan[1] - bxy[1], self.T_plan[0] - bxy[0])
        from goto_point import RunLog
        K.policy.ort_session = K.policy.walking_session
        K.policy.head_offset[:] = 0.0
        self.missions[owner] = self.km.Mission(K, self.kick_sess, kh, RunLog(echo=False), foot=FOOT, precision_session=self.prec)
        self.phase, self.clock_start = "KICK", clock_start
        prev = self.kick if isinstance(getattr(self, "kick", None), dict) and self.kick.get("kicker") == f"d{owner}" \
            and "outcome" not in self.kick else {}
        self.kick = {**prev, "kicker": f"d{owner}", "clock_start": round(clock_start, 2),
                     "target_from_ball": round(float(np.linalg.norm(self.T_plan - bxy)), 3), "receiver_step_up_m": round(step_up, 3)}
        self.strike_t = self.entry = None
        self.rest_ticks = 0

    def _break(self, why):
        self.chain["break"] = why
        self.chain["end_t"] = round(self.w.t, 2)
        if self.kick is not None and "outcome" not in self.kick:
            self.kick["outcome"] = why
            self.kicks.append(self.kick)
        self.chains.append(self.chain)
        self.kick = None

    # -- one control tick ---------------------------------------------------------------------------------------
    def tick(self):
        w = self.w
        owner, recv = self.owner, 1 - self.owner
        K, R = w.bodies[owner], w.bodies[recv]
        tw = {0: (0.0, 0.0, 0.0), 1: (0.0, 0.0, 0.0)}
        hold = {0: False, 1: False}
        for i, m in self.missions.items():
            if m is None or m.state in ("DONE", "OVER"):
                continue
            if i != owner and m.state != "KICK":    # an earlier kicker past its kick hold: release it (walking
                self.missions[i] = None             # session is back) so it can take its support spot
                continue
            tw[i] = m.tick()
            hold[i] = i != owner                    # still in its kick hold: the kick policy has it, no commands
        bxy, bv = w.ball()
        bspeed = float(np.linalg.norm(bv))
        if self.phase in ("SETTLE_BALL", "BACKOFF"):    # ball arrived: support duck backs to its spot, ball settles
            if not hold[recv]:
                tw[recv], _ = goto_twist(R, self.S, bxy)
            (kx, ky, kyaw), _, _ = K.pose()
            gap = math.hypot(bxy[0] - kx, bxy[1] - ky)
            if self.phase == "BACKOFF":
                face = math.atan2(bxy[1] - ky, bxy[0] - kx)
                eh = _wrap(face - kyaw)
                wz = 0.0 if abs(eh) < 0.15 else math.copysign(min(max(abs(eh) * 1.5, TURN_MIN), TURN_MAX), eh)
                tw[owner] = (-BACKOFF_V, 0.0, wz)
                if gap >= BACKOFF_CLEAR or w.t - self.backoff_t0 >= BACKOFF_MAX_S:
                    self.kick["backoff_s"] = round(w.t - self.backoff_t0, 2)
                    self.phase, self.settle_ticks = "SETTLE_BALL", 0
            elif gap < BACKOFF_NEAR and bspeed < BACKOFF_START_V and "backoff_s" not in self.kick:
                self.phase, self.backoff_t0 = "BACKOFF", w.t   # ball held at the owner's feet: back off now
                self.kick["ball_gap_at_rest_m"] = round(gap, 3)
                self.kick["backoff_start_s"] = round(w.t - self.clock_start, 2)
            else:
                self.settle_ticks = self.settle_ticks + 1 if bspeed < SETTLE_V else 0
                if self.settle_ticks * 0.02 >= SETTLE_HOLD_S or w.t - self.clock_start >= SETTLE_MAX_S:
                    self.kick["settle_s"] = round(w.t - self.clock_start, 2)
                    T0, _ = target_for(self.S, bxy)
                    self.lineup, _ = lineup_point(self.km, bxy, T0)
                    self.phase, self.lineup_t0 = "LINEUP", w.t
            if self.phase != "KICK" and w.t - self.clock_start > CLOCK_S:
                return self._break("timeout")
        if self.phase == "LINEUP":                      # owner walks (mostly backward) to the mission's line-up point
            if not hold[recv]:
                tw[recv], _ = goto_twist(R, self.S, bxy)
            twk, done = goto_twist(K, self.lineup, bxy)
            tw[owner] = twk
            if done or w.t - self.lineup_t0 >= LINEUP_MAX_S:
                self.kick["lineup_s"] = round(w.t - self.lineup_t0, 2)
                self._start_turn(owner, clock_start=self.clock_start)
                tw[owner] = (0.0, 0.0, 0.0)
            elif w.t - self.clock_start > CLOCK_S:
                return self._break("timeout")
        elif self.phase == "KICK" and self.strike_t is None and not hold[recv]:
            tw[recv], _ = goto_twist(R, self.S, bxy)    # still walking to the support spot (T is planned from it)
        if self.phase == "KICK":
            m = self.missions[owner]
            if self.strike_t is None and m.state in ("KICK", "SETTLE") and bspeed > 0.05:
                self.strike_t, self.strike_ball = w.t, bxy.copy()
                self.T = self.T_plan                      # fixed at strike (receiver has not moved before it)
                off = float(np.linalg.norm(np.array(R.pose()[0][:2]) - self.R_at_plan))
                self.kick.update(strike_t=round(w.t, 2), clock_used_s=round(w.t - self.clock_start, 2),
                                 receiver_off_support_at_strike_mm=round(off * 1000, 1))
                self.phase = "FLIGHT"
            elif w.t - self.clock_start > CLOCK_S:
                return self._break("timeout")
            elif m.state in ("DONE", "OVER") and self.strike_t is None:
                return self._break("mission_abort:" + str(m.result.get("aborted", m.result.get("precise_fail", "no_kick"))))
        if self.phase == "FLIGHT":
            twr, _ = reposition_twist(R, self.T, self.strike_ball)
            tw[recv] = twr
            d = float(np.linalg.norm(bxy - self.T))
            ft = w.t - self.strike_t
            if self.entry is None and d <= ZONE_R:
                self.entry = (ft, bspeed)
                self.kick.update(entry_after_strike_s=round(ft, 2), entry_speed=round(bspeed, 3))
                if bspeed > SPEED_CAP:
                    return self._break("bad_arrival:too_fast")
                self.kick["outcome"] = "good"
                self.kicks.append(self.kick)
                self.chain["good_kicks"] += 1
                if self.chain["good_kicks"] >= CHAIN_GOAL:
                    self.chain["break"], self.chain["end_t"] = "SUCCESS", round(w.t, 2)
                    self.chains.append(self.chain)
                    self.success_t = w.t
                    return "success"
                # possession -> the receiver; the duck that just kicked takes the SUPPORT spot: the battery's
                # separation D from the new owner, on their current line (kick walk-ups otherwise shrink it)
                self.missions[recv] = None
                (ox, oy, _), _, _ = R.pose()
                (px, py, _), _, _ = K.pose()
                u = np.array([px - ox, py - oy])
                u = u / max(float(np.linalg.norm(u)), 1e-9)
                self.S = np.clip(np.array([ox, oy]) + u * self.D, -SUPPORT_FIELD, SUPPORT_FIELD)
                self.owner, self.phase, self.clock_start, self.settle_ticks = recv, "SETTLE_BALL", w.t, 0
                self.kick = {"kicker": f"d{recv}", "clock_start": round(w.t, 2)}
                return None
            self.rest_ticks = self.rest_ticks + 1 if bspeed < REST_V else 0
            if ft > 1.0 and self.rest_ticks * 0.02 >= REST_HOLD_S:
                self.kick.update(rest_from_target_mm=round(d * 1000, 1))
                return self._break("bad_arrival:rest_outside_zone")
            if ft > FLIGHT_MAX_S:
                return self._break("bad_arrival:never_entered")
        if abs(bxy[0]) > FIELD or abs(bxy[1]) > FIELD:
            return self._break("ball_out")
        for i, b in enumerate(w.bodies):
            b.set_twist(tw[i])
        self.both_moving_ticks += int(all(any(abs(v) > 1e-9 for v in tw[i]) for i in (0, 1)))
        self.drag.apply()
        w.step()
        # contacts: wrong duck / duck-duck
        for c in range(w.data.ncon):
            con = w.data.contact[c]
            g = {int(con.geom1), int(con.geom2)}
            if g & K.geoms and g & R.geoms:
                self.dd_contact_ticks += 1
            if w.ball_geom in g:
                if self.phase == "KICK" and g & R.geoms:
                    return self._break("wrong_duck:receiver_touched_before_strike")
                if self.phase == "FLIGHT" and g & K.geoms and w.t - self.strike_t > 1.0:
                    return self._break("wrong_duck:kicker_touched_after_strike")
        for i, b in enumerate(w.bodies):
            _, tilt, z = b.pose()
            if (tilt > FALL_TILT or z < FALL_Z) and not self.fallen[i]:
                self.fallen[i] = True
                self.falls[f"d{i}"] += 1
                return self._break(f"fall:d{i}")
        return None

    def run(self):
        w = self.w
        w.reset_clock()
        first = self.ep % 2
        self._new_chain(first, "start")
        n_chain = 0
        while w.t < EPISODE_CAP_S:
            r = self.tick()
            if self.viewer is not None:
                self.viewer(self)
            if r == "success":
                break
            if self.kick is None:                       # a chain broke: teleport reset -> a new chain
                n_chain += 1
                if EPISODE_CAP_S - w.t < 20.0:          # not enough time left for a fresh chain to be judged
                    break
                self._new_chain((first + n_chain) % 2, self.chains[-1]["break"])
        if self.success_t is None and self.chain not in self.chains:   # the chain still running at the cap
            self.chain["break"], self.chain["end_t"] = "episode_cap", round(w.t, 2)
            self.chains.append(self.chain)
            if self.kick is not None:
                self.kick["outcome"] = "episode_cap"
                self.kicks.append(self.kick)
        return {"D": self.D, "ep": self.ep, "first_kicker": f"d{self.ep % 2}", "success": self.success_t is not None,
                "success_t": None if self.success_t is None else round(self.success_t, 1), "t_end": round(w.t, 1),
                "chains": self.chains, "kicks": self.kicks, "resets": self.resets, "falls": self.falls,
                "duck_duck_contact_ticks": self.dd_contact_ticks, "both_moving_s": round(self.both_moving_ticks * 0.02, 1)}


def run(job):
    D, ep = job
    return Chain(D, ep).run()


def summarize(rows, D):
    med = lambda v: float(np.median(v)) if len(v) else float("nan")
    L = []
    ok = sum(r["success"] for r in rows)
    chains = [c for r in rows for c in r["chains"]]
    lens = [c["good_kicks"] for c in chains]
    kicks = [k for r in rows for k in r["kicks"]]
    good = [k for k in kicks if k.get("outcome") == "good"]
    L.append(f"== {D} m battery: {len(rows)} episodes (first kicker d0/d1 {sum(r['first_kicker'] == 'd0' for r in rows)}/"
             f"{sum(r['first_kicker'] == 'd1' for r in rows)})")
    L.append(f"  BAR (Dillon): a chain of 10 good alternating kicks (5 full round trips) in >= 3 of 10 episodes -> "
             f"{ok}/{len(rows)} episodes -> {'MET' if ok >= 3 else 'NOT MET'}")
    L.append(f"  chain length in good kicks: median {med(lens):.1f}, distribution {sorted(lens)} ({len(chains)} chains)")
    L.append(f"  per-episode best chain: {[max(c['good_kicks'] for c in r['chains']) for r in rows]}; "
             f"success times (s): {[r['success_t'] for r in rows if r['success']]}")
    struck = [k for k in kicks if "strike_t" in k]
    L.append(f"  kicks: {len(kicks)} attempted, {len(struck)} struck, {len(good)} good arrivals -> per-kick good-arrival rate "
             f"{len(good)}/{len(struck)} of struck ({100 * len(good) / max(len(struck), 1):.0f} %)")
    ent = [k for k in struck if "entry_speed" in k]
    L.append(f"  arrival: zone entered {len(ent)}/{len(struck)}; entry speed median {med([k['entry_speed'] for k in ent]):.3f}, max "
             f"{max([k['entry_speed'] for k in ent], default=float('nan')):.3f} m/s; entry after strike median "
             f"{med([k['entry_after_strike_s'] for k in ent]):.1f} s")
    L.append(f"  time per good pass (clock start -> zone entry): median "
             f"{med([k['strike_t'] - k['clock_start'] + k['entry_after_strike_s'] for k in good]):.1f} s; clock used to strike "
             f"median {med([k['clock_used_s'] for k in struck]):.1f} s, max {max([k['clock_used_s'] for k in struck], default=float('nan')):.1f} s")
    planned = [k for k in kicks if "target_from_ball" in k]
    L.append(f"  target from ball median {med([k['target_from_ball'] for k in planned]):.2f} m; receiver step-up after strike median "
             f"{med([k['receiver_step_up_m'] for k in planned]):.2f} m; receiver off its support spot at strike median "
             f"{med([k['receiver_off_support_at_strike_mm'] for k in struck]):.0f} mm, max "
             f"{max([k['receiver_off_support_at_strike_mm'] for k in struck], default=float('nan')):.0f} mm; ball settle "
             f"median {med([k['settle_s'] for k in kicks if 'settle_s' in k]):.1f} s")
    causes = {}
    for c in chains:
        causes[c["break"]] = causes.get(c["break"], 0) + 1
    L.append(f"  chain ends: {dict(sorted(causes.items(), key=lambda kv: -kv[1]))}")
    L.append(f"  resets (teleports, each starts a new chain): {sum(len(r['resets']) for r in rows)}")
    L.append(f"  falls: d0 {sum(r['falls']['d0'] for r in rows)}, d1 {sum(r['falls']['d1'] for r in rows)}; duck-duck contact "
             f"episodes {sum(r['duck_duck_contact_ticks'] > 0 for r in rows)} (ticks {sum(r['duck_duck_contact_ticks'] for r in rows)}); "
             f"both ducks commanded at once median {med([r['both_moving_s'] for r in rows]):.1f} s/episode")
    for r in rows:
        L.append(f"    ep {r['ep']:2d} first {r['first_kicker']}: {'SUCCESS at %.0f s' % r['success_t'] if r['success'] else 'no 10-chain'}; "
                 f"chains {[c['good_kicks'] for c in r['chains']]} ends {[c['break'] for c in r['chains']]}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", type=float, required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--seed-ep", type=int, default=0)
    ap.add_argument("--target-cap", type=float, default=0.85, help="max target distance from the ball (m)")
    ap.add_argument("--seed-base", type=int, default=100,
                    help="first episode seed; episodes 0-3 were used to develop the supervisor, so scoring starts at 100")
    a = ap.parse_args()
    global TARGET_MAX_FROM_BALL
    os.environ["RUNG8_TARGET_CAP"] = str(a.target_cap)
    TARGET_MAX_FROM_BALL = a.target_cap
    if a.viewer:
        return run_viewer(a)
    out = a.out or os.path.join(REPO, "logs/evals/rung8_2026-12-12", f"stage1_chain_{a.dist:.1f}m"
                                + ("" if a.target_cap == 0.85 else f"_cap{a.target_cap:.2f}"))
    jobs = [(a.dist, a.seed_base + ep) for ep in range(a.episodes)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(run, jobs, timeout=7200))
    lines = [f"Rung 8 Stage 1 SCORED chain battery, {a.dist} m: two clones, frozen stack (VelStand 4250 + neck clip, "
             f"PrecisionStep v2, BallKick v3 right --calib v3), GT, ball drag 0.03 m/s^2, CPU MuJoCo + BAM",
             f"  zone r {ZONE_R * 1000:.0f} mm around T (0.2 m in front of the receiver, <= {TARGET_MAX_FROM_BALL:.2f} m from the ball, fixed at strike); "
             f"cap {SPEED_CAP} m/s at entry; clock {CLOCK_S:.0f} s from entry; episode cap {EPISODE_CAP_S:.0f} s; "
             f"randomized sep +-{SEP_NOISE}, lateral +-{LAT_NOISE} m, headings +-{math.degrees(HEAD_NOISE):.0f} deg "
             f"({time.time() - t0:.0f} s wall)",
             f"  episode seeds {a.seed_base}..{a.seed_base + a.episodes - 1} (supervisor developed on seeds 0-3, not scored)", ""] + summarize(rows, a.dist)
    print("\n".join(lines))
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "CHAIN.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(rows, open(os.path.join(out, "chain.json"), "w"), indent=1, default=str)


def run_viewer(a):
    import mujoco
    import mujoco.viewer
    c = Chain(a.dist, a.seed_ep)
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
            v.cam.lookat[:] = [*np.mean([b.pose()[0][:2] for b in w.bodies], axis=0), 0.05]
            v.user_scn.ngeom = 0
            T = getattr(ch, "T", None) if ch.phase == "FLIGHT" else getattr(ch, "T_plan", None)
            if T is not None:
                disc(v.user_scn, T, (0.1, 0.9, 0.2, 0.6), ZONE_R)
            good = sum(k.get("outcome") == "good" for k in ch.kicks)
            v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                         f"{a.dist} m  t {w.t:5.1f}s  owner d{ch.owner}  {ch.phase}  chain {ch.chain['good_kicks']}/10  "
                         f"good kicks {good}  resets {len(ch.resets)}", ""))
            v.sync()
            dt = 0.02 - (time.time() - state["last"])
            if dt > 0:
                time.sleep(dt)
            state["last"] = time.time()

        c.viewer = draw
        r = c.run()
    print(json.dumps({k: r[k] for k in ("success", "success_t", "t_end", "resets", "falls")}, default=str))
    print("chains:", [(ch["good_kicks"], ch["break"]) for ch in r["chains"]])


if __name__ == "__main__":
    main()
