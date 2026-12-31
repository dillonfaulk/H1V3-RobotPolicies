"""BallKick mission: go to the ball, line up, swap in the kick policy, kick, swap back.

Run from the microduck_rl repo root:
  uv run python scripts/kick_mission.py <velstand.onnx> <kick_right.onnx> [--runs 5]
  uv run python scripts/kick_mission.py <velstand.onnx> <kick_right.onnx> --viewer [--ball 1.2,0.3 --kick-heading 30]

Phases (one control loop at 50 Hz, VelStand driving except during KICK):
  NAVIGATE  go-to-point supervisor (scripts/goto_supervisor.py, unchanged) to a
            point on the kick line behind the stance spot, via a side detour if
            the straight path would cross the ball.
  ALIGN     pulse-and-settle fine alignment until the ball sits at the kick
            policy's trained offset in the duck's yaw frame (0.09, -0.042)
            within +-ALIGN_TOL and the heading is within ALIGN_HEADING_TOL of
            the kick direction. Measured round-3 pulse responses (from rest,
            settled): pivot 0.8 rad/s ~0.8 deg/tick with ~no translation;
            strafe 0.15 m/s x5 ticks ~ +23 mm left / -11 mm right; forward
            0.2 m/s <= 10 ticks shuffles 3-4 mm, 15 ticks is one ~38 mm step;
            backward barely moves (-7 mm at 20 ticks).
  KICK      hard ONNX swap to the kick policy (same 61-D buffer, all-zero
            command as in kick training), held KICK_HOLD_S, then swap back.
  SETTLE    VelStand, zero twist. A fall here gets the go-to-point fall rule:
            zero twist until upright 1 s.
With --precision <onnx> the final approach is the PrecisionStep policy instead:
  PRECISE_PIVOT  VelStand pivots onto the kick line (|heading err| < 8 deg; the
                 step policy trained on +-15 deg).
  PRECISE        hard swap to the step policy; the 3 twist slots carry the
                 remaining offset to the stance pose [dx, dy, dyaw] in the trunk
                 yaw frame (option A). On target (+-12 mm, 3 deg) and still for
                 0.5 s -> KICK directly.
  The pulse ALIGN stays as the FALLBACK: a 6 s timeout or a fall in PRECISE swaps
  VelStand back in and hands over to it; a bumped ball re-enters PRECISE at most
  twice. Every mission records its approach_mode.
ALIGN uses its own clamps (|vx| <= 0.2, |vy| <= 0.15, pulses <= 20 ticks, only
within ALIGN_ZONE_M of the stance): go-to-point's forward-only / no-strafe
clamps can't place the duck to +-15 mm.
"""
import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import infer_policy as ip  # noqa: E402
from goto_point import CONTROL_DT, RunLog  # noqa: E402
from goto_supervisor import GotoConfig, GotoSupervisor, wrap_angle  # noqa: E402
from kick_battery import BALL_OFFSET_ABS_Y, BALL_OFFSET_X, SCENES, KickSim  # noqa: E402
from soccer_referee import Goal, GoalReferee  # noqa: E402

# Shipped VelStand (2026-11-23): HeadJamRecover 4250. Used when the velstand positional is left out.
# infer_policy turns the neck clip on for it automatically (file name contains "headjam").
DEFAULT_VELSTAND = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx")
ROUND3_VELSTAND = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs/rsl_rl/velstand/2026-11-03_10-56-19_round3/velstand_round3_model_3999.onnx")
from truth_guard import TruthGuard  # noqa: E402
from pose_provider import ODOM_CALIBS, STALE_S, GroundTruthBall, GroundTruthProvider, make_provider, pose_error  # noqa: E402

# Rung 6 Stage 2: the supervisor reads pose and ball only through providers (pose_provider.py);
# ground truth is the scoring reference (referee, ball_travel, peak, falls in KICK/SETTLE). While
# the pose is ABSENT (older than STALE_S) the duck holds still (zero twist, no guessed motion) and
# picks up where it was when the pose comes back; absent for longer than this ends the mission
# cleanly as aborted "pose_lost".
POSE_LOST_ABORT_S = 5.0

# GoalKick v0 (rung 5, Option A: frozen policies, the goal is a mission feature). With
# --goal-dist D a goal (scene_allcollisions_ball_goal.xml, 210 mm opening) stands D m past
# the ball on the kick line; the duck kicks along the ball->goal line with the per-foot
# --calib aim, and soccer_referee.GoalReferee scores goal / post / miss / no_cross.
GOAL_TIMEOUT_S = 10.0   # from the kick swap-in; the frictionless ball rolls ~0.17-0.25 m/s after a kick
GOAL_APPROACH_DEG = (0, 45, -45, 90, -90)   # duck walk-in vs ball->goal line; never from behind the goal

ARENA = (-2.5, 2.5, -2.5, 2.5)
PRE_STANCE_M = 0.12        # approach point this far behind the stance spot, on the kick line
LINE_UP_M = 0.40           # a second waypoint further back, so the last leg runs down the kick line
DETOUR_CLEAR_M = 0.25      # straight path closer than this to the ball -> side detour
# near-post aim (NP1-NP3, 2026-11-22). Switched on per PlayConfig (np_aim / np_setup / np_line); off = unchanged.
NP_BALL_R = 0.035          # ball radius
NP_POST_Y = 0.115          # goal post centres: +-115 mm from the goal-line centre (inner edges at 105 mm)
NP_CLEAN_M = 0.070         # the clean window: a ball centre within +-70 mm of the centre passes both posts
NP_ZONE_M = 0.5            # "near-post": the ball within this of a post of the attacked goal (the split's bin)
NP_STANCE_CLEAR_M = 0.25   # the kick stance closer than this to a goal post = a likely misfire (split: all were)
NP_SPOT_M = 0.5            # the setup tap's shooting spot: this far out from the goal centre
ALIGN_ZONE_M = 0.30        # ALIGN clamps only apply this close to the stance spot
ALIGN_TOL = 0.012          # m, lateral: inside the kick policy's +-15 mm training noise
ALIGN_X_WINDOW = (-0.020, 0.012)  # m, along the kick line (+ = ball farther than nominal), see Aligner.pulse
BALL_WAIT_S = 6.0          # max wait for a bumped ball to stop (the sim ball has ~no rolling resistance)
APPROACH_FROM = 0.06       # m of along-line error above which ALIGN walks in continuously
APPROACH_STOP = 0.012      # cut the walk here (trunk-relative); it lands ~0-20 mm further on
STEP_MIN = 0.045           # a 15-tick step's swing reaches the ball from closer than this (it kicked it 0.2-1.9 m)
MAX_BACKOFFS = 2          # then correct in place rather than loop
BACKOFF_TO = 0.08          # backing up (continuous, it works; short back pulses don't) until this far out
ALIGN_HEADING_TOL = math.radians(3)
ALIGN_SETTLE_TICKS = 40    # 0.8 s standing between pulses
ALIGN_MAX_PULSES = 40
SQUARE_TOL = float(os.environ.get("KICK_SQUARE_TOL", "0.015"))  # kicking-foot x vs HOME before a swap-in
SUPPORT_TOL = float(os.environ.get("KICK_SUPPORT_TOL", "0.012"))  # support-foot x vs HOME
SQUARE_MAX = 3
# Squaring move: strafe left 5 ticks then right 10 (settling between). Branched from the
# real staggered stances of failed missions, it brought the support foot to within
# 1.3 mm of HOME and the kicking foot to 7-8 mm in all three; back 20 only fixed a
# kicking foot that was behind, pivot pairs barely changed the stance, and 12-tick
# forward pulses knocked the ball. It shifts the duck ~3 cm sideways, which the
# lateral pulses then take back out.
SQUARE_MOVE = [((0.0, 0.15, 0.0), 5), ((0.0, -0.15, 0.0), 10)]
KICK_HOLD_S = 2.0
SETTLE_S = 2.0
# Precision-step final approach (--precision <onnx>; Mjlab-PrecisionStep-Flat-MicroDuck).
# The pulse aligner above stays as the FALLBACK: a precision timeout, a fall, or
# too many re-entries hands the last stretch back to it.
PRECISE_PIVOT_TOL = math.radians(8)   # VelStand pivots first: the step policy trained on +-15 deg
PRECISE_PIVOT_MAX_S = 5.0
PRECISE_STILL_V = 0.02                # m/s trunk speed counted as "stopped"
PRECISE_HOLD_TICKS = 25               # 0.5 s on target and still -> kick
PRECISE_TIMEOUT_S = 6.0               # = the training episode length
PRECISE_MAX_ENTRIES = 2               # (re-)entries after a ball bump, then pulses
PRECISE_MAX_R = 0.25                  # offset clipped to the training range
# Camera channel (rung 6 Stage 3). Head pose is a VelStand command (trained to +-1.1 rad pitch).
# Measured (face-board-v1, standing): head neutral sees the ball from ~0.4 m out; head pitch +1.1
# points the camera 53 deg down and sees 0.15-0.30 m at 1-3.5 mm ray->plane error, which covers
# the pre-stance point (ball ~0.21 m ahead).
LOOK_HEAD = (0.0, 1.1, 0.0, 0.0)      # neck_pitch, head_pitch, head_yaw, head_roll
LOOK_SETTLE_S = 0.8                   # head down, wait for it to arrive and the trunk to settle
LOOK_N, LOOK_SPACING_S = 3, 0.1       # looks per re-observe, averaged
LOOK_RESTORE_S = 0.6                  # head back to neutral before the step policy engages
RESCAN_HEAD_YAWS = (0.0, 0.5, -0.5)   # re-scan: look again, then left, then right
RESCAN_MAX = 3
SCAN_WZ, SCAN_MAX_S = 0.6, 15.0       # no ball at start: turn in place looking for it
# SCAN clearance (play, 4 m field, 2026-11-22; see Mission._scan_clearance): back off a map post before pivoting
SCAN_CLEAR_M, SCAN_CLEAR_EXIT_M = 0.18, 0.22   # estimated trunk to post surface; contacts all started < 0.115 m
SCAN_CLEAR_SPEED, SCAN_CLEAR_VY = 0.15, 0.10   # body-frame back-off twist (m/s)
SCAN_CLEAR_MAX_S, SCAN_CLEAR_MAX = 4.0, 2      # per back-off; per SCAN entry
# --pose mapd: a mission opens with autod's survey ("stand still and sweep the head side to side: a
# wide look at this place, for the map"), so mapd's first keyframe is a wide view the later stops can
# be matched against. mapd needs settle_s = 0.4 s of stillness to open a keyframe.
SURVEY_HEAD_YAWS = (0.0, 0.6, -0.6, 0.0)
SURVEY_STEP_S = 0.6
# Rung 6 Stage 4 (goal perception): the kick heading is ball -> the camera-measured goal centre. The
# goal is looked at with the head NEUTRAL (the head-down ball look cannot see it): during SCAN until
# both ball and goal are known, and again at the pre-stance point before the ball look. Not seen at
# the pre-stance point = head-yaw sweep (GOAL_HEAD_YAWS), then abort goal_not_found: a kick on a
# stale or absent goal estimate is a blind kick, never taken.
GOAL_SETTLE_S = 0.4
GOAL_HEAD_YAWS = (0.0, 0.5, -0.5)
CAM_REBASE_TOL = 0.06                 # a re-look within this of the held estimate is drift, not a bump
CAM_BALL_SPEED_TOL = 0.05             # m/s from successive looks (noise ~2 mm per 0.1-0.2 s)
PRECISE_MAX_YAW = math.radians(15)
# Calibration (2026-11-11, model_3999, seeds 0+1, 60 missions): the step policy parks the
# trunk on target but the feet end ~5 mm behind HOME, so measured from the kicking foot the
# ball sat +10.2 mm (median; 0.3-14.2) farther than the kick trained on and rolled a median
# 1.01 m (the pulse aligner, which parks at +0.7 mm, rolls 1.22 m). The stance target handed
# to the step policy moves this far forward along the kick line. Precision path only: the
# pulse fallback keeps its own (foot-relative) target.
# Per kicking foot: each foot's kick checkpoint is its own measurement.
# LEFT (2026-11-12, BallKick left ts0.25 model_1250, seeds 0+1, 60 missions): 0 by decision.
# Unshifted, the ball sits +9.4 mm far of the kick spot but already rolls 1.19 m (60/60,
# 0 bumps). +9 mm was tested and REJECTED: 2/60 bumps, the step policy's stepping foot clipped
# the ball during PRECISE (PrecisionStep trained with the ball on the right side only).
#
# Calibrations are properties of a kick CHECKPOINT, so each kick generation has its own table
# (--calib v1|v2, default v1). Env vars still override any table value.
# v2 (BallKick v2, 2026-11-13, through PrecisionStep v2 model_2500, seeds 0+1, 60 missions):
#   RIGHT (ball_kick_v2_right model_1250): stance 0 by decision (Dillon). Unshifted the ball sits
#   +7.4 mm far; +7 mm put it on the spot and rolled 0.87 -> 0.99 m but raised the peak ball speed
#   0.37 -> 0.41 m/s (31/60 over 0.40), against v2's overshoot goal. Drift at 0 mm: +6.7 deg
#   median (std 3.1, flat across distance: +6.8/+6.8/+6.3) -> aim -6.7 -> -0.1 deg median.
#   LEFT (ball_kick_v2_left model_500): stance 0 by decision (Dillon). Unshifted the ball sits
#   +10.5 mm far; +9 mm (bump-free under PrecisionStep v2) tightened the spread (std 2.4 -> 1.8)
#   and rolled 0.81 -> 1.00 m but raised the peak 0.365 -> 0.44 m/s (57/60 over 0.40). Drift at
#   0 mm: -12.2 deg (RIGHT; std 2.8, flat: -12.8/-12.2/-11.3) -> aim +12.2 -> -0.1 deg median.
CALIBRATIONS = {  # (stance shift m, aim offset deg) per kicking foot
    "v1": {"right": (0.010, -17.9), "left": (0.0, 11.2)},
    "v2": {"right": (0.0, -6.7), "left": (0.0, 12.2)},
    # v3 (2026-11-22): right = BallKick v3 right fine-tune model_1875 (uncal drift +4.3 deg, flat; stance 0);
    # left unchanged = BallKick v2 left model_500's v2 calibration (v3 is right-foot only)
    "v3": {"right": (0.0, -4.3), "left": (0.0, 12.2)},
    # armB (2026-12-29): right = arm B (BallKick v3 recipe, target 0.50 m/s) model_2624: uncal drift +2.3 deg on
    # VelStand 4250 (logs/evals/ballkick/armB_t050_eval_2026-12-29/STAGE1.txt) -> aim -2.3, stance 0;
    # left unchanged = BallKick v2 left model_500 (arm B is right-foot only)
    "armB": {"right": (0.0, -2.3), "left": (0.0, 12.2)},
}
# Kick GEARS (Dillon 2026-12-30, H1V3-MSG-71): soft = BallKick v3 right (passes), hard = arm B 2624 (shots).
# Right foot. A mission takes a gear's calibration per mission (Mission(..., calib=...)), so both gears can run in
# one world without touching the module-wide calibration that apply_calibration sets.
KICK_GEARS = {
    "soft": {"onnx": "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/ballkick_v3_right_model_1875.onnx",
             "calib": "v3"},
    "hard": {"onnx": "logs/rsl_rl/ball_kick_v3_right/2026-12-29_19-21-30_armB_t050/armB_t050_model_2624.onnx",
             "calib": "armB"},
}
GEAR_FOR_KICK = {"pass": "soft", "shot": "hard"}   # the supervisor rule: pass = soft, shot = hard


def gear_for(kind):
    """'pass' -> 'soft' (v3), 'shot' -> 'hard' (arm B)."""
    return GEAR_FOR_KICK[kind]
# EVAL ONLY (BallKick v3 lateral-sensitivity sweep, 2026-11-22): shift the precision stance SIDEWAYS (+ = duck to
# its left, so the ball sits further right of the trained spot). Default 0 = unchanged; no mission/play sets it.
EVAL_LATERAL_SHIFT_M = float(os.environ.get("KICK_LATERAL_SHIFT", "0.0"))
PRECISE_STANCE_SHIFT_M = {"right": float(os.environ.get("KICK_STANCE_SHIFT", "0.010")),
                          "left": float(os.environ.get("KICK_STANCE_SHIFT_LEFT", "0.0"))}
# Aim offset for BallKick v1's (right foot, ts0.25 model_1000) left drift. The duck lines up
# facing kick_heading + KICK_AIM_OFFSET; the ball result is still measured against kick_heading.
# Sign: +yaw is LEFT (CCW, z up), kick_dir_err_deg > 0 means the ball went left, so the offset
# is NEGATIVE (aim right). Calibrated 2026-11-11 against the +10 mm stance above: drift
# +17.9 deg median (std 1.7, IQR 16.5..19.1, flat across ball distance), 60 missions, seeds 0+1.
# LEFT (BallKick left ts0.25 model_1250, 2026-11-12): drifts RIGHT, -11.2 deg median (std 1.3,
# IQR -12.3..-10.3, flat across ball distance) at the unshifted stance, so the offset is
# POSITIVE (aim left). 60 missions, seeds 0+1.
KICK_AIM_OFFSET = {"right": math.radians(float(os.environ.get("KICK_AIM_OFFSET_DEG", "-17.9"))),
                   "left": math.radians(float(os.environ.get("KICK_AIM_OFFSET_DEG_LEFT", "11.2")))}
_CALIB_ENV = {"right": ("KICK_STANCE_SHIFT", "KICK_AIM_OFFSET_DEG"),
              "left": ("KICK_STANCE_SHIFT_LEFT", "KICK_AIM_OFFSET_DEG_LEFT")}


def apply_calibration(calib):
    """Load one kick generation's table into the per-foot dicts (env vars still win)."""
    for foot, (shift, aim) in CALIBRATIONS[calib].items():
        env_s, env_a = _CALIB_ENV[foot]
        PRECISE_STANCE_SHIFT_M[foot] = float(os.environ.get(env_s, shift))
        KICK_AIM_OFFSET[foot] = math.radians(float(os.environ.get(env_a, aim)))


def clamp_align(vx, vy, wz):
    return (min(max(vx, -0.2), 0.2), min(max(vy, -0.15), 0.15), min(max(wz, -1.0), 1.0))


class Aligner:
    """Chooses one pulse at a time from the settled ball-in-duck-frame error."""

    def __init__(self, foot="right"):
        self.target = np.array([BALL_OFFSET_X, -BALL_OFFSET_ABS_Y if foot == "right" else BALL_OFFSET_ABS_Y])
        self.last_axis, self.last_err, self.gain = None, None, 1.0

    def errors(self, pose, ball_xy, kick_heading, foot_local=None, home_foot=None):
        """Ball placement error in the duck's yaw frame (+ ex: ball too far ahead, + ey: too far left).

        With the kicking foot's position (foot_local, and where it sits at HOME), the
        error is measured foot-relative: after walking and pulses the feet can end up
        staggered by 2+ cm, and a trunk-relative fit then misses the kick (measured:
        a 23 mm foot stagger turned an in-tolerance trunk fit into a whiff).
        """
        x, y, yaw = pose
        d = np.asarray(ball_xy) - (x, y)
        c, s = math.cos(yaw), math.sin(yaw)
        local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        if foot_local is not None:
            ex, ey = (local - foot_local) - (self.target - home_foot)
        else:
            ex, ey = local - self.target
        return ex, ey, wrap_angle(yaw - kick_heading), local

    def _escalate(self, axis, err):
        """Pulse length multiplier: grows while the same axis keeps making < 30% progress.

        The measured pulse table is from a square stance; with the feet split a short
        pivot can do nothing at all (seen: 36 identical 4-tick pivots, heading stuck).
        """
        if axis == self.last_axis and abs(err) > 0.7 * abs(self.last_err):
            self.gain = min(self.gain * 1.6, 4.0)
        else:
            self.gain = 1.0
        self.last_axis, self.last_err = axis, err
        return self.gain

    def pulse(self, ex, ey, eh, allow_backoff=True):
        """(twist, ticks, axis) or None when aligned."""
        if allow_backoff and ex < 0.0 and (abs(ey) > 0.020 or abs(eh) > math.radians(15)):
            # Ball already closer than nominal and a big sideways/heading fix to make:
            # the strafe or long pivot sweeps the kicking foot through the ball (5 of 7
            # bumps in 60 missions). Back off and walk in again instead. (Heading only
            # past 15 deg: walk-ins routinely end 8-10 deg off, and backing off for
            # that looped forever.)
            return None, 0, "backoff"
        if abs(eh) > ALIGN_HEADING_TOL:
            g = self._escalate("heading", eh)
            k = int(np.clip(round(g * math.degrees(abs(eh)) / 0.8), 2, 20))
            return (0.0, 0.0, -math.copysign(0.8, eh)), k, "heading"
        if abs(ey) > ALIGN_TOL:
            g = self._escalate("lateral", ey)
            rate = 4.6 if ey > 0 else 2.1  # mm per tick (measured, <= 5 ticks)
            k = int(np.clip(round(g * abs(ey) * 1000 / rate), 2, 10))
            return (0.0, math.copysign(0.15, ey), 0.0), k, "lateral"
        self._escalate("x", ex)
        # Forward is quantized: <= 10 ticks only twists the duck in place, 15 ticks is
        # one step (25-35 mm in the loop, plus a few degrees of yaw the heading pulse
        # then fixes). The x window is lopsided because the kick is (measured,
        # ts0.25 model_1000): a ball up to 30 mm CLOSER than nominal is always kicked,
        # farther than +15 mm it starts to whiff (+20: 7/8, +25: 5/8, +40: 0/8). A
        # step from just past the far edge lands inside, on the close side.
        if ex > STEP_MIN:
            return (0.2, 0.0, 0.0), 15, "step"
        if ex > ALIGN_X_WINDOW[1]:
            return None, 0, "backoff"   # too close to step safely, too far to kick: back off, walk in again
        if ex < ALIGN_X_WINDOW[0]:
            return (-0.2, 0.0, 0.0), 20, "back"     # ~7 mm
        return None


class Mission:
    def __init__(self, sim, kick_session, kick_heading, log, foot="right", precision_session=None, goal=None,
                 pose_src=None, ball_src=None, goal_src=None, estimated_only=False, play=None, survey=True, calib=None):
        """goal: the placed goal (soccer_referee.Goal) for the REFEREE and logs only. goal_src (camera_goal.
        CameraGoal, Stage 4): where the supervisor gets the goal; kick_heading is then ignored (None).
        estimated_only (Stage 4 cutover): refuse any ground-truth source for pose, ball or goal.
        play (continuous play, play.py: PlayConfig): fixed goals on a 6 m field. The goal's FIELD-MAP spot
        (a known constant, like the target assignment) aims "advance kicks" while the goal is beyond the
        camera's range; ball-noise tolerances scale with range; a far bumped ball re-plans; a ball whose
        stance spot is outside the geofence is reported unplayable. None = Stage 4 behaviour, unchanged.
        survey=False skips the --pose mapd opening survey (play surveys once per run, not per kick).
        calib: a CALIBRATIONS name used for THIS mission only (a kick gear's calibration, KICK_GEARS); None = the
        module-wide calibration (apply_calibration / env), exactly as before."""
        if estimated_only:
            from truth_guard import TruthAccess
            names = {"pose": getattr(pose_src, "name", "gt"), "ball": getattr(ball_src, "name", "gt"),
                     "goal": getattr(goal_src, "name", "gt")}
            bad = {k: v for k, v in names.items() if v == "gt"}
            if bad or kick_heading is not None:
                raise TruthAccess(f"estimated-only mission given ground-truth inputs: {bad or 'a kick heading'}")
        self.sim, self.kick_session = sim, kick_session
        self.goal_src = goal_src
        self.pose_src = pose_src if pose_src is not None else GroundTruthProvider(sim)
        self.ball_src = ball_src if ball_src is not None else GroundTruthBall(sim)
        self.estimated = self.pose_src.name != "gt"
        self.pose_lost_t = None
        self.goal = goal              # soccer_referee.Goal, or None for a plain kick mission
        self.referee = None
        self.measured = False
        self.foot = foot
        self.calib = calib
        self._set_heading(kick_heading)
        self.precision_session = precision_session
        self.precise_entries = 0
        self.on_ticks = 0
        self.walk_session = sim.policy.ort_session
        self.log = log
        self.aligner = Aligner(foot)
        self.state = "NAVIGATE"
        self.t_state = sim.t       # (0.0 in every battery: runs start at t = 0; play starts missions later)
        self.pulses = 0
        self.squares = 0
        self.pulse_queue = []
        self.backoffs = 0
        self.pulse_left = 0
        self.settle_left = 0
        self.pulse_twist = (0.0, 0.0, 0.0)
        self.result = {"approach_mode": "precision" if precision_session is not None else "pulse"}
        self.scan_clear = bool(getattr(play, "scan_clear", False))    # SCAN clearance (play, 4 m field)
        self._sc_entry, self._sc_count, self._sc_since = None, 0, None
        self.camera = hasattr(self.ball_src, "look")   # camera ball: scan, 5 Hz looks, re-observe
        self.nav = None
        self.goal_attempt = 0
        self.play, self.aim_mode = play, "camera" if goal_src is not None else "given"
        if self.camera or goal_src is not None:
            sim.policy.head_offset[:] = 0.0
        if getattr(self.pose_src, "name", "") == "mapd" and survey:
            self.state, self.t_state = "SURVEY", sim.t
            log.event({"t": round(sim.t, 3), "event": "SURVEY_START", "head_yaws": list(SURVEY_HEAD_YAWS)})
            return
        self._begin(sim, log)

    def _begin(self, sim, log):
        goal_src = self.goal_src
        if self.camera:
            self.ball_move_tol, self.ball_speed_tol = CAM_REBASE_TOL, CAM_BALL_SPEED_TOL
            self.look_attempt = 0
            self.ball_src.look(sim.t, force=True)
        else:
            self.ball_move_tol, self.ball_speed_tol = 0.01, 0.02
        if goal_src is not None:
            goal_src.look(sim.t)
        b, _ = self.ball_src.get(sim.t)
        if b is None or (goal_src is not None and not goal_src.found):
            self.ball0 = None
            self.state = "SCAN"
            log.event({"t": round(sim.t, 3), "event": "SCAN_START", "for": [w for w, have in (("ball", b is not None),
                       ("goal", goal_src is None or goal_src.found)) if not have]})
            return
        self._plan(b, sim.t)

    def _set_heading(self, kick_heading):
        self.kh_goal = kick_heading                              # where the ball should go
        self.kh = None if kick_heading is None else wrap_angle(kick_heading + self.aim_offset())  # where the duck faces

    def aim_offset(self):
        """rad; this mission's gear calibration if given, else the module-wide one."""
        calib = getattr(self, "calib", None)     # (tests build bare Missions without __init__)
        if calib is not None:
            return math.radians(CALIBRATIONS[calib][self.foot][1])
        return KICK_AIM_OFFSET[self.foot]

    def stance_shift(self):
        """m along the kick line; this mission's gear calibration if given, else the module-wide one."""
        calib = getattr(self, "calib", None)
        if calib is not None:
            return CALIBRATIONS[calib][self.foot][0]
        return PRECISE_STANCE_SHIFT_M[self.foot]

    def _heading_from_goal(self, b):
        """Stage 4: the kick heading from the ball to the perceived goal centre (both camera-relative).
        Play, advance kick (aim_mode "map"): to the goal's field-map spot, through the estimated pose."""
        if getattr(self, "setup", None) is not None:          # NP2/NP3: the tap toward the shooting spot
            g = self.setup["spot"]
            return math.atan2(g[1] - b[1], g[0] - b[0])
        if self.aim_mode == "map" or (self.play is not None and not self.goal_src.found):
            if getattr(self.play, "np_aim", False):           # NP1: through the clean window's middle
                h = self._bisector_heading(b)
                if h is not None:
                    return h
            g = self.play.goal_aim or self.play.goal_map   # (camera mode before the goal look: the plan only)
        else:
            g, _, _ = self.goal_src.get(self.sim.t)
        return math.atan2(g[1] - b[1], g[0] - b[0])

    # --- near-post aim (NP1-NP3, approved 2026-11-22; scope: microduck-near-post-aim-scope-2026-11-22.md) ---
    # The accuracy split: the 0.3 m-deep map aim crosses the goal line AT the post from oblique balls; near-post
    # misfires all had the duck < 0.25 m from a post; balls on the line have no direct shot.
    def _goal_frame(self, b):
        """(along, lateral) of a point in the attacked goal's frame: along < 0 = in front of the line (in the
        field), lateral along the goal line. None when the field map has no goal facing (6 m field)."""
        into = getattr(self.play, "goal_into", None)
        if into is None:
            return None
        g = np.asarray(self.play.goal_map[:2], float)
        u = np.array([math.cos(into), math.sin(into)])
        lat = np.array([-u[1], u[0]])
        d = np.asarray(b[:2], float) - g
        return float(d @ u), float(d @ lat), g, u, lat

    def _bisector_heading(self, b):
        """NP1: the heading through the middle of the CLEAN window (inner post edges minus the ball radius:
        +-NP_CLEAN_M on the goal line), seen from the ball. None for a ball on/over the line."""
        f = self._goal_frame(b)
        if f is None or f[0] > -NP_BALL_R:
            return None
        _, _, g, u, lat = f
        a = [math.atan2(*(np.flip(g + s * NP_CLEAN_M * lat - np.asarray(b[:2], float)))) for s in (1.0, -1.0)]
        return math.atan2(math.sin(a[0]) + math.sin(a[1]), math.cos(a[0]) + math.cos(a[1]))

    def _goal_posts(self):
        f = self._goal_frame(self.play.goal_map)
        g, lat = f[2], f[4]
        return [g + s * NP_POST_Y * lat for s in (1.0, -1.0)]

    def _stance_for(self, b, kh_goal):
        kh = wrap_angle(kh_goal + self.aim_offset())
        c, s = math.cos(kh), math.sin(kh)
        ox, oy = self.aligner.target
        return np.asarray(b[:2], float) - np.array([c * ox - s * oy, s * ox + c * oy])

    def _post_clear(self, p):
        """Distance from p to the nearest GOAL post (either goal: the misfires were goal posts)."""
        posts = [np.array(o[:2]) for o in getattr(self.play, "obstacles", ()) if o[2] < 0.02]
        return min((float(np.linalg.norm(np.asarray(p) - q)) for q in posts), default=math.inf)

    def _near_post_gate(self, b, kh_shot):
        """NP2/NP3: why this ball gets a setup tap instead of a shot, or None (shoot)."""
        f = self._goal_frame(b)
        if f is None:
            return None
        along, lat, _, _, _ = f
        near = min(float(np.linalg.norm(np.asarray(b[:2]) - p)) for p in self._goal_posts()) < NP_ZONE_M
        if getattr(self.play, "np_line", False) and along > -NP_BALL_R and abs(lat) < NP_POST_Y + NP_ZONE_M:
            return "line"
        if not getattr(self.play, "np_setup", False):
            return None
        if near and math.atan2(abs(lat), -along) > self.play.np_oblique:
            return "oblique"
        if self._post_clear(self._stance_for(b, kh_shot)) < NP_STANCE_CLEAR_M:
            return "stance"
        return None

    def _setup_spot(self, b):
        """The tap's target: a shooting spot NP_SPOT_M out from the goal centre, on the axis or up to 45 deg
        toward the ball's side. Kept only if the ball's line to it clears every post; best = the stance most
        clear of the goal posts (>= NP_STANCE_CLEAR_M preferred), then the smallest angle off the axis."""
        _, lat, g, u, latv = self._goal_frame(b)
        side = 1.0 if lat >= 0 else -1.0
        bb = np.asarray(b[:2], float)
        fx0, fx1, fy0, fy1 = getattr(self.sim, "field", (-math.inf, math.inf, -math.inf, math.inf))
        best = None
        for deg in (0, 15, 30, 45):
            th = math.radians(deg) * side
            out = -u * math.cos(th) + latv * math.sin(th)          # from the goal centre, out into the field
            spot = g + NP_SPOT_M * out
            if not (fx0 + 0.2 < spot[0] < fx1 - 0.2 and fy0 + 0.2 < spot[1] < fy1 - 0.2):
                continue
            if any(self._seg_dist(bb, spot, np.array(o[:2])) < NP_BALL_R + o[2] + 0.02
                   for o in getattr(self.play, "obstacles", ())):
                continue
            kh = math.atan2(spot[1] - bb[1], spot[0] - bb[0])
            clear = min(self._post_clear(self._stance_for(bb, kh)), NP_STANCE_CLEAR_M)
            key = (clear, -deg)
            if best is None or key > best[0]:
                best = (key, spot, deg)
        return None if best is None else (best[1], best[2])

    def _goal_far(self, b):
        """Play: aim at the goal's field-map spot (no camera goal needed): the goal is beyond the camera's
        goal range (advance kick), or so close that at the line-up point the posts overflow the frame
        (tap-in; measured: 2/15 not found already at 0.6 m duck-goal; the mouth then spans +-15 deg or more)."""
        if self.play is None or b is None:
            return False
        d = math.hypot(self.play.goal_map[0] - b[0], self.play.goal_map[1] - b[1])
        if d > self.play.goal_cam_range or d < self.play.tap_in_m:
            return True
        into = getattr(self.play, "goal_into", None)          # edge-on (a corner ball): the posts overlap
        return into is not None and abs(wrap_angle(math.atan2(self.play.goal_map[1] - b[1], self.play.goal_map[0] - b[0])
                                                   - into)) > self.play.goal_oblique

    def _move_tol(self, b, pose):
        """Look-to-look ball jitter that is NOT a bump. Play: camera noise grows with range (measured
        5 mm at 1 m, ~30 mm at 3 m, 60-100 mm at 4-4.5 m), so the tolerance does too; Stage 4 = fixed."""
        if self.play is None or pose is None or b is None:
            return self.ball_move_tol, self.ball_speed_tol
        r = math.hypot(b[0] - pose[0], b[1] - pose[1])
        r0 = max(r, getattr(self, "ball0_range", 0.0))      # the basis may itself be a far (noisy) look
        return max(self.ball_move_tol, 0.05 * r0), (self.ball_speed_tol if r < 1.0 else math.inf)

    def _truth(self):
        """Every ground-truth read in the mission goes through here: SCORING and LOGS only. A guarded
        sim (tests/test_rung6_stage4.py) allows sim.pose()/sim.ball() only inside this context."""
        allow = getattr(self.sim, "allow_truth", None)
        return allow() if allow is not None else _NoGuard()

    def _plan(self, b, t):
        if self.play is not None and self.camera:
            self.sim.policy.head_offset[:] = 0.0         # (the scan may have left the head pitched down)
        if self.goal_src is not None:
            if self.play is not None:
                self.aim_mode = "map" if self._goal_far(b) else "camera"
                self.result["aim_mode"] = self.aim_mode
                if self.aim_mode == "map":
                    d = math.hypot(self.play.goal_map[0] - b[0], self.play.goal_map[1] - b[1])
                    self.result["aim_why"] = ("tap_in" if d < self.play.tap_in_m else
                                              "far" if d > self.play.goal_cam_range else "oblique")
            self.setup = None
            kh_shot = self._heading_from_goal(b)
            why = self._near_post_gate(b, kh_shot) if self.play is not None else None
            if why is not None:
                pick = self._setup_spot(b)
                if pick is not None:
                    self.setup = {"spot": pick[0], "why": why}
                    self.aim_mode = "map"
                    self.result.update(aim_mode="map", aim_why=f"setup_{why}")
                    self.log.event({"t": round(t, 3), "event": "NEAR_POST_SETUP", "why": why,
                                    "ball": [round(float(v), 3) for v in b[:2]],
                                    "spot": [round(float(v), 3) for v in pick[0]], "spot_deg": pick[1]})
                else:
                    self.log.event({"t": round(t, 3), "event": "NEAR_POST_NO_SPOT", "why": why,
                                    "ball": [round(float(v), 3) for v in b[:2]]})
            if self.play is not None:
                self.result["kick_kind"] = "setup" if self.setup is not None else "shot"
            self._set_heading(self._heading_from_goal(b) if self.setup is not None else kh_shot)
        sim, log, goal, foot, kick_heading = self.sim, self.log, self.goal, self.foot, self.kh_goal
        self.ball0 = b.copy()
        self.plan_ball = b.copy()
        if self.play is not None:
            p0 = self.pose_src.get(sim.t).pose
            if p0 is not None:
                self.ball0_range = math.hypot(b[0] - p0[0], b[1] - p0[1])
        stance = self.stance_point(b)
        k = np.array([math.cos(self.kh), math.sin(self.kh)])
        line_up, pre = stance - LINE_UP_M * k, stance - PRE_STANCE_M * k
        start = self.pose_src.get(sim.t)
        if start.pose is None:
            raise RuntimeError(f"mission started without a pose ({start.lost})")
        x, y, _ = start.pose
        route = [tuple(line_up), tuple(pre)]
        if self._seg_dist(np.array([x, y]), line_up, b) < DETOUR_CLEAR_M:
            side = np.array([-k[1], k[0]])
            side = side if (np.array([x, y]) - b) @ side > 0 else -side
            route.insert(0, tuple(b + 0.45 * side - 0.1 * k))
        if self.play is not None and getattr(self.play, "obstacles", ()):
            route = self._clear_posts(np.array([x, y]), route)
        self.nav = GotoSupervisor(route, getattr(sim, "arena", ARENA), GotoConfig(arrival_radius=0.06), log=log.event)
        self.state, self.t_state = "NAVIGATE", t
        if self.play is not None and len(route) in self.nav.rejected:   # the pre-stance spot is off the field
            self.result["aborted"] = "ball_unplayable"
            log.event({"t": round(t, 3), "event": "BALL_UNPLAYABLE", "ball": [round(float(v), 3) for v in b],
                       "pre_stance": [round(float(v), 3) for v in pre]})
            self._goto("DONE")
            return
        log.event({"t": round(t, 3), "event": "MISSION_START", "ball": [round(v, 3) for v in b],
                   "kick_heading_deg": round(math.degrees(kick_heading), 1),
                   "aim_heading_deg": round(math.degrees(self.kh), 1),
                   "foot": foot, "aim_offset_deg": round(math.degrees(self.aim_offset()), 1),
                   "stance_shift_mm": round(self.stance_shift() * 1000, 1),
                   "stance": [round(v, 3) for v in stance], "route": [[round(v, 3) for v in p] for p in route]})
        if self.goal_src is not None and self.goal_src.found:
            gc, gi, _ = self.goal_src.get(t)
            log.event({"t": round(t, 3), "event": "GOAL_SEEN", "centre": [round(float(v), 3) for v in gc],
                       "into_deg": round(math.degrees(gi), 1), "ball_to_goal_m": round(float(np.linalg.norm(gc - b)), 3)})
        if goal is not None:
            log.event({"t": round(t, 3), "event": "GOAL_PLACED", "centre": [round(goal.cx, 3), round(goal.cy, 3)],
                       "into_deg": round(math.degrees(goal.yaw), 1), "opening_mm": round(goal.opening * 1000, 1),
                       "ball_to_goal_m": round(float(math.hypot(goal.cx - b[0], goal.cy - b[1])), 3)})

    def _clear_posts(self, start, route, clear=0.20, side_m=0.35):
        """Play, 4 m field: a straight leg passing within `clear` of a map post (goal posts, corner posts) gets
        a waypoint beside the post first (measured: a duck walking back in from behind a goal stood on a goal
        post, stepping in place for 150 s while its odometry walked 0.9 m)."""
        out, a = [], np.asarray(start, float)
        for wp in route:
            b = np.asarray(wp, float)
            for _ in range(3):
                hits = [(np.array(o[:2]), o[2]) for o in self.play.obstacles
                        if self._seg_dist(a, b, np.array(o[:2])) < clear + o[2]]
                if not hits:
                    break
                o, r = min(hits, key=lambda h: np.linalg.norm(h[0] - a))
                ab = b - a
                n = np.array([-ab[1], ab[0]]) / max(np.linalg.norm(ab), 1e-9)

                def cost(v):                         # length, plus a big penalty per leg still hitting a post
                    bad = sum(self._seg_dist(p0, p1, np.array(q[:2])) < clear + q[2] - 1e-9
                              for q in self.play.obstacles for p0, p1 in ((a, v), (v, b)))
                    return np.linalg.norm(v - a) + np.linalg.norm(b - v) + 10.0 * bad
                via = min((o + (side_m + r) * n, o - (side_m + r) * n), key=cost)
                out.append(tuple(via))
                a = via
            out.append(tuple(b))
            a = b
        return out

    def stance_point(self, ball_xy):
        """Duck position that puts the ball at the trained offset when facing the kick heading."""
        c, s = math.cos(self.kh), math.sin(self.kh)
        ox, oy = self.aligner.target
        return np.asarray(ball_xy) - np.array([c * ox - s * oy, s * ox + c * oy])

    @staticmethod
    def _seg_dist(a, b, p):
        ab = b - a
        t = np.clip((p - a) @ ab / max(ab @ ab, 1e-9), 0, 1)
        return float(np.linalg.norm(a + t * ab - p))

    def _goto(self, state):
        if state == "DONE" and getattr(self, "camera", False):
            self.sim.policy.head_offset[:] = 0.0
        self.state, self.t_state = state, self.sim.t

    def _enter_fine(self, t):
        """Hand the last stretch to the precision policy if there is one (and entries left), else pulses."""
        if self.precision_session is not None and self.precise_entries < PRECISE_MAX_ENTRIES:
            self.settle_left = 20
            self._goto("PRECISE_PIVOT")
        else:
            self.log.event({"t": round(t, 3), "event": "ALIGN_START"})
            self.settle_left = ALIGN_SETTLE_TICKS
            self._goto("ALIGN")

    # --- camera channel (rung 6 Stage 3): scan for the ball, re-observe before committing ---
    def _scan(self, t, b):
        """No ball (or, with goal perception, no goal) yet: turn in place, looking at 5 Hz, until the
        camera has both (or give up)."""
        if b is not None and not getattr(self, "_ball_logged", False):
            self._ball_logged = True
            self.log.event({"t": round(t, 3), "event": "BALL_FOUND", "after_s": round(t - self.t_state, 2),
                            "meas": getattr(self.ball_src, "last_meas", None) and {k: self.ball_src.last_meas[k] for k in ("pixels", "u", "v")}})
        # (play: the goal is not needed to plan: the route follows the map heading, and a camera-aimed kick
        # gets its heading from the head-neutral goal look at the pre-stance point, with its sweep and abort)
        have_goal = self.goal_src is None or self.goal_src.found or self.play is not None
        if self.goal_src is not None and self.goal_src.found and not getattr(self, "_goal_logged", False):
            self._goal_logged = True
            self.log.event({"t": round(t, 3), "event": "GOAL_FOUND", "after_s": round(t - self.t_state, 2),
                            "meas": {k: self.goal_src.last_meas[k] for k in ("spacing_m", "rms", "posts_u")}})
        if b is not None and have_goal:
            self.result["scan_s"] = round(t - self.t_state, 2)
            self._plan(b, t)
            return (0.0, 0.0, 0.0)
        if t - self.t_state > SCAN_MAX_S:
            why = "ball_not_found" if b is None else "goal_not_found"
            self.result["aborted"] = why
            self.log.event({"t": round(t, 3), "event": why.upper(), "phase": "SCAN"})
            self._goto("DONE")
            return (0.0, 0.0, 0.0)
        if self.scan_clear:
            tw = self._scan_clearance(t)
            if tw is not None:
                return tw
        return (0.0, 0.0, SCAN_WZ)

    def _scan_clearance(self, t):
        """Play, 4 m field (2026-11-22): don't pivot next to a post. Measured on the regression soccer rows: every
        SCAN post contact started < 0.115 m from a post's surface (true), and a bump moves the trunk where the leg
        odometry can't see it. If the ESTIMATED trunk is within SCAN_CLEAR_M of a map post, walk straight away
        from it (body-frame twist) until SCAN_CLEAR_EXIT_M, at most SCAN_CLEAR_MAX_S per back-off and
        SCAN_CLEAR_MAX per SCAN entry; then pivot as before. Returns the twist, or None to pivot."""
        obstacles = getattr(self.play, "obstacles", ()) if self.play is not None else ()
        if not obstacles:
            return None
        est = self.pose_src.get(t)
        if est.pose is None:
            return None
        p = np.array(est.pose[:2]); yaw = est.pose[2]
        o = min(obstacles, key=lambda q: np.linalg.norm(p - np.array(q[:2])) - q[2])
        dist = float(np.linalg.norm(p - np.array(o[:2])) - o[2])
        if self._sc_entry != self.t_state:                  # a new SCAN entry
            self._sc_entry, self._sc_count, self._sc_since = self.t_state, 0, None
        if self._sc_since is None:
            if dist >= SCAN_CLEAR_M or self._sc_count >= SCAN_CLEAR_MAX:
                return None
            self._sc_since, self._sc_count = t, self._sc_count + 1
            self.result["scan_clear"] = self.result.get("scan_clear", 0) + 1
            self.log.event({"t": round(t, 3), "event": "SCAN_CLEAR_START", "post": [round(o[0], 3), round(o[1], 3)],
                            "dist_m": round(dist, 3)})
        if dist >= SCAN_CLEAR_EXIT_M or t - self._sc_since > SCAN_CLEAR_MAX_S:
            self.log.event({"t": round(t, 3), "event": "SCAN_CLEAR_DONE", "dist_m": round(dist, 3),
                            "took_s": round(t - self._sc_since, 2), "timeout": dist < SCAN_CLEAR_EXIT_M})
            self.t_state += t - self._sc_since               # the back-off does not eat the scan's time budget
            self._sc_entry = self.t_state
            self._sc_since = None
            return None
        away = (p - np.array(o[:2])) / max(np.linalg.norm(p - np.array(o[:2])), 1e-9)
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = c * away[0] + s * away[1], -s * away[0] + c * away[1]     # world -> body
        return (float(np.clip(SCAN_CLEAR_SPEED * bx, -SCAN_CLEAR_SPEED, SCAN_CLEAR_SPEED)),
                float(np.clip(SCAN_CLEAR_SPEED * by, -SCAN_CLEAR_VY, SCAN_CLEAR_VY)), 0.0)

    def _start_look(self, t):
        if self.goal_src is not None and not getattr(self, "goal_fresh", False) and self.aim_mode != "map":
            self._start_goal_look(t)
            return
        if self.aim_mode == "map" and getattr(self.play, "pre_kick_fix", None) is not None \
                and not getattr(self, "pk_done", False):
            # play (WS3): before a map-aimed kick, a head-neutral landmark look (goals + corner posts) and a fix;
            # the kick heading is refreshed from the corrected pose after the ball look
            self.pk_done = True
            self.sim.policy.head_offset[:] = 0.0
            self.play.pre_kick_fix(t, "start")
            self.look_phase, self.look_t, self.pk_looks = "pk_settle", t, 0
            self.log.event({"t": round(t, 3), "event": "PRE_KICK_LOOK_START"})
            self._goto("LOOK")
            return
        self.look_phase, self.look_t, self.look_hits = "down", t, []
        head = list(LOOK_HEAD)
        head[2] = RESCAN_HEAD_YAWS[self.look_attempt % len(RESCAN_HEAD_YAWS)]
        self.sim.policy.head_offset[:] = head
        self.log.event({"t": round(t, 3), "event": "LOOK_START", "attempt": self.look_attempt + 1, "head": head})
        self._goto("LOOK")

    def _start_goal_look(self, t):
        head = [0.0, 0.0, GOAL_HEAD_YAWS[self.goal_attempt % len(GOAL_HEAD_YAWS)], 0.0]
        self.sim.policy.head_offset[:] = head
        self.look_phase, self.look_t, self.goal_hits = "goal_settle", t, []
        self.log.event({"t": round(t, 3), "event": "GOAL_LOOK_START", "attempt": self.goal_attempt + 1, "head": head})
        self._goto("LOOK")

    def _goal_look(self, t):
        """Head neutral (yaw swept on retries): GOAL_LOOK_N looks, averaged. Not seen after
        len(GOAL_HEAD_YAWS) attempts = abort goal_not_found (no kick on a stale goal)."""
        from camera_goal import GOAL_LOOK_N
        if self.look_phase == "goal_settle":
            if t - self.look_t >= GOAL_SETTLE_S:
                self.look_phase, self.look_t = "goal_looking", t
            return (0.0, 0.0, 0.0)
        if t - self.look_t >= LOOK_SPACING_S * len(self.goal_hits) - 1e-9 and len(self.goal_hits) < GOAL_LOOK_N:
            self.goal_hits.append(self.goal_src.look(t))
        if len(self.goal_hits) < GOAL_LOOK_N:
            return (0.0, 0.0, 0.0)
        hits = [h for h in self.goal_hits if h is not None]
        self.result["goal_looks"] = self.result.get("goal_looks", 0) + GOAL_LOOK_N
        self.result["goal_looks_found"] = self.result.get("goal_looks_found", 0) + len(hits)
        if not hits:
            self.goal_attempt += 1
            self.result["goal_rescans"] = self.result.get("goal_rescans", 0) + 1
            self.log.event({"t": round(t, 3), "event": "GOAL_LOOK_NOT_FOUND", "attempt": self.goal_attempt})
            if self.goal_attempt >= len(GOAL_HEAD_YAWS):
                self.sim.policy.head_offset[:] = 0.0
                self.result["aborted"] = "goal_not_found"
                self.log.event({"t": round(t, 3), "event": "GOAL_NOT_FOUND", "phase": "LOOK"})
                self._goto("DONE")
                return (0.0, 0.0, 0.0)
            self._start_goal_look(t)
            return (0.0, 0.0, 0.0)
        c = np.mean([h["centre"] for h in hits], axis=0)
        into = math.atan2(np.mean([math.sin(h["into"]) for h in hits]), np.mean([math.cos(h["into"]) for h in hits]))
        self.goal_src.centre, self.goal_src.into, self.goal_src.t_seen = c, into, t
        self.goal_fresh = True
        self.log.event({"t": round(t, 3), "event": "GOAL_LOOK_DONE", "found": len(hits),
                        "centre": [round(float(v), 3) for v in c]})
        self.sim.policy.head_offset[:] = 0.0
        if self.camera:
            self._start_look(t)               # now the head-down ball look
        else:
            self._refresh_heading(t, self.ball_src.get(t)[0])
            self.look_phase, self.look_t, self.look_retry = "up", t, False
        return (0.0, 0.0, 0.0)

    def _refresh_heading(self, t, b):
        """After the re-observe: kick heading from the fresh ball to the fresh goal."""
        old = self.kh_goal
        self._set_heading(self._heading_from_goal(b))
        d = math.degrees(wrap_angle(self.kh_goal - old))
        self.result["kh_update_deg"] = round(d, 2)
        self.log.event({"t": round(t, 3), "event": "HEADING_FROM_GOAL", "kick_heading_deg": round(math.degrees(self.kh_goal), 2),
                        "update_deg": round(d, 2)})

    def _look(self, t, pose):
        """Head down, settle, take LOOK_N looks, head back up, settle, then the fine approach. Ball not
        found = hold and re-scan (head yaw sweep); after RESCAN_MAX attempts, abort. Never kick blind."""
        sim = self.sim
        if self.look_phase in ("goal_settle", "goal_looking"):
            return self._goal_look(t)
        if self.look_phase in ("pk_settle", "pk_looking"):
            if self.look_phase == "pk_settle":
                if t - self.look_t >= GOAL_SETTLE_S:
                    self.look_phase, self.look_t = "pk_looking", t
                return (0.0, 0.0, 0.0)
            if t - self.look_t >= LOOK_SPACING_S * self.pk_looks - 1e-9 and self.pk_looks < 3:
                self.pk_looks += 1
                self.play.pre_kick_fix(t, "look")
            if self.pk_looks < 3:
                return (0.0, 0.0, 0.0)
            fix = self.play.pre_kick_fix(t, "fix")
            self.result["pre_kick_fix"] = None if fix is None else fix.get("kind")
            self.log.event({"t": round(t, 3), "event": "PRE_KICK_FIX", "landed": fix is not None,
                            "kind": None if fix is None else fix.get("kind")})
            self._start_look(t)
            return (0.0, 0.0, 0.0)
        if self.look_phase == "down":
            if t - self.look_t >= LOOK_SETTLE_S:
                self.look_phase, self.look_t = "looking", t
            return (0.0, 0.0, 0.0)
        if self.look_phase == "looking":
            if t - self.look_t >= LOOK_SPACING_S * len(self.look_hits) - 1e-9 and len(self.look_hits) < LOOK_N:
                ok = self.ball_src.look(t, force=True)
                self.look_hits.append(self.ball_src.get(t)[0] if ok else None)
            if len(self.look_hits) < LOOK_N:
                return (0.0, 0.0, 0.0)
            hits = [h for h in self.look_hits if h is not None]
            self.result["looks"] = self.result.get("looks", 0) + LOOK_N
            self.result["looks_found"] = self.result.get("looks_found", 0) + len(hits)
            sim.policy.head_offset[:] = 0.0
            if not hits:
                self.look_attempt += 1
                self.result["rescans"] = self.result.get("rescans", 0) + 1
                self.log.event({"t": round(t, 3), "event": "LOOK_NOT_FOUND", "attempt": self.look_attempt})
                if self.look_attempt >= RESCAN_MAX:
                    self.result["aborted"] = "ball_not_found"
                    self.log.event({"t": round(t, 3), "event": "BALL_NOT_FOUND", "phase": "LOOK"})
                    self._goto("DONE")
                    return (0.0, 0.0, 0.0)
                self.look_phase, self.look_t = "up", t
                self.look_retry = True
                return (0.0, 0.0, 0.0)
            fresh = np.mean(hits, axis=0)
            self.ball_src.ball = fresh.copy()       # the fresh relative estimate, in the estimated frame
            moved = float(np.linalg.norm(fresh - self.ball0))
            self.log.event({"t": round(t, 3), "event": "LOOK_DONE", "found": len(hits), "rebase_mm": round(moved * 1000, 1)})
            self.result["look_rebase_mm"] = round(moved * 1000, 1)
            # relative-ball error (measurement only): camera ball vs truth, both in the duck's yaw frame
            with self._truth():
                true_b, _ = sim.ball()
                true_pose, _, _ = sim.pose()
            loc_c = self.aligner.errors(pose, fresh, self.kh)[3]
            loc_t = self.aligner.errors(true_pose, true_b, self.kh)[3]
            self.result["look_rel_err_mm"] = [round(float(v) * 1000, 1) for v in (loc_c - loc_t)]
            self.ball0 = fresh.copy()
            if self.goal_src is not None:
                self._refresh_heading(t, fresh)
            self.look_phase, self.look_t, self.look_retry = "up", t, False
            return (0.0, 0.0, 0.0)
        # "up": head back to neutral and settle before the step policy (trained head-neutral) engages
        if t - self.look_t >= LOOK_RESTORE_S:
            if self.look_retry:
                self._start_look(t)
            else:
                self._enter_fine(t)
        return (0.0, 0.0, 0.0)

    def _precise_fail(self, t, why):
        """Precision step gave up: VelStand back in, the pulse aligner (fallback) takes over."""
        self.sim.policy.ort_session = self.walk_session
        self.result["approach_mode"] = "precision->pulse fallback"
        self.result["precise_fail"] = why
        if why == "fall":
            self.result["falls"] = self.result.get("falls", 0) + 1
            self.down = True
        self.log.event({"t": round(t, 3), "event": "PRECISE_FALLBACK", "why": why})
        self.settle_left = ALIGN_SETTLE_TICKS
        self._goto("ALIGN")
        return (0.0, 0.0, 0.0)

    def precise_stance(self, ball_xy):
        """Stance target for the step policy: the trained stance, PRECISE_STANCE_SHIFT_M further along the kick line."""
        k = np.array([math.cos(self.kh), math.sin(self.kh)])
        return self.stance_point(ball_xy) + self.stance_shift() * k + EVAL_LATERAL_SHIFT_M * np.array([-k[1], k[0]])

    def precise_offset(self, pose, ball_xy):
        """Option-A command: remaining offset to the stance pose in the trunk yaw frame, clipped to training range."""
        x, y, yaw = pose
        st = self.precise_stance(ball_xy)
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = c * (st[0] - x) + s * (st[1] - y), -s * (st[0] - x) + c * (st[1] - y)
        r = math.hypot(dx, dy)
        if r > PRECISE_MAX_R:
            dx, dy = dx * PRECISE_MAX_R / r, dy * PRECISE_MAX_R / r
        return (dx, dy, float(np.clip(wrap_angle(self.kh - yaw), -PRECISE_MAX_YAW, PRECISE_MAX_YAW)))

    def _swap_kick(self, t, pose, b, tilt, ex, ey, eh, aligned):
        sim = self.sim
        foot, lfoot = sim.site_local(sim.kick_site), sim.site_local(sim.support_site)
        with self._truth():                       # log-only: true trunk speed at swap-in
            vb = sim.data.qvel[sim.va:sim.va + 3].copy()
        self.result.update(foot_vs_home_mm=[round(v, 1) for v in (foot - sim.home_foot) * 1000],
                           lfoot_vs_home_mm=[round(v, 1) for v in (lfoot - sim.home_lfoot) * 1000],
                           trunk_speed_mm_s=round(float(np.linalg.norm(vb[:2])) * 1000, 1),
                           tilt_deg=round(tilt, 1))
        q = np.array([sim.data.qpos[j] for j in sim.policy.joint_qpos_indices]) - sim.policy.default_pose
        # the kick only ever started from HOME +-0.05 rad; precision run 1 arrived crouched and never kicked
        self.result["leg_dev_deg"] = round(math.degrees(float(np.abs(q[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]]).max())), 1)
        self.result.update(align_ex_mm=round(ex * 1000, 1), align_ey_mm=round(ey * 1000, 1),
                           align_eh_deg=round(math.degrees(eh), 2), pulses=self.pulses,
                           aligned=aligned, t_swap=round(t, 2))
        self.log.event({"t": round(t, 3), "event": "KICK_SWAP_IN", "aligned": aligned, "pulses": self.pulses,
                        "mode": self.result["approach_mode"],
                        "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)], "err_heading_deg": round(math.degrees(eh), 2)})
        if self.goal_src is not None and self.goal is not None:
            # aim error, DUCK-RELATIVE (what the kick executes): the perceived kick line relative to the
            # duck's estimated heading vs the true ball->goal line relative to its true heading. The
            # estimated frame's yaw error is common to both perceived quantities and cancels.
            with self._truth():
                bt0, _ = sim.ball()
                (_, _, yaw_true), _, _ = sim.pose()
            kt = math.atan2(self.goal.cy - bt0[1], self.goal.cx - bt0[0])
            self.result["aim_err_deg"] = round(math.degrees(wrap_angle((self.kh_goal - pose[2]) - (kt - yaw_true))), 2)
        if self.estimated:   # the gap at the moment it matters: where the duck thinks it is vs where it is
            with self._truth():
                true_pose, _, _ = sim.pose()
                ball_true, _ = sim.ball()
            exy, eyaw = pose_error(pose, true_pose)
            ex_t, ey_t, eh_t, _ = self.aligner.errors(true_pose, ball_true, self.kh,
                                                     sim.site_local(sim.kick_site), sim.home_foot)
            self.result.update(pose_err_mm=round(exy * 1000, 1), pose_err_yaw_deg=round(math.degrees(eyaw), 2),
                               true_align_ex_mm=round(ex_t * 1000, 1), true_align_ey_mm=round(ey_t * 1000, 1),
                               true_align_eh_deg=round(math.degrees(eh_t), 2))
        sim.policy.ort_session = self.kick_session
        if self.goal is not None:
            self.referee = GoalReferee(self.goal, GOAL_TIMEOUT_S)
        self.kick_dir = np.array([math.cos(pose[2]), math.sin(pose[2])])  # what the kick policy aims at
        with self._truth():
            self.kick_ball0 = sim.ball()[0].copy()   # scoring origin: ground truth
        self.peak = 0.0
        self._goto("KICK")
        return (0.0, 0.0, 0.0)

    def tick(self):
        """Returns the twist for this control tick (and swaps sessions as the state changes)."""
        sim, t = self.sim, self.sim.t
        est = self.pose_src.get(t)
        pose, tilt, z = est.pose, est.tilt_deg, est.trunk_z     # the supervisor's view
        b, bv = self.ball_src.get(t)
        with self._truth():
            bt, bvt = sim.ball()                                 # ground truth: scoring only
        ball_post = False
        if self.goal is not None:
            ball_post, duck_post = goal_contacts(sim)
            if duck_post and not self.result.get("duck_post_contact"):
                self.result["duck_post_contact"] = True
                self.log.event({"t": round(t, 3), "event": "DUCK_POST_CONTACT", "phase": self.state})
            if self.referee is not None and not self.referee.done:
                if self.referee.update(t, float(bt[0]), float(bt[1]), ball_post) is not None:
                    self.log.event({"t": round(t, 3), "event": "GOAL_DECIDED", **self.referee.result})
        if getattr(sim, "board_geoms", None) and not self.result.get("duck_board_contact") and duck_board_contact(sim):
            self.result["duck_board_contact"] = True
            self.log.event({"t": round(t, 3), "event": "DUCK_BOARD_CONTACT", "phase": self.state})
        if self.state in ("SURVEY", "SCAN", "NAVIGATE", "LOOK", "ALIGN", "PRECISE_PIVOT", "PRECISE"):
            if pose is None:   # pose absent: hold still, never guess
                if self.pose_lost_t is None:
                    self.pose_lost_t = t
                    self.result["pose_lost"] = self.result.get("pose_lost", 0) + 1
                    self.log.event({"t": round(t, 3), "event": "POSE_LOST", "phase": self.state, "lost": est.lost,
                                    "age_s": round(est.age_s, 3)})
                if t - self.pose_lost_t > POSE_LOST_ABORT_S:
                    sim.policy.ort_session = self.walk_session
                    self.result["aborted"] = "pose_lost"
                    self.log.event({"t": round(t, 3), "event": "POSE_LOST_ABORT", "phase": self.state,
                                    "after_s": round(t - self.pose_lost_t, 2)})
                    self._goto("DONE")
                return (0.0, 0.0, 0.0)
            if self.pose_lost_t is not None:
                self.log.event({"t": round(t, 3), "event": "POSE_BACK", "phase": self.state,
                                "after_s": round(t - self.pose_lost_t, 2)})
                self.result["pose_lost_s"] = round(self.result.get("pose_lost_s", 0.0) + t - self.pose_lost_t, 2)
                self.pose_lost_t = None
        if self.state in ("KICK", "SETTLE"):   # scoring phases: falls are SCORED on truth ...
            with self._truth():
                _, tilt_true, z_true = sim.pose()
            if pose is not None:               # ... the supervisor's own "up" stays on the estimate
                tilt_est, z_est = tilt, z
            else:
                tilt_est, z_est = 90.0, 0.0
        if self.goal_src is not None and self.state == "SCAN" and not self.goal_src.found \
                and t - getattr(self, "_goal_t_look", -1.0) >= 0.2 - 1e-9:
            self._goal_t_look = t
            self.goal_src.look(t)                                  # head neutral while scanning
        if self.state == "SURVEY":
            i = int((t - self.t_state) / SURVEY_STEP_S)
            if i < len(SURVEY_HEAD_YAWS):
                sim.policy.head_offset[:] = [0.0, 0.0, SURVEY_HEAD_YAWS[i], 0.0]
                return (0.0, 0.0, 0.0)
            sim.policy.head_offset[:] = 0.0
            self.log.event({"t": round(t, 3), "event": "SURVEY_DONE", **getattr(self.pose_src, "summary", dict)()})
            self.t_state = t
            self._begin(sim, self.log)
            if self.state != "SCAN":
                return (0.0, 0.0, 0.0)
            b, bv = self.ball_src.get(t)
        if self.state == "SCAN" and not self.camera:
            return self._scan(t, b)
        if self.camera and self.play is not None and self.state == "SCAN":
            # play: a ball can lie closer than the level head sees (~0.4 m), e.g. after a fall next to it:
            # alternate level / pitched-down (LOOK_HEAD) every 1.2 s while scanning
            down = int((t - self.t_state) / 1.2) % 2 == 1
            self.sim.policy.head_offset[:] = LOOK_HEAD if down else (0.0, 0.0, 0.0, 0.0)
        if self.camera and self.state in ("SCAN", "NAVIGATE"):    # head neutral: 5 Hz looks
            if self.ball_src.look(t):
                b, bv = self.ball_src.get(t)
                if self.ball0 is not None and np.linalg.norm(b - self.ball0) < self._move_tol(b, pose)[0]:
                    self.ball0 = b.copy()   # a re-look re-bases the estimate (odometry drift), not a bump
                    if self.play is not None and pose is not None:
                        r = math.hypot(b[0] - pose[0], b[1] - pose[1])
                        self.ball0_range = r
                        if self.state == "NAVIGATE" and r > 0.6 and np.linalg.norm(b - self.plan_ball) > 0.03:
                            # play: a closer look refined a far estimate; walk to where the ball really is
                            self.result["replans"] = self.result.get("replans", 0) + 1
                            self.log.event({"t": round(t, 3), "event": "REPLAN", "moved_mm": round(1000 * float(np.linalg.norm(b - self.plan_ball)), 1)})
                            self._plan(b, t)
                            if self.state == "DONE":
                                return (0.0, 0.0, 0.0)
        if self.state == "SCAN":
            return self._scan(t, b)
        if self.state == "LOOK":
            return self._look(t, pose)
        if self.state in ("NAVIGATE", "ALIGN", "PRECISE_PIVOT", "PRECISE"):
            # A bumped ball: stand still until it stops rolling, then re-plan from where
            # it rests (ALIGN re-navigates if the new stance is out of reach). Chasing a
            # rolling ball with pulses never converges.
            move_tol, speed_tol = self._move_tol(b, pose)
            fast = np.linalg.norm(bv) > speed_tol
            if self.play is not None:
                # play (WS5, false bumps): the camera's look-to-look speed of a RESTING ball reads high while the
                # duck walks within 1 m (head bob, estimate jitter) -- 18-35 false calls per 30 runs, all at
                # 0.75-1.0 m. A real roll persists from look to look: the speed test needs 2 consecutive fast looks.
                ts = getattr(self.ball_src, "t_seen", None)
                if ts is not None and ts != getattr(self, "_bump_t_seen", None):
                    self._bump_t_seen = ts
                    self._fast_looks = getattr(self, "_fast_looks", 0) + 1 if fast else 0
                fast = fast and getattr(self, "_fast_looks", 0) >= 2
            moved = np.linalg.norm(b - self.ball0) > move_tol
            if fast or moved:
                if not getattr(self, "ball_rolling", False):
                    self.ball_rolling, self.t_bump = True, t
                    self.pulse_left, self.approaching = 0, False
                    self.result["ball_disturbed"] = self.result.get("ball_disturbed", 0) + 1
                    sim.policy.ort_session = self.walk_session   # (a no-op unless the step policy had it)
                    self.log.event({"t": round(t, 3), "event": "BALL_DISTURBED", "phase": self.state,
                                    **({"why": "speed" if fast else "moved"} if self.play is not None else {})})
                if np.linalg.norm(bv) > speed_tol:
                    if t - self.t_bump < BALL_WAIT_S:
                        return (0.0, 0.0, 0.0)
                    # Still creeping after the wait (the sim ball has ~no rolling
                    # resistance): stop for good rather than chase it. Bounded failure.
                    self.result["aborted"] = "ball_lost"
                    self.log.event({"t": round(t, 3), "event": "BALL_LOST", "ball_speed": round(float(np.linalg.norm(bv)), 3)})
                    self._goto("DONE")
                    return (0.0, 0.0, 0.0)
                self.ball_rolling = False
                self.log.event({"t": round(t, 3), "event": "BALL_SETTLED",
                                "moved_m": round(float(np.linalg.norm(b - self.ball0)), 3)})
                self.ball0 = b.copy()
                if self.play is not None and np.linalg.norm(self.stance_point(b) - np.asarray(pose[:2])) > ALIGN_ZONE_M:
                    self._plan(b, t)                # play: the ball came to rest far away, walk there again
                    return (0.0, 0.0, 0.0)
                self._enter_fine(t)
                return (0.0, 0.0, 0.0)

        if self.state == "NAVIGATE":
            self.nav.update(est.t, pose, tilt, z)   # the estimate's own stamp feeds the watchdog
            twist = self.nav.command(t)
            if self.nav.state == "DONE":
                if self.camera or self.goal_src is not None:     # re-observe before the step policy commits
                    self.goal_fresh = False
                    self._start_look(t)
                else:
                    self._enter_fine(t)
                return (0.0, 0.0, 0.0)
            return twist

        if self.state == "PRECISE_PIVOT":   # VelStand turns onto the kick line first
            if tilt > 35 or z < 0.06:
                return self._precise_fail(t, "fall")
            eh = wrap_angle(pose[2] - self.kh)
            if abs(eh) < PRECISE_PIVOT_TOL or t - self.t_state > PRECISE_PIVOT_MAX_S:
                if self.settle_left > 0:
                    self.settle_left -= 1
                    return (0.0, 0.0, 0.0)
                self.precise_entries += 1
                self.on_ticks = 0
                sim.policy.ort_session = self.precision_session
                self.log.event({"t": round(t, 3), "event": "PRECISE_START", "n": self.precise_entries,
                                "offset": [round(v, 4) for v in self.precise_offset(pose, b)]})
                self._goto("PRECISE")
                return self.precise_offset(pose, b)
            self.settle_left = 20
            return (0.0, 0.0, -math.copysign(0.8, eh))

        if self.state == "PRECISE":
            if tilt > 35 or z < 0.06:
                return self._precise_fail(t, "fall")
            off = self.precise_offset(pose, b)
            vb = est.v_xy   # odometry velocity (ground truth's qvel under GroundTruthProvider)
            on = math.hypot(off[0], off[1]) < ALIGN_TOL and abs(off[2]) < ALIGN_HEADING_TOL
            self.on_ticks = self.on_ticks + 1 if on and np.linalg.norm(vb) < PRECISE_STILL_V else 0
            if self.on_ticks >= PRECISE_HOLD_TICKS:
                ex, ey, eh, _ = self.aligner.errors(pose, b, self.kh, sim.site_local(sim.kick_site), sim.home_foot)
                self.log.event({"t": round(t, 3), "event": "PRECISE_ARRIVED", "after_s": round(t - self.t_state, 2)})
                return self._swap_kick(t, pose, b, tilt, ex, ey, eh, aligned=True)
            if t - self.t_state > PRECISE_TIMEOUT_S:
                return self._precise_fail(t, "timeout")
            return off

        if self.state == "ALIGN":
            if tilt > 35 or z < 0.06:  # zero twist while down; VelStand gets up on its own
                if not getattr(self, "down", False):
                    self.down = True
                    self.pulse_left = 0
                    self.result["falls"] = self.result.get("falls", 0) + 1
                    self.log.event({"t": round(t, 3), "event": "FALL", "phase": "ALIGN"})
                self.settle_left = 50
                return (0.0, 0.0, 0.0)
            if getattr(self, "down", False):
                self.down = False
                self.log.event({"t": round(t, 3), "event": "RECOVERED", "phase": "ALIGN"})
            if getattr(self, "backing", False):
                ex, ey, eh, _ = self.aligner.errors(pose, b, self.kh)
                if ex > BACKOFF_TO or t - self.t_back > 3.0:
                    self.backing = False
                    self.settle_left = ALIGN_SETTLE_TICKS
                    self.log.event({"t": round(t, 3), "event": "ALIGN_BACKOFF_STOP", "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)]})
                    return (0.0, 0.0, 0.0)
                return clamp_align(-0.2, 0.0, 0.0)
            if getattr(self, "approaching", False):
                ex, ey, eh, _ = self.aligner.errors(pose, b, self.kh)  # trunk-relative while walking: the feet swing
                if ex < APPROACH_STOP or t - self.t_approach > 5.0:
                    self.approaching = False
                    self.settle_left = ALIGN_SETTLE_TICKS
                    self.log.event({"t": round(t, 3), "event": "ALIGN_APPROACH_STOP", "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)]})
                    return (0.0, 0.0, 0.0)
                # walk at cruise, steering at the stance spot (yaw-frame bearing to it)
                st = self.stance_point(b) - np.asarray(pose[:2])
                bearing = wrap_angle(math.atan2(st[1], st[0]) - pose[2])
                return clamp_align(0.2, 0.0, 2.0 * bearing)
            if self.pulse_left > 0:
                self.pulse_left -= 1
                if self.pulse_left == 0:
                    self.settle_left = ALIGN_SETTLE_TICKS
                return clamp_align(*self.pulse_twist)
            if self.settle_left > 0:
                self.settle_left -= 1
                return (0.0, 0.0, 0.0)
            if self.pulse_queue:  # rest of a multi-pulse squaring move
                self.pulse_twist, self.pulse_left = self.pulse_queue.pop(0)
                self.pulse_left -= 1
                return clamp_align(*self.pulse_twist)
            ex, ey, eh, local = self.aligner.errors(pose, b, self.kh, sim.site_local(sim.kick_site), sim.home_foot)
            if ex > APPROACH_FROM and abs(eh) < math.radians(10) and abs(ey) < 0.03:
                self.approaching, self.t_approach = True, t
                self.log.event({"t": round(t, 3), "event": "ALIGN_APPROACH", "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)]})
                return (0.0, 0.0, 0.0)
            stance = self.stance_point(b)
            if np.linalg.norm(stance - pose[:2]) > ALIGN_ZONE_M:   # drifted out: navigate back in
                self.log.event({"t": round(t, 3), "event": "ALIGN_LOST", "dist": round(float(np.linalg.norm(stance - pose[:2])), 3)})
                k = np.array([math.cos(self.kh), math.sin(self.kh)])
                self.nav = GotoSupervisor([tuple(stance - PRE_STANCE_M * k)], getattr(sim, "arena", ARENA), GotoConfig(arrival_radius=0.06),
                                          log=self.log.event)
                self._goto("NAVIGATE")
                return (0.0, 0.0, 0.0)
            p = self.aligner.pulse(ex, ey, eh, allow_backoff=self.backoffs < MAX_BACKOFFS)
            if p is not None and p[2] == "backoff" and self.pulses < ALIGN_MAX_PULSES:
                self.pulses += 1
                self.backoffs += 1
                self.backing, self.t_back = True, t
                self.log.event({"t": round(t, 3), "event": "ALIGN_BACKOFF", "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)]})
                return (0.0, 0.0, 0.0)
            if p is not None and p[2] == "backoff":
                p = None  # out of pulses: kick from here
            stagger = (sim.site_local(sim.kick_site) - sim.home_foot)[0]
            support = (sim.site_local(sim.support_site) - sim.home_lfoot)[0]
            if (p is None and (abs(stagger) > SQUARE_TOL or abs(support) > SUPPORT_TOL)
                    and self.squares < SQUARE_MAX and self.pulses < ALIGN_MAX_PULSES):
                # Ball placement is fine but a foot sits too far from its HOME spot: the
                # kick only ever started from a square stance. Measured over 133 mission
                # kicks: all 7 whiffs had the feet split front-to-back (kicking foot 22-33 mm
                # behind HOME, or the support foot 13-16 mm behind, where the policy doesn't
                # swing at all). Re-square, then re-check the fit.
                self.squares += 1
                self.pulses += 1
                (self.pulse_twist, self.pulse_left), *self.pulse_queue = SQUARE_MOVE
                self.log.event({"t": round(t, 3), "event": "ALIGN_SQUARE", "n": self.squares,
                                "kick_foot_vs_home_mm": round(stagger * 1000, 1),
                                "support_foot_vs_home_mm": round(support * 1000, 1)})
                self.pulse_left -= 1
                return clamp_align(*self.pulse_twist)
            if p is None or self.pulses >= ALIGN_MAX_PULSES:
                return self._swap_kick(t, pose, b, tilt, ex, ey, eh, aligned=p is None)
            self.pulse_twist, self.pulse_left, axis = p
            self.pulses += 1
            self.log.event({"t": round(t, 3), "event": "ALIGN_PULSE", "n": self.pulses, "axis": axis, "ticks": self.pulse_left,
                            "err_mm": [round(ex * 1000, 1), round(ey * 1000, 1)], "err_heading_deg": round(math.degrees(eh), 2)})
            self.pulse_left -= 1
            return clamp_align(*self.pulse_twist)

        bv = bvt   # KICK/SETTLE are scoring: ground truth
        if self.state == "KICK":
            fwd = float(bv @ np.array([math.cos(self.kh_goal), math.sin(self.kh_goal)]))
            if "kick_contact_t" not in self.result and np.linalg.norm(bv) > 0.05:
                self.result["kick_contact_t"] = round(t - self.t_state, 2)
                self.log.event({"t": round(t, 3), "event": "KICK_FIRE", "after_swap_s": self.result["kick_contact_t"]})
            self.peak = max(self.peak, fwd)
            if t - self.t_state >= KICK_HOLD_S:
                sim.policy.ort_session = self.walk_session
                self.log.event({"t": round(t, 3), "event": "KICK_SWAP_OUT", "peak_ball_fwd": round(self.peak, 3)})
                self.fell = False
                self._goto("SETTLE")
            return (0.0, 0.0, 0.0)

        if self.state == "SETTLE":
            self.peak = max(self.peak, float(bv @ np.array([math.cos(self.kh_goal), math.sin(self.kh_goal)])))
            if (tilt_true > 35 or z_true < 0.06) and not self.fell:
                self.fell = True
                self.result["falls"] = self.result.get("falls", 0) + 1
                self.log.event({"t": round(t, 3), "event": "FALL", "phase": "SETTLE"})
            up = tilt_est < 25 and z_est > 0.09          # the supervisor's decision: estimated
            if self.fell and tilt_true < 25 and z_true > 0.09 and not self.result.get("recovered"):
                self.result["recovered"] = True
                self.log.event({"t": round(t, 3), "event": "RECOVERED"})
            if t - self.t_state >= SETTLE_S and up and not self.measured:
                # measured at the same moment as every earlier kick mission (comparable numbers);
                # ball_travel is the distance at that moment, NOT a rest distance (frictionless ball)
                d = bt - self.kick_ball0
                self.measured = True
                self.result.update(peak_ball_fwd=round(self.peak, 3), ball_travel=round(float(np.linalg.norm(d)), 3),
                                   kick_dir_err_deg=round(math.degrees(wrap_angle(math.atan2(d[1], d[0]) - self.kh_goal)), 1)
                                   if np.linalg.norm(d) > 0.02 else None, t_done=round(t, 2))
            if self.measured and (self.referee is None or self.referee.done or self.play is not None):
                # (play: the duck does not wait on the referee -- that is ground truth; play.py keeps
                # feeding this kick's referee from the environment side and files its outcome later)
                if self.referee is not None and self.referee.done:   # GoalKick: wait for the ball to reach the goal line
                    self.result.update(self.referee.result, t_done=round(t, 2))
                self.log.event({"t": round(t, 3), "event": "MISSION_DONE", **self.result})
                self._goto("DONE")
        return (0.0, 0.0, 0.0)


class _NoGuard:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def draw_mission(scn, m, sim):
    """Stance target (disk = +-15 mm), kick-direction arrow from the ball, pending route."""
    scn.ngeom = 0

    def add(gtype, size, pos, rgba):
        if scn.ngeom >= scn.maxgeom:
            return None
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float), np.eye(3).flatten(),
                            np.asarray(rgba, np.float32))
        scn.ngeom += 1
        return g

    def line(a, b, rgba, width=0.004):
        g = add(mujoco.mjtGeom.mjGEOM_CAPSULE, [1, 1, 1], [0, 0, 0], rgba)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, np.asarray(a, float), np.asarray(b, float))

    if m.goal is not None:   # the goal line between the posts (the posts themselves are real geoms)
        g = m.goal
        c, s = math.cos(g.yaw), math.sin(g.yaw)
        h = g.half_opening + g.post_radius
        line((g.cx - s * h, g.cy + c * h, 0.002), (g.cx + s * h, g.cy - c * h, 0.002), [1, 1, 1, 0.9], 0.003)
    if m.estimated:   # where the supervisor believes the duck is: blue disk + heading tick
        e = m.pose_src.get(sim.t)
        if e.pose is not None:
            ex, ey, eyaw = e.pose
            add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.025, 0.003, 0], [ex, ey, 0.004], [0.2, 0.4, 1.0, 0.8])
            line((ex, ey, 0.007), (ex + 0.08 * math.cos(eyaw), ey + 0.08 * math.sin(eyaw), 0.007), [0.2, 0.4, 1.0, 0.9], 0.003)
    if getattr(m, "goal_src", None) is not None and m.goal_src.found:   # the PERCEIVED goal: cyan posts' line
        gc, gi, _ = m.goal_src.get(sim.t)
        sd = np.array([-math.sin(gi), math.cos(gi)]) * 0.115
        line((*(gc + sd), 0.01), (*(gc - sd), 0.01), [0.1, 0.9, 1.0, 0.9], 0.004)
    if m.state == "DONE" or m.kh_goal is None:
        return
    b, _ = sim.ball()
    k = np.array([math.cos(m.kh_goal), math.sin(m.kh_goal)])   # the intended kick line (the duck aims off it)
    line((*b, 0.004), (*(b + 0.35 * k), 0.004), [1.0, 0.85, 0.1, 0.9], 0.005)
    tip = b + 0.35 * k
    side = np.array([-k[1], k[0]])
    for s in (1, -1):
        line((*tip, 0.004), (*(tip - 0.06 * k + s * 0.035 * side), 0.004), [1.0, 0.85, 0.1, 0.9], 0.005)
    st = m.precise_stance(b) if m.precision_session is not None else m.stance_point(b)
    add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.002, 0], [*st, 0.002], [0.1, 0.9, 0.2, 0.6])
    if m.state == "NAVIGATE":
        (px, py, _), _, _ = sim.pose()
        prev = (px, py)
        for _, (x, y) in m.nav.queue:
            add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.03, 0.002, 0], [x, y, 0.002], [1.0, 0.6, 0.1, 0.5])
            line((*prev, 0.006), (x, y, 0.006), [1.0, 0.6, 0.1, 0.5], 0.002)
            prev = (x, y)


def new_mission(sim, kick, rng, log, ball=None, kick_heading=None, precision=None, foot="right", goal_dist=None,
                pose_src=None, ball_src=None, hide_s=0.0, goal_src=None, hide_goal=None):
    """Put the ball 1.0-1.8 m from the duck (or at `ball`) and start a mission from where the duck stands.
    With goal_dist, the kick heading is the duck's walk-in bearing turned by an approach angle drawn
    from GOAL_APPROACH_DEG, and the goal stands goal_dist m past the ball on that line."""
    (x, y, _), _, _ = sim.pose()
    if ball is None:
        for _ in range(100):
            d, a = rng.uniform(1.0, 1.8), rng.uniform(-math.pi, math.pi)
            ball = (x + d * math.cos(a), y + d * math.sin(a))
            if ARENA[0] + 0.6 < ball[0] < ARENA[1] - 0.6 and ARENA[2] + 0.6 < ball[1] < ARENA[3] - 0.6:
                break
    kh = rng.uniform(-math.pi, math.pi) if kick_heading is None else kick_heading
    goal = None
    if goal_dist is not None:
        if kick_heading is None:
            kh = wrap_angle(math.atan2(ball[1] - y, ball[0] - x) + math.radians(float(rng.choice(GOAL_APPROACH_DEG))))
        goal = place_goal(sim, (ball[0] + goal_dist * math.cos(kh), ball[1] + goal_dist * math.sin(kh)), kh)
    sim.data.qpos[sim.bqa:sim.bqa + 7] = [ball[0], ball[1], 0.035, 1, 0, 0, 0]
    sim.data.qvel[sim.bva:sim.bva + 6] = 0
    mujoco.mj_forward(sim.model, sim.data)
    if pose_src is not None:
        pose_src.reset(sim, seed=int(rng.integers(1 << 30)) if pose_src.name != "gt" else 0)   # a mission starts from a known pose
    if ball_src is not None:   # camera ball: re-anchored on the mission's pose source, starts unseen
        ball_src.pose_src = pose_src or GroundTruthProvider(sim)
        ball_src.reset(hide_s=hide_s)   # --hide-ball: same not-found test the battery runs
    if goal_src is not None and goal is not None:   # Stage 4: the supervisor gets WHICH goal, the camera WHERE
        from camera_goal import assign_target
        goal_src.pose_src = pose_src or GroundTruthProvider(sim)
        goal_src.reset(target=assign_target((goal.cx, goal.cy)), hide=hide_goal)
    else:
        goal_src = None
    return Mission(sim, kick, None if goal_src is not None else kh, log, foot=foot, precision_session=precision,
                   goal=goal, pose_src=pose_src, ball_src=ball_src, goal_src=goal_src)


def setup_goal(sim, name="goal_a"):
    """Cache the goal's mocap slot and the geom sets goal_contacts() needs (goal scene only)."""
    m = sim.model
    body = m.body(name).id
    sim.goal_name, sim.goal_mocap = name, int(m.body_mocapid[body])
    sim.post_geoms = {m.geom(f"{name}_post_left").id, m.geom(f"{name}_post_right").id}
    sim.ball_geom = m.geom("ball_geom").id
    ball_body = m.geom_bodyid[sim.ball_geom]
    sim.robot_geoms = {g for g in range(m.ngeom)
                       if m.body_rootid[m.geom_bodyid[g]] not in (0, ball_body) and m.body_mocapid[m.geom_bodyid[g]] < 0}
    # Render statistics: BAM's MujocoController calls mj_setConst, which recomputes extent/center
    # from the parked goals (+-50 m -> extent 100 m: blocky shadows, black horizon lines). Restore
    # the scene file's pinned <statistic>. extent/center are render-only (the solver uses meaninertia).
    spec = mujoco.MjSpec.from_file(getattr(sim, "scene_path", SCENES["allcollisions_ball_goal"]))
    m.stat.extent, m.stat.center[:] = spec.stat.extent, spec.stat.center


FIELD_INSET_M = 0.5   # the duck's geofence sits this far inside the boards


def field_from_model(m):
    """The field's lines (x_min, x_max, y_min, y_max): the boards' inner faces (field.xml, 6 m) or the
    visual boundary walls' centre planes (field4.xml, 4 m), read back from the compiled model."""
    def face(name, axis, sign):
        g = m.geom(name)
        return float(g.pos[axis] - sign * g.size[axis])
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "field_board_end_neg_left") >= 0:
        return (face("field_board_end_neg_left", 0, -1), face("field_board_end_pos_left", 0, 1),
                face("field_board_side_right", 1, -1), face("field_board_side_left", 1, 1))
    return (float(m.geom("field_wall_end_neg").pos[0]), float(m.geom("field_wall_end_pos").pos[0]),
            float(m.geom("field_wall_side_right").pos[1]), float(m.geom("field_wall_side_left").pos[1]))


def setup_field(sim):
    """Field scene: board geoms for contact checks, both goals parked in their mouths (goal_a at
    +x, goal_b at -x, each facing out of the field). Call after setup_goal (which restores the
    render statistics). Returns the geofence = the field inset by FIELD_INSET_M."""
    m, d = sim.model, sim.data
    # contact objects: the field's COLLIDABLE geoms (6 m: boards + goal boxes; 4 m: the corner posts --
    # its boundary wall is visual only)
    sim.board_geoms = {g for g in range(m.ngeom) if (m.geom(g).name or "").startswith("field_") and m.geom_contype[g]}
    fx0, fx1, fy0, fy1 = field_from_model(m)
    for name, x, yaw in (("goal_a", fx1, 0.0), ("goal_b", fx0, math.pi)):
        mid = int(m.body_mocapid[m.body(name).id])
        d.mocap_pos[mid] = [x, 0.0, 0.0]
        d.mocap_quat[mid] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    sim.field = (fx0, fx1, fy0, fy1)
    return (fx0 + FIELD_INSET_M, fx1 - FIELD_INSET_M, fy0 + FIELD_INSET_M, fy1 - FIELD_INSET_M)


def duck_board_contact(sim):
    d = sim.data
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        if (g1 in sim.board_geoms and g2 in sim.robot_geoms) or (g2 in sim.board_geoms and g1 in sim.robot_geoms):
            return True
    return False


def place_goal(sim, centre, into_yaw):
    """Move the goal so its goal-line centre is at `centre`, facing `into_yaw`; returns the Goal
    as the compiled model reports it (opening/post radius are read back, never hand-copied)."""
    m, d = sim.model, sim.data
    d.mocap_pos[sim.goal_mocap] = [centre[0], centre[1], 0.0]
    d.mocap_quat[sim.goal_mocap] = [math.cos(into_yaw / 2), 0.0, 0.0, math.sin(into_yaw / 2)]
    mujoco.mj_forward(m, d)
    lp = d.geom_xpos[m.geom(f"{sim.goal_name}_post_left").id]
    rp = d.geom_xpos[m.geom(f"{sim.goal_name}_post_right").id]
    r = float(m.geom_size[m.geom(f"{sim.goal_name}_post_left").id][0])
    return Goal.from_posts(lp[:2], rp[:2], r, into_yaw)


def goal_contacts(sim):
    """(ball touching a post, duck touching a post) this step."""
    d, ball_post, duck_post = sim.data, False, False
    for i in range(d.ncon):
        g1, g2 = int(d.contact[i].geom1), int(d.contact[i].geom2)
        if g1 in sim.post_geoms or g2 in sim.post_geoms:
            other = g2 if g1 in sim.post_geoms else g1
            ball_post |= other == sim.ball_geom
            duck_post |= other in sim.robot_geoms
    return ball_post, duck_post


def set_feet(sim, foot):
    """Kicking/support foot sites and their HOME positions (trunk yaw frame), read at the reset stand."""
    sim.kick_site, sim.support_site = f"{foot}_foot", ("left_foot" if foot == "right" else "right_foot")
    sim.home_foot, sim.home_lfoot = sim.site_local(sim.kick_site), sim.site_local(sim.support_site)


def run_viewer(args):
    import mujoco.viewer
    sim = KickSim(args.velstand, SCENES[args.scene])
    kick = ort.InferenceSession(args.kick)
    precision = ort.InferenceSession(args.precision) if args.precision else None
    sim.reset(0, 0, 0)
    set_feet(sim, args.foot)
    if args.goal_dist is not None or args.scene in ("field", "field4"):
        setup_goal(sim)
    if args.scene in ("field", "field4"):
        sim.arena = setup_field(sim)
    pose_src = None if args.pose == "gt" else make_provider(args.pose, sim, imu_error=not args.no_imu_error, calib=args.odom_calib)
    rng = np.random.default_rng(args.seed)
    out = f"logs/kick_mission/{time.strftime('%Y-%m-%d_%H-%M-%S')}_viewer"
    os.makedirs(out, exist_ok=True)
    ball = tuple(float(v) for v in args.ball.split(",")) if args.ball else None
    kh = math.radians(args.kick_heading) if args.kick_heading is not None else None
    log = RunLog(echo=not args.auto)
    # Duck-cam: the head camera mounted exactly as the perception stack has it (apply_profile: the
    # board's rotation and fovy off the tof site, which also undoes the MJCF camera facing backwards).
    # With --ball-src camera, CameraBall applies the same profile to the same camera; either way the
    # viewer's fixed camera IS the detector's camera.
    from mjlab_microduck.sim import board_profiles
    from mjlab_microduck.sim.camera import apply_profile
    head_cam = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
    ball_cam = None
    if args.ball_src == "camera":
        from camera_ball import CameraBall
        ball_cam = CameraBall(sim, None, profile=args.profile)
    else:
        apply_profile(sim.model, head_cam, board_profiles.get(args.profile))
    goal_cam = None
    if args.goal_src == "camera":
        from camera_goal import CameraGoal
        goal_cam = CameraGoal(sim, None, profile=args.profile)
    m = new_mission(sim, kick, rng, log, ball, kh, precision, args.foot, args.goal_dist, pose_src=pose_src,
                    ball_src=ball_cam, hide_s=args.hide_ball,
                    goal_src=goal_cam, hide_goal=args.hide_goal)
    n, t_mission, t_done, tally = 0, sim.t, None, {"kicked": 0, "missed": 0, "aborted": 0, "falls": 0}
    goals = {"goal": 0, "post": 0, "miss": 0, "no_cross": 0}

    def report(m):
        r = m.result
        if r.get("aborted") or m.state != "DONE":
            tally["aborted"] += 1
            outcome = f"ABORTED ({r.get('aborted', 'timeout in ' + m.state)})"
        elif (r.get("peak_ball_fwd") or 0) > 0.05:
            tally["kicked"] += 1
            de = r.get("kick_dir_err_deg")
            if m.goal is not None:
                outcome = (f"{r['goal_outcome'].upper():8s} ball {r['peak_ball_fwd']:.2f} m/s"
                           + (f", {r['goal_lateral_mm']:+4.0f} mm at the line in {r['goal_t_line_s']:.1f} s"
                              if r.get("goal_lateral_mm") is not None else "")
                           + (" (post, in)" if r["goal_outcome"] == "post" and r.get("goal_went_in") else ""))
            else:
                outcome = (f"KICKED  ball {r['peak_ball_fwd']:.2f} m/s, rolled {r.get('ball_travel', 0):.2f} m"
                           + (f", {de:+.0f} deg off the arrow" if de is not None else ""))
        else:
            tally["missed"] += 1
            outcome = "MISSED (no kick)"
        if m.goal is not None and r.get("goal_outcome") and not r.get("aborted"):
            goals[r["goal_outcome"]] += 1
        tally["falls"] += r.get("falls", 0)
        mode = {"precision": "step", "precision->pulse fallback": "step->pulse", "pulse": "pulse"}[r["approach_mode"]]
        tail = (f"[goals {goals['goal']}, posts {goals['post']}, misses {goals['miss']}, short {goals['no_cross']}, "
                f"falls {tally['falls']}]" if m.goal is not None else
                f"[tally: {tally['kicked']} kicked, {tally['missed']} missed, {tally['aborted']} aborted, "
                f"{tally['falls']} falls]")
        print(f"  mission {n + 1:2d}: {outcome:58s} [{mode}] aligned to ({r.get('align_ex_mm', float('nan')):+.0f}, "
              f"{r.get('align_ey_mm', float('nan')):+.0f}) mm in {r.get('pulses', '-')} pulses   {tail}", flush=True)

    print(f"\nKeys (type in THIS terminal): N = new mission (ball re-placed), P = push, C = duck-cam ({args.profile}) "
          f"/ V = free view, Q = quit\nball source: {args.ball_src}"
          + ("  (head-down re-observe is camera-mode only)" if args.ball_src != "camera" else "")
          + (f"\nAuto mode: {args.auto} missions back to back\n" if args.auto else "\n"))
    with ip.TerminalInput() as term, \
            mujoco.viewer.launch_passive(sim.model, sim.data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = sim.trunk_body
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 1.2, -30, 135
        duck_cam = False

        def set_view(on):
            with viewer.lock():
                if on:
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    viewer.cam.fixedcamid = head_cam
                else:   # back to the free (tracking) 3rd-person view, where it was
                    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                    viewer.cam.trackbodyid = sim.trunk_body
            print(f"  view: {'DUCK CAM (' + args.profile + ', vfov ' + format(sim.model.cam_fovy[head_cam], '.1f') + ' deg)' if on else 'FREE'}",
                  flush=True)
        quit_req = False
        while viewer.is_running() and not quit_req:
            t0 = time.time()
            for key in term.get_keys():
                if key == "q":
                    quit_req = True
                elif key == "c":
                    duck_cam = not duck_cam
                    set_view(duck_cam)
                elif key == "v" and duck_cam:
                    duck_cam = False
                    set_view(False)
                elif key == "p":
                    a = rng.uniform(0, 2 * math.pi)
                    sim.push(1.0 * math.cos(a), 1.0 * math.sin(a))
                    log.event({"t": round(sim.t, 3), "event": "PUSH"})
                elif key == "n":
                    sim.policy.ort_session = m.walk_session
                    log.save(f"{out}/mission{n}")
                    n += 1
                    log = RunLog()
                    m = new_mission(sim, kick, rng, log, precision=precision, foot=args.foot, goal_dist=args.goal_dist,
                                    pose_src=pose_src, ball_src=ball_cam, hide_s=args.hide_ball,
                    goal_src=goal_cam, hide_goal=args.hide_goal)
            if args.auto:
                over = m.state == "DONE" or sim.t - t_mission > 60.0
                if over and t_done is None:
                    t_done = sim.t
                    sim.policy.ort_session = m.walk_session
                    report(m)
                if t_done is not None and sim.t - t_done > 1.5:  # a beat of standing between missions
                    log.save(f"{out}/mission{n}")
                    n += 1
                    if n >= args.auto:
                        print(f"\n  {args.auto} missions: {tally['kicked']} kicked, {tally['missed']} missed, "
                              f"{tally['aborted']} aborted, {tally['falls']} falls")
                        if args.goal_dist is not None:
                            print(f"  goal at {args.goal_dist:.2f} m: {goals['goal']} goals, {goals['post']} post hits, "
                                  f"{goals['miss']} misses, {goals['no_cross']} short")
                        break
                    log = RunLog(echo=False)
                    m = new_mission(sim, kick, rng, log, precision=precision, foot=args.foot, goal_dist=args.goal_dist,
                                    pose_src=pose_src, ball_src=ball_cam, hide_s=args.hide_ball,
                    goal_src=goal_cam, hide_goal=args.hide_goal)
                    t_mission, t_done = sim.t, None
            twist = m.tick() if m.state not in ("DONE",) and t_done is None else (0.0, 0.0, 0.0)
            sim.set_twist(twist)
            sim.step()
            if pose_src is not None:
                pose_src.update(sim)
            if duck_cam:
                viewer.user_scn.ngeom = 0     # the detector's frame has no overlays; neither does the duck-cam
            else:
                draw_mission(viewer.user_scn, m, sim)
            viewer.sync()
            time.sleep(max(0.0, CONTROL_DT - (time.time() - t0)))
    from viewer_close import wait_viewer_closed   # join the viewer thread: no GLFW warning at exit
    wait_viewer_closed(viewer)
    log.save(f"{out}/mission{n}")
    print(f"logs: {out}/")


def run_headless(args):
    sim = KickSim(args.velstand, SCENES[args.scene])
    kick = ort.InferenceSession(args.kick)
    precision = ort.InferenceSession(args.precision) if args.precision else None
    sim.reset(0, 0, 0)
    set_feet(sim, args.foot)
    if args.goal_dist is not None or args.scene in ("field", "field4"):
        setup_goal(sim)
    if args.scene in ("field", "field4"):
        sim.arena = setup_field(sim)
        print(f"field: boards {sim.field}, geofence {sim.arena}")
    pose_src = None if (args.pose == "gt" and not args.dropout) else make_provider(args.pose, sim, imu_error=not args.no_imu_error, calib=args.odom_calib)
    print(f"pose source: {args.pose}" + (f" (IMU yaw error {'off' if args.no_imu_error else 'on'}, calib {args.odom_calib})" if args.pose != "gt" else "")
          + (f", dropout {args.dropout}" if args.dropout else ""))
    print(f"{args.foot} (kicking) foot at HOME, trunk yaw frame: ({sim.home_foot[0]*1000:.1f}, {sim.home_foot[1]*1000:.1f}) mm")
    rng = np.random.default_rng(args.seed)
    out = unique_dir(f"logs/kick_mission/{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.foot}"
                     + (f"_goal{args.goal_dist}" if args.goal_dist is not None else "") + f"_{args.scene}_{args.pose}"
                     + ("_cam" if args.ball_src == "camera" else "") + ("_goalcam" if args.goal_src == "camera" else "")
                     + ("_dropout" if args.dropout else ""))
    print(f"velstand={args.velstand}\nkick={args.kick}\nprecision={args.precision} (pulse aligner = fallback)\nscene={args.scene}  logs -> {out}/")
    print(f"kicking foot {args.foot}: precision stance shift {PRECISE_STANCE_SHIFT_M[args.foot]*1000:+.1f} mm along the kick line; "
          f"aim offset {math.degrees(KICK_AIM_OFFSET[args.foot]):+.1f} deg (+ = left)")
    ball_cam = None
    if args.ball_src == "camera":
        from camera_ball import CameraBall
        ball_cam = CameraBall(sim, None, profile=args.profile)
        print(f"ball source: camera ({args.profile}, ray->plane, K fx={ball_cam.cam.K['fx']:.1f} at "
              f"{ball_cam.cam.w}x{ball_cam.cam.h})" + (f", ball hidden {args.hide_ball} s from the first re-observe" if args.hide_ball else ""))
    goal_cam = None
    if args.goal_src == "camera":
        if args.goal_dist is None:
            raise SystemExit("--goal-src camera needs --goal-dist (a goal to perceive)")
        from camera_goal import CameraGoal, assign_target
        goal_cam = CameraGoal(sim, None, profile=args.profile)
        print(f"goal source: camera ({args.profile}, 230 mm post-spacing fit; target assigned on a 0.25 m grid)"
              + (f", goal hidden: {args.hide_goal}" if args.hide_goal else ""))
    rows = []
    only = None if args.only_runs is None else {int(v) for v in args.only_runs.split(",")}
    if args.reloc:
        import play as pl
        lm_fixed = {"-x": pl.field_landmarks(sim)["-x"]}   # goal_b: the only goal FIXED in the Stage 4 field battery
        print(f"fall re-localization protocol ON (play.py PlaySupervisor, single-kick, Stage 4 missions); landmark "
              f"{lm_fixed} (goal_a is placed per run: not a landmark)")
    for k in range(args.runs):
        sim.reset(0.0, 0.0, rng.uniform(-math.pi, math.pi))
        bd, bb = rng.uniform(1.0, 1.8), rng.uniform(-math.pi, math.pi)
        kh = rng.uniform(-math.pi, math.pi)   # drawn in every mode, so the default rng stream is unchanged
        ball = (bd * math.cos(bb), bd * math.sin(bb))
        goal, approach = None, None
        if args.goal_dist is not None:
            # stratified approach angle (duck walk-in bearing vs ball->goal line), cycled per run
            approach = GOAL_APPROACH_DEG[k % len(GOAL_APPROACH_DEG)]
            kh = wrap_angle(bb + math.radians(approach))
            goal = place_goal(sim, (ball[0] + args.goal_dist * math.cos(kh), ball[1] + args.goal_dist * math.sin(kh)), kh)
        if only is not None and k not in only:
            continue                                  # the rng draws above keep every later run identical
        sim.data.qpos[sim.bqa:sim.bqa + 7] = [*ball, 0.035, 1, 0, 0, 0]
        sim.data.qvel[sim.bva:sim.bva + 6] = 0
        mujoco.mj_forward(sim.model, sim.data)
        log = RunLog(echo=args.verbose)
        if pose_src is not None:
            pose_src.reset(sim, seed=k)
            pose_src.dropouts = dropouts_for(args)
        ball_src = None
        if args.ball_src == "camera":
            ball_cam.pose_src = pose_src or GroundTruthProvider(sim)
            ball_cam.reset(hide_s=args.hide_ball)
            ball_src = ball_cam
        goal_src = None
        if goal_cam is not None:     # Stage 4: WHICH goal is assigned (0.25 m grid); WHERE comes from the camera
            goal_cam.pose_src = pose_src or GroundTruthProvider(sim)
            goal_cam.reset(target=assign_target((goal.cx, goal.cy)), hide=args.hide_goal)
            goal_src = goal_cam
        sup_sim = TruthGuard(sim) if args.estimated_only else sim   # Stage 4: truth for scoring only, enforced
        if args.reloc:
            m = pl.PlaySupervisor(sup_sim, kick, precision, args.foot, pose_src, ball_src, goal_src, goal, None, lm_fixed,
                                  log, estimated_only=args.estimated_only, hide_goal=args.hide_goal, routine_fix=False,
                                  single=True, target=assign_target((goal.cx, goal.cy)), mission_play=False)
        else:
            m = Mission(sup_sim, kick, None if goal_src is not None else kh, log, foot=args.foot, precision_session=precision,
                        goal=goal, pose_src=pose_src, ball_src=ball_src, goal_src=goal_src, estimated_only=args.estimated_only)
        while m.state not in ("DONE", "OVER") and sim.t < args.timeout:
            twist = m.tick()
            sim.set_twist(twist)
            (x, y, yaw), tilt, z = sim.pose()
            bxy, _ = sim.ball()
            rf, lf = sim.site_local("right_foot"), sim.site_local("left_foot")
            log.trace.append({"t": round(sim.t, 3), "state": m.state, "x": round(x, 4), "y": round(y, 4),
                              "yaw": round(yaw, 4), "tilt_deg": round(tilt, 1), "trunk_z": round(z, 4),
                              "cmd_vx": round(twist[0], 3), "cmd_vy": round(twist[1], 3), "cmd_wz": round(twist[2], 3),
                              "ball_x": round(float(bxy[0]), 4), "ball_y": round(float(bxy[1]), 4),
                              "rfoot_x": round(float(rf[0]), 4), "rfoot_y": round(float(rf[1]), 4),
                              "lfoot_x": round(float(lf[0]), 4), "lfoot_y": round(float(lf[1]), 4)})
            if pose_src is not None:
                e = pose_src.get(sim.t)
                log.trace[-1].update({"est_x": None if e.pose is None else round(e.pose[0], 4),
                                      "est_y": None if e.pose is None else round(e.pose[1], 4),
                                      "est_yaw": None if e.pose is None else round(e.pose[2], 4),
                                      "est_lost": e.lost, "est_age_s": round(min(e.age_s, 99.0), 3)})
            sim.step()
            if pose_src is not None:
                pose_src.update(sim)
        if args.reloc:                            # the supervisor's view of the run: its last mission + the protocol
            sim.policy.ort_session = m.walk_session
            res = dict(m.last_result or {})
            if m.state != "OVER":
                res["timeout_in"] = m.state if m.state != "MISSION" else m.mission.state
            elif m.over not in ("done", None) and not res.get("aborted"):
                res["aborted"] = m.over
            res.update(play_falls=m.falls, relocs=m.relocs, kicks_unlocalized=m.kicks_unlocalized, missions=m.missions)
            m.result = res
        elif m.state != "DONE":
            sim.policy.ort_session = m.walk_session
            m.result["timeout_in"] = m.state
        r = {"run": k, "ball_dist_m": round(bd, 2), **m.result}
        if ball_cam is not None:
            r["cam_looks"] = dict(ball_cam.stats)
            ball_cam.unhide()
        if goal_cam is not None:
            r["goal_cam_looks"] = dict(goal_cam.stats)
            goal_cam.unhide()
        if approach is not None:
            r["approach_deg"] = approach
        if hasattr(pose_src, "summary"):          # --pose mapd: what the real mapd did this run
            r.update(pose_src.summary())
        rows.append(r)
        log.save(f"{out}/run{k}")
        print(f"  run {k}: ball {bd:.2f} m away, kick heading {math.degrees(kh):+4.0f}deg -> " +
              ", ".join(f"{a}={b}" for a, b in r.items() if a not in ("run", "ball_dist_m")), flush=True)
    al = [r for r in rows if r.get("aligned")]
    print(f"\n  aligned within +-{ALIGN_TOL*1000:.0f} mm / {math.degrees(ALIGN_HEADING_TOL):.0f} deg: {len(al)}/{len(rows)}; "
          f"kicked (peak > 0.05 m/s): {sum((r.get('peak_ball_fwd') or 0) > 0.05 for r in rows)}/{len(rows)}; "
          f"falls: {sum(r.get('falls', 0) for r in rows)}; ball disturbed before kick: "
          f"{sum(r.get('ball_disturbed', 0) > 0 for r in rows)} runs; median mission time "
          f"{np.median([r['t_done'] for r in rows if 't_done' in r]) if any('t_done' in r for r in rows) else float('nan'):.1f} s")
    modes = {}
    for r in rows:
        modes[r["approach_mode"]] = modes.get(r["approach_mode"], 0) + 1
    print(f"  approach mode: {modes}")
    if args.goal_dist is not None:
        print_goal_summary(rows, args.goal_dist, args.foot)
    if pose_src is not None and pose_src.name != "gt":
        print_pose_gap(rows)
    if hasattr(pose_src, "shim"):
        pose_src.shim.close()


def unique_dir(base):
    """A fresh log directory: batteries launched in the same second must not share one."""
    out, n = base, 1
    while True:
        try:
            os.makedirs(out)
            return out
        except FileExistsError:
            n += 1
            out = f"{base}_{n}"


def dropouts_for(args):
    """--dropout T0,DUR: the pose link is down from T0 s after each mission start for DUR s."""
    if not args.dropout:
        return []
    t0, dur = (float(v) for v in args.dropout.split(","))
    return [(t0, t0 + dur)]


def print_pose_gap(rows):
    """Estimated-vs-truth at the kick swap-in, and how the pose behaved over the battery."""
    sw = [r for r in rows if r.get("pose_err_mm") is not None]
    def q(vals, f=lambda v: v):
        vals = [f(v) for v in vals]
        return (f"median {np.median(vals):.1f}, p90 {np.percentile(vals, 90):.1f}, max {max(vals):.1f}"
                if vals else "n/a")
    print(f"\n  POSE GAP at kick swap-in ({len(sw)}/{len(rows)} missions reached it), estimate vs truth:")
    print(f"    position error mm: {q([r['pose_err_mm'] for r in sw])}")
    print(f"    |yaw error| deg:   {q([r['pose_err_yaw_deg'] for r in sw], abs)}")
    print(f"    TRUE ball placement at swap (supervisor believed |ex|<=12/20, |ey|<=12 mm): "
          f"|ex| {q([r['true_align_ex_mm'] for r in sw], abs)}; |ey| {q([r['true_align_ey_mm'] for r in sw], abs)}")
    md = [r for r in rows if "mapd_corrections" in r]
    if md:
        print(f"    mapd: corrections/run {q([r['mapd_corrections'] for r in md])}; keyframes/run "
              f"{q([r['mapd_keyframes'] or 0 for r in md])}; runs with any correction "
              f"{sum(r['mapd_corrections'] > 0 for r in md)}/{len(md)}; lost at the end {sum(bool(r['mapd_lost']) for r in md)}")
    lost = [r for r in rows if r.get("pose_lost")]
    print(f"    pose lost in {len(lost)} missions; aborted pose_lost {sum(r.get('aborted') == 'pose_lost' for r in rows)}; "
          f"resumed {sum(1 for r in lost if r.get('aborted') != 'pose_lost')}")


def print_goal_summary(rows, goal_dist, foot):
    """The GoalKick brief's per-foot lines: goals, post hits, miss distance, kicks not taken, bumps, falls."""
    def line(rs, label):
        kicked = [r for r in rs if (r.get("peak_ball_fwd") or 0) > 0.05 and not r.get("aborted")]
        oc = {o: sum(r.get("goal_outcome") == o for r in kicked) for o in ("goal", "post", "miss", "no_cross")}
        post_in = sum(r.get("goal_outcome") == "post" and r.get("goal_went_in") for r in kicked)
        lat = [r["goal_lateral_mm"] for r in kicked if r.get("goal_lateral_mm") is not None]
        mb = [r["goal_miss_by_mm"] for r in kicked if r.get("goal_outcome") == "miss"]
        tl = [r["goal_t_line_s"] for r in kicked if r.get("goal_t_line_s") is not None]
        worst = max(lat, key=abs) if lat else float("nan")
        print(f"  {label:14s} n={len(rs):3d}  GOALS {oc['goal']:3d}  posts {oc['post']:2d} ({post_in} in)  "
              f"misses {oc['miss']:2d}  short {oc['no_cross']:2d} | lateral at line median "
              f"{np.median(lat) if lat else float('nan'):+5.0f} mm, worst {worst:+5.0f}"
              + (f", misses outside the post by median {np.median(mb):.0f} mm (max {max(mb):.0f})" if mb else "")
              + f" | time to line {np.median(tl) if tl else float('nan'):.1f} s"
              f" | no kick {sum(1 for r in rs if (r.get('peak_ball_fwd') or 0) <= 0.05 and not r.get('aborted'))}"
              f", aborted {sum(1 for r in rs if r.get('aborted') or r.get('timeout_in'))}"
              f", bumped {sum(r.get('ball_disturbed', 0) > 0 for r in rs)}, falls {sum(r.get('falls', 0) for r in rs)}"
              f", duck hit post {sum(bool(r.get('duck_post_contact')) for r in rs)}")
    print(f"\n  GOAL SUMMARY ({foot} foot, goal {goal_dist:.2f} m past the ball, 210 mm opening):")
    line(rows, "all")
    for a in GOAL_APPROACH_DEG:
        rs = [r for r in rows if r.get("approach_deg") == a]
        if rs:
            line(rs, f"approach {a:+d}")
    ae = [abs(r["aim_err_deg"]) for r in rows if r.get("aim_err_deg") is not None]
    if ae:
        print(f"  goal perception: |aim error| (perceived vs true ball->goal line at swap-in) median {np.median(ae):.2f}, "
              f"p90 {np.percentile(ae, 90):.2f}, max {max(ae):.2f} deg over {len(ae)} kicks; heading update at the "
              f"re-observe |median| {np.median([abs(r['kh_update_deg']) for r in rows if 'kh_update_deg' in r] or [float('nan')]):.2f} deg; "
              f"goal_not_found aborts {sum(r.get('aborted') == 'goal_not_found' for r in rows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("velstand", nargs="?", default=DEFAULT_VELSTAND,
                    help="VelStand ONNX (default: shipped HeadJamRecover 4250); give only <kick> to use it")
    ap.add_argument("kick")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scene", choices=list(SCENES), default="allcollisions_ball")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--ball", default=None, help='viewer: "x,y" ball position (default: random 1.0-1.8 m away)')
    ap.add_argument("--kick-heading", type=float, default=None, help="viewer: kick direction, deg (default: random)")
    ap.add_argument("--auto", type=int, default=0, help="viewer: run this many missions back to back, with a tally")
    ap.add_argument("--foot", choices=("right", "left"), default="right",
                    help="kicking foot of the kick ONNX (sets the stance side and that foot's calibrations)")
    ap.add_argument("--precision", default=None,
                    help="PrecisionStep ONNX for the final approach (pulse aligner stays as the fallback)")
    ap.add_argument("--calib", choices=tuple(CALIBRATIONS), default="v1",
                    help="which kick generation's stance/aim calibrations to use (v1 = BallKick v1 winners)")
    ap.add_argument("--goal-dist", type=float, default=None,
                    help="GoalKick: a 210 mm goal this many m past the ball on the kick line (switches to the goal "
                         "scene); headless cycles approach angles over GOAL_APPROACH_DEG")
    ap.add_argument("--pose", choices=("gt", "odom", "mapd"), default="gt",
                    help="supervisor pose source (rung 6): gt = simulator truth (published baselines), odom = contact "
                         "odometry + IMU from a known start (pose_provider.py)")
    ap.add_argument("--no-imu-error", action="store_true", help="odom: perfect IMU heading (the measured yaw error off)")
    ap.add_argument("--ball-src", choices=("gt", "camera"), default="gt",
                    help="ball source: ground truth, or the head camera (relative line-up + re-observe)")
    ap.add_argument("--profile", default="face-board-v1", help="camera board profile (sim/board_profiles.py)")
    ap.add_argument("--hide-ball", type=float, default=0.0,
                    help="camera: grey the ball out for this many seconds from the first re-observe (inf = for good)")
    ap.add_argument("--goal-src", choices=("gt", "camera"), default="gt",
                    help="goal source (Stage 4): gt = the kick heading as placed; camera = the kick heading from the ball "
                         "to the camera-measured goal centre (camera_goal.py)")
    ap.add_argument("--estimated-only", action="store_true",
                    help="Stage 4 cutover: refuse ground-truth pose/ball/goal and run the supervisor on a TruthGuard sim "
                         "(sim.pose()/sim.ball() raise outside scoring)")
    ap.add_argument("--hide-goal", choices=("all", "look"), default=None,
                    help="camera goal behaviour test: posts dark from the start (all) or from the pre-stance re-observe (look)")
    ap.add_argument("--odom-calib", choices=tuple(ODOM_CALIBS), default="none",
                    help="odom: versioned odometry calibration (stride_v1 = +1.9 %% stride scale)")
    ap.add_argument("--dropout", default=None, help='"T0,DUR": pose link down from T0 s after each mission start, DUR s')
    ap.add_argument("--only-runs", default=None, help="comma list of run indices to play (the rng stream is kept: a replay)")
    ap.add_argument("--reloc", action="store_true",
                    help="wrap the mission in play.py's fall re-localization protocol (landmark: the field's fixed goal_b)")
    args = ap.parse_args()
    if args.goal_dist is not None and args.scene not in ("allcollisions_ball_goal", "field", "field4"):
        args.scene = "allcollisions_ball_goal"
    apply_calibration(args.calib)
    run_viewer(args) if args.viewer else run_headless(args)


if __name__ == "__main__":
    main()
