# OmniHop (2026-11-24): one two-foot hop on request, then land and stand
# =============================================================================
# Command contract (61-d unchanged): twist slots = ESTIMATED remaining offset to the
# hop target in the trunk yaw frame [dx, dy, 0]; body-command slot 0 (body x, mirror-
# invariant) = hop-request pulse (1.0 for PULSE_S after a per-episode delay, else 0);
# every other head/body slot 0. One state machine (hop_update) advances once per env
# step and feeds the terminations, rewards, command and obs.
#
# Estimator drift (brief 2026-11-19): the supervisor's pose estimate drives the target.
# In a body-frame remaining-offset command a constant heading bias cancels exactly
# (R(-(yaw+b)) R(yaw0+b) = R(yaw0-yaw)), so only (1) a per-episode odometry SCALE bias
# on the displacement and (2) a touchdown JUMP of the estimate reach the policy; plus
# (3) a per-episode gyro bias on the IMU obs (gravity tilt offset = the existing
# per-env IMU misalignment). Rewards judge the command the policy is given.

HOP_PULSE_S = 0.6


def _hop_state(env: ManagerBasedRlEnv) -> dict:
    if not hasattr(env, "_hop"):
        n, d = env.num_envs, env.device
        z = lambda *s, **k: torch.zeros(n, *s, device=d, **k)
        env._hop = {
            "start": z(2), "yaw0": z(), "target_b": z(2),       # target in the START yaw frame
            "req": z(dtype=torch.bool), "t0": z(),               # hop requested, pulse start (s)
            "scale": z(), "jump": z(2), "gyro_bias": z(3),       # drift model
            "air": z(dtype=torch.long), "clear": z(), "lift_tilt": z(),
            "base": z(2), "base_ok": z(2, dtype=torch.bool),     # per-foot site z when grounded
            "hops": z(dtype=torch.long), "landed": z(dtype=torch.bool),
            "ev_land": z(), "ev_extra": z(), "ev_unreq": z(), "land_err": z(),
            "flight_steps": z(), "best_clear": z(),
            "swap_act": z(14), "swap": z(dtype=torch.bool),     # v4: VelStand-like last action at swap-in
            "prev_d": z(),                                       # v6: est remaining distance, previous step
            "start_ok": z(dtype=torch.bool),                     # v9: start = feet midpoint, set on 1st update
            "step": -1,
        }
    return env._hop


def _hop_t(env: ManagerBasedRlEnv) -> torch.Tensor:
    return env.episode_length_buf.float() * env.step_dt


def hop_pulse(env: ManagerBasedRlEnv) -> torch.Tensor:
    st = _hop_state(env)
    t = _hop_t(env)
    return st["req"] & (t >= st["t0"]) & (t < st["t0"] + HOP_PULSE_S)


def _hop_window(env: ManagerBasedRlEnv, grace: float = 0.3) -> torch.Tensor:
    st = _hop_state(env)
    t = _hop_t(env)
    return st["req"] & (t >= st["t0"]) & (t < st["t0"] + HOP_PULSE_S + grace)


def _tilt(robot: Entity) -> torch.Tensor:
    g = robot.data.projected_gravity_b
    return torch.acos((-g[:, 2]).clamp(-1.0, 1.0))


def _hop_feet_mid(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Stance midpoint (world xy): mean of the two foot sites -- the hop YARDSTICK (Dillon 2026-11-27)."""
    robot: Entity = env.scene["robot"]
    if not hasattr(env, "_hop_site_ids"):
        env._hop_site_ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    return torch.nan_to_num(robot.data.site_pos_w[:, env._hop_site_ids, :2].mean(dim=1), nan=0.0)


def hop_est_offset(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Estimated remaining offset (trunk yaw frame): R(yaw0-yaw) target - (1+k) R(-yaw) disp - jump.
    v9 YARDSTICK: disp is the STANCE MIDPOINT's displacement (feet), not the trunk's -- v7/v8 showed the
    feet stay within ~1 mm of touchdown while the trunk re-centres, and the "back hop" was a trunk lean
    (trunk 9-13 mm back, feet 3-5 mm forward). Heading frame stays the trunk yaw. Until the first update
    after a reset sets the feet start (start_ok), disp is 0 (the offset is the target itself)."""
    st = _hop_state(env)
    robot: Entity = env.scene["robot"]
    pos = torch.where(st["start_ok"].unsqueeze(1), _hop_feet_mid(env), st["start"])
    yaw = _yaw_from_quat_wxyz(robot.data.root_link_quat_w)
    tx, ty = world_to_yaw_frame(*_yaw_frame_to_world(st["target_b"][:, 0], st["target_b"][:, 1], st["yaw0"]), yaw)
    d = pos - st["start"]
    ddx, ddy = world_to_yaw_frame(d[:, 0], d[:, 1], yaw)
    k = 1.0 + st["scale"]
    j = st["jump"] * st["landed"].float().unsqueeze(1)
    out = torch.stack([tx - k * ddx - j[:, 0], ty - k * ddy - j[:, 1]], dim=1)
    return torch.nan_to_num(out, nan=0.0)


def _yaw_frame_to_world(bx, by, yaw):
    c, s = torch.cos(yaw), torch.sin(yaw)
    return c * bx - s * by, s * bx + c * by


def hop_update(
    env: ManagerBasedRlEnv,
    feet_sensor: str = "feet_ground_contact",
    min_air_steps: int = 3,
    min_clear: float = 0.005,
    lift_tilt_max: float = math.radians(30),
    land_tilt_max: float = math.radians(25),
) -> dict:
    """Advance the hop state machine once per env step (idempotent within a step).

    A flight = both foot geoms off the floor. On touchdown it QUALIFIES as a hop if it
    lasted >= min_air_steps, the lowest foot cleared >= min_clear, and lift-off tilt was
    < lift_tilt_max. Events (one-step flags): ev_land (first hop, inside the request
    window, landed upright), ev_extra (any further hop), ev_unreq (a hop with no request
    or outside the window)."""
    st = _hop_state(env)
    if st["step"] == env.common_step_counter:
        return st
    st["step"] = env.common_step_counter
    robot: Entity = env.scene["robot"]
    new = ~st["start_ok"]                                   # v9: feet-midpoint start, first step after reset
    if new.any():
        st["start"] = torch.where(new.unsqueeze(1), _hop_feet_mid(env), st["start"])
        st["start_ok"] |= new
    for k in ("ev_land", "ev_extra", "ev_unreq"):
        st[k].zero_()
    found = env.scene.sensors[feet_sensor].data.found
    down = (found.reshape(found.shape[0], -1) > 0)[:, :2]
    if not hasattr(env, "_hop_site_ids"):
        env._hop_site_ids = robot.find_sites(("left_foot", "right_foot"), preserve_order=True)[0]
    fz = torch.nan_to_num(robot.data.site_pos_w[:, env._hop_site_ids, 2], nan=0.0)
    st["base"] = torch.where(down, torch.where(st["base_ok"], 0.9 * st["base"] + 0.1 * fz, fz), st["base"])
    st["base_ok"] |= down
    airborne = ~down.any(dim=1)
    tilt = torch.nan_to_num(_tilt(robot), nan=math.pi)
    takeoff = airborne & (st["air"] == 0)
    st["lift_tilt"] = torch.where(takeoff, tilt, st["lift_tilt"])
    st["clear"] = torch.where(takeoff, torch.zeros_like(st["clear"]), st["clear"])
    gap = (fz - st["base"]).min(dim=1).values * st["base_ok"].all(dim=1).float()
    st["clear"] = torch.where(airborne, torch.maximum(st["clear"], gap), st["clear"])
    touchdown = ~airborne & (st["air"] > 0)
    qual = touchdown & (st["air"] >= min_air_steps) & (st["clear"] >= min_clear) & (st["lift_tilt"] < lift_tilt_max)
    in_win = _hop_window(env)
    first = qual & (st["hops"] == 0)
    land_ok = first & in_win & (tilt < land_tilt_max)
    st["ev_unreq"] = (qual & ~in_win & (st["hops"] == 0)).float()
    st["ev_extra"] = (qual & (st["hops"] > 0)).float()
    st["ev_land"] = land_ok.float()
    st["land_err"] = torch.where(land_ok, torch.linalg.norm(hop_est_offset(env), dim=1), st["land_err"])
    st["flight_steps"] = torch.where(first, st["air"].float(), st["flight_steps"])
    st["best_clear"] = torch.where(first, st["clear"], st["best_clear"])
    st["landed"] |= land_ok
    st["hops"] += qual.long()
    st["air"] = torch.where(airborne, st["air"] + 1, torch.zeros_like(st["air"]))
    return st


def reset_hop_target(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    no_hop_prob: float = 0.15,
    in_place_prob: float = 1.0,
    max_fwd: float = 0.04,
    max_side: float = 0.03,
    min_mag_frac: float = 0.25,
    pulse_delay: tuple = (0.0, 0.5),
    drift: bool = True,
    scale_bias: tuple = (-0.019, 0.006),
    jump_max: float = 0.02,
    gyro_bias_max: float = 0.03,
    swap_prob: float = 0.0,
    swap_noise: float = 0.15,
):
    """Sample the episode's hop request + target and the drift draws. Must run AFTER
    set_ground_state (reads the final robot pose from qpos). Directions: in place, or
    one of forward / back / left / right with |d| in [min_mag_frac, 1] x max."""
    if env_ids is None or len(env_ids) == 0:
        return
    env_ids = env_ids.to(env.device)
    st = _hop_state(env)
    robot: Entity = env.scene["robot"]
    n, dev = len(env_ids), env.device
    root = env.sim.data.qpos[env_ids][:, robot.indexing.free_joint_q_adr]
    st["start"][env_ids] = root[:, 0:2]
    st["yaw0"][env_ids] = _yaw_from_quat_wxyz(root[:, 3:7])
    req = torch.rand(n, device=dev) >= no_hop_prob
    st["req"][env_ids] = req
    st["t0"][env_ids] = pulse_delay[0] + (pulse_delay[1] - pulse_delay[0]) * torch.rand(n, device=dev)
    dirs = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=dev)
    pick = dirs[torch.randint(0, 4, (n,), device=dev)]
    cap = torch.where(pick[:, 0] != 0, torch.full((n,), max_fwd, device=dev), torch.full((n,), max_side, device=dev))
    mag = cap * (min_mag_frac + (1.0 - min_mag_frac) * torch.rand(n, device=dev))
    moving = req & (torch.rand(n, device=dev) >= in_place_prob)
    st["target_b"][env_ids] = pick * (mag * moving.float()).unsqueeze(1)
    if drift:
        st["scale"][env_ids] = (scale_bias[0] + scale_bias[1] * torch.randn(n, device=dev)).clamp(-0.05, 0.02)
        ang = 2 * math.pi * torch.rand(n, device=dev)
        r = jump_max * torch.rand(n, device=dev)
        st["jump"][env_ids] = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=1)
        st["gyro_bias"][env_ids] = (2 * torch.rand(n, 3, device=dev) - 1) * gyro_bias_max
    else:
        st["scale"][env_ids] = 0.0
        st["jump"][env_ids] = 0.0
        st["gyro_bias"][env_ids] = 0.0
    # v4 swap-in: with swap_prob, the FIRST actor frame's last-action slot carries a VelStand-like
    # action (uniform +-swap_noise per joint; VelStand's last action at a measured swap: |a| <= 0.14),
    # as at runtime, where only the first frame after the ONNX swap holds the previous policy's action.
    st["swap"][env_ids] = torch.rand(n, device=dev) < swap_prob
    st["swap_act"][env_ids] = (2 * torch.rand(n, 14, device=dev) - 1) * swap_noise
    for k in ("air", "hops"):
        st[k][env_ids] = 0
    for k in ("clear", "lift_tilt", "land_err", "flight_steps", "best_clear"):
        st[k][env_ids] = 0.0
    st["landed"][env_ids] = False
    st["base_ok"][env_ids] = False
    st["prev_d"][env_ids] = torch.linalg.norm(st["target_b"][env_ids], dim=1)
    st["start_ok"][env_ids] = False


class HopTargetCommand(CommandTerm):
    """Estimated remaining offset to the hop target [dx, dy, 0]. Metrics hold the
    latest per-episode values, so the value logged at reset is the episode's outcome."""

    cfg: "HopTargetCommandCfg"

    def __init__(self, cfg: "HopTargetCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self._command = torch.zeros(self.num_envs, 3, device=self.device)
        for k in ("hop_success", "hops", "flight_ms", "clear_mm", "land_err_mm", "unrequested"):
            self.metrics[k] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self._command

    def _update_metrics(self) -> None:
        st = hop_update(self._env)
        self.metrics["hop_success"][:] = (st["landed"] & (st["hops"] == 1)).float()
        self.metrics["hops"][:] = st["hops"].float()
        self.metrics["flight_ms"][:] = st["flight_steps"] * self._env.step_dt * 1000.0
        self.metrics["clear_mm"][:] = st["best_clear"] * 1000.0
        self.metrics["land_err_mm"][:] = st["land_err"] * 1000.0
        self.metrics["unrequested"][:] = ((~st["req"]) & (st["hops"] > 0)).float()

    def _update_command(self) -> None:
        self._command[:, :2] = hop_est_offset(self._env)
        self._command[:, 2] = 0.0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self._command[env_ids, :2] = hop_est_offset(self._env)[env_ids]
        self._command[env_ids, 2] = 0.0


@dataclass(kw_only=True)
class HopTargetCommandCfg(CommandTermCfg):
    def build(self, env: ManagerBasedRlEnv) -> "HopTargetCommand":
        return HopTargetCommand(self, env)


def hop_body_command(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Body-command block (6): slot 0 = hop-request pulse, rest 0."""
    out = torch.zeros(env.num_envs, 6, device=env.device)
    out[:, 0] = hop_pulse(env).float()
    return out


def base_ang_vel_imu_biased(env: ManagerBasedRlEnv, max_angle_deg: float = 6.0) -> torch.Tensor:
    """IMU-misaligned gyro + the episode's persistent gyro bias (drift model)."""
    return base_ang_vel_imu_misaligned(env, max_angle_deg=max_angle_deg) + _hop_state(env)["gyro_bias"]


def hop_flight_reward(env: ManagerBasedRlEnv, clear_full: float = 0.015) -> torch.Tensor:
    """(>= 0) Per airborne step of the FIRST flight inside the request window, while
    lift-off was clean: 0.2 + 0.8 * min(clearance / clear_full, 1)."""
    st = hop_update(env)
    ok = (st["air"] > 0) & (st["hops"] == 0) & _hop_window(env) & (st["lift_tilt"] < math.radians(30))
    return ok.float() * (0.2 + 0.8 * (st["clear"] / clear_full).clamp(0.0, 1.0))


def hop_landing_reward(env: ManagerBasedRlEnv, std: float = 0.015) -> torch.Tensor:
    """(>= 0) One-off on the first qualifying, upright, in-window touchdown: 0.5 for
    landing + 0.5 x Gaussian of the estimated remaining offset at touchdown."""
    st = hop_update(env)
    return st["ev_land"] * (0.5 + 0.5 * torch.exp(-(st["land_err"] / std) ** 2))


def hop_stand_reward(
    env: ManagerBasedRlEnv, feet_sensor: str = "feet_ground_contact", lin_std: float = 0.05, ang_std: float = 0.3
) -> torch.Tensor:
    """(>= 0) Stand still on both feet, upright -- paid only where standing IS the task:
    no request, before the pulse, or after a successful landing. A requested hop that
    never happens forfeits it for the rest of the episode."""
    st = hop_update(env)
    robot: Entity = env.scene["robot"]
    t = _hop_t(env)
    gate = (~st["req"]) | (t < st["t0"]) | st["landed"]
    found = env.scene.sensors[feet_sensor].data.found
    both = (found.reshape(found.shape[0], -1) > 0)[:, :2].all(dim=1)
    v = torch.linalg.norm(robot.data.root_link_lin_vel_b[:, :2], dim=1)
    w = torch.linalg.norm(robot.data.root_link_ang_vel_b, dim=1)
    up = torch.exp(-(_tilt(robot) / math.radians(10)) ** 2)
    r = gate.float() * both.float() * up * torch.exp(-(v / lin_std) ** 2 - (w / ang_std) ** 2)
    return torch.nan_to_num(r, nan=0.0)


def hop_extra_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
    """SELF-NEGATING (<= 0, positive weight): -1 per qualifying hop beyond the first,
    and per hop that was not requested / outside the window."""
    st = hop_update(env)
    return -(st["ev_extra"] + st["ev_unreq"])


def hop_nonfoot_contact(env: ManagerBasedRlEnv, sensor_name: str = "nonfoot_ground_contact") -> torch.Tensor:
    """Any non-foot robot body touching the floor (bool)."""
    hop_update(env)
    found = env.scene.sensors[sensor_name].data.found
    return (found.reshape(found.shape[0], -1) > 0).any(dim=1)


def hop_nonfoot_penalty(env: ManagerBasedRlEnv, sensor_name: str = "nonfoot_ground_contact") -> torch.Tensor:
    """SELF-NEGATING (<= 0, positive weight): -1 on non-foot floor contact (episode ends)."""
    return -hop_nonfoot_contact(env, sensor_name).float()


def hop_nonfoot_termination(env: ManagerBasedRlEnv, sensor_name: str = "nonfoot_ground_contact") -> torch.Tensor:
    return hop_nonfoot_contact(env, sensor_name)


def event_param_stages(env: ManagerBasedRlEnv, env_ids, event_name: str, stages: list) -> torch.Tensor:
    """Curriculum: stages = [{"step": env_steps, "params": {...}}]; the latest stage
    reached overwrites those params on the LIVE event term cfg."""
    del env_ids
    cfg = env.event_manager.get_term_cfg(event_name)
    cur = stages[0]
    for s in stages:
        if env.common_step_counter >= s["step"]:
            cur = s
    cfg.params.update(cur["params"])
    return torch.tensor([float(cur["step"])])


# ── OmniHop v2 shaping (2026-11-24, after chunk 1a locked into standing) ──────
# Chunk 1a (v1 rewards): by iter 250 every episode stood the full 4 s, zero flights, action
# std 0.16. Cause: posture/upright/height kept paying ~2.5/step after the request, so not
# hopping only forfeited hop_stand (2/step), and random actions never produced a 60 ms
# two-foot flight. v2: (1) those standing terms are paid only where standing IS the task
# (same gate as hop_stand); (2) inside the request window, before the first hop, a reference
# prior from the feasibility probe's best open-loop hop (crouch 0.3 s -> extend 69 ms ->
# tuck 0.3 s; 38 mm floor gap, 150 ms flight) on the ACTION (joint targets), plus upward
# trunk-velocity shaping.

def _hop_standing_gate(env: ManagerBasedRlEnv) -> torch.Tensor:
    st = _hop_state(env)
    return ((~st["req"]) | (_hop_t(env) < st["t0"]) | st["landed"]).float()


def _hop_prehop_window(env: ManagerBasedRlEnv) -> torch.Tensor:
    st = hop_update(env)
    return (_hop_window(env) & (st["hops"] == 0)).float()


def hop_gated_pose(env: ManagerBasedRlEnv, std: float, joint_indices: list) -> torch.Tensor:
    """(>= 0) pose_target_match vs HOME, only where standing is the task."""
    hop_update(env)
    return pose_target_match(env, std=std, joint_indices=joint_indices) * _hop_standing_gate(env)


def hop_gated_height(env: ManagerBasedRlEnv, target_height: float, std: float) -> torch.Tensor:
    """(>= 0) trunk-height Gaussian, only where standing is the task."""
    hop_update(env)
    return height_target_gaussian(env, target_height=target_height, std=std) * _hop_standing_gate(env)


def hop_gated_upright(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    """(>= 0) exp(-tilt^2 / std^2), only where standing is the task."""
    hop_update(env)
    robot: Entity = env.scene["robot"]
    return torch.nan_to_num(torch.exp(-(_tilt(robot) / std) ** 2), nan=0.0) * _hop_standing_gate(env)


def hop_reference_targets(
    env: ManagerBasedRlEnv, crouch, extend, tuck, times, through_hop: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """(ref joint targets (n, 14), active mask): the open-loop phase sequence timed from the pulse start.
    through_hop=False (v2-v4): off at the first qualifying hop. v5: True keeps it on for the whole
    reference timeline -- v4's small hop qualified before the tuck phase began, so the tuck (the part
    that gives the probe its 38 mm) was never rewarded."""
    st = _hop_state(env)
    tau = _hop_t(env) - st["t0"]
    t1, t2, t3 = times[0], times[0] + times[1], times[0] + times[1] + times[2]
    dev = env.device
    c, e, k = (torch.tensor(p, device=dev, dtype=torch.float) for p in (crouch, extend, tuck))
    ref = torch.where((tau < t1).unsqueeze(1), c, torch.where((tau < t2).unsqueeze(1), e, k))
    active = st["req"] & (tau >= 0) & (tau < t3)
    if not through_hop:
        active = active & (st["hops"] == 0)
    return ref, active


def hop_reference_prior(
    env: ManagerBasedRlEnv, crouch, extend, tuck, times, std: float = 0.5, through_hop: bool = False,
    in_place_only: bool = False,
) -> torch.Tensor:
    """(>= 0) Gaussian of the policy's joint TARGETS (HOME + action) vs the probe's open-loop
    hop sequence, inside the request window until the first hop. A prior, not a pin: std 0.5 rad."""
    hop_update(env)
    robot: Entity = env.scene["robot"]
    ref, active = hop_reference_targets(env, crouch, extend, tuck, times, through_hop)
    if in_place_only:   # v6: the reference is an IN-PLACE hop; on directional targets it pulls against the target
        active = active & (_hop_state(env)["target_b"].abs().sum(dim=1) == 0)
    tgt = _servo_default_joint_pos(env, robot) + env.action_manager.action
    r = torch.exp(-((tgt - ref) ** 2).mean(dim=1) / std ** 2)
    return torch.nan_to_num(r, nan=0.0) * active.float()


def hop_push_reward(env: ManagerBasedRlEnv, vmax: float = 0.5) -> torch.Tensor:
    """(>= 0) Upward trunk velocity, clamp(vz, 0, vmax) / vmax, inside the request window until the first hop."""
    robot: Entity = env.scene["robot"]
    vz = torch.nan_to_num(robot.data.root_link_lin_vel_w[:, 2], nan=0.0)
    return (vz.clamp(0.0, vmax) / vmax) * _hop_prehop_window(env)


# ── OmniHop v3 (2026-11-24): falling must cost something ─────────────────────
# v2 iter 250: hops explored (23 %) but zero landings, most episodes end in a fall at ~0.9 s.
# After a failed hop the standing terms are gated off, and tilting past fell_over (60 deg) had
# no penalty -> "launch then fall" scored like "launch then recover". v3: one-off fall penalty
# (same size as non-foot contact) + a small ALWAYS-paid upright term (0.5/step, well below the
# ~4.5/step a missing hop forfeits, so v1's stand-still trap does not come back).

def hop_upright(env: ManagerBasedRlEnv, std: float) -> torch.Tensor:
    """(>= 0) exp(-tilt^2 / std^2), ungated."""
    robot: Entity = env.scene["robot"]
    return torch.nan_to_num(torch.exp(-(_tilt(robot) / std) ** 2), nan=0.0)


def hop_fell_penalty(env: ManagerBasedRlEnv, limit_angle: float) -> torch.Tensor:
    """SELF-NEGATING (<= 0, positive weight): -1 on the step the trunk tilts past the fell_over
    limit (the episode ends there, so it is paid once)."""
    robot: Entity = env.scene["robot"]
    return -(torch.nan_to_num(_tilt(robot), nan=math.pi) > limit_angle).float()



# ── OmniHop v4 (2026-11-24): swap-in robustness ───────────────────────────────
# v3 gate: from HOME (training start) 80 ms / 7-10 mm floor gap, but requested right after the
# VelStand -> hop ONNX swap only 40 ms / 1-2 mm; a 0.25 s settle restored 60-80 ms / 6-7 mm. The
# stance is within 5 deg of HOME; the difference is the carried-over last action (training always
# started with zero history). Action-manager reset runs after the reset events, so the history is
# seeded where the policy sees it: the first actor frame's last-action term.

def hop_last_action(env: ManagerBasedRlEnv) -> torch.Tensor:
    """last_action, except on the first frame of a swap-seeded episode (VelStand-like action)."""
    st = _hop_state(env)
    a = env.action_manager.action
    first = (env.episode_length_buf == 0) & st["swap"]
    return torch.where(first.unsqueeze(1), st["swap_act"], a)



# ── OmniHop v5 (2026-11-25): return to HOME after landing ─────────────────────
# v4 landed upright but ended with the legs ~45 deg off HOME (v3: 17 deg): the stance it hands back to
# VelStand. PrecisionStep lesson (its run 1 parked in a 30-36 deg crouch and the kick never swung): the
# end stance must BE the next policy's start stance. Same pair PrecisionStep used (arrive_pose_match
# std 0.1 + arrive_pose_l1), paid where standing is the task (before the request, no-request episodes,
# and after a successful landing).

def hop_home_pose_match(env: ManagerBasedRlEnv, std: float, joint_indices: list) -> torch.Tensor:
    """(>= 0) tight Gaussian leg pose vs HOME, where standing is the task."""
    hop_update(env)
    return pose_target_match(env, std=std, joint_indices=joint_indices) * _hop_standing_gate(env)


def _hop_post_window_gate(env: ManagerBasedRlEnv, grace: float = 0.3) -> torch.Tensor:
    """v8: standing gate OR the request window has closed (after ANY touchdown, counted hop or not)."""
    st = _hop_state(env)
    closed = st["req"] & (_hop_t(env) >= st["t0"] + HOP_PULSE_S + grace)
    return torch.maximum(_hop_standing_gate(env), closed.float())


def hop_home_pose_penalty(env: ManagerBasedRlEnv, joint_indices: list, after_window: bool = False) -> torch.Tensor:
    """SELF-NEGATING (<= 0, positive weight): mean |leg joint - HOME|, where standing is the task
    (after_window=True, v8: also once the request window has closed, counted hop or not)."""
    hop_update(env)
    gate = _hop_post_window_gate(env) if after_window else _hop_standing_gate(env)
    return pose_l1_penalty(env, joint_indices=joint_indices) * gate



# ── OmniHop v6 (2026-11-25): a direction signal ───────────────────────────────
# Widening run (3000 -> 4496): every command landed ~+22 mm forward (fwd/back separation 0.08,
# left/right 0.03); training landing error rose to the mean target size. The only direction reward
# was half the one-off landing term at a 15 mm scale (~0 for 30-40 mm misses: no gradient), and the
# in-place imitation prior stayed on in directional episodes. v6: prior in-place only (cfg), a coarse
# landing term at a 40 mm scale, and dense potential-based progress toward the target in the window.

def hop_landing_coarse(env: ManagerBasedRlEnv, std: float = 0.04) -> torch.Tensor:
    """(>= 0) One-off on the first qualifying in-window landing: Gaussian of the estimated remaining
    offset at touchdown at a coarse scale (still pays for a 30-40 mm miss)."""
    st = hop_update(env)
    return st["ev_land"] * torch.exp(-(st["land_err"] / std) ** 2)


def hop_target_progress(env: ManagerBasedRlEnv, max_speed: float = 0.5, airborne_only: bool = False) -> torch.Tensor:
    """Potential-based progress toward the hop target, (prev - current est distance) / dt, clamped,
    paid inside the request window only (approach +, retreat -, holding 0: unfarmable). prev is tracked
    every step so the window opens without a jump. In-place episodes: drifting away is negative."""
    st = hop_update(env)
    d = torch.linalg.norm(hop_est_offset(env), dim=1)
    rate = torch.nan_to_num((st["prev_d"] - d) / env.step_dt, nan=0.0).clamp(-max_speed, max_speed)
    st["prev_d"] = d
    gate = _hop_window(env).float()
    if airborne_only:   # v9: with the feet yardstick, ground frames would pay STEPS; pay the hop's own flight
        gate = gate * (st["air"] > 0).float()
    return rate * gate


# ── OmniHop v7 (2026-11-25): no slide after landing ───────────────────────────
# v6 chunk 2 model_6000: direction converged (no flags at either request timing), but after landing the
# trunk still drifts ~10-12 mm forward with both feet down (in place / left / right; ~6 mm on forward)
# and "back" keeps stepping. Dillon: add the trunk-movement penalty once direction has converged,
# measured on its own. Penalty on horizontal trunk speed after a successful landing: summed over the
# episode it is ~weight x distance moved (dt-scaled), so w40 makes a 10 mm slide cost ~0.4 (~ hop_landing).

def hop_post_landing_motion_penalty(env: ManagerBasedRlEnv, after_window: bool = False) -> torch.Tensor:
    """SELF-NEGATING (<= 0, positive weight): -|horizontal trunk velocity| (m/s) after a successful landing.
    after_window=True (v8): also wherever standing is the task and once the request window has closed --
    v7's "back" hops often stayed under the training hop line (60 ms / 5 mm), so nothing held them and they
    slid +7-8 mm forward again. Only the PENALTY terms widen: the positive standing rewards stay tied to a
    counted landing, so a skipped hop does not earn them back (v1's stand-still trap stays closed)."""
    st = hop_update(env)
    robot: Entity = env.scene["robot"]
    v = torch.linalg.norm(torch.nan_to_num(robot.data.root_link_lin_vel_w[:, :2], nan=0.0), dim=1)
    gate = _hop_post_window_gate(env) if after_window else st["landed"].float()
    return -v.clamp(max=1.0) * gate
