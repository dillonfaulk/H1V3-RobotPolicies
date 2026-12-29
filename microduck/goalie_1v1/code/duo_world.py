"""Multi-duck world (rung 8, 2026-12-12): N exact clones of the microduck in ONE MuJoCo world, CPU + BAM.

Brief: A2A microduck-rung8-multi-duck-brief-2026-12-11.md. Frozen policies, GT world state, sim only.

Build: scene_field4_world.xml (the 4 m field, ball, goals; no robot) + N copies of robot_allcollisions.xml
attached through MjSpec with per-body name prefixes ("d0_", "d1_", ...). EVERY body is prefixed, so nothing
can resolve to an unprefixed "body 0". BAM is applied once to the whole spec, with ONE MujocoController per
body (infer_policy.load_mujoco_with_bam_spec(body_prefixes=...)).

Each body gets a DuckBody: the KickSim-shaped view Mission / the kick pipeline use (policy, pose(), ball(),
site_local(), set_twist(), t, qa/va, bqa/bva, push()), scoped to that body. A body cannot step on its own --
DuoWorld.step() runs every body's policy (infer + apply with its own 1-step action delay) and then the
shared physics: 4 x (every body's BAM update, one mj_step), exactly DuckSim.step's sequence.

Per-body state lives on the body (policy last action / delay buffer / ort session, BAM controller, twist,
head command, neck-clip counter); the world owns only model, data, clock and the ball.
"""
import contextlib
import io
import math
import os

import mujoco
import numpy as np

import infer_policy as ip

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROBOT_DIR = os.path.join(REPO, "src/mjlab_microduck/robot/microduck")
ROBOT_XML = os.path.join(ROBOT_DIR, "robot_allcollisions.xml")
WORLD_XML = os.path.join(ROBOT_DIR, "scene_field4_world.xml")
SINGLE_XML = os.path.join(ROBOT_DIR, "scene_field4.xml")       # the single-duck reference scene
CONTROL_DT = 0.02          # 50 Hz policy, physics 5 ms x 4 (DuckSim)
PHYS_DT = 0.005
DEFAULT_VELSTAND = os.path.join(
    REPO, "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx")


def body_prefixes(n):
    return tuple(f"d{i}_" for i in range(n))


def build_spec(n=2, world_xml=WORLD_XML, robot_xml=ROBOT_XML):
    """World spec with n prefixed robot clones attached at the origin (positions are set at reset)."""
    world = mujoco.MjSpec.from_file(world_xml)
    for p in body_prefixes(n):
        child = mujoco.MjSpec.from_file(robot_xml)
        child.meshdir = os.path.join(os.path.dirname(robot_xml), child.meshdir)   # absolute: attach keeps it
        frame = world.worldbody.add_frame()
        world.attach(child, prefix=p, frame=frame)
    return world


def _single_equivalent_friction_ids(model, body):
    """bam.mujoco.MujocoController.update matches FRICTION_DOF constraint rows (efc_id = a DOF id) against
    its JOINT ids (self.joint_indexes). Joint and DOF ids differ by 5 behind a free joint, so in the single-duck
    CPU harness each actuator reads ANOTHER joint's friction force (actuator on joint k <- dof k = joint k-5;
    the first five read none). bam.mjlab (training, MuJoCo Warp) matches by DOF id correctly. That quirk is in
    every CPU number to date; it is reported separately (rung 8 preflight, 2026-12-12), NOT fixed here.

    In a multi-body world the raw quirk is worse: a body's joint ids land on ANOTHER BODY's DOFs (measured:
    d0's BAM update moved d1 by up to 5e-3 rad). So each body's lookup ids are set to the single-duck
    equivalent relative to its own trunk (dof_base + (joint - trunk_joint)): every clone reads exactly what
    the single-duck harness reads, and only from itself. joint_indexes is used only by that lookup after
    __init__ (qpos/dof indexes are already computed)."""
    fj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, body.prefix + "trunk_base_freejoint")
    j0, d0 = int(fj), int(model.jnt_dofadr[fj])
    body.bam.joint_indexes = [d0 + (int(j) - j0) for j in body.bam.joint_indexes]


def _apply_train_solver(model):
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations, model.opt.ls_iterations = 10, 20


class DuckBody:
    """One duck in a shared world: the KickSim-shaped interface, scoped to this body's prefix."""

    def __init__(self, world, index, prefix, bam_ctrl, onnx, delay=1):
        self.world, self.index, self.prefix = world, index, prefix
        self.model, self.data, self.bam = world.model, world.data, bam_ctrl
        with contextlib.redirect_stdout(io.StringIO()):
            self.policy = ip.PolicyInference(self.model, self.data, bam_ctrl=bam_ctrl, walking_onnx_path=onnx,
                                             new_cmd_obs=True, use_projected_gravity=True,
                                             delay_min_lag=delay, delay_max_lag=delay, body_prefix=prefix)
        fj = self._id(mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.qa, self.va = int(self.model.jnt_qposadr[fj]), int(self.model.jnt_dofadr[fj])
        self.trunk_body = int(self.model.jnt_bodyid[fj])
        self.bqa, self.bva = world.bqa, world.bva
        self.kick_session = self.policy.ort_session
        root = self.trunk_body
        self.geoms = {g for g in range(self.model.ngeom) if self.model.body_rootid[self.model.geom_bodyid[g]] == root}
        self.dof_ids = [d for d in range(self.model.nv) if self.model.body_rootid[self.model.dof_bodyid[d]] == root]

    # -- naming ----------------------------------------------------------------------------------------
    def _id(self, objtype, name):
        i = mujoco.mj_name2id(self.model, objtype, self.prefix + name)
        if i < 0:
            raise KeyError(f"{self.prefix + name!r} not in the duo world")
        return i

    # -- KickSim interface -----------------------------------------------------------------------------
    @property
    def t(self):
        return self.world.t

    @t.setter
    def t(self, value):
        raise AttributeError("the world owns the clock (set DuoWorld.t)")

    def step(self):
        raise RuntimeError("a body cannot step on its own in a shared world: call DuoWorld.step()")

    def reset(self, x=0.0, y=0.0, yaw=0.0, z=0.125):
        """This body only: trunk pose, joints at the default pose, its velocities zeroed, its policy state
        (last action, delay buffer) and BAM controller reset. Other bodies and the ball are untouched."""
        d, qa, p = self.data, self.qa, self.policy
        # Episode isolation (2026-12-26 reset fix, as DuckSim.reset): this body's BAM-written joint friction/damping
        # back to load-time values, its last torques, its delay-buffer index, its BAM last_ts (below). The shared
        # solver warm-start is the world's: DuoWorld.reset_clock(). logs/evals/reset_fix_2026-12-26/PLAN.md.
        w = self.world
        self.model.dof_frictionloss[self.dof_ids] = w._dof_frictionloss0[self.dof_ids]
        self.model.dof_damping[self.dof_ids] = w._dof_damping0[self.dof_ids]
        d.ctrl[self.bam.act_indexes] = 0
        if p.action_buffer is not None:
            p.buffer_index = 0
        d.qpos[qa:qa + 3] = [x, y, z]
        d.qpos[qa + 3:qa + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        for i, q in enumerate(p.joint_qpos_indices):
            d.qpos[q] = p.default_pose[i]
        d.qvel[self.dof_ids] = 0.0
        p.last_action[:] = 0
        if p.action_buffer is not None:
            for a in p.action_buffer:
                a[:] = 0
        self.bam.reset(d.qpos)
        self.bam.last_ts = d.time
        p.set_position_targets(p.default_pose)
        self.set_twist((0.0, 0.0, 0.0))
        mujoco.mj_forward(self.model, d)

    def set_twist(self, twist):
        self.policy.vel_cmd = np.array(twist, dtype=np.float32)
        self.policy._update_command()

    def pose(self):
        """((x, y, yaw), tilt_deg, trunk_z), ground truth."""
        q = self.data.qpos
        w, x, y, z = q[self.qa + 3:self.qa + 7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y)))))
        return (float(q[self.qa]), float(q[self.qa + 1]), yaw), tilt, float(q[self.qa + 2])

    def achieved(self):
        quat = self.data.qpos[self.qa + 3:self.qa + 7].astype(np.float32)
        vb = self.policy.quat_rotate_inverse(quat, self.data.qvel[self.va:self.va + 3].astype(np.float32))
        return float(vb[0]), float(self.data.qvel[self.va + 5])

    def push(self, vx, vy):
        self.data.qvel[self.va], self.data.qvel[self.va + 1] = vx, vy

    def ball(self):
        return self.world.ball()

    def site_local(self, name):
        """A site of THIS body, xy in this body's trunk yaw frame."""
        sid = self._id(mujoco.mjtObj.mjOBJ_SITE, name)
        (x, y, yaw), _, _ = self.pose()
        dxy = self.data.site_xpos[sid][:2] - (x, y)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([c * dxy[0] + s * dxy[1], -s * dxy[0] + c * dxy[1]])

    def site_world(self, name):
        return self.data.site_xpos[self._id(mujoco.mjtObj.mjOBJ_SITE, name)][:2].copy()


class DuoWorld:
    """N clones + ball on the 4 m field. onnx: one path for all bodies, or a list (one per body)."""

    def __init__(self, n=2, onnx=DEFAULT_VELSTAND, delay=1, train_solver=True, world_xml=WORLD_XML):
        """world_xml: the robot-free world scene (default the 4 m field; Stage 3b: scene_goal3_world.xml)."""
        self.prefixes = body_prefixes(n)
        self.world_xml = world_xml
        spec = build_spec(n, world_xml=world_xml)
        bam_model = ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.model, self.data, ctrls, self.actuator_names = ip.load_mujoco_with_bam_spec(
                spec, bam_model, PHYS_DT, 0.1, ip.BAM_VIN_MIN, body_prefixes=self.prefixes)
        if train_solver:
            _apply_train_solver(self.model)
        # Render statistics: each BAM MujocoController calls mj_setConst, which recomputes extent/center from the
        # goals parked at +-50 m (extent ~100 m -> blocky black shadow squares in the viewer; the GoalKick render
        # lesson, km.setup_goal). Restore the scene file's pinned <statistic>. Render-only: the solver uses
        # meaninertia, not extent/center.
        pinned = mujoco.MjSpec.from_file(world_xml).stat
        self.model.stat.extent, self.model.stat.center[:] = pinned.extent, pinned.center
        j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        if j < 0:
            raise KeyError("ball_free not in the duo world")
        self.bqa, self.bva = int(self.model.jnt_qposadr[j]), int(self.model.jnt_dofadr[j])
        self.ball_geom = self.model.geom("ball_geom").id
        onnxs = onnx if isinstance(onnx, (list, tuple)) else [onnx] * n
        self.bodies = [DuckBody(self, i, p, c, o, delay) for i, (p, c, o) in enumerate(zip(self.prefixes, ctrls, onnxs))]
        for b in self.bodies:
            _single_equivalent_friction_ids(self.model, b)
        self._dof_frictionloss0 = self.model.dof_frictionloss.copy()   # BAM overwrites these in the model each step
        self._dof_damping0 = self.model.dof_damping.copy()
        self.t = 0.0

    def ball(self):
        return self.data.qpos[self.bqa:self.bqa + 2].copy(), self.data.qvel[self.bva:self.bva + 2].copy()

    def place_ball(self, x, y, vx=0.0, vy=0.0):
        self.data.qpos[self.bqa:self.bqa + 7] = [x, y, ip.BALL_RADIUS, 1, 0, 0, 0]
        self.data.qvel[self.bva:self.bva + 6] = 0.0
        self.data.qvel[self.bva], self.data.qvel[self.bva + 1] = vx, vy
        mujoco.mj_forward(self.model, self.data)

    def reset_clock(self):
        """Start a new episode's clock. Also clears the shared solver warm-start and re-syncs every body's BAM
        last_ts (2026-12-26 reset fix): call before the bodies' reset(), as Loose.run does."""
        self.t = 0.0
        self.data.time = 0.0
        self.data.qacc_warmstart[:] = 0
        for b in self.bodies:
            b.bam.last_ts = 0.0

    def step(self):
        """One 50 Hz control step for every body, then the shared physics (DuckSim.step's sequence)."""
        for b in self.bodies:
            b.policy.apply_action(b.policy.infer())
        for _ in range(4):
            for b in self.bodies:
                b.bam.update()
            mujoco.mj_step(self.model, self.data)
        self.t += CONTROL_DT

    def contacts(self):
        """[(geom1, geom2, body_index1 or 'world'/'ball', body_index2 ...)] for the current state."""
        owner = {}
        for b in self.bodies:
            for g in b.geoms:
                owner[g] = f"d{b.index}"
        owner[self.ball_geom] = "ball"
        out = []
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            out.append((int(con.geom1), int(con.geom2), owner.get(int(con.geom1), "world"),
                        owner.get(int(con.geom2), "world"), float(con.dist)))
        return out
