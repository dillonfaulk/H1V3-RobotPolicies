"""Rung 8 Stage 0 preflight (2026-12-12): prove the two-clone world's plumbing before any coordination number.

Brief: A2A microduck-rung8-multi-duck-brief-2026-12-11.md ("Preflight: verify env isolation directly" and
"Known traps" 1-2). A call that didn't error is not proof: every check below measures the effect.

  receipt     branch / commit / driver / held packages / policy ONNX hashes / MICRODUCK_NECK_CLIP
  identity    each clone's compiled model == the single-duck scene's robot (masses, inertias, joint ranges,
              armature/damping/friction after BAM, geom sizes/friction/contact bits, actuator params,
              sensor noise; solver options); every per-body object distinct (policy, BAM controller, last
              action, delay buffer)
  obs         perturbing one body's joints / trunk velocity changes ONLY that body's observation
  action      junk actions on body 0 leave body 1's trajectory bit-identical (and vice versa)
  neck clip   the clip fires on EACH body's own target, never touching the other body
  isolation   negative control: two worlds ("envs") with the same overlapping layout; a ball launched in
              world A moves nothing in world B; every contact references only its own world's geoms
  contact     positive control: SAME world -- duck-duck contacts and ball-duck contacts actually occur
  idempotence building the world twice gives identical contact filtering (contype/conaffinity/condim,
              excludes), and each body keeps its own neck_pitch/jaw_soft exclude
  fail loud   unknown body / prefix / site / actuator-group names raise

Run (repo root): env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_preflight.py [--out DIR]
"""
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import duo_world as dw  # noqa: E402
import infer_policy as ip  # noqa: E402

REPO = dw.REPO
POLICIES = {
    "velstand_4250": "logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx",
    "ballkick_v3_right_1875": "logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx",
    "ballkick_v2_left_500": "logs/rsl_rl/ball_kick_v2_left/2026-11-13_19-50-52_v2_left_chunk1/2026-11-13_19-50-52_v2_left_chunk1_model_500.onnx",
    "precision_step_v2_2500": "logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx",
}
L, FAILS = [], []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def check(name, ok, detail=""):
    say(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f" -- {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=REPO).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"error {e}"


def receipt():
    say("== receipt")
    say(f"  branch {sh('git branch --show-current')} @ {sh('git rev-parse --short HEAD')} "
        f"(fork {sh('git rev-parse --short fork/local/velstand-own-teachers')}); uncommitted tracked files: "
        f"{sh('git status --short --untracked-files=no | wc -l')}")
    say(f"  driver: {sh('nvidia-smi --query-gpu=index,driver_version --format=csv,noheader | paste -sd ";" -')}")
    say(f"  held NVIDIA packages: {sh('apt-mark showhold | wc -l')}")
    say(f"  MICRODUCK_NECK_CLIP={os.environ.get('MICRODUCK_NECK_CLIP')} (infer_policy.NECK_CLIP_ENABLED={ip.NECK_CLIP_ENABLED})")
    for k, p in POLICIES.items():
        f = os.path.join(REPO, p)
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] if os.path.exists(f) else "MISSING"
        say(f"  {k:24s} {h}  {p}")
        check(f"policy present: {k}", os.path.exists(f))
    say(f"  mujoco {mujoco.__version__}")


def single_reference():
    import goto_point as gp
    with contextlib.redirect_stdout(io.StringIO()):
        s = gp.DuckSim(os.path.join(REPO, POLICIES["velstand_4250"]), scene=dw.SINGLE_XML)
    return s


def robot_slices(m, root):
    bodies = [b for b in range(m.nbody) if m.body_rootid[b] == root]
    geoms = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root]
    joints = [j for j in range(m.njnt) if m.body_rootid[m.jnt_bodyid[j]] == root]
    dofs = [d for d in range(m.nv) if m.body_rootid[m.dof_bodyid[d]] == root]
    acts = [a for a in range(m.nu) if m.body_rootid[m.jnt_bodyid[m.actuator_trnid[a, 0]]] == root]
    sens = [s for s in range(m.nsensor) if m.sensor_objtype[s] == mujoco.mjtObj.mjOBJ_SITE
            and m.body_rootid[m.site_bodyid[m.sensor_objid[s]]] == root
            or m.sensor_objtype[s] == mujoco.mjtObj.mjOBJ_BODY and m.body_rootid[m.sensor_objid[s]] == root]
    return dict(body=bodies, geom=geoms, jnt=joints, dof=dofs, actuator=acts, sensor=sens)


FIELDS = {
    "body": ["body_mass", "body_inertia", "body_ipos", "body_iquat", "body_pos", "body_quat"],
    "geom": ["geom_size", "geom_friction", "geom_contype", "geom_conaffinity", "geom_condim", "geom_solref",
             "geom_solimp", "geom_margin", "geom_gap", "geom_priority", "geom_type", "geom_group", "geom_pos", "geom_quat"],
    "jnt": ["jnt_range", "jnt_stiffness", "jnt_type", "jnt_limited"],
    "dof": ["dof_armature", "dof_damping", "dof_frictionloss", "dof_solref", "dof_solimp"],
    "actuator": ["actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "actuator_gear", "actuator_dyntype"],
    "sensor": ["sensor_noise", "sensor_type", "sensor_dim"],
}
OPT = ["timestep", "integrator", "iterations", "ls_iterations", "cone", "impratio", "noslip_iterations", "tolerance",
       "ls_tolerance", "gravity", "wind", "density", "viscosity", "o_solref", "o_solimp", "disableflags", "enableflags",
       "jacobian", "solver"]


def identity(world, single):
    say("== clone identity (each clone vs the single-duck scene_field4 robot, compiled + BAM + training solver)")
    ms, mw = single.model, world.model
    ref = robot_slices(ms, single.trunk_body)
    for b in world.bodies:
        sl = robot_slices(mw, b.trunk_body)
        counts_ok = all(len(sl[k]) == len(ref[k]) for k in ref)
        bad = []
        if counts_ok:
            for k, fields in FIELDS.items():
                for f in fields:
                    a, c = getattr(ms, f)[ref[k]], getattr(mw, f)[sl[k]]
                    if f in ("body_pos", "body_quat"):      # the root's placement is set at reset; children must match
                        a, c = a[1:], c[1:]
                    if not np.array_equal(a, c):
                        bad.append(f"{f} (max diff {np.max(np.abs(np.asarray(a, float) - np.asarray(c, float))):.3g})")
        check(f"d{b.index}: element counts match single robot", counts_ok, " ".join(f"{k} {len(sl[k])}/{len(ref[k])}" for k in ref))
        check(f"d{b.index}: {sum(len(v) for v in FIELDS.values())} compiled parameter arrays identical", counts_ok and not bad,
              "; ".join(bad[:6]))
        # names: every clone element is the single name with the prefix
        names_ok = all((mw.actuator(a).name == b.prefix + ms.actuator(r).name) for a, r in zip(sl["actuator"], ref["actuator"]))
        check(f"d{b.index}: actuator names = '{b.prefix}' + single names, same order", names_ok)
    opt_bad = [o for o in OPT if not np.array_equal(np.asarray(getattr(ms.opt, o)), np.asarray(getattr(mw.opt, o)))]
    check("solver / physics options identical to the single-duck sim", not opt_bad, ", ".join(opt_bad))
    objs = lambda b: [b.policy, b.bam, b.policy.last_action, b.policy.action_buffer, b.policy.vel_cmd, b.policy.command]
    shared = [i for i, (x, y) in enumerate(zip(objs(world.bodies[0]), objs(world.bodies[1]))) if x is y]
    check("per-body state objects distinct (policy, BAM, last action, delay buffer, twist, command)", not shared, str(shared))
    a0, a1 = world.bodies[0].policy.joint_qpos_indices, world.bodies[1].policy.joint_qpos_indices
    check("joint index sets disjoint", not set(a0) & set(a1), f"d0 {a0[0]}..{a0[-1]}, d1 {a1[0]}..{a1[-1]}")


def layout(world, sep=2.0):
    """d0 at (-sep/2, 0) facing +x, d1 at (+sep/2, 0) facing -x, ball far off; clock zero."""
    world.bodies[0].reset(-sep / 2, 0.0, 0.0)
    world.bodies[1].reset(sep / 2, 0.0, math.pi)
    world.place_ball(0.0, 1.5)
    world.reset_clock()


def obs_check(world):
    say("== observation isolation")
    for k in (0, 1):
        layout(world)
        me, other = world.bodies[k], world.bodies[1 - k]
        o_me, o_other = me.policy.get_observations().copy(), other.policy.get_observations().copy()
        d = world.data
        d.qpos[me.policy.joint_qpos_indices[2]] += 0.2           # a hip pitch
        d.qvel[me.va + 3:me.va + 6] = [0.5, -0.3, 0.8]            # trunk angular velocity -> its gyro
        mujoco.mj_forward(world.model, d)
        n_me, n_other = me.policy.get_observations(), other.policy.get_observations()
        changed = np.flatnonzero(np.abs(n_me - o_me) > 1e-9)
        check(f"perturb d{k}: d{k}'s obs changes", changed.size > 0, f"{changed.size} entries (gyro+joint pos)")
        check(f"perturb d{k}: d{1 - k}'s obs bit-identical", np.array_equal(n_other, o_other),
              f"max diff {np.max(np.abs(n_other - o_other)):.3g}")


def _other_traj(k, mode, exact, steps=100):
    """Run 2 s in a fresh world (ducks 2.5 m apart); return the OTHER body's (trunk pose + joints) per step.
    mode: 'clean' | 'junk' (junk policy actions on body k) | 'phys_clean' / 'phys_junk' (no policies: BAM
    holds the default pose; junk BAM targets on body k). exact=True runs the constraint solver to a fixed
    30 iterations at zero tolerance (no early stop); exact=False = the harness solver (DuckSim's)."""
    with contextlib.redirect_stdout(io.StringIO()):
        w = dw.DuoWorld(2)
    if exact:
        o = w.model.opt
        o.tolerance, o.ls_tolerance, o.iterations, o.ls_iterations = 0.0, 0.0, 30, 30
    layout(w, sep=2.5)
    me, other = w.bodies[k], w.bodies[1 - k]
    rng = np.random.default_rng(3)
    if mode == "junk":
        me.policy.infer = lambda: rng.uniform(-1, 1, 14).astype(np.float32)
    idx = [other.qa + i for i in range(7)] + other.policy.joint_qpos_indices
    tr = []
    for _ in range(steps):
        if mode.startswith("phys"):
            for b in w.bodies:
                b.policy.set_position_targets(b.policy.default_pose)
            if mode == "phys_junk":
                me.bam.q_target[:] = me.policy.default_pose + rng.uniform(-0.5, 0.5, 14)
            for _ in range(4):
                for b in w.bodies:
                    b.bam.update()
                mujoco.mj_step(w.model, w.data)
        else:
            w.step()
        tr.append(w.data.qpos[idx].copy())
    return np.array(tr)


def action_check():
    say("== action isolation (junk on one body must not reach the other; ducks 2.5 m apart, 2 s)")
    say("   exact solver (30 iterations, zero tolerance): proves there is no coupling PATH (model, BAM, indices, policies)")
    for k in (0, 1):
        d = np.abs(_other_traj(k, "phys_clean", True) - _other_traj(k, "phys_junk", True)).max()
        check(f"physics path: junk BAM targets on d{k} -> d{1 - k} unchanged (< 1e-12)", d < 1e-12, f"max diff {d:.1e}")
        d = np.abs(_other_traj(k, "clean", True) - _other_traj(k, "junk", True)).max()
        check(f"closed loop: junk policy actions on d{k} -> d{1 - k} unchanged (< 1e-12)", d < 1e-12, f"max diff {d:.1e}")
    say("   harness solver (DuckSim: 10 iterations, early stop at tolerance): the shared solver's stopping point depends on")
    say("   every body, so a neighbour changes the solver error of the other at tolerance level. Bar: < 0.01 rad / m")
    say("   (a third of the 0.03 rad joint start noise the batteries add on purpose).")
    for k in (0, 1):
        dp = np.abs(_other_traj(k, "phys_clean", False) - _other_traj(k, "phys_junk", False)).max()
        dc = np.abs(_other_traj(k, "clean", False) - _other_traj(k, "junk", False)).max()
        check(f"harness solver: junk on d{k} -> d{1 - k} differs only at solver-tolerance level", max(dp, dc) < 0.01,
              f"physics path {dp:.1e}, closed loop {dc:.1e} (rad or m, max over 2 s)")


def clone_vs_single(single):
    say("== each clone reproduces the single-duck harness (same start, same commands; other duck 2.5 m away)")
    sched = [(0.0, 0.0, 0.0)] * 50 + [(0.2, 0.0, 0.0)] * 75 + [(0.0, 0.0, 0.6)] * 50
    for k in (0, 1):
        with contextlib.redirect_stdout(io.StringIO()):
            w = dw.DuoWorld(2)
        layout(w, sep=2.5)
        me = w.bodies[k]
        (x0, y0, yaw0), _, _ = me.pose()
        single.reset(x0, y0, yaw0)
        single.data.qpos[single.policy.ball_qpos_adr:single.policy.ball_qpos_adr + 7] = [0.0, 1.5, ip.BALL_RADIUS, 1, 0, 0, 0]
        mujoco.mj_forward(single.model, single.data)
        dq = 0.0
        for tw in sched:
            me.set_twist(tw)
            w.bodies[1 - k].set_twist((0.0, 0.0, 0.0))
            single.set_twist(tw)
            w.step()
            single.step()
            a = w.data.qpos[[me.qa + i for i in range(7)] + me.policy.joint_qpos_indices]
            b = single.data.qpos[[single.qa + i for i in range(7)] + single.policy.joint_qpos_indices]
            dq = max(dq, float(np.max(np.abs(a - b))))
        (x1, y1, _), _, _ = me.pose()
        check(f"d{k} vs single duck: stand 1 s, walk 0.2 m/s 1.5 s, turn 0.6 rad/s 1 s -- same trajectory (< 1e-6)",
              dq < 1e-6, f"max qpos diff {dq:.2e}; walked {math.hypot(x1 - x0, y1 - y0):.2f} m")


def neck_clip_check(world):
    say("== neck clip, per body (4250 trained with neck_pitch target clipped to "
        f"[{ip.NECK_CLIP_RANGE[0]:.4f}, {ip.NECK_CLIP_RANGE[1]:.4f}] rad)")
    for k in (0, 1):
        layout(world)
        me, other = world.bodies[k], world.bodies[1 - k]
        before_other = other.bam.q_target.copy()
        tgt = np.array(me.policy.default_pose, dtype=float)
        tgt[ip.NECK_CLIP_INDEX] = -3.0
        n0 = getattr(me.policy, "neck_clip_count", 0)
        me.policy.set_position_targets(tgt)
        got = float(me.bam.q_target[ip.NECK_CLIP_INDEX])
        check(f"d{k}: neck target -3.0 clipped to {ip.NECK_CLIP_RANGE[0]:.4f}", abs(got - ip.NECK_CLIP_RANGE[0]) < 1e-9
              and getattr(me.policy, "neck_clip_count", 0) == n0 + 1, f"got {got:.4f}")
        check(f"d{k}: d{1 - k}'s targets untouched", np.array_equal(other.bam.q_target, before_other))


def isolation_check():
    say("== isolation, negative control (two worlds = two envs, same overlapping layout)")
    with contextlib.redirect_stdout(io.StringIO()):
        wa, wb = dw.DuoWorld(2), dw.DuoWorld(2)
    trace = []
    for w in (wa, wb):
        layout(w, sep=0.6)
        w.place_ball(0.0, 0.0)                       # ball between the ducks, same spot in both envs
    wa.data.qvel[wa.bva] = 1.0                        # launch the ball in env A only
    b0 = wb.ball()[0].copy()
    max_b_move = 0.0
    foreign = 0
    for k in range(60):
        for e, w in enumerate((wa, wb)):
            w.step()
            ng = w.model.ngeom
            for c in w.contacts():
                trace.append({"env": e, "t": round(w.t, 2), "geom1": c[0], "geom2": c[1], "own1": c[2], "own2": c[3]})
                foreign += int(not (0 <= c[0] < ng and 0 <= c[1] < ng))
        max_b_move = max(max_b_move, float(np.linalg.norm(wb.ball()[0] - b0)))
    a_move = float(np.linalg.norm(wa.ball()[0] - b0))
    check("ball launched in env A moved there", a_move > 0.05, f"{a_move * 1000:.0f} mm")
    check("env B's ball did not move", max_b_move < 1e-6, f"max {max_b_move * 1000:.3f} mm")
    check("every contact references its own env's geoms (separate MjData)", foreign == 0, f"{len(trace)} contacts logged")
    return trace


def contact_check():
    say("== contact, positive control (same world)")
    with contextlib.redirect_stdout(io.StringIO()):
        w = dw.DuoWorld(2)
    trace, seen = [], set()
    w.bodies[0].reset(-0.16, 0.0, 0.0)                # trunks ~0.32 m apart, facing each other
    w.bodies[1].reset(0.16, 0.0, math.pi)
    w.place_ball(-0.16 + 0.09, -0.042)               # at d0's right foot (kick offset)
    w.reset_clock()
    for b in w.bodies:
        b.set_twist((0.2, 0.0, 0.0))                 # walk into each other
    for k in range(200):
        w.step()
        for c in w.contacts():
            pair = tuple(sorted((c[2], c[3])))
            seen.add(pair)
            if pair in (("d0", "d1"), ("ball", "d0"), ("ball", "d1")):
                trace.append({"env": 0, "t": round(w.t, 2), "geom1": c[0], "geom2": c[1], "body1": c[2], "body2": c[3],
                              "dist_mm": round(c[4] * 1000, 2)})
    check("duck-duck contacts occur (d0 <-> d1)", ("d0", "d1") in seen,
          f"{sum(1 for t in trace if {t['body1'], t['body2']} == {'d0', 'd1'})} contact-ticks")
    check("ball-d0 contacts occur", ("ball", "d0") in seen)
    check("ball-d1 contacts occur", ("ball", "d1") in seen, "(ball pushed into d1)" if ("ball", "d1") in seen else
          "not reached in this layout")
    check("each duck touches the floor", ("d0", "world") in seen and ("d1", "world") in seen)
    return trace


def idempotence_check():
    say("== idempotence (build the world twice; contact filtering must not change or drop)")
    with contextlib.redirect_stdout(io.StringIO()):
        w1, w2 = dw.DuoWorld(2), dw.DuoWorld(2)
    m1, m2 = w1.model, w2.model
    same = all(np.array_equal(getattr(m1, f), getattr(m2, f)) for f in
               ("geom_contype", "geom_conaffinity", "geom_condim", "geom_priority", "exclude_signature"))
    check("contact filtering identical across two builds", same)
    check("excludes: one per body (2)", m1.nexclude == 2, f"nexclude {m1.nexclude}")
    pairs = []
    for sig in m1.exclude_signature:
        a, b = int(sig) >> 16, int(sig) & 0xFFFF
        pairs.append(tuple(sorted((m1.body(a).name, m1.body(b).name))))
    want = {tuple(sorted((f"{p}neck_pitch", f"{p}jaw_soft"))) for p in w1.prefixes}
    check("each body keeps its own neck_pitch/jaw_soft exclude", set(pairs) == want, str(pairs))
    s1, s2 = dw.build_spec(2), dw.build_spec(2)
    check("build_spec twice: same element counts", (len(s1.geoms), len(s1.actuators), len(s1.excludes)) ==
          (len(s2.geoms), len(s2.actuators), len(s2.excludes)), f"geoms {len(s1.geoms)}, actuators {len(s1.actuators)}, "
          f"excludes {len(s1.excludes)}")


def fail_loud_check(world):
    say("== fail loud (unknown names raise)")

    def raises(fn):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                fn()
        except (KeyError, ValueError, RuntimeError) as e:
            return True, type(e).__name__ + ": " + str(e)[:70]
        return False, "no exception"

    for label, fn in (
        ("unknown body prefix (PolicyInference body_prefix='d9_')", lambda: ip.PolicyInference(
            world.model, world.data, walking_onnx_path=os.path.join(REPO, POLICIES["velstand_4250"]), new_cmd_obs=True,
            use_projected_gravity=True, body_prefix="d9_")),
        ("unprefixed PolicyInference on a multi-body world", lambda: ip.PolicyInference(
            world.model, world.data, walking_onnx_path=os.path.join(REPO, POLICIES["velstand_4250"]), new_cmd_obs=True,
            use_projected_gravity=True)),
        ("unknown site on a body (site_local('nope'))", lambda: world.bodies[0].site_local("nope")),
        ("BAM actuator groups that miss a body (body_prefixes=('d0_',))", lambda: ip.load_mujoco_with_bam_spec(
            dw.build_spec(2), ip.load_bam_model(ip.BAM_KP_FW, 7.4, 0.0), 0.005, 0.1, ip.BAM_VIN_MIN, body_prefixes=("d0_",))),
        ("stepping a single body in a shared world", lambda: world.bodies[0].step()),
        ("unknown geom name in the world", lambda: world.model.geom("d0_nope")),
    ):
        ok, why = raises(fn)
        check(label, ok, why)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "logs/evals/rung8_2026-12-12/preflight"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    say("Rung 8 Stage 0 preflight -- two exact clones (d0_, d1_) + one ball, 4 m field, CPU MuJoCo + BAM, "
        "frozen VelStand 4250")
    receipt()
    with contextlib.redirect_stdout(io.StringIO()):
        world = dw.DuoWorld(2)
    single = single_reference()
    identity(world, single)
    obs_check(world)
    action_check()
    clone_vs_single(single)
    neck_clip_check(world)
    iso_trace = isolation_check()
    con_trace = contact_check()
    idempotence_check()
    fail_loud_check(world)
    say("")
    say(f"PREFLIGHT: {'PASS' if not FAILS else 'FAIL'} ({len(FAILS)} failed: {FAILS})")
    open(os.path.join(a.out, "PREFLIGHT.txt"), "w").write("\n".join(L) + "\n")
    json.dump({"isolation_negative_control": iso_trace[:400], "contact_positive_control": con_trace[:400]},
              open(os.path.join(a.out, "contacts_trace.json"), "w"), indent=0)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
