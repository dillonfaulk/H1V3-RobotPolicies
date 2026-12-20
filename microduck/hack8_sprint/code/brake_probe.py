"""Sprint stopping distance vs speed at the brake (for the chase gear's brake trigger). VelStand stands, swap to the
sprint at (vx,0,0) for T s, then the sprint's idle twist; stop = speed < 0.15 m/s held 0.2 s (then swap to 4250, 2 s)."""
import math, os, sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(job):
    import admission2 as a2
    vx, T, ep = job
    sim, acts, rng, ok = a2._episode(700_001 * ep + 37, "vel")
    sim.policy.ort_session = a2._C["spr"]
    sim.set_twist((vx, 0.0, 0.0))
    p = lambda: np.array(sim.pose()[0][:2])
    p0, t0 = p(), sim.t
    while sim.t - t0 < T:
        sim.step()
        if a2._fallen(sim):
            return (vx, T, "fell_run", 0, 0, 0, 0)
    v, pb, tb, slow = a2._fwd_speed(sim), p(), sim.t, 0
    run_d = float(np.linalg.norm(pb - p0))
    sim.set_twist((0.0, 0.0, 0.0))
    while sim.t - tb < 4.0 and slow < 10:
        sim.step()
        slow = slow + 1 if a2._fwd_speed(sim) < 0.15 else 0
        if a2._fallen(sim):
            return (vx, T, "fell_brake", run_d, v, 0, 0)
    stop, ts = float(np.linalg.norm(p() - pb)), sim.t - tb
    sim.policy.ort_session = a2._C["vel"]
    t1 = sim.t
    while sim.t - t1 < 2.0:
        sim.step()
        if a2._fallen(sim):
            return (vx, T, "fell_after", run_d, v, stop, ts)
    return (vx, T, "ok", run_d, v, stop, ts)


if __name__ == "__main__":
    Ts = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.4, 1.8)
    jobs = [(vx, T, e) for vx in (1.0, 1.5) for T in Ts for e in range(20)]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(run, jobs, chunksize=4))
    L = ["vx    T   falls(run/brake/after)  run_m  v@brake  stop_m med [p10,p90] max   stop_s"]
    for vx in (1.0, 1.5):
        for T in Ts:
            r = [x for x in R if x[0] == vx and x[1] == T]
            ok = [x for x in r if x[2] in ("ok", "fell_after")]
            f = [sum(x[2] == k for x in r) for k in ("fell_run", "fell_brake", "fell_after")]
            s = np.array([x[5] for x in ok])
            L.append(f"{vx:.1f} {T:4.1f}   {f[0]}/{f[1]}/{f[2]} of {len(r)}   {np.median([x[3] for x in ok]):5.2f}  {np.median([x[4] for x in ok]):5.2f}   "
                     f"{np.median(s):.2f} [{np.percentile(s, 10):.2f},{np.percentile(s, 90):.2f}] {s.max():.2f}   {np.median([x[6] for x in ok]):.2f}")
        ok = [x for x in R if x[0] == vx and x[2] in ("ok", "fell_after")]
        V, S = np.array([x[4] for x in ok]), np.array([x[5] for x in ok])
        c, *_ = np.linalg.lstsq(np.c_[V, V * V], S, rcond=None)
        L.append(f"  fit stop = {c[0]:.3f} v + {c[1]:.3f} v^2, residual std {np.std(S - c[0] * V - c[1] * V * V):.3f} m, max under-prediction {np.max(S - c[0] * V - c[1] * V * V):.3f}")
    print("\n".join(L))
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "BRAKE_PROBE.txt"), "w").write("\n".join(L) + "\n")
