"""Stage A of the faster-walk arm (2026-12-19): where does VelStand 4250 stop being a reliable walker?

Brief: n3z-jr -> Claude Code mails 2026-12-19 (cap sweep + amendment). Single duck, flat floor, CPU MuJoCo + BAM, neck clip
on, frozen policy. Caps = the commanded forward speed. Own seeds (not 300-339). 10 episodes per cell, never pooled.
Open loop, 8 s of (vx, 0, wz) after a 1-3 s stand: wz 0 (straight) and +-0.3, +-0.6 rad/s (the chase supervisor's turn
command range, TURN_MIN..TURN_MAX). Rates are means over 1-8 s.
Closed loop ("steer"): the chase supervisor's own walk_twist to a point 1.5 m away, 90 deg left or right, 15 s limit.

SELECTION RULE, fixed before the first run: a cap qualifies with 0 falls in all its cells AND turning success >= 9/10 in
every open-loop turning cell (no fall, achieved / commanded yaw rate within 0.5-1.5) AND >= 9/10 arrivals on each steer
side. Stage B runs the fastest qualifying cap and the next cap below it.
"""
import json
import math
import os
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path[:0] = [os.path.join(REPO, "scripts"), os.path.join(REPO, "logs/evals/hack8_sprint_2026-12-18")]
CAPS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45)      # 0.20 = today's cap, for reference
CONDS = (0.0, 0.3, -0.3, 0.6, -0.6, "left", "right")
WARM, RUN, STEER_D, STEER_MAX = 1.0, 8.0, 1.5, 15.0


def run(job):
    cap, cond, ep = job
    import admission2 as a2
    import rung8_loose as rl
    sim, acts, rng, ok = a2._episode(800_011 * ep + 41, "vel")
    out = {"cap": cap, "cond": cond, "ep": ep, "fell": not ok}
    if not ok:
        return out
    (x0, y0, yaw0), _, _ = sim.pose()
    t0 = sim.t
    if isinstance(cond, str):
        a = yaw0 + math.copysign(math.pi / 2, 1 if cond == "left" else -1)
        P = np.array([x0 + STEER_D * math.cos(a), y0 + STEER_D * math.sin(a)])
        path, last = 0.0, np.array([x0, y0])
        while sim.t - t0 < STEER_MAX:
            tw, _ = rl.walk_twist(sim, P, P, far=0.0, cap=cap)
            sim.set_twist(tw)
            sim.step()
            p = np.array(sim.pose()[0][:2])
            path, last = path + float(np.linalg.norm(p - last)), p
            if a2._fallen(sim):
                out["fell"] = True
                return out
            if np.linalg.norm(p - P) < 0.15:
                return {**out, "arrive_s": round(sim.t - t0, 2), "path_ratio": round(path / (STEER_D - 0.15), 2)}
        return {**out, "arrive_s": None}
    sim.set_twist((cap, 0.0, float(cond)))
    v, w, yaw, prev = [], [], 0.0, yaw0
    while sim.t - t0 < RUN:
        sim.step()
        if a2._fallen(sim):
            out["fell"] = True
            return out
        cur = sim.pose()[0][2]
        yaw, prev = yaw + rl._wrap(cur - prev), cur
        if sim.t - t0 >= WARM:
            v.append(sim.achieved()[0])
            w.append(yaw)
    rate = (w[-1] - w[0]) / (RUN - WARM)
    return {**out, "v": round(float(np.mean(v)), 3), "wz": round(rate, 3),
            "heading_err_deg": round(math.degrees(yaw - float(cond) * RUN), 1)}


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


if __name__ == "__main__":
    n = 10
    jobs = [(c, k, e) for c in CAPS for k in CONDS for e in range(n)]
    with ProcessPoolExecutor(15, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(run, jobs, chunksize=4))
    L = ["Stage A cap probe: VelStand 4250, open loop 8 s and closed-loop steer; 10 episodes per cell (own seeds)",
         " cap   cond   falls  speed m/s (ach/cmd)   yaw rate med [min,max] (ratio)      |heading err| 8 s  turn ok | steer arrivals, time, path/straight"]
    qual = {}
    for c in CAPS:
        good = True
        for k in CONDS:
            q = [r for r in R if r["cap"] == c and r["cond"] == k]
            f = sum(r["fell"] for r in q)
            s = f"{c:.2f}  {k if isinstance(k, str) else format(k, '+.1f'):>5s}  {f:2d}/{n}"
            if isinstance(k, str):
                a = [r for r in q if r.get("arrive_s")]
                good &= f == 0 and len(a) >= 9
                s += f"  {'':66s}| {len(a)}/{n}, {med([r['arrive_s'] for r in a]):.1f} s, {med([r['path_ratio'] for r in a]):.2f}x"
            else:
                o = [r for r in q if not r["fell"]]
                w = [r["wz"] for r in o]
                s += f"  {med([r['v'] for r in o]):.3f} ({med([r['v'] for r in o]) / c:.2f})         "
                s += f"{med(w):+.3f} [{min(w, default=0):+.3f},{max(w, default=0):+.3f}]" + (f" ({med(w) / k:.2f})" if k else " (  - )")
                s += f"   {med([abs(r['heading_err_deg']) for r in o]):6.1f} deg"
                if k:
                    t = sum(0.5 <= r["wz"] / k <= 1.5 for r in o)
                    good &= f == 0 and t >= 9
                    s += f"      {t}/{n}"
                else:
                    good &= f == 0
            L.append(s)
        qual[c] = good
        L.append(f"      -> cap {c:.2f}: {'QUALIFIES' if good else 'does not qualify'}")
    ok = [c for c in CAPS if qual[c]]
    top = max(ok) if ok else None
    L.append(f"RULE: fastest qualifying cap {top}; Stage B bracket {[c for c in (top, CAPS[CAPS.index(top) - 1])] if top and top > 0.20 else 'none'}")
    print("\n".join(L))
    open(os.path.join(HERE, "CAP_PROBE.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(HERE, "cap_probe.json"), "w"))
