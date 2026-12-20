"""Rung 8 chase A/B (2026-12-19): the Stage 2 supervisor with the chaser walking (VelStand 4250, the default) vs with the
sprint gear (Hack8 sprint v06, OPTION, default off). Brief: n3z-jr -> Claude Code mail 2026-12-19, section 2.

Paired: both arms run the SAME fresh seeds (300+; supervisor and gear were developed on 0-29). Cells: spawn "stage2" (ball
0.4-1.7 m from the ducks) and "long" (1.5-2.6 m from both), each without pushes and with Stage 2's push pattern (the
chaser pushed over in 3 of 4 episodes). Primary number: paired difference in time to possession (sprint - walk).

  env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_chase_ab.py [--n 40]
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rung8_loose as rl  # noqa: E402

OUT = os.path.join(rl.REPO, "logs/evals/rung8_2026-12-19/chase_ab")


def ci(d, seed=0):
    r = np.random.default_rng(seed)
    b = np.median(r.choice(d, (10000, len(d))), axis=1)
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def cell(rows, spawn, push):
    q = {g: {r["ep"]: r for r in rows if r["spawn_kind"] == spawn and r["push_cell"] == push and r["gear"] == g} for g in ("walk", "sprint")}
    n = len(q["walk"])
    L = [f"== spawn {spawn}, {'Stage 2 push pattern' if push else 'no pushes'}: {n} paired seeds"]
    both = [e for e in q["walk"] if q["walk"][e]["possession_t"] is not None and q["sprint"][e]["possession_t"] is not None]
    for g in ("walk", "sprint"):
        R = list(q[g].values())
        t = [r["possession_t"] for r in R if r["possession_t"] is not None]
        s = [r["strike_t"] for r in R if r["strike_t"] is not None]
        ind = sum(sum(e["ev"] == "FALL" and bool(e.get("induced")) for e in r["events"]) for r in R)
        fl = sum(sum(r["falls"].values()) for r in R)
        ends = {k: sum(r["end"] == k for r in R) for k in sorted({r["end"] for r in R})}
        bm = sum((r["ball_moved_before_possession_m"] or 0) > 0.02 for r in R)
        L.append(f"  {g:6s} possession {len(t)}/{n}: median {np.median(t):.2f} s [{min(t):.1f}, {max(t):.1f}]; strike {len(s)}/{n}: median "
                 f"{np.median(s):.2f} s; falls {fl} ({ind} induced, {fl - ind} not); duck-duck contact eps {sum(r['dd_contact_ticks'] > 0 for r in R)}; "
                 f"ball moved > 2 cm before possession {bm}; ends {ends}")
    d = np.array([q["sprint"][e]["possession_t"] - q["walk"][e]["possession_t"] for e in both])
    lo, hi = ci(d)
    L.append(f"  PAIRED possession (sprint - walk), n={len(d)}: median {np.median(d):+.2f} s [95% CI {lo:+.2f}, {hi:+.2f}], mean {d.mean():+.2f}; "
             f"faster {int((d < -0.05).sum())}, same {int((abs(d) <= 0.05).sum())}, slower {int((d > 0.05).sum())} (worst {d.max():+.2f} s)")
    used = [e for e in both if any(x["ev"] == "SPRINT_START" for x in q["sprint"][e]["events"])]
    if used:
        du = np.array([q["sprint"][e]["possession_t"] - q["walk"][e]["possession_t"] for e in used])
        L.append(f"  episodes where the sprint engaged: {len(used)}/{n}; paired median there {np.median(du):+.2f} s")
    legs = [x for r in q["sprint"].values() for x in r["events"] if x["ev"] == "SPRINT_END"]
    sf = [x for r in q["sprint"].values() for x in r["events"] if x["ev"] == "SPRINT_FALL"]
    if legs or sf:
        os_ = [x["overshoot_m"] for x in legs if x["why"] == "arrive"]
        fd = [x["final_dist_m"] for x in legs if x["why"] == "arrive"]
        L.append(f"  sprint legs finished {len(legs)} (ended by { {w: sum(x['why'] == w for x in legs) for w in sorted({x['why'] for x in legs})} }), "
                 f"leg length median {np.median([x['leg_m'] for x in legs]):.2f} m; falls in the gear {len(sf)} "
                 f"({sum(bool(x['induced']) for x in sf)} induced)")
        if os_:
            L.append(f"  legs that arrived: overshoot median {np.median(os_):.2f}, max {max(os_):.2f} m; distance from the aim point median "
                     f"{np.median(fd):.2f}, max {max(fd):.2f} m")
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=300)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    jobs, tags = [], []
    for spawn in ("stage2", "long"):
        for push in (False, True):
            for gear in ("walk", "sprint"):
                for ep in range(a.seed_base, a.seed_base + a.n):
                    jobs.append((ep, {"gear": gear, "spawn": spawn, **({} if push else {"induce": False})}))
                    tags.append(push)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        rows = list(ex.map(rl.run, jobs, chunksize=2))
    for r, p in zip(rows, tags):
        r["push_cell"] = p
    L = [f"Rung 8 chase A/B: walking chaser (VelStand 4250, default) vs sprint gear (Hack8 sprint v06 at vx {rl.SPRINT_VX}, option); "
         f"seeds {a.seed_base}..{a.seed_base + a.n - 1}, paired; CPU MuJoCo + BAM, GT, neck clip on", ""]
    for spawn in ("stage2", "long"):
        for push in (False, True):
            L += cell(rows, spawn, push) + [""]
    print("\n".join(L))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "CHASE_AB.txt"), "w").write("\n".join(L) + "\n")
    for r in rows:
        r.pop("decisions"), r.pop("close_to_chaser")
    json.dump(rows, open(os.path.join(a.out, "chase_ab.json"), "w"), default=str)
