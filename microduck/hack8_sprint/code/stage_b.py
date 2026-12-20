"""Stage B of the faster-walk arm (2026-12-19): paired chase battery, chaser walking cap raised (supporter stays 0.20).

Arms: walk 0.20 (Stage 2), sprint gear, walk 0.40, walk 0.45 (bracket from CAP_PROBE.txt's preset rule). Seeds 300-339
reused exactly (Dillon); the walk 0.20 and sprint arms are re-run and must equal chase_ab.json. One shot, no tuning here.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../../scripts")))
import rung8_loose as rl  # noqa: E402
from rung8_chase_ab import ci  # noqa: E402

ARMS = {"walk 0.20": {"gear": "walk"}, "sprint": {"gear": "sprint"},
        "walk 0.40": {"gear": "walk", "walk_cap": 0.40}, "walk 0.45": {"gear": "walk", "walk_cap": 0.45}}


def go(job):
    arm, spawn, push, ep = job
    r = rl.run((ep, {**ARMS[arm], "spawn": spawn, **({} if push else {"induce": False})}))
    r.update(arm=arm, push_cell=push)
    r.pop("decisions"), r.pop("close_to_chaser")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed-base", type=int, default=300)
    ap.add_argument("--out", default=HERE)
    a = ap.parse_args()
    eps = range(a.seed_base, a.seed_base + a.n)
    jobs = [(m, s, p, e) for m in ARMS for s in ("long", "stage2") for p in (False, True) for e in eps]
    with ProcessPoolExecutor(16, mp_context=mp.get_context("spawn")) as ex:
        R = list(ex.map(go, jobs, chunksize=2))
    K = {(r["arm"], r["spawn_kind"], r["push_cell"], r["ep"]): r for r in R}
    L = [f"Stage B: chaser walk cap 0.40 / 0.45 vs walk 0.20 and sprint; seeds {a.seed_base}..{a.seed_base + a.n - 1}, {a.n} paired per cell"]
    if a.seed_base == 300:
        old = json.load(open(os.path.join(HERE, "../chase_ab/chase_ab.json")))
        bad = 0
        for o in old:
            r = K[("sprint" if o["gear"] == "sprint" else "walk 0.20", o["spawn_kind"], o["push_cell"], o["ep"])]
            bad += any(json.loads(json.dumps(r[k], default=str)) != o[k] for k in o)
        L.append(f"re-run of the walk 0.20 and sprint arms vs chase_ab.json: {len(old) - bad}/{len(old)} episodes identical")
    for s in ("long", "stage2"):
        for p in (False, True):
            L += ["", f"== {'long (1.5-2.6 m)' if s == 'long' else 'short (Stage 2, 0.4-1.7 m)'}, {'pushes' if p else 'no pushes'}"]
            for m in ARMS:
                q = [K[m, s, p, e] for e in eps]
                t = [r["possession_t"] for r in q if r["possession_t"] is not None]
                st = [r["strike_t"] for r in q if r["strike_t"] is not None]
                ind = sum(sum(x["ev"] == "FALL" and bool(x.get("induced")) for x in r["events"]) for r in q)
                f = sum(sum(r["falls"].values()) for r in q)
                ov = [r["lineup_overshoot_m"] for r in q if r["lineup_overshoot_m"] is not None]
                L.append(f"  {m:9s} possession {len(t)}/{a.n} median {np.median(t):5.2f} s [{min(t):.1f},{max(t):.1f}]; strike {len(st)}/{a.n} median "
                         f"{np.median(st):5.2f}; falls {ind} induced, {f - ind} not; past line-up med {np.median(ov):.2f} max {max(ov):.2f} m; "
                         f"ball moved {sum((r['ball_moved_before_possession_m'] or 0) > 0.02 for r in q)}; contact eps {sum(r['dd_contact_ticks'] > 0 for r in q)}; "
                         f"ends { {k: sum(r['end'] == k for r in q) for k in sorted({r['end'] for r in q})} }")
            for m in ("walk 0.40", "walk 0.45"):
                for ref in ("walk 0.20", "sprint"):
                    d = np.array([K[m, s, p, e]["possession_t"] - K[ref, s, p, e]["possession_t"] for e in eps
                                  if K[m, s, p, e]["possession_t"] is not None and K[ref, s, p, e]["possession_t"] is not None])
                    lo, hi = ci(d)
                    L.append(f"  {m} - {ref:9s}: median {np.median(d):+.2f} s [{lo:+.2f},{hi:+.2f}], mean {d.mean():+.2f}; faster {(d < -0.05).sum()}, "
                             f"same {(abs(d) <= 0.05).sum()}, slower {(d > 0.05).sum()} (n {len(d)}, worst {d.max():+.2f})")
    print("\n".join(L))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "STAGE_B.txt"), "w").write("\n".join(L) + "\n")
    json.dump(R, open(os.path.join(a.out, "stage_b.json"), "w"), default=str)
