# Microduck OmniHop v1 (flat ground)

<p align="center">
  <img src="../../images/microduck_omnihop_demo.gif" alt="Microduck standing on a checkered floor in the MuJoCo viewer, making small two-foot hops in place, forward, back, left and right onto a green target disc" width="70%" />
</p>
<p align="center"><em>Iteration 7998, Dillon's viewer recording (immediate request): VelStand holds the stand, the hop policy swaps in, hops toward the green disc, and VelStand swaps back.</em></p>

One policy that makes a single two-footed hop on request, in place or toward a small target (forward, back, left or right), then lands and stands still. It's a swap-in policy like PrecisionStep and BallKick: [VelStand](../velstand/README.md) holds the stand, the hop policy takes over for the hop, and VelStand takes back over. **Sim only.** It runs on flat ground; the 10–20 mm step-up stage hasn't been trained yet.

## The contract

| | |
|---|---|
| File | `omnihop_v9c2_model_7998.onnx` |
| Shape | `[1, 61]` → `[1, 14]`, 50 Hz, normalizer baked in. Same layout as VelStand. |
| Twist slots (vx, vy) | The remaining offset to the hop target, in metres, in the trunk's yaw frame, measured from the **stance midpoint** (mean of the two foot sites). Recomputed every step. |
| Body slot 0 (obs index 55, runtime `policy.command[7]`) | The hop request: 1 for 0.6 s, then 0. |
| Request timing | **Immediate** (pulse starts the step the policy swaps in) is the runtime default. A 0.25 s settle before the pulse is the tested fallback. |
| Swap back | After 2.5 s, VelStand (shipped `velstand_headjam_model_4250`) swaps back in. |
| Trained targets | In place, forward/back up to 40 mm, sideways up to 30 mm. |
| ONNX check | Max abs diff vs the PyTorch actor 1.4e-6 over 300 random observations (`code/onnx_check.py`). |

The direction is fed inside every observation frame to a plain MLP, with no separate goal encoder. That's deliberate: a separate encoder can saturate into one motion for every command (IsaacLab PR #9173). The battery checks for exactly that failure (below).

## Results

All numbers are CPU MuJoCo with the BAM actuator model, 1-step delay, and the training solver. Displacement is measured at the stance midpoint when the feet come down from the longest flight.

### Direction battery (50 episodes per row, drift model on)

| Commanded | Immediate request: achieved (fwd, side) mm | 0.25 s settle: achieved mm |
|---|---|---|
| In place (0, 0) | (+2.3, +0.9) | (+2.0, −2.3) |
| Forward (+30, 0) | (+22.9, −2.0) | (+27.7, −0.7) |
| Back (−30, 0) | (−13.6, +4.5) | (−15.6, −6.1) |
| Left (0, +20) | (−7.5, +20.6) | (+2.5, +13.1) |
| Right (0, −20) | (+0.7, −19.6) | (+3.0, −26.7) |
| Fwd/back separation (share of commanded span) | 0.61 | 0.72 |
| Left/right separation | 1.01 | 0.99 |
| "Same hop for every direction" / "direction not followed" flags | none | none |

Drift off gives the same picture (fwd/back 0.62, left/right 1.00, no flags).

### Safety and swap-back (shared regression)

| Check | Result |
|---|---|
| Battery, 1,000 episodes (5 directions × 2 timings × drift on/off × 50) | 0 falls, 0 non-foot contacts, peak spin ≤ 5.1 rad/s, legs end ≤ 1.7° from HOME, 0 extra hops |
| Swap back to VelStand, then stand / walk 0.2 m/s / turn 0.8 rad/s / stop (100) | 0 falls. Walk 0.186–0.188 m/s, turn 0.741–0.751 rad/s, the same as VelStand with no hop (0.186 / 0.758) |
| 0.3 m/s shove at a random time in the first 0.7 s (100) | **2 falls**, both forward hops shoved during push-off. VelStand got both up in 1.8 s. One peaked at 10.8 rad/s, just over the 10.7 bar. |
| BAM friction × 1.5 (100) | 0 falls. Directions hold; forward shrinks 23 → 18.5 mm. |

No soccer mission uses the hop yet, and VelStand 4250 is unchanged, so the soccer rows don't apply.

## How it was trained
- **Task:** `Mjlab-OmniHop-Flat-MicroDuck` (fork-local), 2,048 envs on GPU0, symmetry mirror loss on, drift model on.
- **Drift model** (what the runtime's odometry gets wrong): stride scale bias N(−1.9%, 0.6%), a touchdown jump up to 2 cm, gyro bias ±0.03 rad/s.
- **Lineage:** one chain of plain resumes, 0 → 7998:
  - v3 (0–999): hops in place, plus a fall penalty;
  - v4 (–1998): fuller flight reward and training on the swap-in from VelStand's last action;
  - v5 (–2997): landing returns to HOME, stronger imitation of a probed hop;
  - widen (–4496): full target range. This collapsed into the same hop for every command;
  - v6 (–5495) and v6 chunk 2 (–6000): imitation prior limited to in-place hops, a coarse landing reward and target-progress shaping, a small entropy raise. Direction converged;
  - v9 (6000–6999) and v9 chunk 2 (–7998): target, command and landing measured at the **stance midpoint** instead of the trunk. The trunk re-centres over the feet after landing, and training on it had taught a backward lean instead of a backward hop.
- **Tried and dropped:** v7/v8 (a post-landing trunk-motion penalty). The trunk-motion penalty fought the HOME return. Both were off the shipped chain.

## Run it (from the microduck_rl repo root, without the PRIME prefix)

```bash
env -u PYTHONPATH uv run python scripts/hop_viewer.py <omnihop_v9c2_model_7998.onnx> --auto 2
# keys: 0 in place, 8/2/4/6 fwd/back/left/right, A auto-cycle, S immediate/settle, P push, Q quit

uv run python scripts/hop_battery.py <onnx> --drift both --pulse-delay 0      # direction battery
uv run python scripts/hop_regression.py <onnx> --episodes 20                   # shared regression
```

## Files

| Path | What it is |
|---|---|
| `omnihop_v9c2_model_7998.onnx` | The policy |
| `metadata.json` | Hashes, contract, lineage, measured results |
| `config/` | Task config, and the run's `agent.yaml` / `env.yaml` |
| `code/` | The OmniHop section of `mdp.py`, `hop_battery.py`, `hop_regression.py`, `hop_viewer.py`, `feet_diag.py`, tests, `onnx_check.py` |
| `results/regate_7998/` | Re-gate batteries at both request timings |
| `results/regression_7998/` | Shared regression and its 1,000-episode battery |

`code/` and `config/` are a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers), commits `84059b66`, `a3d57a6c`, `1411f031`.

## Known limits
- **Low hops, about 8 mm of floor clearance.** The battery's strict hop line is 10 mm, so its success column reads 0/50 everywhere; the hops land, stand and go where commanded. Raising height is banked for the step-up stage (trunk-rise reward first, then entropy).
- **Back is the shortest direction:** about −13 to −16 mm for a −30 mm command.
- **Shoves during a forward push-off** can knock it over (2 of 20). VelStand recovers it.
- **Flat ground only.** Step-ups of 10–20 mm are the next stage.
- **Sim only.**

## License and attribution
The policy file is Apache-2.0, like the rest of this repository (see `LICENSE` at the repo root). The task builds on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0, see `LICENSE_UPSTREAM_APACHE-2.0`). Credit Pollen Robotics.
