# Microduck sprint, by Hack8org (third-party policy)

> **Policy by [Hack8org](https://huggingface.co/Hack8org), a makerspace in Bietigheim-Bissingen, Germany.**
> Original model page: **[Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06](https://huggingface.co/Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06)**
> Hosted here with Hack8org's permission (granted 2026-12-20 on the model page's discussion #1), under the Apache License 2.0 that Hack8org applied upstream. See [`LICENSE`](LICENSE).

<p align="center">
  <img src="../../images/microduck_hack8_sprint_chase_demo.gif" alt="Two Microducks on a 4 m field in the MuJoCo viewer; one runs fast in a straight line toward an orange ball, brakes, and lines up to kick it, while the other waits on a blue support disc" width="70%" />
</p>
<p align="center"><em>Hack8org's sprint policy, used as a straight-line chase gear in my two-duck soccer supervisor (rung 8). The duck sprints, brakes with the sprint policy itself, then hands back to VelStand to line up the kick. The blue disc is the other duck's support spot. Dillon's viewer recording, sim only. Policy: <a href="https://huggingface.co/Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06">Hack8org</a>.</em></p>

**This is the first policy in this vault that I didn't train.** Hack8org trained it on their own task (`Mjlab-Sprint2m-MicroDuck`). Everything below the contract section is my own sim testing of it, on my harness. It has **never run on hardware here**: my Microduck (d10de) arrives around February–April 2027.

## The contract

| | |
|---|---|
| File | `hack8_sprint_v06.onnx` (byte-identical to Hack8org's `policy.onnx`) |
| Shape | `[1, 61]` → `[1, 14]`, 50 Hz, observation normalizer baked into the ONNX. Batch size fixed at 1. |
| Observations | `base_ang_vel, projected_gravity, joint_pos, joint_vel, actions, command, head_command, body_command`: the same 61-D layout as the other Microduck policies here |
| Joint order, default pose, `action_scale` | Identical to [VelStand](../velstand/README.md) (embedded ONNX metadata); `action_scale` 1.0, so no remap is needed |
| Command | Constant twist `[vx, vy, wz]`; head and body slots unused (zeros); idle is `[0, 0, 0]` |
| Kind | Perpetual gait, entered from a standing pose (Hack8org's `manifest.json`, schema 2, kept here unchanged) |
| Training (Hack8org) | `Mjlab-Sprint2m-MicroDuck`, repo `hack8-space/microduck-challenges` @ `15c81b9a2`, checkpoint 1500, seed 1, base `mjlab-microduck 0.1.0`. Their claim: 2 m in 1.468 s in their local sim |
| Design intent (Hack8org) | A relatively upright running posture, so transitions between movement policies are easier. Shifting the centre of mass forward is still to be explored on their side |

## What I measured (sim only)

All of it is CPU MuJoCo with the BAM actuator model, a 1-step action delay, my all-collisions robot model and ground-truth state. VelStand HeadJamRecover 4250 is the control. These are numbers **on my sim, not a check of Hack8org's claim**: our harnesses differ (robot model, delay, actuator model).

### Straight 2 m sprint (10 episodes per row, standing start)

| Command vx | Sprint: time to 2 m (median) | Falls | VelStand 4250: time to 2 m |
|---|---|---|---|
| 0.5 | 3.64 s | 0/10 | 4.68 s |
| 1.0 | **1.97 s** | 0/10 | 3.99 s |
| 1.5 | **1.89 s** (top speed 1.52 m/s) | 0/10 | did not reach 2 m (10/10 falls) |
| 2.0 | reached 2 m once | 9/10 | did not reach 2 m |

### Turning, hand-offs and falls

- **It runs straight; it cannot turn.** Turn commands of ±0.3 and ±0.6 rad/s fell 10/10 at every speed. Heading trim of ±0.05 rad/s is clean, and +0.1 rad/s fell 4 of 4 in a fine probe. It is a straight-line specialist gear, not primary locomotion.
- **Hand-offs:**
  - **Sprint → VelStand, abrupt swap at speed:** 57 of 60 fell.
  - **Brake with the sprint first** (command `[0, 0, 0]`), then swap when below 0.15 m/s: 0/30 falls at vx 1.0, 3/30 at vx 1.5 (all during braking). Stopping distance is about 0.45–0.65 m from 1.0–1.4 m/s (360 stops, 0 falls).
  - **VelStand (standing) → sprint:** 0/20 falls; 0.5 m/s in about 0.4 s.
- **Getting up:** the sprint policy alone got up 2 times in 20. Swapping to VelStand got it up 20/20 in about 1.7–1.9 s.
- **Neck:** VelStand 4250's neck clip makes no measurable difference to this policy.

### In the soccer supervisor (`--gear sprint`, off by default)

I use it as an optional chase gear in my rung 8 two-duck supervisor:
- VelStand turns and stops;
- the sprint runs the straight leg (trim ±0.05 rad/s);
- the sprint brakes itself;
- VelStand takes over to line up the kick;
- any fall hands straight to VelStand.

Paired A/B, the same 40 seeds (300–339) per cell, median time to possession:

| Chase | Walk at 0.20 m/s | Sprint gear | VelStand walking at 0.40 m/s |
|---|---|---|---|
| Long (ball 1.5–2.6 m away) | 15.59 s | 11.55 s | 11.13 s |
| Long, with pushes | 16.18 s | 11.90 s | 11.50 s |
| Short (0.4–1.7 m) | 9.67 s | 9.59 s | 9.01 s |
| Short, with pushes | 10.76 s | 9.84 s | 9.42 s |

- **Long chases:** the sprint gear is 4.02 s faster than a walking chaser capped at 0.20 m/s (4.59 s with pushes). On short chases there's usually no room to use it (0.00 s median).
- **The sprint caused no falls:** every fall in that battery was an induced push.
- **Disclosure:** my own VelStand, simply allowed to walk at 0.40 m/s, roughly matched the sprint on long chases. The walking arm was a median 0.34 s quicker, 95% CI [−1.30, +0.14], so no clear difference. On this small 4 m field, a faster walk gets most of the gain.
- **What I chose:** the 0.40 m/s walk is my default chaser. The sprint stays a selectable option, because it is a great-looking gait and should matter more on longer legs or a bigger field.

## Run it (from the microduck_rl repo root, without the PRIME prefix)

Put `hack8_sprint_v06.onnx` at `external/hack8_sprint_v06/policy.onnx` in a [dillonfaulk/microduck_rl](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers) checkout. That's the path the scripts expect.

```bash
# straight sprint: stand 2 s, then run at vx 1.0 for 6 s
env -u PYTHONPATH MICRODUCK_NECK_CLIP=0 uv run python logs/evals/hack8_sprint_2026-12-18/sprint_battery.py sprint=external/hack8_sprint_v06/policy.onnx --viewer 1.0

# as the chase gear in the two-duck supervisor (the GIF above; it was recorded with the walking parts at 0.20 m/s)
env -u PYTHONPATH MICRODUCK_NECK_CLIP=1 uv run python scripts/rung8_loose.py --viewer --gear sprint --walk-cap 0.20 --spawn long --no-push --seed-ep 302
```

## Files

| Path | What it is |
|---|---|
| `hack8_sprint_v06.onnx` | Hack8org's policy, unchanged |
| `manifest.json` | Hack8org's policy manifest, unchanged |
| `MODEL_CARD_UPSTREAM.md` | Hack8org's model card as of their repo commit `27719a9f` (with the Apache-2.0 license tag) |
| `LICENSE` | Apache License 2.0, the license Hack8org applied upstream |
| `metadata.json` | Hashes, provenance, permission, my measured results |
| `code/` | My test harnesses and the soccer supervisor that uses the sprint gear: `sprint_battery.py`, `admission2.py`, `brake_probe.py`, `rung8_loose.py`, `rung8_chase_ab.py`, `cap_probe.py`, `stage_b.py` |
| `results/` | The battery outputs quoted above |

`code/` is a snapshot of [dillonfaulk/microduck_rl @ local/velstand-own-teachers](https://github.com/dillonfaulk/microduck_rl/tree/local/velstand-own-teachers) (commits `9eae224a`, `abfa4848`, `683dc6e3`, `d6673cc1`).

## License and attribution

- **The policy** (`hack8_sprint_v06.onnx`, `manifest.json`, `MODEL_CARD_UPSTREAM.md`) is **© Hack8org, Apache License 2.0** (see `LICENSE`). If you use it, credit Hack8org and link back to the [original model page](https://huggingface.co/Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06), as Hack8org asked.
- **My test code and results** in `code/` and `results/` build on [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0). Credit Pollen Robotics for the robot and training stack.

Thank you to Heiko and Hack8org for sharing it.
