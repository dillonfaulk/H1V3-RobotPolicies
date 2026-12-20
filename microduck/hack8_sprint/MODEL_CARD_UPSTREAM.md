---
tags:
- microduck
- robotics
- reinforcement-learning
- onnx
library_name: microduck
pipeline_tag: robotics
license: apache-2.0
---

# sprint-2m-hack8-extreme-speed-v06

Six sprint experiments brought our HACK8 duck to 1.468 seconds in local simulation. We refined forward progress, velocity tracking and foot air time without changing the motor model. Real hardware testing is still pending.

A **perpetual** policy for the [microduck](https://github.com/pollen-robotics/microduck) (61-D observation, 14 actions, 50 Hz). Runs until told otherwise — a gait, loaded into a policy slot.

## Run it on a robot

```bash
sudo robotctl policy load <slot> Hack8org/microduck-sprint-2m-hack8-extreme-speed-v06
```

The observation normalizer is baked into `policy.onnx`; feed raw observations.
`manifest.json` follows schema 2 of the microduck policy manifest (`docs/policy-manifest.md` in the daemon repo).

## Training

- **task_id**: `Mjlab-Sprint2m-MicroDuck`
- **repo**: `https://github.com/hack8-space/microduck-challenges.git`
- **branch**: `hack8/experiment/extreme-speed-v06`
- **commit**: `15c81b9a2`
- **checkpoint**: `1500`
- **seed**: `1`
- **base**: `mjlab-microduck 0.1.0 @ 1efd853be`
- **started**: `2026-12-14T19:54:15Z`

## Reproduce

Same code, same `uv.lock`, same command, same seed. Training it again yields a comparable policy, not the same weights: GPU reinforcement learning is not bit-reproducible across machines.

```bash
git clone https://github.com/hack8-space/microduck-challenges.git
cd microduck-challenges
git checkout 15c81b9a2
uv sync
uv run train Mjlab-Sprint2m-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.seed 1 --agent.logger tensorboard --agent.run-name hack8-extreme-speed-v06
```