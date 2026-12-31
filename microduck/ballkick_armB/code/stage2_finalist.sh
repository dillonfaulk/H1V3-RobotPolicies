#!/bin/bash
# Arm B evaluation, stage 2 (PLAN.md): finalist by the pre-committed rule = model_2624 (lowest sideways sensitivity,
# +0.0038 deg/mm, among checkpoints with uncal peak 0.65-0.85 m/s; STAGE1.txt). Calibration = minus its uncal drift
# (+2.3 deg) -> KICK_AIM_OFFSET_DEG=-2.3, stance 0. VelStand 4250 + neck clip throughout.
cd ~/microduck_rl
D=logs/evals/ballkick/armB_t050_eval_2026-12-29
O=$D/onnx/armB_model_2624.onnx
V=logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx
P=logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx
A=-2.3
mkdir -p $D/stage2
export MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
CAL="KICK_STANCE_SHIFT=0 KICK_AIM_OFFSET_DEG=$A"
for s in 0 1; do   # bars 1, 3, 4 (missions)
  env $CAL env -u PYTHONPATH uv run python scripts/kick_mission.py $V $O --foot right --precision $P --runs 30 --seed $s \
    > $D/stage2/armB2624_cal_s$s.txt 2>&1 &
done
KB="env -u PYTHONPATH uv run python scripts/kick_battery.py"   # bar 4 (batteries), v3 finalists.sh protocol
$KB $O --episodes 50 --target 0.50 --foot right --out $D/stage2/battery.csv > $D/stage2/battery.txt 2>&1 &
H="--scene allcollisions_ball --prestand $V --prestand-s 1.5 --handoff $V --handoff-at 2.0"
$KB $O --episodes 50 --target 0.50 --foot right $H --out $D/stage2/handoff.csv > $D/stage2/handoff.txt 2>&1 &
for pa in 1.0 3.5; do
  $KB $O --episodes 50 --target 0.50 --foot right $H --push-at $pa --push-v 0.3 --out $D/stage2/push$pa.csv > $D/stage2/push$pa.txt 2>&1 &
done
wait
# bar 5: Stage 3a triple goal, calibrated, fresh seeds 4300-4599 (300 shots)
env $CAL STAGE3A_KICK=$O env -u PYTHONPATH uv run python logs/evals/rung8_2026-12-23/stage3a/triple_goal_battery.py \
  --seed-base 4300 --n 50 --out $D/stage2/stage3a > $D/stage2/stage3a.log 2>&1
# bar 6: 3b development set (seeds 3900-3939), goalie unchanged, locked counting
env $CAL STAGE3B_KICK=$O env -u PYTHONPATH uv run python logs/evals/rung8_2026-12-27/stage3b/goalie_1v1.py \
  --seed-base 3900 --n 20 --dists 0.8,1.2 --out $D/stage2/stage3b_dev > $D/stage2/stage3b_dev.log 2>&1
echo STAGE2_DONE
