#!/bin/bash
# Arm B evaluation, stage 1 (PLAN.md): export each checkpoint to ONNX, then per checkpoint 2 x 30 uncalibrated
# missions (seeds 0, 1) and the sideways sweep KICK_LATERAL_SHIFT -8..+8 mm x 20 (seed 7). VelStand 4250 + neck clip.
# Usage: stage1_sweep.sh            (from anywhere; runs after training finished)
set -e
cd ~/microduck_rl
D=logs/evals/ballkick/armB_t050_eval_2026-12-29
R=logs/rsl_rl/ball_kick_v3_right/2026-12-29_19-21-30_armB_t050
V3=logs/rsl_rl/ball_kick_v3_right/2026-11-22_14-22-48_v3_right_ft/v3_right_ft_model_1875.onnx
V=logs/rsl_rl/velstand/2026-11-22_19-47-54_headjamB/2026-11-22_19-47-54_headjamB_model_4250.onnx
P=logs/rsl_rl/precision_step_v2/2026-11-13_16-23-21_v2_chunk1/2026-11-13_16-23-21_v2_chunk1_model_2500.onnx
mkdir -p $D/onnx $D/stage1
for n in 2000 2125 2250 2375 2500 2624; do
  [ -f $D/onnx/armB_model_$n.onnx ] || CUDA_VISIBLE_DEVICES=0 MICRODUCK_BALLKICK_V3=1 MICRODUCK_BALL_TARGET_SPEED=0.50 \
    MICRODUCK_KICK_FOOT=right env -u PYTHONPATH uv run python scripts/export.py Mjlab-BallKick-Flat-MicroDuck \
    --checkpoint-file $R/model_$n.pt --onnx-file $D/onnx/armB_model_$n.onnx --num-envs 1 > $D/onnx/export_$n.log 2>&1
done
jobs=()
for tag in v3R1875 armB2000 armB2125 armB2250 armB2375 armB2500 armB2624; do
  if [ $tag = v3R1875 ]; then O=$V3; else O=$D/onnx/armB_model_${tag#armB}.onnx; fi
  for s in 0 1; do jobs+=("KICK_STANCE_SHIFT=0 KICK_AIM_OFFSET_DEG=0 $O --runs 30 --seed $s $D/stage1/${tag}_uncal_s$s.txt"); done
  for sh in -0.008 -0.004 0.0 0.004 0.008; do
    jobs+=("KICK_STANCE_SHIFT=0 KICK_AIM_OFFSET_DEG=0 KICK_LATERAL_SHIFT=$sh $O --runs 20 --seed 7 $D/stage1/${tag}_lat$sh.txt")
  done
done
run() {   # env assignments..., onnx, --runs N, --seed S, outfile
  local args=($1); local out=${args[-1]}; unset 'args[-1]'
  local envs=() rest=()
  for a in "${args[@]}"; do if [[ $a == *=* && ${#rest[@]} -eq 0 ]]; then envs+=("$a"); else rest+=("$a"); fi; done
  env "${envs[@]}" MICRODUCK_NECK_CLIP=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 env -u PYTHONPATH \
    uv run python scripts/kick_mission.py $V ${rest[0]} --foot right --precision $P "${rest[@]:1}" > "$out" 2>&1
}
export -f run; export V P
printf '%s\n' "${jobs[@]}" | xargs -P 15 -I{} bash -c 'run "$@"' _ {}
echo STAGE1_DONE
