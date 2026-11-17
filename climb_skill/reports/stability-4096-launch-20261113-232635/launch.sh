#!/usr/bin/env bash
set -uo pipefail
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
env WBC_CHECKPOINT=/mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt CLIMB_NUM_ENVS=4096 CLIMB_ITERATIONS=20000 CLIMB_TRAIN_DEVICE=cuda:0 CLIMB_STABILITY_ROOT=/mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill bash /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/stability-v4-20261113-205649/train-command.sh --seed 42 --run-name frozen_wbc_stability_v4_4096_20k --output /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/outputs 2>&1 | tee /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/stability-4096-launch-20261113-232635/train.log
climb_exit_code=${PIPESTATUS[0]}
printf '%s\n' "$climb_exit_code" > /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/stability-4096-launch-20261113-232635/exit-code.txt
exit "$climb_exit_code"
