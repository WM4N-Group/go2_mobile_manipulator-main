#!/usr/bin/env bash
set -uo pipefail
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2
bash train.sh --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt --num-envs 4096 --iterations 20000 --headless --device cuda:0 --seed 42 --run-name noamp_wbc_flat_v2_4096_20k 2>&1 | tee /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2/reports/long-training-console.log
train_exit=${PIPESTATUS[0]}
printf "%s\n" "$train_exit" > /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/candidates/extreme_zyh_wbc_v2/reports/long-training-exit-code.txt
exit "$train_exit"
