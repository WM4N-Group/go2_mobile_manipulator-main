#!/usr/bin/env bash
set -euo pipefail
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
bash train.sh --init-from /mnt/miaojigui/lxy/go2_mobile_manipulator-main/third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt --num-envs 1024 --iterations 10000 --seed 42 --headless --device cuda:0 --run-name v5_stairs
