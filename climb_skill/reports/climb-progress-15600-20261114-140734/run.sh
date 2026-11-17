#!/usr/bin/env bash
set -euo pipefail
cd /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill
source ./env.sh
trap 'printf "%s\n" "$?" > /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/climb-progress-15600-20261114-140734/exit-code.txt' EXIT
python -u /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/climb-progress-15600-20261114-140734/probe.py --checkpoint /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/outputs/2026-11-13_23-27-12_716562_frozen_wbc_stability_v4_4096_20k/model_15600.pt --all-stages --episodes 32 --seed 10001 --report /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/climb-progress-15600-20261114-140734/latest-all-stages.json --headless --device cuda:0 > /mnt/miaojigui/lxy/go2_mobile_manipulator-main/climb_skill/reports/climb-progress-15600-20261114-140734/latest-all-stages.log 2>&1
