#!/usr/bin/env bash
set -euo pipefail
CLIMB_TASK_ROOT="${CLIMB_STABILITY_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$CLIMB_TASK_ROOT"
WBC_CHECKPOINT="${WBC_CHECKPOINT:-$CLIMB_TASK_ROOT/../third_party/locomotion_policy/logs/rsl_rl/go2_piper_standard_rough/2026-11-12_23-13-46_height_v5_from_v4_4700/model_14999.pt}"
exec bash train.sh --init-from "$WBC_CHECKPOINT" \
  --num-envs "${CLIMB_NUM_ENVS:-1024}" --iterations "${CLIMB_ITERATIONS:-10000}" \
  --run-name frozen_wbc_stability_v4 --headless --device "${CLIMB_TRAIN_DEVICE:-cuda:0}" "$@"
