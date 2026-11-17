#!/usr/bin/env bash
# Source this file; the training venv shares Isaac Sim/Lab with the host installation.
_go2_train_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source /mnt/miaojigui/isaac-env.sh
source "$_go2_train_root/runtime/train-env/bin/activate"
export ISAACLAB_PATH="$VIRTUAL_ENV/lib/python3.11/site-packages/isaaclab"
for _go2_lab_module in isaaclab isaaclab_assets isaaclab_tasks isaaclab_rl isaaclab_mimic isaaclab_contrib; do
    export PYTHONPATH="$ISAACLAB_PATH/source/$_go2_lab_module${PYTHONPATH:+:$PYTHONPATH}"
done
export PYTHONPATH="$_go2_train_root/third_party/locomotion_policy${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_KIT_ALLOW_ROOT=1
export OMP_NUM_THREADS=4
unset _go2_train_root _go2_lab_module
