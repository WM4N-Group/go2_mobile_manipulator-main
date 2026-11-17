#!/usr/bin/env bash
# Source this environment; no packages are installed by this script.
CLIMB_PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIMB_WBC_ROOT="${CLIMB_WBC_ROOT:-$CLIMB_PROJECT_ROOT/../third_party/locomotion_policy}"
source "$CLIMB_WBC_ROOT/env_train.sh"
export CLIMB_PROJECT_ROOT
export PYTHONPATH="$CLIMB_PROJECT_ROOT:$CLIMB_PROJECT_ROOT/wbc_reference:$CLIMB_PROJECT_ROOT/wbc_reference/source/locomanipulation_teleop_isaaclab${PYTHONPATH:+:$PYTHONPATH}"
