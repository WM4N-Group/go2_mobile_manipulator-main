#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source ./env_train.sh
exec python -u scripts/rsl_rl/train.py "$@"
