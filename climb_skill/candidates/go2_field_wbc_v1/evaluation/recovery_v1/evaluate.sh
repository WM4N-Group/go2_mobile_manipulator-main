#!/usr/bin/env bash
set -euo pipefail
CLIMB_RECOVERY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$CLIMB_RECOVERY_ROOT"
source ./env.sh
exec python -u evaluation/recovery_v1/evaluate.py "$@"
