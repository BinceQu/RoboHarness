#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/eval/behavior_r1pro/run_campaign.py" --arm statefix-230k-summary "$@"
