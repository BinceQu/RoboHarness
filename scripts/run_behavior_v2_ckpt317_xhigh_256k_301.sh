#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 "$ROOT/eval/behavior_r1pro/run_campaign.py" --arm ckpt317-xhigh-256k-301 "$@"
