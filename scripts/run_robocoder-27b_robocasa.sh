#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
BASE="$ROOT/eval/robocasa_hexashell"
mode=${1:-}

case "$mode" in
  run)
    shift
    exec python3 "$BASE/run_ood_campaign.py" "$@"
    ;;
  episode)
    shift
    export PYTHONPATH="$BASE${PYTHONPATH:+:$PYTHONPATH}"
    exec python3 -m hexashell_evaluator.episode "$@"
    ;;
  -h|--help|"")
    cat <<'EOF'
Usage:
  scripts/run_robocoder-27b_robocasa.sh [run] [options]
  scripts/run_robocoder-27b_robocasa.sh episode [options]
EOF
    exit 0
    ;;
  *)
    exec python3 "$BASE/run_ood_campaign.py" "$@"
    ;;
esac
