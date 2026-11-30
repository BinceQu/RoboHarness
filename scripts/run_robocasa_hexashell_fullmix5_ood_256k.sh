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
  scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh run [options]
    Run one or more frozen Target OOD 256K cases (supports --tasks, --case-ids,
    --gpus, --workers, --profile, --dry-run).

  scripts/run_robocasa_hexashell_fullmix5_ood_256k.sh episode [options]
    Invoke hexashell_evaluator.episode directly for a single episode.
EOF
    exit 0
    ;;
  *)
    exec python3 "$BASE/run_ood_campaign.py" "$@"
    ;;
esac
