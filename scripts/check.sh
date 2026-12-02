#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON_BIN=${ROBOHARNESS_PYTHON:-python3}
export PYTHONPATH="$ROOT/eval:$ROOT/eval/behavior"
"$PYTHON_BIN" -m pytest -q   tests/test_workspace_catalog.py   tests/test_setup_sources.py   tests/test_runtime_storage_proc.py   eval/robodojo_arx/runtime/pi_agent/tests/test_trace_proxy_sse_errors.py   harness/ARX_X5_Agent-dev/tests/upstream/test_shared_action_lifetime.py
