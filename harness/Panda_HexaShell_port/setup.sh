#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
: "${HEXA_PYTHON:=python3.12}"
"$HEXA_PYTHON" -m venv --copies .venv
index_args=(--index-url "${HEXA_PACKAGE_INDEX:-https://mirrors.aliyun.com/pypi/simple/}")
if [[ -n "${HEXA_WHEELHOUSE:-}" ]]; then
    test -d "$HEXA_WHEELHOUSE"
    index_args=(--no-index --find-links "$HEXA_WHEELHOUSE")
fi
if command -v uv >/dev/null 2>&1; then
    uv pip install --link-mode copy --python .venv/bin/python \
        "${index_args[@]}" -r requirements.lock
else
    .venv/bin/python -m pip install \
        "${index_args[@]}" -r requirements.lock
fi
.venv/bin/python -c 'import mujoco, numpy, scipy, PIL, cv2, httpx, numba; print("HexaShell workspace environment ready")'
