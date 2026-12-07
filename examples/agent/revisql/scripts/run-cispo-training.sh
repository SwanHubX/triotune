#!/usr/bin/env bash
# Start the ReViSQL CISPO run with PyTRIO Qwen/Qwen3.8-27B from any directory.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
CONFIG="${REPO_ROOT}/examples/agent/revisql/config/config.yaml"

cd "${REPO_ROOT}"
exec "${PYTHON:-${REPO_ROOT}/.venv/bin/python}" \
  "${REPO_ROOT}/examples/agent/revisql/train.py" \
  "$@" \
  --config "${CONFIG}" \
  --algorithm cispo
