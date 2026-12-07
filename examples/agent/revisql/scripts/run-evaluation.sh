#!/usr/bin/env bash
# Evaluate a PyTRIO checkpoint on data/revisql/evaluation/val_test.parquet.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
CONFIG="${REPO_ROOT}/examples/agent/revisql/config/config.yaml"
MANIFEST="${REPO_ROOT}/output/revisql-agent/best_checkpoint.json"
PYTHON_BIN="${PYTHON:-${REPO_ROOT}/.venv/bin/python}"

checkpoint="${REVISQL_CHECKPOINT:-}"
if [[ $# -gt 0 && "${1}" != -* ]]; then
  checkpoint="${1}"
  shift
fi

if [[ -z "${checkpoint}" && -f "${MANIFEST}" ]]; then
  checkpoint="$(
    "${PYTHON_BIN}" -c \
      'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["checkpoint"])' \
      "${MANIFEST}"
  )"
fi

if [[ -z "${checkpoint}" ]]; then
  cat >&2 <<EOF
Usage: ${0##*/} CHECKPOINT [evaluation options]

Pass a PyTRIO checkpoint URI as the first argument, set REVISQL_CHECKPOINT,
or run CISPO training first to create:
  ${MANIFEST}
EOF
  exit 2
fi

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" -m examples.agent.revisql.eval \
  --checkpoint "${checkpoint}" \
  --mode greedy \
  --output "${REPO_ROOT}/output/revisql-agent/evaluation-greedy.json" \
  "$@" \
  --config "${CONFIG}"
