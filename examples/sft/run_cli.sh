#!/usr/bin/env bash
# Start the GSM8K SFT example through the public TrioTune CLI from any directory.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CONFIG="${SCRIPT_DIR}/gsm8k_sft_args.yaml"
CLI_BIN="${TRIOTUNE_BIN:-${REPO_ROOT}/.venv/bin/triotune}"
TRAIN_DATASET="${SFT_TRAIN_DATASET:-${REPO_ROOT}/data/gsm8k_sft_train.jsonl}"
EVAL_DATASET="${SFT_EVAL_DATASET:-${REPO_ROOT}/data/gsm8k_sft_test.jsonl}"

if [[ ! -x "${CLI_BIN}" ]]; then
  echo "TrioTune CLI not found: ${CLI_BIN}" >&2
  echo "Run 'uv sync --locked' from ${REPO_ROOT} or set TRIOTUNE_BIN." >&2
  exit 1
fi

cd "${REPO_ROOT}"
exec "${CLI_BIN}" sft "${CONFIG}" \
  --dataset "${TRAIN_DATASET}" \
  --eval-dataset "${EVAL_DATASET}" \
  "$@"
