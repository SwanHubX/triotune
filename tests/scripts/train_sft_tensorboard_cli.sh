#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

config="tests/configs/sft_tensorboard_cli.yaml"
log_dir="${TENSORBOARD_LOG_DIR:-output/tensorboard-sft-cli}"
run_prefix="${TENSORBOARD_RUN_PREFIX:-sft-cli-tensorboard}"

for steps in 10 20 30; do
  uv run --extra tensorboard triotune sft \
    --config "$config" \
    --max-steps "$steps" \
    --report-to tensorboard \
    --run-name "${run_prefix}-${steps}-step" \
    --log-dir "$log_dir" \
    --output-dir "$log_dir/$run_prefix-$steps-run"
done

echo "TensorBoard logs: $log_dir"
echo "Open them with: uv run --extra tensorboard tensorboard --logdir $log_dir"
