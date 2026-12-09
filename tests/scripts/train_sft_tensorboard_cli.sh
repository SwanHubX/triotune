#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

config="tests/configs/sft_tensorboard_cli.yaml"

for steps in 10 20 30; do
  uv run --extra tensorboard triotune sft \
    --config "$config" \
    --max-steps "$steps" \
    --output-root "output/tensorboard-sft-cli/runs/${steps}-step"
done
