#!/usr/bin/env bash
set -euo pipefail

exec uv run python examples/sft/gsm8k_sft.py \
  --config examples/sft/gsm8k_sft_args.yaml
