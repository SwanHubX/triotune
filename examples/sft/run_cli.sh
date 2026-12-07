#!/usr/bin/env bash
set -euo pipefail

triotune sft --config examples/sft/gsm8k_sft_args.yaml "$@"
