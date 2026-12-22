#!/usr/bin/env bash
set -euo pipefail

VISION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "${VISION_DIR}/generate_data.py"
exec python "${VISION_DIR}/train.py" \
  --config "${VISION_DIR}/sft.yaml" \
  --data-dir "${VISION_DIR}/generated" \
  "$@"
