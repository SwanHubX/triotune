#!/usr/bin/env bash
set -euo pipefail

# Run a minimal, real ms-swift LoRA SFT job for terminal-output comparison.
# The tiny TrioTune sample is intentionally reused as both train and validation
# data: this script demonstrates logging behavior, not model quality.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

if [[ "${1:-}" == "--help" ]]; then
    cat <<'EOF'
Usage: bash tests/scripts/train_ms_swift_sft.sh [additional swift arguments]

Runs five ms-swift SFT global steps with logging at every step and evaluation
after every two steps. The first run downloads the selected model.

Environment overrides:
  MS_SWIFT_MODEL       ModelScope/Hugging Face ID or local model path
                       (default: Qwen/Qwen2.5-0.5B-Instruct)
  MS_SWIFT_DEVICE      CUDA device index (default: 0)
  MS_SWIFT_STEPS       Number of optimizer/global steps (default: 5)
  MS_SWIFT_OUTPUT_DIR  Training output directory
                       (default: output/ms-swift-sft-preview)

Install ms-swift into the current uv environment if needed:
  uv pip install --upgrade ms-swift --torch-backend=auto

Example:
  MS_SWIFT_STEPS=10 bash tests/scripts/train_ms_swift_sft.sh
EOF
    exit 0
fi

if ! uv run python -c 'import swift' >/dev/null 2>&1; then
    echo "error: ms-swift is not installed in the current uv environment." >&2
    echo "install: uv pip install --upgrade ms-swift --torch-backend=auto" >&2
    exit 1
fi

if ! uv run python - <<'PY'
import torch
raise SystemExit(0 if torch.cuda.is_available() else 1)
PY
then
    echo "error: this preview requires a CUDA device for practical SFT runtime." >&2
    exit 1
fi

model="${MS_SWIFT_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
device="${MS_SWIFT_DEVICE:-0}"
steps="${MS_SWIFT_STEPS:-5}"
output_dir="${MS_SWIFT_OUTPUT_DIR:-output/ms-swift-sft-preview}"
dataset="$repo_root/examples/sft/samples/tiny_prompt_completion.jsonl"

echo "[ms-swift preview] model=$model steps=$steps device=$device" >&2
echo "[ms-swift preview] output_dir=$output_dir" >&2

CUDA_VISIBLE_DEVICES="$device" \
uv run swift sft \
    --model "$model" \
    --dataset "$dataset" \
    --val_dataset "$dataset" \
    --columns '{"prompt":"query","completion":"response"}' \
    --tuner_type lora \
    --lora_rank 4 \
    --lora_alpha 8 \
    --target_modules all-linear \
    --torch_dtype float16 \
    --attn_impl sdpa \
    --max_length 128 \
    --max_steps "$steps" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --gradient_checkpointing false \
    --learning_rate 1e-4 \
    --lr_scheduler_type constant \
    --warmup_ratio 0 \
    --logging_steps 1 \
    --logging_first_step true \
    --eval_strategy steps \
    --eval_steps 2 \
    --save_strategy no \
    --report_to none \
    --dataset_shuffle false \
    --dataset_num_proc 1 \
    --dataloader_num_workers 0 \
    --output_dir "$output_dir" \
    "$@"
