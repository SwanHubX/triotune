# Distill a teacher with prompt OPD

[中文](../../source_cn/tutorials/opd-distillation.md) · [Training walkthrough](index.md)

In prompt OPD, the student generates a response and the fixed teacher scores the exact tokens sampled by the student. This example runs one student update and one validation pass. Confirm your PyTRIO account can access both models and that their token-to-ID vocabularies match.

## Set up

Run the commands from the repository root. [Installation and model access](../get-started/installation.md)

```bash
uv sync --locked --extra ppo
uv run trio login
```

## Prepare data

Each JSONL row supplies the student's prompt. The teacher produces token-level scores during training, so this workflow uses prompt-only rows. Create one example for training and one for validation.

```bash
mkdir -p data/opd-demo

cat > data/opd-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Explain in one sentence why 6 * 7 is 42."}]}
JSONL

cat > data/opd-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Explain in one sentence why 8 * 9 is 72."}]}
JSONL
```

## Train with the CLI

Set the student through the base-model option and the fixed teacher through teacher-model. You can append --print-config to check these settings locally. Run without the preview flag to initialize the clients and train.

```bash
uv run triotune rl train --algorithm opd \
  --base-model Qwen/Qwen3.5-4B --teacher-model Qwen/Qwen3.8-27B \
  --lora-rank 8 --train-dataset data/opd-demo/train.jsonl \
  --valid-dataset data/opd-demo/valid.jsonl \
  --batch-size 1 --num-generations 2 --max-steps 1 \
  --max-length 256 --max-completion-length 64 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/opd-demo-cli
```

This run samples two responses for one prompt. Max length bounds the combined prompt and response, and max completion length caps the new tokens. The smaller remaining budget applies. If the tokenizer reports a vocabulary mismatch, use a compatible teacher–student pair.

## Train with Python

Use OPDConfig and OPDTrainer to reproduce the same training setup in an application. This version loads the same two files and returns the trainer's state. Save the script as opd_demo.py in the repository root.

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import OPDConfig, OPDTrainer


async def main():
    config = OPDConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        teacher={"name": "Qwen/Qwen3.8-27B"},
        data={
            "train_dataset": ["data/opd-demo/train.jsonl"],
            "valid_dataset": ["data/opd-demo/valid.jsonl"],
        },
        training={"batch_size": 1, "max_steps": 1},
        rollout={
            "num_generations": 2,
            "max_length": 256,
            "max_completion_length": 64,
        },
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = OPDTrainer(
        args=config, train_dataset=data.train, eval_dataset=data.validation,
    )
    state = await trainer.train_async()
    print("updates:", state.global_step)
    print("student sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python opd_demo.py
```

## Check the result

Check the result for one update and the student's sampler URI. The validation metric eval/reverse_kl_sampled estimates the student–teacher gap on responses the student sampled. To measure task accuracy, run a [standalone evaluation](../guides/training-and-evaluation.md) with the student's original base model ID and exported URI.

## Run the full GSM8K OPD script

The full GSM8K OPD script shares the local prompt files with GRPO. Follow the [GSM8K data preparation steps](../algorithms/grpo.md#prepare-gsm8k-data) to create them. Reference answers may also support a separate answer-accuracy evaluation. The YAML enables SwanLab reporting, so configure your account or set reporting.report_to to null. See the [teacher configuration](../algorithms/opd.md#teacher-and-distillation) before changing the teacher settings.

```bash
uv run python examples/opd/gsm8k_opd.py \
  --config examples/opd/gsm8k_opd_args.yaml
```
