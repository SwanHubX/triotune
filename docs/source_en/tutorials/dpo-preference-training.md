# Train on preference pairs with DPO

[中文](../../source_cn/tutorials/dpo-preference-training.md) · [Training walkthrough](index.md)

Use DPO when you have a preferred response and a rejected response for the same prompt. This example runs one update on a synthetic pair and checks the policy on a separate pair.

## Set up

Run the commands from the repository root. [Installation and model access](../get-started/installation.md)

```bash
uv sync --locked --extra dpo
uv run trio login
```

## Prepare data

Each JSONL row contains a shared prompt and two completed responses. Put only the conversation before the answer in messages, then put the full alternatives in chosen and rejected. Create separate training and validation files.

```bash
mkdir -p data/dpo-demo

cat > data/dpo-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 2 + 3?"}],"chosen":"2 + 3 = 5.","rejected":"2 + 3 = 6."}
JSONL

cat > data/dpo-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 4 + 7?"}],"chosen":"4 + 7 = 11.","rejected":"4 + 7 = 12."}
JSONL
```

## Train with the CLI

Append --print-config to preview the settings locally. Run the command as shown to train and export sampler weights. The DPO extra supplies PyTorch for the local loss calculation.

```bash
uv run triotune rl train --algorithm dpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset data/dpo-demo/train.jsonl \
  --valid-dataset data/dpo-demo/valid.jsonl \
  --beta 0.1 --max-length 256 --batch-size 1 --max-steps 1 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/dpo-demo-cli
```

The batch size counts preference pairs. The beta value scales the policy-versus-reference preference margin in the DPO objective. By default this run scores against the frozen base model. Max length limits each prompt-and-response sequence, so allow enough space for both alternatives to retain response tokens.

## Train with Python

Use the same configuration through Python when you want to supply preferences from your application. The example loads the two files, then passes the rows into the trainer. Save the script as dpo_demo.py in the repository root.

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import DPOConfig, DPOTrainer


async def main():
    config = DPOConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={
            "train_dataset": ["data/dpo-demo/train.jsonl"],
            "valid_dataset": ["data/dpo-demo/valid.jsonl"],
            "max_length": 256,
        },
        objective={"beta": 0.1},
        training={"batch_size": 1, "max_steps": 1},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = DPOTrainer(
        args=config, train_dataset=data.train, eval_dataset=data.validation,
    )
    state = await trainer.train_async()
    print("updates:", state.global_step)
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python dpo_demo.py
```

## Check the result

Check for one optimizer update and a sampler URI in the run artifacts. The validation metrics eval/reward_accuracy and eval/reward_margin describe how the trained policy ranks the supplied pairs relative to the reference. Score generated answers with standalone evaluation to measure task accuracy. [Find metrics and outputs](../guides/logging-and-metrics.md) · [Standalone evaluation](../guides/training-and-evaluation.md)

## Try a registered dataset

The built-in orca_dpo_pairs alias selects a Hugging Face preference dataset and maps its question column to the prompt field used by the trainer. The following command takes up to eight valid training pairs. This variant trains for one step. The two local files above let you practice validation on a separate set.

```bash
uv run triotune rl train --algorithm dpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset 'orca_dpo_pairs#8' --dataset-split train \
  --beta 0.1 --batch-size 1 --max-steps 1 \
  --set evaluation.after_train=false \
  --output-dir output/dpo-orca-demo
```

## Use the full GSM8K recipe

The GSM8K preparation code builds synthetic pairs by changing the final number in a reference answer. It writes data/gsm8k_dpo_train.jsonl and data/gsm8k_dpo_test.jsonl. These pairs exercise the preference pipeline. For an application, use pairs that represent the behavior you want the model to learn. The repository YAML enables SwanLab, which you can configure or turn off with reporting.report_to set to null. [Prepare GSM8K preference pairs](../algorithms/dpo.md#prepare-gsm8k-data) · [Reference model and objective](../algorithms/dpo.md#reference-and-preference-objective)

```bash
uv run python examples/dpo/gsm8k_dpo.py \
  --config examples/dpo/gsm8k_dpo_args.yaml
```
