# Train GRPO on GSM8K

[中文](../../source_cn/tutorials/grpo-gsm8k.md) · [Training walkthrough](index.md)

Start with two arithmetic prompts and the reward function used by the repository's GSM8K recipe. One prompt goes into training and the other is held out for a validation pass. This short run exercises sampling, reward calculation, a policy update, and export.

## Set up

Run the commands from the repository root. [Installation and model access](../get-started/installation.md)

```bash
uv sync --locked --extra ppo
uv run trio login
```

## Prepare data

Each JSONL row has messages for the policy and a string answer for the reward function. The policy receives the messages, while the scorer compares the last boxed number with the held-out answer. Create the files and a small reward factory from the repository root.

```bash
mkdir -p data/grpo-demo

cat > data/grpo-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 6 * 7? Write the final number inside \\boxed{}."}],"answer":"42"}
JSONL

cat > data/grpo-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 9 * 8? Write the final number inside \\boxed{}."}],"answer":"72"}
JSONL

cat > grpo_demo_reward.py <<'PY'
from examples.grpo.gsm8k_grpo import gsm8k_reward


def make_reward():
    return gsm8k_reward
PY
```

## Train with the CLI

The CLI takes an importable factory that returns the reward function. The PYTHONPATH setting makes the module in the checkout importable. Append --print-config for a local preview of the settings and factory reference. Run the command as shown when ready to train.

```bash
PYTHONPATH=. uv run triotune rl train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset data/grpo-demo/train.jsonl \
  --valid-dataset data/grpo-demo/valid.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 --num-generations 4 --max-tokens 128 --max-steps 1 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/grpo-demo-cli
```

A batch of one prompt and four generations produces four responses for one GRPO rollout update. The max-tokens option caps the number of new tokens per response. The step limit counts rollout updates, and the actor can take additional optimizer steps per update according to its epoch and minibatch settings.

## Train with Python

Run this version when you want to replace the reward function or integrate the trainer into an application. It loads the same files and passes the callable directly to the trainer. Save the script as grpo_demo.py in the repository root.

```python
import asyncio

from grpo_demo_reward import make_reward
from triotune.dataset import load_dataset_bundle
from triotune.trainer import PPOConfig, PPOTrainer


async def main():
    config = PPOConfig.for_algorithm(
        "grpo",
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={
            "train_dataset": ["data/grpo-demo/train.jsonl"],
            "valid_dataset": ["data/grpo-demo/valid.jsonl"],
        },
        training={"batch_size": 1, "max_steps": 1},
        rollout={"num_generations": 4, "max_tokens": 128},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = PPOTrainer(
        args=config,
        train_dataset=data.train,
        eval_dataset=data.validation,
        reward_fn=make_reward(),
    )
    state = await trainer.train()
    print("rollout updates:", state.global_step)
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python grpo_demo.py
```

## Check the result

Check that the run reaches global step 1 and that the artifact index contains a sampler checkpoint. In the metric history, eval/reward_mean is the fraction of validation responses that earned a point for this reward. If rewards are all zero, inspect whether responses contain a boxed number. If all four training responses have the same score, that group has no relative preference signal. [Find metrics and outputs](../guides/logging-and-metrics.md) · [Standalone evaluation](../guides/training-and-evaluation.md)

## Use the full GSM8K recipe

To train on GSM8K, prepare the official train and test splits using the data preparation section. The repository recipe uses four prompts and eight generations per prompt, so a full rollout update scores 32 responses. The recipe enables SwanLab reporting. Configure your account or set reporting.report_to to null in the YAML before running. [Prepare GSM8K data](../algorithms/grpo.md#prepare-gsm8k-data) · [GRPO reward interface](../algorithms/grpo.md#reward-interface)

```bash
uv run python examples/grpo/gsm8k_grpo.py \
  --config examples/grpo/gsm8k_grpo_args.yaml
```
