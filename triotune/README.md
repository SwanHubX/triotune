# Triotune Package Overview

- [Documentation index](../docs/source_en/index.md)
- [Repository README](../README.md)

Triotune provides client-side training utilities and recipes built on the
public PyTRIO API. It prepares datasets, constructs algorithm-specific losses,
coordinates asynchronous training, evaluates model updates, and records
checkpoints and metrics. Model execution, tokenization, sampling, and optimizer
state remain managed by the PyTRIO service.

## Main Capabilities

- **SFT** for text, chat, prompt/completion, and pre-tokenized supervised data.
- **DPO** for chosen/rejected preference pairs with optional reference scoring.
- **PPO-family training**, including PPO, GRPO, RLOO, GSPO, SAPO, CISPO, and
  DAPO presets.
- **OPD** for on-policy distillation with student rollouts and teacher scores.
- **AgentRL** for multi-turn tool execution, trajectory collection, reward
  assignment, training, and evaluation.
- Shared dataset validation, configuration, reporting, checkpoint, scheduler,
  and token-usage utilities.

## Package Layout

| Package | Responsibility |
| --- | --- |
| triotune.api | Typed configuration and PyTRIO client-facing contracts |
| triotune.cli | SFT, RL, Agent, eval, inference, and probe command entry points |
| triotune.dataset | Dataset loading, prompt rendering, tokenization, labels, and masks |
| triotune.trainer | SFT, DPO, PPO-family, and OPD training orchestration |
| triotune.agentrl | Multi-turn agent runtimes, rollouts, integrations, and training loops |
| triotune.utils | Batching, metrics, checkpointing, scheduling, and compatibility helpers |

See [trainer/README.md](./trainer/README.md) for the trainer architecture and
[agentrl/README.md](./agentrl/README.md) for the AgentRL package.

## Installation

Triotune requires Python 3.10 or newer and PyTRIO 0.2.x.

```bash
python -m pip install triotune
```

Install the relevant extra when an algorithm performs local PyTorch
computation:

```bash
python -m pip install "triotune[dpo]"
python -m pip install "triotune[ppo]"
```

Running a training job also requires PyTRIO credentials, access to the chosen
base model, and an available training service.

## Quick Start: SFT CLI

An SFT dataset can be a local JSON/JSONL file or a Hugging Face dataset. The
following JSONL uses prompt/completion supervision:

```jsonl
{"prompt":"Question: What is 2 + 2?\nAnswer: ","completion":"4"}
{"prompt":"Question: What is the capital of Japan?\nAnswer: ","completion":"Tokyo"}
```

Inspect the effective configuration without creating a PyTRIO client:

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --dataset train.jsonl \
  --max-steps 10 \
  --print-config
```

Remove --print-config to start training:

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --dataset train.jsonl \
  --lora-rank 8 \
  --batch-size 2 \
  --max-steps 10
```

The CLI also accepts a YAML or JSON configuration:

```bash
triotune sft --config config.yaml
```

The CLI provides six commands.

```text
triotune sft
triotune rl train
triotune agent train
triotune agent probe
triotune eval
triotune infer
```

Evaluation and inference load a read-only PyTRIO sampling policy. Text evaluation
supports exact match and the GSM8K test split. Agent tasks run through a configured
workflow factory. The WebShop benchmark enforces the task_score and environment
revision contract.

## Quick Start: Python API

Trainers accept in-memory iterables, so a small SFT job can be defined directly
in Python:

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer


async def main() -> None:
    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 1, "max_steps": 1},
        reporting={"report_to": None},
    )
    trainer = SFTTrainer(
        args=config,
        train_dataset=[
            {"prompt": "Question: What is 2 + 2?\nAnswer: ", "completion": "4"}
        ],
    )
    state = await trainer.train()
    print(state.checkpoint_path)


asyncio.run(main())
```

## Reporting backends

`report_to` selects one experiment backend. Use `None` in Python or `null` in
YAML to keep terminal progress and local JSONL history without starting a
backend.

| Python / YAML value | SFT CLI value | Behavior |
| --- | --- | --- |
| None / null | --report-to none | Disable the experiment backend. |
| swanlab | --report-to swanlab | Publish metrics and text to SwanLab. |
| tensorboard | --report-to tensorboard | Write TensorBoard event files locally. |

The common options are run_name, log_dir, and logging_steps. SwanLab also
uses project, workspace, and tags. TensorBoard can additionally enable
SFT input-length and supervised-token distributions with
record_histograms: true; these are local data diagnostics, not remote model
parameter or gradient histograms.

For example, start a named TensorBoard run from the SFT CLI:

```bash
uv run --extra tensorboard triotune sft \
  --config config.yaml \
  --report-to tensorboard \
  --run-name sft-10-step \
  --log-dir output/tensorboard \
  --logging-steps 10 \
  --record-histograms true
```

Then inspect all runs below that directory with one TensorBoard process:

```bash
uv run --extra tensorboard tensorboard \
  --logdir output/tensorboard \
  --port 6006
```

Python API callers configure the same fields through the reporting module:

```python
config = SFTConfig(
    reporting={
        "report_to": "tensorboard",
        "run_name": "sft-10-step",
        "log_dir": "output/tensorboard",
        "logging_steps": 10,
        "record_histograms": True,
    }
)
```

For SwanLab, replace the reporting module with, for example:

```python
reporting={
    "report_to": "swanlab",
    "project": "triotune-sft",
    "workspace": None,
    "tags": ["sft"],
    "run_name": "sft-10-step",
    "logging_steps": 10,
}
```

## Checkpoint Save

Train checkpoints contain model weights and optimizer state for resuming
training. Sampler checkpoints contain model weights for inference or a new run.

Run one SFT update from the repository root to save both checkpoint types.

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 --save-steps 1 \
  --eval-before-train false --eval-after-train false \
  --service-session-display-name "Tiny SFT" --training-run-display-name "Demo" \
  --train-checkpoint-display-name "train-{step:08d}" \
  --sampler-weights-display-name "sample-{step:08d}"
```

These optional labels require PyTRIO 0.2.12 or newer. Each resource also
accepts a corresponding `--…-description` flag. The older `--display-name` and
`--description` flags provide defaults for sessions and saved weights only.

With the PyTRIO Python SDK, set session metadata at client creation and
checkpoint metadata when saving after training.

```python
import pytrio

service = pytrio.ServiceClient(
    display_name="sft-session", description="Tiny prompt completion SFT"
)
training_client = service.create_lora_training_client(
    "Qwen/Qwen3.5-4B", rank=8, display_name="SFT demo"
)

# Call after training updates have completed.
train = training_client.save_state(
    "sft-final",
    display_name="SFT training state",
    description="Model and optimizer state for resuming training",
).result()
sampler = training_client.save_weights_for_sampler(
    "sft-final-sampler",
    display_name="SFT sampler weights",
    description="Model weights for inference or initializing a new run",
).result()
print(train.path, sampler.path)
```

## Dataset Contracts

SFT accepts one of these row shapes:

```python
{"text": "Question: 2 + 2? Answer: 4"}
{"messages": [{"role": "user", "content": "2 + 2?"},
              {"role": "assistant", "content": "4"}]}
{"prompt": "Question: 2 + 2? Answer: ", "completion": "4"}
{"input_ids": [101, 102, 103], "labels": [-100, 102, 103]}
```

Prompt/completion rows mask the prompt from the loss by default. Pre-tokenized
IDs must match the tokenizer of the selected model. DPO uses shared prompts
with `chosen` and `rejected` responses, while PPO-family and OPD datasets use
generation prompts plus task-specific reward or teacher inputs.

## Further Reading

- [Repository overview](../README.md)
- [SFT guide](../docs/source_en/algorithms/sft.md)
- [DPO guide](../docs/source_en/algorithms/dpo.md)
- [PPO-family guide](../docs/source_en/algorithms/ppo-family.md)
- [OPD guide](../docs/source_en/algorithms/opd.md)
- [Examples](../examples)
