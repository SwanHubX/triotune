# Quickstart: run one SFT update

[中文](../../source_cn/get-started/quickstart.md) · [Documentation index](../index.md)

Use two prompts and target answers to run one LoRA supervised fine-tuning (SFT) update on Qwen/Qwen3.5-4B, then load the exported weights to generate a response. The CLI and Python examples use the same data. Choose either training method. PyTRIO runs training and inference, so you need Python 3.10 or newer and can run the examples without a local GPU.

## 1. Install Triotune

Install the published package in an existing Python environment.

~~~bash
python -m pip install triotune
~~~

To install from source, install uv first. If you already cloned the repository, start with uv sync --locked. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

~~~bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
~~~

The commands below use the source environment and run from the repository root. If you installed with pip, run the commands in that Python environment without the uv run prefix and save the example files in your working directory.

## 2. Sign in and check model access

After signing in to PyTRIO, check the active account and confirm that Qwen/Qwen3.5-4B supports training and sampling on your service. [Installation and model access](./installation.md#check-the-service-and-model-access)

~~~bash
uv run trio login
uv run trio status
uv run trio model list --name Qwen
~~~

For noninteractive login, get an API key from the dashboard and set PYTRIO_API_KEY in the shell where you run the commands. [PyTRIO dashboard](https://pytrio.com/dashboard) · [Environment variable configuration](https://docs.pytrio.com/guide/advanced/configuration)

## 3. Prepare two training examples

Each line is a JSON object. The prompt is the input the model sees, and the completion is the target answer. Both the CLI and Python examples use this data. [Custom dataset formats](../guides/datasets.md#train-on-your-own-data)

~~~bash
mkdir -p data/triotune-quickstart
cat > data/triotune-quickstart/train.jsonl <<'JSONL'
{"prompt":"Question: What is 2 + 2?\nAnswer: ","completion":"4"}
{"prompt":"Question: What is 3 + 5?\nAnswer: ","completion":"8"}
JSONL
~~~

## 4. Run one SFT update

### Option A: Use the CLI

Save the following configuration as sft-quickstart.yaml in the working directory. With batch_size set to 2 and max_steps set to 1, the trainer uses both rows in one batch and updates once. completion_only_loss computes the loss on the target answer tokens.

~~~yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
data:
  train_dataset: [./data/triotune-quickstart/train.jsonl]
  max_length: 256
  completion_only_loss: true
training:
  batch_size: 2
  max_steps: 1
  seed: 42
optimizer:
  scheduler:
    type: constant
checkpoint:
  save_every: 0
  sampler:
    enabled: true
    save_every: 0
~~~

Preview the settings to confirm the dataset path, batch size, step limit, and sampler export. The preview exits before submitting a training request. [Configuration guide](../interfaces/configuration.md#save-and-preview-a-recipe)

~~~bash
uv run triotune sft --config sft-quickstart.yaml --print-config
~~~

Then run training. The command prints the final trainer state as JSON.

~~~bash
uv run triotune sft --config sft-quickstart.yaml --output-format json
~~~

### Option B: Use Python

Save the code below as train_sft.py. The script reads the JSONL file you created, sets the same training and export options with SFTConfig, and runs the update with SFTTrainer. If your application already holds the rows, pass them directly as train_dataset. [Python API guide](../interfaces/python-api.md#train-from-application-data)

~~~python
import asyncio
import json
from pathlib import Path

from triotune.trainer import SFTConfig, SFTTrainer


async def main():
    path = Path("data/triotune-quickstart/train.jsonl")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]

    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={"max_length": 256, "completion_only_loss": True},
        training={"batch_size": 2, "max_steps": 1, "seed": 42},
        optimizer={"scheduler": {"type": "constant"}},
        checkpoint={"save_every": 0, "sampler": {"enabled": True, "save_every": 0}},
    )
    trainer = SFTTrainer(args=config, train_dataset=rows)
    state = await trainer.train()
    print("global_step:", state.global_step)
    print("checkpoint_path:", state.checkpoint_path)
    print("sampler_checkpoint_path:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
~~~

~~~bash
uv run python train_sft.py
~~~

## 5. Check the training result

The final CLI JSON and the Python output should both show global_step as 1. Check that sampler_checkpoint_path contains a trio:// URI.

| Field | Use |
| --- | --- |
| checkpoint_path | Final Train checkpoint with model weights and optimizer state for resuming training. |
| sampler_checkpoint_path | Sampler weights exported at successful completion for inference or standalone evaluation. |

Setting checkpoint.save_every to 0 disables periodic Train saves. Successful completion still saves the final Train checkpoint. With checkpoint.sampler enabled, its save_every value of 0 exports weights once at successful completion. The default run directory is under output/sft/, where you can inspect config.json, run.json, and result.json. [Save and resume training](../guides/checkpoint-resume.md) · [Run artifacts and metrics](../guides/logging-and-metrics.md)

With PyTRIO 0.2.12 or newer, add `--training-run-display-name "GSM8K SFT"` and `--sampler-weights-display-name "demo-{step:08d}"` to the training command. These label the parent run and its exported weights. [Naming and export examples](../guides/checkpoint-resume.md)

## Generate with the exported checkpoint

Replace the placeholder below with the full sampler_checkpoint_path and use the same base model ID as in training.

~~~bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint 'trio://YOUR_SAMPLER_URI' \
  --prompt 'Question: What is 7 + 5? Answer with just the number.' \
  --max-tokens 64
~~~

The command writes one JSONL record to standard output. The generated text is in generations[0].text.

## Next steps

- Replace the example data with your own training and validation rows. To measure loss at the end of training, add data.valid_dataset and evaluation.after_train: true in YAML, or pass eval_dataset to the Python trainer and enable after_train. [Prepare your own data](../guides/datasets.md#train-on-your-own-data)
- Score the base model and trained sampler on the same independent test examples. One update checks the workflow. Use held-out data to measure model quality. [Evaluate generated answers](../guides/training-and-evaluation.md#text-evaluation)
