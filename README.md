<h1 align="center">Triotune</h1>

<p align="center"><strong>Fine-tune text models and train tool-using agents with PyTRIO.</strong></p>

<p align="center">
  <a href="#-quick-start"><strong>Quick start</strong></a> ·
  <a href="#-training"><strong>Training examples</strong></a> ·
  <a href="#-documentation">Documentation</a> ·
  <a href="./README_CN.md">中文</a>
</p>

<p align="center">
  <a href="https://github.com/SwanHubX/triotune/releases"><img alt="Latest GitHub release" src="https://badgen.net/github/release/SwanHubX/triotune"></a>
  <a href="https://pypi.org/project/triotune/"><img alt="Triotune on PyPI" src="https://badge.fury.io/py/triotune.svg"></a>
  <a href="./pyproject.toml"><img alt="Python 3.10 and newer" src="https://badgen.net/badge/python/3.10%2B/blue"></a>
  <a href="https://github.com/SwanHubX/triotune/stargazers"><img alt="GitHub stars" src="https://badgen.net/github/stars/SwanHubX/triotune"></a>
</p>

## 📑 Contents

- [Overview](#-overview)
- [News](#-news)
- [Installation](#-installation)
  - [Install from PyPI](#install-from-pypi)
  - [Install from source](#install-from-source)
  - [Running environment](#running-environment)
  - [Supported models](#supported-models)
- [Quick start](#-quick-start)
  - [Command line](#command-line-interface)
  - [Python](#using-python)
- [Training examples](#-training)
  - [Supervised fine-tuning](#supervised-fine-tuning)
  - [Reinforcement learning](#reinforcement-learning)
  - [Agentic reinforcement learning](#agentic-reinforcement-learning)
  - [Supported algorithms](#supported-algorithms)
- [Components and data flow](#-components-and-data-flow)
- [Inference](#-inference)
- [Evaluation](#-evaluation)
- [Documentation and tutorials](#-documentation)

## 👋 Overview

Triotune provides Python trainers and CLI recipes for supervised fine-tuning,
reinforcement learning, preference optimization, and on-policy distillation.
Bring your own examples, reward function, or agent tools. Triotune prepares
the data and orchestrates training. PyTRIO runs model sampling and optimization
and stores the checkpoints. You can run the examples without a local GPU.

## 📰 News

- **0.1.5 · 2026-12-11** added CLI commands for RL and AgentRL training, inference, and evaluation, plus asynchronous rollout scheduling for PPO and AgentRL, TensorBoard reporting, and support for starting training from sampler weights. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.5)
- **0.1.4 · 2026-12-07** added the SFT CLI and Python 3.10 support, as well as ReViSQL, WebShop OPD, sampler checkpoints, and GiGPO examples.
- **0.1.3 · 2026-10-27** introduced multi-turn AgentRL, tool execution, trajectory alignment, and OpenAI integration.

[Release history](https://github.com/SwanHubX/triotune/releases)

## 📦 Installation

### Install from PyPI

The PyPI package includes CLI commands for SFT, RL and AgentRL training,
inference, and evaluation. You need Python 3.10+ and a PyTRIO account with
access to the model you plan to train.

```bash
python -m pip install triotune
trio login
```

### Install from source

Use a source checkout to run the bundled recipes and examples with uv.
[Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

### Running environment

| Component | Supported range | Recommended or locked | Notes |
| --- | --- | --- | --- |
| Python | ≥ 3.10 | 3.12 | CI covers Python 3.10 through 3.14. |
| PyTRIO | ≥ 0.2.9 | 0.2.12 | CI explicitly tests 0.2.9, 0.2.10, 0.2.11, 0.2.12, and newer releases. |
| datasets | 5.0.1 | 5.0.1 | Loads Hugging Face datasets. |
| modelscope-hub | ≥ 0.4.2, < 0.5 | 0.4.5 | Loads ModelScope datasets. |
| NumPy | 2.2.6 on Python 3.10<br>2.4.2 on Python 3.11<br>2.5.3 on Python 3.12+ | Selected by Python version | Installed automatically. |
| PyYAML | 6.0.3 | 6.0.3 | Reads YAML recipes. |
| PyTorch | ≥ 2.3, optional | 2.14.1 in the lockfile | The PPO and DPO extras provide local loss computation. |
| CUDA | Optional locally | — | PyTRIO runs model execution and optimization. |

TensorBoard, OpenAI integrations, and the ReViSQL environment have their own
extras. [Installation and optional dependencies](./docs/source_en/get-started/installation.md)

### Supported models

The recipes below use these model IDs. Your connected PyTRIO service and account
determine which models you can use.

| Model ID | Use in this repository |
| --- | --- |
| Qwen/Qwen3.5-4B | Base model for SFT, PPO/GRPO, DPO, and AgentRL. Also used as the OPD student. |
| Qwen/Qwen3.8-27B | Fixed teacher in the [GSM8K OPD recipe](./examples/opd/gsm8k_opd_args.yaml). |

## 🚀 Quick start

Run a single supervised fine-tuning update on Qwen/Qwen3.5-4B with LoRA. Both
examples submit the update to PyTRIO. Use the command for your installation.

### Command Line Interface

With PyPI, download the [sample dataset](./examples/sft/samples/tiny_prompt_completion.jsonl),
save it as `triotune-demo.jsonl` in your working directory, and run SFT.

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --dataset triotune-demo.jsonl \
  --lora-rank 8 \
  --batch-size 2 \
  --max-steps 1 \
  --output-format json
```

With a source checkout, run the bundled SFT recipe from the repository root.
It also exports sampler weights for the inference example below.

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --output-format json
```

Look for `global_step` equal to 1 in the result. The source recipe writes run
artifacts under `output/sft/` and returns the sampler URI in
`sampler_checkpoint_path`. Use that URI to generate with the trained weights.
[Inference](#-inference) · [SFT tutorial](./docs/source_en/get-started/quickstart.md)

### Using Python

Use the trainer directly when your training data comes from application code.
Save this example as `train_sft.py` and run it with Python in your Triotune
environment.

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer

config = SFTConfig(
    model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
    training={"batch_size": 2, "max_steps": 1},
    reporting={"report_to": None},
)
trainer = SFTTrainer(
    args=config,
    train_dataset=[
        {"prompt": "What is 2 + 2?", "completion": "4"},
        {"prompt": "What is 3 + 5?", "completion": "8"},
    ],
)
state = asyncio.run(trainer.train())
print(state.global_step)
```

The Python API also supports custom rewards and tool workflows.
[Python API guide](./docs/source_en/interfaces/python-api.md)

## 🔧 Training

Run the commands in this section from a source checkout.

### Supervised fine-tuning

Fine-tune Qwen3.5-4B with LoRA on the bundled prompt/completion dataset. After
signing in to PyTRIO, run this from the repository root.
[Sample dataset](./examples/sft/samples/tiny_prompt_completion.jsonl)

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --lora-rank 8 \
  --batch-size 3 \
  --max-steps 1 \
  --completion-only-loss true \
  --report-to none \
  --output-format json
```

All three rows go into one update, and the loss is computed on the target responses.
On success, the JSON result reports `global_step` as 1. To use your own data,
pass a JSONL file, a Hugging Face dataset ID, or a ModelScope ID prefixed with
`ms::` to `--train-dataset`. [Dataset guide](./docs/source_en/guides/datasets.md) · [GSM8K SFT recipe](./examples/sft/README.md)

### Reinforcement learning

Prepare the training data and reward factory using the GRPO tutorial. The
command runs one update with four responses to a single question, using the
tutorial's boxed-answer scorer. [Prepare GRPO data and reward factory](./docs/source_en/tutorials/grpo-gsm8k.md#prepare-data)

```bash
PYTHONPATH=. uv run triotune rl train \
  --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/grpo-demo/train.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 \
  --num-generations 4 \
  --max-tokens 128 \
  --max-steps 1 \
  --report-to none
```

The full GSM8K recipe includes data preparation and numeric answer scoring.
[GSM8K GRPO tutorial](./docs/source_en/tutorials/grpo-gsm8k.md)

### Agentic reinforcement learning

Train the Calculator agent with two sampled episodes per task. Its bundled
workflow runs calculator calls, feeds tool results back to the model, and
scores completed episodes.

```bash
uv sync --locked --extra ppo
PYTHONPATH=. uv run --extra ppo triotune agent train \
  --config examples/agent/calculator/async_cli.yaml \
  --report-to none \
  --set checkpoint.sampler.enabled=true
```

The recipe enables asynchronous rollout prefetch. Add `--no-async-rollouts`
to collect each batch before updating the policy. [Calculator tutorial](./docs/source_en/services/agentrl/index.md#minimal-runnable-recipe)

- **WebShop** covers shopping agents, GRPO teacher training, and Agent OPD. [WebShop recipe](./examples/agent/webshop-tcod/README.md)
- **GiGPO** uses group-isolated advantages in the WebShop environment. [GiGPO recipe](./examples/gigpo/README.md)
- **ReViSQL** trains and evaluates text-to-SQL agents with execution rewards. [ReViSQL recipe](./examples/agent/revisql/README.md)

### Supported algorithms

The text RL command is `triotune rl train`. Use the selectors below with its
`--algorithm` option. AgentRL uses `triotune agent train` with a tool workflow.

| Method | Command or algorithm selector | Guide or recipe |
| --- | --- | --- |
| Supervised fine-tuning (SFT) | triotune sft | [SFT](./docs/source_en/algorithms/sft.md) |
| PPO with a critic | ppo | [GSM8K PPO](./examples/ppo/README.md) |
| Group-relative policy optimization | grpo, drgrpo, liteppo | [GRPO and variants](./docs/source_en/algorithms/grpo.md) |
| Leave-one-out and REINFORCE estimators | rloo, reinforce, reinforce_baseline | [PPO-family presets](./docs/source_en/algorithms/ppo-family.md) |
| Alternative policy objectives | gspo, sapo, cispo, dapo | [PPO-family presets](./docs/source_en/algorithms/ppo-family.md) |
| Direct preference optimization (DPO) | dpo | [Preference training](./docs/source_en/tutorials/dpo-preference-training.md) |
| On-policy distillation (OPD) | opd | [Prompt distillation](./docs/source_en/tutorials/opd-distillation.md) |
| AgentRL | PPO-family selectors or synchronous Agent OPD | [AgentRL CLI](./docs/source_en/interfaces/cli.md#agent-train-agentrl-training) |
| GiGPO | WebShop recipe | [GiGPO training](./examples/gigpo/README.md) |

## 🧩 Components and data flow

![Triotune and PyTRIO data flow, with timelines for synchronous and asynchronous rollout scheduling](./assets/training-flow.svg)

- **Training and sampling.** Triotune passes policy snapshots to a PyTRIO sampler and sends prepared batches to a PyTRIO training client. Agent workflows can call tools and score whole episodes before building training trajectories.
- **Synchronous rollouts.** Collect and score a batch, update the policy, then collect the next batch using the updated weights.
- **Asynchronous rollouts.** PPO-family training can prefetch the next batch from a fixed policy snapshot while the current batch updates. Prefetch is bounded by capacity and policy age, and optimizer updates stay serialized.

[Architecture](./docs/source_en/concepts/architecture.md) ·
[PPO rollout scheduling](./docs/source_en/algorithms/ppo-family.md#optional-asynchronous-rollouts) ·
[Agent rollout scheduling](./docs/source_en/services/agentrl/rewards-and-trajectories.md#asynchronous-rollout-scheduling)

## 💬 Inference

Run the source checkout CLI to generate a response from the base model.

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

To sample from trained weights, use the matching base model and the sampler
URI returned by training.

```bash
SAMPLER_CHECKPOINT="trio://replace-with-your-sampler-uri"

uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint "$SAMPLER_CHECKPOINT" \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

Single-prompt inference prints JSONL, with the generated text in
`generations[0].text`. For batch inference, use a JSONL file with a prompt
or messages per row. The example below reuses the bundled text inputs.

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --output-dir output/infer/demo
```

For unscored agent episodes, use the agent task type and supply a workflow
and task dataset. The CLI records tool interactions and generated responses.
[Inference CLI and agent example](./docs/source_en/interfaces/cli.md#infer-text-generation-and-unscored-agent-runs)

## 📊 Evaluation

| What to evaluate | How to score |
| --- | --- |
| Math reasoning on GSM8K | Use the built-in GSM8K benchmark on its official test split. |
| Your own text dataset | Supply a prompt and reference per row. Select exact match or a custom evaluator. |
| Tool-using agents | Supply task rows and a workflow with a scorer. Metrics include task success and pass@k. |
| WebShop agents | Use the WebShop benchmark with the prepared official evaluation split. [WebShop evaluation](./examples/agent/webshop-tcod/eval/README.md) |

Try GSM8K on ten examples.

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k \
  --max-examples 10 \
  --output-dir output/eval/gsm8k-10
```

Try exact match on the bundled prompt/completion dataset. Each row's
`completion` is the reference answer. [Sample dataset](./examples/sft/samples/tiny_prompt_completion.jsonl)

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --evaluator exact_match \
  --reference-key completion \
  --output-dir output/eval/exact-match
```

Open `metrics.json` for aggregate scores and `predictions.jsonl` for individual
results. Add the same checkpoint option used for inference to evaluate trained
weights. Choose a fresh output directory for each run.

To try agent evaluation, run the Calculator workflow on two demo tasks. Use
held-out task rows when measuring a trained agent.

```bash
PYTHONPATH=. uv run triotune eval \
  --task-type agent \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/agent/calculator/async_tasks.jsonl \
  --dataset-split test \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --max-examples 2 \
  --episodes-per-task 2 \
  --set 'agent.evaluation.pass_ks=[1,2]' \
  --output-dir output/eval/calculator
```

The same task dataset and workflow can be passed to `triotune infer` to
record episodes without scoring. Omit the evaluation-specific settings.
[Evaluation guide](./docs/source_en/guides/training-and-evaluation.md)

## 📚 Documentation

| Topic | Guide or tutorial |
| --- | --- |
| Environment and setup | [Installation and compatibility](./docs/source_en/get-started/installation.md) |
| First text training run | [SFT tutorial](./docs/source_en/get-started/quickstart.md) · [GRPO on GSM8K](./docs/source_en/tutorials/grpo-gsm8k.md) |
| Preference learning and distillation | [DPO tutorial](./docs/source_en/tutorials/dpo-preference-training.md) · [OPD tutorial](./docs/source_en/tutorials/opd-distillation.md) |
| Tool-using agents | [Calculator tutorial](./docs/source_en/services/agentrl/index.md#minimal-runnable-recipe) · [Rewards and trajectories](./docs/source_en/services/agentrl/rewards-and-trajectories.md) · [OpenAI integration](./docs/source_en/services/agentrl/openai-integration.md) |
| Commands, configurations, and custom data | [CLI](./docs/source_en/interfaces/cli.md) · [Configuration](./docs/source_en/interfaces/configuration.md) · [Dataset formats](./docs/source_en/guides/datasets.md#supported-dataset-formats) |
| SDK and integration | [Python API](./docs/source_en/interfaces/python-api.md) · [Architecture](./docs/source_en/concepts/architecture.md) |
| Inspect and resume a run | [Evaluation](./docs/source_en/guides/training-and-evaluation.md) · [Metrics and artifacts](./docs/source_en/guides/logging-and-metrics.md) · [Checkpoint and resume](./docs/source_en/guides/checkpoint-resume.md) · [Troubleshooting](./docs/source_en/how-to/debug-common-errors.md) |

[Documentation index](./docs/source_en/index.md) · [中文文档](./docs/source_cn/index.md) · [All examples](./examples/README.md)
