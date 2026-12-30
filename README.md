<h1 align="center">
  <img src="./assets/triotune-logo.svg" alt="" width="40" align="bottom" />&nbsp;&nbsp;Triotune
</h1>

<p align="center"><strong>Fine-tune text models and train tool-using agents with PyTRIO.</strong></p>

<p align="center">
  <a href="#-quick-start"><strong>Quick start</strong></a>,
  <a href="#-training"><strong>Training examples</strong></a>,
  <a href="#-documentation">Documentation</a>,
  <a href="./README_CN.md">中文</a>
</p>

<p align="center">
  <a href="https://github.com/SwanHubX/triotune/releases"><img alt="Latest GitHub release" src="https://badgen.net/github/release/SwanHubX/triotune"></a>
  <a href="https://pypi.org/project/triotune/"><img alt="PyPI version" src="https://badge.fury.io/py/triotune.svg"></a>
  <a href="./pyproject.toml"><img alt="Python 3.10 and newer" src="https://badgen.net/badge/python/3.10%2B/blue"></a>
  <a href="https://github.com/SwanHubX/triotune/stargazers"><img alt="GitHub stars" src="https://badgen.net/github/stars/SwanHubX/triotune"></a>
</p>

## 👋 Overview

Triotune provides Python trainers and CLI recipes for fine-tuning, preference optimization, online RL, distillation, and tool-using agents. Bring your own data, reward functions, or agent tools. PyTRIO runs model sampling, optimization, and checkpoint storage remotely, so training does not require a local GPU.

Triotune also supports an Agent Skill for Codex, Claude Code, and other compatible assistants. See [SKILL](./skill/README.md) for task routing, data preparation, training, inference, and evaluation guidance.

- **Fine-tune and distill.** Train with supervised fine-tuning (SFT), direct preference optimization (DPO), or on-policy distillation (OPD).
- **Optimize with rewards.** Run PPO-family algorithms such as PPO and GRPO with your own reward functions.
- **Train tool-using agents.** Define tasks, tools, and scorers for multi-turn AgentRL workflows.
- **Overlap rollout and updates.** PyTRIO's asynchronous APIs let PPO-family and AgentRL workflows prefetch rollouts while the current batch is updating, reducing idle time while keeping optimizer updates ordered.
- **Evaluate and save runs.** Run inference and evaluation, inspect metrics, and save training checkpoints or sampler weights.

![Triotune architecture](./assets/triotune-architecture.png)

## 📰 News

- **0.1.9, 2026-12-30** adds the triotune weights CLI to download PyTRIO checkpoints, merge LoRA adapters, and publish models to Hugging Face or ModelScope. It also adds sampled-token on-policy distillation (OPSD), Weights & Biases reporting, a Triotune Agent Skill, and compatibility with SwanLab 0.10.1 and newer. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.9)
- **0.1.8, 2026-12-22** adds native image SFT with automatic image detection, shared processor resolution, and prepared inputs or mixed text/image batches, plus Qwen4 native multi-turn SFT templates. It also supports PyTRIO 0.2.13, aligns multimodal loss, scoring, and token accounting, and enforces service limits, sampling budgets, and deadlines. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.8)
- **0.1.7, 2026-12-17** adds per-step training-token reporting, enables final sampler-weight export by default, and lets Python and CLI users control remote tokenizer code. It also improves PPO tail-batch updates, versioned run artifacts and checkpoint resume, and native tool discovery. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.7)
- **0.1.6, 2026-12-16** added GSM8K and MMLU benchmark suites, independently configurable PyTRIO resource names, and dataset epoch targets for training. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.6)
- **0.1.5, 2026-12-11** added CLI commands for RL and AgentRL training, inference, and evaluation, plus asynchronous rollout scheduling for PPO and AgentRL, TensorBoard reporting, and support for starting training from sampler weights. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.5)
- **0.1.4, 2026-12-07** added the SFT CLI and Python 3.10 support, as well as ReViSQL, WebShop OPD, sampler checkpoints, and GiGPO examples. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.4)
- **0.1.3, 2026-10-27** introduced multi-turn AgentRL, tool execution, trajectory alignment, and OpenAI integration. [Release notes](https://github.com/SwanHubX/triotune/releases/tag/v0.1.3)

[Release history](https://github.com/SwanHubX/triotune/releases)

## 🔑 Key Features

- **Fine-tuning and distillation.** Start with [SFT](./examples/sft/README.md), [DPO](./examples/dpo/README.md), [OPD](./examples/opd/README.md), or [OPSD](./examples/opsd/README.md).
- **Reward-based RL.** Run [PPO](./examples/ppo/README.md), [GRPO](./examples/grpo/README.md), [GiGPO](./examples/gigpo/README.md), or the [CISPO ReViSQL example](./examples/agent/revisql/README.md). Additional PPO-family presets include Dr.GRPO, LitePPO, RLOO, REINFORCE, REINFORCE with a baseline, GSPO, SAPO, and DAPO. See the [PPO-family guide](./docs/source_en/algorithms/ppo-family.md).
- **Tool-using agents.** Try [Calculator](./examples/agent/calculator/README.md), [ReViSQL](./examples/agent/revisql/README.md), and [WebShop](./examples/agent/webshop-tcod/README.md) AgentRL workflows with multi-turn tool calls and task rewards.
- **Training metrics observability.** Training metrics can be monitored with [SwanLab](https://swanlab.cn/), [TensorBoard](https://www.tensorflow.org/tensorboard), and [Weights & Biases](https://wandb.ai/site).
- **Asynchronous rollouts.** PPO-family and AgentRL workflows can prefetch a rollout while updating the current batch. Fixed snapshots and policy-age limits bound collection, while optimizer updates remain ordered.
- **Use the Agent Skill.** Open [SKILL](./skill/README.md) to let an AI assistant prepare Triotune data, write CLI configurations, and build training or evaluation workflows.

## 📦 Installation

### Install

```bash
pip install triotune
trio login
```

For first-time PyTRIO setup, get an API key from the [PyTRIO dashboard](https://pytrio.com/dashboard) and set the environment variable in your shell with export PYTRIO_API_KEY="YOUR_API_KEY". [Environment variable configuration](https://docs.pytrio.com/api/configuration)

### Install from source

To run the bundled recipes and examples, install uv first, then set up the source checkout with the commands below. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

### Running environment

| Component | Supported versions | Recommended or locked versions | Notes |
| --- | --- | --- | --- |
| Python | ≥ 3.10 | 3.12 | CI covers Python 3.10 through 3.14. |
| PyTRIO | ≥ 0.2.9 | 0.2.12 | CI explicitly tests 0.2.9, 0.2.10, 0.2.11, 0.2.12, 0.2.13 |
| datasets | 5.0.1 | 5.0.1 | Loads Hugging Face datasets. |
| modelscope-hub | ≥ 0.4.2, < 0.5 | 0.4.5 | Loads ModelScope datasets. |
| NumPy | 2.2.6 on Python 3.10<br>2.4.2 on Python 3.11<br>2.5.3 on Python 3.12+ | Selected by Python version | Installed automatically. |
| PyYAML | 6.0.3 | 6.0.3 | Reads YAML recipes. |
| SwanLab | ≥ 0.10.1 | 0.10.7 in the lockfile | CI tests the minimum and latest stable releases for reporting compatibility. |
| PyTorch | ≥ 2.3, optional | 2.14.1 in the lockfile | The PPO and DPO extras provide local loss computation. |

TensorBoard, OpenAI integration, and the ReViSQL environment each have their own extras. [Installation and optional dependencies](./docs/source_en/get-started/installation.md)

Starting with PyTRIO 0.2.12, you can set display_name and description when creating a service session, a TrainingRun, a Train checkpoint, or sampler weights to make each resource easier to identify in PyTRIO.

### Supported models


| Model | Model ID | Context length | Architecture | Input types |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | Qwen/Qwen3.5-4B | 64k | Dense | 📖 Text/ 🖼️ Image |
| Qwen/Qwen3.5-4B(256k) | Qwen/Qwen3.5-4B:peft:256k | 256k | Dense | 📖 Text/ 🖼️ Image |
| Qwen/Qwen3.8-27B | Qwen/Qwen3.8-27B | 64k | Dense | 📖 Text/ 🖼️ Image |
| Qwen4-35B-A3B | Qwen/Qwen4-35B-A3B | 64k | MoE | 📖 Text/ 🖼️ Image |

## 🚀 Quick start

The example below runs one supervised fine-tuning (SFT) update on Qwen/Qwen3.5-4B with LoRA. Use the command for your installation method. The training job runs on the PyTRIO service.

### Command line

Download the [sample dataset](./examples/sft/samples/tiny_prompt_completion.jsonl) and save it as triotune-demo.jsonl in your working directory to run SFT.

Start SFT with the command below. Put more detailed settings in a separate configuration file.

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 3 \
  --output-format json
```

Training writes its results to output/sft/ and returns the sampler URI in sampler_checkpoint_path. Use that URI to load the trained weights for [inference](#-inference).

### Using Python

Use the trainer directly when your training data comes from application code. Save the code below as train_sft.py and run it in a Python environment with Triotune installed.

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

For more complex reinforcement learning and Agent training, the Python API also supports custom reward functions and tool workflows. [Python API guide](./docs/source_en/interfaces/python-api.md)

## 🔧 Training

Run the commands in this section from the root of the source repository.

### Supervised fine-tuning

After signing in to PyTRIO, use the three bundled prompt and completion examples to run one LoRA update on Qwen3.5-4B.

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --lora-rank 8 \
  --batch-size 3 \
  --max-steps 1 \
  --completion-only-loss true \
  --output-format json
```

To use your own data, pass a local JSONL file, a Hugging Face dataset ID, or a ModelScope dataset ID prefixed with ms:: to --train-dataset. [Dataset preparation guide](./docs/source_en/guides/datasets.md)

SFT detects image inputs automatically. Run triotune sft --config examples/vision/sft.yaml for the CLI example; see the [image SFT guide](./examples/vision/README.md) for Python usage.

When training completes successfully, Triotune saves one final Train checkpoint with model weights and optimizer state by default. Set checkpoint.save_every to 0 to disable periodic saves, or to a positive integer to save at that update interval.

Use --sampler-enabled true to enable sampler weight export and --sampler-save-steps 0 to export once at successful completion.

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --lora-rank 8 \
  --batch-size 3 \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --save-steps 0 \
  --sampler-enabled true \
  --sampler-save-steps 0 \
  --output-format json
```

When you create a training client directly with the PyTRIO Python SDK, you can set the display name and description for its TrainingRun. The same ServiceClient pattern applies to other PyTRIO training workflows.

```python
import pytrio

service = pytrio.ServiceClient()
training_client = service.create_lora_training_client(
    "Qwen/Qwen3.5-4B",
    display_name="gsm8k-sft",
    description="GSM8K supervised fine-tuning",
)
```

With PyTRIO 0.2.12 or newer, `sft`, `rl train` and `agent train` can label the service session, TrainingRun, Train checkpoint and sampler weights independently. This example names the session and run separately and includes the step in each saved checkpoint label. [Resource settings and default names](./docs/source_en/interfaces/configuration.md)

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --service-session-display-name "SFT session" \
  --training-run-display-name "SFT demo" \
  --training-run-description "One update on sample data" \
  --train-checkpoint-display-name "{algorithm}-{step:08d}"
```

### Reinforcement learning

Prepare the GRPO data and reward function first. The command below samples four responses to one question, uses the tutorial's scorer to compare the boxed answers, and runs one update. [Prepare the GRPO data and reward function](./docs/source_en/tutorials/grpo-gsm8k.md#prepare-data)

```bash
PYTHONPATH=. uv run triotune rl train \
  --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/grpo-demo/train.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 \
  --num-generations 4 \
  --max-tokens 128 \
  --max-steps 1
```

### Agent reinforcement learning

The [Calculator example](./docs/source_en/services/agentrl/index.md#minimal-runnable-recipe) samples two episodes per task. Its bundled workflow runs calculator calls, feeds tool results back to the model, and scores completed episodes.

```bash
uv sync --locked --extra ppo
PYTHONPATH=. uv run --extra ppo triotune agent train \
  --config examples/agent/calculator/async_cli.yaml \
  --set checkpoint.sampler.enabled=true
```

The recipe enables asynchronous rollout prefetch by default. Set agent.async_rollouts=false in its configuration to collect each batch before updating the policy. [Calculator tutorial](./docs/source_en/services/agentrl/index.md#minimal-runnable-recipe)

- **[WebShop](./examples/agent/webshop-tcod/README.md)** covers shopping agents, GRPO teacher model training, and Agent OPD.
- **[GiGPO](./examples/gigpo/README.md)** uses the GiGPO algorithm to compute advantages separately for each group in the WebShop environment.
- **[ReViSQL](./examples/agent/revisql/README.md)** trains and evaluates text-to-SQL agents using query execution results as rewards.

### Supported algorithms

| Algorithm | Training command | Example |
| --- | --- | --- |
| [Supervised fine-tuning (SFT)](./docs/source_en/algorithms/sft.md) | triotune sft | ✅ |
| [PPO](./docs/source_en/algorithms/ppo-family.md) | triotune rl train --algorithm ppo | ✅ |
| [GRPO](./docs/source_en/algorithms/grpo.md) | triotune rl train --algorithm grpo | ✅ |
| [Dr.GRPO](./docs/source_en/algorithms/ppo-family.md#drgrpo-liteppo-and-rloo-changing-the-baseline-scale) | triotune rl train --algorithm drgrpo | ✅ |
| [LitePPO](./docs/source_en/algorithms/ppo-family.md#drgrpo-liteppo-and-rloo-changing-the-baseline-scale) | triotune rl train --algorithm liteppo | — |
| [RLOO](./docs/source_en/algorithms/ppo-family.md#drgrpo-liteppo-and-rloo-changing-the-baseline-scale) | triotune rl train --algorithm rloo | — |
| [REINFORCE](./docs/source_en/algorithms/ppo-family.md#reinforce-keeping-the-most-direct-gradient-signal) | triotune rl train --algorithm reinforce | — |
| [REINFORCE with baseline](./docs/source_en/algorithms/ppo-family.md#three-components-to-consider-when-choosing-an-algorithm) | triotune rl train --algorithm reinforce_baseline | — |
| [GSPO](./docs/source_en/algorithms/ppo-family.md#gspo-controlling-updates-with-response-level-ratios) | triotune rl train --algorithm gspo | ✅ |
| [SAPO](./docs/source_en/algorithms/ppo-family.md#sapo-and-cispo-replacing-the-clipped-objective) | triotune rl train --algorithm sapo | — |
| [CISPO](./docs/source_en/algorithms/ppo-family.md#sapo-and-cispo-replacing-the-clipped-objective) | triotune rl train --algorithm cispo | ✅ |
| [DAPO](./docs/source_en/algorithms/ppo-family.md#dapo-filling-the-batch-with-informative-prompt-groups) | triotune rl train --algorithm dapo | — |
| [Direct preference optimization (DPO)](./docs/source_en/algorithms/dpo.md) | triotune rl train --algorithm dpo | ✅ |
| [On-policy distillation (OPD)](./docs/source_en/algorithms/opd.md) | triotune rl train --algorithm opd | ✅ |
| [On-policy sampled distillation (OPSD)](./docs/source_en/algorithms/opsd.md) | triotune rl train --algorithm opsd | ✅ |
| [AgentRL](./docs/source_en/services/agentrl/index.md) | triotune agent train | ✅ |
| [GiGPO](./examples/gigpo/README.md) | bash examples/gigpo/scripts/run-gigpo-webshop.sh | ✅ |

### Non-training features

| Feature | Command | Example |
| --- | --- | --- |
| [Agent probe](./docs/source_en/interfaces/cli.md#agent-probe-tokenizer-and-workflow-diagnostics) | triotune agent probe | ✅ |
| [Inference](./docs/source_en/interfaces/cli.md#infer-text-generation-and-unscored-agent-runs) | triotune infer | ✅ |
| [Evaluation](./docs/source_en/interfaces/cli.md#eval-text-and-agent-evaluation) | triotune eval | ✅ |

## 🧩 Asynchronous training flow diagram

![Triotune and PyTRIO data flow, with timelines for synchronous and asynchronous rollout scheduling](./assets/training-flow.svg)

- **Training and sampling.** Triotune samples in PyTRIO using policy snapshots, then sends the prepared batches to the training client. Agent workflows can also call tools and score whole episodes before building training trajectories.
- **Synchronous rollouts.** Collect and score a batch, update the policy, then collect the next batch using the updated weights.
- **Asynchronous rollouts.** PPO-family training can prefetch the next batch from a fixed policy snapshot while the current batch updates. Prefetch is bounded by capacity and policy age, and optimizer updates stay serialized.

Related reading 👇

- [PPO rollout scheduling](./docs/source_en/algorithms/ppo-family.md#optional-asynchronous-rollouts)
- [Agent rollout scheduling](./docs/source_en/services/agentrl/rewards-and-trajectories.md#asynchronous-rollout-scheduling)

## 💬 Inference

Run the following command from the root of the source repository to generate one response from the base model.

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

To use the trained sampler weights, set the variable to the sampler URI returned by training and specify the same base model used during training.

```bash
SAMPLER_CHECKPOINT="trio://replace-with-your-sampler-uri"

uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint "$SAMPLER_CHECKPOINT" \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

Single-prompt inference writes JSONL to standard output, with the generated text in generations[0].text. Batch inference accepts a JSONL file with a prompt or conversation messages on each row. The example below reuses the bundled text samples.

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --output-dir output/infer/demo
```

To run unscored Agent episodes, set the task type to agent and supply a task dataset and a workflow. The CLI records tool interactions and generated responses. [Inference CLI and Agent example](./docs/source_en/interfaces/cli.md#infer-text-generation-and-unscored-agent-runs)

When you create a service client with the PyTRIO Python SDK, you can set the display name and description for its service session. The client creates the session when it makes a request that needs one.

```python
import pytrio

service = pytrio.ServiceClient(
    display_name="calculator-demo",
    description="Calculator agent inference",
)
sampling_client = service.create_sampling_client("Qwen/Qwen3.5-4B")
```

## 🎁 Checkpoint

Use the release command to download a PyTRIO checkpoint, merge its LoRA weights into the base model, and upload the merged model to the Hugging Face Hub. Set PYTRIO_API_KEY for the download and HF_TOKEN with write access to the target repository. Replace the example checkpoint ID and repository name with your own, and use the same base model as in training.

```bash
uv run --extra weights triotune weights release \
  --checkpoint-id ckpt_example --base-model Qwen/Qwen3.5-4B \
  --artifact merged --hub huggingface \
  --repo-id namespace/my-model --output-dir ./release
```

The command keeps the merged model locally and uses a private repository by default.

## 📊 Evaluation

| What to evaluate | How to score |
| --- | --- |
| Mathematical reasoning | Use a built-in benchmark such as GSM8K to score the model on the official test split. |
| Your own text dataset | Supply a prompt and reference per row. Select exact match or a custom evaluator. |
| Tool-using agents | Supply task rows and a workflow with a scorer. Metrics include task success and pass@k. |

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k \
  --max-examples 10 \
  --output-dir output/eval/gsm8k-10
```

Run exact-match evaluation on custom prompt and completion examples. The completion field in each row serves as the reference answer.

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --evaluator exact_match \
  --reference-key completion \
  --output-dir output/eval/exact-match
```

- metrics.json stores aggregate metrics.
- predictions.jsonl stores per-example results.

Use the checkpoint option from the inference example to evaluate trained weights. Choose a fresh output directory for each run.

The Calculator workflow below evaluates two demo tasks. To measure a trained agent's performance, use task data held out from training.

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

## 📖 SKILLs

Use [SKILL](./skill/README.md) when an AI assistant needs to prepare data or write a Triotune training, inference, or evaluation workflow. The guide selects the relevant algorithm instructions and explains how to use the repository Skill files.

```text
skill/
├── README.md
└── triotune-skill/
    ├── SKILL.md
    ├── agents/
    │   └── openai.yaml
    └── references/
        ├── data.md
        ├── dataset-prep.md
        ├── eval-and-ops.md
        ├── sft.md
        ├── grpo.md
        ├── dpo.md
        ├── opd.md
        └── ...
```

## 📚 Documentation

| Topic | Guide or tutorial |
| --- | --- |
| Environment and setup | [Installation and compatibility](./docs/source_en/get-started/installation.md) |
| First text training run | [SFT quick start](./docs/source_en/get-started/quickstart.md), [Train GRPO on GSM8K](./docs/source_en/tutorials/grpo-gsm8k.md) |
| Preference learning and distillation | [DPO tutorial](./docs/source_en/tutorials/dpo-preference-training.md), [OPD tutorial](./docs/source_en/tutorials/opd-distillation.md) |
| Tool-using agents | [Calculator tutorial](./docs/source_en/services/agentrl/index.md#minimal-runnable-recipe), [Rewards and trajectories](./docs/source_en/services/agentrl/rewards-and-trajectories.md), [OpenAI integration](./docs/source_en/services/agentrl/openai-integration.md) |
| Commands, configurations, and custom data | [CLI](./docs/source_en/interfaces/cli.md), [Configuration guide](./docs/source_en/interfaces/configuration.md), [Dataset formats](./docs/source_en/guides/datasets.md#supported-dataset-formats) |
| SDK and integration | [Python API](./docs/source_en/interfaces/python-api.md) |
| Inspect and resume a run | [Evaluation](./docs/source_en/guides/training-and-evaluation.md), [Run artifacts and metrics](./docs/source_en/guides/logging-and-metrics.md), [Checkpoints and resuming runs](./docs/source_en/guides/checkpoint-resume.md), [Troubleshooting](./docs/source_en/how-to/debug-common-errors.md) |

## License

Triotune is licensed under the [MIT License](https://opensource.org/license/mit/). Models and datasets retain their own licenses. Check the original resource pages before use.
