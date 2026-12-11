# Triotune

**PyTRIO-native training recipes and trainer building blocks.**

Triotune handles data preparation, rewards, advantages, token alignment, and training loops through the public PyTRIO client API. PyTRIO supplies model execution, tokenization, sampling, optimization, and checkpoint storage.

<p align="center">
  <a href="README_CN.md">中文文档</a>
</p>

## 🗂️ Contents

- [Introduction](#-introduction)
- [News](#-news)
- [Get Started](#-get-started)
  - [Installation](#-installation)
  - [Quick Start](#-quick-start)
  - [SFT CLI](#-sft-cli)
  - [Inference and Evaluation](#-inference-and-evaluation)
- [Dataset Sources](docs/datasets.md)
- [Complete CLI guide](docs/cli.md)
- [Supported Features](#-supported-features)
  - [Algorithms](#-algorithms)
  - [Examples](#-examples)
  - [Models](#-models)
- [Python API](#-python-api)
- [Agent RL](#agent-rl)
- [Data Contracts](#-data-contracts)
- [Token Usage Metrics](#token-usage-metrics)
- [Documentation](#documentation)
- [Repository Layout](#-repository-layout)
- [Current Scope](#-current-scope)

## 👋 Introduction

Choose from four PyTRIO-backed trainers:

- **PPO**: one asynchronous trainer for PPO, GRPO, RLOO, GSPO, SAPO, CISPO, DAPO, and related presets.
- **DPO**: chosen/rejected preference pairs, optional reference-policy scoring, and a local pairwise loss submitted through PyTRIO.
- **SFT**: text-only supervised fine-tuning with prompt/completion masking and an asynchronous training path.
- **OPD**: on-policy distillation in which a student samples completions and a fixed teacher supplies token-level scores.

PPO, DPO, and OPD include asynchronous training paths where the underlying PyTRIO client supports them. Shared utilities handle text, token-ID, and chat-message inputs, checkpoint naming, and SwanLab or TensorBoard metrics.

For multi-turn agents, `triotune.agentrl` adds tool execution, trajectory export, scoring, and evaluation to the PPO trainer.

## 📰 News

- **0.1.3 · 2026-10-27:** Multi-turn Agent RL, tool execution, trajectory and reward alignment, OpenAI integration, and bilingual training examples.
- **0.1.2 · 2026-10-19:** Fixed package exports so the PyPI distribution and Python import both use `triotune`; updated examples and documentation.
- **0.1.1 · 2026-10-19:** Standardized dataset preprocessing, renamed the distribution and source layout to `triotune`, and added modular PPO, on-policy distillation, and YAML recipe configuration.
- **0.1.0 · 2026-10-12:** Initial release as `pytrio-cookbook` on [PyPI](https://pypi.org/project/triotune/).

## 🚀 Get Started

### 📦 Installation

- Python 3.10 or newer (`>=3.10`)
- Access to a PyTRIO-compatible training service and the models used by your recipe

#### Running Environment

| Component | Supported range | Recommended | Notes |
| --- | --- | --- | --- |
| Python | >=3.10 | 3.12 | CI covers Python 3.10 through 3.14. |
| PyTRIO | >=0.2.9,<0.3 | 0.2.11 | Releases 0.2.9, 0.2.10, and 0.2.11 are tested explicitly. |
| datasets | ==5.0.1 | 5.0.1 | Used by Hugging Face dataset sources. |
| modelscope-hub | >=0.4.2,<0.5 | 0.4.5 | Downloads standard ModelScope dataset repositories selected with `ms::`. |
| NumPy | Python 3.10: 2.2.6<br>Python 3.11: 2.4.2<br>Python 3.12+: 2.5.3 | Selected automatically | The Python-specific pins keep supported interpreters reproducible. |
| PyYAML | ==6.0.3 | 6.0.3 | Required for YAML configuration files. |
| PyTorch | >=2.3 | 2.14.1 (locked) | Optional; install the dpo or ppo extra for local loss computation. |
| CUDA | Not required | — | Model execution and optimization run on the PyTRIO service. |

Install the released package with the latest compatible PyTRIO 0.2.x (currently
0.2.11):

```bash
python -m pip install triotune
```

Triotune supports pytrio>=0.2.9,<0.3. If an environment already contains a
compatible older release, pip may keep it. Upgrade both packages explicitly:

```bash
python -m pip install --upgrade triotune pytrio
```

TensorBoard reporting is available through an optional extra:

```bash
python -m pip install 'triotune[tensorboard]'
```

Then clone the repository and create the complete locked environment:

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv python install 3.10
uv sync --locked --all-extras
uv run python -c "import triotune; print(triotune.__name__)"
```

### 📚 Quick Start

Run the GSM8K PPO example with its YAML configuration:

```bash
uv run python examples/ppo/gsm8k_ppo.py --config examples/ppo/gsm8k_ppo_args.yaml
```

Set reporting.report_to to swanlab, tensorboard, or null. TensorBoard
events are stored below reporting.log_dir; launch the viewer with
tensorboard --logdir <log-dir>.

### 🖥️ SFT CLI

The SFT command accepts a YAML/JSON file, direct options, or explicit overrides:

```bash
triotune sft --config config.yaml
triotune sft --config config.yaml --learning-rate 5e-5 --max-steps 200
triotune sft --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/train.jsonl \
  --train-dataset openai/gsm8k:main#500 \
  --lora-rank 8
```

Unprefixed remote IDs use Hugging Face. Prefix ModelScope IDs with `ms::`.
Training, validation, test roles and `dataset_info.json` registration are
documented in [Dataset Sources](docs/datasets.md).

### 🔎 Inference and evaluation

Standalone inference and evaluation use a PyTRIO base model or sampler
checkpoint. Checkpoints use `trio://` sampler URIs and still require their base
model ID. Training resume manifests are accepted only by training commands.

```bash
triotune infer --base-model Qwen/Qwen3.5-4B --prompt "What is 2 + 2?"
triotune infer --base-model Qwen/Qwen3.5-4B --dataset prompts.jsonl \
  --dataset-split test --output-dir output/infer/run
triotune eval --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --output-dir output/eval/gsm8k
```

Text datasets contain `prompt`, `query`, or chat `messages`. Evaluation
requires an explicit split and a string reference field. Use `--evaluator
exact_match --reference-key answer` for general text data. The GSM8K adapter
locks the Hugging Face `openai/gsm8k` dataset to subset `main` and split
`test`. It extracts the final `####` answer or a boxed numeric answer and
reports parse failures.

Inference writes JSONL to stdout by default. `--output` selects a JSONL file,
while `--output-dir` creates `predictions.jsonl` and run metadata. Evaluation
uses `--output-dir` and writes predictions, metrics, the effective config,
and a completed or failed run record. Existing outputs are never overwritten.
Repeated `--omit-field` options remove selected fields from persisted input
records.

Agent runs use `--task-type agent`, a task dataset, and a workflow factory.
Rows carry a stable `task_id` and fields consumed by that workflow. `infer`
records episodes without scoring or trajectory export. `eval` uses the
workflow scorer and reports task and pass@k metrics. These commands open a
sampling client without constructing a trainer or optimizer.
`triotune agent probe --base-model MODEL` checks tokenizer templates locally.
Use `--live --dataset TASKS --workflow module:callable` for a bounded live
probe.

The WebShop adapter requires rows from the prepared official evaluation split.
It checks that each goal_index is in the official evaluation range [500, 1500).
The repository example can export those task rows and run the adapter:

```bash
python -m examples.gigpo.data_prepare \
  --config examples/gigpo/configs/gigpo-webshop-configs.yaml \
  --export-eval-tasks ../../../.cache/webshop-eval-tasks.jsonl
triotune eval --config examples/gigpo/configs/webshop-eval-cli.yaml
```

The task rows carry a stable task_id and integer goal_index. The workflow checks
the pinned environment revision and its scorer must return the official
task_score component.

TensorBoard reporting can be selected and named directly from the CLI:

```bash
uv run --extra tensorboard triotune sft \
  --config config.yaml \
  --report-to tensorboard \
  --run-name sft-10-step \
  --log-dir output/tensorboard \
  --logging-steps 10 \
  --record-histograms true
```


## 🔧 Supported Features

### 🧠 Algorithms

| Algorithm | Documentation | Example | Paper |
| --- | --- | --- | --- |
| **GRPO** | [📖 Docs](./docs/algorithms/grpo_series.md) | [🔧 Example](./examples/grpo) | [📄 Paper](https://arxiv.org/abs/2402.03300) |
| **PPO** | [📖 Docs](./docs/algorithms/ppo_series.md) | [🔧 Example](./examples/ppo) | [📄 Paper](https://arxiv.org/abs/1707.06347) |
| **DPO** | [📖 Docs](./docs/algorithms/dpo.md) | [🔧 Example](./examples/dpo) | [📄 Paper](https://arxiv.org/abs/2305.18290) |
| **OPD** | [📖 Docs](./docs/algorithms/opd.md) | [🔧 Example](./examples/opd) | [📄 Paper](https://arxiv.org/abs/2601.18734) |
| **SFT** | [📖 Docs](./docs/algorithms/sft.md) | [🔧 Example](./examples/sft) |  |

### 📕 Examples

In addition to the algorithm-specific GSM8K examples above, the repository includes complete agent and environment workflows:

| Example | Highlights | Start Here |
| --- | --- | --- |
| **Calculator Agent** | Multi-turn tool-using AgentRL training, reward shaping, and evaluation | [📁 Directory](./examples/agent/calculator) · [🚀 Training entry](./examples/agent/calculator/train.py) |
| **WebShop TCOD** | WebShop setup and evaluation, GRPO teacher training, vanilla OPD, TCOD-F2B, and TCOD-B2F | [📖 Guide](./examples/agent/webshop-tcod/README.md) |
| **WebShop GiGPO** | WebShop GiGPO training with group-isolated advantages and reference KL | [📖 Guide](./examples/gigpo/README.md) |
| **ReViSQL AgentRL** | Text-to-SQL CISPO/GRPO training, execution rewards, VeriEQL shaping, and SC-16 evaluation | [📖 Guide](./examples/agent/revisql/README.md) · [🚀 Training entry](./examples/agent/revisql/train.py) |

### 📖 Models

PyTRIO currently supports the following models:

- Qwen/Qwen3.5-4B
- Qwen/Qwen3.8-27B

## 🐍 Python API

The minimal GRPO training loop uses the default four generations per prompt:

```python
import asyncio

from triotune.trainer import PPOConfig, PPOTrainer


asyncio.run(
    PPOTrainer(
        model="Qwen/Qwen3.5-4B",
        args=PPOConfig.for_algorithm("grpo"),
        reward_fn=lambda row, completion, **_: float(row["answer"] in completion),
        train_dataset=[{"messages": "What is 2 + 2?", "answer": "4"}],
    ).train()
)
```

## Agent RL

Install the `ppo` extra and configure PyTRIO credentials. Define a tool and an episode reward, then train with GRPO:

```python
import asyncio

from triotune import PPOConfig, PPOTrainer
from triotune.agentrl import (
    AgentConfig, AgentTrainingLoop, EpisodeScore, FunctionToolExecutor, function_tool,
)


@function_tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


class AnswerScorer:
    async def score(self, row, episode):
        used_tool = any(
            not result.is_error
            for turn in episode.turns for result in turn.tool_results
        )
        success = (
            episode.status == "completed" and used_tool
            and episode.final_text.strip() == row["answer"]
        )
        return EpisodeScore(float(success), success)


async def main():
    trainer = PPOTrainer(
        model="Qwen/Qwen3.5-4B",
        args=PPOConfig.for_algorithm("grpo", batch_size=1, max_steps=1),
        train_dataset=[{
            "messages": [
                {"role": "system", "content": (
                    'Use add. Reply with JSON: '
                    '{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}. '
                    'After tool_results, reply with {"final":"5"}.'
                )},
                {"role": "user", "content": "What is 2 + 3?"},
            ],
            "answer": "5",
        }],
    )
    agent = AgentConfig()
    snapshot = await trainer.create_sampling_snapshot(stop=agent.stop)
    workflow = agent.build_workflow(
        tokenizer=snapshot.tokenizer,
        tools=FunctionToolExecutor([add]),
        scorer=AnswerScorer(),
    )
    state = await AgentTrainingLoop(trainer, workflow, config=agent).train()
    print(state.checkpoint_path)


asyncio.run(main())
```

See the [AgentRL guide](docs/agenrl/README.md) for evaluation and custom workflows.

## 🧩 Data Contracts

The trainers accept:

- a string;
- a non-empty list of token IDs; or
- a non-empty list of `{role, content}` chat messages.

Algorithm-specific fields are:

- **GRPO:** `messages` and a string `answer` used by the reward function;
- **DPO:** shared `messages`, plus `chosen` and `rejected` responses;
- **SFT:** `text`, `messages`, `prompt`/`completion`, or pre-tokenized `input_ids` (optionally with `labels`);
- **OPD:** prompt rows; the teacher scores completions sampled by the student.

See the [trainer guide](triotune/trainer/README.md) for validation rules and complete JSONL examples.

## Token Usage Metrics

[PyTRIO](https://pytrio.com/dashboard) records training, prefill, and sampler tokens. Triotune reports these counts and their running totals through the configured reporting backend, using PyTRIO's sampling counters when available and submitted compute requests for training usage.

Fallback counting, failed requests, or retries may cause differences. PyTRIO's server-side records are authoritative.

## Documentation

- [WebShop AgentRL Training Tutorial](https://zhuanlan.zhihu.com/p/2105967931184116262)
- [WebShop GiGPO Training Tutorial](https://zhuanlan.zhihu.com/p/2099569957122196987)

## 🗃 Repository Layout

```text
triotune/
├── api/           # Public configuration and client contracts
├── agentrl/       # Agent execution, trajectories, and training loops
├── dataset/       # Shared validation and tokenization
├── trainer/       # Algorithm trainers and components
└── utils/         # Shared runtime utilities
```

## 🎯 Current Scope

Triotune targets text-only training through PyTRIO. Custom model modules must implement PyTRIO's public client contract to use the trainer interfaces. Web UI, Megatron integration, multimodal training, and a general plugin registry are outside the current scope.
