<h1 align="center">Triotune</h1>

<p align="center"><strong>使用 PyTRIO 微调文本模型，训练能调用工具的 Agent。</strong></p>

<p align="center">
  <a href="#-快速开始"><strong>快速开始</strong></a> ·
  <a href="#-训练"><strong>训练示例</strong></a> ·
  <a href="#-文档">文档</a> ·
  <a href="./README.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/SwanHubX/triotune/releases"><img alt="最新 GitHub 版本" src="https://badgen.net/github/release/SwanHubX/triotune"></a>
  <a href="https://pypi.org/project/triotune/"><img alt="PyPI 版本" src="https://badge.fury.io/py/triotune.svg"></a>
  <a href="./pyproject.toml"><img alt="Python 3.10 及以上" src="https://badgen.net/badge/python/3.10%2B/blue"></a>
  <a href="https://github.com/SwanHubX/triotune/stargazers"><img alt="GitHub Stars" src="https://badgen.net/github/stars/SwanHubX/triotune"></a>
</p>



## 📑 目录

- [项目简介](#-项目简介)
- [项目动态](#-项目动态)
- [安装](#-安装)
  - [从 PyPI 安装](#从-pypi-安装)
  - [从源码安装](#从源码安装)
  - [运行环境](#运行环境)
  - [支持的模型](#支持的模型)
- [快速开始](#-快速开始)
  - [命令行](#命令行)
  - [使用 Python](#使用-python)
- [训练示例](#-训练)
  - [监督微调](#监督微调)
  - [强化学习](#强化学习)
  - [Agent 强化学习](#agent-强化学习)
  - [支持的算法](#支持的算法)
- [组件与数据流](#-组件与数据流)
- [推理](#-推理)
- [评测](#-评测)
- [文档与教程](#-文档)

## 👋 项目简介

Triotune 提供 Python 训练器和命令行配方，支持监督微调、强化学习、偏好优化和在线蒸馏。你可以带入自己的训练数据、奖励函数或 Agent 工具，由 Triotune 准备数据并组织训练流程。PyTRIO 负责模型采样、优化和 checkpoint 存储，因此运行这些示例无需本地 GPU。

## 📰 项目动态

- **0.1.5 · 2026-12-11** 新增 RL 和 AgentRL 训练、推理与评测命令，支持 PPO 和 AgentRL 的异步 rollout 调度、TensorBoard 报告，以及从采样权重启动训练。 [发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.5)
- **0.1.4 · 2026-12-07** 新增 SFT CLI 和 Python 3.10 支持，并加入 ReViSQL、WebShop OPD、采样 checkpoint 和 GiGPO 示例。
- **0.1.3 · 2026-10-27** 新增多轮 AgentRL、工具执行、轨迹对齐和 OpenAI 集成。

[版本历史](https://github.com/SwanHubX/triotune/releases)

## 📦 安装

### 从 PyPI 安装

PyPI 包提供 SFT、RL 和 AgentRL 训练、推理与评测命令。你需要 Python 3.10 或更高版本，以及能够访问目标模型的 PyTRIO 账号。

```bash
python -m pip install triotune
trio login
```

### 从源码安装

要运行仓库自带的配方和示例，请通过 uv 安装源码环境。 [安装 uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

### 运行环境

| 组件 | 支持版本 | 推荐或锁定版本 | 说明 |
| --- | --- | --- | --- |
| Python | ≥ 3.10 | 3.12 | CI 覆盖 Python 3.10 至 3.14。 |
| PyTRIO | ≥ 0.2.9 | 0.2.12 | CI 单独验证 0.2.9、0.2.10、0.2.11、0.2.12 和更高版本。 |
| datasets | 5.0.1 | 5.0.1 | 用于加载 Hugging Face 数据集。 |
| modelscope-hub | ≥ 0.4.2, < 0.5 | 0.4.5 | 用于加载 ModelScope 数据集。 |
| NumPy | Python 3.10 对应 2.2.6<br>Python 3.11 对应 2.4.2<br>Python 3.12+ 对应 2.5.3 | 按 Python 版本选择 | 安装时自动选择对应版本。 |
| PyYAML | 6.0.3 | 6.0.3 | 用于读取 YAML 配方。 |
| PyTorch | ≥ 2.3，可选 | 锁定版本为 2.14.1 | 通过 PPO 或 DPO 可选依赖安装，用于本地计算损失。 |
| CUDA | 本地可选 | — | 模型执行和优化由 PyTRIO 服务负责。 |

TensorBoard、OpenAI 集成和 ReViSQL 环境各有对应的可选依赖。 [安装与可选依赖](./docs/source_cn/get-started/installation.md)

### 支持的模型

下表列出仓库配方使用的模型。实际可用的模型取决于连接的 PyTRIO 服务和账号权限。

| 模型 ID | 在本仓库中的用途 |
| --- | --- |
| Qwen/Qwen3.5-4B | 用于 SFT、PPO/GRPO、DPO 和 AgentRL 的基础模型，也用作 OPD 的学生模型。 |
| Qwen/Qwen3.8-27B | GSM8K OPD 的固定教师模型。 [GSM8K OPD 配方](./examples/opd/gsm8k_opd_args.yaml) |

## 🚀 快速开始

下面的示例通过 LoRA 对 Qwen/Qwen3.5-4B 做一次监督微调（SFT）更新。请按安装方式选择命令，训练会提交到 PyTRIO 服务。

### 命令行

通过 PyPI 安装后，下载[样本数据](./examples/sft/samples/tiny_prompt_completion.jsonl)，将其保存到当前工作目录并命名为 `triotune-demo.jsonl`，即可运行 SFT。

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --dataset triotune-demo.jsonl \
  --lora-rank 8 \
  --batch-size 2 \
  --max-steps 1 \
  --output-format json
```

通过源码安装后，在仓库根目录运行自带的 SFT 配方。配方会导出采样权重，供下文的推理示例使用。

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --output-format json
```

成功时，JSON 结果中的 `global_step` 为 1。源码配方将运行产物写入 `output/sft/`，并在 `sampler_checkpoint_path` 返回采样 URI。可以用该 URI 加载训练后的权重进行推理。 [推理](#-推理) · [SFT 快速开始](./docs/source_cn/get-started/quickstart.md)

### 使用 Python

如果训练数据由应用代码提供，可以直接调用训练器。将下方代码保存为 `train_sft.py`，并在已安装 Triotune 的 Python 环境中运行。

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

Python API 也支持自定义奖励函数和工具工作流。 [Python API 指南](./docs/source_cn/interfaces/python-api.md)

## 🔧 训练

本节命令均在源码仓库根目录运行。

### 监督微调

登录 PyTRIO 后，使用仓库自带的三条提示词与目标回复样本，对 Qwen3.5-4B 做一次 LoRA 更新。 [样本数据](./examples/sft/samples/tiny_prompt_completion.jsonl)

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

三条样本组成一个批次，损失只在目标回复上计算。成功时，JSON 结果中的 `global_step` 为 1。要换成自己的数据，可将 `--train-dataset` 指向本地 JSONL 文件、Hugging Face 数据集 ID，或加上 `ms::` 前缀的 ModelScope 数据集 ID。 [数据集指南](./docs/source_cn/guides/datasets.md) · [GSM8K SFT 配方](./examples/sft/README.md)

### 强化学习

先按 GRPO 教程准备训练数据和奖励函数工厂。下面的命令对一道题采样四个回答，使用教程中的评分函数比对方框内的答案，并执行一次更新。 [准备 GRPO 数据和奖励函数](./docs/source_cn/tutorials/grpo-gsm8k.md#准备数据)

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

完整的 GSM8K 配方还介绍了数据准备和数值答案评分。 [GSM8K GRPO 教程](./docs/source_cn/tutorials/grpo-gsm8k.md)

### Agent 强化学习

Calculator 示例对每个任务采样两个回合。自带的工作流会执行计算器调用，把工具结果反馈给模型，再对完成的回合评分。

```bash
uv sync --locked --extra ppo
PYTHONPATH=. uv run --extra ppo triotune agent train \
  --config examples/agent/calculator/async_cli.yaml \
  --report-to none \
  --set checkpoint.sampler.enabled=true
```

配方默认开启异步 rollout 预取。加上 `--no-async-rollouts`，即可在每次策略更新前先采集该批数据。 [Calculator 教程](./docs/source_cn/services/agentrl/index.md#可运行示例)

- **WebShop** 涵盖购物 Agent、GRPO 教师模型训练和 Agent OPD。 [WebShop 配方](./examples/agent/webshop-tcod/README.md)
- **GiGPO** 在 WebShop 环境中按组隔离计算优势。 [GiGPO 配方](./examples/gigpo/README.md)
- **ReViSQL** 使用实际执行结果作为奖励，训练和评测 Text-to-SQL Agent。 [ReViSQL 配方](./examples/agent/revisql/README.md)

### 支持的算法

文本强化学习使用 `triotune rl train`，通过 `--algorithm` 选择下表中的算法。训练 Agent 时，使用 `triotune agent train` 并提供工具工作流。

| 方法 | 命令或算法名 | 指南或配方 |
| --- | --- | --- |
| 监督微调（SFT） | triotune sft | [SFT](./docs/source_cn/algorithms/sft.md) |
| 带 critic 的 PPO | ppo | [GSM8K PPO](./examples/ppo/README.md) |
| 组相对策略优化 | grpo, drgrpo, liteppo | [GRPO 与变体](./docs/source_cn/algorithms/grpo.md) |
| 留一法与 REINFORCE 估计 | rloo, reinforce, reinforce_baseline | [PPO 系列预设](./docs/source_cn/algorithms/ppo-family.md) |
| 其他策略优化目标 | gspo, sapo, cispo, dapo | [PPO 系列预设](./docs/source_cn/algorithms/ppo-family.md) |
| 直接偏好优化（DPO） | dpo | [偏好训练](./docs/source_cn/tutorials/dpo-preference-training.md) |
| 在线蒸馏（OPD） | opd | [基于提示词的蒸馏](./docs/source_cn/tutorials/opd-distillation.md) |
| AgentRL | PPO 系列算法或同步 Agent OPD | [AgentRL CLI](./docs/source_cn/interfaces/cli.md#agentrl-训练) |
| GiGPO | WebShop 配方 | [GiGPO 训练](./examples/gigpo/README.md) |

## 🧩 组件与数据流

![Triotune 与 PyTRIO 的数据流，以及同步和异步 rollout 调度的时间线](./assets/training-flow.svg)

- **训练与采样。** Triotune 使用策略快照在 PyTRIO 中采样，再将准备好的批次提交给训练客户端。Agent 工作流也可以调用工具，在构建训练轨迹前对整个回合评分。
- **同步 rollout。** 先采集并评分一个批次，再更新策略，随后使用更新后的权重采集下一批。
- **异步 rollout。** PPO 系列训练可以在更新当前批次的同时，从固定的策略快照预取下一批。预取受容量和策略版本落后程度限制，优化器更新仍按顺序执行。

[架构](./docs/source_cn/concepts/architecture.md) ·
[PPO rollout 调度](./docs/source_cn/algorithms/ppo-family.md#可选的异步-rollout) ·
[Agent rollout 调度](./docs/source_cn/services/agentrl/rewards-and-trajectories.md#异步-rollout-调度)

## 💬 推理

在源码仓库根目录运行以下命令，用基础模型生成一条回答。

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

要使用训练后的权重，将变量设为训练返回的采样 URI，并指定与训练时相同的基础模型。

```bash
SAMPLER_CHECKPOINT="trio://replace-with-your-sampler-uri"

uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint "$SAMPLER_CHECKPOINT" \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

单条推理将结果以 JSONL 写入标准输出，生成文本位于 `generations[0].text`。批量推理接受每行包含提示词或对话消息的 JSONL 文件。下面的示例复用仓库自带的文本样本。

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --output-dir output/infer/demo
```

要运行不评分的 Agent 回合，将任务类型设为 agent，并提供任务数据和工作流。CLI 会记录工具交互和生成的回答。 [推理 CLI 与 Agent 示例](./docs/source_cn/interfaces/cli.md#文本推理与无评分-agent-运行)

## 📊 评测

| 评测对象 | 评分方式 |
| --- | --- |
| GSM8K 数学推理 | 使用内置的 GSM8K 评测，在官方测试集上评分。 |
| 自定义文本数据 | 每条数据提供提示词和参考答案，选择精确匹配或自定义评测器。 |
| 能调用工具的 Agent | 提供任务数据和带评分器的工作流，查看任务成功率和 pass@k。 |
| WebShop Agent | 使用准备好的官方评测集运行 WebShop 基准。 [WebShop 评测](./examples/agent/webshop-tcod/eval/README.md) |

先用 GSM8K 测试集中的 10 条样本试跑。

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k \
  --max-examples 10 \
  --output-dir output/eval/gsm8k-10
```

用仓库自带的提示词与目标回复样本运行精确匹配评测。每条数据的 `completion` 字段作为参考答案。 [样本数据](./examples/sft/samples/tiny_prompt_completion.jsonl)

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --evaluator exact_match \
  --reference-key completion \
  --output-dir output/eval/exact-match
```

`metrics.json` 保存汇总指标，`predictions.jsonl` 保存逐条结果。评测训练后的权重时，沿用推理示例中的 checkpoint 参数。每次运行请选择新的输出目录。

下面用 Calculator 工作流评测两条演示任务。要衡量训练后 Agent 的表现，请使用未参与训练的任务数据。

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

同一份任务数据和工作流也可用于 `triotune infer`。去掉评测专用选项即可记录不评分的回合。 [评测指南](./docs/source_cn/guides/training-and-evaluation.md)

## 📚 文档

| 主题 | 指南或教程 |
| --- | --- |
| 环境与安装 | [安装与兼容性](./docs/source_cn/get-started/installation.md) |
| 首次文本训练 | [SFT 快速开始](./docs/source_cn/get-started/quickstart.md) · [在 GSM8K 上训练 GRPO](./docs/source_cn/tutorials/grpo-gsm8k.md) |
| 偏好学习与蒸馏 | [DPO 教程](./docs/source_cn/tutorials/dpo-preference-training.md) · [OPD 教程](./docs/source_cn/tutorials/opd-distillation.md) |
| 能调用工具的 Agent | [Calculator 教程](./docs/source_cn/services/agentrl/index.md#可运行示例) · [奖励与轨迹](./docs/source_cn/services/agentrl/rewards-and-trajectories.md) · [OpenAI 集成](./docs/source_cn/services/agentrl/openai-integration.md) |
| 命令、配置与自定义数据 | [CLI](./docs/source_cn/interfaces/cli.md) · [配置指南](./docs/source_cn/interfaces/configuration.md) · [数据集格式](./docs/source_cn/guides/datasets.md#支持的数据集格式) |
| SDK 与集成 | [Python API](./docs/source_cn/interfaces/python-api.md) · [架构](./docs/source_cn/concepts/architecture.md) |
| 查看与恢复运行 | [评测](./docs/source_cn/guides/training-and-evaluation.md) · [运行产物与指标](./docs/source_cn/guides/logging-and-metrics.md) · [Checkpoint 与恢复](./docs/source_cn/guides/checkpoint-resume.md) · [问题排查](./docs/source_cn/how-to/debug-common-errors.md) |

[中文文档目录](./docs/source_cn/index.md) · [English documentation](./docs/source_en/index.md) · [全部案例](./examples/README_CN.md)
