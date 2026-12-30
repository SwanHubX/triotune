<h1 align="center">
  <img src="./assets/triotune-logo.svg" alt="" width="40" align="bottom" />&nbsp;&nbsp;Triotune
</h1>

<p align="center"><strong>使用 PyTRIO 微调文本模型，训练能调用工具的 Agent。</strong></p>

<p align="center">
  <a href="#-快速开始"><strong>快速开始</strong></a>，
  <a href="#-训练"><strong>训练示例</strong></a>，
  <a href="#-文档">文档</a>，
  <a href="./README.md">English</a>
</p>

<p align="center">
  <a href="https://github.com/SwanHubX/triotune/releases"><img alt="最新 GitHub 版本" src="https://badgen.net/github/release/SwanHubX/triotune"></a>
  <a href="https://pypi.org/project/triotune/"><img alt="PyPI 版本" src="https://badge.fury.io/py/triotune.svg"></a>
  <a href="./pyproject.toml"><img alt="Python 3.10 及以上" src="https://badgen.net/badge/python/3.10%2B/blue"></a>
  <a href="https://github.com/SwanHubX/triotune/stargazers"><img alt="GitHub Stars" src="https://badgen.net/github/stars/SwanHubX/triotune"></a>
</p>


## 👋 项目简介

Triotune 提供 Python 训练器和命令行配方，支持模型微调、偏好优化、在线强化学习、蒸馏和工具调用型 Agent。你可以使用自己的数据、奖励函数和工具，由 Triotune 准备数据并组织训练流程。PyTRIO 在远端执行模型采样、优化和 checkpoint 存储，因此训练无需本地 GPU。

Triotune 还支持供 Codex、Claude Code 和其他兼容助手使用的 Agent Skill。请参阅 [SKILL](./skill/README.md)，了解任务路由、数据准备、训练、推理和评测流程。

- **微调与蒸馏。** 使用监督微调（SFT）、直接偏好优化（DPO）或在线策略蒸馏（OPD）训练模型。
- **基于奖励优化。** 使用自定义奖励函数运行 PPO、GRPO 等 PPO 系列算法。
- **训练工具调用型 Agent。** 定义任务、工具和评分器，组织 AgentRL 多轮交互训练。
- **重叠采样与更新。** 利用 PyTRIO SDK 的异步接口，PPO 系列和 AgentRL 流程可在更新当前批次时预取下一批 rollout，减少等待，同时保持优化器更新有序。
- **评测与保存运行产物。** 执行推理和评测、查看指标，并保存训练 checkpoint 或 sampler 权重。

![Triotune architecture](./assets/triotune-architecture.png)

## 📰 项目动态

- **0.1.9，2026-12-30** 新增 triotune weights 命令，支持下载 PyTRIO checkpoint、合并 LoRA adapter，并将模型发布到 Hugging Face 或 ModelScope；新增基于采样 token 的在线策略蒸馏（OPSD）、Weights & Biases 指标上报和 Triotune Agent Skill，并支持 SwanLab 0.10.1 及以上版本。[发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.9)
- **0.1.8，2026-12-22** 新增原生图像 SFT，支持自动识别图像、共享 processor 解析、预处理输入与图文混合批次，并提供 Qwen4 原生多轮 SFT 模板；兼容 PyTRIO 0.2.13，统一多模态 loss、评分与 token 计量，完善服务限额、采样预算和超时校验。[发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.8)
- **0.1.7，2026-12-17** 新增单步训练 token 数展示、默认导出最终 sampler 权重，以及通过 Python API 和 CLI 控制 tokenizer 远程自定义代码；改进 PPO 尾批训练、版本化运行产物与检查点续训，并支持从渲染后的协议发现原生工具。[发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.7)
- **0.1.6，2026-12-16** 新增 GSM8K 和 MMLU 基准评测套件、独立配置 PyTRIO 资源名称的能力，以及按数据集轮数控制训练的功能。 [发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.6)
- **0.1.5，2026-12-11** 新增 RL 和 AgentRL 训练、推理与评测命令，支持 PPO 和 AgentRL 的异步 rollout 调度、TensorBoard 报告，以及从采样权重启动训练。 [发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.5)
- **0.1.4，2026-12-07** 新增 SFT CLI 和 Python 3.10 支持，并加入 ReViSQL、WebShop OPD、采样 checkpoint 和 GiGPO 示例。 [发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.4)
- **0.1.3，2026-10-27** 新增多轮 AgentRL、工具执行、轨迹对齐和 OpenAI 集成。 [发布说明](https://github.com/SwanHubX/triotune/releases/tag/v0.1.3)

[版本历史](https://github.com/SwanHubX/triotune/releases)

## 🔑 主要功能

- **微调与蒸馏。** 使用 [SFT](./examples/sft/README.md)、[DPO](./examples/dpo/README.md)、[OPD](./examples/opd/README.md) 或 [OPSD](./examples/opsd/README.md) 训练模型。
- **基于奖励的强化学习。** 运行 [PPO](./examples/ppo/README.md)、[GRPO](./examples/grpo/README.md)、[GiGPO](./examples/gigpo/README.md)，或 [CISPO ReViSQL 示例](./examples/agent/revisql/README.md)。PPO 系列还提供 Dr.GRPO、LitePPO、RLOO、REINFORCE、带 baseline 的 REINFORCE、GSPO、SAPO 和 DAPO 等预设，详见 [PPO 系列算法指南](./docs/source_cn/algorithms/ppo-family.md)。
- **工具调用型 Agent。** 通过 [Calculator](./examples/agent/calculator/README.md)、[ReViSQL](./examples/agent/revisql/README.md) 和 [WebShop](./examples/agent/webshop-tcod/README.md) AgentRL 工作流进行多轮工具交互，并根据任务结果评分。
- **训练指标可观测。** 支持使用 [SwanLab](https://swanlab.cn/)、[TensorBoard](https://www.tensorflow.org/tensorboard) 和 [Weights & Biases](https://wandb.ai/site) 查看训练指标。
- **异步 rollout。** PPO 系列和 AgentRL 流程可以在更新当前批次时预取下一批。固定策略快照和策略年龄限制控制预取范围，优化器更新仍按顺序执行。
- **使用 Agent Skill。** 打开 [SKILL](./skill/README.md)，让 AI 助手准备 Triotune 数据、编写 CLI 配置，并构建训练或评测流程。

## 📦 环境安装

### 安装

```bash
pip install triotune
trio login
```

第一次使用 pytrio 的话需要在命令行中写入 API Key，在[控制台](https://pytrio.com/dashboard)获取 API Key ，并且通过环境变量注入 API Key：export PYTRIO_API_KEY="YOUR_API_KEY"，详见[环境变量配置](https://docs.pytrio.com/api/configuration)。

### 从源码安装

要运行仓库自带的配方和示例，请先[安装 uv](https://docs.astral.sh/uv/getting-started/installation/)，再按以下步骤配置源码环境。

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
| PyTRIO | ≥ 0.2.9 | 0.2.12 | CI 单独验证 0.2.9、0.2.10、0.2.11、0.2.12、0.2.13 |
| datasets | 5.0.1 | 5.0.1 | 用于加载 Hugging Face 数据集。 |
| modelscope-hub | ≥ 0.4.2, < 0.5 | 0.4.5 | 用于加载 ModelScope 数据集。 |
| NumPy | Python 3.10 对应 2.2.6<br>Python 3.11 对应 2.4.2<br>Python 3.12+ 对应 2.5.3 | 按 Python 版本选择 | 安装时自动选择对应版本。 |
| PyYAML | 6.0.3 | 6.0.3 | 用于读取 YAML 配方。 |
| SwanLab | ≥ 0.10.1 | 锁定版本为 0.10.7 | CI 验证最低支持版本和最新稳定版本的日志兼容性。 |
| PyTorch | ≥ 2.3，可选 | 锁定版本为 2.14.1 | 通过 PPO 或 DPO 可选依赖安装，用于本地计算损失。 |

TensorBoard、OpenAI 集成和 ReViSQL 环境各有对应的可选依赖。 [安装与可选依赖](./docs/source_cn/get-started/installation.md)

PyTRIO 0.2.12 起，创建服务会话、TrainingRun、Train checkpoint 和 sampler 权重时可以设置 display_name 与 description，便于在 PyTRIO 中识别资源。

### 支持的模型


| 模型 | 模型 ID | 上下文长度 | 架构 | 输入类型 |
| --- | --- | --- | --- | --- |
| Qwen/Qwen3.5-4B | Qwen/Qwen3.5-4B | 64k | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen/Qwen3.5-4B(256k) | Qwen/Qwen3.5-4B:peft:256k | 256k | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen/Qwen3.8-27B | Qwen/Qwen3.8-27B | 64k | Dense | 📖 文本/ 🖼️ 图像 |
| Qwen4-35B-A3B | Qwen/Qwen4-35B-A3B | 64k | MoE | 📖 文本/ 🖼️ 图像 |



## 🚀 快速开始

下面的示例通过 LoRA 对 Qwen/Qwen3.5-4B 做一次监督微调（SFT）更新。请按安装方式选择命令，训练会提交到 PyTRIO 服务。

### 命令行

下载[样本数据](./examples/sft/samples/tiny_prompt_completion.jsonl)，将其保存到当前工作目录并命名为 triotune-demo.jsonl，即可运行 SFT。

使用下面命令启动 sft 训练，然后对于更加详细的配置信息，可以放在单独的 config 文件中。

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 3 \
  --output-format json
```

训练结果将写入 output/sft/，并在 sampler_checkpoint_path 中返回采样 URI。可以用该 URI 加载训练后的权重进行[推理](#-推理)。

### 使用 Python

如果训练数据由应用代码提供，可以直接调用训练器。将下方代码保存为 train_sft.py，并在已安装 Triotune 的 Python 环境中运行。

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

针对更加复杂的强化学习、agent 训练，Python API 也支持自定义奖励函数和工具工作流，详细可以见👉 [Python API 指南](./docs/source_cn/interfaces/python-api.md)

## 🔧 训练

本节命令均在源码仓库根目录运行。

### 监督微调

登录 PyTRIO 后，使用仓库自带的三条提示词与目标回复样本，对 Qwen3.5-4B 做一次 LoRA 更新。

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

如果要换成自己的数据，可将 --train-dataset 指向本地 JSONL 文件、Hugging Face 数据集 ID，或加上 ms:: 前缀的 ModelScope 数据集 ID，如果想知道数据集如何构建，可以参考[数据集指南](./docs/source_cn/guides/datasets.md) 。

SFT 会自动识别图片输入。CLI 命令为 triotune sft --config examples/vision/sft.yaml；Python 用法见[图像 SFT 示例](./examples/vision/README.md)。

训练正常完成后，Train 默认保存一次最终权重和优化器状态。checkpoint.save_every: 0 表示关闭周期保存，设为正整数才会在训练中每隔指定步数保存。

用 --sampler-enabled true 开启 sampler 权重导出，再用 --sampler-save-steps 0 只在训练成功结束时导出一次。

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

直接使用 PyTRIO Python SDK 创建训练客户端时，可为对应的 TrainingRun 设置显示名称和描述。下面的 service 使用方式也适用于其他 PyTRIO 训练流程。

```python
import pytrio

service = pytrio.ServiceClient()
training_client = service.create_lora_training_client(
    "Qwen/Qwen3.5-4B",
    display_name="gsm8k-sft",
    description="GSM8K supervised fine-tuning",
)
```

使用 PyTRIO 0.2.12 或更高版本时，`sft`、`rl train` 和 `agent train` 均可单独设置服务会话、TrainingRun、Train checkpoint 和 sampler 权重的名称与描述。下面的命令给会话和训练任务分别命名，并在保存时展开步数。[资源配置和默认名称](./docs/source_cn/interfaces/configuration.md)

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

### 强化学习

先按 GRPO 教程[准备 GRPO 数据和奖励函数](./docs/source_cn/tutorials/grpo-gsm8k.md#准备数据)。下面的命令对一道题采样四个回答，使用教程中的评分函数比对方框内的答案，并执行一次更新。 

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

### Agent 强化学习

[Calculator 示例](./docs/source_cn/services/agentrl/index.md#可运行示例)对每个任务采样两个回合。自带的工作流会执行计算器调用，把工具结果反馈给模型，再对完成的回合评分。

```bash
uv sync --locked --extra ppo
PYTHONPATH=. uv run --extra ppo triotune agent train \
  --config examples/agent/calculator/async_cli.yaml \
  --set checkpoint.sampler.enabled=true
```

配方默认开启异步 rollout 预取。在配置中设置 agent.async_rollouts=false，即可在每次策略更新前先采集该批数据。[Calculator 教程](./docs/source_cn/services/agentrl/index.md#可运行示例)

- **[WebShop](./examples/agent/webshop-tcod/README.md)** 涵盖购物 Agent、GRPO 教师模型训练和 Agent OPD。 
- **[GiGPO](./examples/gigpo/README.md)** 使用 GiGPO 算法在 WebShop 环境中按组隔离计算优势。 
- **[ReViSQL](./examples/agent/revisql/README.md)** Text2SQl 案例：使用实际执行结果作为奖励，训练和评测 Text-to-SQL Agent。 

### 支持的算法


| 算法 | 训练命令 | 示例 |
| --- | --- | --- |
| [监督微调（SFT）](./docs/source_cn/algorithms/sft.md) | triotune sft | ✅ |
| [PPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm ppo | ✅ |
| [GRPO](./docs/source_cn/algorithms/grpo.md) | triotune rl train --algorithm grpo | ✅ |
| [Dr.GRPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm drgrpo | ✅ |
| [LitePPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm liteppo | — |
| [RLOO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm rloo | — |
| [REINFORCE](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm reinforce | — |
| [带 baseline 的 REINFORCE](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm reinforce_baseline | — |
| [GSPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm gspo | ✅ |
| [SAPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm sapo | — |
| [CISPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm cispo | ✅ |
| [DAPO](./docs/source_cn/algorithms/ppo-family.md) | triotune rl train --algorithm dapo | — |
| [直接偏好优化（DPO）](./docs/source_cn/algorithms/dpo.md) | triotune rl train --algorithm dpo | ✅ |
| [在线策略蒸馏（OPD）](./docs/source_cn/algorithms/opd.md) | triotune rl train --algorithm opd | ✅ |
| [在线策略采样蒸馏（OPSD）](./docs/source_cn/algorithms/opsd.md) | triotune rl train --algorithm opsd | ✅ |
| [AgentRL](./docs/source_cn/services/agentrl/index.md) | triotune agent train | ✅ |
| [GiGPO](./examples/gigpo/README.md) | bash examples/gigpo/scripts/run-gigpo-webshop.sh | ✅ |

### 非训练功能

| 功能 | 命令 | 示例 |
| --- | --- | --- |
| [Agent probe](./docs/source_cn/interfaces/cli.md#agent-probe检查-tokenizer-与-workflow) | triotune agent probe | ✅ |
| [推理](./docs/source_cn/interfaces/cli.md#文本推理与无评分-agent-运行) | triotune infer | ✅ |
| [评测](./docs/source_cn/interfaces/cli.md#eval文本与-agent-评估) | triotune eval | ✅ |

## 🧩 异步训练原理流程图

![Triotune 与 PyTRIO 的数据流，以及同步和异步 rollout 调度的时间线](./assets/training-flow.svg)

- **训练与采样。** Triotune 使用策略快照在 PyTRIO 中采样，再将准备好的批次提交给训练客户端。Agent 工作流也可以调用工具，在构建训练轨迹前对整个回合评分。
- **同步 rollout。** 先采集并评分一个批次，再更新策略，随后使用更新后的权重采集下一批。
- **异步 rollout。** PPO 系列训练可以在更新当前批次的同时，从固定的策略快照预取下一批。预取受容量和策略版本落后程度限制，优化器更新仍按顺序执行。

相关资料👇：
- [PPO rollout 调度](./docs/source_cn/algorithms/ppo-family.md#可选的异步-rollout) 
- [Agent rollout 调度](./docs/source_cn/services/agentrl/rewards-and-trajectories.md#异步-rollout-调度)

## 💬 推理

在源码仓库根目录运行以下命令，用基础模型生成一条回答。

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

要使用训练后的 sampler 权重，将变量设为训练返回的采样 URI，并指定与训练时相同的基础模型。

```bash
SAMPLER_CHECKPOINT="trio://replace-with-your-sampler-uri"

uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint "$SAMPLER_CHECKPOINT" \
  --prompt "What is 7 + 5?" \
  --max-tokens 64
```

单条推理将结果以 JSONL 写入标准输出，生成文本位于 generations[0].text。批量推理接受每行包含提示词或对话消息的 JSONL 文件。下面的示例复用仓库自带的文本样本。

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --output-dir output/infer/demo
```

要运行不评分的 Agent 回合，将任务类型设为 agent，并提供任务数据和工作流。CLI 会记录工具交互和生成的回答，具体可见👉 [推理 CLI 与 Agent 示例](./docs/source_cn/interfaces/cli.md#文本推理与无评分-agent-运行)

通过 PyTRIO Python SDK 创建服务客户端时，可以为它创建的会话设置显示名称和描述。会话在客户端发起相应请求时创建。

```python
import pytrio

service = pytrio.ServiceClient(
    display_name="calculator-demo",
    description="计算器 Agent 推理",
)
sampling_client = service.create_sampling_client("Qwen/Qwen3.5-4B")
```

## 🎁 Checkpoint

使用 release 命令下载 PyTRIO checkpoint，将 LoRA 权重合并到基座模型，再把合并后的模型上传到 Hugging Face Hub。下载需要设置 PYTRIO_API_KEY，上传需要设置对目标仓库有写入权限的 HF_TOKEN。将示例中的 checkpoint ID 和仓库名替换为自己的值，并使用训练时的基座模型。

```bash
uv run --extra weights triotune weights release \
  --checkpoint-id ckpt_example --base-model Qwen/Qwen3.5-4B \
  --artifact merged --hub huggingface \
  --repo-id namespace/my-model --output-dir ./release
```

命令会在本地保留合并后的模型，默认上传到私有仓库。

## 📊 评测

| 评测对象 | 评分方式 |
| --- | --- |
| 数学推理 | 使用内置的 GSM8K 等评测，在官方测试集上评分。 |
| 自定义文本数据 | 每条数据提供提示词和参考答案，选择精确匹配或自定义评测器。 |
| 能调用工具的 Agent | 提供任务数据和带评分器的工作流，查看任务成功率和 pass@k。 |


```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k \
  --max-examples 10 \
  --output-dir output/eval/gsm8k-10
```

用自定义提示词与目标回复样本运行精确匹配评测。每条数据的 completion 字段作为参考答案。

```bash
uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --dataset-split test \
  --evaluator exact_match \
  --reference-key completion \
  --output-dir output/eval/exact-match
```

- metrics.json： 保存汇总指标；
- predictions.jsonl 保存逐条结果

评测训练后的权重时，沿用推理示例中的 checkpoint 参数。每次运行请选择新的输出目录。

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

## 📖 SKILLs

当 AI 助手需要准备数据，或编写 Triotune 训练、推理和评测流程时，可以使用 [SKILL](./skill/README.md)。它会根据任务选择对应的算法说明，并介绍如何使用仓库中的 Skill 文件。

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
## 📚 文档

| 主题 | 指南或教程 |
| --- | --- |
| 环境与安装 | [安装与兼容性](./docs/source_cn/get-started/installation.md) |
| 首次文本训练 | [SFT 快速开始](./docs/source_cn/get-started/quickstart.md)，[在 GSM8K 上训练 GRPO](./docs/source_cn/tutorials/grpo-gsm8k.md) |
| 偏好学习与蒸馏 | [DPO 教程](./docs/source_cn/tutorials/dpo-preference-training.md)，[OPD 教程](./docs/source_cn/tutorials/opd-distillation.md) |
| 能调用工具的 Agent | [Calculator 教程](./docs/source_cn/services/agentrl/index.md#可运行示例)，[奖励与轨迹](./docs/source_cn/services/agentrl/rewards-and-trajectories.md)，[OpenAI 集成](./docs/source_cn/services/agentrl/openai-integration.md) |
| 命令、配置与自定义数据 | [CLI](./docs/source_cn/interfaces/cli.md)，[配置指南](./docs/source_cn/interfaces/configuration.md)，[数据集格式](./docs/source_cn/guides/datasets.md#支持的数据集格式) |
| SDK 与集成 | [Python API](./docs/source_cn/interfaces/python-api.md) |
| 查看与恢复运行 | [评测](./docs/source_cn/guides/training-and-evaluation.md)，[运行产物与指标](./docs/source_cn/guides/logging-and-metrics.md)，[Checkpoint 与恢复](./docs/source_cn/guides/checkpoint-resume.md)，[问题排查](./docs/source_cn/how-to/debug-common-errors.md) |

## 许可证

Triotune 使用 [MIT 许可证](https://opensource.org/license/mit/)。模型和数据集遵循各自的许可证，使用前请查阅对应资源页面。

