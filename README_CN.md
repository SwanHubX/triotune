# Triotune

**基于 PyTRIO 的训练案例与训练器组件。**

Triotune 基于 PyTRIO 公共客户端 API，负责数据准备、奖励与优势计算、token 对齐和训练循环。PyTRIO 提供模型执行、分词、采样、优化和 checkpoint 存储。

<p align="center">
  <a href="README.md">English</a>
</p>

## 🗂️ 目录

- [项目简介](#-项目简介)
- [近期动态](#-近期动态)
- [开始使用](#-开始使用)
  - [安装](#-安装)
  - [快速开始](#-快速开始)
  - [SFT CLI](#-sft-cli)
  - [推理与评测 CLI](#推理与评测-cli)
- [数据集来源](docs/datasets_CN.md)
- [完整 CLI 用法与参数](docs/cli_CN.md)
- [支持能力](#-支持能力)
  - [算法](#-算法)
  - [案例](#-案例)
  - [模型](#-模型)
- [Python API](#-python-api)
- [Agent RL](#agent-rl)
- [数据契约](#-数据契约)
- [Token 用量指标](#token-用量指标)
- [文档](#文档)
- [仓库结构](#-仓库结构)
- [当前范围](#-当前范围)

## 👋 项目简介

提供四类基于 PyTRIO 的训练器：

- **PPO**：一个异步 trainer 支持 PPO、GRPO、RLOO、GSPO、SAPO、CISPO、DAPO 等预设。
- **DPO**：chosen/rejected 偏好对、可选的 reference policy 打分，以及通过 PyTRIO 提交的本地成对损失。
- **SFT**：纯文本监督微调，支持 prompt/completion mask，并提供异步训练路径。
- **OPD**：在线蒸馏，由学生模型采样 completion，再由固定教师模型提供 token 级分数。

在底层 PyTRIO 客户端支持的前提下，PPO、DPO 和 OPD 提供异步训练路径。公共工具统一处理文本、token ID 和聊天消息输入，以及 checkpoint 命名和 SwanLab 或 TensorBoard 指标记录。

`triotune.agentrl` 在 PPO trainer 上提供多轮智能体的工具执行、轨迹导出、评分和评估能力。

## 📰 近期动态

- **0.1.3 · 2026-10-27：** 多轮 Agent RL、工具执行、轨迹与奖励对齐、OpenAI 接入及中英文训练示例。
- **0.1.2 · 2026-10-19：** 修复包导出，将 PyPI 发行包名与 Python 导入名统一为 `triotune`，同步更新示例和文档。
- **0.1.1 · 2026-10-19：** 统一数据预处理，将发行包和源码目录重命名为 `triotune`，新增模块化 PPO、在策略蒸馏和 YAML 训练配置。
- **0.1.0 · 2026-10-12：** 以 `pytrio-cookbook` 名称首次发布到 [PyPI](https://pypi.org/project/triotune/)。

## 🚀 开始使用

### 📦 安装

- Python 3.10 或更高版本（`>=3.10`）
- 可用的 PyTRIO 训练服务，以及该案例所使用模型的访问权限

#### 运行环境

| 组件 | 支持范围 | 推荐版本 | 说明 |
| --- | --- | --- | --- |
| Python | >=3.10 | 3.12 | CI 覆盖 Python 3.10 至 3.14。 |
| PyTRIO | >=0.2.9,<0.3 | 0.2.11 | 明确测试 0.2.9、0.2.10 和 0.2.11。 |
| datasets | ==5.0.1 | 5.0.1 | 用于加载 Hugging Face 数据源。 |
| modelscope-hub | >=0.4.2,<0.5 | 0.4.5 | 下载通过 `ms::` 选择的标准 ModelScope 数据集仓库。 |
| NumPy | Python 3.10：2.2.6<br>Python 3.11：2.4.2<br>Python 3.12+：2.5.3 | 自动选择 | 按 Python 版本固定，以保持支持环境可复现。 |
| PyYAML | ==6.0.3 | 6.0.3 | YAML 配置文件所需依赖。 |
| PyTorch | >=2.3 | 2.14.1（锁定版本） | 可选；本地计算 DPO 或 PPO loss 时安装对应 extra。 |
| CUDA | 无需安装 | — | 模型执行和优化由 PyTRIO 服务完成。 |

安装发行包时会选择最新的兼容 PyTRIO 0.2.x（当前为 0.2.11）：

```bash
python -m pip install triotune
```

Triotune 支持 pytrio>=0.2.9,<0.3。如果环境中已有满足范围的旧版本，
pip 可能会保留它；需要同步升级时请显式执行：

```bash
python -m pip install --upgrade triotune pytrio
```

TensorBoard 指标记录通过可选依赖提供：

```bash
python -m pip install 'triotune[tensorboard]'
```

然后克隆仓库并创建由锁文件约束的完整环境：

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv python install 3.10
uv sync --locked --all-extras
uv run python -c "import triotune; print(triotune.__name__)"
```

### 📚 快速开始

通过 YAML 配置运行 GSM8K PPO 示例：

```bash
uv run python examples/ppo/gsm8k_ppo.py --config examples/ppo/gsm8k_ppo_args.yaml
```

reporting.report_to 可设为 swanlab、tensorboard 或 null。TensorBoard
事件保存在 reporting.log_dir 下，可用 tensorboard --logdir <日志目录> 查看。

### 🖥️ SFT CLI

SFT 命令支持 YAML/JSON 配置、纯命令行参数以及显式覆盖：

```bash
triotune sft --config config.yaml
triotune sft --config config.yaml --learning-rate 5e-5 --max-steps 200
triotune sft --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/train.jsonl \
  --train-dataset openai/gsm8k:main#500 \
  --lora-rank 8
```

无前缀远端 ID 默认使用 Hugging Face，ModelScope ID 使用 `ms::` 前缀。
训练/验证/测试角色及 `dataset_info.json` 注册见[数据集来源](docs/datasets_CN.md)。

### 推理与评测 CLI

`infer` 和 `eval` 使用 PyTRIO 基础模型或 sampler checkpoint。checkpoint
使用 `trio://` URI，并且仍需提供对应的基础模型 ID。训练恢复 manifest
只能用于训练命令。

```bash
triotune infer --base-model Qwen/Qwen3.5-4B --prompt "What is 2 + 2?"
triotune infer --base-model Qwen/Qwen3.5-4B --dataset prompts.jsonl \
  --dataset-split test --output-dir output/infer/run
triotune eval --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --output-dir output/eval/gsm8k
```

文本数据使用 `prompt`、`query` 或聊天格式的 `messages`。评测必须显式
指定 split 和字符串 reference 字段。通用数据可使用
`--evaluator exact_match --reference-key answer`。GSM8K adapter 固定使用
Hugging Face 的 `openai/gsm8k`、`main` 子集和官方 `test` split，并从
`####` 最终答案或 boxed 数字提取答案，同时报告解析失败数。

`infer` 默认把 JSONL 写到 stdout。`--output` 指定 JSONL 文件，
`--output-dir` 创建 `predictions.jsonl` 和运行 metadata。`eval` 使用
`--output-dir` 写入逐样本预测、指标、有效配置和 completed/failed 状态。
已存在的输出不会被覆盖。重复传入 `--omit-field` 可从落盘输入中移除指定字段。

Agent 模式使用 `--task-type agent`、任务数据集和 workflow factory。每行
包含稳定的 `task_id` 及 workflow 所需任务字段。`infer` 保存 episode，
不运行 scorer 或 trajectory exporter。`eval` 运行 workflow scorer，并汇总
task 与 pass@k 指标。这些命令只创建 sampling client，不构造 trainer 或 optimizer。
`triotune agent probe --base-model MODEL` 在本地检查 tokenizer template；
添加 `--live --dataset TASKS --workflow module:callable` 可执行有限的在线探测。

WebShop adapter 使用已准备的官方 eval split，并校验 goal_index 属于官方评测范围
[500, 1500)。仓库示例可导出任务行并运行：

```bash
python -m examples.gigpo.data_prepare \
  --config examples/gigpo/configs/gigpo-webshop-configs.yaml \
  --export-eval-tasks ../../../.cache/webshop-eval-tasks.jsonl
triotune eval --config examples/gigpo/configs/webshop-eval-cli.yaml
```

任务行包含稳定 task_id 和整数 goal_index。workflow 会校验固定环境 revision，
scorer 必须返回官方 task_score 字段。

可以直接通过 CLI 选择并命名 TensorBoard 实验：

```bash
uv run --extra tensorboard triotune sft \
  --config config.yaml \
  --report-to tensorboard \
  --run-name sft-10-step \
  --log-dir output/tensorboard \
  --logging-steps 10 \
  --record-histograms true
```


## 🔧 支持能力

### 🧠 算法

| 算法 | 文档 | 案例 | 论文 |
| --- | --- | --- | --- |
| **GRPO** | [📖 文档](./docs/algorithms/grpo_series_CN.md) | [🔧 案例](./examples/grpo) | [📄 论文](https://arxiv.org/abs/2402.03300) |
| **PPO** | [📖 文档](./docs/algorithms/ppo_series_CN.md) | [🔧 案例](./examples/ppo) | [📄 论文](https://arxiv.org/abs/1707.06347) |
| **DPO** | [📖 文档](./docs/algorithms/dpo_CN.md) | [🔧 案例](./examples/dpo) | [📄 论文](https://arxiv.org/abs/2305.18290) |
| **OPD** | [📖 文档](./docs/algorithms/opd_CN.md) | [🔧 案例](./examples/opd) | [📄 论文](https://arxiv.org/abs/2601.18734) |
| **SFT** | [📖 文档](./docs/algorithms/sft_CN.md) | [🔧 案例](./examples/sft) |  |

### 📕 案例

除上表中的 GSM8K 算法案例外，仓库还提供以下完整的智能体与环境训练流程：

| 案例 | 主要内容 | 入口 |
| --- | --- | --- |
| **Calculator Agent** | 多轮工具调用 AgentRL 训练、奖励设计与评估 | [📁 目录](./examples/agent/calculator) · [🚀 训练入口](./examples/agent/calculator/train.py) |
| **WebShop TCOD** | WebShop 环境与评估、GRPO 教师训练、标准 OPD、TCOD-F2B 和 TCOD-B2F | [📖 指南](./examples/agent/webshop-tcod/README.md) |
| **WebShop GiGPO** | 使用组内隔离优势和 reference KL 的 WebShop GiGPO 训练 | [📖 指南](./examples/gigpo/README.md) |
| **ReViSQL AgentRL** | Text-to-SQL CISPO/GRPO 训练、执行奖励、VeriEQL 奖励塑形与 SC-16 评估 | [📖 指南](./examples/agent/revisql/README.md) · [🚀 训练入口](./examples/agent/revisql/train.py) |

### 📖 模型

PyTRIO 当前支持以下模型：

- Qwen/Qwen3.5-4B
- Qwen/Qwen3.8-27B

## 🐍 Python API

最简 GRPO 训练流程会使用默认配置，为每个 prompt 采样 4 个回复：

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

安装 `ppo` 扩展并配置 PyTRIO 凭据。定义工具和 episode 奖励，再用 GRPO 训练：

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

评估和自定义 workflow 见 [AgentRL 说明](docs/agenrl/README_CN.md)。

## 🧩 数据契约

训练器支持以下基础输入：

- 字符串；
- 非空 token ID 列表；
- 非空的 `{role, content}` 聊天消息列表。

各算法的字段要求如下：

- **GRPO：** `messages` 和由 reward 函数使用的字符串 `answer`；
- **DPO：** 共享的 `messages`，以及 `chosen`、`rejected` 回复；
- **SFT：** `text`、`messages`、`prompt`/`completion`，或预分词的 `input_ids`（可选 `labels`）；
- **OPD：** prompt 行，教师会对学生采样的 completion 打分。

字段校验规则和完整 JSONL 示例见 [训练器说明](triotune/trainer/README_CN.md)。

## Token 用量指标

[PyTRIO](https://pytrio.com/dashboard) 记录 training、prefill 和 sampler token。Triotune 通过所选日志后端记录对应数量及累计值，采样优先使用 PyTRIO 返回的计数，训练按实际提交的计算请求累计。

本地回退计数、失败或重试请求可能造成偏差，最终以 PyTRIO 服务端记录为准。

## 文档

- [WebShop AgentRL 训练教程](https://zhuanlan.zhihu.com/p/2105967931184116262)
- [WebShop GiGPO 训练教程](https://zhuanlan.zhihu.com/p/2099569957122196987)

## 🗃 仓库结构

```text
triotune/
├── api/           # 公共配置与 client 契约
├── agentrl/       # 智能体执行、轨迹与训练循环
├── dataset/       # 共享数据校验与分词
├── trainer/       # 算法 trainer 与组件
└── utils/         # 公共运行时工具
```

## 🎯 当前范围

Triotune 聚焦于基于 PyTRIO 的纯文本训练。自定义模型模块需先适配 PyTRIO 公共客户端契约，再使用训练器接口。Web UI、Megatron 集成、多模态训练和通用插件注册系统不在当前支持范围内。
