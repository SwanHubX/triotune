# Triotune 文档

[English](../source_en/index.md)

Triotune 通过 PyTRIO 训练文本模型和使用工具的 Agent。先用仓库的小样本完成一次训练，再用导出的 checkpoint 生成一条回答。跑通后，可以换成自己的数据，或在 Python 应用中直接创建训练器。

## 跑通第一次训练

先按[安装与登录指南](./get-started/installation.md)准备环境并确认模型权限。然后通过 [SFT 快速开始](./get-started/quickstart.md)完成一次更新并用导出权重生成回答，或继续阅读介绍 GRPO、DPO、OPD 和模型对比的[训练实践指南](./tutorials/index.md)。

## 用自己的数据训练

根据手头已有的信号选择训练方式。评估时，使用与训练数据分开的验证集或测试集。

| 手头有什么 | 从哪里开始 |
| --- | --- |
| 示例输入和希望模型给出的回答 | 用 SFT，将样本写成 JSONL，并准备少量验证样本。[用自己的数据训练](./guides/datasets.md#用自己的数据训练) |
| 问题和能为生成答案打分的函数 | 从 [GRPO 教程](./tutorials/grpo-gsm8k.md)开始；需要更换奖励或更新方式时，再比较 [PPO 系列预设](./algorithms/ppo-family.md)。 |
| 同一输入的两个回答，以及更喜欢哪一个 | 用 DPO。[偏好训练](./tutorials/dpo-preference-training.md) |
| prompt 和能逐 token 给学生回答打分的教师模型 | 用在线蒸馏（OPD）。[OPD 教程](./tutorials/opd-distillation.md) |
| 需要调用工具的任务，以及能评价整次执行的评分器 | 先运行 Calculator 案例，看工具、奖励和训练数据如何衔接。[AgentRL 入门](./services/agentrl/index.md#可运行示例) |

先跑少量更新，并按[配置指南](./interfaces/configuration.md)检查生效参数。增加训练规模前，再用[运行产物指南](./guides/logging-and-metrics.md)检查日志和验证指标。

## 生成、评测与 API 接入

想看模型回答时运行推理。想量化效果时，为文本样本提供参考答案，或为 Agent workflow 提供评分器。评测指南中有可复制的示例，也说明应该打开哪些文件看结果。[评测文本和 Agent](./guides/training-and-evaluation.md)

要把训练接入应用，可以先阅读 [Python API 指南](./interfaces/python-api.md)。如果应用已有 OpenAI 兼容服务，可按 [OpenAI 接入指南](./services/agentrl/openai-integration.md)复用客户端调用工具，或用单独的工作流接入 PyTRIO 训练快照。

## 使用时查阅

- 在 [CLI 参考](./interfaces/cli.md)中查命令参数，在[配置指南](./interfaces/configuration.md)中了解参数覆盖行为。
- 查文件格式、列映射以及 Hugging Face 或 ModelScope 数据来源。[数据集指南](./guides/datasets.md)
- 在[算法指南](./algorithms/index.md)中了解算法原理，并在[案例目录](../../examples/README_CN.md)中查找可运行示例。
- 用[断点续训指南](./guides/checkpoint-resume.md)保存训练状态或恢复进度，用[学习率调度指南](./guides/learning-rate-schedules.md)调整学习率。
- 定位安装或运行错误。[常见问题排查](./how-to/debug-common-errors.md)
- 在[架构说明](./concepts/architecture.md)中了解客户端职责，再查看 [Agent 执行与训练数据指南](./services/agentrl/rewards-and-trajectories.md)了解轨迹如何进入训练更新。
- 查阅[包结构](../../triotune/README.md)、[训练器模块](../../triotune/trainer/README_CN.md)和 [AgentRL 模块](../../triotune/agentrl/README_CN.md)说明。本地验证命令见[训练脚本验收](../../tests/scripts/README.md)。
- 更新旧的 WebShop Agent OPD 运行或核对迁移行为。[Agent OPD 迁移说明](./services/agentrl/opd-migration.md)
