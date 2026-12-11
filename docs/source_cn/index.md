# Triotune 文档

[English](../source_en/index.md)

Triotune 通过 PyTRIO 训练文本模型和使用工具的 Agent。先用仓库的小样本完成一次训练，再用导出的 checkpoint 生成一条回答。跑通后，可以换成自己的数据，或在 Python 应用中直接创建训练器。

## 跑通第一次训练

准备 Python 环境，登录 PyTRIO，并确认服务中有你要使用的模型。快速开始会带你完成一次 SFT 更新，并用导出的权重生成回答。指南接着介绍 GRPO、DPO、OPD，以及如何比较基础模型与训练后的权重。[安装与登录](./get-started/installation.md) · [训练并生成回答](./get-started/quickstart.md) · [训练实践指南](./tutorials/index.md)

## 用自己的数据训练

根据手头已有的信号选择训练方式。评估时，使用与训练数据分开的验证集或测试集。

| 手头有什么 | 从哪里开始 |
| --- | --- |
| 示例输入和希望模型给出的回答 | 用 SFT，将样本写成 JSONL，并准备少量验证样本。[用自己的数据训练](./guides/datasets.md#用自己的数据训练) |
| 问题和能为生成答案打分的函数 | 先跑 GRPO。需要更换奖励或更新方式时，再查看其他 PPO 系列预设。[GRPO 教程](./tutorials/grpo-gsm8k.md) · [PPO 系列指南](./algorithms/ppo-family.md) |
| 同一输入的两个回答，以及更喜欢哪一个 | 用 DPO。[偏好训练](./tutorials/dpo-preference-training.md) |
| prompt 和能逐 token 给学生回答打分的教师模型 | 用在线蒸馏（OPD）。[OPD 教程](./tutorials/opd-distillation.md) |
| 需要调用工具的任务，以及能评价整次执行的评分器 | 先运行 Calculator 案例，看工具、奖励和训练数据如何衔接。[AgentRL 入门](./services/agentrl/index.md#可运行示例) |

先跑少量更新，核对生效配置和验证指标，再增加训练规模。[选择训练参数](./interfaces/configuration.md) · [读取指标和产物](./guides/logging-and-metrics.md)

## 生成、评测与 API 接入

想看模型回答时运行推理。想量化效果时，为文本样本提供参考答案，或为 Agent workflow 提供评分器。评测指南中有可复制的示例，也说明应该打开哪些文件看结果。[评测文本和 Agent](./guides/training-and-evaluation.md)

如果要把训练接入自己的应用，可以直接使用 Python API。已有 OpenAI 兼容服务的应用可以复用现有客户端调用工具，也可以通过单独的工作流接入 PyTRIO 训练快照。[Python 训练](./interfaces/python-api.md) · [OpenAI 接入](./services/agentrl/openai-integration.md)

## 使用时查阅

- 查命令参数及配置覆盖行为。[CLI 参考](./interfaces/cli.md) · [配置指南](./interfaces/configuration.md)
- 查文件格式、列映射以及 Hugging Face 或 ModelScope 数据来源。[数据集指南](./guides/datasets.md)
- 查各算法的工作原理和仓库配方。[算法指南](./algorithms/index.md) · [案例目录](../../examples/README_CN.md)
- 保存训练状态、恢复进度或设置学习率。[断点续训](./guides/checkpoint-resume.md) · [学习率调度](./guides/learning-rate-schedules.md)
- 定位安装或运行错误。[常见问题排查](./how-to/debug-common-errors.md)
- 了解客户端职责，以及轨迹如何进入训练更新。[架构](./concepts/architecture.md) · [Agent 执行与训练数据](./services/agentrl/rewards-and-trajectories.md)
- 查包结构、模块实现与本地验证命令。[包结构](../../triotune/README.md) · [训练器模块](../../triotune/trainer/README_CN.md) · [AgentRL 模块](../../triotune/agentrl/README_CN.md) · [训练脚本验收](../../tests/scripts/README.md)
- 更新旧的 WebShop Agent OPD 运行或核对迁移行为。[Agent OPD 迁移说明](./services/agentrl/opd-migration.md)
