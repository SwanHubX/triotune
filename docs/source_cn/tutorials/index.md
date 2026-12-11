# 训练实践指南

[English](../../source_en/tutorials/index.md) · [文档目录](../index.md)

先完成一次小规模训练，再用同一份测试集比较基础模型与导出的 checkpoint。训练教程同时提供 CLI 和 Python 入口。第一次练习可以先选其中一种，然后用另一种对照命令行参数和代码中的配置。

## 准备环境并完成 SFT

登录 PyTRIO，确认账号能用目标模型训练和采样。用仓库自带数据完成一次 SFT 更新，找到 sampler URI，再用它生成回答。跑通后，试着换成自己的 prompt/completion 样本和单独的验证文件。[安装与登录](../get-started/installation.md) · [SFT 快速开始](../get-started/quickstart.md) · [用自己的数据训练](../guides/datasets.md#用自己的数据训练) · [用 Python 训练 SFT](../interfaces/python-api.md#用应用中的数据训练)

## 体验不同的训练信号

每项练习从配方指定的基础模型开始。先用小样本观察训练信号来自哪里。

- **GRPO** 从问题和奖励函数开始。查看同一道题的多条回答如何打分，以及组内分数差异如何驱动更新。[GRPO 练习](grpo-gsm8k.md)
- **DPO** 从同一 prompt 的两个偏好回答开始。在单独的验证对上读取偏好准确率与奖励差值。[DPO 练习](dpo-preference-training.md)
- **Prompt OPD** 从 prompt 和固定教师开始。跟踪教师如何给学生采样的 token 打分，并找到学生导出的权重。[OPD 练习](opd-distillation.md)

## 比较基础模型和训练后的权重

将 TRIOTUNE_EVAL_SAMPLER 设置为某次已完成训练导出的 sampler URI，并使用同一次训练的基础模型。下面两次评测都取官方 GSM8K 测试集的前十条，并使用相同的 token 上限和随机种子。如果训练数据与 GSM8K 测试集重叠，使用自己留出的测试集。评测指南提供了本地文件示例。[准备独立的测试文件](../guides/training-and-evaluation.md#文本评测)

~~~bash
export TRIOTUNE_EVAL_SAMPLER='trio://YOUR_SAMPLER_URI'

uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --max-examples 10 --max-tokens 256 --seed 42 \
  --output-dir output/model-comparison/base

uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --checkpoint "$TRIOTUNE_EVAL_SAMPLER" \
  --max-examples 10 --max-tokens 256 --seed 42 \
  --output-dir output/model-comparison/trained
~~~

先在两份 metrics.json 中查看 accuracy 和 parse_failures，再到 predictions.jsonl 中找出哪些回答发生了变化、哪些可以解析出结果。重复练习时指定新的输出目录。一步训练与十条评测数据足够检查流程。正式衡量效果时使用更大的独立测试集。[读取评测产物](../guides/logging-and-metrics.md#评测运行)

## 将练习扩展到工具调用

运行 Calculator 工作流，查看一次实际工具调用，再按每个任务多次尝试的方式评测。通过这个练习，可以看到 Agent 的任务字段、工具输出和 episode 奖励如何进入训练流程。[Calculator 训练](../services/agentrl/index.md#可运行示例) · [Agent 评测](../guides/training-and-evaluation.md#agent-评测)
