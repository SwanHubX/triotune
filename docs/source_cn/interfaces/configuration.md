# 配置指南

[English](../../source_en/interfaces/configuration.md) · [文档目录](../index.md)

Triotune 支持通过 SFT CLI、RL/Agent CLI 或 Python 配置对象设置训练参数。本指南说明如何选择入口以及覆盖顺序。[CLI 使用指南](./cli.md)列出各命令的具体参数；算法页面解释会改变训练行为的字段。

## 选择配置入口

| 使用场景 | 配置入口 |
| --- | --- |
| SFT 命令行训练 | 使用 triotune sft 加载 YAML 或 JSON；命令行中显式提供的参数覆盖对应字段。 |
| PPO 系列、DPO 或 prompt OPD | 使用 triotune rl train 加载 YAML，或在 Python 中构造 PPOConfig、DPOConfig、OPDConfig。 |
| AgentRL 训练 | 使用 triotune agent train 加载 YAML，或在 Python 中组合 AgentConfig 和 trainer 对象。 |
| 推理与评测 | 使用 CLI 配置文件或直接传入命令行参数；这些命令不会构造 trainer 或 optimizer。 |

## 参数覆盖顺序

RL 和 Agent 训练先加载配置文件，再按顺序应用重复的 `--set key=value`，最后应用显式 CLI 参数。省略的命令行参数不会覆盖配置文件。SFT 使用独立的解析方式：命令行中显式提供的参数覆盖 YAML 或 JSON，未提供的参数保留配置值。

启动远端训练前，可以用 `--print-config` 检查最终生效的设置。CLI 使用指南会说明哪些子命令支持该选项，以及它会跳过哪些初始化步骤。

## 保存并预览配方

准备好训练和验证 JSONL 后，将以下 YAML 保存为仓库根目录下的 sft-demo.yaml。配置文件里的相对路径从该目录算起。[创建示例数据](../guides/datasets.md#用自己的数据训练)

```yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
data:
  train_dataset: [./data/triotune-demo/train.jsonl]
  valid_dataset: [./data/triotune-demo/valid.jsonl]
  max_length: 256
  completion_only_loss: true
training:
  batch_size: 2
  max_steps: 1
  seed: 42
optimizer:
  learning_rate: 0.0001
evaluation:
  before_train: false
  after_train: true
checkpoint:
  sampler:
    enabled: true
    save_every: 0
```

先预览一次参数覆盖。该命令输出生效配置，在加载数据或初始化客户端前退出。

```bash
uv run triotune sft --config sft-demo.yaml --learning-rate 5e-5 --print-config
```

确认 optimizer.learning_rate 为 0.00005，training.max_steps 为 1。去掉预览参数，即可按当前设置训练。如果要使用 YAML 中的学习率，再去掉命令行的学习率参数。

| 设置 | 如何使用 |
| --- | --- |
| model.name 和 model.lora_rank | 选择 PyTRIO 服务中可用的模型和 LoRA rank。 |
| training.batch_size 和 training.max_steps | 设置每批样本数及更新上限。两条样本组成一批，这次 SFT 会更新一步。 |
| data.max_length 和 data.completion_only_loss | 限制序列长度并监督 completion。如果截断后没有监督 token，可缩短 prompt 或提高长度上限。 |
| optimizer.learning_rate | 控制参数更新的幅度。比较两个值时，可固定数据和验证条件。 |
| evaluation.after_train | 训练结束后用独立的验证文件运行一次验证。 |
| checkpoint.sampler | 开启导出且保存间隔为零时，在训练正常结束后保存用于推理的 sampler 权重。 |
| checkpoint.resume_from | 从本地 manifest 或 PyTRIO Train checkpoint URI 恢复。Train URI 恢复优化器，并根据 URI 和 batch size 推算 step/数据位置。 |
| checkpoint.weights_from | 需要 PyTRIO >=0.2.12。使用 `trio://` sampler 权重 URI 初始化新的训练 client。优化器和运行状态从零开始，不能与 checkpoint.resume_from 同时使用。 |

要查询某个命令的完整参数和默认值，结合命令帮助与配方的生效配置一起看。[CLI 参考](./cli.md) · [权重导出与续训状态](../guides/checkpoint-resume.md)

## Python 配置

PPO 系列支持两种主要方式：

- 使用 PPOConfig.for_algorithm("grpo", ...)，先加载算法预设，再按需覆盖字段。
- 使用 PPOConfig(...) 提供完整配置。此时通过 actor、critic 等模块字段明确选择行为；不要假设配方 YAML 中的 algorithm 选择器会自动生效。

DPO 和 OPD 使用各自的配置类。算法行为相关字段见 [PPO 系列选择](../algorithms/ppo-family.md)、[DPO](../algorithms/dpo.md)和 [OPD](../algorithms/opd.md)。

## 配置路径

CLI 加载配置文件时，本地数据和输出路径相对于该配置文件解析。Hub 数据集 ID 由所选 provider 解析，不应写成本地相对路径。数据源语法和 provider 选择见[数据集指南](../guides/datasets.md)。

## 按任务查找配置

| 想调整什么 | 从哪里查起 |
| --- | --- |
| 哪些 token 参与 SFT 损失计算 | 查看监督 mask 和截断设置。[SFT 指南](../algorithms/sft.md) |
| PPO 系列如何把奖励转换为优势 | 选定预设后检查 critic 和奖励归一化。沿用已有的完整 PPO 配置可能覆盖 GRPO 预设。[PPO 系列配置](../algorithms/ppo-family.md#两种配置方式不要混用) |
| DPO 如何给偏好对打分 | 查看参考模型和偏好目标。[DPO 指南](../algorithms/dpo.md#reference-与偏好目标) |
| OPD 如何给学生回答打分 | 查看教师模型和蒸馏目标。[OPD 指南](../algorithms/opd.md#teacher-与蒸馏目标) |
| 哪些样本进入训练和验证 | 查看数据源角色、split、列映射和样本上限。[数据集指南](../guides/datasets.md) |
| 何时保存进度或调整学习率 | 核对步数单位及续训行为。[断点续训](../guides/checkpoint-resume.md) · [学习率调度](../guides/learning-rate-schedules.md) |

查看 CLI 参数时先指定算法。例如，同一个训练命令也接受 GRPO 和 OPD 配方，指定 DPO 后，帮助输出会列出偏好训练参数。

```bash
uv run triotune rl train --algorithm dpo --help
```

使用 Python 时，可从公开配置类查找支持的字段和默认值。示例 YAML 记录的是配方取值。[配置类定义](../../../triotune/api/cli_args.py)
