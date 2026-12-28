# REINFORCE with baseline 算法指南

本页记录 `reinforce_baseline` 的算法语义与专属约束。数据格式、reward factory、rollout、预算预览和 Python API 以 [GRPO / PPO-family 共用指南](grpo.md) 为基础；CLI 覆盖与输出目录约定见 [训练共用流程](training.md)。需要 `triotune[ppo]`。

数据准备沿用 [训练数据准备与落盘](dataset-prep.md) 的 PPO-family 契约；生成 `data/prepare_reinforce_baseline_dataset.py`，输出 `data/reinforce_baseline/train.jsonl` 和 `data/reinforce_baseline/valid.jsonl`。未提供数据集时使用 GSM8K 默认转换。

每行至少包含模型 prompt 和 reward factory 读取的独立字段，例如 `{"messages":[{"role":"user","content":"..."}],"answer":"42"}`；`answer` 不会自动进入 prompt。

## 适用场景

需要 REINFORCE 目标并减去组均值 baseline，但不按标准差缩放。

## 配置要点

数据、reward factory 和 rollout 仍沿用 GRPO 流程；确认组内 reward 有差异。

通过 CLI 选择算法，并确认该算法当前可用参数：

```bash
triotune rl train --algorithm reinforce_baseline --help
```

训练时沿用 GRPO 的 reward factory 和通用参数，将算法名替换为 `reinforce_baseline`。可用以下命令预览配置（将占位字段替换为项目实际模型、数据和 reward）：

```bash
triotune rl train --algorithm reinforce_baseline \
  --base-model <model-id> --train-dataset ./data/prompts.jsonl \
  --reward <module:factory> --batch-size 1 --num-generations 4 \
  --max-tokens 256 --max-steps 100 \
  --output-dir ./outputs/reinforce_baseline-<run-name> --print-config
```

根据 `--help` 和任务需要通过 YAML 或 `--set` 覆盖算法专属 actor / critic 配置。正式运行前检查 `--print-config` 中的 preset 值是否被显式设置覆盖；不要从其他算法配置复制残留的 `critic.enabled`、`reward_norm` 或 loss 参数。
