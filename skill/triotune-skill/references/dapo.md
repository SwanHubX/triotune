# DAPO 算法指南

本页记录 `dapo` 的算法语义与专属约束。数据格式、reward factory、rollout、预算预览和 Python API 以 [GRPO / PPO-family 共用指南](grpo.md) 为基础；CLI 覆盖与输出目录约定见 [训练共用流程](training.md)。需要 `triotune[ppo]`。

数据准备沿用 [训练数据准备与落盘](dataset-prep.md) 的 PPO-family 契约；生成 `data/prepare_dapo_dataset.py`，输出 `data/dapo/train.jsonl` 和 `data/dapo/valid.jsonl`。未提供数据集时使用 GSM8K 默认转换，并确保每个 prompt 有足够 generation 以支持 dynamic sampling。

每行至少包含模型 prompt 和 reward factory 读取的独立字段，例如 `{"messages":[{"role":"user","content":"..."}],"answer":"42"}`；`answer` 不会自动进入 prompt。

## 适用场景

需要 dynamic sampling、非对称 clipping 和 overlong completion 处理的 GRPO 变体。

## 配置要点

preset 默认开启 dynamic sampling，并设 `eps_clip: 0.2`、`eps_clip_higher: 0.28`、`overlong_tokens: 128`；dynamic sampling 要求每 prompt 至少两个 generation。

通过 CLI 选择算法，并确认该算法当前可用参数：

```bash
triotune rl train --algorithm dapo --help
```

训练时沿用 GRPO 的 reward factory 和通用参数，将算法名替换为 `dapo`。可用以下命令预览配置（将占位字段替换为项目实际模型、数据和 reward）：

```bash
triotune rl train --algorithm dapo \
  --base-model <model-id> --train-dataset ./data/prompts.jsonl \
  --reward <module:factory> --batch-size 1 --num-generations 4 \
  --max-tokens 256 --max-steps 100 \
  --output-dir ./outputs/dapo-<run-name> --print-config
```

根据 `--help` 和任务需要通过 YAML 或 `--set` 覆盖算法专属 actor / critic 配置。正式运行前检查 `--print-config` 中的 preset 值是否被显式设置覆盖；不要从其他算法配置复制残留的 `critic.enabled`、`reward_norm` 或 loss 参数。
