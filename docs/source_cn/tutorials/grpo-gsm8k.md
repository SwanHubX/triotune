# 使用 GSM8K 训练 GRPO

[English](../../source_en/tutorials/grpo-gsm8k.md) · [训练实践指南](index.md)

先用两道算术题和仓库 GSM8K 配方的奖励函数跑通流程。一道题用于训练，另一道题留作验证。这次短跑会经过采样、计算奖励、更新策略和导出权重。

## 准备环境

以下命令在仓库根目录执行。 [安装和模型权限](../get-started/installation.md)

```bash
uv sync --locked --extra ppo
uv run trio login
```

## 准备数据

JSONL 每行包含给策略模型的 messages 和供奖励函数读取的字符串 answer。模型只接收消息，评分器负责比较最后一个 boxed 数字与参考答案。在仓库根目录创建数据文件和奖励工厂。

```bash
mkdir -p data/grpo-demo

cat > data/grpo-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 6 * 7? Write the final number inside \\boxed{}."}],"answer":"42"}
JSONL

cat > data/grpo-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 9 * 8? Write the final number inside \\boxed{}."}],"answer":"72"}
JSONL

cat > grpo_demo_reward.py <<'PY'
from examples.grpo.gsm8k_grpo import gsm8k_reward


def make_reward():
    return gsm8k_reward
PY
```

## 使用 CLI 训练

CLI 接受一个可导入的工厂，由它返回奖励函数。PYTHONPATH 使仓库根目录下的模块可导入。可以先在命令末尾加上 --print-config，在本地预览设置和工厂引用。准备好后按原命令开始训练。

```bash
PYTHONPATH=. uv run triotune rl train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset data/grpo-demo/train.jsonl \
  --valid-dataset data/grpo-demo/valid.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 --num-generations 4 --max-tokens 128 --max-steps 1 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/grpo-demo-cli
```

每批一道题、每题四个回答，因此一次 GRPO rollout 更新会得到四条回答。max-tokens 限制每条回答的新 token 数。步数上限统计 rollout 更新，单次更新内的优化器步数还受 actor 的 epoch 和 minibatch 设置影响。

## 使用 Python 训练

如果要自定义奖励函数或把训练接入应用，可以直接使用 Python。下面读取同一组文件，再把奖励函数作为参数交给训练器。 将脚本保存为仓库根目录下的 grpo_demo.py。

```python
import asyncio

from grpo_demo_reward import make_reward
from triotune.dataset import load_dataset_bundle
from triotune.trainer import PPOConfig, PPOTrainer


async def main():
    config = PPOConfig.for_algorithm(
        "grpo",
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={
            "train_dataset": ["data/grpo-demo/train.jsonl"],
            "valid_dataset": ["data/grpo-demo/valid.jsonl"],
        },
        training={"batch_size": 1, "max_steps": 1},
        rollout={"num_generations": 4, "max_tokens": 128},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = PPOTrainer(
        args=config,
        train_dataset=data.train,
        eval_dataset=data.validation,
        reward_fn=make_reward(),
    )
    state = await trainer.train()
    print("rollout updates:", state.global_step)
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python grpo_demo.py
```

## 检查结果

检查 global step 是否达到 1，以及产物索引中是否有 sampler checkpoint。本配方中，指标历史里的 eval/reward_mean 等于验证回答的得分比例。如果所有奖励都为零，先检查回答是否包含 boxed 数字。如果同一题的四条训练回答得分相同，该组就没有相对偏好信号。 [检查指标和运行产物](../guides/logging-and-metrics.md) · [独立评测](../guides/training-and-evaluation.md)

## 运行完整 GSM8K 配方

要切换到 GSM8K，先按数据准备章节生成官方训练和测试 split。仓库配方每批四道题，每题采样八次，一个完整 rollout 更新要给 32 条回答评分。默认使用 SwanLab，可先配置账号，或在 YAML 中将 reporting.report_to 设为 null。 [准备 GSM8K 数据](../algorithms/grpo.md#准备-gsm8k-数据) · [GRPO 奖励接口](../algorithms/grpo.md#奖励接口)

```bash
uv run python examples/grpo/gsm8k_grpo.py \
  --config examples/grpo/gsm8k_grpo_args.yaml
```
