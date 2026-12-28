# GRPO 训练指南

本指南适用于能为同一 prompt 采样多个回答并计算标量 reward 的任务。Triotune 使用 `triotune rl train --algorithm grpo`，优先使用 CLI 和 YAML；API 仅用于自定义训练循环或应用内存数据。需要 `triotune[ppo]`。

## 数据集准备

用户给出 URL、Hub ID 或本地文件时，先阅读 [训练数据准备与落盘](dataset-prep.md)，在当前项目的 `data/` 下生成 `data/prepare_grpo_dataset.py`，输出 `data/grpo/train.jsonl` 和 `data/grpo/valid.jsonl`。GRPO 每行至少包含模型使用的 `messages` 或 `prompt`，以及 reward factory 使用的独立标签（常见为 `answer`）；答案不能拼入 prompt。用户没有给数据时默认使用 `openai/gsm8k`，把 `question` 转成 prompt，把 `answer` 的 `####` 最终答案转成独立 reward 字段，并同时生成一个与任务匹配的 reward factory。

先运行 `uv run python data/prepare_grpo_dataset.py --algorithm grpo` 和 loader 预检。PPO-family 的其他变体沿用同一数据契约，脚本名称改为 `prepare_<algorithm>_dataset.py`，输出目录使用 `data/<algorithm>/`；再运行 `triotune rl train ... --print-config`。

## GRPO 配方

适用于每个 prompt 能采样多个回答、并能给每个回答计算标量 reward 的任务。默认选 GRPO；用户明确指定其他算法或目标特性时再换 preset。需要 `triotune[ppo]`。

### GRPO CLI 配方

GRPO JSONL 通常每行包含 prompt 字段和供 reward 函数读取的标签，例如：

```jsonl
{"messages":[{"role":"user","content":"计算 6 * 7，并把答案写在 \\boxed{} 中。"}],"answer":"42"}
```

`answer` 由 reward factory 读取，不会自动拼进模型 prompt。reward factory 是本地 Python 模块中的可导入函数，接收 YAML `reward.settings`（CLI 的 `--reward` 可用 `module:callable`），并返回评分函数。示意结构：

```python
# my_reward.py
def make_reward():
    def reward(*, row, completion, completion_ids):
        # 按本任务定义解析 completion，并与 row 中的标签比较。
        return 1.0 if is_correct(completion, row["answer"]) else 0.0
    return reward
```

实际生成时必须实现并检查 `is_correct` 的任务逻辑，不能把示意代码当作现成可运行实现。然后先预览：

```bash
PYTHONPATH=. triotune rl train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset ./data/prompts.jsonl \
  --reward my_reward:make_reward \
  --batch-size 1 --num-generations 4 --max-tokens 256 \
  --max-steps 100 --learning-rate 1e-5 --seed 42 \
  --output-dir ./outputs/grpo-my-project --print-config
```

按任务需要加验证数据（`--valid-dataset`），并选择正确的 `prompt_key`；默认是 `messages`。正式训练删除 `--print-config`。也可以用配置文件表达更完整的算法配置：

```yaml
algorithm: grpo
model: {name: Qwen/Qwen3.5-4B, lora_rank: 8}
data:
  train_dataset: [./data/prompts.jsonl]
  valid_dataset: []
training: {batch_size: 1, max_steps: 100, seed: 42}
optimizer: {learning_rate: 1.0e-5}
rollout:
  num_generations: 4
  max_tokens: 256
  temperature: 1.0
  top_p: 1.0
  prompt_key: messages
reward: {factory: my_reward:make_reward, settings: {}}
output: {output_dir: ./outputs/grpo-my-project}
```

```bash
PYTHONPATH=. triotune rl train --config ./configs/grpo.yaml --print-config
```

PPO-family 训练必须满足 `temperature: 1.0` 和 `top_p: 1.0`；单 prompt 的 `num_generations` 不得超过 32。每个 rollout update 采样约 `batch_size * num_generations` 条回答。全组回答 reward 相同会产生零相对优势；可改进任务奖励、采样数量或根据目标评估 DAPO dynamic sampling，不要用空 reward 或随机 reward 掩盖数据/解析错误。

### 选择 PPO-family 算法

用户没有指定 PPO 变体时优先用 GRPO。其余预设共用本页的数据、reward factory、rollout 和 CLI 入口；读对应算法页后再替换 preset：

| 算法 | 对应指南 | 关键区别 |
| --- | --- | --- |
| PPO | [ppo.md](ppo.md) | 独立 critic/value baseline。 |
| Dr.GRPO | [drgrpo.md](drgrpo.md) | 组均值 baseline，不做组标准差缩放。 |
| LitePPO | [liteppo.md](liteppo.md) | 组均值中心化，批标准差缩放。 |
| RLOO | [rloo.md](rloo.md) | leave-one-out baseline。 |
| REINFORCE | [reinforce.md](reinforce.md) | 不使用 reward baseline。 |
| REINFORCE baseline | [reinforce_baseline.md](reinforce_baseline.md) | 仅组均值 baseline。 |
| GSPO | [gspo.md](gspo.md) | 序列级 importance ratio。 |
| SAPO | [sapo.md](sapo.md) | 平滑门控目标。 |
| CISPO | [cispo.md](cispo.md) | 截断 importance ratio 的停梯度目标。 |
| DAPO | [dapo.md](dapo.md) | dynamic sampling、非对称 clipping 和 overlong 规则。 |

### Python API

只有在需要自定义训练循环或应用内存数据时使用。Triotune 的 PPO API 示例形态如下；数据加载仍优先复用 Triotune loader：

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import PPOConfig, PPOTrainer

async def main():
    config = PPOConfig.for_algorithm(
        "grpo",
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={"train_dataset": ["./data/prompts.jsonl"]},
        training={"batch_size": 1, "max_steps": 100, "seed": 42},
        rollout={"num_generations": 4, "max_tokens": 256},
        output={"output_dir": "./outputs/grpo-my-project"},
    )
    datasets = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = PPOTrainer(args=config, train_dataset=datasets.train, reward_fn=make_reward())
    state = await trainer.train()
    print("global_step:", state.global_step)

asyncio.run(main())
```

`PPOConfig.for_algorithm(...)` 会应用算法 preset；不要用 `PPOConfig(**settings)` 期待它解析 `algorithm`。如果当前安装版配置字段不同，先按 `PPOConfig` 与 `PPOTrainer` 的实际签名调整。参考 `examples/grpo/` 和 `docs/source_cn/tutorials/grpo-gsm8k.md`。
