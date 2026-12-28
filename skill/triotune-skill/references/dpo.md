# DPO 训练指南

本指南适用于用户已有 prompt、chosen 和 rejected 静态偏好对的训练任务。Triotune 使用 `triotune rl train --algorithm dpo`，优先使用 CLI；需要精确控制 reference 或配置时使用 YAML。需要 `triotune[dpo]`。

## 数据集准备

用户给出 URL、Hub ID 或本地文件时，先阅读 [训练数据准备与落盘](dataset-prep.md)，在当前项目的 `data/` 下生成 `data/prepare_dpo_dataset.py`，输出 `data/dpo/train.jsonl` 和 `data/dpo/valid.jsonl`。DPO 每行必须有共享 prompt（推荐 `messages`）、`chosen` 和 `rejected`；如果原始数据只有一个回答，不能直接当作 DPO 数据，必须先取得真实偏好对或明确生成仅供 smoke 的合成 rejected。用户没有数据时可使用 `openai/gsm8k` 做演示：将推理答案作为 chosen、构造扰动后的 rejected，并在脚本和训练说明中标注“合成偏好”，不得把它当成人类偏好数据。

准备脚本完成后运行 `uv run python data/prepare_dpo_dataset.py --algorithm dpo`，再用 Triotune loader 检查成对字段和空值；训练配置只引用 `data/dpo/*.jsonl`。

## 训练配方

适用于每个 prompt 都已有 `chosen` 和 `rejected` 回答的静态偏好数据。DPO 不采样 rollout，也不需要 reward factory。需要 `triotune[dpo]`。

数据行示例：

```jsonl
{"messages":[{"role":"user","content":"问题"}],"chosen":"较好的回答","rejected":"较差的回答"}
```

CLI 预览：

```bash
triotune rl train --algorithm dpo \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset ./data/preferences.jsonl \
  --beta 0.1 --max-length 2048 --batch-size 2 --max-steps 100 \
  --output-dir ./outputs/dpo-my-project --print-config
```

若需精确控制 reference、验证和 checkpoint，用 YAML：

```yaml
algorithm: dpo
model: {name: Qwen/Qwen3.5-4B, lora_rank: 16}
reference: {name: Qwen/Qwen3.5-4B}
data:
  train_dataset: [./data/preferences.jsonl]
  prompt_key: messages
  max_length: 2048
training: {batch_size: 2, max_steps: 100, seed: 42}
objective: {beta: 0.1}
output: {output_dir: ./outputs/dpo-my-project}
```

偏好对超出 `data.max_length` 会报错而非截断；prompt 与 chosen/rejected 必须成对有效，reference 与策略 tokenizer 词表必须一致。`eval/reward_accuracy` 表示策略相对 reference 更偏好 chosen 的比例，不是任务正确率。API 需要时用 Triotune 的 `DPOConfig` / `DPOTrainer`，数据预处理和版本签名参考 `examples/dpo/`；不要手写训练循环替代 trainer。

### Python API（仅在需要时）

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import DPOConfig, DPOTrainer

async def main():
    config = DPOConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={"train_dataset": ["./data/preferences.jsonl"], "max_length": 2048},
        objective={"beta": 0.1},
        training={"batch_size": 2, "max_steps": 100, "seed": 42},
        output={"output_dir": "./outputs/dpo-my-project"},
    )
    datasets = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = DPOTrainer(
        args=config,
        train_dataset=datasets.train,
        eval_dataset=datasets.validation,
    )
    state = await trainer.train_async()
    print("global_step:", state.global_step)

asyncio.run(main())
```
