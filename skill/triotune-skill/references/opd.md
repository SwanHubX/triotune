# OPD 训练指南

本指南适用于 prompt 数据、student 在线生成和固定 teacher 对生成 token 打分的蒸馏任务。Triotune 使用 `triotune rl train --algorithm opd`，优先使用 CLI；多 teacher 等高级配置放入 YAML。需要 `triotune[ppo]`。

## 数据集准备

用户给出 URL、Hub ID 或本地文件时，先阅读 [训练数据准备与落盘](dataset-prep.md)，在当前项目的 `data/` 下生成 `data/prepare_opd_dataset.py`，输出 `data/opd/train.jsonl` 和 `data/opd/valid.jsonl`。OPD 每行至少包含 student 使用的 `messages` 或 `prompt`，可保留 `answer` 供评估，但不需要 chosen/rejected；teacher 会在训练时给 student 在线生成的 token 打分。用户没有数据时默认使用 `openai/gsm8k` 的 question 作为 prompt，并保留解析后的 answer 作为可选评估字段。

先运行 `uv run python data/prepare_opd_dataset.py --algorithm opd` 和 Triotune loader 预检，再把 `data/opd/*.jsonl` 传给 CLI。不要把 GSM8K answer 拼进 prompt，否则会泄漏任务目标。

## 训练配方

适用于数据提供 prompt，由 student 在线生成回答、固定 teacher 对 student 生成 token 评分的场景。它不是离线 SFT，也不要求 chosen/rejected 对。需要 `triotune[ppo]`，且 teacher/student tokenizer 词表必须一致。

CLI 预览：

```bash
triotune rl train --algorithm opd \
  --base-model Qwen/Qwen3.5-4B --teacher-model Qwen/Qwen3.8-27B \
  --train-dataset ./data/prompts.jsonl \
  --num-generations 2 --max-completion-length 512 --max-length 2048 \
  --batch-size 2 --max-steps 100 \
  --output-dir ./outputs/opd-my-project --print-config
```

数据至少包含默认 `messages` prompt 字段，或在配置中设置 `rollout.prompt_key`。教师只对 student 实际生成的 token 评分；不需要把参考答案加入 prompt 数据，除非任务的 prompt 本身确实需要它。多 teacher / teacher group、并发评分、KL 与重要性 ratio 等高级设置用 YAML，并先核验对应版本 CLI help：

```yaml
algorithm: opd
model: {name: Qwen/Qwen3.5-4B, lora_rank: 16}
teacher: {name: Qwen/Qwen3.8-27B}
data: {train_dataset: [./data/prompts.jsonl]}
training: {batch_size: 2, max_steps: 100, seed: 42}
rollout: {num_generations: 2, max_completion_length: 512, max_length: 2048, prompt_key: messages}
objective: {kl_coef: 1.0, discount_factor: 0.0, importance_ratio_cap: 5.0}
output: {output_dir: ./outputs/opd-my-project}
```

OPD 采样固定为 `temperature=1`、`top_p=1`、`top_k=-1`。Python API 使用 `OPDConfig` / `OPDTrainer`；需要应用内集成时参考 `examples/opd/` 和当前安装版签名。

### Python API（仅在需要时）

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import OPDConfig, OPDTrainer

async def main():
    config = OPDConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        teacher={"name": "Qwen/Qwen3.8-27B"},
        data={"train_dataset": ["./data/prompts.jsonl"]},
        training={"batch_size": 2, "max_steps": 100, "seed": 42},
        rollout={"num_generations": 2, "max_length": 2048, "max_completion_length": 512},
        output={"output_dir": "./outputs/opd-my-project"},
    )
    datasets = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = OPDTrainer(args=config, train_dataset=datasets.train)
    state = await trainer.train_async()
    print("global_step:", state.global_step)

asyncio.run(main())
```
