# 使用 Prompt OPD 蒸馏教师模型

[English](../../source_en/tutorials/opd-distillation.md) · [训练实践指南](index.md)

Prompt OPD 从学生模型采样回答，再由固定教师对学生实际采样的 token 打分。本例完成一次学生更新和一次验证。先确认 PyTRIO 账号可以访问两个模型，并且它们的 token 到 ID 映射一致。

## 准备环境

以下命令在仓库根目录执行。 [安装和模型权限](../get-started/installation.md)

```bash
uv sync --locked --extra ppo
uv run trio login
```

## 准备数据

JSONL 每行只提供学生模型的 prompt，教师分数由训练时计算。在仓库根目录分别创建一条训练和一条验证样本。

```bash
mkdir -p data/opd-demo

cat > data/opd-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Explain in one sentence why 6 * 7 is 42."}]}
JSONL

cat > data/opd-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"Explain in one sentence why 8 * 9 is 72."}]}
JSONL
```

## 使用 CLI 训练

通过 base-model 指定学生模型，通过 teacher-model 指定固定教师。可在命令末尾加上 --print-config，在本地预览设置。去掉预览参数后，命令才会初始化客户端并开始训练。

```bash
uv run triotune rl train --algorithm opd \
  --base-model Qwen/Qwen3.5-4B --teacher-model Qwen/Qwen3.8-27B \
  --lora-rank 8 --train-dataset data/opd-demo/train.jsonl \
  --valid-dataset data/opd-demo/valid.jsonl \
  --batch-size 1 --num-generations 2 --max-steps 1 \
  --max-length 256 --max-completion-length 64 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/opd-demo-cli
```

本例为同一道题采样两个回答。max length 限制 prompt 与回答的总长度，max completion length 限制新 token 数，实际按两者中较小的可用预算生成。如果 tokenizer 报词表不一致，需要换成词表兼容的教师和学生。

## 使用 Python 训练

如果需要在应用中组合数据和训练逻辑，可以直接使用 OPDConfig 和 OPDTrainer。下面读取相同的两个文件并取得训练状态。 将脚本保存为仓库根目录下的 opd_demo.py。

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import OPDConfig, OPDTrainer


async def main():
    config = OPDConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        teacher={"name": "Qwen/Qwen3.8-27B"},
        data={
            "train_dataset": ["data/opd-demo/train.jsonl"],
            "valid_dataset": ["data/opd-demo/valid.jsonl"],
        },
        training={"batch_size": 1, "max_steps": 1},
        rollout={
            "num_generations": 2,
            "max_length": 256,
            "max_completion_length": 64,
        },
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = OPDTrainer(
        args=config, train_dataset=data.train, eval_dataset=data.validation,
    )
    state = await trainer.train_async()
    print("updates:", state.global_step)
    print("student sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python opd_demo.py
```

## 检查结果

确认完成一次更新，并找到学生模型的 sampler URI。验证指标 eval/reverse_kl_sampled 估计学生与教师在学生采样回答上的差异。要测任务正确率，用学生的基础模型 ID 和导出的 URI 运行独立评测。 [检查指标和运行产物](../guides/logging-and-metrics.md) · [独立评测](../guides/training-and-evaluation.md)

## 运行完整 GSM8K 配方

完整 GSM8K OPD 配方与 GRPO 共用本地 prompt 文件。文件中的参考答案可用于另行评测任务正确率。仓库 YAML 默认使用 SwanLab，可先配置账号，或将 reporting.report_to 设为 null。 [准备 GSM8K prompt](../algorithms/grpo.md#准备-gsm8k-数据) · [教师配置](../algorithms/opd.md#teacher-与蒸馏目标)

```bash
uv run python examples/opd/gsm8k_opd.py \
  --config examples/opd/gsm8k_opd_args.yaml
```
