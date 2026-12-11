# 使用偏好对训练 DPO

[English](../../source_en/tutorials/dpo-preference-training.md) · [训练实践指南](index.md)

当同一个 prompt 有一个更偏好的回答和一个被拒绝的回答时，可以用 DPO。这个示例用一组合成偏好对更新一次，再用另一组偏好对验证。

## 准备环境

以下命令在仓库根目录执行。 [安装和模型权限](../get-started/installation.md)

```bash
uv sync --locked --extra dpo
uv run trio login
```

## 准备数据

JSONL 每行包含共享 prompt 和两段完整回答。messages 只写回答前的对话，把两个候选分别放在 chosen 和 rejected 中。在仓库根目录创建独立的训练和验证文件。

```bash
mkdir -p data/dpo-demo

cat > data/dpo-demo/train.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 2 + 3?"}],"chosen":"2 + 3 = 5.","rejected":"2 + 3 = 6."}
JSONL

cat > data/dpo-demo/valid.jsonl <<'JSONL'
{"messages":[{"role":"user","content":"What is 4 + 7?"}],"chosen":"4 + 7 = 11.","rejected":"4 + 7 = 12."}
JSONL
```

## 使用 CLI 训练

可在命令末尾加上 --print-config，在本地预览生效设置。按原命令运行会训练并导出 sampler 权重。DPO extra 提供本地计算损失所需的 PyTorch。

```bash
uv run triotune rl train --algorithm dpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset data/dpo-demo/train.jsonl \
  --valid-dataset data/dpo-demo/valid.jsonl \
  --beta 0.1 --max-length 256 --batch-size 1 --max-steps 1 \
  --set evaluation.after_train=true \
  --set checkpoint.sampler.enabled=true --sampler-save-steps 0 \
  --output-dir output/dpo-demo-cli
```

batch 大小按偏好对计数。beta 控制 DPO 目标中策略相对于参考模型的偏好差值的缩放幅度。此处默认使用冻结的基础模型作为参考。max length 限制每条 prompt 加回答的总长度，需要为两个候选都留出可参与训练的回答 token。

## 使用 Python 训练

要把应用中的偏好数据交给训练流程，可以用同样的设置调用 Python API。下面读取两个文件，再把样本交给训练器。 将脚本保存为仓库根目录下的 dpo_demo.py。

```python
import asyncio

from triotune.dataset import load_dataset_bundle
from triotune.trainer import DPOConfig, DPOTrainer


async def main():
    config = DPOConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={
            "train_dataset": ["data/dpo-demo/train.jsonl"],
            "valid_dataset": ["data/dpo-demo/valid.jsonl"],
            "max_length": 256,
        },
        objective={"beta": 0.1},
        training={"batch_size": 1, "max_steps": 1},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    data = load_dataset_bundle(config.data, seed=config.training.seed)
    trainer = DPOTrainer(
        args=config, train_dataset=data.train, eval_dataset=data.validation,
    )
    state = await trainer.train_async()
    print("updates:", state.global_step)
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python dpo_demo.py
```

## 检查结果

在运行产物中确认完成一次优化更新并生成 sampler URI。验证指标 eval/reward_accuracy 和 eval/reward_margin 描述策略相对于参考模型对给定偏好对的排序。要衡量生成回答的任务正确率，再运行一次独立评测。 [检查指标和运行产物](../guides/logging-and-metrics.md) · [独立评测](../guides/training-and-evaluation.md)

## 试用已注册的数据集

内置别名 orca_dpo_pairs 指向 Hugging Face 上的偏好数据集，并将 question 列映射到训练器读取的 prompt。下面的命令最多取八组有效训练对，训练一步。要练习独立验证，可以使用上面准备的两个本地文件。

```bash
uv run triotune rl train --algorithm dpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset 'orca_dpo_pairs#8' --dataset-split train \
  --beta 0.1 --batch-size 1 --max-steps 1 \
  --set evaluation.after_train=false \
  --output-dir output/dpo-orca-demo
```

## 运行完整 GSM8K 配方

GSM8K 数据准备代码通过改动标准回答的最终数值构造合成偏好对，写入 data/gsm8k_dpo_train.jsonl 和 data/gsm8k_dpo_test.jsonl。应用中可以换成反映实际偏好的数据。仓库 YAML 默认使用 SwanLab，可先配置账号，或将 reporting.report_to 设为 null。 [准备 GSM8K 偏好对](../algorithms/dpo.md#准备-gsm8k-数据) · [参考模型与偏好目标](../algorithms/dpo.md#reference-与偏好目标)

```bash
uv run python examples/dpo/gsm8k_dpo.py \
  --config examples/dpo/gsm8k_dpo_args.yaml
```
