# 快速开始：完成一次 SFT 更新

[English](../../source_en/get-started/quickstart.md) · [文档目录](../index.md)

用两条提示词和目标回答，对 Qwen/Qwen3.5-4B 做一次 LoRA 监督微调（SFT），再加载导出的权重生成回答。命令行和 Python 使用同一份数据，任选一种训练方式即可。训练和推理由 PyTRIO 服务执行，本地只需要 Python 3.10 或更高版本，无需 GPU。

## 1. 安装 Triotune

在已有的 Python 环境中安装发行包。

~~~bash
python -m pip install triotune
~~~

也可以先安装 uv，再从源码安装。若已克隆仓库，从 uv sync --locked 开始。 [安装 uv](https://docs.astral.sh/uv/getting-started/installation/)

~~~bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
~~~

以下示例使用源码环境，在仓库根目录运行。使用 pip 安装时，在同一个 Python 环境中执行命令，去掉 uv run，并将示例文件保存到当前工作目录。

## 2. 登录并确认模型权限

登录 PyTRIO 后检查当前账号，并确认 Qwen/Qwen3.5-4B 在当前服务上支持训练和采样。 [安装与模型访问说明](./installation.md#确认服务和模型权限)

~~~bash
uv run trio login
uv run trio status
uv run trio model list --name Qwen
~~~

如果终端无法交互登录，可从控制台获取 API Key，并在运行命令的 shell 中设置 PYTRIO_API_KEY。 [PyTRIO 控制台](https://pytrio.com/dashboard) · [环境变量配置](https://docs.pytrio.com/guide/advanced/configuration)

## 3. 准备两条训练样本

每行是一条 JSON 对象。prompt 是模型看到的输入，completion 是要学习的回答。下面的数据由 CLI 和 Python 示例共用。 [自定义数据集格式](../guides/datasets.md#用自己的数据训练)

~~~bash
mkdir -p data/triotune-quickstart
cat > data/triotune-quickstart/train.jsonl <<'JSONL'
{"prompt":"Question: What is 2 + 2?\nAnswer: ","completion":"4"}
{"prompt":"Question: What is 3 + 5?\nAnswer: ","completion":"8"}
JSONL
~~~

## 4. 运行一次 SFT 更新

### 方式 A：使用 CLI

把以下配置保存为当前目录下的 sft-quickstart.yaml。batch_size 为 2，max_steps 为 1，表示两条样本放在同一批，只更新一次。completion_only_loss 让损失只计算目标回答的 token。

~~~yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
data:
  train_dataset: [./data/triotune-quickstart/train.jsonl]
  max_length: 256
  completion_only_loss: true
training:
  batch_size: 2
  max_steps: 1
  seed: 42
optimizer:
  scheduler:
    type: constant
checkpoint:
  save_every: 0
  sampler:
    enabled: true
    save_every: 0
~~~

先预览配置，检查数据路径、批大小、总步数和 sampler 导出是否符合预期。预览会在提交训练请求前退出。 [配置指南](../interfaces/configuration.md#保存并预览配方)

~~~bash
uv run triotune sft --config sft-quickstart.yaml --print-config
~~~

再运行训练。命令结束时会输出 JSON 格式的训练状态。

~~~bash
uv run triotune sft --config sft-quickstart.yaml --output-format json
~~~

### 方式 B：使用 Python

把下面的代码保存为 train_sft.py。脚本读取上面创建的 JSONL，用 SFTConfig 设置相同的训练和导出参数，并用 SFTTrainer 执行更新。应用已持有的数据也可以直接作为 train_dataset 传入。 [Python API 指南](../interfaces/python-api.md#用应用中的数据训练)

~~~python
import asyncio
import json
from pathlib import Path

from triotune.trainer import SFTConfig, SFTTrainer


async def main():
    path = Path("data/triotune-quickstart/train.jsonl")
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]

    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        data={"max_length": 256, "completion_only_loss": True},
        training={"batch_size": 2, "max_steps": 1, "seed": 42},
        optimizer={"scheduler": {"type": "constant"}},
        checkpoint={"save_every": 0, "sampler": {"enabled": True, "save_every": 0}},
    )
    trainer = SFTTrainer(args=config, train_dataset=rows)
    state = await trainer.train()
    print("global_step:", state.global_step)
    print("checkpoint_path:", state.checkpoint_path)
    print("sampler_checkpoint_path:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
~~~

~~~bash
uv run python train_sft.py
~~~

## 5. 查看训练结果

CLI 的最终 JSON 和 Python 的打印输出都应显示 global_step 为 1。确认 sampler_checkpoint_path 包含一个 trio:// URI。

| 字段 | 用途 |
| --- | --- |
| checkpoint_path | 最终 Train checkpoint，包含模型权重和优化器状态，可用于续训。 |
| sampler_checkpoint_path | 成功结束时导出的 sampler 权重，用于下一步推理或独立评测。 |

checkpoint.save_every 为 0 时关闭周期性 Train 保存，正常结束仍保存最终 Train checkpoint。启用 checkpoint.sampler 后，其 save_every 为 0 表示只在成功结束时导出一次。默认运行目录在 output/sft/ 下，可查看 config.json、run.json 和 result.json。 [保存与断点续训](../guides/checkpoint-resume.md) · [运行产物与指标](../guides/logging-and-metrics.md)

使用 PyTRIO 0.2.12 或更高版本时，可在训练命令中加上 `--training-run-display-name "GSM8K SFT"` 和 `--sampler-weights-display-name "demo-{step:08d}"`。前者命名权重页的父级任务，后者命名导出的权重。 [命名与导出示例](../guides/checkpoint-resume.md)

## 使用导出的 checkpoint 生成文本

把下方占位值换成完整的 sampler_checkpoint_path，并使用训练时的基础模型 ID。

~~~bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint 'trio://YOUR_SAMPLER_URI' \
  --prompt 'Question: What is 7 + 5? Answer with just the number.' \
  --max-tokens 64
~~~

命令向标准输出写入一条 JSONL 记录，生成文本位于 generations[0].text。

## 下一步

- 用自己的训练与验证数据替换示例。需要在训练结束时计算验证损失，可在 YAML 中加入 data.valid_dataset 和 evaluation.after_train: true，或在 Python 中给训练器传入 eval_dataset 并启用 after_train。 [准备自己的数据](../guides/datasets.md#用自己的数据训练)
- 用独立测试样本对同一基础模型和训练后的 sampler 评分。一次更新用于走通流程，模型效果要用留出样本衡量。 [评测生成回答](../guides/training-and-evaluation.md#文本评测)
