# SFT 训练指南

本指南适用于 Triotune 的文本与图像监督微调。先按用户数据选择行格式，再优先生成 CLI 命令；仅在 CLI 无法表达的集成场景使用 Python API。配置以当前安装版本的 `triotune sft --help` 为准。

## 数据集准备

用户给出 URL、Hub ID 或本地文件时，先阅读 [训练数据准备与落盘](dataset-prep.md)，在当前项目的 `data/` 下生成 `data/prepare_sft_dataset.py`，把原始样本转换为 `data/sft/train.jsonl` 和 `data/sft/valid.jsonl`，再使用这两个文件训练。SFT 每行必须是 `prompt` + `completion`，或包含 `role` / `content` 的 `messages`；图像样本还必须保留有效的图片路径或图片块。用户没有数据时默认使用 `openai/gsm8k` 的 `train`/`test`，将 `question` 转成 user message，将原始推理 `answer` 转成 assistant completion，并在脚本注释中标明这是默认示例。

准备完成后先运行 `uv run python data/prepare_sft_dataset.py --algorithm sft` 和 Triotune loader 预检；训练配置只引用转换后的 JSONL，不直接把未检查的外部 URL 填入训练命令。

## 文本监督微调

适用于 prompt/completion、指令问答或对话示范；优先使用 `triotune sft`，无需编写训练循环。

### CLI 配方

```bash
triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset ./data/train.jsonl \
  --valid-dataset ./data/valid.jsonl \
  --lora-rank 8 --batch-size 2 --max-steps 100 \
  --learning-rate 1e-4 --max-length 2048 \
  --completion-only-loss true \
  --output-dir ./outputs/sft-my-project \
  --print-config
```

`--valid-dataset` 可省略；不要同时传验证集和非零 `--split-dataset-ratio`。正式启动时删除 `--print-config`。`triotune sft` 不支持 `--set`，覆盖参数用显式 CLI flags 或编辑 YAML。

常见 JSONL 行：

```jsonl
{"prompt":"问题文本","completion":"目标回答"}
{"messages":[{"role":"user","content":"问题文本"},{"role":"assistant","content":"目标回答"}]}
```

prompt/completion 默认只对 completion 计算 loss；messages 默认按模板对完整序列计算 loss。仅训练 assistant 时设置 `--assistant-only-loss true`，并确认所用 chat template 支持 assistant mask。数据列不同则用 `--dataset-columns '{"question":"prompt","answer":"completion"}'` 或在配置中设 `data.columns`，映射方向是源列到标准列。

### 图像 SFT

图文行沿用 SFT CLI 和配置。准备 `messages` 内容块中的文本与图片路径；默认拒绝远程图片 URL，只有确认来源可信且确有需要时才启用 `data.media.allow_remote: true`。本地相对图片路径按数据文件所在目录解析。图像模式不支持 `checkpoint.state_dir` / `checkpoint.resume_from`；图文样本超出 `max_length` 会报错而不会截断。依赖及模型适配以当前 `triotune[vision]` 版本为准。

### Python API（仅在需要时）

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer

async def main():
    config = SFTConfig.from_modules({
        "model": {"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        "data": {"train_dataset": ["./data/train.jsonl"], "completion_only_loss": True},
        "training": {"batch_size": 2, "max_steps": 100},
        "output": {"output_dir": "./outputs/sft-my-project"},
    })
    trainer = SFTTrainer.from_config(config)
    state = await trainer.train()
    print("global_step:", state.global_step)

asyncio.run(main())
```

仓库内完整示例：`examples/sft/`；图像配置：`examples/vision/sft.yaml`。如 API 签名与当前版本不符，查本地 `SFTTrainer` / `SFTConfig` 定义，不照搬其他框架的 Trainer 参数。
