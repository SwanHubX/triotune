# 快速开始：完成一次 SFT 更新

[English](../../source_en/get-started/quickstart.md) · [文档目录](../index.md)

本指南使用仓库中的 prompt/completion 小数据集完成一次训练更新。训练由 PyTRIO 服务执行，因此本地无需 GPU。需要 Python 3.10 或更高版本、可用的 PyTRIO 服务，以及示例配置中模型的使用权限。

在仓库根目录安装锁定依赖并登录：

```bash
uv sync --locked
uv run trio login
```

先预览合并后的配置，在提交训练请求前检查数据路径、训练步数和 sampler 导出设置。

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --print-config
```

运行一次训练更新：

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --output-format json
```

成功后检查 JSON 结果中是否有 `"global_step": 1`，以及 `sampler_checkpoint_path` 是否包含 URI。达到一步训练上限后，配方会正常结束并导出 sampler 权重。生效配置和运行状态可在 `output/sft/` 下查看。[运行产物与指标](../guides/logging-and-metrics.md)

## 使用导出的 checkpoint 生成文本

把命令中的占位值替换为训练结果中的 sampler URI，并使用训练配置中的基础模型。

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint 'trio://YOUR_SAMPLER_URI' \
  --prompt 'What is 7 + 5?' \
  --max-tokens 64
```

命令在 stdout 写入一条 JSONL 记录，生成文本在 generations 列表第一项。这次短跑用于检查训练与导出流程。要衡量模型效果，可以在独立测试样本上为生成结果评分。[评测生成回答](../guides/training-and-evaluation.md#文本评测)

接下来可以替换成自己的训练和验证文件，再把设置保存为可复用的 YAML 配方。[用自己的数据训练](../guides/datasets.md#用自己的数据训练) · [保存配方](../interfaces/configuration.md#保存并预览配方)
