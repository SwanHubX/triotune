# 本地图片 SFT 最小示例

使用本地纯色图片进行 prompt/completion 训练，仅监督颜色回答。

先配置 PyTRIO 凭据，将 sft.yaml 中的 model.name 设为部署中已确认支持图像训练的模型 ID。
以下命令从仓库根目录运行：

```bash
python -m pip install -e '.[vision]'
python examples/vision/generate_data.py

# 配置预览
triotune sft --config examples/vision/sft.yaml --print-config

# 缓存模型的 tokenizer 和 processor 配置，不下载权重
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B', allow_patterns=['*.json', '*.jinja', '*.txt'])"

# CLI 训练
triotune sft --config examples/vision/sft.yaml

# Python 训练
python examples/vision/train.py --config examples/vision/sft.yaml
```

配置预览不读取图片或发起训练，可在生成数据前运行。两种训练方式各运行一步，
batch_size=1、max_steps=1；data.media.enabled=true，allow_remote=false。

生成数据位于 examples/vision/generated/。JSONL 中的图片路径相对数据文件，
YAML 中的数据和输出路径相对配置文件。valid 重用一条训练样例，仅用于检查评估流程。

Python 直接传入内存 rows，通过 data.media.base_dir 指定图片目录，
相对路径以 YAML 所在目录为基准，并在 finally 中执行 await trainer.close()。

自定义生成目录时，生成脚本使用 --output-dir，Python 使用 --data-dir，
CLI 使用 --train-dataset 和 --valid-dataset 指向对应 JSONL。

更换模型时，同步替换资源缓存命令中的模型 ID；processor 资源与部署 ID 不同时，
通过 data.media.processor_model_id 指定资源 ID。

已验证：2026-12-21，PyTRIO 0.2.13，模型 Qwen/Qwen3.5-4B；
CLI 与 Python 均完成一次训练更新、评估和 checkpoint 保存。
