# Image SFT Example

This example trains on two generated local images using both supported content
forms. Install the vision dependencies, configure PyTRIO credentials, and set
`model.name` in `sft.yaml` to a deployment confirmed to support image training.
Run the commands below from the repository root.

## Data Format

The user prompt contains an `image` path and an `image_url` path in sequence;
the assistant completion describes both images. The accepted `image_url` forms
are shown here:

```json
{"type":"image","image":"./images/red.png"}
{"type":"image_url","image_url":{"url":"./images/blue.png"}}
```

Both paths are local and relative to `data.media.base_dir`. Remote image loading
is disabled. The data generator writes the images and train/validation JSONL:

```bash
python -m pip install -e '.[vision]'
python examples/vision/generate_data.py
```

## CLI Smoke Test

Preview the config without creating a PyTRIO client or submitting requests:

```bash
triotune sft --config examples/vision/sft.yaml --print-config
```

With access to an image-capable PyTRIO training service, run the one-step
training and forward-only validation:

```bash
triotune sft \
  --config examples/vision/sft.yaml \
  --output-format json
```

The config sets `batch_size: 1` and `max_steps: 1`. Training saves a Train
checkpoint and exports sampler weights after successful completion; both URIs
appear in the CLI JSON result. Validation reuses one training row to exercise
the forward path. SFT detects image inputs automatically and resolves the
processor for the selected deployment.

## Python SFTTrainer

Run the same one-step training and validation through `SFTTrainer`:

```bash
bash examples/vision/run.sh
```

The script regenerates the local images first. The Python entry point passes
rows directly to `SFTTrainer` and prints the Train checkpoint and sampler
weight URIs on success. If the processor resources do not match the deployment
ID, set `data.media.processor_model_id` in `sft.yaml` to the local processor
resource.

For `Qwen/Qwen3.8-27B`, an SDK image processor exposing only
`get_number_of_image_patches()` is adapted using its native patch count divided
by its configured `merge_size ** 2`. This mapping is scoped to that model and
reuses the SDK processor and training client's tokenizer. Processor resolution
errors retain the dataset row location, attempted sources, and missing
capabilities.

默认按精确模型 ID 直接选择 SDK 组件适配器：Qwen3.5-4B 的普通和
`:peft:256k` 部署、Qwen3.8-27B、Qwen4-35B-A3B 使用各自的专用类。
三个 Qwen 适配器都支持 SDK 的原生 patch 计数接口和 merge 配置。
选中的适配器不兼容时直接报错，不回退到通用类。Qwen4 对话模板需要另外配置
`data.template_name: qwen4_moe`。详见[图片数据处理说明](../../docs/source_cn/guides/datasets.md)。

2026-12-22 使用 PyTRIO 0.2.13、LoRA rank 8，对 Qwen/Qwen3.5-4B 和
Qwen/Qwen4-35B-A3B 分别完成一次真实图像 SFT 更新、评估和 checkpoint 保存。
验证设置为 `--max-steps 1 --sampler-enabled false --save-steps 0`。
