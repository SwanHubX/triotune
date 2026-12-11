# Quickstart: run one SFT update

[中文](../../source_cn/get-started/quickstart.md) · [Documentation index](../index.md)

This quickstart runs the repository's tiny prompt/completion dataset for one training update. It uses the PyTRIO service, so it does not require a local GPU. You need Python 3.10 or newer, access to a PyTRIO-compatible service, and permission to use the model in the sample configuration.

From the repository root, install the locked dependencies and authenticate:

```bash
uv sync --locked
uv run trio login
```

Preview the merged configuration. Check the dataset path, one-step limit, and sampler export settings before sending a training request.

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --print-config
```

Run one update:

```bash
uv run triotune sft \
  --config examples/sft/baseline.yaml \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --max-steps 1 \
  --eval-before-train false \
  --eval-after-train false \
  --output-format json
```

On success, check that the JSON result includes `"global_step": 1` and that `sampler_checkpoint_path` contains a URI. Reaching the one-step training limit lets this recipe finish and export sampler weights. Find the effective configuration and run status under `output/sft/`. [Run artifacts and metrics](../guides/logging-and-metrics.md)

## Generate with the exported checkpoint

Replace the placeholder with the sampler URI from the training result. Use the same base model as in the training configuration.

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --checkpoint 'trio://YOUR_SAMPLER_URI' \
  --prompt 'What is 7 + 5?' \
  --max-tokens 64
```

The command writes a JSONL record to stdout. Read the text in the first item of generations. This short run checks the training and export workflow. To measure model quality, score responses on held-out examples. [Evaluate generated answers](../guides/training-and-evaluation.md#text-evaluation)

Next, replace the sample with your own training and validation files, then make your settings repeatable with a YAML recipe. [Train on your own data](../guides/datasets.md#train-on-your-own-data) · [Save a recipe](../interfaces/configuration.md#save-and-preview-a-recipe)
