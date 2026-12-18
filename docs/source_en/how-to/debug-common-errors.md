# Troubleshooting

[中文](../../source_cn/how-to/debug-common-errors.md) · [Documentation index](../index.md)

When a run fails, check the stage where it stopped. Use the [configuration preview](../interfaces/configuration.md#save-and-preview-a-recipe) to check how options are parsed, then [validate local data rows](../guides/datasets.md#train-on-your-own-data) before a short remote run exercises credentials, model access, and the tokenizer.

If the preview and local data checks pass, run the PyTRIO status and model-list commands in the same environment as the trainer, as described in [service access](../get-started/installation.md#check-the-service-and-model-access). For a failed run with artifacts, use the [run artifact guide](../guides/logging-and-metrics.md#training-runs) to find the last completed step and first reported error.

| Symptom | Check |
| --- | --- |
| The CLI rejects a config or produces unexpected values | Run the command with --print-config where supported. Check whether explicit CLI flags override YAML values and whether the command uses the expected algorithm. |
| A local dataset or output path is not found | Run from the documented working directory. CLI config paths are resolved relative to the config file; check the path and selected split in the [dataset guide](../guides/datasets.md). |
| A dataset loads zero usable rows | Inspect a sample row, confirm the declared format and column mapping, and check filtering and sample limits. See [supported dataset formats](../guides/datasets.md#supported-dataset-formats). |
| A training or sampling request is rejected | Confirm PyTRIO login, service availability, model permissions, and the model ID. Inspect the error returned by PyTRIO before changing trainer settings. |
| The service rejects a rank when creating a training client | Inspect the SDK error's `details`. `triotune_training_request` provides the requested `model`, `rank`, and `component`, alongside the original service limit fields. Adjust the LoRA rank using the limits reported by the service. |
| One training sample exceeds a service limit | PyTRIO 0.2.13 reports `validation.training_sample_too_long` or `validation.training_sample_too_large`. Its `details` include `sample_index` and the applicable `max_seq_len` or `max_tokens_per_request`. Check the token lengths submitted to the SDK and the data preprocessing configuration. |
| A checkpoint cannot resume training | `resume_from` accepts a local training-state manifest or a PyTRIO Train URI under `weights/`. Sampler URIs contain inference weights only and belong in `weights_from`. See [checkpoint compatibility](../guides/checkpoint-resume.md). |
| Evaluation refuses an existing output directory | Choose a new output path. Evaluation does not overwrite existing run directories. See the [evaluation guide](../guides/training-and-evaluation.md). |
| An Agent probe fails before training | Check the tokenizer template first, then validate task rows, tool schemas, workflow factory, and scorer. Use triotune agent probe --help and the [AgentRL guide](../services/agentrl/index.md). |

PyTRIO 0.2.13 splits a logical training batch using the model's sample-count and request-token limits. All physical chunks carry normalization totals for the logical batch. The algorithm determines the optimizer updates, with each PPO algorithm minibatch receiving its own update. An oversized individual sample raises a structured SDK validation error.

For a reportable issue, include the command, effective configuration with credentials removed, relevant run record, and whether the failure reproduces without contacting PyTRIO. Do not include secrets or raw sensitive tool payloads.
