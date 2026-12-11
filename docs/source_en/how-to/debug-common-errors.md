# Troubleshooting

[中文](../../source_cn/how-to/debug-common-errors.md) · [Documentation index](../index.md)

When a run fails, check the stage where it stopped. A configuration preview checks how options are parsed. A local dataset preflight checks the file and row formats. A short remote run then exercises credentials, model access, and the tokenizer. [Preview a recipe](../interfaces/configuration.md#save-and-preview-a-recipe) · [Validate local rows](../guides/datasets.md#train-on-your-own-data)

If the preview and local data checks pass, run the PyTRIO status and model-list commands in the same environment as the trainer. For a failed run with artifacts, open the run record and training log to find the last completed step and the first reported error. [Check service access](../get-started/installation.md#check-the-service-and-model-access) · [Inspect run artifacts](../guides/logging-and-metrics.md#training-runs)

| Symptom | Check |
| --- | --- |
| The CLI rejects a config or produces unexpected values | Run the command with --print-config where supported. Check whether explicit CLI flags override YAML values and whether the command uses the expected algorithm. |
| A local dataset or output path is not found | Run from the documented working directory. CLI config paths are resolved relative to the config file; check the path and selected split in the [dataset guide](../guides/datasets.md). |
| A dataset loads zero usable rows | Inspect a sample row, confirm the declared format and column mapping, and check filtering and sample limits. See [supported dataset formats](../guides/datasets.md#supported-dataset-formats). |
| A training or sampling request is rejected | Confirm PyTRIO login, service availability, model permissions, and the model ID. Inspect the error returned by PyTRIO before changing trainer settings. |
| A checkpoint cannot resume training | `resume_from` accepts a local training-state manifest or a PyTRIO Train URI under `weights/`. Sampler URIs contain inference weights only and belong in `weights_from`. See [checkpoint compatibility](../guides/checkpoint-resume.md). |
| Evaluation refuses an existing output directory | Choose a new output path. Evaluation does not overwrite existing run directories. See the [evaluation guide](../guides/training-and-evaluation.md). |
| An Agent probe fails before training | Check the tokenizer template first, then validate task rows, tool schemas, workflow factory, and scorer. Use triotune agent probe --help and the [AgentRL guide](../services/agentrl/index.md). |

For a reportable issue, include the command, effective configuration with credentials removed, relevant run record, and whether the failure reproduces without contacting PyTRIO. Do not include secrets or raw sensitive tool payloads.
