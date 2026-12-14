# Triotune documentation

[中文文档](../source_cn/index.md)

Triotune uses PyTRIO to train text models and tool-using agents. Start by training on the bundled sample, then use the exported checkpoint to generate a response. Once that works, bring your own data or call a trainer from Python.

## Run your first training job

Begin by following the [installation and login guide](./get-started/installation.md). Then use the [SFT quickstart](./get-started/quickstart.md) to train once and generate from the exported weights, or continue with the [training walkthrough](./tutorials/index.md) for GRPO, DPO, OPD, and base-versus-checkpoint evaluation.

## Train on your own data

Pick the workflow based on the signal you already have. Use a separate validation or test dataset to measure the result.

| What you have | Start here |
| --- | --- |
| Example inputs and the answers you want the model to produce | Use SFT. Prepare a JSONL file and run it with a small validation set. [Train on your own data](./guides/datasets.md#train-on-your-own-data) |
| Questions and a function that can score generated answers | Start with the [GRPO tutorial](./tutorials/grpo-gsm8k.md), then compare [PPO-family presets](./algorithms/ppo-family.md) if the reward or update requirements change. |
| Two responses per prompt and a preference between them | Use DPO. [Preference training](./tutorials/dpo-preference-training.md) |
| Prompts and a teacher that can score student responses token by token | Use on-policy distillation. [OPD tutorial](./tutorials/opd-distillation.md) |
| Tasks that require tools and a scorer for the completed episode | Run the Calculator agent to see how the workflow, reward, and training data fit together. [AgentRL walkthrough](./services/agentrl/index.md#minimal-runnable-recipe) |

Start with a few updates and use the [configuration guide](./interfaces/configuration.md) to inspect effective settings. Check the logs and validation metrics with the [run artifacts guide](./guides/logging-and-metrics.md) before increasing the run size.

## Generate, score, and connect from code

Use inference to read generated responses. To measure performance, supply a reference answer for each text input or a workflow scorer for Agent tasks. The evaluation guide includes complete examples and explains which output files to open. [Evaluate text and agents](./guides/training-and-evaluation.md)

Use the [Python API guide](./interfaces/python-api.md) to build training into an application. If the application already uses an OpenAI-compatible provider, follow the [OpenAI integration guide](./services/agentrl/openai-integration.md) to call it with tool functions or bind a workflow to a PyTRIO training snapshot.

## Look up details while you work

- Check supported flags in the [CLI reference](./interfaces/cli.md) and learn how overrides work in the [configuration guide](./interfaces/configuration.md).
- Look up file formats, column mapping, and Hugging Face or ModelScope sources. [Dataset guide](./guides/datasets.md)
- Read the [algorithm guides](./algorithms/index.md) and browse the [example catalog](../../examples/README.md).
- Use the [checkpoint guide](./guides/checkpoint-resume.md) to save and resume training state, and the [learning-rate schedule guide](./guides/learning-rate-schedules.md) to change how the learning rate evolves.
- Diagnose a setup or runtime failure. [Troubleshooting](./how-to/debug-common-errors.md)
- Read the [architecture overview](./concepts/architecture.md) to understand local and remote responsibilities, then see how trajectories enter updates in the [Agent training-data guide](./services/agentrl/rewards-and-trajectories.md).
- Find the [package overview](../../triotune/README.md), [trainer internals](../../triotune/trainer/README.md), and [AgentRL module notes](../../triotune/agentrl/README.md). For local verification commands, use the [training script checks](../../tests/scripts/README.md).
- Update older WebShop Agent OPD runs or verify the migration. [Agent OPD migration notes (Chinese)](../source_cn/services/agentrl/opd-migration.md)
