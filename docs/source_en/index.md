# Triotune documentation

[中文文档](../source_cn/index.md)

Triotune uses PyTRIO to train text models and tool-using agents. Start by training on the bundled sample, then use the exported checkpoint to generate a response. Once that works, bring your own data or call a trainer from Python.

## Run your first training job

Set up Python, sign in to PyTRIO, and check that the service offers the model you want to train. The quickstart walks through a one-step SFT run and shows how to use the exported weights. The training walkthrough continues with GRPO, DPO, OPD, and a base-versus-checkpoint evaluation. [Installation and login](./get-started/installation.md) · [Train and generate](./get-started/quickstart.md) · [Training walkthrough](./tutorials/index.md)

## Train on your own data

Pick the workflow based on the signal you already have. Use a separate validation or test dataset to measure the result.

| What you have | Start here |
| --- | --- |
| Example inputs and the answers you want the model to produce | Use SFT. Prepare a JSONL file and run it with a small validation set. [Train on your own data](./guides/datasets.md#train-on-your-own-data) |
| Questions and a function that can score generated answers | Use the GRPO tutorial, then compare other PPO-family presets if the reward or update requirements change. [GRPO tutorial](./tutorials/grpo-gsm8k.md) · [PPO-family guide](./algorithms/ppo-family.md) |
| Two responses per prompt and a preference between them | Use DPO. [Preference training](./tutorials/dpo-preference-training.md) |
| Prompts and a teacher that can score student responses token by token | Use on-policy distillation. [OPD tutorial](./tutorials/opd-distillation.md) |
| Tasks that require tools and a scorer for the completed episode | Run the Calculator agent to see how the workflow, reward, and training data fit together. [AgentRL walkthrough](./services/agentrl/index.md#minimal-runnable-recipe) |

Start with a few updates and inspect the effective configuration. Then check the log and validation metrics before increasing the run size. [Choose parameters](./interfaces/configuration.md) · [Read metrics and outputs](./guides/logging-and-metrics.md)

## Generate, score, and connect from code

Use inference to read generated responses. To measure performance, supply a reference answer for each text input or a workflow scorer for Agent tasks. The evaluation guide includes complete examples and explains which output files to open. [Evaluate text and agents](./guides/training-and-evaluation.md)

Use the Python API to build training into an application. If your application already uses an OpenAI-compatible provider, the integration guide shows how to call that provider with tool functions and how to bind a separate workflow to a PyTRIO training snapshot. [Python training](./interfaces/python-api.md) · [OpenAI integration](./services/agentrl/openai-integration.md)

## Look up details while you work

- Check supported flags and how configuration overrides are applied. [CLI reference](./interfaces/cli.md) · [Configuration](./interfaces/configuration.md)
- Look up file formats, column mapping, and Hugging Face or ModelScope sources. [Dataset guide](./guides/datasets.md)
- Read algorithm guides and browse runnable recipes. [Algorithms](./algorithms/index.md) · [Example catalog](../../examples/README.md)
- Save training state, resume, or change how learning rates evolve. [Checkpoint and resume](./guides/checkpoint-resume.md) · [Learning-rate schedules](./guides/learning-rate-schedules.md)
- Diagnose a setup or runtime failure. [Troubleshooting](./how-to/debug-common-errors.md)
- Understand what runs locally and how trajectories enter updates. [Architecture](./concepts/architecture.md) · [Agent execution and training data](./services/agentrl/rewards-and-trajectories.md)
- Find package internals and local verification commands. [Package overview](../../triotune/README.md) · [Trainer internals](../../triotune/trainer/README.md) · [AgentRL module](../../triotune/agentrl/README.md) · [Training script checks](../../tests/scripts/README.md)
- Update older WebShop Agent OPD runs or verify the migration. [Agent OPD migration notes (Chinese)](../source_cn/services/agentrl/opd-migration.md)
