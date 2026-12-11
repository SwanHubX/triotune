# Configuration guide

[中文](../../source_cn/interfaces/configuration.md) · [Documentation index](../index.md)

Triotune accepts configuration through the SFT CLI, the RL and Agent CLIs, or Python config objects. Use this guide to choose an entry point and understand how overrides are applied. The [CLI guide](./cli.md) contains the command-specific options; algorithm pages explain fields that change training behavior.

## Choose an entry point

| Use case | Configuration entry |
| --- | --- |
| SFT command-line training | YAML or JSON file with triotune sft; supported flags override matching fields. |
| PPO-family, DPO, or prompt OPD | YAML with triotune rl train, or a Python PPOConfig, DPOConfig, or OPDConfig. |
| AgentRL training | YAML with triotune agent train, or Python AgentConfig and trainer objects. |
| Inference and evaluation | CLI config or direct command-line options; these commands do not construct a trainer or optimizer. |

## Override order

For RL and Agent training, Triotune loads the config file first, applies repeated `--set key=value` entries in order, then applies explicit CLI flags. A flag that is omitted leaves the file value unchanged. SFT uses its own parser: values provided on the command line override the YAML or JSON configuration, while omitted flags retain configured values.

Use `--print-config` to inspect the effective settings before starting a remote training request. The CLI guide documents which subcommands support it and what initialization it skips.

## Save and preview a recipe

After creating the training and validation JSONL files, save the following YAML as sft-demo.yaml in the repository root. Relative paths in the file start from that directory. [Create the sample files](../guides/datasets.md#train-on-your-own-data)

```yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
data:
  train_dataset: [./data/triotune-demo/train.jsonl]
  valid_dataset: [./data/triotune-demo/valid.jsonl]
  max_length: 256
  completion_only_loss: true
training:
  batch_size: 2
  max_steps: 1
  seed: 42
optimizer:
  learning_rate: 0.0001
evaluation:
  before_train: false
  after_train: true
checkpoint:
  sampler:
    enabled: true
    save_every: 0
```

Preview an override. The command prints the effective configuration and exits before loading data or initializing a client.

```bash
uv run triotune sft --config sft-demo.yaml --learning-rate 5e-5 --print-config
```

Check that optimizer.learning_rate is 0.00005 and training.max_steps is 1. Remove the preview flag to run with the same settings. To use the value in the recipe instead, omit the learning-rate flag as well.

| Setting | How to use it |
| --- | --- |
| model.name and model.lora_rank | Choose a model available on your PyTRIO service and the size of the LoRA adapter. |
| training.batch_size and training.max_steps | Choose rows per batch and the update limit. With two rows and a batch size of two, this SFT run does one update. |
| data.max_length and data.completion_only_loss | Cap the token sequence and supervise the completion. If truncation removes every supervised token, shorten the prompt or raise the length limit. |
| optimizer.learning_rate | Controls the size of parameter updates. Keep data and the validation settings fixed when comparing two values. |
| evaluation.after_train | Runs a validation pass on the separate validation file once training finishes. |
| checkpoint.sampler | With export enabled and an interval of zero, export sampler weights at normal completion. |
| checkpoint.resume_from | Restore from a local manifest or PyTRIO Train checkpoint URI. Train URIs restore optimizer state and infer step/data position from URI and batch size. |
| checkpoint.weights_from | Requires PyTRIO >=0.2.12. Initialize a new training client from a `trio://` sampler-weight URI. Optimizer and runtime state start from zero; it cannot be combined with checkpoint.resume_from. |

To find the complete set of flags and defaults for a command, use its help and check the effective configuration for your recipe. [CLI reference](./cli.md) · [Weight exports and training state](../guides/checkpoint-resume.md)

## Python configuration

PPO-family configuration supports two patterns:

- Start with PPOConfig.for_algorithm("grpo", ...) when you want preset defaults and then selected overrides.
- Use PPOConfig(...) when you want a complete explicit configuration. In this form, choose behavior through module fields such as actor and critic settings; do not assume the algorithm selector from a recipe YAML is applied automatically.

DPO and OPD use their corresponding config classes. See [PPO-family selection](../algorithms/ppo-family.md), [DPO](../algorithms/dpo.md), and [OPD](../algorithms/opd.md) for behavior-specific fields.

## Configuration paths

When a CLI config is loaded, local data and output paths are resolved relative to that config file. Hub dataset identifiers are resolved by the selected provider and should not be written as local relative paths. See the [dataset guide](../guides/datasets.md) for source syntax and provider selection.

## Find settings by task

| What you want to change | Where to start |
| --- | --- |
| Which tokens contribute to the SFT loss | Check the supervision masks and truncation settings in the [SFT guide](../algorithms/sft.md). |
| How rewards become PPO-family advantages | Pick a preset and check how it sets the critic and reward normalization. A full PPO configuration carried over from another run can override a GRPO preset. [PPO-family configuration](../algorithms/ppo-family.md#keep-the-two-configuration-methods-distinct) |
| How DPO scores preference pairs | Check the reference model and preference objective in the [DPO guide](../algorithms/dpo.md#reference-and-preference-objective). |
| How OPD scores student responses | Check the teacher and distillation objective in the [OPD guide](../algorithms/opd.md#teacher-and-distillation). |
| Which rows enter training and validation | Check source roles, splits, column mapping, and sample limits in the [dataset guide](../guides/datasets.md). |
| How often to save or change the learning rate | Check the step units and resume behavior in the [checkpoint guide](../guides/checkpoint-resume.md) and the [scheduler guide](../guides/learning-rate-schedules.md). |

Select the algorithm before inspecting its CLI options. For example, the DPO help lists preference training flags for the same command that also accepts GRPO and OPD recipes.

```bash
uv run triotune rl train --algorithm dpo --help
```

For Python, use the public configuration classes to look up accepted fields and defaults. The example YAML files contain recipe settings. [Configuration classes](../../../triotune/api/cli_args.py)
