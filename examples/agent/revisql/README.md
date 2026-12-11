# ReViSQL AgentRL

[Documentation index](../../../docs/source_en/index.md) · [AgentRL guide](../../../docs/source_en/services/agentrl/index.md) · [Examples catalog](../../README.md)

This example reproduces the ReViSQL training method with Qwen3.8-27B through
PyTRIO. It keeps the Text-to-SQL environment, rewards, checkpoint selection,
and evaluation outside the Triotune package.

## Layout

```text
config/                    validated Python and YAML experiment settings
data.py                    parquet loading and model prompt
environment.py             SQLite sandbox, tools, and action protocol
reward/                    grading, reward shaping, and VeriEQL integration
eval/                      greedy and SC-16 checkpoint evaluation
checkpoint.py              training-time best checkpoint selection
train.py                   training command-line entry point
```

The configuration loader discovers the repository root from pyproject.toml and
the Triotune source package. All relative YAML paths are converted to absolute
paths independently of the current working directory.

## Setup

Install the locked environment, PPO dependencies, and the pinned VeriEQL
runtime dependencies.

```bash
uv sync --locked --extra ppo --extra revisql
```

Configure valid PyTRIO credentials for the current process. Install the stable
VeriEQL v1.0 source and dependencies when formal-equivalence shaping is enabled.

```bash
git clone --branch v1.0 https://github.com/VeriEQL/VeriEQL.git data/revisql/VeriEQL
export VERIEQL_PATH="$PWD/data/revisql/VeriEQL"
```

The default configuration expects these assets:

```text
data/revisql/after_cleaning/bird-verified-train.parquet
data/revisql/evaluation/val_test.parquet
data/revisql/databases/train/train_databases
data/revisql/databases/minidev/MINIDEV/dev_databases
```

Validate paths, model settings, and row counts without a remote request.

```bash
uv run python examples/agent/revisql/train.py --check-config
```

## Smoke test

Run the local one-update training test with a fake PyTRIO client and temporary
SQLite database.

```bash
uv run python -m unittest tests.test_revisql_agent_example -v
```

Optionally run one real remote update after the local test succeeds.

```bash
uv run python examples/agent/revisql/train.py --steps 1 --train-limit 64
```

## Training

Run the article-aligned CISPO configuration.

```bash
examples/agent/revisql/scripts/run-cispo-training.sh
```

Run the dedicated GRPO configuration. It keeps data, rewards, group size, and
optimizer settings aligned with CISPO, while writing checkpoints and metrics to
`output/revisql-agent-grpo` so the two runs cannot overwrite each other.

```bash
examples/agent/revisql/scripts/run-grpo-training.sh
```

Both launchers forward extra arguments to `train.py`, so a GRPO smoke run is:

```bash
examples/agent/revisql/scripts/run-grpo-training.sh --steps 1 --train-limit 64
```

Both trainer YAML files enable `checkpoint.sampler`. The current
`sampler.save_every: 0` exports inference weights only after successful
training completion; use a positive value for periodic global-step exports.
Omitting `sampler.ttl_seconds` or setting it to `null` delegates retention to
PyTRIO. These settings belong in the YAML and are not launcher flags.

Other controlled algorithm overrides remain available through the shared
training entry point.

```bash
uv run python examples/agent/revisql/train.py --algorithm drgrpo
uv run python examples/agent/revisql/train.py --algorithm gspo
```

The output directory contains the training report, episode trace, metrics, and
best checkpoint manifest. Increase sql_timeout_seconds in the YAML file if the
official gold queries exceed 30 seconds on the local storage system.

## Evaluation

Use the checkpoint URI from best_checkpoint.json.

```bash
uv run python -m examples.agent.revisql.eval \
  --checkpoint trio://YOUR_CHECKPOINT \
  --mode greedy \
  --output output/revisql-agent/greedy.json
```

Run execution-result majority voting over 16 samples.

```bash
uv run python -m examples.agent.revisql.eval \
  --checkpoint trio://YOUR_CHECKPOINT \
  --mode sc16 \
  --output output/revisql-agent/sc16.json
```

The 27B experiment reproduces the method and algorithm comparison, not the
published Kimi-K2.6 accuracy.
