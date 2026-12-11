# Calculator AgentRL

[Documentation index](../../../docs/source_en/index.md) · [AgentRL guide](../../../docs/source_en/services/agentrl/index.md)

This example trains and evaluates a multi-turn agent that uses an addition tool. The workflow, scorer, and configuration are in this directory; model sampling and optimization run through PyTRIO. Run commands from the repository root.

## Files

| File | Purpose |
| --- | --- |
| train.py | Tokenizer check, workflow probe, training, and checkpoint evaluation |
| agent.py | Tool definition, workflow, and episode scorer |
| config.yaml | Training and AgentRL settings |
| baseline.py and baseline.yaml | Small local baseline and its settings |
| async_cli.yaml and async_tasks.jsonl | CLI configuration for asynchronous collection |

## Check the workflow

Install the PPO dependencies and authenticate with PyTRIO:

```bash
uv sync --locked --extra ppo
uv run trio login
```

Check the tokenizer template and run a probe before starting a remote update:

```bash
uv run python examples/agent/calculator/train.py --mode tokenizer
uv run python examples/agent/calculator/train.py --mode probe
```

## Train and evaluate

Run the configured training workflow:

```bash
uv run python examples/agent/calculator/train.py --mode train
```

The command prints the resulting checkpoint URI. Evaluate a saved actor with:

```bash
uv run python examples/agent/calculator/train.py \
  --mode evaluate \
  --checkpoint "trio://YOUR_RUN/weights/YOUR_CHECKPOINT"
```

Evaluation uses the same workflow and scorer and writes episode traces to the configured output path. The exact checkpoint URI and output path depend on the run configuration.

See the [AgentRL guide](../../../docs/source_en/services/agentrl/index.md) for reward design, trajectory contracts, asynchronous collection, and evaluation details. See the [CLI guide](../../../docs/source_en/interfaces/cli.md#agent-train-agentrl-training) for YAML-based agent training.
