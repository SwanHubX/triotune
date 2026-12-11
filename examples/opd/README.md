# GSM8K OPD

[Examples catalog](../README.md) · [Documentation index](../../docs/source_en/index.md)

This recipe samples student completions and scores them with a fixed teacher. Prepare prompt data and configure both model IDs as described in the [OPD guide](../../docs/source_en/algorithms/opd.md), authenticate with PyTRIO, and run from the repository root:

```bash
uv sync --locked --extra ppo
uv run trio login
uv run python examples/opd/gsm8k_opd.py \
  --config examples/opd/gsm8k_opd_args.yaml
```

See the [OPD tutorial](../../docs/source_en/tutorials/opd-distillation.md) for the task path and the algorithm guide for teacher scoring and output semantics.
