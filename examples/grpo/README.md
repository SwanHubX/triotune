# GSM8K GRPO

[Examples catalog](../README.md) · [Documentation index](../../docs/source_en/index.md)

Prepare the GSM8K train and test JSONL files using the [GRPO guide](../../docs/source_en/algorithms/grpo.md#prepare-gsm8k-data). Authenticate with PyTRIO, then run from the repository root:

```bash
uv sync --locked --extra ppo
uv run trio login
uv run python examples/grpo/gsm8k_grpo.py \
  --config examples/grpo/gsm8k_grpo_args.yaml
```

The example uses the GRPO preset with a task reward. See the [GRPO tutorial](../../docs/source_en/tutorials/grpo-gsm8k.md) for the shortest run path and the [algorithm guide](../../docs/source_en/algorithms/grpo.md) for configuration behavior.
