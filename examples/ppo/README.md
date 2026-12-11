# GSM8K PPO

[Examples catalog](../README.md) · [Documentation index](../../docs/source_en/index.md)

This recipe trains PPO with an independent critic. Prepare the GSM8K JSONL files using the instructions in the [PPO-family guide](../../docs/source_en/algorithms/ppo-family.md#ppo-training-example), then run from the repository root:

```bash
uv sync --locked --extra ppo
uv run trio login
uv run python examples/ppo/gsm8k_ppo.py \
  --config examples/ppo/gsm8k_ppo_args.yaml
```

The YAML file records the model, data, rollout, evaluation, and checkpoint settings. For algorithm choices and update semantics, see [PPO-family algorithms](../../docs/source_en/algorithms/ppo-family.md). For the related GRPO recipe, see [examples/grpo](../grpo/README.md).
