# GSM8K DPO

[Examples catalog](../README.md) · [Documentation index](../../docs/source_en/index.md)

Prepare preference rows with prompt, chosen, and rejected content as described in the [DPO guide](../../docs/source_en/algorithms/dpo.md). Install the local loss dependency, authenticate with PyTRIO, and run from the repository root:

```bash
uv sync --locked --extra dpo
uv run trio login
uv run python examples/dpo/gsm8k_dpo.py \
  --config examples/dpo/gsm8k_dpo_args.yaml
```

For the task walkthrough, see the [DPO tutorial](../../docs/source_en/tutorials/dpo-preference-training.md). The algorithm guide documents reference scoring and preference objectives.
