# OPSD quickstart

[Examples catalog](../README.md) · [OPSD guide](../../docs/source_en/algorithms/opsd.md)

This recipe includes small local training and validation files with separate problem and solution fields. It trains a student with a fixed step-zero teacher built from the same base model.

Run from the repository root:

```bash
uv sync --locked
uv run trio login
uv run triotune rl train --config examples/opsd/config.yaml
```

To inspect the resolved settings before connecting to the training service, add `--print-config` to the command. Replace the tiny files with data from your task before using the example for a real run.

The configuration uses a local sampler export and writes run artifacts below output/opsd-demo. Change reporting.report_to to swanlab, tensorboard, or wandb to select an experiment backend.
