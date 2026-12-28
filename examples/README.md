# Examples

[中文](./README_CN.md) · [Documentation index](../docs/source_en/index.md)

Examples are runnable recipes for a specific algorithm or environment. Start with the task table below, then read the linked guide for prerequisites, data preparation, expected outputs, and evaluation. Unless a guide says otherwise, run commands from the repository root.

The environment-specific README files are currently maintained in English. The documentation index links to Chinese algorithm and workflow guides where available.

| Task | Recipe | Guide |
| --- | --- | --- |
| First SFT run | [Tiny dataset and CLI](./sft/README.md) | [SFT quickstart](../docs/source_en/get-started/quickstart.md) |
| Local image SFT | [Data generation and CLI/Python examples (中文)](./vision/README.md) | [Minimal recipe](./vision/sft.yaml) |
| GSM8K PPO | [Script and YAML](./ppo/gsm8k_ppo.py) | [PPO-family algorithms](../docs/source_en/algorithms/ppo-family.md) |
| GSM8K GRPO | [Script and YAML](./grpo/gsm8k_grpo.py) | [GRPO guide](../docs/source_en/algorithms/grpo.md) |
| GSM8K DPO | [Script and YAML](./dpo/gsm8k_dpo.py) | [DPO guide](../docs/source_en/algorithms/dpo.md) |
| GSM8K OPD | [Script and YAML](./opd/gsm8k_opd.py) | [OPD guide](../docs/source_en/algorithms/opd.md) |
| OPSD | [CLI recipe and local data](./opsd/README.md) | [OPSD guide](../docs/source_en/algorithms/opsd.md) |
| Calculator tool agent | [Training entry](./agent/calculator/train.py) | [Calculator guide](./agent/calculator/README.md) |
| WebShop GiGPO | [Training recipe](./gigpo/README.md) | [GiGPO guide](./gigpo/README.md) |
| WebShop AgentRL and OPD | [Training guide](./agent/webshop-tcod/README.md) | [Evaluation guide](./agent/webshop-tcod/eval/README.md) |
| ReViSQL AgentRL | [Training and evaluation](./agent/revisql/README.md) | [ReViSQL guide](./agent/revisql/README.md) |

## Before running an example

- Training recipes require valid PyTRIO credentials and access to the configured model.
- Environment examples can require additional system packages, datasets, or third-party services. Their guides list these requirements and provide local checks where available.
- Do not assume a run has been validated against a live service unless the guide says so. Local configuration checks and mocked smoke tests are identified separately from remote training.

For command syntax and configuration overrides, see the [CLI guide](../docs/source_en/interfaces/cli.md). For supported data sources and row formats, see the [dataset guide](../docs/source_en/guides/datasets.md).

The [Agent examples index](./agent/README.md) groups the environment-specific workflows separately.
