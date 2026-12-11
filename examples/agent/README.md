# Agent examples

[Examples catalog](../README.md) · [Documentation index](../../docs/source_en/index.md)

Choose an environment-specific workflow below. Each guide lists its external dependencies, data preparation, training command, and evaluation path.

| Environment | Guide | Main task |
| --- | --- | --- |
| Calculator | [Calculator AgentRL](./calculator/README.md) | Tool calling, episode rewards, PPO-family training, and evaluation |
| ReViSQL | [ReViSQL AgentRL](./revisql/README.md) | Text-to-SQL execution rewards, VeriEQL shaping, and checkpoint evaluation |
| WebShop | [WebShop AgentRL](./webshop-tcod/README.md) | GRPO teacher training, OPD, and teacher-conditioned distillation |
| WebShop evaluation | [Before-training evaluation](./webshop-tcod/eval/README.md) | Evaluate a checkpoint in the prepared official environment |

For workflow and trajectory contracts, start with the [AgentRL guide](../../docs/source_en/services/agentrl/index.md). For command-line Agent runs, see the [CLI reference](../../docs/source_en/interfaces/cli.md).
