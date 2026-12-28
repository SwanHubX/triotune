# 训练案例

[English](./README.md) · [文档目录](../docs/source_cn/index.md)

案例是针对特定算法或环境的可运行配方。先按任务选择案例，再查看对应指南中的前置条件、数据准备、预期产物和评估步骤。除非指南另有说明，命令均在仓库根目录执行。

环境专属案例 README 目前主要使用英文；[中文文档目录](../docs/source_cn/index.md)会优先链接已有的中文算法和工作流指南。

| 任务 | 配方 | 指南 |
| --- | --- | --- |
| 首次运行 SFT | [小数据集与 CLI](./sft/README.md) | [SFT 快速开始](../docs/source_cn/get-started/quickstart.md) |
| 本地图片 SFT | [数据生成与 CLI/Python 示例](./vision/README.md) | [最小配方](./vision/sft.yaml) |
| GSM8K PPO | [脚本与 YAML](./ppo/gsm8k_ppo.py) | [PPO 系列算法](../docs/source_cn/algorithms/ppo-family.md) |
| GSM8K GRPO | [脚本与 YAML](./grpo/gsm8k_grpo.py) | [GRPO 指南](../docs/source_cn/algorithms/grpo.md) |
| GSM8K DPO | [脚本与 YAML](./dpo/gsm8k_dpo.py) | [DPO 指南](../docs/source_cn/algorithms/dpo.md) |
| GSM8K OPD | [脚本与 YAML](./opd/gsm8k_opd.py) | [OPD 指南](../docs/source_cn/algorithms/opd.md) |
| OPSD | [CLI 配方与本地数据](./opsd/README.md) | [OPSD 指南](../docs/source_cn/algorithms/opsd.md) |
| Calculator 工具 Agent | [训练入口](./agent/calculator/train.py) | [Calculator 指南](./agent/calculator/README.md) |
| WebShop GiGPO | [训练配方](./gigpo/README.md) | [GiGPO 指南](./gigpo/README.md) |
| WebShop AgentRL 与 OPD | [训练指南](./agent/webshop-tcod/README.md) | [评测指南](./agent/webshop-tcod/eval/README.md) |
| ReViSQL AgentRL | [训练与评估](./agent/revisql/README.md) | [ReViSQL 指南](./agent/revisql/README.md) |

## 运行前须知

- 训练配方需要有效的 PyTRIO 凭据以及配置模型的访问权限。
- 环境案例可能需要额外系统依赖、数据集或第三方服务。对应指南会列出要求，并在适用时提供本地检查步骤。
- 不要将本地配置检查或 mock smoke test 当成真实服务训练验证；指南会分别说明验证范围。

命令和配置覆盖方式见 [CLI 使用指南](../docs/source_cn/interfaces/cli.md)，数据源和行格式见[数据集指南](../docs/source_cn/guides/datasets.md)。

环境专属 Agent 案例另见 [Agent 案例索引](./agent/README.md)。
