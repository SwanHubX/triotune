# 训练共用流程与算法索引

本文件只说明各算法共用的 CLI 工作流、预算预览和产物检查。处理具体训练任务后，按下方索引读取对应算法指南；不要只依赖本文件拼训练参数。

只要任务涉及外部数据源或数据转换，必须同时读取 [训练数据准备与落盘](dataset-prep.md)，并在项目 `data/` 保存可重复运行的准备脚本和标准 JSONL。

## 所有算法共用的执行约定

### 先识别训练信号

| 用户手头的数据/目标 | 选择 | 参考文档 |
| --- | --- | --- |
| prompt 与目标回答、对话示范或图文示范 | SFT | [SFT 训练指南](sft.md) |
| prompt 与多个采样回答的任务奖励 | GRPO | [GRPO 训练指南](grpo.md) |
| 需要 PPO critic 或其他 PPO-family 目标 | GRPO 或指定 PPO preset | [GRPO / PPO-family 共用指南](grpo.md)；具体算法页见 [PPO](ppo.md)、[Dr.GRPO](drgrpo.md)、[LitePPO](liteppo.md)、[RLOO](rloo.md)、[REINFORCE](reinforce.md)、[REINFORCE baseline](reinforce_baseline.md)、[GSPO](gspo.md)、[SAPO](sapo.md)、[CISPO](cispo.md)、[DAPO](dapo.md) |
| 同一 prompt 下 chosen / rejected 回答对 | DPO | [DPO 训练指南](dpo.md) |
| prompt、学生在线生成、固定 teacher 打分 | OPD | [OPD 训练指南](opd.md) |

只有纯 prompt 加正确答案或评分字段、尚无 chosen/rejected 的数据，通常对应 GRPO，而不是 DPO。Agent 多轮工具轨迹请转到 `references/agentrl.md`。

### CLI 优先的工作流

1. 检查依赖、登录状态、模型权限和数据文件；不升级项目已锁定的依赖。SFT 用基础安装，DPO 需要 `triotune[dpo]`，PPO-family / GRPO / OPD 需要 `triotune[ppo]`，图像 SFT 需要 `triotune[vision]`。
2. 将用户数据映射为所选算法要求的行格式。敏感数据只检查字段、行数或脱敏样例；不要把整份数据打印到日志。
3. 简单场景直接用 CLI flags；需要完整算法参数、复用配置或难以表达的数据来源时写 YAML。命令行相对路径相对当前工作目录，YAML 中的本地路径相对 YAML 文件目录。
4. 每条训练命令默认显式加 `--output-dir ./outputs/<algorithm>-<run-name>`，将产物放在**启动命令时所在的当前目录**下的 `outputs/` 中。Triotune 会在指定父目录下为每次运行创建版本目录。SFT / RL 配置等价设置为 `output.output_dir: ./outputs/<algorithm>-<run-name>`；若用 `--config`，记住 YAML 输出路径相对配置文件。
5. 先在正式命令末尾加 `--print-config` 检查模型、数据、训练预算、算法参数、reward / teacher 和解析后的输出目录；预览不会校验数据行、tokenizer、图片、模型权限或远端训练是否可用。排除这些问题后再移除 `--print-config` 正式运行。
6. 用户没有给预算时，先建议低成本小规模运行并说明它只验证链路；用户已给正式预算时不要自行缩小。运行后检查退出状态、run 结果、指标和 checkpoint / sampler URI。

推荐的公共基线是明确设置 `--base-model`、`--train-dataset`、`--max-steps`、`--seed`、`--output-dir`；但不要替用户猜模型、字段名、算法预算或 reward 语义。需要时先询问缺失的关键业务信息，或根据仓库数据和已有案例给出带明示假设的可运行草案。

## 训练产物与排错检查

- 默认给每种训练指定 `./outputs/<algorithm>-<run-name>`；如果运行目录不同，`./outputs` 指向新的当前目录。不要默认为仓库固定绝对路径，也不要把数据集或缓存写入 outputs。
- 训练成功后检查输出目录中的配置、结果、训练日志和指标；确认 global step、实际训练样本数、关键 eval 指标、Train checkpoint 与 sampler checkpoint 状态。没有导出 sampler 时不要报告 sampler URI。
- `--print-config` 成功只说明参数合并通过。CLI 失败时按错误修正依赖、字段、文件路径或导入路径；reward / 自定义 Python 模块在启动远端训练前先检查导入和副作用。
- PPO / OPD 训练 URI、可续训 Train checkpoint 与推理用 sampler weights 是不同资源；恢复优化器用 `--resume-from`，从推理权重开始新训练用 `--weights-from`。详细规则见 `references/eval-and-ops.md`。
- 具体配置字段以仓库 `docs/source_cn/interfaces/configuration.md`、相应算法文档和当前 `triotune ... --help` 为准。不要将 PyTRIO 原生 SDK 参数、TRL/verl 参数或其他框架的 YAML 直接当作 Triotune 参数。
