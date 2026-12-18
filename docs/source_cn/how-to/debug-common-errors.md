# 常见问题排查

[English](../../source_en/how-to/debug-common-errors.md) · [文档目录](../index.md)

先确认任务停在哪一步。用[配置预览](../interfaces/configuration.md#保存并预览配方)检查参数解析，再[校验本地数据行](../guides/datasets.md#用自己的数据训练)检查文件和行格式。两项通过后，再用一次短训练检查凭据、模型权限和 tokenizer。

若配置和数据都通过，在训练环境中运行 PyTRIO 状态检查和模型列表命令，并参考[服务权限说明](../get-started/installation.md#确认服务和模型权限)。如果失败运行已经写出产物，按[运行产物指南](../guides/logging-and-metrics.md#训练运行)查找最后完成的步数和第一条报错。

| 现象 | 检查方法 |
| --- | --- |
| CLI 拒绝配置或实际参数与预期不同 | 在支持的命令中使用 --print-config。确认显式 CLI 参数是否覆盖 YAML，以及命令是否选中了预期算法。 |
| 找不到本地数据或输出路径 | 确认当前工作目录。CLI 配置中的本地路径相对于配置文件解析；检查路径和 split 设置，详见[数据集指南](../guides/datasets.md)。 |
| 数据集加载后没有可用数据行 | 检查样本行、格式声明和列映射，并确认过滤与采样限制。支持格式见[数据集指南](../guides/datasets.md#支持的数据集格式)。 |
| 训练或采样请求被拒绝 | 确认已登录 PyTRIO、服务可用、账号具有模型权限，且模型 ID 正确。先检查 PyTRIO 返回的错误，再调整 trainer 参数。 |
| 创建训练客户端时 rank 被拒绝 | 检查 SDK 错误的 `details`。`triotune_training_request` 提供请求的 `model`、`rank` 和 `component`，服务返回的限制保留在原有字段中。根据服务提供的模型限制调整 LoRA rank。 |
| 单条训练样本超过服务限制 | PyTRIO 0.2.13 使用 `validation.training_sample_too_long` 或 `validation.training_sample_too_large` 报告超限，`details` 包含 `sample_index` 及对应的 `max_seq_len` 或 `max_tokens_per_request`。检查送入 SDK 的 token 长度和数据预处理配置。 |
| Checkpoint 无法续训 | `resume_from` 可接收本地训练状态 manifest 或 `weights/` 下的 PyTRIO Train URI。sampler URI 只含推理权重，应传给 `weights_from`。详见[恢复兼容要求](../guides/checkpoint-resume.md)。 |
| 评测提示输出目录已存在 | 选择新的输出路径。评测不会覆盖现有运行目录，详见[评测指南](../guides/training-and-evaluation.md)。 |
| Agent probe 在训练前失败 | 先检查 tokenizer template，再检查任务行、工具 schema、workflow factory 和 scorer。可用 triotune agent probe --help 查看参数，并参考 [AgentRL 指南](../services/agentrl/index.md)。 |

PyTRIO 0.2.13 会按模型的样本数和请求 token 上限拆分一个逻辑训练 batch。各分片共用逻辑 batch 的归一化总量，一次 TrioTune 更新的 optimizer step 数由算法决定。PPO 的每个算法 minibatch 分别对应优化器更新。单条超长样本会触发 SDK 的结构化校验错误。

提交问题时请提供运行命令、移除凭据后的有效配置、相关运行记录，以及失败是否需要连接 PyTRIO 才能复现。不要附带密钥或敏感工具参数。
