# 常见问题排查

[English](../../source_en/how-to/debug-common-errors.md) · [文档目录](../index.md)

先确认任务停在哪一步。配置预览可以检查参数解析，本地数据检查可以确认文件和行格式。两项通过后，再用一次短训练检查凭据、模型权限和 tokenizer。[预览配方](../interfaces/configuration.md#保存并预览配方) · [校验本地数据](../guides/datasets.md#用自己的数据训练)

若配置和数据都通过，在训练所在的环境中运行 PyTRIO 状态检查和模型列表命令。如果失败运行已经写出产物，先从运行记录和训练日志里找最后完成的步数和第一条报错。[检查服务权限](../get-started/installation.md#确认服务和模型权限) · [检查运行产物](../guides/logging-and-metrics.md#训练运行)

| 现象 | 检查方法 |
| --- | --- |
| CLI 拒绝配置或实际参数与预期不同 | 在支持的命令中使用 --print-config。确认显式 CLI 参数是否覆盖 YAML，以及命令是否选中了预期算法。 |
| 找不到本地数据或输出路径 | 确认当前工作目录。CLI 配置中的本地路径相对于配置文件解析；检查路径和 split 设置，详见[数据集指南](../guides/datasets.md)。 |
| 数据集加载后没有可用数据行 | 检查样本行、格式声明和列映射，并确认过滤与采样限制。支持格式见[数据集指南](../guides/datasets.md#支持的数据集格式)。 |
| 训练或采样请求被拒绝 | 确认已登录 PyTRIO、服务可用、账号具有模型权限，且模型 ID 正确。先检查 PyTRIO 返回的错误，再调整 trainer 参数。 |
| Checkpoint 无法续训 | `resume_from` 可接收本地训练状态 manifest 或 `weights/` 下的 PyTRIO Train URI。sampler URI 只含推理权重，应传给 `weights_from`。详见[恢复兼容要求](../guides/checkpoint-resume.md)。 |
| 评测提示输出目录已存在 | 选择新的输出路径。评测不会覆盖现有运行目录，详见[评测指南](../guides/training-and-evaluation.md)。 |
| Agent probe 在训练前失败 | 先检查 tokenizer template，再检查任务行、工具 schema、workflow factory 和 scorer。可用 triotune agent probe --help 查看参数，并参考 [AgentRL 指南](../services/agentrl/index.md)。 |

提交问题时请提供运行命令、移除凭据后的有效配置、相关运行记录，以及失败是否需要连接 PyTRIO 才能复现。不要附带密钥或敏感工具参数。
