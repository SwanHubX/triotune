# Triotune 架构边界

[English](../../source_en/concepts/architecture.md) · [文档目录](../index.md)

Triotune 基于 PyTRIO 公共 API 组织客户端训练逻辑。Triotune 负责数据规范化、奖励与优势构造、token 级轨迹对齐、trainer 循环、评估请求和本地运行记录。PyTRIO 负责模型执行、分词、采样、优化和云端 checkpoint 存储。

Triotune 的训练接口覆盖文本工作流。可用模型、账号权限以及远端执行环境由连接的 PyTRIO 服务决定。[安装与兼容性](../get-started/installation.md)

## 一次训练更新的流程

1. Triotune 加载并校验数据。SFT 读取监督样本，DPO 读取偏好对，PPO 系列和 prompt OPD 根据 prompt 采样回答。AgentRL 还会执行工具并给 episode 打分。[数据格式](../guides/datasets.md#支持的数据集格式)
2. 训练器为 PyTRIO 构造损失所需的数据，包括 SFT 的监督 mask、PPO 系列的奖励与优势，以及 OPD 中固定教师给出的 token 分数。[算法指南](../algorithms/index.md)
3. PyTRIO 执行更新。Triotune 根据运行配置安排验证，并记录指标和 checkpoint。[运行产物与指标](../guides/logging-and-metrics.md)

## 哪些步骤可以重叠

PPO 系列的同步流程先采集一批样本，再更新策略，之后才采集下一批。启用异步预取后，训练器可以在更新当前批次时，用固定的策略快照采集下一批。快照带有策略版本，排队的 rollout 可按配置检查策略年龄。连续的训练更新仍按训练循环的顺序执行。[PPO 系列 rollout 调度](../algorithms/ppo-family.md#可选的异步-rollout)

AgentRL 还可以控制同时执行的 episode 数量。episode 并发控制采集内部的工作，rollout 调度控制采集与训练是否重叠。[AgentRL rollout 调度](../services/agentrl/rewards-and-trajectories.md#异步-rollout-调度)

接入自定义训练器或工作流可参考 [Python API](../interfaces/python-api.md) 和[包结构](../../../triotune/README.md)。
