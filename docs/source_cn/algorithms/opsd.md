# OPSD

[English](../../source_en/algorithms/opsd.md) · [文档目录](../index.md)

OPSD 使用固定的 step-0 teacher 提供 sampled-token logprob，以此训练 student。CLI 入口为 `triotune rl train --algorithm opsd`。可运行配方见 [OPSD 示例](../../../examples/opsd/README.md)。

## 训练流程

student 和 teacher 使用相同的基础模型。student 使用可训练的 LoRA client，teacher 使用另一个 sampling client，加载未修改的基础模型，或显式配置的 teacher checkpoint。teacher 在训练过程中保持固定。

每条数据行中，student 只接收由 problem 字段渲染出的 prompt，并进行 on-policy 采样。teacher 接收由 problem 和 reference solution 渲染出的特权 prompt，再接上同一条 student completion。teacher 使用 `compute_logprobs` 对 completion 评分，不会重新生成答案。

每个 completion token 的 detach advantage 为

$$
A_t = \text{kl\_coef}\left(\log p_{teacher}(a_t \mid x_t^{teacher}) - \log p_{behavior}(a_t \mid x_t^{student})\right)。
$$

只有 completion target 参与策略 loss，prompt 区间会被 mask。PyTRIO 使用 `importance_sampling` 或 `cispo`，随后更新 student。每次更新成功后都会丢弃旧 student sampler，下一批使用新权重快照采样。

## 数据与 prompt

每条训练和验证记录都必须包含非空的 problem 与 solution 文本。problem 会渲染到 student prompt。solution 只提供给 teacher prompt。

默认 student 模板为 `{problem}`，teacher 模板为 `{problem}\n{solution}`。模板只能引用 `problem` 和 `solution`。可使用 `data.dataset_columns` 或 `--dataset-columns` 将自定义数据列映射到这两个字段。

## 目标函数与实现边界

当前实现只传递 sampled token 的 logprob。接口不提供完整词表 logits，因此无法实现 full-vocabulary KL/JSD 或 vocabulary-level pointwise clipping。可选 CISPO 对 sampled-token importance ratio 做裁剪；importance ratio cap 不会改变 `importance_sampling` loss。

配置中包含 fixed、dynamic 和 EMA teacher 策略字段，但当前 Trainer 只运行固定 step-0 teacher。配置接受 token stabilization 字段，但当前 objective 尚未应用它。Student 和 teacher thinking 选项也保留在配置与 CLI 中，prompt 实际内容由模板控制。

## 指标与 checkpoint

训练和评估会记录 sampled reverse-KL、loss、优化器学习率、梯度范数和 token 数。`reporting.report_to` 支持 SwanLab、TensorBoard、W&B，也可以关闭上报。

Train checkpoint 和 sampler 导出都使用 `opsd` 算法标识。Sampler 导出用于推理，只包含 student 策略，不包含 teacher 或优化器状态。
