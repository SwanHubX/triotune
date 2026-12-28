# OPSD 算法 CLI 训练改造方案

## 范围与实现边界

本方案将 OPSD 接入以下命令：

```bash
uv run triotune rl train --algorithm opsd
```

实现目标是基于 PyTRIO 公开 API 的 **sampled-token OPSD**。训练流程为：

1. 同一个基础模型分别作为 student 和固定的 step-0 teacher。
2. student 只接收 problem prompt，并使用当前 student sampler 生成 on-policy completion。
3. teacher 接收包含 problem 和 reference solution 的 privileged prompt，对同一条 student completion 调用 `compute_logprobs()`。
4. 本地计算每个 completion token 的 `kl_coef * (teacher_logprob - student_behavior_logprob)`。
5. 使用 PyTRIO `importance_sampling` 或兼容的 `cispo` loss 更新 student。
6. 更新完成后刷新 student sampler，下一批 rollout 使用新策略。

代码组织上，OPSD 作为 OPD 的 sampled-token 派生算法实现。共享的 phase module 扩展在 `triotune/trainer/opd/` 原有文件中，prompt renderer、`OPDTrainer` 和 `OPSDTrainer` 同处 `triotune/trainer/opd_trainer.py`。不新增 `triotune/trainer/opsd/` 子包或独立 `opsd_trainer.py`。

PyTRIO 的 `SamplingClient.compute_logprobs()` 返回与输入 token 对齐的 `list[float | None]`，表示实际 token 的 logprob。`TrainingClient.forward_backward_custom()` 接收目标 token 的 logprob 张量，不暴露 `[sequence_length, vocabulary_size]` 的完整 logits。因此本次改造不包含论文中的 full-vocabulary KL/JSD 和 vocabulary-level pointwise clipping。相关判断依据是 [SamplingClient API](https://docs.pytrio.com/api/SamplingClient#compute_logprobs)、[TrainingClient API](https://docs.pytrio.com/api/TrainingClient) 和 [compute_logprobs 指南](https://docs.pytrio.com/guide/advanced/compute_logprobs)。

## 修改清单

完成状态基于当前工作区代码核对。已完成表示计划行描述的核心路径已经实现，部分完成表示存在尚未接入运行流程的配置项或 Trainer 生命周期能力，未完成表示尚无对应实现或验证。

版本兼容性测试由 `.github/workflows/test.yaml` 执行。Python 单元测试矩阵覆盖 3.10、3.11、3.12、3.13 和 3.14。PyTRIO 兼容性矩阵覆盖 0.2.9、0.2.10、0.2.11、0.2.12、0.2.13 和 latest，并执行 OPSD compatibility、配置、loss、Trainer、checkpoint、sampler 相关测试。


| 修改部分 | 对应修改文件地址 | 细粒度修改位置 | 为什么要做这个修改 | 完成状态 |
| --- | --- | --- | --- | --- |
| CLI 算法注册与解析 | `/data/home/lxy/project/triotune/triotune/cli/rl.py` | `selected_train_algorithm`、`add_train_parser`、`resolve_settings` 的算法选择、`choices` 和白名单 | 让 `--algorithm opsd`、配置文件和 `--set algorithm=opsd` 统一选择 OPSD，并进入对应配置构造路径。 | 已完成 |
| OPSD CLI 参数 | `/data/home/lxy/project/triotune/triotune/cli/rl.py` | `OPSD_OPTIONS`、`_algorithm_options` 和 `add_train_parser` | 已路由问题/答案字段、KL 系数、rollout 长度与采样参数、采样并发、prompt 模板、thinking 选项和 loss 类型。teacher strategy 变体与 token stabilization 尚未完整接入 CLI。公共训练参数复用 `TRAIN_OPTIONS`。 | 部分完成 |
| CLI 配置构造 | `/data/home/lxy/project/triotune/triotune/cli/rl.py` | `resolve_settings` 中算法配置分支 | 为 `opsd` 构造 `OPSDConfig`，并保留 OPSD 自己的固定 teacher 配置语义。 | 已完成 |
| CLI Trainer 分派 | `/data/home/lxy/project/triotune/triotune/cli/rl.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `_run_preference_or_distillation` 选择 `OPSDTrainer` 并传入配置和数据集 | CLI 将 OPSD 配置与训练集交给同文件定义的 OPSD Trainer。 | 已完成 |
| OPSD 配置对象 | `/data/home/lxy/project/triotune/triotune/api/cli_args.py` | `OPSDConfig`、`OPSDRolloutConfig`、`OPSDTeacherConfig`、`OPSDObjectiveConfig` | 定义模型、数据、训练、rollout、teacher 策略、执行并发和 sampled-token objective 的类型化配置，并集中执行参数校验。 | 已完成 |
| OPSD rollout 配置 | `/data/home/lxy/project/triotune/triotune/api/cli_args.py` | `OPSDRolloutConfig` 与 OPSD 总配置的 rollout coercion | OPSD 使用独立 typed rollout module，包含 completion/总长度、stop、temperature、top-p 和 top-k 校验；OPD 采样约束保持原样。 | 已完成 |
| OPSD teacher 配置 | `/data/home/lxy/project/triotune/triotune/api/cli_args.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `OPSDTeacherConfig` 字段校验及 Trainer 初始化策略校验 | 配置对象声明 base-model/checkpoint、fixed、dynamic 和 EMA 选项，并校验固定、动态和 EMA 选项的互斥关系。当前运行入口按固定 step-0 teacher 执行。 | 已完成 |
| OPSD objective 配置 | `/data/home/lxy/project/triotune/triotune/api/cli_args.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd/loss.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd/execution.py` | `OPSDObjectiveConfig`、`opsd_advantages` 和 `OPSDExecutionPlan.update` | `kl_coef`、loss 类型和 importance ratio cap 已用于 sampled-token 更新。`token_stabilization` 目前只有配置校验，尚未接入 objective。 | 部分完成 |
| 数据字段校验 | `/data/home/lxy/project/triotune/triotune/utils/cli/train_data.py` | `load_training_data` 的 OPSD 字段校验 | OPSD 每条训练和验证记录需要 problem 与 reference solution。solution 只进入 teacher prompt，不应进入 student prompt 或直接作为 SFT label。 | 已完成 |
| 数据列映射 | `/data/home/lxy/project/triotune/triotune/api/cli_args.py` | `DatasetSourcesConfig`、`DatasetConfig` 的 columns 处理，及 `load_training_data` 的字段读取 | 允许用户把数据集中的自定义列映射到 OPSD 所需的 problem 和 solution 字段，避免要求所有数据集使用固定列名。 | 已完成 |
| Student prompt 构造 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `prepare_opsd_prompt` 的 student template 渲染和 `prepare_prompt` 调用 | student token 序列由 problem 字段和 student 模板产生，solution 不传入 student renderer。 | 已完成 |
| Teacher prompt 构造 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd/teacher_phase.py` | `prepare_opsd_prompt` 的 privileged template 和 OPSD teacher scoring | teacher prompt 含 problem 与 solution，scoring phase 将已有 student completion 追加到 teacher prompt 后做 teacher-forced scoring。 | 已完成 |
| Prompt/token contract | `/data/home/lxy/project/triotune/triotune/trainer/opd/contracts.py` | `OPSDPrompt`、`OPSDRollout`、`OPSDScoredRollout` | contract 校验 prompt/token 内容、行为 logprob 对齐、policy version 以及 teacher score/advantage 长度。 | 已完成 |
| Student rollout | `/data/home/lxy/project/triotune/triotune/trainer/opd/rollout.py` | `OPSDRolloutPhase.sample_prompt` | student sampler 按 OPSD rollout 设置采样，并记录 completion tokens、behavior logprobs、stop/truncation 状态和 policy version。 | 已完成 |
| Teacher scoring | `/data/home/lxy/project/triotune/triotune/trainer/opd/teacher_phase.py` | `OPSDTeacherPhase.score` 与 `score_completion_async` | teacher 只对现有 student completion 评分，并截取 completion 区间 logprob。 | 已完成 |
| Logprob 对齐与校验 | `/data/home/lxy/project/triotune/triotune/trainer/opd/contracts.py`、`/data/home/lxy/project/triotune/triotune/utils/scoring.py` | 复用或扩展 `completion_logprobs` 的长度、None 和有限值校验 | student completion tokens、student behavior logprobs 和 teacher completion logprobs 必须严格等长。缺失、非有限或错位的 logprob 必须在 optimizer 请求前失败。 | 已完成 |
| OPSD advantage 计算 | `/data/home/lxy/project/triotune/triotune/trainer/opd/loss.py` | `opsd_advantages` | 每个 completion token 计算 `kl_coef * (teacher_logprob - student_behavior_logprob)`，并校验输出有限。 | 已完成 |
| Prompt mask 和 Datum 构造 | `/data/home/lxy/project/triotune/triotune/trainer/opd/datum.py` | `build_opsd_datum` 对 `build_opd_datum` 的复用 | 使用 completion Datum builder 对 prompt target 和辅助 loss 字段做 mask，并保持自回归右移约定。 | 已完成 |
| PyTRIO importance sampling 更新 | `/data/home/lxy/project/triotune/triotune/trainer/opd/execution.py` | `OPSDExecutionPlan.update` 和 `run_update_async` | 通过 PyTRIO `importance_sampling`、`forward_backward_async` 和 optimizer step 执行 sampled-token 更新。 | 已完成 |
| 可选 CISPO 稳定化 | `/data/home/lxy/project/triotune/triotune/trainer/opd/execution.py`、`/data/home/lxy/project/triotune/triotune/api/cli_args.py` | loss 选择和 `LossSpec` clipping 配置 | `cispo` 对 sampled-token importance ratio 做 detached clipping。 | 已完成 |
| OPSD Trainer | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `OPSDTrainer` 初始化、`step_async`、`train_async`、`evaluate_async`、checkpoint、运行元数据和 `close` | 已提供训练、评估、checkpoint、sampler 导出、RunReporter/MetricsAPI 生命周期和资源清理入口。 | 已完成 |
| On-policy sampler 刷新 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | 每个 optimizer step 前后的 sampler 生命周期 | 当前 batch 的所有 rollout 必须来自同一个 student 权重版本。optimizer 完成后清理旧 sampler，下一 step 重新调用 `save_weights_and_get_sampling_client`。 | 已完成 |
| Teacher 资源初始化 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `OPSDTrainer.__init__` 的 student 与 teacher client 创建 | student 使用 LoRA training client，teacher 默认从相同 base model 创建固定 sampling client，并校验 tokenizer vocabulary。 | 已完成 |
| 批内异步编排 | `/data/home/lxy/project/triotune/triotune/trainer/opd/execution.py` | rollout/scoring 任务调度和 semaphore | student sample 与 teacher scoring 在题目之间异步并发，但同一题必须先完成 student sample，再进行 teacher scoring。并发限制需要分别或统一配置，并保持输入顺序稳定。 | 已完成 |
| 评估流程 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `OPSDTrainer.evaluate_async` | 验证集使用独立 student rollout、固定 teacher scoring 和 metrics reducer，不执行 optimizer update，并记录 sampled reverse-KL、completion token 数和有效样本数。 | 已完成 |
| 指标和运行元数据 | `/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py`、`/data/home/lxy/project/triotune/triotune/utils/lifecycle.py`、`/data/home/lxy/project/triotune/triotune/utils/artifacts.py` | `MetricsAPI`、`RunReporter`、`RunArtifacts` 的 OPSD metadata 和 metrics 路由 | 已记录 `opsd`、base model、fixed step-zero teacher、problem/solution 字段、KL 系数、loss 类型、采样参数、token 统计和 sampled reverse-KL。 | 已完成 |
| Checkpoint URI 识别 | `/data/home/lxy/project/triotune/triotune/utils/checkpoint.py` | `training_checkpoint_uri` 的算法正则 | 已加入 `opsd` URI 识别，并由 CLI resume 校验算法一致性。 | 已完成 |
| Checkpoint 状态字段 | `/data/home/lxy/project/triotune/triotune/utils/checkpoint.py` | `load_training_checkpoint` 的 state/runtime algorithm branches | `opsd` 纳入 behavior policy version、sampling seed offset、token counters、evaluation step 和 sampler URI 校验。Trainer 状态恢复复用 OPD manifest 格式。 | 已完成 |
| Checkpoint identity | `/data/home/lxy/project/triotune/triotune/utils/checkpoint.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `TrainingCheckpoint` identity 与 `OPSDTrainer` identity payload | identity 已包含模型、LoRA rank、problem/solution 字段、prompt 模板、teacher strategy、rollout、objective 和数据 provenance。 | 已完成 |
| Sampler checkpoint | `/data/home/lxy/project/triotune/triotune/utils/checkpoint.py`、`/data/home/lxy/project/triotune/triotune/trainer/opd_trainer.py` | `SamplerCheckpoint.from_config(..., "opsd")` 及最终导出分支 | OPSD sampler 使用 `opsd` 稳定命名，训练完成和周期导出均复用共享 sampler checkpoint 机制。 | 已完成 |
| 公共 API 导出 | `/data/home/lxy/project/triotune/triotune/api/__init__.py`、`/data/home/lxy/project/triotune/triotune/trainer/__init__.py`、`/data/home/lxy/project/triotune/triotune/__init__.py` | imports、兼容模块映射和 `__all__` | 让 `OPSDConfig`、`OPSDTrainer` 和 OPSD contract 可以从公共 Python API 使用，并保持包内导入路径一致。 | 已完成 |
| 安装包配置 | `/data/home/lxy/project/triotune/pyproject.toml` | `tool.setuptools.packages` 已包含 `triotune.trainer.opd` | OPSD 代码补充在已打包的 OPD package 内，不需要新增独立 package 声明。 | 已完成 |
| CLI 分派测试 | `/data/home/lxy/project/triotune/tests/test_train_cli_dispatch.py` | 在 DPO/OPD dispatch 测试附近增加 OPSD case | 验证 `--algorithm opsd` 构造正确配置、加载正确数据并调用 `OPSDTrainer`。 | 已完成 |
| CLI 参数矩阵测试 | `/data/home/lxy/project/triotune/tests/test_cli_parameter_matrix.py` | 算法列表、参数构造和配置类型判断 | 验证每个 OPSD CLI 参数都能解析并写入正确配置字段，不被错误路由到 OPD 或 PPO。 | 已完成 |
| 配置对象测试 | `/data/home/lxy/project/triotune/tests/test_trainer_config.py` | OPD 配置测试附近增加 OPSD 默认值和边界值测试 | 验证 problem/solution 字段、rollout、teacher strategy、loss 类型、并发和 checkpoint 配置的合法性。 | 已完成 |
| Prompt 和数据测试 | `/data/home/lxy/project/triotune/tests/test_opsd_data.py` | 新建文件，覆盖 problem/solution 字段、双 prompt 和数据错误 | 验证 student 看不到 solution，teacher 能看到 solution，缺字段、空字段和 token 超长都能提前失败。 | 已完成 |
| Loss 和 Datum 测试 | `/data/home/lxy/project/triotune/tests/test_opsd_loss.py` | 新建文件，覆盖 advantage、mask、右移和 loss 参数 | 验证 advantage 符号、KL 系数、prompt mask、completion 对齐和 importance ratio 参数。 | 已完成 |
| Trainer 测试 | `/data/home/lxy/project/triotune/tests/test_opsd_trainer.py` | 新建文件，覆盖初始化、rollout、teacher scoring、单步更新、评估和失败恢复 | 验证 teacher 不生成新轨迹、student sampler 逐步刷新、训练更新只发生在 completion token，并覆盖成功和失败路径。 | 已完成 |
| Checkpoint 测试 | `/data/home/lxy/project/triotune/tests/test_checkpoint_resume.py` | DPO/OPD checkpoint 测试附近增加 OPSD 恢复场景 | 验证 OPSD 的数据游标、策略版本、采样 seed 和固定 teacher 语义在恢复后保持一致。 | 已完成 |
| Sampler 导出测试 | `/data/home/lxy/project/triotune/tests/test_sampler_checkpoint.py` | 算法列表和 sampler save/resume 测试附近增加 `opsd` | 验证 OPSD student 权重的周期导出、最终导出、命名和 resume 兼容性。 | 已完成 |
| 算法文档 | `/data/home/lxy/project/triotune/docs/source_cn/algorithms/opsd.md`、`/data/home/lxy/project/triotune/docs/source_en/algorithms/opsd.md` | 新建 OPSD 算法说明 | 说明 sampled-token OPSD 的公式、数据格式、student/teacher prompt、固定 teacher、PyTRIO loss 和实现边界。 | 未完成 |
| CLI 配置文档 | `/data/home/lxy/project/triotune/docs/source_cn/interfaces/configuration.md`、`/data/home/lxy/project/triotune/docs/source_en/interfaces/configuration.md` | 新增 OPSD 配置章节 | 公开配置字段、默认值、字段路由和与 OPD 的差异。 | 未完成 |
| CLI 使用文档 | `/data/home/lxy/project/triotune/docs/source_cn/interfaces/cli.md`、`/data/home/lxy/project/triotune/docs/source_en/interfaces/cli.md` | 算法列表和 `rl train` 章节 | 增加 `--algorithm opsd` 命令示例，说明训练数据必须包含 problem 和 solution，并说明当前实现是 sampled-token 版本。 | 未完成 |
| 训练示例 | `/data/home/lxy/project/triotune/examples/opsd/` | 新建 README、YAML 配置、数据准备脚本和最小训练示例 | 提供可复现的 problem/solution 数据、student/teacher prompt 和 CLI 运行方式。 | 未完成 |
| 项目算法列表 | `/data/home/lxy/project/triotune/README.md` | Supported algorithms 表格和相关教程索引 | 对外声明 `opsd` 已支持，并明确其使用 sampled-token OPSD 目标。 | 未完成 |

## 不在本次改造范围内的内容

| 内容 | 原因 |
| --- | --- |
| PyTRIO 外部 SDK 或训练服务改造 | 现有公开 API 已支持 student sampling、teacher `compute_logprobs`、`importance_sampling`、`cispo` 和 optimizer step，足以实现 sampled-token OPSD。 |
| 完整词表 logits 导出 | `compute_logprobs()` 返回实际 token 的 logprob，TrainingClient 自定义 loss 接收目标 token logprob，不是完整 vocabulary logits。 |
| 论文 full-vocabulary KL/JSD | 当前 Triotune 和 PyTRIO 公共接口没有可用的 `[sequence_length, vocabulary_size]` teacher/student 分布输入。 |
| vocabulary-level pointwise clipping | 该裁剪需要每个位置的完整词表分布，当前 sampled-token 接口无法实现同一数学定义。 |
| `triotune agent train --algorithm opsd` | 本次需求只覆盖 `triotune rl train --algorithm opsd`。Agent 版本需要额外定义多轮 privileged context、workflow contract 和 action-level teacher scoring。 |

## 参考资料

- [OPSD 论文](https://arxiv.org/pdf/2601.18734)
- [PyTRIO OPSD 复现案例](https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/opsd/readme.md)
- [PyTRIO SamplingClient API](https://docs.pytrio.com/api/SamplingClient#compute_logprobs)
- [PyTRIO TrainingClient API](https://docs.pytrio.com/api/TrainingClient)
- [PyTRIO compute_logprobs 指南](https://docs.pytrio.com/guide/advanced/compute_logprobs)
- [PyTRIO 损失函数指南](https://docs.pytrio.com/guide/loss_fn)
