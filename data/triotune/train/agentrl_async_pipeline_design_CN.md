# TrioTune AgentRL 统一异步 rollout 方案

本文定义 AgentRL 与普通 PPO-family 训练共用异步调度的目标、边界和实施顺序。当前普通 `PPOTrainer.train()` 已有可选单槽 rollout 预取；`AgentTrainingLoop` 也已有独立的固定快照采集重叠实现。本文将二者收敛到相同的调度契约，并为 `triotune agent train` CLI 和 Agent checkpoint 恢复规定后续接口。本文是设计方案，不表示下述 CLI、恢复能力或 AgentOPD 异步路径已经实现。

## 1. 目标与范围

首要目标是让普通文本 PPO-family 和多轮 AgentRL 共用**有界、FIFO、串行更新**的 rollout 调度规则，同时保留各自的采样、轨迹构造、奖励和训练目标。

| 入口或行为 | 目标约定 |
| --- | --- |
| `PPOTrainer.train()` | 保留现有同步默认和单槽异步实现。使用共享调度器时不改变 `generate_rollouts()`、reward、动态采样、`PPOTrainer.step()` 和 checkpoint 语义。 |
| `AgentTrainingLoop.train()` | 保留同步默认；单槽异步使用相同调度语义，显式多槽配置在共享调度器支持前沿用现有 Agent 路径。采集单元仍是完整 episode 候选组，更新仍调用 `PPOTrainer.step()`。 |
| `AgentRolloutWorkflow` | 继续负责多轮采样、工具与环境交互、scorer、失败分类、轨迹导出和全局 episode 并发上限。调度器不接管这些职责。 |
| Agent CLI | `triotune agent train` 将 agent workflow、PPO 配置和 rollout 调度配置组装成现有 API 对象。CLI 不复制训练循环。 |
| Agent 完整恢复 | 以已提交的 episode 输入位置为 checkpoint 边界。采集中和已预取未消费的 episode 在恢复后重采。 |
| AgentOPD | 保持现有同步 fresh-rollout 契约。只有 OPD 明确支持采样版本滞后和相应校正后，才讨论跨更新预取。 |
| Agent 多槽预取 | 保留现有 `AgentConfig` 可配置容量与年龄。首轮共享调度接入优先覆盖单槽，未迁移的多槽配置继续走现有 Agent 调度器。 |
| 跨版本长 episode | 不纳入首版。所有 turn 继续绑定同一策略快照。 |

**统一范围是调度和配置语义。** PPO 的 prompt 采样与 Agent 的环境 episode 采集保持各自适配器；PPO/GRPO 等损失、奖励归约和 OPD 教师评分不合并。

## 2. 当前实现与缺口

| 当前入口 | 已有能力 | 统一时需要处理的差异 |
| --- | --- | --- |
| PPO 同步 | `PPOTrainer.train()` 顺序采样、更新、评估与保存。 | 保持同步默认与现有顺序。 |
| PPO 异步 | `run_rollout_pipeline()` 提供未来批次预取、快照版本、FIFO 消费、时序指标和取消清理。异步恢复还维护读取与提交游标，并在保存边界发布 checkpoint。 | 作为共享调度接口的现有实现基线。 |
| Agent 同步 | `_collect()` 固定一个策略快照完成完整候选组、动态补采和 episode 评分，再执行 `_update()`。更新复用 PPO trainer。 | 保留 Agent 专属 collection 和 update 回调。 |
| Agent 异步 | `_train_overlapped()` 已将固定快照采集与串行 PPO 更新重叠，并按容量维护待处理任务。它自行管理调度和清理，尚未复用 PPO 的共享流水线。 | 单槽配置迁入共享调度器。现有大于 1 的容量在通用多槽支持完成前继续走旧路径，不静默降级。 |
| Agent checkpoint | 开启完整 checkpoint 时拒绝 `async_rollouts`；异步训练也拒绝 `stop_after_step`。Agent 暂无异步读取/提交位置分离。 | 补齐提交游标与恢复后，才开放异步 checkpoint 和 pause。 |
| AgentOPD | 独立循环要求每次更新使用当前学生策略的新 episode，随后做 teacher scoring 和 OPD update。`AgentConfig.async_rollouts` 当前会被拒绝。 | 保持同步。共享 task 清理等无采样版本语义的工具可以复用，异步预取需另行证明 OPD 目标允许。 |

现有代码位置：[PPO 调度器](../../../triotune/trainer/rollout_pipeline.py) · [PPO 训练入口](../../../triotune/trainer/rl_trainer.py) · [Agent 调度器](../../../triotune/agentrl/training/loop.py) · [Agent 配置](../../../triotune/agentrl/config.py) · [AgentOPD 调度器](../../../triotune/agentrl/training/opd.py)

## 3. 参考框架与取舍

| 参考 | 可借鉴机制 | TrioTune 首版取舍 |
| --- | --- | --- |
| [AReaL asynchronous RL](https://github.com/inclusionAI/AReaL/blob/main/docs/en/algorithms/async.md) | 明确控制采样策略年龄，区分同步和异步，并讨论在途 rollout 造成的 off-policy 偏差。 | 采用逐批 policy version 与硬 staleness 上限。首版不做一条 Agent episode 跨多个权重版本，也不做 token 级 stale mask。 |
| [SkyRL one-step off-policy pipeline](https://docs.skyrl.ai/docs/tutorials/one_step_off_async) | 生成和训练由独立循环推进，通过有界队列传递已完成轨迹，并协调权重同步。 | 采用已有共享调度器的单消费者、单预取槽和 FIFO，避免引入跨进程队列及新权重同步协议。 |
| [SkyRL fully async training](https://docs.skyrl.ai/docs/tutorials/fully_async) | 以全局缓冲区、staleness controller、生成 worker 和训练触发量控制吞吐及策略年龄。 | 把多 worker 和动态全局队列列为后续演进。当前 Agent workflow 已有全局并发 semaphore，首版继续使用。 |
| TrioTune PPO 异步训练入口 | `run_rollout_pipeline()` 提供固定快照、批次校验、FIFO、时序和 task 清理；PPO caller 管理保存/评估边界与 checkpoint 游标。 | 复用调度入口或抽象出的等价接口，Agent collector 作为 `collect(snapshot)` 适配器。 |
| TrioTune Agent 异步循环 | 固定快照贯穿多轮 episode，候选组完整采集，动态补采和 FIFO 更新。 | 保留现有 Agent collection 与 workflow 语义，去除重复的外层调度控制。 |

AReaL 对部分 rollout 可在不同策略版本上续采，SkyRL fully async 可由多个 generation worker 持续填充队列。这些方式会改变 Agent 多轮 episode 内行为策略的来源或增大过期批次数量，需要额外的 token/turn 级版本记录、校正方法和环境状态恢复。首版保持一条 episode 由一个不可变快照完成。

## 4. 统一调度契约

### 4.1 组件边界

```mermaid
flowchart LR
    P[PPO collector] --> S[Shared rollout scheduler]
    A[Agent episode collector] --> S
    F[Snapshot factory] --> S
    S --> C[Serialized consumer]
    C --> T[PPOTrainer.step]
```

调度器只管理训练批次的快照、任务、队列顺序、版本年龄、生命周期与计时。调用方提供以下能力：

| 调度回调 | PPO 适配器 | Agent 适配器 |
| --- | --- | --- |
| `snapshot()` | 导出 PPO sampling client 和当前 `global_step`。 | 调用 `create_sampling_snapshot()`，生成 `SamplingSnapshot`。 |
| `collect(snapshot)` | 通过现有 rollout collector 采样 prompt group。 | 通过 `_collect(rows, snapshot)` 完成 episode、补采和轨迹导出。 |
| `validate(batch)` | 检查 PPO trajectory 的 snapshot、policy version、组完整性和数据范围。 | 检查 episode、turn、export trajectory 的 `snapshot_id`、`policy_version` 和候选组。 |
| `consume(batch)` | 调用 `PPOTrainer.step()`。 | 先运行 `batch_advantage_provider`，再调用 `PPOTrainer.step()`。 |
| `finish_step(batch, timing)` | 调用现有 PPO 后处理，结算 metrics、usage、提交游标和 checkpoint。 | 调用 Agent loop 后处理，结算 metrics、episode 日志、seed/data cursor 与 checkpoint。 |
| `is_empty` / `is_exhausted` / `can_prefetch` | 使用 prompt 数据源边界。 | 使用 Agent 任务行、补采和完整 episode 批次边界。 |

普通 PPO 接入的改动范围限于现有异步训练循环调用调度器的位置。`PPOTrainer.train()` 的同步分支、`_collect()`、`PPOTrainer.step()`、loss、reward、完整 checkpoint 格式和默认配置不随 Agent 接入而改写。PPO 继续使用当前容量 1 的调度契约。共享调度器若需要新增 Agent 回调，应保持现有 PPO 参数默认值和单槽执行顺序，并由 PPO 同步/异步回归覆盖。

Agent 侧需要把 `_update()` 中的策略更新与更新后处理分清。`consume(batch)` 负责 batch advantage 和 `PPOTrainer.step()`；`finish_step()` 负责 usage、进度、评估、sampler checkpoint、loop history 与本地提交。这样 `can_prefetch(batch)` 能在当前更新开始前判断下一个更新是否遇到保存、评估或暂停边界。

Agent 的 `_collect()` 当前负责从共享 row iterator 消费输入，并可能在动态采样下继续 refill。统一实现要让一个 collector task 独占一次批次的输入区间，并将实际读取的起止位置、seed 范围、EOF、过滤组、refill 和用量封装进批次结果，避免读取进度提前变成 checkpoint 进度。

### 4.2 不变量

1. 一条 episode 的所有 turn 和工具交互使用同一个固定 snapshot。采集中的 episode 不热更新权重。
2. 一个 PPO 更新批次只能包含允许的行为策略版本。跨候选组混合版本、trajectory 与 episode snapshot 不匹配、未来版本和超龄批次均在 `step()` 前拒绝。
3. 生成候选组作为整体交付。候选失败、`min_usable_group_size`、分支导出和 `dynamic_sampling` 沿用 Agent workflow 现有规则。
4. 一个 trainer 同时只有一个 consumer。actor/critic 原有的同步或并发更新逻辑仍由 trainer 管理。
5. 队列按 launch 顺序消费。槽位在采集任务结果被 await 和归档前不释放。
6. 每个 task 在成功、异常、取消和 EOF 路径都有唯一所有者。训练退出时 cancel 并 drain 未消费采集任务。
7. `max_concurrency` 是所有在途 Agent collect 调用共享的 episode 上限，不因预取深度而乘倍。workflow 现有全局 semaphore 继续负责背压。
8. 预取批次未被成功更新前，不推进已提交的数据游标、seed offset、累计训练 usage 或 checkpoint manifest。

### 4.3 策略年龄和容量兼容

策略年龄为消费时 `trainer.state.global_step - snapshot.policy_version`。PPO 当前有效预取容量和最大年龄固定为 1。Agent 现有配置支持更大容量，并要求 `max_policy_staleness >= rollout_prefetch_capacity`。统一不能把 Agent 的现有异步配置静默改成单槽，也不能通过放宽 PPO 的预算改变普通 PPO 行为。

首轮把 Agent 单槽配置接到现有 `run_rollout_pipeline()`。当 Agent 明确配置 `rollout_prefetch_capacity > 1` 时，暂时保留 `_train_overlapped()` 的现有路径和 staleness 校验。后续若要统一多槽，将以可选容量扩展通用调度接口，PPO 仍固定传入容量 1 和最大年龄 1，并保留单槽路径的时序、checkpoint 和 metrics。

单槽的策略年龄序列如下。

```text
导出 v0 → 收集 B0(v0)
                  ├─ 收集 B1(v0) 与更新 B0(v0) 重叠
更新 B0 完成，trainer=v1
                  ├─ B1(v0) 按 age=1 更新
                  └─ 收集 B2(v1) 与更新 B1 重叠
```

在途批次若可能超过配置的年龄上限，调度器必须停止发起后续采集，或在规定边界清空队列后从当前策略重新开始。不能通过跳过旧批次、乱序消费或静默丢弃候选维持吞吐。

`AgentConfig` 的现有字段、默认值、序列化和 `max_policy_staleness >= rollout_prefetch_capacity` 校验保持不变。单槽 CLI 配置在没有显式预算时解析为容量 1、最大年龄 1。直接传入 `AgentConfig(async_rollouts=True)` 时仍沿用其当前校验规则，不能由共享调度器在运行期替用户补写字段。

### 4.4 评估、保存和停止边界

保存、周期评估、最终评估、sampler export、显式暂停、已知 EOF 都是调度边界。Agent update 内已有周期评估和 sampler checkpoint 调用，不能让它们的执行顺序绕过调度器的边界决策。

| 边界 | 调度行为 |
| --- | --- |
| 更新之后将执行周期评估、完整 checkpoint 或 sampler export | 当前更新前不启动未来批次。完成更新后按 trainer 既有顺序执行评估/保存。下一个批次从更新后的新 snapshot 开始，age 为 0。 |
| 到达 `max_steps`、`stop_after_step` 或自然 EOF | 不启动后续采集。等待或清理已有 task，按现有训练收尾逻辑保存、评估和 finalize。 |
| 当前批次内 dynamic sampling refill | refill 属于同一个完整 Agent update batch，固定使用该批次 snapshot，计入同一个输入范围和 seed 预留范围。 |
| 采集失败、trainer update 失败或调用被取消 | cancel 并 drain 待处理任务。失败批次不提交游标，保留最近的成功恢复点。原始训练异常优先于清理异常。 |
| sampler 导出失败或评估失败 | 按 checkpoint 边界提交规则处理，不发布指向不完整 trainer state 的新 manifest。重启后按现有评估补跑状态恢复。 |

若高频评估或 checkpoint 使得每一步都成为边界，异步模式可以合法运行但没有有效重叠。日志需记录实际 overlap 时间，避免把开关状态误报成性能收益。

## 5. 配置和 CLI 方案

### 5.1 配置兼容

同步仍是新任务默认模式，现有 Python 调用、Agent 配置和训练 recipe 不要求迁移。

| 配置层 | 字段 | 首版规则 |
| --- | --- | --- |
| PPO rollout | `async_rollouts`、`rollout_prefetch_capacity`、`max_policy_staleness` | 保留现有配置和 checkpoint 解析规则。 |
| Agent | `async_rollouts`、`rollout_prefetch_capacity`、`max_policy_staleness` | 保留现有 Python/YAML 映射和容量范围。容量为 1 时使用共享调度器；容量大于 1 时，在公共多槽调度器完成前沿用现有 Agent 调度实现。 |
| CLI `rl train` | `--async-rollouts` / `--no-async-rollouts` | 映射到 PPO rollout 配置，只对 PPO-family 开放。 |
| CLI `agent train` | `--async-rollouts` / `--no-async-rollouts` | 映射到 agent rollout 配置。由子命令上下文决定目标，不另造行为不同的 `--agent-async-rollouts`。 |
| CLI 高级配置 | `--set rollout.async_rollouts=true` 或 `--set agent.async_rollouts=true` | `rl train` 只接受 `rollout.*`，`agent train` 只接受 `agent.*`；另一入口的路径在启动前报错。Agent 的容量与 staleness 可用 YAML/`--set` 覆盖。 |

此 CLI 命名与已有 [RL/Agent CLI 设计](../cli/rl_agent_cli_design_CN.md) 中 `--agent-async-rollouts` 的初稿不同。本方案建议由独立 `rl`/`agent` 子命令隔离字段目标，复用同名操作开关；实现前应同步修订 CLI 设计文档和 help 示例，避免保留两套等价参数。

flag 只选择同步或异步，不覆盖 YAML 中的容量和年龄设置。Agent CLI 对单槽异步缺省值解析为容量 1、最大年龄 1；显式的更大 Agent 容量保留现有配置含义，先路由到原多槽实现。普通 PPO 的容量与年龄继续固定为 1。

```yaml
algorithm: grpo
model:
  name: Qwen/Qwen3.5-4B
training:
  batch_size: 2
  max_steps: 100
agent:
  async_rollouts: true
  rollout_prefetch_capacity: 1
  max_policy_staleness: 1
  max_concurrency: 8
  limits:
    max_turns: 6
workflow:
  factory: examples.agent.calculator.agent:calculator_workflow
```

该配置示例用于 `triotune agent train`。普通 PPO recipe 则在 `rollout` 下配置 `num_generations` 和 `async_rollouts`。workflow 工厂继续装配工具、环境和 scorer，不能把 Python 对象塞进 YAML。

### 5.2 有效配置和身份

- 解析 YAML、CLI 覆盖和 `--set` 后，将公开配置转成不可变的内部调度设置。保存有效的 `mode`、`prefetch_capacity`、`max_policy_staleness` 和 `scheduler_version`。
- 缺省保持同步。Agent CLI 启用单槽异步且未给预算时解析容量和最大策略年龄为 1。显式的容量/年龄需满足 `max_policy_staleness >= rollout_prefetch_capacity`；容量大于 1 时使用现有 Agent 多槽实现，直到公共调度器支持它。普通 PPO 异步仍固定容量与最大策略年龄为 1。算法不支持、checkpoint identity 不符或异步 stop 语义不完整时，在开始 rollout 前报错。
- checkpoint identity 同时保留各入口的公开配置，另写归一化的有效调度值。旧同步 Agent checkpoint 中没有调度字段时归一化为同步；异步恢复必须有完整的新 identity，不推断旧 checkpoint 为异步。
- 配置值在 loop 构造后不可变。更改异步模式、容量、staleness、episode 上限或 workflow factory 需用新 loop，并遵守 checkpoint identity 校验。
- `--print-config` 展示命令适用的配置路径和归一化后的调度值。它不启动 PyTRIO client，不执行 workflow 工厂或环境连接。

## 6. Agent checkpoint 与恢复

### 6.1 读取位置和提交位置

启用异步 checkpoint 时区分两个游标：

| 状态 | 所有者 | 含义 |
| --- | --- | --- |
| producer cursor | rollout producer | 已为在途或已预取批次分配到的原始任务行位置。可以领先于 trainer。 |
| committed cursor | training consumer | 已成功执行 `PPOTrainer.step()` 并完成本地指标、usage 与 loop 状态提交的下一条任务行。写入恢复 manifest。 |

每个收集结果应携带 `start_cursor`、`end_cursor`、`seed_start`、`seed_end`、accepted group count、rejected/dropped group count、EOF、snapshot ID、policy version、episode usage 和 metrics。只有 `step()` 成功后才把 end positions 提交到 `AgentTrainingLoop` 和 `PPOState`。

动态补采消耗的失败、零方差和不完整组输入也计入 `end_cursor`。重启从 committed cursor 重新读取尚未提交范围，并用恢复后当前策略重新采集。恢复批次年龄为 0。

### 6.2 原子发布和中断语义

首轮只为共享单槽调度器开放 Agent 异步恢复。使用兼容多槽路径的 Agent 异步训练继续保留现有 checkpoint 拒绝规则，直到 producer/committed cursor 和队列恢复语义覆盖该路径。启用异步恢复还要求可按稳定顺序重读和校验身份的训练任务数据。完整 checkpoint 必须同时绑定 PPO actor/critic/optimizer/scheduler 状态、`global_step`、committed cursor、下一 seed offset、loop evaluation state 和有效异步 identity。发布顺序复用 PPO checkpoint 的“远端状态完整成功，再原子发布本地 manifest”规则。存在未消费预取批次时禁止发布包含 producer cursor 的 manifest。

| 中断位置 | 重启行为 |
| --- | --- |
| episode 正在采样、工具执行、评分或轨迹导出 | 取消旧进程 task，从 committed cursor 重采该批。 |
| 预取完成但未消费 | 丢弃内存中的 batch，从 committed cursor 重采。 |
| PPO update 失败 | 不提交该批 cursor/seed/usage，保留上一份成功 manifest。 |
| PPO update 成功，manifest 尚未发布 | 使用旧 manifest 恢复并重做该批。远端 update 结果若不确定，由完整恢复状态和服务端幂等性决定可恢复范围。 |
| manifest 原子发布成功 | 从新 manifest 的下一行继续。若周期评估尚未完成，使用现有 evaluation due 逻辑补跑。 |

Agent rollout 会调用外部工具、环境和 scorer。进程中断后重新采集可能重复这些外部副作用，checkpoint 不能保证工具调用 exactly-once。episode logger 也可能留下未进入 PPO update 的记录，恢复后会为重采 episode 产生新执行记录。workflow 可利用 task/rollout provenance 设计幂等写入或日志去重；恢复日志应标明被重采的 committed batch 范围。

调用 `PPOTrainer.step()` 时可能触发 trainer 自己的远端 checkpoint 保存。Agent 异步恢复应复用 `TrainingCheckpoint.defer_publication()` 一类守卫，在更新事务期间暂缓本地 manifest 发布；只有远端 actor/critic 状态、batch metrics、loop seed/history 和 committed cursor 都对应同一步后，才恢复发布并原子写入新 manifest。生产者从已提交 cursor 建立独立的 speculative row iterator，不能使用会直接推进 `PPOState.data_cursor` 的同步 iterator。若该步不保存 checkpoint，只提交内存中的 cursor，沿用后续保存边界。

若阶段一暂不实现 Agent 完整 checkpoint，必须保留 `checkpoint.enabled && async_rollouts` 的早期拒绝和 `stop_after_step` 的明确错误，不能静默忽略恢复配置。只有游标隔离和原子提交验收完成后，才开放异步恢复。

## 7. 指标、故障处理与验证

### 7.1 指标

复用已有 PPO/Agent run reporter 和 metrics publisher，新增或对齐以下调度指标：

| 指标 | 说明 |
| --- | --- |
| `rollout/async_enabled` | 本次 loop 的有效模式。 |
| `rollout/policy_staleness_mean`、`rollout/policy_staleness_max` | 消费时行为 snapshot 与 trainer 的版本距离。 |
| `rollout/prefetch_wait_seconds` | 消费者等待未来 batch 的时间。 |
| `rollout/prefetched_seconds` | 未来 batch 的采集总耗时。 |
| `rollout/overlap_seconds`、`rollout/overlap_ratio` | 采集与 PPO update 的实际重叠时长；比例按 `overlap_seconds / update_seconds` 计算。 |
| `rollout/queue_depth` | 当前及预取任务的实际队列深度。共享单槽路径的未来槽最大为 1，兼容多槽路径使用其配置容量。 |
| `agent/episode_in_flight`、`agent/tool_in_flight` | Agent workflow 当前活动数，用于观察共享并发预算。 |
| `usage/sample_input_tokens_total`、`usage/sample_output_tokens_total` | 只计成功消费 batch；废弃预取量另记诊断值，避免混入训练用量。 |

现有 `AgentRolloutBatch.metrics()`、episode JSONL、`update_history` 和 PPO trainer metrics 保持原字段。同步模式可以将 scheduler 指标设为零或不发布，但同一指标名的类型和单位固定。

### 7.2 验证矩阵

| 范围 | 场景 | 判据 |
| --- | --- | --- |
| 同步兼容 | 相同固定 sampler、任务行和 seed 下运行原同步入口 | 行顺序、候选/分支身份、token/logprob、reward、advantage、PPO metrics 和 checkpoint 结果与改造前一致。 |
| 单槽时序 | 延迟可控的 fake snapshot、采样和 trainer step | Batches 按 launch 顺序消费，age 仅为 0 或 1，实际 overlap 指标与事件时间一致。 |
| Agent 多槽兼容 | `rollout_prefetch_capacity > 1` 且多个 batch 同时待采集 | 迁移前保持现有 FIFO 和最大年龄校验；迁移后结果一致，PPO 仍固定单槽。 |
| 多轮固定策略 | episode 中多个 turn、并行工具、失败重试 | 一个 episode 的 turns snapshot/policy version 完全相同；全局 `max_concurrency` 不因 scheduler 增大。 |
| 分组和 refill | `num_generations`、部分候选失败、动态采样、多轮 refill、EOF 尾批 | 组完整性、原始任务归属、seed 区间和用量无重复或漏记。 |
| 生命周期 | snapshot/collect/step/eval/save/logger 在任意点异常，外部取消和自然退出 | 所有 pending task 被取消并 drain；保留原始异常；不提交失败批次状态。 |
| 保存边界 | `save_every`、sampler export、周期评估、final eval、`stop_after_step` | 边界时无超前 manifest，恢复后策略年龄重新从 0 开始。 |
| 恢复 | 采集中、预取后、step 失败、远端组件部分保存、manifest 发布前后中断 | 只从完整 manifest 恢复；producer cursor 不冒充 committed cursor；重采行范围符合记录。 |
| CLI | sync/async 新任务、配置覆盖冲突、checkpoint 继承、`--print-config` | 适用参数正确落入 Agent/PPO 配置，冲突在 PyTRIO 初始化前报错。 |
| 训练质量 | 同步与单槽异步配方固定任务、模型、优化器、eval/save cadence | 对照 reward/success、KL、ratio/clip 指标、长度、截断率、失败率与非有限值。 |

单元和 fake-client 测试用于验证调度不变量。端到端性能验收使用真实 PyTRIO 运行，记录仓库 commit、SDK/backend、模型、设备和服务并发限制，分别报告 rollout、update、eval、save、wall clock、采样用量和最大 policy age。训练质量对照使用相同随机种子、数据顺序、训练步数和评估集，多次运行后再决定是否推荐异步。

## 8. 分阶段实施

| 阶段 | 工作 | 退出条件 |
| --- | --- | --- |
| 0. 锁定基线 | 记录当前 PPO sync/async 和 Agent sync/async 配方、配置、版本、指标及 checkpoint 行为。 | 每个现有入口的默认模式和当前已知限制有基线记录。 |
| 1. 统一 Agent 调度 | 将 `AgentTrainingLoop` 异步分支适配到 `run_rollout_pipeline()` 或抽出的等价公共接口。为 collect 结果建立私有批次 envelope，保留 episode workflow 原逻辑。 | Agent 与 PPO 使用相同单槽、FIFO、policy age、取消清理和 timing 语义；默认同步路径不变。 |
| 2. 统一配置与 CLI | 在 CLI `agent train` 装配 `AgentConfig`、workflow factory、`PPOConfig` 与 loop。复用子命令内的 `--async-rollouts`，更新 CLI 方案文档。 | YAML、CLI、Python API 都能表达同步和异步，错误在创建 client 前出现。 |
| 3. Agent checkpoint 恢复 | 分离 producer/committed cursor 与 seed offset，扩展 Agent loop checkpoint identity、原子 manifest 和恢复处理。 | 中断/恢复矩阵通过后才允许 Agent 异步 checkpoint 和 orderly stop。 |
| 4. 公共多槽能力 | 在 Agent 现有多槽路径稳定迁移后，评估让共享 scheduler 支持有界 N 槽。 | Agent 容量和最大年龄保持兼容；PPO 调用参数仍固定为容量 1、年龄 1，同步/异步回归不变。 |
| 5. AgentOPD 可行性评估 | 先定义 OPD 对行为策略版本滞后的允许范围、teacher scoring 对应关系和可用校正。 | 没有明确 off-policy 契约时维持同步采样与更新，不把 PPO 异步开关直接套用到 AgentOPD。 |
| 6. 多槽性能实验 | 对公共多槽方案测量完整 episode 采集、服务并发、陈旧度和质量。 | 明确吞吐收益、最大策略年龄、队列内存、workflow 并发限制和质量代价，再决定是否启用。 |

## 9. 首版非目标与开放决策

- 不支持单个 episode 在轮次间切换 sampler snapshot，也不将异步打开成任意多 worker。
- 不合并 PPO/GRPO、AgentOPD 的 advantage、reward、teacher scoring 或 loss 实现。
- 不承诺外部工具和环境副作用 exactly-once，也不自动重放部分 episode 的环境状态。
- 不把 `max_concurrency`、prefetch capacity 和 policy staleness 视作同一个预算。episode 并发控制服务压力，预取槽控制跨批队列，policy staleness 控制行为策略年龄。
- CLI workflow factory 的入口签名、配置 schema 和环境依赖隔离由 Agent CLI 方案继续规定。该异步方案只要求 CLI 最终构造与 Python API 相同的 `AgentRolloutWorkflow` 和 `AgentTrainingLoop`。
- AgentOPD 在当前契约下要求 fresh student rollouts。若每批预取跨越一次学生策略更新，就会违反该契约；未来只有先批准并实现明确的 OPD off-policy 目标及校正后，才重新评估异步采样。

首版完成标准是 PPO 与 Agent PPO-family 使用同一套单槽调度语义，Agent 的多轮 episode 和候选组仍完整绑定固定策略快照，CLI 能表达有效配置，并且同步兼容、失败清理、边界提交和恢复规则都有可验证的契约。更深流水线以独立实验结果决定。
