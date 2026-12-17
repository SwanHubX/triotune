# `rl` 与 `agent` CLI 设计方案

## 目标和命令边界

在现有 `triotune sft` 入口上增加统一的策略训练命令和 agent 训练命令。CLI 负责配置解析、数据加载、扩展组件组装、运行和结果汇总。采样、参数更新与 checkpoint 操作继续交给现有 trainer 和 PyTRIO API。

建议的命令结构如下。

```text
triotune rl train
triotune agent train
triotune agent probe
triotune eval --task-type text|agent
triotune infer --task-type text|agent
```

`rl train` 面向普通 prompt/completion 训练，覆盖 PPO 系列、DPO 和 OPD。`agent train` 面向包含多轮模型动作、工具或环境观察的 episode，由 AgentRL workflow 生成训练轨迹，再交给 PPO 系列或 OPD trainer 更新。两者复用模型、训练、checkpoint、报告和数据源配置。

评估和生成由根级 `triotune eval`、`triotune infer` 提供。`--task-type agent` 让这两个入口复用 AgentRL workflow 执行多轮 episode；`triotune agent probe` 检查 tokenizer、工具和环境链路。服务进程的启动、停止、状态和日志管理不属于当前单次命令生命周期。

## 训推解耦与 checkpoint

训练进程通过 PyTRIO 创建训练客户端，负责采样、优化和训练状态管理。需要给推理或下游服务使用的模型，通过独立的 sampler checkpoint 导出。CLI 的 `--resume-from` 指向可恢复训练状态，`--checkpoint` 指向可采样的推理权重。两种路径和生命周期分别记录，不互相推断。

```text
triotune rl train / triotune agent train
        │
training checkpoint  恢复训练状态
sampler checkpoint   独立加载进行推理或评测
```

导出间隔、保留时长和最终导出由 `checkpoint.sampler` 配置。RL 与 agent 训练成功结束后应输出最终训练 checkpoint 和 sampler checkpoint 标识，具体字段以 PyTRIO 返回值为准。异步 rollout、策略版本与更新边界由 trainer 控制，CLI 仅暴露已受支持的配置。

## 命令接口

### `triotune rl train`

```bash
triotune rl train \
  --config examples/grpo/gsm8k_grpo_args.yaml \
  --algorithm grpo \
  --max-steps 100 \
  --batch-size 4 \
  --num-generations 8 \
  --learning-rate 4e-5 \
  --output-dir output/gsm8k-grpo \
  --print-config
```

统一入口提供以下算法。

| 算法 | 配置/执行对象 | 训练输入 |
| --- | --- | --- |
| `ppo`、`grpo`、`drgrpo`、`liteppo`、`rloo`、`reinforce`、`reinforce_baseline`、`gspo`、`dapo`、`cispo`、`sapo` | `PPOConfig` 与 `PPOTrainer` | prompt 数据集和 reward callable |
| `dpo` | `DPOConfig` 与 `DPOTrainer` | chosen/rejected 偏好对 |
| `opd` | `OPDConfig` 与 `OPDTrainer` | prompt 数据集、teacher 和蒸馏配置 |

PPO 系列算法复用 `PPOConfig.from_modules` 和 `for_algorithm`，算法名决定预设，YAML 中显式写入的 actor、critic 和 rollout 字段覆盖预设。算法选择器应直接从 `PPOConfig.for_algorithm` 支持集生成或校验，避免 CLI choices 与 trainer 漂移。DPO、OPD 走各自的 config 与 trainer，不能为了统一 parser 把不同的数据契约转成 PPO 字段。

reward callable 通过显式扩展引用加载，例如 `--reward module.path:callable`，其签名遵循 `PPOTrainer` 当前 `reward_fn` 契约。DPO 不需要 reward。OPD 的 teacher 配置及采样边界使用 `OPDConfig`。扩展引用可以写在 YAML 中，也可以由命令行覆盖。

### `triotune agent train`

```bash
triotune agent train \
  --config examples/agent/calculator/config.yaml \
  --algorithm grpo \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --max-steps 100 \
  --batch-size 2 \
  --num-generations 4 \
  --max-turns 5 \
  --max-tokens-per-turn 256 \
  --output-dir output/calculator-agent \
  --print-config
```

`agent train` 使用独立的 `agent` 配置段描述 episode runtime，使用 `trainer` 配置段描述 PPO 系列或 OPD 训练。Agent 入口将配置交给 `AgentConfig`，组装 workflow，然后分别创建 `AgentTrainingLoop` 或 `AgentOPDTrainingLoop`。初始版本支持 GRPO/PPO 系列与 OPD。DPO 没有在线 episode 采样训练契约，不作为 agent 在线训练算法。

workflow 工厂负责提供工具、环境、scorer 和可选的 interaction scorer。工厂以 `module:callable` 引用，接收配置、tokenizer 和运行上下文，返回符合 `AgentRolloutWorkflow` 契约的对象。依赖特定环境的数据准备和外部服务仍由 workflow 插件负责。通用 agent CLI 不内置 calculator、WebShop 或 SQL 任务逻辑。

### 统一 `eval` / `infer` 与 Agent `probe`

Agent episode 评测和无评分 episode 生成由根级 `eval`/`infer` 命令执行，详见 [eval 与 infer 方案](./eval_infer_cli_design_CN.md)。二者通过配置中的 Agent workflow 构造环境、工具、task loader 和 scorer。eval 使用 workflow 的 evaluation collection 路径并汇总 task metrics，不创建 optimizer update。训练恢复参数 `--resume-from` 不能用于 eval/infer，二者只接受可采样策略来源。

```bash
triotune agent probe --config agent.yaml --limit 2
triotune eval --config agent-eval.yaml --task-type agent --benchmark webshop
triotune infer --config agent-eval.yaml --task-type agent --dataset tasks.jsonl
```

基础模型和 sampler checkpoint 的加载方式遵循 PyTRIO 公共 sampler API。Agent workflow 配置与 task row schema 由 benchmark adapter 明确声明，通用 CLI 不臆造环境专属字段。

## 参数和配置覆盖

YAML 是完整实验配置入口，CLI 参数是常用字段的覆盖层，省略的参数不得覆盖 YAML。配置相对路径以配置文件目录解析。`--print-config` 显示合并、路径解析和默认值校验后的配置，并在创建 PyTRIO client 或访问环境前退出。

所有训练命令共享以下常用覆盖参数。

| 参数 | 配置路径 | 用途 |
| --- | --- | --- |
| `--config` | — | 实验 YAML |
| `--base-model` | `model.name` | 策略基础模型 |
| `--lora-rank` | `model.lora_rank` | 策略 LoRA rank |
| `--train-dataset` | `data.train_dataset` | 训练源，可重复传入 |
| `--valid-dataset` | `data.valid_dataset` | 验证源，可重复传入 |
| `--dataset-info` | `data.dataset_info` | 数据源注册信息，可重复传入 |
| `--dataset-split` | 数据源 `split` | Hub 或本地逻辑 split |
| `--batch-size` | `training.batch_size` | 每次 rollout/update 的 prompt 数或偏好对数，含义由算法定义 |
| `--max-steps` | `training.max_steps` | 最大 optimizer update 数 |
| `--seed` | `training.seed` | 训练随机种子 |
| `--learning-rate` | `optimizer.learning_rate` | actor/student 优化器学习率 |
| `--max-tokens` | `rollout.max_tokens` 或 `data.max_length` | 生成长度或偏好样本长度上限，按算法映射 |
| `--num-generations` | `rollout.num_generations` | 每个 prompt 的候选数，仅在线采样算法使用 |
| `--eval-steps` | `evaluation.steps` | 训练中评估间隔 |
| `--save-steps` | `checkpoint.save_every` | 训练状态保存间隔 |
| `--sampler-save-steps` | `checkpoint.sampler.save_every` | 推理 checkpoint 导出间隔 |
| `--resume-from` | `checkpoint.resume_from` | 恢复训练状态 |
| `--checkpoint` | evaluation/inference 模型来源 | 加载可采样策略，不恢复训练状态 |
| `--output-dir` | `output.output_dir` 或 `output.root_dir` | 运行产物根目录，采用 SFT 当前路径契约 |
| `--report-to` | `reporting.report_to` | `swanlab`、`tensorboard` 或 `none` |
| `--run-name` | `reporting.run_name` | 运行名 |
| `--print-config` | — | 仅打印有效配置，不启动训练 |

算法专属字段仍可在 YAML 中完整配置。首批 CLI 覆盖包含常用参数。PPO 系列提供 `--eps-clip`、`--update-epochs`、`--kl-coef`、`--critic-enabled` 和 `--async-rollouts`。DPO 提供 `--beta` 和 `--max-length`。OPD 提供 `--teacher-model`、`--max-completion-length`、`--max-length`、`--max-concurrent-sampling`、`--max-concurrent-scoring`、`--kl-coef` 和 `--importance-ratio-cap`。每个参数只注册在适用算法的 parser/help 中，不能静默忽略不兼容参数。

PPO trainer 当前要求训练 rollout 使用 `temperature=1.0` 和 `top_p=1.0`，以保证行为策略和 target log probability 契约一致。CLI 不应暴露可任意改动这两个值的训练覆盖。OPD 也固定其生成分布参数。Agent evaluation 可在 `agent.evaluation` 设置独立生成参数。

为避免每增加一个配置字段就扩张 parser，同时保持 ms-swift 式的完整可配置性，提供重复可用的 `--set SECTION.KEY=VALUE` 作为高级覆盖。值使用 YAML scalar/list/map 解析，重复设置按命令行顺序覆盖。配置优先级依次为文件配置、重复 `--set` 和有名字的 CLI 参数。未知路径、非法类型和算法不适用的路径必须在建 client 前报错。`--print-config` 显示最终配置和异步 rollout 的有效调度值。

```bash
triotune rl train --config grpo.yaml \
  --set rollout.async_rollouts=true \
  --set rollout.num_generations=8 \
  --max-steps 100
```

PPO 异步 rollout 是当前代码已实现的可选执行方式，属于 `PPOTrainer.train()` 的单槽预取管线。新训练省略 `rollout.async_rollouts` 时走同步采集。续训省略时继承 manifest 记录的模式。显式切换成与 manifest 冲突的值会报错。异步模式有效容量和最大策略年龄固定为 1，因此 CLI 暴露 `--async-rollouts`/`--no-async-rollouts` 即可，不把容量伪装成可调吞吐旋钮。异步模式与 decoupled loss/recompute logprob 的组合由配置校验约束，错误必须早于 PyTRIO 初始化出现。DPO 和 OPD 不继承 PPO 这个异步开关。

agent 命令继承适用的训练覆盖，并提供以下 runtime 覆盖。

| 参数 | 配置路径 | 用途 |
| --- | --- | --- |
| `--workflow` | `workflow.factory` | workflow 工厂引用 |
| `--max-turns` | `agent.limits.max_turns` | episode 最大交互轮数 |
| `--max-tokens-per-turn` | `agent.limits.max_tokens_per_turn` | 每轮最大生成 token 数 |
| `--max-generated-tokens` | `agent.limits.max_generated_tokens` | 每个 episode 的生成 token 上限 |
| `--max-context-tokens` | `agent.limits.max_context_tokens` | 上下文 token 上限 |
| `--sampling-timeout` | `agent.limits.sampling_timeout` | 单次采样超时 |
| `--tool-timeout` | `agent.limits.tool_timeout` | 工具调用超时 |
| `--episode-timeout` | `agent.limits.episode_timeout` | episode 总超时 |
| `--max-concurrency` | `agent.max_concurrency` | episode 并发上限 |
| `--trace` | `agent.log_path` | episode JSONL 路径 |
| `--limit` | 任务配置 | probe/eval 的任务数量上限 |

`rl train` 和 `agent train` 均提供 `--async-rollouts` / `--no-async-rollouts`，分别映射到 `rollout.async_rollouts` 和 `agent.async_rollouts`。Agent 通过 YAML 或 `--set agent.rollout_prefetch_capacity=...` 和 `--set agent.max_policy_staleness=...` 配置预算。Agent 的单槽 PPO-family 路径复用共享调度器，多槽使用既有 Agent 路径。Agent checkpoint resume 校验 workflow 身份和已保存的 AgentConfig。

影响 optimizer、loss、工具 schema、renderer、reward shaping 和重试的完整参数通过 YAML 或 `--set` 传入，命令行覆盖常用启动参数。参数解析后使用现有 dataclass 校验，保留未知字段报错和错误路径提示。训练/评估数据字段必须按算法校验。在线 PPO/OPD 接受 prompt 数据，DPO 要求偏好对数据，workflow 还需自己的任务输入 schema。数据源注册、列映射、split、sample/shuffle 和来源 provenance 复用现有 dataset loader。

## 配置形状

普通在线 RL 配置沿用现有模块化 PPO schema，示例如下。

```yaml
algorithm: grpo
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 32
data:
  train_dataset:
    - source: ./train.jsonl
      split: train
  valid_dataset:
    - source: ./valid.jsonl
      split: validation
training:
  batch_size: 4
  max_steps: 100
rollout:
  num_generations: 8
  max_tokens: 1024
checkpoint:
  resume_from: null
  sampler:
    enabled: true
    save_every: 20
reward:
  factory: my_project.rewards:gsm8k_reward
```

Agent 配置将 trainer、agent runtime 和 workflow 依赖分区，示例如下。

```yaml
trainer:
  algorithm: grpo
  model:
    name: Qwen/Qwen3.5-4B
    lora_rank: 8
  training:
    batch_size: 2
    max_steps: 100
  rollout:
    num_generations: 4
    max_tokens: 1024
agent:
  renderer: token_append
  parser: strict_json
  max_concurrency: 4
  limits:
    max_turns: 5
    max_tokens_per_turn: 256
workflow:
  factory: examples.agent.calculator.agent:calculator_workflow
  settings:
    tool_timeout: 10
reward:
  factory: examples.agent.calculator.agent:calculator_scorer
data:
  train_tasks: 32
  eval_tasks: 8
  seed: 42
output_dir: output/calculator-agent
```

agent 配置仍映射到 `PPOConfig`/`OPDConfig`、`AgentConfig`，不复制一套 trainer 字段。训练配置中的数据源描述 rollout 所消费的训练/验证行。顶层 `data` 描述 workflow 的任务集、缓存和环境数据。实现应兼容已有 `examples/agent/*` 配置布局，并明确旧格式迁移或兼容期限。

## 当前 PPO 异步 rollout 代码对 CLI 的约束

当前分支在 `PPOTrainer.train()` 加入固定快照预取和串行更新。采集当前批次期间不做参数更新。完成当前批次更新后，下一批可使用前一策略版本采样，最大策略年龄为 1。实现只允许一个预取槽。数据游标和 group ID 在更新确认后才提交。启用完整训练 checkpoint manifest 时，异步采集或更新失败后可从上一个完整 manifest 恢复游标和模型状态。只配置 sampler 权重导出不能提供完整的训练恢复能力。

管线在训练结束、数据耗尽、周期评估、训练 checkpoint 和 sampler checkpoint 边界前不再预取。`pipeline/rollout_wait_seconds`、`pipeline/update_overlap_seconds`、`pipeline/prefetch_queue_depth`、`pipeline/snapshot_export_seconds`、`pipeline/prefetched_rollout_seconds` 与 rollout 模式指标可用于解释耗时。`time/train_runtime` 包含训练循环中的评估和 checkpoint 操作，比较时须保持评估频率一致，并同时报告 `time/eval`、`time/step` 和 overlap 指标。CLI 和报告应同时显示实际模式和有效容量。性能比较需使用相同数据、更新数、生成参数和硬件，记录同步基线、异步结果、指标正确性和资源成本。

对当前未提交的 GSM8K PPO 观测 recipe 做静态审阅，CLI 设计需处理以下事项。

| 级别 | 代码现状 | 设计补充 |
| --- | --- | --- |
| 高 | `tests/configs/ppo_gsm8k.yaml` 未设置 `rollout.async_rollouts`。新训练默认同步，因此当前 smoke run 不会覆盖本分支的异步优化。 | 性能场景必须显式选同步或异步，并把有效模式写入配置快照和摘要。 |
| 高 | 同一配置把官方 `test` split 用作 `validation_split`，并在训练前、每 10 步和训练后评估。 | 基准使用从 train split 固定留出的 validation，或仅在训练完成后访问 test split。manifest 记录 split、样本数、seed 和评估次数。 |
| 中 | `train_ppo.py` 只输出当前存在的 `state.metrics` 字段。现有测试用缺少多项指标的状态仍断言结果行成功生成。 | 机器摘要使用带版本的 schema，包含状态、完成步数、checkpoint 标识和必需指标。缺少必需值时运行应报告不完整结果。 |
| 中 | recipe 直接使用 `datasets.load_dataset`，相对 cache 路径固定按仓库根目录解析。 | 该行为可留在专用 smoke recipe。公共 CLI 复用 dataset registry，并把配置文件中的相对路径按统一规则解析。 |

异步 PPO 相关实现覆盖了调度顺序、旧策略年龄、空尾批次、取消、更新失败、resume 模式冲突和 manifest 发布失败的自动化用例。CLI 层应复用这些 trainer 边界，不自行调度第二层 PPO 预取，也不把失败批次计入已提交游标或成功的机器可读摘要。

## 实现边界

1. 根 parser 延续 `triotune/cli/main.py` 的轻量分发，分别由 `rl.py` 和 `agent.py` 注册子命令。
2. 复用 `triotune/cli/config.py` 的 YAML 加载、覆盖、路径解析和配置渲染风格。提取共享帮助函数前确认不会改变现有 SFT 参数语义。
3. 复用 `load_dataset_bundle`、dataset registry、PPO/DPO/OPD trainer、`AgentConfig`、`AgentTrainingLoop` 和 `AgentOPDTrainingLoop`。
4. 配置和扩展引用全部校验完成后才初始化 PyTRIO、下载 tokenizer、导入重型环境或建立外部连接。
5. PPO、DPO、OPD 的 async/sync 入口按各自公开 API 调用。PPO rollout 异步模式必须直通 PPO trainer 自己的单槽管线。AgentRL 使用 AgentTrainingLoop 自己的管线。
6. 性能报告包含运行硬件/后端标识、配置、实际 optimizer updates、总耗时、采样/训练 token、evaluation 指标、吞吐和异步 overlap。性能结论需要同步基线和正确性对照。
7. 根级 `eval` 显式选择文本 benchmark 或 Agent workflow，并声明评分器、数据 split 和字段契约。训练配置里的 validation 不应被默认为独立 benchmark。
8. 产物至少包括有效配置副本、训练日志、episode trace（agent）、最终训练状态路径、sampler checkpoint URI、实际 rollout 模式、运行完成状态和机器可读摘要。摘要定义稳定 schema，并验证必要 metrics 存在。
9. 训练过程不得把 sampler checkpoint 路径误当成训练恢复状态。支持完整恢复的运行必须有完整 checkpoint manifest 和稳定数据身份。resume 时恢复算法所需状态、rollout 调度、数据游标和 agent loop 状态。只加载推理 checkpoint 的能力单独定义。

## 结合 ms-swift 与 AReaL 的 CLI 设计

ms-swift 的 `swift rlhf` 提供统一 RLHF 入口，以算法参数选择 PPO、GRPO、DPO、KTO、ORPO、SimPO 等训练形式，并通过统一参数体系覆盖模型、数据、训练、生成、优化器和奖励配置。Triotune 可沿用统一入口与算法选择体验，同时将各算法映射到已有独立 config/trainer 契约。SFT 中的参数路由模式可复用，常用项提供显式 flags，其余完整参数由 YAML 与 `--set` 覆盖。

AReaL 的命令分为训练任务、agent 执行和 inference/service 生命周期。对 Triotune 当前 API，训练 CLI 聚焦一次实验的提交和状态产物。agent 通过 workflow factory 接入具体运行时。训推解耦通过 sampler checkpoint 或独立 inference 命令完成。只有需要常驻 worker、异步任务提交、远端状态/日志或独立 inference 服务时，再增加 `run/stop/status/logs` 控制命令，并定义可恢复的 run manifest 和服务生命周期。

建议整体命令树如下。

```text
triotune sft [options]
triotune rl train --algorithm {ppo,grpo,...,dpo,opd} [options]
triotune agent train [options]
triotune eval [options]
triotune infer [options]
triotune agent probe [options]
```

统一 root 命令、配置解析和结果目录提供连续体验。算法数据契约、在线 agent workflow 和生命周期控制按各自职责保持清晰。

## 分阶段交付

### 阶段一，RL CLI

- 注册 `triotune rl train`，支持所有 `PPOConfig.for_algorithm` 预设、DPO 和 OPD。
- 支持配置文件、明确的常用 CLI 覆盖、`--print-config`、数据源配置、resume、报告与 checkpoint 参数。
- 支持 PPO 异步开关与 resume 调度继承，并在日志中显示同步/异步有效参数。
- reward callable 与 OPD teacher 使用可导入工厂/配置引用。
- 使用现有训练 API，不改变训练目标、默认值和 Python API。

### 阶段二，Agent CLI

- 注册 `triotune agent train`，支持 PPO 系列与 OPD agent loop。
- 建立稳定的 workflow factory 契约，暴露 AgentConfig 主要 runtime 覆盖项。
- 将 AgentTrainingLoop 异步采集参数与 PPOTrainer 普通 prompt 预取参数分别映射。
- 将 episode trace、episode evaluation 和训练产物连接到统一 output dir。
- 根级 `eval`/`infer --task-type agent` 与 `agent probe` 复用同一 workflow 组装边界，并保护 optimizer update 不发生。

### 阶段三，完善体验

- 增加 `--help` 示例、配置模板和中英文说明。
- 如确有需要，再加入长任务的进程管理命令，并设计运行清单、PID/服务状态和日志生命周期，明确本地训练进程的管理能力。
- 根据 PyTRIO 训推解耦 API 支持情况补齐 sampler checkpoint 的加载与独立 inference 验收。

## 验收标准

- `triotune --help` 保留 `sft` 并发现 `rl`、`agent`。各级 `--help` 的参数与配置契约一致。
- 每个公开算法至少有一份配置可通过 `--print-config` 完成加载与校验。PPO 系列算法 choices 与 `PPOConfig.for_algorithm` 一致。
- 常用 CLI 覆盖优先于 YAML，未提供的 CLI 选项保留 YAML 值。非法算法和不支持参数给出明确错误。
- PPO fresh run 默认同步。resume 未明确指定时继承已保存 rollout 模式。异步设置不兼容或超出单槽限制时，在远程 client 创建前报错。
- PPO CLI 与 Agent CLI 的异步预取配置不会互相覆盖或误用。
- Agent CLI 能加载用户 workflow 工厂，执行 train/eval/infer/probe 生命周期并保留 episode 身份、轨迹和奖励数据。
- `eval`、`infer` 和 `probe` 不调用 optimizer update。训练失败、环境失败和用户中断都返回非零状态码并保留可诊断记录。
- resume checkpoint 与 sampler checkpoint 的用途、参数、输出路径在 help、有效配置和运行记录中保持清晰。
- CLI 将 `state_dir` 和 sampler 导出分别配置，并说明只有完整 checkpoint manifest 可恢复训练状态。
- 性能用例同时验证同步与异步模式，固定硬件、数据、随机种子和更新数。不使用训练中重复查询的 held-out test split。

## 参考

- ms-swift 的 `swift rlhf` CLI 使用统一 RLHF 入口，完整参数通过统一配置体系管理。Triotune 可参考算法选择与参数覆盖体验。[源码](https://github.com/modelscope/ms-swift/blob/main/swift/cli/rlhf.py)
- AReaL 将训练、agent 和 inference/service 职责拆分，并支持异步 RL 工作流。Triotune 可按当前库的 trainer/workflow 生命周期分阶段吸收该结构。[项目](https://github.com/inclusionAI/AReaL)
- 当前实现包含 `triotune/cli/sft.py`、`triotune/cli/config.py`、`triotune/api/cli_args.py`、`triotune/agentrl/`、`examples/ppo/`、`examples/grpo/`、`examples/dpo/` 和 `examples/agent/calculator/`。
