# RL / Agent / Eval / Infer CLI 代码实施指导

本文是面向代码修改模型的分步执行方案。实施依据是同目录的 [RL 与 Agent CLI 设计](./rl_agent_cli_design_CN.md) 和 [Eval 与 Infer CLI 设计](./eval_infer_cli_design_CN.md)。实现时以仓库当前代码和 PyTRIO 公开 API 为准，设计稿中尚未验证的参数、checkpoint 形式和调用方式都需要先核实。

## 给实施模型的执行要求

1. 在当前工作分支继续工作。不要切换、创建、删除或重置分支，不要清理工作区中的既有修改。
2. 开始前检查 `git status --short --branch`，记录已有改动。只编辑本任务需要的文件。
3. 按本文阶段顺序实施。每阶段完成后先运行该阶段的最小验证，再进入下一阶段。若真实 PyTRIO API 与设计稿不符，调整配置和命令契约，并同步文档，不要构造不存在的 API。
4. 复用已存在的训练和数据逻辑。不得重写 SFT、PPOTrainer、AgentTrainingLoop、checkpoint resume 或 dataset registry 来实现 eval/infer。
5. `eval`、`infer`、`probe` 不执行 optimizer update。错误、取消和部分输出都需要正确关闭 sampler、workflow、环境和文件资源。
6. 参数只在能映射到真实后端能力时注册。YAML 与显式 CLI 覆盖规则沿用现有配置习惯，未提供的 CLI 值不能覆盖配置文件。
7. 对新增公开函数、类型和复杂控制流添加英文 docstring。注释说明契约、资源生命周期和必要的兼容逻辑。
8. 仓库 `AGENTS.md` 要求代码改动运行直接相关的最小测试，并检查 status、diff 和 `git diff --check`。不要只报告计划或中间状态，完成实现和验证后再交付。

## 当前实现基线

开始编码前逐项复核这些现状，后续计划依赖它们：

- 当前分支已在 `triotune/cli/main.py` 注册 `eval`、`infer` 和 `agent probe`。命令模块分别位于 `triotune/cli/eval.py`、`infer.py` 和 `probe.py`。
- `triotune/cli/rl.py` 已按算法选择独立 PPO-family、DPO 和 OPD 配置与 trainer。Agent CLI 也有 PPO-family 和同步 Agent OPD 分发。
- 现有 `rl.py` 已实现 YAML/`--set`/显式参数合并、PPO reward factory、PPO resume 校验和异步 rollout 约束。PPO resume 当前只接受 PPO checkpoint，不能直接用于 DPO/OPD。
- `triotune/cli/config.py` 和 `triotune/cli/sft.py` 已有配置合并、相对路径解析、数据选项和 prompt 数据使用方式。新增命令不能改变 `sft` 行为。
- `triotune/dataset/sources.py` 负责本地/Hub 数据源、列映射和行标准化。现有常用规范输入包括 `messages`、`prompt`、`completion`。`columns` 按 `source_column -> target_column` 映射。
- `AgentRolloutWorkflow.collect()` 已提供 `score_episodes` 和 `export_trajectories` 控制项。独立 infer 保留 episode records，同时跳过 scorer 和训练轨迹导出。
- `triotune/agentrl/training/evaluation.py` 已提供 Agent episode 指标。`AgentTrainingLoop.evaluate()` 可作为现有评测逻辑参考，但需要确认独立 CLI 初始化训练客户端时不会发生 optimizer update。
- `triotune/dataset/data/dataset_info.json` 已登记 GSM8K、MATH 等来源。登记信息不等同于已实现 benchmark evaluator，也不保证 split 是官方 test。

如果本轮代码与上述描述不同，先查清差异并更新本文，再继续实施。

## 两份设计文档对照审查与实现状态

下表保留初始差距并记录当前实现，避免把已完成的 CLI 接线继续当作待办。

| 设计要求 | 当前实现状态 | 主要实现位置 |
| --- | --- | --- |
| `rl train` 支持 PPO-family、DPO、OPD | 已按算法分发，flags 和 config 使用算法专属路由 | `triotune/cli/rl.py`、`api/cli_args.py`、`utils/cli/train_data.py` |
| `agent train` 支持 PPO-family 和 OPD | 已支持 PPO-family 与同步 Agent OPD，resume 校验 workflow 与 teacher group | `triotune/cli/agent.py`、`agentrl/training/opd.py` |
| `agent probe` 检查 tokenizer 与运行链路 | 已支持 tokenizer-only 和显式限量 live probe | `triotune/cli/probe.py` |
| 各算法拥有不同训练数据契约 | DPO preference、PPO/OPD prompt 和 Agent task rows 在 client 创建前校验 | `triotune/utils/cli/train_data.py` |
| 恢复状态与采样策略来源分离 | training manifest 由对应 Trainer 校验；eval/infer 只接受 PyTRIO sampler URI | `triotune/cli/rl.py`、`utils/cli/policy_config.py` |
| 训练输出提供可追踪的 run artifacts | CLI 继续使用各 Trainer 和 Agent loop 的现有 reporter 与 artifact lifecycle | 各 Trainer、`utils/artifacts.py`、`utils/lifecycle.py` |
| PPO/Agent async 保持各自调度边界 | PPO-family 保留已有调度；Agent OPD 在远端初始化前拒绝 async | `triotune/cli/rl.py`、`triotune/cli/agent.py` |
| eval/infer 适配所有可采样训练来源 | SFT、PPO-family、DPO、OPD 与 AgentRL 都通过 PyTRIO sampler client | `triotune/utils/cli/policy_runtime.py` |
| benchmark 与 task schema 明确 | GSM8K 固定 main/test；WebShop 校验 eval split task rows、task_score 和环境 revision | `triotune/cli/eval.py`、`examples/gigpo/cli_adapter.py` |

最终验收仍需运行所有直接相关回归，并检查工作区 diff 与 `git diff --check`。

## 阶段 0：盘点运行时契约

### 目标

确认独立文本生成和 Agent episode 运行可以通过哪些公共 API 完成，并将真实调用边界写入实现配置。

### 修改前调查

1. 检查当前安装/锁定的 PyTRIO sampler 和 training client API，记录如何从基础模型创建 sampling snapshot，如何从 sampler checkpoint 加载策略，sample 的输入/输出类型以及关闭方式。
2. 阅读 `SFTTrainer`、`PPOTrainer`、`DPOTrainer`、`OPDTrainer` 的模型初始化、sampling snapshot、sampler checkpoint 和资源清理代码，确认各训练来源导出的 sampler 能否被同一个独立推理入口加载。判断 CLI 能否只创建 sampler 而不创建或使用 optimizer。
3. 阅读 `AgentTrainingLoop.evaluate()`、AgentOPD evaluation 和 `AgentRolloutWorkflow.collect()`，区分策略 snapshot、scorer、trajectory export、logger、tool resource 的生命周期。
4. 检查现有 SFT eval 和 dataset prompt renderer，确认纯文本、tokenized prompt、chat messages 的支持范围。
5. 记录每个候选 flag 到公开 API/config 字段的映射。无法映射的 flag 不开放。

### 阶段验收

- 仓库中有一份简洁的实现映射表，覆盖 base model、sampler checkpoint、训练 resume checkpoint、sampling parameters、数据行和资源关闭。
- 说明普通 text infer 和 Agent infer 是否需要各自独立 sampler/runtime。
- 尚未修改公开 CLI 参数或实现虚构的本地 checkpoint 加载。

### 已核实的运行时映射

本地安装与 `uv.lock` 均为 PyTRIO 0.2.11。

| 能力 | 实现映射 |
| --- | --- |
| 基础策略与导出策略 | `ServiceClient.create_sampling_client_async(base_model, model_path=None)`；加载训练导出的 sampler URI 时同时传入原 base model。SFT、PPO、DPO、OPD 和 Agent loop 共用 `SamplerCheckpoint` 导出格式，只读 owner 在 `triotune/utils/cli/policy_runtime.py`。 |
| 训练恢复 | `TrainingCheckpoint` 处理本地完整 manifest，并区分 PPO、DPO、OPD 与 loop identity。独立采样入口只接收 sampler URI。 |
| 文本生成 | `render_prompt` 支持文本、token 序列和聊天消息；通过 `ModelInput.from_ints` 与 `SamplingClient.sample_async` 发送。 `SamplingParams` 支持 temperature、top_p、max_tokens 和 seed，`num_samples` 是文本请求的候选数。响应包含序列、终止原因和请求级 token 用量。 |
| Agent episode | 复用同一个只读 SamplingClient，通过 `PyTRIOAgentSampler` 和 `SamplingSnapshot` 给独立 workflow 提供策略。Agent 尝试数由 workflow 展开，轮次与 token 预算由 episode runner 执行。 |
| 生命周期 | 0.2.11 的 ServiceClient 和 SamplingClient 没有公开 close 方法，由 SDK 管理底层运行时。CLI 等待或取消已发起工作，关闭其拥有的 workflow、日志和输出文件，并调用兼容客户端公开提供的 close/aclose。 |
| 数据源 | `DatasetConfig` 与 `load_registered_dataset` 复用 Hub、本地文件、registry 和 source-to-target 列映射。GSM8K 的官方来源是 `openai/gsm8k` 的 `main` subset 与 `test` split。 |
| Tokenizer probe | 复用 calculator 示例的本地 `AutoTokenizer.from_pretrained` 和 `probe_tokenizer`，live 模式使用只读采样策略。 |

## 阶段 1：统一 root 命令与配置边界

### 修改范围

命令入口保持分离，eval 和 infer 分别放在 `triotune/cli/eval.py` 与 `infer.py`。共享只读策略配置、数据、输出和 runtime owner 放在 `triotune/utils/cli/`，训练数据契约放在同一目录的 `train_data.py`。不改变 SFT 配置语义。

### 实施步骤

1. 设计独立的 `EvalConfig`、`InferConfig` 或等价配置解析器。不要把 eval 字段塞入 `PPOConfig`、`SFTConfig` 或 `AgentConfig`。
2. 配置至少明确 `task_type`、模型来源、数据来源、生成参数、输出位置和 evaluator/workflow 引用。映射 `--dataset`、split/subset、dataset-info、dataset-columns、provider/revision 时复用 DatasetConfig 和 registry。
3. 为 text 与 Agent 的不同字段设定明确的 YAML 路径。CLI 参数默认使用 `argparse.SUPPRESS`，确保省略参数不覆盖 YAML。
4. 沿用现有 YAML 加载、配置相对路径、`--set` 和最终配置打印规则。`--print-config` 必须在 client、下载、tokenizer 和环境初始化前返回。Temperature、top-p、max-tokens、seed、num-generations、episodes-per-task 和 max-concurrency 只有在有真实后端映射且语义不重叠时才注册。
5. 将 `--resume-from` 与可采样策略 checkpoint 分开校验。eval/infer 拒绝训练 resume checkpoint。
6. 仅当 PyTRIO API 确认后才确定 `--model-source`、`--base-model`、`--checkpoint` 的组合约束和命令示例。

### 参数到配置的映射

实现前维护参数映射表，禁止多个参数名映射到同一概念却含义不同。至少覆盖：

| 参数组 | 配置/数据映射要求 |
| --- | --- |
| 策略来源 | base model 与可采样 sampler checkpoint 二选一或按 PyTRIO API 规定组合；训练 resume checkpoint 单独拒绝 |
| 数据源 | `--dataset`、split、subset、dataset info、列映射、provider/revision 复用现有 `DatasetConfig`/registry 能力 |
| 生成参数 | temperature、top-p、max tokens、seed、文本 num-generations 只在后端支持时开放并记录有效值 |
| Agent 运行 | workflow、task dataset、episodes-per-task、max concurrency、turn/token limits 按 AgentConfig/workflow 能力映射 |
| 评分与产物 | benchmark/evaluator/evaluator config、reference key、output file/output dir 的适用范围在 help 中说明 |

`batch-size`、`max-concurrency` 和 rollout batch 的含义必须区分。只有 runtime 语义明确时才选取对应的公开 flag。`infer --prompt` 与 `--dataset` 必须互斥。

### 阶段验收

- `triotune --help` 保留既有命令并列出 `eval`、`infer`。
- `eval --help` 和 `infer --help` 只显示各自适用参数。
- YAML、重复 `--set`、显式 CLI 的覆盖顺序有测试覆盖。
- `--print-config` 不初始化 PyTRIO、Hub dataset、模型 tokenizer 或 Agent 环境。

## 阶段 1A：补齐 RL 与 Agent 训练算法分发

此阶段落实 `rl_agent_cli_design_CN.md` 对训练命令的完整算法范围，再开始 eval/infer。不要用 PPOConfig 填充 DPO/OPD 字段，也不要将 Agent OPD 接到 PPO trainer 上。

### 修改范围

检查并按职责调整 `triotune/cli/rl.py`、`triotune/cli/agent.py`、`triotune/api/cli_args.py` 中现有配置，以及 `triotune/trainer/dpo_trainer.py`、`triotune/trainer/opd_trainer.py`、`triotune/agentrl/training/opd.py`。优先新增 algorithm-specific dispatch/helper。保留现有 PPO CLI 的解析和运行行为。

### 实施步骤

1. 为 `rl train` 增加 algorithm dispatch。PPO-family 继续走 `PPOConfig.for_algorithm` 与 `PPOTrainer`；`dpo` 走 `DPOConfig` 与 `DPOTrainer`；`opd` 走 `OPDConfig` 与 `OPDTrainer`。
2. 分别实现各算法配置解析和 schema 校验。DPO 校验 `messages`/prompt、`chosen`、`rejected`；PPO 和 OPD 校验 prompt rows；OPD 要求有效 teacher/teacher group 配置。拒绝 algorithm 不支持的 flags，不能静默忽略。
3. 将 CLI flags 分成公共和算法专属集合。按设计逐项核对 `--base-model`、LoRA rank、batch size、max steps、seed、learning rate、eval/save/sampler-save steps、state dir、resume、output dir、report target 和 run name；PPO-family 的 clip/update/KL/critic/async 参数，DPO 的 beta/max length，OPD 的 teacher/completion length/concurrency/KL/importance 参数只注册在适用命令帮助中。公共字段只在含义和 config route 一致时共用，通用 YAML 与 `--set` 路径在构造 trainer 前做类型和算法适用性校验。
4. 分别确认 DPO、OPD 已有的 checkpoint/resume 能力。只暴露 trainer 已能正确恢复的状态；不把 PPO 的 `resolve_resume()`、PPO manifest identity 或 async schedule 强行套到 DPO/OPD。
5. 将 `agent train` 增加算法分发。PPO-family 继续构造 PPOTrainer + AgentTrainingLoop；OPD 构造 OPDTrainer + AgentOPDTrainingLoop，并使用 agent workflow、teacher group 和现有 OPD turn-rollout 契约。
6. Agent OPD 目前在 `AgentOPDTrainingLoop` 中拒绝 async rollouts。CLI 必须在 client 和 workflow 初始化前拒绝 `agent.async_rollouts=true` 与 OPD 的组合，并说明这是当前训练 loop 的能力边界。不要伪造 Agent OPD 异步支持。
7. Agent PPO 保留 PPO 单槽 async 调度和 checkpoint identity 校验。将设计列出的 Agent runtime flags（workflow、turn/token/context budgets、sampling/tool/episode timeout、concurrency、trace、task limit）映射到 `AgentConfig`；只暴露配置中实际存在且适用于 `agent train` 的项。DPO/普通 OPD 不接受 PPO async flags。PPO/Agent resume 的 schedule、workflow identity 和完整 checkpoint 限制继续由现有实现负责。
8. 训练入口应按实际能力复用 trainer 的 `RunArtifacts`/`RunReporter`、metrics 和 sampler checkpoint lifecycle，不在 CLI 再造一套训练目录或摘要。CLI 结束时呈现实际 state checkpoint、sampler checkpoint、global step、run status 和输出路径。

### 阶段验收

- `rl train --algorithm` 只列出实际接入的 PPO-family、DPO、OPD，且 choices 从 trainer 支持集或单一权威常量校验。
- PPO、DPO、OPD 分别用各自 config/trainer 与数据契约完成 parser/config 测试和 fake-client 入口测试。
- `agent train` 支持 PPO-family 与同步 Agent OPD。Agent OPD 不触发 optimizer 以外的 PPO reward/advantage/critic 路径。
- 错误的 teacher、偏好数据、resume 类型和 async 组合均在远端 client 创建前失败。
- 测试覆盖现有 PPO async CLI、Agent async CLI 和新增算法路由；现有 SFT parser/配置行为不变。

## 阶段 1B：注册 `agent probe`

### 实施步骤

1. 在 `triotune/cli/agent.py` 为 `agent` 增加 action parser，保留现有 `agent train` 用法，并新增 `agent probe` 专属 options。
2. 复用 `triotune.agentrl.diagnostics.validation.probe_tokenizer` 和现有 workflow factory 契约，提供不启动环境的 tokenizer/template 检查。
3. 有限 live probe 必须通过显式选项触发，校验任务数量上限，使用 evaluation snapshot 和 workflow eval collection，不创建 optimizer update。
4. `--print-config` 在 tokenizer、sampler、workflow 和环境初始化前退出。失败和中断时关闭已创建资源并返回非零状态。

### 阶段验收

- `triotune agent --help` 显示 `train` 和 `probe`，probe 参数不会污染 train help。
- tokenizer-only probe 无需创建 PyTRIO training client 或外部环境。
- live probe 的 optimizer update 次数为零，资源生命周期和错误退出有测试。

## 阶段 2：共享策略采样和资源管理

### 修改范围

新增的只读策略 runtime helper 位于 `triotune/utils/cli/policy_runtime.py`，复用 `triotune/api/client_api.py` 的调用边界。共享 `run_blocking()` 保留 contextvars 并用于同步 PyTRIO fallback、tokenizer、工具和 renderer。

### 实施步骤

1. 依据阶段 0 确认的 API 创建共享 sampler/session owner，向 text runner 和 Agent workflow 提供一致的模型身份与采样配置。
2. 定义采样输入、返回文本/token、usage、finish reason、snapshot identity 的内部记录格式。只存后端确实提供的信息。
3. 让 helper 用单一 `try/finally` 生命周期管理创建的 client、snapshot、workflow 和异步任务。创建中途失败也要清理已创建资源。
4. 将 sampling parameters 校验集中在配置解析或 runtime 边界，拒绝负长度、无效温度、非法 top-p 和不支持的 seed 语义。
5. 提供可注入 fake sampler/runtime 的边界，便于测试 sampler 错误、取消和 close 行为。

### 阶段验收

- fake runtime 可验证成功、API 异常、取消、部分初始化失败时均执行清理。
- fake runtime 记录的调用中没有 optimizer/update API。
- 配置中的每个采样字段都能追踪到真实后端参数。

## 阶段 3：实现文本 `infer`

### 修改范围

infer 命令位于 `triotune/cli/infer.py`，复用 `triotune/dataset/sources.py`、现有 prompt renderer 和 `triotune/utils/cli/policy_runtime.py`。

### 输入契约

支持单条 `--prompt`，或数据源中的规范 `prompt`、`query`、字符串 `messages`、chat message 数组。单条 prompt 与 dataset 互斥。每行保留稳定 `id` 和源字段。Infer 不要求 reference、gold 或 evaluator。数据可以来自现有 loader 支持的本地文件、Hub ID 或注册 alias。

### 实施步骤

1. 实现数据加载、列映射、最大样本数和空数据检查。
2. 在任何采样前校验每条输入都能转成受支持的 prompt 表示，并提供 source、row index 和 field name 错误上下文。
3. 逐行调用共享 sampler，支持文本 `num_generations`。并发配置只在 runtime 有明确并发能力后加入。
4. 将结果写入 JSONL 或明确选择的 stdout。至少记录 id、原始输入、生成文本、模型/checkpoint 标识、有效采样参数、运行状态和后端提供的 usage。
5. 保证并发请求按输入稳定顺序输出，seed 派生规则写入 run metadata。
6. 写盘失败或采样失败时返回非零状态，标出成功条数和失败位置，不能把部分文件标为完整成功。

### 阶段验收

- 单条输入和批量 JSONL 输入均可运行。
- 覆盖缺 prompt、messages 格式错误、空文件、重复 ID、采样失败、输出不可写和中断。
- 输入文件不会被覆盖，成功行顺序稳定。

## 阶段 4：文本 `eval` 与数据评分契约

### 修改范围

eval 命令位于 `triotune/cli/eval.py`。有限的内置 evaluator 位于 `triotune/utils/cli/evaluators.py`，包含通用 exact match、GSM8K 和通过签名绑定的自定义 callable；没有增加插件注册系统。

### 数据契约

规范输入至少包含 `prompt` 或 `messages`。需要 reference 的 evaluator 通过显式 `reference_key` 读取 `reference`、`answer`、`completion` 或 `response`。Benchmark metadata 放在原始字段或 `metadata` 中。数据列映射仍按 source-to-target 方向执行。

标准化后的文本样本建议使用以下字段。`id` 缺失时由数据源、split 和原始行序号生成稳定 ID。

```json
{"id":"gsm8k-0001","prompt":"Solve the problem.","reference":"18","metadata":{"answer_type":"number"}}
```

`infer` 输入只需要 `id` 和 `prompt` 或 `messages`，不要求 reference。Agent 数据使用稳定 `task_id`、workflow 消费的 task payload 和可选 metadata。benchmark adapter 负责将数据源字段映射成 workflow schema。

### 实施步骤

1. 在模型采样前预检全部样本、reference、choices 和 evaluator 所需 metadata。
2. 定义 evaluator 输入为样本身份、生成结果、reference 和 benchmark metadata；定义逐样本输出字段和可聚合的 metric。内置 evaluator 遵循明确类型契约，用户 `module:callable` 扩展通过签名绑定和返回值校验接入，不新增复杂插件管理系统。
3. 首先实现通用 exact match 与 GSM8K adapter。GSM8K evaluator 负责从生成中抽取答案并按数字/文本归一化后比较，保存解析失败明细。
4. 明确 GSM8K 官方数据 ID、subset、split、prompt template 和 evaluator 版本。dataset registry 中 `train` 默认值不得被默认为 `test`。
5. 实现逐样本 predictions JSONL、metrics JSON、完整配置快照和 `completed`/`failed` 状态。任何失败都不能写完整成功指标。
6. 再按独立阶段实现 MATH-500/MATH、IFEval、MMLU-Pro。每项在 CLI choices 发布前核对官方 split、计分工具、依赖和许可。首版 eval 使用单一 benchmark/dataset，避免混合指标含义不清。
7. 空数据、所有样本被过滤、重复 ID、未知 alias、Hub 加载失败和 evaluator 缺必需字段均在可操作的边界报错。

### 标准文本 benchmark 实施映射

同一个 text evaluator 面向 SFT、PPO-family/RL、DPO、OPD 和 AgentRL 训练得到的可采样策略。训练算法不决定数据集或 metric。每个 benchmark adapter 必须明确数据字段、prompt 构造、split 和解析失败行为。

| Benchmark | 输入字段 | 必须实现的评分行为 | 适配阶段 |
| --- | --- | --- | --- |
| GSM8K test | `question`/`query`/`prompt` 与 `answer`/`response` | 提取最终答案、数字归一化、exact match、记录解析失败数。显式锁定官方 test split。 | 首个内置 text evaluator |
| MATH-500 或官方 MATH test | `problem`/`prompt` 与 `solution`/`answer` | 提取最终表达式并做表达式等价判断，不能只做原始字符串比较。验证数据来源与 test split。 | 后续文本 adapter |
| IFEval | instruction/prompt 与 instruction metadata | 使用官方约束检查器，输出 strict/loose accuracy 和逐约束结果。 | 后续文本 adapter |
| MMLU-Pro | question、choices、answer label/index | 解析选项并计算 accuracy，同时报告选项解析失败数。锁定 prompt template 和官方 split。 | 后续文本 adapter |

### 标准 Agent benchmark 实施映射

Agent benchmark 通过 AgentRL workflow 执行 episode，不能作为普通单轮 prompt 数据送进 sampler。Agent 指标按 task/episode 记录，并报告有效 task 分母、系统失败、工具错误和环境版本。

| Benchmark | task 输入 | 必须实现的评分行为 | 适配阶段 |
| --- | --- | --- | --- |
| WebShop | 稳定 task ID、用户目标和 workflow 所需环境状态 | 按官方任务 verifier 汇总 task success 和 episode success rate，固定任务集与环境版本。 | 首个 Agent benchmark，依赖和 split 核验后启用 |
| ALFWorld | task ID、初始 observation 和环境配置 | task success rate、有效动作率、平均步数。workflow 管理模拟器生命周期。 | 后续环境 adapter |
| τ-bench | task/user 对话、tool schema、状态和 verifier 配置 | 按官方 verifier 计算 task success，并按领域汇总。锁定工具和环境版本。 | 后续环境 adapter |

benchmark 只有在数据版本、split、prompt/template、metric protocol 和可选依赖都核验后才能加入 parser choices。registry 里有数据源 alias 不代表 benchmark adapter 已完成。

### 阶段验收

- 支持一个 registry 数据集和一个用户 JSONL 数据集的评测。
- 缺 reference、字段类型错、答案抽取失败、evaluator 抛错和结果文件写入失败都可诊断。
- SFT、RL、DPO、OPD、AgentRL 的模型来源走相同文本评测语义，不按训练算法分叉 evaluator。

## 阶段 5：Agent workflow eval 与 no-score infer

### 修改范围

复用 `triotune/cli/agent.py` 中的 workflow factory/import 契约、`AgentConfig`、Agent episode 类型和 `triotune/agentrl/training/evaluation.py` 指标。Agent eval 与 no-score infer 经独立策略 sampler 调用 workflow，不实例化 trainer 或 `AgentTrainingLoop`。

### 实施步骤

1. 规范 Agent task row 为稳定 `task_id`、workflow task payload 和可选 metadata。建议外层结构为 `{"task_id":"webshop-0001","task":{"goal":"..."},"metadata":{}}`。Benchmark adapter 将原始字段转换为 workflow 所需 schema。
2. 创建只读策略 snapshot，并用用户指定 workflow factory 初始化工具、环境、logger 和 scorer。配置校验后才打开环境。
3. 对 `eval --task-type agent` 调用 evaluation 收集路径，校验 task_id 唯一并汇总 success rate、pass@k、system failures、tool errors、turns 和 token metrics。明确 pass@k 的有效任务分母。
4. 对 `infer --task-type agent` 增加独立 no-score 收集能力。当前 `collect(is_eval=True)` 会评分并可能导出 rollout，因此在 workflow 里增加明确的收集选项或构建轻量 inference runner，使它可以不要求 scorer、不执行 trajectory export 和训练 acceptance hook，同时仍保存 turns/actions/tool results/observations/status。
5. 在 eval/infer 最外层保证 workflow `close()` 和 sampler/client close。若 workflow 初始化或 close 失败，保留原始运行异常并附加清理错误上下文。
6. Agent eval/infer 不实例化 optimizer 更新路径，且使用 fake trainer/client 验证 update 计数为零。
7. 只有 WebShop adapter 的任务 schema、环境依赖、split 和官方 success protocol 已校验后，才把 WebShop 注册为正式 benchmark。ALFWorld 和 τ-bench 放在后续独立阶段。

### 阶段验收

- Agent eval 要求有效 scorer/verifier，Agent infer 无需 benchmark scorer。
- 任务输入在模型调用前校验，重复 task_id、空任务列表和环境初始化失败均可诊断。
- 多 episode 输出保留 task_id 和稳定顺序，系统失败保留在成功率分母中。
- 工具、workflow、sampler 的资源在成功、异常和取消下均关闭。

## 阶段 6：产物、报告和命令体验

### 实施步骤

1. 统一输出结构：运行配置快照、`predictions.jsonl`、`metrics.json`（eval）和 completion status。Infer 不生成空的 benchmark metrics。
2. metadata 记录模型/checkpoint、tokenizer/chat template、数据 revision/split、benchmark/evaluator 版本、seed、采样参数、开始/结束时间和成功/失败计数。
3. 对 text predictions 和 Agent trace 明确是否保存完整 prompt、reference、metadata、tool payload。敏感字段的省略/屏蔽由配置控制，不默认把外部凭证写入结果；stable ID 和必要评分字段仍可用于关联结果。
4. 给 `eval`、`infer` 和 `agent probe` 写清楚 help 示例、互斥参数、默认输出位置和可识别错误。
5. 在 `--print-config` 输出中展示解析后的模型来源、数据来源、split、task type、evaluator/workflow 和有效采样参数，不触发任何外部请求。

### 训练命令产物核对

`rl_agent_cli_design_CN.md` 对训练产物还有独立要求。本实施阶段还需对 `rl train` 和 `agent train` 做以下核对：

1. 检查 PPO/DPO/OPD trainer 与 Agent loop 使用的 `RunArtifacts`、`RunReporter`、metrics 和 `SamplerCheckpoint` lifecycle，复用已存在的 schema 和路径语义。
2. 确认显式 `output_dir`、state checkpoint `state_dir`、resume manifest、sampler checkpoint 和 Agent episode trace 分别记录，不能把 sampler URI 报成可恢复训练状态。
3. 成功结束时报告算法、实际 optimizer updates、最终 state checkpoint、sampler checkpoint URI/step、metrics/log 路径、有效 async 模式与 run status。若某 trainer 不支持某项产物，摘要需明确标记缺失原因，不能伪造值。
4. 异常或用户中断沿用 trainer 生命周期终态和已写出的 artifacts。不要在 CLI 再写第二套和 trainer artifact schema 冲突的 summary。
5. 若修改异步模式的可观测性或吞吐报告，按设计文档固定硬件、数据、seed、更新数和 eval/save 频率，对照同步基线、正确性与资源代价。普通功能实现不应顺手更改训练调度或性能语义。

### 阶段验收

- 成功、失败、部分完成和用户中断状态明确。
- 输入记录、生成结果、评分和 run metadata 可通过 ID 关联。
- 错误返回码符合 root CLI 的异常策略，`--debug` 仍能请求 traceback。

## 阶段 7：回归、文档和最终检查

### 需要更新的文件

按实际改动更新以下位置，不创建重复文档或配置体系：

- `triotune/cli/main.py`、新增的 eval/infer parser 和 runtime module。
- `triotune/cli/rl.py` 与 `triotune/cli/agent.py`，仅修改算法分发和配置/生命周期缺口；PPO async 与 resume 路径保持原契约。
- 按算法需要新增 `triotune/cli/dpo.py`、`triotune/cli/opd.py` 或共享训练 dispatcher，避免把 DPO/OPD 模块字段挤进 PPO 专用配置解析。
- `triotune/agentrl/rollout/workflow.py` 或最小必要的 Agent infer 专用模块。
- `triotune/agentrl/training/opd.py` 与 `triotune/trainer/dpo_trainer.py`/`opd_trainer.py` 只在 CLI 暴露能力发现真实 trainer API 缺口时修改。优先复用现有公开 config/trainer/loop。
- `triotune/utils/artifacts.py`、`triotune/utils/lifecycle.py`、`triotune/utils/sampler_checkpoint.py` 先作为现有契约阅读和复用；只有发现共享 CLI 无法读取必要结果时才改动。
- `triotune/agentrl/types.py`、日志序列化代码，仅在 no-score episode 需要新的类型契约时修改。
- `triotune/dataset/sources.py` 仅在现有标准化能力确实不能表达 eval/infer schema 时修改。
- `tests/` 下 CLI parser、数据契约、sampler lifecycle、evaluator 和 Agent workflow 的直接相关测试。
- 更新本目录两份 CLI 设计文档和公开 CLI 使用文档，参数或数据契约发生变化时保持一致。

### 最小验证顺序

1. Parser/help/config merge 相关测试。
2. Dataset source、列映射和 prompt normalization 相关测试。
3. Text infer/eval fake sampler 与 evaluator 单元测试。
4. Agent no-score collection、Agent eval metrics、资源关闭和零 optimizer update 测试。
5. 训练算法路由直接覆盖 `tests/test_dpo_trainer.py`、`tests/test_opd_trainer.py`、`tests/test_agent_opd.py`、`tests/test_async_train_cli.py` 及新增的 CLI dispatch tests。
6. 现有 `tests/test_cli_sft.py`、Agent async pipeline 和 `tests/test_run_artifacts.py`。
7. 仅当依赖可用且不需外部训练资源时运行现有 GSM8K/Agent smoke 测试；报告实际执行的命令和结果。
8. `git status --short`、完整 `git diff`、`git diff --check`，确认没有输出缓存、数据集、日志或其他生成文件进入改动。

### 本次实际验证

- `.venv/bin/python -m compileall -q triotune examples/gigpo tests`：通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_policy_cli.py'`：20 项通过，覆盖 text/Agent eval/infer、GSM8K/WebShop 契约、失败退出、YAML 覆盖与输出产物。
- `.venv/bin/python -m unittest discover -s tests -p 'test_policy_runtime.py'`：5 项通过，覆盖 sampler 初始化、checkpoint URI、取消和资源关闭。
- `.venv/bin/python -m unittest discover -s tests -p 'test_policy_evaluators.py'`：4 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_train_cli_dispatch.py'`：4 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_async_train_cli.py'`：4 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_cli_sft.py'`：5 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_cli_config.py'`：15 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_agent_episode_runner.py'`：16 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_webshop_opd_eval.py'`：15 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_webshop_gigpo_example.py'`：27 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_dpo_trainer.py'`：23 项通过；`.venv/bin/python -m unittest discover -s tests -p 'test_opd_trainer.py'`：28 项通过；`.venv/bin/python -m unittest discover -s tests -p 'test_agent_opd.py'`：11 项通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_ppo_config_algorithms.py'`：5 项通过；PPO-family、critic、reward plugin、Agent async pipeline 与 Agent loop 直接相关测试通过。
- `.venv/bin/python -m unittest discover -s tests -p 'test_dataset_sources.py'`：3 项通过；`test_dataset_registry.py`：8 项通过；`test_dataset_processing.py`：12 项通过。
- 使用真实 pinned WebShop checkout、索引和环境，通过 CLI 的 WebShop workflow adapter 执行一条 official eval task；PyTRIO ServiceClient 由 fake sampler 替代。采样、verifier、episode 输出、task_score、环境 revision 和资源关闭均通过。此 smoke 不访问远程模型服务。
- `git diff --check` 与 `git diff --cached --check`：通过。

WebShop 可选环境依赖按 `uv pip install --python .venv/bin/python -r examples/gigpo/requirements-webshop.txt` 安装；Java 使用仓库已有的 `.cache/webshop-java`。这些环境依赖没有加入 TrioTune 核心 dependencies。

当前实现范围不引入 EvalScope/OpenCompass 等评测框架，不实现图像/音频输入或分布式 benchmark runner，不提供未经 PyTRIO API 验证的本地模型/任意 checkpoint 加载语义。

## 最终验收清单

- [x] 当前工作分支未被切换，原有未提交文件完整保留。
- [x] 已有 `sft`、`rl train`、`agent train` 参数和行为通过直接相关回归。
- [x] 现有 Python Trainer API 和 SFT 配置/默认行为通过直接相关回归。
- [x] `rl train` 通过独立 config/trainer 路径支持 PPO-family、DPO、OPD。
- [x] `agent train` 支持 PPO-family 与同步 Agent OPD；DPO 不作为在线 Agent 算法。
- [x] DPO preference、PPO/OPD prompt 和 Agent task rows 在 PyTRIO client 创建前校验。
- [x] checkpoint resume 按 trainer 算法和 loop 类型校验，sampler checkpoint 单独加载。
- [x] 训练 artifacts 与结束摘要继续由 trainer 生命周期管理。
- [x] `triotune eval` 与 `triotune infer` 支持 text/Agent 和统一采样策略来源。
- [x] 各训练算法的 sampler checkpoint 可进入同一文本 eval/infer 路径。
- [x] Agent eval 使用 workflow scorer；Agent infer 跳过 scorer 和 trajectory exporter。
- [x] GSM8K 文本 benchmark 与 WebShop workflow benchmark adapter 已实现；fake sampler 驱动的统一 CLI smoke 使用真实 WebShop checkout、索引、verifier 和 pinned revision。
- [x] eval 输入、reference、split、task row、evaluator 和产物契约已写入 CLI help 与中英文文档。
- [x] eval/infer/probe 不构造 trainer/optimizer，失败时不写 completed metrics。
- [x] 资源关闭、stable ID、输出顺序、失败状态和退出码由直接相关测试覆盖。
- [x] 直接相关回归、完整 diff 检查和 `git diff --check` 已执行。
