# TrioTune `eval` 与 `infer` CLI 方案

## 目标和边界

提供面向所有已支持策略模型的独立推理与评测入口。模型可以来自 SFT、PPO-family、DPO、OPD 或 AgentRL 训练，命令按评测任务选择执行路径，不要求用户按训练算法分别维护一套 CLI。

```text
triotune infer    生成文本或执行 Agent episode，不评分
triotune eval     运行生成与任务评分，输出指标和逐样本记录
triotune agent probe   检查 Agent workflow、工具和 tokenizer
```

`infer` 与 `eval` 共享模型来源解析、数据加载、采样配置和结果记录。文本任务走单轮 sampler 路径；Agent 任务走已注册的 AgentRL workflow，保留多轮动作、工具调用、环境观察和任务评分。`eval` 负责选择评分器并汇总结果。Agent episode 评测是首期能力，不应被延期为“未来扩展”。

CLI 不根据训练算法名称推断 benchmark，也不隐式使用训练配置中的 validation 数据。用户显式指定策略版本、数据 split 和任务类型。评测过程不执行 optimizer update。

## 与训练算法的关系

| 训练来源 | `infer` 文本任务 | `eval` 文本任务 | Agent episode |
| --- | --- | --- | --- |
| SFT | 支持 | 支持 | 配置 Agent workflow 后支持 |
| PPO-family / RL | 支持 | 支持 | 配置 Agent workflow 后支持 |
| DPO | 支持 | 支持 | 配置 Agent workflow 后支持 |
| OPD | 支持 | 支持 | 配置 Agent workflow 后支持 |
| AgentRL | 支持，适用于单轮 prompt | 支持 | 原生支持 workflow 与 task 数据 |

生成/评测接口消费可采样的策略来源，而不是训练算法私有对象。算法名称写入元数据用于追踪，不改变 evaluator 的输入语义。普通语言模型策略进行 Agent episode 评测时，需要提供兼容的 workflow、工具协议和任务适配器。

## 建议的 CLI

```bash
triotune infer \
  --config eval.yaml \
  --task-type text \
  --model-source sampler-checkpoint \
  --checkpoint <sampler-checkpoint-reference> \
  --dataset ./prompts.jsonl \
  --output output/predictions.jsonl

triotune eval \
  --config eval.yaml \
  --task-type text \
  --model-source sampler-checkpoint \
  --checkpoint <sampler-checkpoint-reference> \
  --dataset gsm8k \
  --dataset-split test \
  --benchmark gsm8k \
  --output-dir output/gsm8k-eval

triotune eval \
  --config agent-eval.yaml \
  --task-type agent \
  --checkpoint <sampler-checkpoint-reference> \
  --benchmark webshop \
  --output-dir output/webshop-eval
```

配置文件承载完整的 workflow、环境、工具、评测器和数据源配置。常用参数支持 CLI 覆盖，省略的 CLI 参数不覆盖 YAML。`--print-config` 在模型服务、数据下载和环境创建前输出最终配置并退出。

`--model-source` 和 `--checkpoint` 的精确语法要以当前 PyTRIO 公共 sampler API 为准。实现阶段先确认从基础模型或 sampler checkpoint 创建 evaluation snapshot 的方法、资源关闭方式和采样返回格式。训练 state checkpoint 由 `--resume-from` 专门恢复训练，不能误用作推理模型。若 PyTRIO 不支持直接从某种模型来源采样，CLI 应报明确错误，不伪造本地路径语义。

## 标准 benchmark 选择

评测集按任务与指标选择。SFT、RL 和 AgentRL 可以评测同一文本 benchmark，只要策略具备文本生成接口；AgentRL 的多轮能力则通过环境 benchmark 测量。首期内置适配器优先覆盖仓库已有数据和运行路径，其他 benchmark 可以通过通用数据格式和 evaluator factory 接入。

| 任务 | Benchmark | 适用训练策略 | 数据字段 | 指标与执行要求 |
| --- | --- | --- | --- | --- |
| 数学推理 | GSM8K test | SFT、PPO-family、DPO、OPD、AgentRL 文本模式 | `question`/`query`/`prompt` 和 `answer`/`response` | 从输出提取最终答案后归一化精确匹配；记录样本数和准确率。仓库已有数据注册和 reward 示例，适合作为首个端到端 evaluator。 |
| 数学推理 | MATH-500 或 MATH test | 同上 | `problem`/`prompt` 与 `solution`/`answer` | 抽取最终表达式并进行题型适配的等价判断；不能把字符串 exact match 当作数学等价。仓库现有 MATH 注册项需核对其 split 是否为官方 test。 |
| 指令遵循 | IFEval | 同上 | instruction/prompt 与可选 reference，通常需额外 instruction metadata | 用官方可验证约束检查器输出 strict/loose accuracy；保留每条 instruction 的判定明细。需确认许可和官方数据获取方式。 |
| 多项选择知识 | MMLU-Pro | 同上 | question、choices、answer index/label | 从回答解析选项并计算 accuracy；保存解析失败数。作为第二阶段标准 benchmark，须核对官方 split、prompt 构造和许可。 |
| 网页购物 Agent | WebShop | AgentRL 或兼容工具调用的策略 | official eval split 的稳定 task ID 与 goal index；workflow 加载固定商品环境 | verifier 必须给出 task_score；success 定义为 episode 正常完成且 task_score == 1；记录 task score、pass@k 与环境 revision。workflow 由 WebShop 示例或环境插件提供。 |
| 文本交互 Agent | ALFWorld | AgentRL 或兼容环境交互的策略 | task ID、初始 observation、环境配置 | task success rate、有效动作率、平均步数；以 workflow 管理模拟器生命周期。 |
| 交互式工具使用 | τ-bench | AgentRL 或兼容工具调用的策略 | user/task 对话、工具 schema、状态与 verifier 配置 | 按 benchmark verifier 计算 task success，按领域分别汇总；需要锁定环境、工具版本和官方评测协议。 |

此表定义推荐的首批 benchmark，不表示每项均已有随仓库分发的数据或运行依赖。实施时将每项标注为 `内置`、`通用数据适配` 或 `外部环境插件`，并只把已完成校验的条目放入 CLI choices。不要把所有算法强行映射到同一 benchmark，也不要按训练算法预设默认评测集。

### 推荐实现次序

1. `GSM8K` 文本评测打通共享 sampler、数据契约和结果文件。
2. 通用文本 evaluator 支持本地 JSONL 和任意列映射，以便 SFT/RL/DPO/OPD 的用户数据可评。
3. `WebShop` Agent evaluator 复用 AgentRL workflow 和 episode metrics，验证 Agent 模式独立于训练更新。
4. 再增加 MATH-500、IFEval、MMLU-Pro、ALFWorld、τ-bench 的正式适配器。每个适配器都要锁定官方数据版本、split、prompt 模板和计分脚本版本。

## 数据格式契约

复用 `triotune.dataset.sources` 的来源加载、`DatasetConfig.format` 和 `columns` 标准化。数据源列映射负责将原始列转换为规范字段；benchmark/evaluator 负责解释 reference、选项、任务元数据。不要为单个 benchmark 添加通用 CLI 的特例列参数。

### 文本 infer 输入

支持单条 `--prompt`，或本地/Hub 数据源。每行至少包含一种输入：

```json
{"id":"ex-001","prompt":"What is 17 × 19?"}
{"id":"ex-002","messages":[{"role":"user","content":"Explain gravity."}]}
```

`messages` 接受字符串或标准 chat message 数组。复用现有 prompt 渲染和 tokenizer 路径，记录实际采用的 chat template 标识。`infer` 不要求 reference、gold、reward 或 evaluator。

### 文本 eval 输入

每行至少有 `prompt` 或 `messages`，并为需要 reference-based scoring 的 evaluator 提供 `reference`。推荐标准化后的行：

```json
{"id":"gsm8k-0001","prompt":"Janet has 3 apples...","reference":"18","metadata":{"answer_type":"number"}}
```

对于仓库已有训练/评测数据，可用 `--dataset-columns` 将原始字段映射为 `prompt` 和 `reference`，例如 `question -> prompt`、`answer -> reference`。保留原始记录中的 task metadata，避免 mapping 覆盖原字段。若 benchmark 使用执行验证或约束检查，不要求纯文本 gold，但必须由 evaluator 明确列出其必需字段。

规范字段如下：

| 字段 | 是否必需 | 说明 |
| --- | --- | --- |
| `id` | 推荐 | 数据集内稳定且唯一的样本 ID；缺失时由数据源标识、split 和原始行序号生成。 |
| `prompt` 或 `messages` | 必需 | 文本模型的输入，可为字符串或 chat message 列表。 |
| `reference` | 取决于 evaluator | 参考答案或目标标签。可通过 evaluator 的 `reference_key` 将 `answer`、`completion`、`response` 等源字段映射进来。 |
| `metadata` | 可选 | benchmark 专属选项、答案类型、约束或 evaluator 使用的额外上下文。 |

现有 loader 的 `columns` 是 `source_column -> canonical_column`。评测配置须单独明确 evaluator 的 `reference_key` 和 metadata 字段，不能假设数据 source 的 `format=prompt` 会自动产生 gold answer。缺少 evaluator 必需字段时，在采样前按数据源、行号和字段名报错。

### Agent infer/eval 输入

Agent 任务必须以数据集 task row 和 workflow 配置共同定义。规范 task row 使用稳定的 `task_id`、workflow 读取的 `task` 对象和可选 `metadata`；`task` 内字段由 benchmark workflow 声明。示例结构如下。

```json
{"task_id":"webshop-0001","task":{"goal":"Find the requested item"},"metadata":{}}
```

环境状态、工具定义、reset/close 逻辑由 AgentRL workflow 提供。数据可由本地 JSONL/Parquet、Hub dataset 或环境 task loader 提供，benchmark adapter 负责将原始 task 列映射到上述结构。workflow 应明确其接受的 row schema，不能把 Agent task 当成普通 `messages` 就调用单轮 sampler。

`eval --task-type agent` 要求 task scorer/verifier，并输出 episode 级成功状态。`infer --task-type agent` 只收集 episode 和 trace，不计算 benchmark 分数。Agent collection 提供明确的 inference/no-score 参数，允许无 scorer 并跳过 trajectory export，同时保留 action、tool call、observation 和失败状态。eval 复用 Agent episode schema 与 `evaluation_metrics`，不调用 PPO update。

多次采样时使用 `--episodes-per-task`，避免把文本任务的 `--num-generations` 误解为独立 Agent episode。pass@k 只对每个 task 至少运行 k 次的任务计算，并报告有效任务分母、系统失败数、工具调用错误和环境版本。

## 参数分组

### 共享参数

- `--config`、`--set`、`--print-config`：遵循现有 CLI YAML 合并和显式覆盖规则。
- `--task-type text|agent`：选择单轮生成或 Agent workflow 路径。
- `--model-source`、`--base-model`、`--checkpoint`：明确策略来源。具体 checkpoint 语义以 PyTRIO 支持为准。
- `--dataset`、`--dataset-split`、`--dataset-info`、`--dataset-columns`、`--max-examples`：复用数据源配置；显式 split，不从训练 validation 隐式推断独立 test。
- `--temperature`、`--top-p`、`--max-tokens`、`--seed`：仅开放已映射到底层 API 的参数，结果记录有效值。
- `--output` / `--output-dir`：明确文件与运行目录语义，不覆盖输入文件。

### eval 专属参数

- `--benchmark`：选择已注册的 benchmark 适配器。应能从配置中推导 evaluator 所需的数据字段和环境插件。
- `--evaluator`：自定义或通用 evaluator，例如 `exact_match`、`choice_accuracy`、用户 `module:callable`。
- `--evaluator-config`：答案抽取、归一化、参考字段、metric 选项。
- `--batch-size` 或 `--max-concurrency`：只选一个语义明确的并发参数，并按真实 runtime 能力实现。
- `--episodes-per-task`：仅 Agent benchmark 使用。

### infer 专属参数

- `--prompt` 与 `--dataset` 互斥。
- `--num-generations`：文本任务每行生成数量；Agent episode 任务使用 `--episodes-per-task`。
- `--output`：JSONL 文件或 stdout，默认行为写入 help。

## 输出契约

`infer` 写出 JSONL，每行包含 `id`、原始输入字段、生成文本或 episode、有效 generation 参数、模型来源、usage（API 可提供时）、运行状态和错误信息。Agent 记录保留 task ID、turn、action/tool call、observation、score 及耗时。

`eval` 输出运行配置快照、`metrics.json` 和逐样本 `predictions.jsonl`。文本记录包含 reference、raw output、normalized prediction、score、解析状态和必要 metadata。Agent 记录包含完整 episode 结果和 scorer 输出。结束状态应区分 `completed` 与 `failed`，写入异常或模型请求失败不能留下伪装为完整成功的 metrics。

无论任务类型，结果至少记录模型/checkpoint 标识、tokenizer/chat template、数据源 revision/split、benchmark/evaluator 版本、seed、采样参数、开始/结束时间和成功/失败计数。敏感 prompt 或 tool payload 的脱敏由用户配置控制，默认不要额外复制密钥。

## 失败、资源和正确性约束

- 数据为空、必需字段缺失、字段类型错误、ID 重复、所有行过滤、未知 benchmark、Hub 下载失败时提供带数据源和样本位置的错误。
- 在生成前校验数据契约和 evaluator 配置，避免模型已运行后才发现 reference 缺失。
- evaluator 对模型输出打分，不持有 optimizer、训练 client 或 update 权限。Agent eval/infer workflow 只能收集 evaluation episode；无评分 infer 必须跳过 scorer 和 trajectory export。
- PyTRIO 请求、workflow、工具或写盘失败时关闭已创建资源并返回非零状态码。支持明确的逐条失败策略，汇总完整状态和已完成数量。
- 多样本并发不得改变输出顺序和 stable ID。seed 派生规则必须记录。
- 所有参数需映射到实际 sampler/workflow API。没有 API 支持的能力不放入 CLI help。

## 分阶段实现

### 阶段 0：确认运行时依赖

核对当前 PyTRIO sampler API、snapshot/checkpoint 加载、异步调用 helper、采样返回结构和 client 生命周期。核对 AgentRL evaluation snapshot、workflow `collect(is_eval=True)`、episode serializer 与 scorer API。确定普通模型如何安全地复用 Agent workflow。

### 阶段 1：共享配置、输入和结果记录

定义共享的 model source、generation、dataset 与 output 配置。直接复用现有 config override、dataset sources、prompt renderer、runtime helper 和 artifact 目录约定。先保证 CLI help、`--print-config` 与数据校验，再接采样。

### 阶段 2：文本 infer/eval

完成 JSONL prompt/messages 输入、列映射、GSM8K benchmark evaluator 和通用 exact-match/choice evaluator。验证 SFT/RL/DPO/OPD/AgentRL 模型均能通过同一策略来源接口运行。实现逐行结果及指标摘要。

### 阶段 3：Agent infer/eval

复用 AgentConfig、workflow factory、AgentRolloutWorkflow evaluation 收集逻辑和 AgentRL metrics。补齐无评分 episode 收集模式，确保 infer 不要求 scorer、不导出训练 trajectory。先接仓库已有 calculator/WebShop 示例所需的任务行接口；benchmark 包装保持 workflow/adapter 责任，不把环境逻辑塞进通用 CLI。

### 阶段 4：补齐标准 benchmark

按 benchmark matrix 逐个增加并验证官方数据 split、prompt 构造、计分脚本和外部环境依赖。首期正式发布的 benchmark 命令 choices 只列完成适配的项。

### 阶段 5：回归文档

验证 `triotune sft` 参数、默认值与训练入口保持兼容。覆盖配置合并、数据 schema、采样成功/失败、Agent 资源关闭、evaluator 边界、输出完整性和不触发 optimizer update。补充中英文 help、示例和数据格式文档。

## 验收标准

- 同一 `eval`/`infer` 策略来源支持 SFT、RL、DPO、OPD 和 AgentRL 训练得到的可采样策略。
- 文本模式支持单条 prompt 和批量 `prompt`/`messages` 数据；eval 可将 benchmark 源字段映射到 reference。
- Agent 模式通过 workflow 执行 episode，支持无分数 infer 和有 scorer 的 eval。
- 首批正式 benchmark 至少包括 GSM8K 文本和一个 Agent 环境 benchmark，并保留标准 benchmark 扩展路径。
- 输出可复现地标识模型、数据、split、evaluator 和环境版本。
- 测评过程中不执行训练更新，失败时不会报告完整成功。
