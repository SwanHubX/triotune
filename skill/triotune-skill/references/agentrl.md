# AgentRL、Agent OPD、GiGPO 与 OpenAI 集成

`triotune.agentrl` 用于训练多轮调用工具、读取环境观察并完成任务的模型：同一批共享固定 PyTRIO 快照，工具观察保留在上下文但不进策略损失，严格对齐原始 token、行为 logprob、奖励与分组身份。

> 需安装 `triotune[ppo]`；OpenAI 集成另装 `triotune[openai]`（本地 HTTP 代理/第三方回调装 `triotune[openai-proxy]`）。仓库完整案例见 `examples/agent/{calculator,webshop-tcod,revisql}/` 与 `examples/gigpo/`。

## 训练数据准备

AgentRL 的数据行必须和 workflow 的输入契约一致，通常至少包含 `task_id`、`messages` 和 workflow 需要的环境字段；最终 reward 由 workflow/scorer 计算，不是普通 GRPO 的 `answer` 字段。用户给出 URL、Hub ID 或本地任务文件时，先读取 [训练数据准备与落盘](dataset-prep.md)，在当前项目的 `data/` 下生成 `data/prepare_agent_dataset.py`，将原始字段转换为 workflow 可读取的 JSONL，并固定 `task_id`、split 和环境配置。

AgentRL 不能无条件把 GSM8K 当作可运行数据集：没有工具 workflow、环境和 scorer 时，GSM8K 只能作为普通 GRPO 的默认数据。用户没有 AgentRL 数据时，优先复用 `examples/agent/calculator/` 的任务文件和 workflow，或先询问工具、环境和成功条件；不要生成一个缺少 workflow 的伪 AgentRL 训练命令。准备脚本输出后先运行 `triotune agent probe`，再运行训练 CLI。

## 1. 训练前必做：`triotune agent probe`

```bash
# 默认仅检查 tokenizer 与 chat template（不发远端采样）
triotune agent probe --base-model Qwen/Qwen3.5-4B

# 显式 live probe：试跑 1~10 个任务检验解析、工具与评分（不更新权重）
PYTHONPATH=. triotune agent probe --live true \
  --base-model Qwen/Qwen3.5-4B --dataset data/tasks.jsonl --dataset-split test \
  --limit 2 --workflow examples.agent.calculator.agent:calculator_workflow
```

> `--checkpoint` 只接受 `trio://` Sampler URI 且仅在 `--live true` 生效；live 模式使用策略 tokenizer，不能同时传 `--tokenizer`。

## 2. CLI 训练与 Workflow 工厂契约

`triotune agent train` 支持 11 种 PPO 系列预设和同步 Agent `opd`（**不支持 `dpo`**）。

```bash
PYTHONPATH=. triotune agent train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --lora-rank 8 \
  --train-dataset data/tasks.jsonl --workflow pkg.mod:make_workflow \
  --batch-size 2 --num-generations 4 --max-turns 6 \
  --max-generated-tokens 1024 --max-steps 10 --print-config
```

- **Workflow 工厂签名**：`--workflow module:callable`（或 YAML `workflow.factory` + `workflow.settings`）接收 `config: AgentConfig`、`tokenizer` 及 `workflow.settings` 关键字参数，返回 `AgentRolloutWorkflow`。

```python
from triotune.agentrl import (
    AgentConfig, EpisodeScore, FunctionTool, FunctionToolExecutor,
    RewardAssignment, ToolActionError,
)

def my_tool(x: float) -> float:
    if x < 0:
        raise ToolActionError("x must be >= 0")  # 可恢复动作错误 -> 反馈给模型自纠
    return x ** 0.5

class MyScorer:
    async def score(self, row, episode) -> EpisodeScore:
        ok = episode.status == "completed" and (episode.final_text or "").strip() == str(row["answer"])
        costs = tuple(
            RewardAssignment("turn", -0.01 * len(t.tool_results), position=i, source="tool_cost")
            for i, t in enumerate(episode.turns) if t.tool_results and t.generation.tokens
        )
        return EpisodeScore(float(ok), ok, assignments=costs)

def make_workflow(*, config: AgentConfig, tokenizer, logger=None):
    tools = FunctionToolExecutor([FunctionTool("sqrt", "Square root", {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}, my_tool, retry_safe=True)])
    return config.build_workflow(tokenizer=tokenizer, tools=tools, scorer=MyScorer(), logger=logger)
```

## 3. 运行时、轨迹导出与调度关键设置

- **故障隔离与重试**：
  - `ToolActionError`（参数错误等）作为观察进入下一轮；`ToolSystemError`（环境/网络故障）按 `agent.on_system_failure`（`raise` | `drop_group`）处理，不静默变零分。
  - 工具仅在 `FunctionTool(..., retry_safe=True)` **且** `agent.retry.retry_tools: true` 时才重试；无幂等性的副作用工具禁止开启。
- **轨迹导出（`agent.export_mode`）**：
  - `concat`（默认）：整条 episode 导出为一行。
  - `individual`：每个生成轮次一行（独立算 GAE，前序仅作上下文）。
  - `branch`：按交互树导出（需执行器真实填充 `episode.branches`），配合 `shared_prefix_policy`（`deduplicate` | `repeat` | `weighted`）。
- **限额、压缩与缓存**：
  - `agent.limits`：`max_turns`、`max_tokens_per_turn`、`max_generated_tokens`、`max_context_tokens`、`sampling_timeout`、`tool_timeout`、`episode_timeout`。
  - `agent.context_compaction: true` 保留首提示、最近交互与错误交互并摘要旧轮次（改变上下文，需重评成功率）；`prefix_cache_size` 仅缓存模板分词。
- **并发与异步预取**：`agent.max_concurrency` 控制同批并行 episode 数；`agent.async_rollouts: true` 开启跨步预取，须满足 **`max_policy_staleness >= rollout_prefetch_capacity`**（完整本地 checkpoint 最多支持 1 个预取槽位）。
- **续训注意**：Agent 续训必须用本地 JSON manifest，且 `workflow.factory`/settings、算法和 async 设置须与保存时一致。

## 4. Agent OPD 与 GiGPO

- **Agent OPD**：`triotune agent train --algorithm opd --teacher-model ...`（Python 用 `AgentOPDTrainingLoop`）。**强制同步 rollout**（设 `agent.async_rollouts=true` 启动前即报错）；多教师组用顶层 `teacher_group` 为整次运行选择。
- **GiGPO**：通过 `GiGPOAdvantageProvider` + `GiGPOConfig` 在组级 episode 优势上叠加 anchor observation 步级优势。完整 WebShop 配方见 `examples/gigpo/`（先用 `bash examples/gigpo/scripts/run-gigpo-webshop.sh --mode check` 检查 Java 11、Git 与 WebShop 索引）。

## 5. OpenAI SDK 集成（`@function_tool` + `PyTRIOBackend`）

适合使用原生 tool-call 协议或对接已有 OpenAI Agent（训练走 PyTRIO，**无需 OpenAI API key**）：

```python
from triotune.agentrl import AgentRolloutWorkflow, AgentTrainingLoop, EpisodeLimits, OpenAIEpisodeExecutor, function_tool
from triotune.agentrl.integrations.openai import Agent, OpenAIClient, OpenAIWorkflow, PyTRIOBackend

@function_tool(retry_safe=True)
def add(a: float, b: float) -> float:
    return a + b

def make_openai_workflow(snapshot):
    # 每次必须新建 client/backend/Agent 并绑定当前 snapshot，禁止跨候选复用共享 client
    client = OpenAIClient(backend=PyTRIOBackend(snapshot, model="Qwen/Qwen3.5-4B", max_tokens=256))
    return OpenAIWorkflow(Agent(name="calc", instructions="Use add.", tools=[add], model="Qwen/Qwen3.5-4B", client=client))
```

- 外部 OpenAI 服务（`ExternalOpenAIBackend`）的响应与 provider trace **不可**直接用于 PPO 训练；不要在 `EpisodeScorer` 和 SDK reward 回调里重复提交同一终局奖励。
- 接入第三方异步 Agent 或标准 `AsyncOpenAI` client 的 HTTP 转发详见仓库 `docs/source_cn/services/agentrl/openai-integration.md`（需 `triotune[openai-proxy]`）。
