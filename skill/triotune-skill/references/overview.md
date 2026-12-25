# Triotune 架构边界、仓库地图与 Python API 契约

## 1. Triotune 与 PyTRIO 的封装关系

| 层面 | Triotune（客户端）负责 | PyTRIO（云端服务 + SDK）负责 |
| --- | --- | --- |
| 数据与输入 | 加载本地/HF/ModelScope/注册表数据、列映射、格式转换、chat template / processor 渲染、图片检测与视觉展开 | 远端模型分词后端与多模态前向 |
| 算法编排 | SFT mask、DPO 损失、11 种 PPO 系列（advantage/GAE/clip/KL/动态采样）、OPD 教师对齐、AgentRL 多轮工具与轨迹对齐 | 模型权重、`forward_backward` / `forward_backward_custom`、`optim_step`、`sample`、`compute_logprobs` |
| 调度与工程 | 同步/异步 rollout 预取、策略 staleness 检查、请求自动拆分、统一 CLI、版本化产物目录、manifest、SwanLab/TensorBoard/W&B、32 项评测基准 | `trio login` 鉴权、`trio` CLI 工作区/文件/批量管理、云端 Train & Sampler 权重托管 |

> 本地无需 CUDA/GPU；`triotune[ppo]` / `triotune[dpo]` 中的 `torch>=2.3` 仅在本地计算标量/logprob 级自定义损失。

## 2. 三层选型决策

1. **优先 Triotune CLI**：标准 SFT（含图像 SFT）、DPO、11 种 PPO 系列（配 `--reward` 工厂）、Prompt OPD、AgentRL/Agent OPD（配 `--workflow` 工厂）、推理与基准评测。
2. **进阶 Triotune Python API**：内存数据、应用内嵌、自定义 `PPOTrainer.step(trajectories)` 循环、多 Teacher `OPDTeacherSpec`/`OPDTeacherGroup`、GiGPO / OpenAI Agent 集成、`PreparedInput` 混合 batch。
3. **下沉 PyTRIO SDK / `trio` CLI**（可配 `pytrio-skill`）：工作区管理（`trio model/checkpoint/file/batch`）、离线 Batch API、OpenAI 兼容端点直连，或 Triotune 未内置的底层新损失/稀疏监督（如 Decision Model）。直接调 PyTRIO client 时注意：`ServiceClient`/`TrainingClient`/`SamplingClient` 无 `close()`，异步 `forward_backward_async`/`optim_step_async` 需两次 `await`。

## 3. 包结构与仓库导航地图

| 包 / 路径 | 职责与核心入口 |
| --- | --- |
| `triotune.api` | 统一公开入口：配置类、`PyTRIOConfig`/`ResourceMetadata`、`MediaConfig`、`PreparedInput`、`prepare_sft`/`prepare_prompt`/`prepare_preference`、`causal_datum`/`completion_datum`、`score_completion`、`compute_train_tokens`/`compute_target_tokens`/`compute_sample_tokens` |
| `triotune.cli` | `sft`、`rl`、`agent`、`probe`、`infer`、`eval` 子命令入口 |
| `triotune.dataset` | `load_dataset_bundle`、`load_registered_dataset`、`register_dataset_converter`、`MediaContext`、`ProcessorResolver` |
| `triotune.template` | 原生对话模板（`select_template(tokenizer, "qwen4_moe")`） |
| `triotune.trainer` | `SFTTrainer`、`PPOTrainer`（含 `triotune.trainer.ppo.Trajectory`）、`DPOTrainer`、`OPDTrainer` 及各自 `Config`/`State` |
| `triotune.agentrl` | `AgentConfig`、`EpisodeRunner`、`FunctionTool`/`FunctionToolExecutor`、`AgentRolloutWorkflow`、`AgentTrainingLoop`、`AgentOPDTrainingLoop`、`GiGPOAdvantageProvider`、`OpenAIEpisodeExecutor`、`PyTRIOBackend`、`function_tool` |
| `triotune.utils` | `evaluation`（`EvalRequest`, `evaluate`, `evaluate_async`）、`config`（`load_yaml_config`）、checkpoint/reporting |

**源码仓库与文档/示例入口**（仓库：`https://github.com/SwanHubX/triotune`，在源码根目录内可直达）：
- 中文文档总目录：`docs/source_cn/index.md`（接口 `interfaces/`、指南 `guides/`、算法 `algorithms/`、AgentRL `services/agentrl/`、排错 `how-to/debug-common-errors.md`）。
- 可运行示例目录：`examples/sft/`（含 `baseline.yaml` 与 `samples/tiny_prompt_completion.jsonl`）、`examples/vision/`、`examples/ppo/`、`examples/grpo/`、`examples/dpo/`、`examples/opd/`、`examples/agent/{calculator,webshop-tcod,revisql}/`、`examples/gigpo/`。

## 4. 环境、Extras 与已知模型清单

- **安装与鉴权**：发行包用 `pip install triotune`（可选依赖用 `pip install "triotune[<name>]"`），源码仓库用 `uv sync --locked`（加 `--extra <name>`）；首次使用运行 `trio login` 或配置环境变量 `PYTRIO_API_KEY`，再用 `trio status`、`trio model list` 核验。
- **版本基线**：Python `>=3.10`（推荐 3.12），PyTRIO `>=0.2.9`；使用资源命名（`pytrio.*`）或 `weights_from` 需 **`pytrio>=0.2.12`**；原生图像 SFT 基于 **`pytrio>=0.2.13`**。
- **可选依赖（`pyproject.toml`）**：`ppo`（PPO/OPD/AgentRL）、`dpo`（DPO）、`vision`（图像 SFT）、`tensorboard`、`wandb`、`openai`、`openai-proxy`、`revisql`。
- **常见模型参考**（不作静态白名单，以 `trio model list` 和当前账号权限为准）：`Qwen/Qwen3.5-4B`（64k，rank 上限 128）、`Qwen/Qwen3.5-4B:peft:256k`（256k，128）、`Qwen/Qwen3.8-27B`（64k，128）、`Qwen/Qwen4-35B-A3B`（64k MoE，rank 上限 **64**）。

## 5. Python Trainer 生命周期与底层不变式

| 入口 | 完整训练 | 单步 / 评估 | 注意事项 |
| --- | --- | --- | --- |
| `SFTTrainer` | `await trainer.train()` | `await step(rows)` / `await evaluate()` | 仅 SFT 支持 `SFTTrainer.from_config(cfg)`（勿与内存数据混用）；未训练退出前调 `await trainer.close()` 释锁 |
| `PPOTrainer` | `await trainer.train()` | 先 `initialize()` 再 `await step(trajs)` | 需先 `load_dataset_bundle(cfg.data, seed=...)` 再传数据；手动流程自管 `save_checkpoint()` + `close()` |
| `DPOTrainer` / `OPDTrainer` | `await train_async()` / `train()` | `step_async`/`evaluate_async`（及同步版） | 同一实例不可并发调用 |
| `AgentTrainingLoop` / `AgentOPDTrainingLoop` | `await loop.train()` | 诊断用 `workflow.collect(..., strict=False)` | 均支持 `train(stop_after_step=K)` |

**直接调用 `triotune.api` 构造图文 Datum / 评分 / 统计时的硬性不变式**：
- `prepare_sft` 返回值保留未右移的完整输入与标签（纯文本为 `input_ids`/`labels`，图文为 `input`/`labels`），已右移对齐的字段为 `model_input` 和 `target_tokens`；`causal_datum` / `completion_datum` 构造右移后的 `Datum`。将这些右移结果提交 PyTRIO `forward_backward` 时务必传 **`auto_shift=False`**。
- `causal_datum` 要求完整输入最后一个展开位置必须是文本 token（图片结尾 prompt 请用 `completion_datum(prompt, completion_tokens)`）；图像位置目标恒为 `-100`，被忽略位置的 `weights`/`advantages` 须为 `0.0`，`weights` 与 `(logprobs, advantages)` 不可混用。
- 采样侧 `completion_logprobs(raw_logprobs, prompt=prepared, completion_length=...)` 会保留 PyTRIO 0.2.13 首位置与图片位置的 `None`，**切勿预先删掉或填零**；训练 forward 的右移 logprob 不可传给采样侧提取函数。
- `compute_train_tokens` 统计含图像展开的总计算量，`compute_target_tokens` 统计有效文本目标数（`advantage == 0.0` 仍是有效 action）；`compute_sample_tokens(resp, prompt=prepared)` 在 SDK `output_tokens == 0` 且有返回序列时自动回退统计生成文本。
