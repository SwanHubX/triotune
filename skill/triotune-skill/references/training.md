# 训练算法与核心配方（SFT / 图像 SFT / PPO 系列 / DPO / OPD）

本页覆盖所有单轮/非 Agent 训练入口的核心配方、默认语义与易错红线（仓库完整示例见 `examples/{sft,vision,ppo,grpo,dpo,opd}/`）。

---

## 一、SFT 与原生图像 SFT（`triotune sft` / `SFTTrainer`）

- **监督 Mask 规则**：
  - `prompt`/`completion` 成对数据：`completion_only_loss` 默认 `null`（自动屏蔽 prompt），显式 `false` 训全序列。
  - `messages` 对话数据：默认训全序列；仅训 assistant 设 `assistant_only_loss: true`（需模板支持）。
  - `max_length`（默认 1024）：文本右截断后至少保留 1 个监督 token；`eval/loss` 与 `eval/perplexity` 仅做 forward，不是生成正确率。
- **最小文本 SFT YAML**（注意 `triotune sft` 不支持 `--set`，用显式 CLI flags 覆盖）：

```yaml
model: {name: Qwen/Qwen3.5-4B, lora_rank: 8}
data:
  train_dataset: [./train.jsonl]
  valid_dataset: [./valid.jsonl]
  max_length: 1024
  completion_only_loss: true
  chat_template_kwargs: {enable_thinking: false}
training: {batch_size: 2, max_steps: 10, seed: 42}     # epochs 优先于 max_steps
optimizer: {learning_rate: 1.0e-4, scheduler: {type: cosine, warmup_steps: 2}}
evaluation: {before_train: false, after_train: true}
checkpoint: {save_every: 0, sampler: {enabled: true, save_every: 0}}
reporting: {report_to: null}
```

- **Qwen4 原生多轮 assistant-only SFT**（Triotune 不按模型名自动选模板，三项须同时显式配置）：

```yaml
model: {name: Qwen/Qwen4-35B-A3B, lora_rank: 32, trust_remote_code: true}
data: {template_name: qwen4_moe, assistant_only_loss: true, chat_template_kwargs: {enable_thinking: false}}
```

- **原生图像 SFT（v0.1.8+，需 `triotune[vision]` 与 `pytrio>=0.2.13`）**：
  - SFT 自动检测图文块（`data.media.enabled: null` 默认自动；`false` 显式禁用；`allow_remote: false` 默认禁用远程 URL；内存数据需 `base_dir` 或绝对路径）。
  - 首次遇图按精确模型 ID 路由 SDK 适配器（`Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k`、`Qwen/Qwen3.8-27B`、`Qwen/Qwen4-35B-A3B` 均用原生 patch 计数；部署 ID 与本地 processor 不同时设 `data.media.processor_model_id` 或 Python `SFTTrainer(..., processor=...)`）。
  - **关键红线**：图像模式**不支持 `checkpoint.state_dir` 和 `checkpoint.resume_from`**（初始化报错，但仍支持远端保存、sampler 导出和 `weights_from` 起新任务）；图文超 `max_length` 报错不截断。
  - **预处理混合 batch（Python 内存行）**：`{"model_input": example.input, "labels": example.labels}` 或 `{"model_input": example.input.model_input, "target_tokens": example.target_tokens}` **必须传含末尾文本 token 的完整 `example.input`**，切勿传已右移的 `example.model_input`。

---

## 二、PPO 系列（11 种算法，`triotune rl train` / `PPOTrainer`）

> 需安装 `triotune[ppo]`。省略 `--algorithm` 时默认 `grpo`。

| Preset | 优势参照 / `reward_norm` | Ratio 粒度 | 核心区别 |
| --- | --- | --- | --- |
| `ppo` | 独立内置 Critic（`critic.enabled: true`），`reward_norm: null` | `token` | 双 token_ids logprob 差读 value（若 `"1"`/`"0"` 非单 token 需显式设 `critic.token_ids`） |
| `grpo` | 组均值 + 组样本标准差（`group`/`group`） | `token` | 无 critic，同题多采样相对优势 |
| `drgrpo` | 仅组均值，无标准差缩放（`group`/`null`） | `token` | 避免低方差组被放大 |
| `liteppo` | 组内中心化 + 批标准差缩放（`group`/`batch`） | `token` | 组定方向、批统尺度 |
| `rloo` | 留一组均值，无标准差缩放（`mean_leave1out: true`） | `token` | 第 $i$ 条 baseline 排除自身 |
| `reinforce` | 无 baseline（`reward_norm: null`） | `token` | 零 value GAE 传播结果奖励 |
| `reinforce_baseline` | 仅组均值中心化（`group`/`null`） | `token` | 无标准差缩放 |
| `gspo` | 同 GRPO | **`sequence`** | 序列几何平均 ratio 裁剪；需回答等权时另设 `loss_aggregation: seq_mean` |
| `sapo` | 同 GRPO | `token` | `loss_type: sapo` 平滑门控（须 `use_decoupled_loss: false`） |
| `cispo` | 同 GRPO | `token` | `loss_type: cispo` 截断 ratio 停梯度（`eps_clip: 1.0`, `eps_clip_higher: 4.0`） |
| `dapo` | 同 GRPO | `token` | `dynamic_sampling: true` + `eps_clip: 0.2`/`eps_clip_higher: 0.28` + `overlong_tokens: 128` |

- **最小 GRPO YAML + Reward Factory**：

```yaml
algorithm: grpo
model: {name: Qwen/Qwen3.5-4B, lora_rank: 8}
data: {train_dataset: [./prompts.jsonl]}
training: {batch_size: 1, max_steps: 10, seed: 42}
optimizer: {learning_rate: 1.0e-5}
rollout: {num_generations: 4, max_tokens: 256, temperature: 1.0, top_p: 1.0, prompt_key: messages, chat_template_kwargs: {enable_thinking: false}}
reward: {factory: my_reward:make_reward, settings: {}}   # 工厂返回 fn(*, row, completion, completion_ids) -> float
```

- **高频红线与易错点**：
  - **采样分布硬约束**：训练强制 `temperature: 1.0` 与 `top_p: 1.0`。
  - **预算估算**：每轮 rollout 更新采样 `batch_size * num_generations` 条；实际 actor optimizer step 为 `update_epochs * min(ppo_n_minibatches, 有效组数)`。
  - **两种配置构造勿混用**：`PPOConfig.for_algorithm(...)` / `PPOConfig.from_modules(settings)` 解析 `algorithm:`；`PPOConfig(**settings)` 不解析 `algorithm:`。切换预设时清除残留的 `critic.enabled: true` 或 `actor.reward_norm: null`。
  - **KL 互斥**：`actor.kl_ctl`（KL-as-reward）与 `actor.reference_kl_coef`（低方差 K3 目标，需 `loss_backend: custom`）最多启其一。
  - **Behavior rejection**：设 `rejection_lower`/`rejection_upper` 须同时 `use_decoupled_loss: true`（无 `icepop`/`kpop` 预设）。
  - **异步预取**：在 `rollout` 中设 `async_rollouts: true`、`rollout_prefetch_capacity: 1`、`max_policy_staleness: 1`（普通损失保持 `recompute_logprob: false`；支持本地 manifest 断点续训）。
  - **退化组与全 mask**：二值奖励全对/全错无相对信号时可加大 `num_generations` 或启用 DAPO `dynamic_sampling`（要求 `num_generations >= 2`）；整批全 mask 会拒绝更新。Sampler 权重仅含 actor。

---

## 三、DPO 偏好优化（`--algorithm dpo` / `DPOTrainer`）

> 需安装 `triotune[dpo]`；查专属参数用 `triotune rl train --algorithm dpo --help`。

```yaml
algorithm: dpo
model: {name: Qwen/Qwen3.5-4B, lora_rank: 16}
reference: {name: Qwen/Qwen3.5-4B}          # 省略复用基座；词表须一致
data: {train_dataset: [./prefs.jsonl], prompt_key: messages, max_length: 2048, add_eos_token: true}
training: {batch_size: 2, max_steps: 20, seed: 42}
objective: {beta: 0.1}
```

- 超出 `data.max_length` 的偏好对会被**拒绝而非截断**（提前按真实 tokenizer 过滤或设 `null`）。
- `eval/reward_accuracy` 表示策略相对 reference 更偏好 `chosen` 的比例，**不是通用任务准确率**；单样本 smoke 仅验链路。

---

## 四、Prompt OPD 在线蒸馏（`--algorithm opd` / `OPDTrainer`）

> 需安装 `triotune[ppo]`；查专属参数用 `triotune rl train --algorithm opd --help`。师生词表必须完全一致。

```yaml
algorithm: opd
model: {name: Qwen/Qwen3.5-4B, lora_rank: 16}
teacher: {name: Qwen/Qwen3.8-27B, model_path: null}
data: {train_dataset: [./prompts.jsonl]}
training: {batch_size: 2, max_steps: 20, seed: 42}       # OPD 默认 batch_size=4
optimizer: {learning_rate: 4.0e-5}
rollout: {num_generations: 2, max_completion_length: 512, max_length: 2048, prompt_key: messages}
execution: {max_concurrent_sampling: 16, max_concurrent_scoring: 32}
objective: {kl_coef: 1.0, discount_factor: 0.0, importance_ratio_cap: 5.0}
```

- **多 Teacher 与组路由**：用 `teachers: [{teacher_id, model, model_path}, ...]` + `teacher_groups: [{name, teachers: {id: weight}}]` 替代单 `teacher`；Prompt OPD 通过 `teacher_group_key`（默认 `teacher_group`）逐行路由（Python 传 `OPDTeacherSpec` / `OPDTeacherGroup`）。
- 采样固定 `temperature=1, top_p=1, top_k=-1`；`eval/reverse_kl_sampled` 衡量分布差，不代表下游答题准确率；导出 sampler 仅含 student。
