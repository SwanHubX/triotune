---
name: triotune-skill
description: 在 Triotune 项目中，或用户明确使用 Triotune CLI / Python API（基于 PyTRIO 的大模型后训练、推理与评测封装框架）时使用。涵盖 triotune sft（含图像 SFT 与 Qwen4 模板）、triotune rl train（DPO、PPO、GRPO、Dr.GRPO、LitePPO、RLOO、REINFORCE、GSPO、SAPO、CISPO、DAPO、OPD 与多 Teacher 蒸馏）、triotune agent train / agent probe（AgentRL、Agent OPD、GiGPO、OpenAI Agent 集成）、triotune infer、triotune eval（32 项基准）、数据集预检、checkpoint 续训 / weights_from、PyTRIO 资源命名与实验日志（SwanLab/TensorBoard/W&B）配置。仅问通用算法原理、独立日志工具或使用其他训练框架（如 TRL、LLaMA-Factory、verl）时不触发。
metadata:
  version: "0.2.0"
---

# Triotune Skill

Triotune 是构建在 **PyTRIO** 公共 API 之上的客户端后训练、推理与评测框架：客户端负责数据加载与格式转换、损失/优势构造、多轮 Agent 工具执行、轨迹对齐、评测与本地产物记录；远端 **PyTRIO 服务** 负责模型前向/反向、分词、采样、优化器更新与云端权重托管（本地无需 GPU）。

> **核心原则**：优先使用 Triotune 高层 CLI（`sft` / `rl train` / `agent train` / `agent probe` / `infer` / `eval`）和内置 Trainer；仅在需要自定义 reward、workflow 或嵌入应用代码时使用 Triotune Python API；**不要**把 PyTRIO 底层 `Datum`、训练循环或 checkpoint 管理重新手写一遍。

## 标准工作流

1. **确认目标与边界**：明确训练/推理/评测目标、数据位置、基座模型、成本范围与产物需求。用户只给数据时，抽检样本并说明推荐依据，不替用户擅自定业务目标。
2. **检查环境与权限**：核对项目已安装的 `triotune` / `pytrio` 版本及可选依赖（`ppo` / `dpo` / `vision` / `openai` / `tensorboard` / `wandb`），**不擅自升级已锁定依赖**。首次使用可安装 `pip install triotune`（源码仓库 `uv sync --locked`），并用 `trio login`（或 `PYTRIO_API_KEY`）、`trio status`、`trio model list` 检查登录与模型权限。
3. **准备并预检数据**：用户给出 URL、Hub ID 或本地数据时，按 [训练数据准备与落盘](references/dataset-prep.md) 在项目 `data/` 生成 `prepare_<algorithm>_dataset.py` 和标准 JSONL；用户未给数据时默认用 `openai/gsm8k` 的 train/test 生成对应算法数据。随后按 [数据准备与预检](references/data.md) 检查列名、空值、长度与角色结构。
4. **选择入口并预览配置**：按下方路由选用 CLI 或 Python API，优先复用仓库已有配置/示例；Agent 任务训练前先跑 `triotune agent probe`。正式运行前必加 `--print-config` 核对合并配置，并说明模型、LoRA rank、样本量、步数/epochs 与每次更新采样量（如 `batch_size * num_generations`）。**`--print-config` 不会校验数据行、tokenizer、图片或远端权限。**
5. **按范围执行并核对产物**：仅在用户要求实际运行时启动远端任务；成本不明确先跑小规模 smoke 并明示非正式训练；用户已给正式范围时不要擅自缩成 smoke。结束后核对 `run.json`、`result.json`、`artifacts.json` / `metrics.json`，报告状态、step、关键指标、checkpoint URI 与本地目录。

## 任务路由（按需只读 1–3 份）

**默认路由规则**：如果用户没有明确训练算法、任务目标或训练入口，只读取 [架构、地图与 Python API](references/overview.md)、[数据准备与预检](references/data.md) 和 [训练共用流程](references/training.md)，然后询问用户要解决的任务、期望训练信号、基座模型和数据来源；不要预先读取所有算法指南，也不要擅自选择 SFT、GRPO 或 DPO。若用户只给出外部数据地址但没有目标算法，额外读取 [训练数据准备与落盘](references/dataset-prep.md)，先检查字段并等待算法目标确认。

用户明确算法或训练目标后，只读取通用流程和对应算法指南；用户给出 URL、Hub ID 或本地原始数据并要求转换时，再读取 `dataset-prep.md`。例如，GRPO 任务读取 `training.md`、`grpo.md` 和（需要转换数据时）`dataset-prep.md`；DPO 任务读取 `training.md`、`dpo.md` 和（需要转换数据时）`dataset-prep.md`。

| 用户场景 | 读取文档 |
| --- | --- |
| 理解 Triotune 与 PyTRIO 边界、三层选型、仓库文档/示例地图、Python API 底层契约 | [架构、地图与 Python API](references/overview.md) |
| 检查本地/HF/ModelScope 数据源、列映射、注册表、行格式、图文输入与预检脚本 | [数据准备与预检](references/data.md) |
| 用户给出 URL、Hub ID 或本地文件，需要生成 `data/prepare_<algorithm>_dataset.py` 和标准 JSONL | [训练数据准备与落盘](references/dataset-prep.md) |
| 文本/图像 SFT、Qwen4 多轮模板 | [SFT 训练指南](references/sft.md) |
| GRPO、reward factory、rollout 与 Python Trainer | [GRPO 训练指南](references/grpo.md) |
| PPO-family 算法选择与训练；指定变体时读取对应页 | [GRPO 与 PPO-family 共用训练指南](references/grpo.md)、[PPO](references/ppo.md)、[Dr.GRPO](references/drgrpo.md)、[LitePPO](references/liteppo.md)、[RLOO](references/rloo.md)、[REINFORCE](references/reinforce.md)、[REINFORCE baseline](references/reinforce_baseline.md)、[GSPO](references/gspo.md)、[SAPO](references/sapo.md)、[CISPO](references/cispo.md)、[DAPO](references/dapo.md) |
| chosen/rejected 偏好训练 | [DPO 训练指南](references/dpo.md) |
| Prompt 在线蒸馏与 Teacher 配置 | [OPD 训练指南](references/opd.md) |
| 通用训练工作流、输出目录约定和算法索引 | [训练共用流程](references/training.md) |
| 多轮工具 AgentRL、`agent probe`、Agent OPD、GiGPO、OpenAI 集成 | [AgentRL 与 GiGPO](references/agentrl.md) |
| CLI 覆盖规则、`infer` / `eval`（32 基准）、Checkpoint 续训、资源命名、日志与排错 | [CLI、评测、Checkpoint 与运维](references/eval-and-ops.md) |

## 高频红线约束

- **CLI 覆盖与路径基准**：`rl train` / `agent train` / `agent probe` / `infer` / `eval` 按 `YAML < --set SECTION.KEY=VALUE < CLI flags` 合并；**`triotune sft` 不支持 `--set`**。查算法专属参数要把 `--algorithm NAME` 写在 `--help` 前。YAML 内相对路径相对**配置文件所在目录**，CLI 参数相对**当前工作目录**。
- **训练预算与硬约束**：`--epochs` 优先于 `--max-steps`；单 prompt 的 `num_generations <= 32`；PPO 系列与 AgentRL 强制 `temperature=1.0`、`top_p=1.0`；PPO/OPD/AgentRL 需 `triotune[ppo]`，DPO 需 `triotune[dpo]`，图像 SFT 需 `triotune[vision]`。
- **Train 与 Sampler 权重绝不混用**：Train checkpoint（`trio://.../weights/...`）和本地 JSON manifest 传给 `--resume-from` 续训（Agent/异步/多轮续训用 manifest）；Sampler weights（`trio://.../sampler_weights/...`）传给 `infer`/`eval`/`agent probe --live` 的 `--checkpoint`（必配同款 `--base-model`）或 `--weights-from`（新优化器启新训练，需 `pytrio>=0.2.12`）。v0.1.7+ 默认开启最终 Sampler 导出。
- **图像 SFT 与 Qwen4 边界（v0.1.8+）**：SFT 自动检测图文输入，但**图像模式不支持 `checkpoint.state_dir` 和 `checkpoint.resume_from`**（仍支持远端保存、sampler 导出和 `weights_from`），且图文超 `max_length` 报错不截断；Qwen4 多轮 assistant-only SFT 需显式设 `model.trust_remote_code: true` + `data.template_name: qwen4_moe` + `data.assistant_only_loss: true`。
- **安全与代码审查**：密钥只读环境（`PYTRIO_API_KEY`）或 `trio login` profile，绝不写入文件或输出；`infer`/`eval` 的 `--omit-field` 仅过滤落盘/stdout 输出记录，**不会阻止已写入 prompt 的敏感内容随采样请求发往服务端**（敏感字段请勿放入 prompt）；运行用户提供的 `--reward` / `--workflow` / `--evaluator` / `--dataset-plugin` 前先检查导入路径与副作用。细节始终以当前环境的 `triotune <cmd> --help`、仓库文档与源码为准。

## 常用命令速查

```bash
trio status && trio model list                                                        # 鉴权与模型核验
# SFT 预览（任意目录无需 YAML；源码仓库内可直接用 --config examples/sft/baseline.yaml --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl）
triotune sft --base-model Qwen/Qwen3.5-4B --train-dataset ./train.jsonl --max-steps 2 --print-config
# DPO / Prompt OPD 预览（任意目录无需 YAML；仓库内示例见 examples/{dpo,opd}/baseline.yaml）
triotune rl train --algorithm dpo --base-model Qwen/Qwen3.5-4B --train-dataset ./prefs.jsonl --max-steps 2 --print-config
triotune rl train --algorithm opd --base-model Qwen/Qwen3.5-4B --teacher-model Qwen/Qwen3.8-27B --train-dataset ./prompts.jsonl --max-steps 2 --print-config
# GRPO 预览（通用流程见 references/training.md；算法指南见 references/grpo.md）
PYTHONPATH=. triotune rl train --algorithm grpo --config <path/to/grpo.yaml> --print-config
PYTHONPATH=. triotune agent probe --live true --base-model M --dataset <tasks.jsonl> --dataset-split test --limit 2 --workflow pkg:fn
triotune infer --base-model M --checkpoint "trio://..." --prompt "Hello"              # 推理（Sampler URI）
triotune eval  --base-model M --checkpoint "trio://..." --benchmark gsm8k mmlu --max-examples 20 --output-dir output/eval/r1
```
