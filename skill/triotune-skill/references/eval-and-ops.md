# CLI 规则、推理评测、Checkpoint 续训与运维排错

## 1. CLI 覆盖优先级与服务边界

- **六大子命令**：`sft`、`rl train`、`agent train`、`agent probe`、`infer`、`eval`（全局 `--version`、`--debug`）。查算法专属选项时把 `--algorithm NAME` 放在 `--help` 之前。
- **合并优先级**：`rl train` / `agent train` / `agent probe` / `infer` / `eval` 按 **`--config` YAML < 顺序 `--set SECTION.KEY=VALUE`（YAML 语法）< 显式 CLI 参数** 合并；**`triotune sft` 不支持 `--set`**。
- **路径基准**：YAML 中的本地数据/输出/checkpoint 路径相对**配置文件所在目录**；CLI 传入的相对路径相对**当前工作目录**。
- **硬性服务边界**：单 prompt `num_generations <= 32`；`--epochs` 优先于 `--max-steps`；Trainer 按模型限制自动拆批，但单条样本超上限会报错；创建客户端后自动通过 `get_server_capabilities()` 预检已知限制，但不截断自定义模型 ID。

## 2. 推理（`triotune infer`）与评测（`triotune eval`）

两者仅创建只读 sampling client。加载微调权重时，`--checkpoint` **只能是 `trio://` Sampler URI 且必须同时提供原 `--base-model`**；不覆盖已有输出文件或目录；`--omit-field` 仅从落盘/stdout 输出记录中移除指定字段或嵌套 key，**采样发生在写出之前，已进入 prompt 的敏感内容仍会随采样请求发往服务端**。

### 推理
```bash
# 单条文本（JSONL 写 stdout，结果在 generations[0].text；--prompt 与 --dataset 互斥）
triotune infer --base-model Qwen/Qwen3.5-4B --checkpoint "trio://..." --prompt "7 + 5 = ?" --max-tokens 64

# 批量文本或无评分 Agent（--output 与 --output-dir 互斥；--dataset-split 必填）
triotune infer --base-model Qwen/Qwen3.5-4B --dataset data.jsonl --dataset-split test --output-dir output/infer/r1
PYTHONPATH=. triotune infer --task-type agent --base-model Qwen/Qwen3.5-4B \
  --dataset tasks.jsonl --dataset-split test --workflow pkg:fn --episodes-per-task 2 --output-dir output/infer/agent
```

### 评测（31 项文本基准 + 独立 `webshop` Agent 基准 + 自定义评测）
- **核心文本基准**（无额外依赖）：`gsm8k`, `mmlu`, `cmath`, `mgsm`, `math_qa`, `ceval`, `cmmlu`, `arc`, `boolq`, `gsm_symbolic`, `mmlu_pro`, `truthful_qa`, `gsm8k_indic`, `svamp`, `asdiv`, `tabmwp`, `sciq`, `hellaswag`, `winogrande`, `piqa`, `commonsense_qa`, `race`, `logi_qa`, `bbh`, `trivia_qa`。
- **需额外依赖/环境的扩展文本基准**：`math_500`/`competition_math`（`math-verify[antlr4_13_2]==0.9.0`）、`drop`（`lm-eval==0.4.13` + `scipy`）、`ifeval`（`lm-eval[ifeval]==0.4.13` + NLTK `punkt_tab`）、`humaneval`/`mbpp`（Linux 非特权命名空间 + `Bubblewrap` + `/usr/bin/python3`）。
- **常用评测命令与 Python 入口**：

```bash
# 组合基准 + 逐项参数（多基准勿传全局 --dataset/--dataset-split；few_shot 仅 mmlu/ceval/mgsm）
triotune eval --base-model Qwen/Qwen3.5-4B --checkpoint "trio://..." \
  --benchmark mgsm cmmlu --max-examples 20 --seed 42 \
  --benchmark-args '{mgsm: {subsets: [zh, en], few_shot: 3}, cmmlu: {max_examples: 10}}' \
  --continue-on-error true --output-dir output/eval/suite-v1

# 自定义 JSONL（exact_match 答案须为字符串；也可 --evaluator pkg.mod:callable）
triotune eval --base-model Qwen/Qwen3.5-4B --dataset ./eval.jsonl --dataset-split test \
  --evaluator exact_match --reference-key answer --output-dir output/eval/custom

# Agent 评测（pass_ks 每项 <= episodes_per_task；webshop 需 --benchmark webshop 与 prepared eval 任务）
PYTHONPATH=. triotune eval --task-type agent --base-model Qwen/Qwen3.5-4B \
  --dataset tasks.jsonl --dataset-split test --workflow pkg:fn \
  --episodes-per-task 4 --set 'agent.evaluation.pass_ks=[1,2,4]' --output-dir output/eval/agent
```

Python 入口：`from triotune.utils.evaluation import EvalRequest, evaluate, evaluate_async`，通过 `evaluate(EvalRequest.from_dict(settings))`（或 `await evaluate_async(EvalRequest.from_dict(settings))`）传入与 eval YAML 同结构构造的 `EvalRequest` 对象。输出目录含 `metrics.json`、`predictions.jsonl`、`run.json`、`config.json`（解读指标前先确认 `run.json` 无 `completed_with_errors`/`failed`）。

## 3. Checkpoint、断点续训与 PyTRIO 0.2.12+ 资源命名

| 类型 | 路径 / URI | 用途与边界 |
| --- | --- | --- |
| **Train checkpoint** | `trio://<run>/weights/...` | 模型 + 优化器状态；传 `--resume-from` 恢复（按步数估算数据游标，PPO 仅恢复 actor） |
| **本地状态 Manifest** | 首段运行产物中的实际 JSON 路径 | 完整续训（Train URI + 精确游标 + RNG + 调度/循环状态）；多轮/异步 PPO/Agent 续训必需 |
| **Sampler weights** | `trio://<run>/sampler_weights/...` | 仅推理权重；传 `infer`/`eval` 的 `--checkpoint`，或传 `--weights-from` 以新优化器启新训练（`pytrio>=0.2.12`） |

- `resume_from` 与 `weights_from` 互斥；v0.1.7+ 默认开启最终 Sampler 导出（`checkpoint.sampler.enabled: true`, `save_every: 0`）。
- 暂停续训：首次加 `--stop-after-step K --state-dir DIR`。由于默认 `output.add_version: true`，manifest 会写入版本子目录；续训时建议直接使用首段运行 `result.json` 中的绝对路径 `state.checkpoint_manifest_path`，若从 `artifacts.json` 读取 `resume_manifest.path`（当 `external: false` 时为**相对该次运行目录**的路径），需先与该次运行目录拼接成完整路径再传给 `--resume-from`（仅显式 `output.add_version: false` 时才直接位于 `DIR/<algo>-step-XXXXXXXX.json`），并保持相同总 `max_steps`、数据顺序、`batch_size`、seed 与调度；**图像 SFT 不支持 `state_dir`/`resume_from`**。
- **独立资源命名（`pytrio>=0.2.12`）**：在 YAML `pytrio:` 下或 CLI 用 `--service-session-*`、`--training-run-*`、`--train-checkpoint-*`、`--sampler-weights-*` 分别设 `display_name`（截断 200 字符）和 `description`（截断 512 字符）。两类权重 `display_name` 支持 `{algorithm}`、`{component}`、`{step:08d}`、`{phase}`（`step`/`final`）；仅填名称不会自动开启 sampler 导出。

## 4. 本地产物、实验记录与故障排查

默认输出 `./output/<algorithm>/<run-id>/`（或 `TRIOTUNE_OUTPUT_DIR` / `--output-dir`，`output.add_version: true` 自动建版本目录）。核心文件：`run.json`（失败排错第一站）、`config.json`、`result.json`（`state.global_step`、`state.metrics`、`checkpoint_path`、`sampler_checkpoint_path`、`checkpoint_manifest_path`）、`artifacts.json`、`logs/train.log`、`logs/metrics-*.jsonl`、`episodes.jsonl`。每步 `usage/train_tokens` 与 `usage/train_tokens_total` 同步打印到 stderr。

实验后端 `reporting.report_to`：`swanlab`（需 `swanlab login`，对比曲线可配合 `SwanLab-Skill`）、`tensorboard`（需 `triotune[tensorboard]`）、`wandb`（需 `triotune[wandb]`，`workspace` 映射到 W&B `entity`）或 `null`/`none`（SFT 开启 `record_histograms: true` 时支持向 TensorBoard 或 W&B 记录直方图）。

| 故障现象 | 快速定位 |
| --- | --- |
| 参数被拒绝或覆盖异常 | 加 `--print-config` 检查；核对 `--algorithm` 顺序；`sft` 不支持 `--set` |
| 找不到本地数据 / 输出位置偏了 | YAML 路径相对配置文件目录，CLI 相对 CWD；易误判 Hub ID 加 `./` |
| 数据 0 行或列缺失 | 跑 `references/data.md` 的 `load_dataset_bundle`；检查 `columns` 与 `prompt_key`（默认 `messages`） |
| 鉴权 / 模型 / 配额 / rank 被拒 | 跑 `trio status` 与 `trio model list`；查看错误 `details` 中的 `triotune_training_request`（如 Qwen4 上限 64，`pytrio<0.2.12` 不支持 128）；**停止盲目重试** |
| 目录冲突或 `.triotune-run.lock` 残留 | 换新输出目录或启用 `add_version: true`；确认无存活进程后再删锁文件 |
| 续训失败或缺少 sampler URI | 核对 `resume_from`（优先用 `result.json` 的 `state.checkpoint_manifest_path`，或把 `artifacts.json` 的 `resume_manifest.path` 相对运行目录拼全）vs `weights_from`、算法/workflow/async 一致性、图像 SFT 限制与 `checkpoint.sampler.enabled` |
