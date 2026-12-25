# 运行产物与指标

[English](../../source_en/guides/logging-and-metrics.md) · [文档目录](../index.md)

从运行目录可以确认配置是否生效、训练停在哪一步，以及本次运行生成了哪个 checkpoint。

## 训练运行

默认产物目录为当前目录下的 output/<algorithm>/<run-id>/；也可通过 TRIOTUNE_OUTPUT_DIR 设置默认根路径。配置 output.output_dir 或使用 --output-dir 时，每次训练会在指定目录下创建独立版本，历史运行会保留。[CLI 参考](../interfaces/cli.md)

```yaml
output:
  output_dir: ./output/qwen4-ppo-demo
  add_version: true  # 默认为 true
checkpoint:
  state_dir: ./output/qwen4-ppo-demo/state  # 可选，启用本地状态保存
```

配置 output_dir 后，运行产物写入各自的版本目录。state_dir 位于 output_dir 下时会随运行版本隔离；位于外部或单独配置时，会在状态目录下创建独立版本。续训未指定 state_dir 时，manifest 写入本次运行的 state/。版本化本身不会启用本地状态保存。

设置 output.add_version: false 可使用精确目录；目录必须为空。run.json 记录启动方式、恢复来源和训练进度，可通过各版本目录查看历史运行。

SFT、DPO、OPD、PPO 系列和 AgentRL 的训练入口会在准备首次更新时输出英文状态提示，直接调用训练器的单步更新也会提示。若等待较长，提示会约每 30 秒重复一次，直到首次更新完成。状态信息写入 stderr。独立评测和推理不会输出训练更新提示。

每个训练 step 完成后，terminal 还会打印 `step_tokens`（本次更新处理的模型输入 token 数）和 `train_tokens_total`（累计 token 数）。PPO 系列的单步数量包含 actor 与 critic 的训练计算；Agent PPO 系列和 Agent OPD 使用相同的逐步指标格式。CLI 进度和 Python 直接调用训练器 `step()` 都会将这些值写入 stderr。

YAML 中的 output.output_dir 相对于配置文件所在目录，CLI 中的 --output-dir 相对于当前工作目录。SFT 旧版本将 YAML 中的输出路径相对于当前工作目录解析，升级时请检查原配置。--print-config 会显示解析后的绝对路径。

运行目录会在创建远端训练客户端前检查并预占。精确目录已有文件时，请选择空目录或启用 output.add_version。恢复训练时还需通过 --resume-from 指定 checkpoint。若进程被强制终止，目录可能留下 .triotune-run.lock；确认没有进程使用后再清理。Python API 创建训练器后若不训练，请调用 close() 释放占用。

| 文件 | 查看什么 |
| --- | --- |
| run.json | 运行状态、模型、依赖版本和进度。暂停或失败后先看此文件。 |
| config.json | 训练器保存的生效配置。对比不同运行时可以确认哪些覆盖已生效。 |
| result.json | 运行结束时的训练器状态。可用的指标和 checkpoint 字段记录在 state 下。显式指定的结果路径可以在运行目录外。 |
| artifacts.json | 已记录的本地文件和实际返回的 PyTRIO checkpoint URI。复用失败运行的 checkpoint 前，核对保存步数和 final 标记。 |
| logs/train.log | 启用训练日志后记录生命周期事件和每步摘要。 |
| logs/metrics-*.jsonl | 指标历史。 |
| episodes.jsonl | 启用文件日志时记录 Agent episode。workflow 可以另行指定轨迹路径。 |

文件是否存在取决于运行阶段和输出配置。若设置了 reporting.log_dir，到该目录查看训练日志和指标历史。训练的 run.json 可以记录 success、paused 或 failed。遇到失败时，先查看最后记录的步数，再从产物索引中找已经成功保存的 checkpoint。

## 解读训练指标

| 训练流程 | 如何读验证指标 |
| --- | --- |
| SFT | eval/loss 和 eval/perplexity 衡量模型对监督 token 的预测。 |
| DPO | eval/reward_accuracy 衡量 chosen 回答获得更高隐式奖励的比例。eval/reward_margin 衡量两种回答的平均奖励差。 |
| PPO 与 GRPO | eval/reward_mean 是采样回答在当前配方下的平均奖励，具体含义由奖励函数决定。 |
| Prompt OPD | eval/reverse_kl_sampled 估计采样回答上的学生与教师分布差异。任务正确率可通过独立评测获取。 |

配置后可在 SwanLab、TensorBoard 或 W&B 查看训练指标。对比不同运行时，使用相同的验证 split 和设置。服务 token 用量以 PyTRIO 服务端记录为准。[独立评测](./training-and-evaluation.md)

### 用 SwanLab 查看和对比指标

将配置文件中的 reporting.report_to 设为 swanlab，并用 reporting.project 和 reporting.run_name 在 SwanLab 中定位实验。训练前运行 uv run swanlab login，使用 SwanLab 账号登录。

~~~yaml
reporting:
  report_to: swanlab
  project: triotune-demo
  run_name: sft-baseline
~~~

训练后，在支持 Agent Skills 的环境中安装 [SwanLab Skill](https://github.com/SwanHubX/SwanLab-Skill)，然后把 SwanLab 实验链接和要看的指标交给助手。

~~~bash
npx skills add SwanHubX/SwanLab-Skill -g
~~~

例如，可以这样提问。

> 对比 triotune-demo 项目中 sft-baseline 和 sft-tuned 两次运行的 eval/loss 曲线，给出各自的最低验证损失和对应步数。

Skill 会通过已登录的 SwanLab CLI 查询实验配置和指标历史，帮助你对比曲线、定位哪个训练步出现差异。请使用实际记录的指标名，并用相同的验证数据比较两次运行。

## 评测运行

使用 --output-dir 时，predictions.jsonl 存放逐条结果，config.json 记录生效配置，run.json 记录状态和计数。评测完成聚合时还会写入 metrics.json。推理默认将 JSONL 写到 stdout。使用 --output FILE 时，预测写入 FILE，同目录另有 FILE.config.json 和 FILE.run.json。

解读部分预测前先看 run.json。如果部分 Agent episode 出现系统故障，本次运行可能显示 completed_with_errors。整体失败或中断时，已经写入的预测可能保留，汇总指标可能缺失。重试时指定新的输出路径。

## Checkpoint

推理和评测使用 sampler_checkpoint_path 中的 sampler URI，同时提供原基础模型 ID。要精确恢复本地运行状态，将完整 manifest 传给 checkpoint.resume_from；如果只有 PyTRIO Train URI，也可用它恢复远端模型/优化器状态。要从 sampler 权重初始化新训练，将 URI 设置到 checkpoint.weights_from。[保存与断点续训](./checkpoint-resume.md)

## 落盘输入

预测和 Agent episode 记录可能包含原始输入行和工具参数。若数据中包含凭据或敏感信息，可在支持的命令中使用可重复的 omit-field 参数。已有评测输出目录不会被覆盖。
