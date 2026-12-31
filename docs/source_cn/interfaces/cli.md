# Triotune CLI 使用指南

[English](../../source_en/interfaces/cli.md)
[文档目录](../index.md)

本页介绍 CLI 命令参数。第一次使用时，可以先[创建样本数据并训练](../guides/datasets.md#用自己的数据训练)，再[预览配置覆盖](./configuration.md#保存并预览配方)或[运行文本评测](../guides/training-and-evaluation.md#文本评测)。

在命令后加上 `--help`，即可查看当前安装版本提供的选项。

- triotune：查看可用的子命令和全局选项。
- triotune sft：对模型进行监督微调。
- triotune rl train：训练文本模型，可用 --algorithm 选择 14 种算法，包括 11 种 PPO-family 算法（ppo、grpo、drgrpo、liteppo、rloo、reinforce、reinforce_baseline、gspo、sapo、cispo、dapo）、DPO（dpo）、Prompt OPD（opd）和 OPSD（opsd）。
- triotune agent train：使用 Agent workflow 训练模型，可用 --algorithm 选择 12 种算法，包括上面列出的 11 种 PPO-family 算法和同步 Agent OPD（opd）。
- triotune agent probe：检查 tokenizer 和聊天模板，也可试运行 Agent workflow。
- triotune eval：评测文本生成结果或由 workflow 评分的 Agent episode。
- triotune infer：生成文本或运行无评分的 Agent episode。
- triotune weights：下载、合并、转换和发布模型权重。

## 目录

- [命令概览](#命令概览)
- [配置文件与覆盖](#配置文件与覆盖)
- [SFT](#sft-监督微调)
- [PPO-family、DPO、OPD 和 OPSD](#rl-trainppo-familydpoopd-和-opsd)
- [AgentRL 训练](#agentrl-训练)
- [Tokenizer 与 workflow 检查](#agent-probe检查-tokenizer-与-workflow)
- [推理](#文本推理与无评分-agent-运行)
- [评测](#eval文本与-agent-评估)
- [模型权重](#模型权重)
- [数据与产物注意事项](#数据checkpoint-与输出注意事项)
- [相关文档](#相关文档)

先用 uv run triotune ... 可在仓库锁定的虚拟环境中运行；如果已安装发行包，也可以直接用 triotune ...。

## 命令概览

| 命令 | 用途 |
| --- | --- |
| triotune sft | 监督微调，支持 YAML/JSON 配置和显式参数覆盖。 |
| triotune rl train | 训练 PPO-family、DPO、prompt OPD 或 OPSD。 |
| triotune agent train | 用 Agent workflow 训练 PPO-family 或同步 Agent OPD。 |
| triotune agent probe | 检查 tokenizer/template，或显式运行最多 10 个任务的 live probe。 |
| triotune infer | 生成文本，或运行不评分的 Agent episode。 |
| triotune eval | 评估文本生成或由 workflow 评分的 Agent episode。 |
| triotune weights | 下载 PyTRIO checkpoint、合并完整模型、导出 PEFT adapter 或发布到 Hugging Face／魔搭。 [子命令与参数](#模型权重) |

root 参数 --version 显示版本，--debug 在命令失败时显示 traceback。各命令 --help 展示可用选项。训练命令根据算法注册不同参数；查看算法专属帮助时，要在 --help 前选好算法，例如 triotune rl train --algorithm dpo --help。Agent 训练不支持 DPO。

## 配置文件与覆盖

rl train、agent train、eval、infer 和 agent probe 支持 --config、可重复的 --set SECTION.KEY=VALUE 和显式 CLI 参数。优先级从低到高为：配置文件、按顺序应用的 --set、显式 CLI 参数。--set 的值按 YAML 语法解析，布尔值写 true/false，列表和 mapping 写成 YAML：

```bash
triotune rl train --config train.yaml \
  --set training.max_steps=100 \
  --set rollout.async_rollouts=true \
  --learning-rate 0.00002
```

被省略的 CLI 参数不会覆盖配置文件。--print-config 只打印合并后的有效配置，并在初始化训练 client、采样 client、数据下载或 Agent 环境前返回，适合先检查参数路由。

训练和独立策略命令都支持相对配置路径。配置文件中的本地数据、输出和相关路径按配置文件所在目录解析；Hub ID 不应写成指向本地文件的相对路径。--set 适合修改单个嵌套字段，不适合表达重复的数据源；数据源列表请在 YAML 中设置，或使用可重复的 dataset flags。

SFT 沿用自己的配置接口，不接受通用 --set。SFT YAML/JSON 中省略的 CLI flags 保留配置值，传入的 flags 覆盖对应配置。

## SFT 监督微调

### 常用方式

```bash
# 完全使用配置文件
triotune sft --config examples/sft/gsm8k_sft_args.yaml

# 显式参数覆盖配置
triotune sft --config train.yaml --learning-rate 5e-5 --max-steps 200

# 直接指定项目、工作空间和标签
triotune sft --base-model Qwen/Qwen3.5-4B --train-dataset ./train.jsonl \
  --report-to swanlab --project cli-smoke --workspace my-team --tag smoke --tag baseline

# 完整训练数据 3 轮，epochs 优先于 max-steps
triotune sft --config train.yaml --epochs 3
triotune rl train --config train.yaml --epochs 3
triotune agent train --config train.yaml --epochs 3

# 直接指定模型和一个或多个数据源
triotune sft --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/train.jsonl \
  --train-dataset openai/gsm8k:main#500 \
  --lora-rank 8

# 预览解析结果；输出最终结果 JSON
triotune sft --config train.yaml --print-config
triotune sft --config train.yaml --output-format json --result-path output/result.json
```

### 参数

| 参数 | 说明 |
| --- | --- |
| --config | YAML 或 JSON 配置文件。 |
| --base-model、--lora-rank | PyTRIO 基础模型 ID 和 LoRA rank。 |
| --trust-remote-code | true/false，控制 tokenizer 自定义代码执行；适用于所有训练算法，以及 infer、eval 和 agent probe。省略时沿用 SDK 行为。 |
| --train-dataset、--valid-dataset、--test-dataset | 训练、验证、测试来源；可重复以加载多个来源。训练来源必需。数据语法和 registry 见[数据集来源](../guides/datasets.md)。 |
| --train-dataset-split、--valid-dataset-split | 覆盖相应角色所有 CLI 数据源的 split；不会自动创建验证集。 |
| --train-shuffle、--valid-shuffle | 接受 true 或 false。 |
| --dataset-info、--dataset-plugin | 可重复的 registry 和 dataset plugin 路径。 |
| --default-hub | 无 provider 前缀的 Hub 来源默认值：huggingface 或 modelscope。ms:: 前缀可显式选择 ModelScope。 |
| --split-dataset-ratio | 未提供验证数据时，从训练数据中拆出验证集的比例。 |
| --dataset-seed、--dataset-strict、--dataset-columns | 数据随机种子、严格格式校验和列映射。列映射是 JSON 对象，方向为 source column 到 target column。 |
| --batch-size、--epochs、--max-steps、--seed、--learning-rate | batch 大小、完整数据轮数、optimizer 更新上限、随机种子和学习率。`--epochs` 优先于 `--max-steps`；未设置 epochs 时，可重放且有长度的数据集会循环到 max steps。 |
| --adam-beta1、--adam-beta2、--adam-eps、--weight-decay、--grad-clip-norm | AdamW 和梯度裁剪参数。 |
| --lr-scheduler、--warmup-steps | 学习率调度类型（constant、linear、cosine）及 warmup 更新数。 |
| --max-length、--completion-only-loss、--assistant-only-loss、--add-eos-token | 序列截断、监督 mask 和 EOS 行为。截断后至少要留下一个监督 token。 |
| --max-in-flight | 限制排队中的 batch 数，不代表 optimizer 并发更新。 |
| --eval-steps、--eval-before-train、--eval-after-train、--eval-batch-size、--eval-max-batches | 验证频率、训练前/后验证、每个验证请求的行数和每次验证最多 batch 数。周期验证需要验证数据。 |
| --save-steps、--state-dir | 设置 Train checkpoint 的周期保存间隔和训练状态 manifest 的本地保存目录。 |
| --resume-from、--weights-from | 用 --resume-from 从本地训练状态 manifest 或 PyTRIO Train URI 续训。Train URI 会恢复优化器状态并估算数据位置，仅支持无需重放数据的恢复；多轮或跨过首轮数据量的训练请使用本地 manifest。用 --weights-from 加载已有的 sampler 权重，并使用新的优化器开始训练。 |
| --sampler-enabled、--sampler-save-steps | 开启或关闭 sampler 权重导出，并设置保存间隔。开启后，间隔为 0 时只在训练成功结束时导出，为正数时也会每隔指定步数导出。 |
| --report-to、--run-name、--log-dir、--logging-steps、--record-histograms | SwanLab/TensorBoard/W&B/关闭 reporting、运行名、日志目录、写入周期和输入长度 histogram。布尔参数使用 true/false。W&B 需要 `triotune[wandb]`。 |
| --project、--workspace、--tag | 指定项目名和 SwanLab 工作空间或 W&B entity。重复传入 `--tag` 可按顺序替换配置中的标签列表。 |
| --stop-after-step | 在指定 global step 后结束本次训练调用。要从该状态继续训练，需配置并使用兼容的完整训练状态 checkpoint。 |
| --print-config | 打印有效 SFT 配置，不创建 trainer。 |
| --output-format、--result-path | 终端结果格式为 text 或 json；可将最终 SFTState 写到 JSON 文件。 |
| --output-dir | 指定实验父目录，默认按运行创建版本子目录。设置 output.add_version: false 可使用精确空目录。省略时写入当前目录的 output/<algorithm>/<run-id>。 |

--dataset 是隐藏的旧式训练数据别名；--dataset-split、--dataset-max-examples、--dataset-shuffle、--eval-dataset、--eval-dataset-split、--eval-max-examples 也是隐藏的兼容别名，分别映射到训练数据 split/样本数/shuffle 和验证数据路径/split/样本数。新脚本建议使用上表中的 train/valid 参数。

## rl train：PPO-family、DPO、OPD 和 OPSD

### PPO-family

GRPO 教程提供完整的 JSONL 数据和奖励工厂。下面的命令使用教程中定义的工厂。[准备 GRPO 数据与奖励函数](../tutorials/grpo-gsm8k.md#准备数据)

```bash
PYTHONPATH=. uv run triotune rl train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --train-dataset data/grpo-demo/train.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 --num-generations 4 --max-tokens 128 --max-steps 1

# 查看 PPO-family 配置，不连接训练服务
triotune rl train --config config.yaml --algorithm grpo --print-config
```

可选算法：ppo、grpo、drgrpo、liteppo、rloo、reinforce、reinforce_baseline、gspo、sapo、cispo、dapo。--algorithm 可省略时使用默认 GRPO。算法预设和 actor 参数见 [PPO 算法说明](../algorithms/ppo-family.md) 与 [GRPO 系列说明](../algorithms/grpo.md)。

### DPO

```bash
triotune rl train --algorithm dpo --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/preferences.jsonl --beta 0.1 --max-length 2048
```

偏好行必须包含有效 prompt、chosen 和 rejected。DPO 可用参数：--beta、--max-length，以及下方的公共训练参数。

DPO 教程提供训练与验证用的偏好对，并演示如何使用注册的数据集别名。[DPO 数据和训练](../tutorials/dpo-preference-training.md#准备数据)

### Prompt OPD

```bash
triotune rl train --algorithm opd --base-model Qwen/Qwen3.5-4B \
  --teacher-model Qwen/Qwen3.8-27B --train-dataset data/prompts.jsonl \
  --num-generations 2 --max-completion-length 512 --max-length 2048
```

OPD 数据行需要 prompt，且需要有效 teacher 配置。除公共参数外，OPD 支持 --teacher-model、--num-generations、--max-completion-length、--max-length、--max-concurrent-sampling、--max-concurrent-scoring、--kl-coef、--importance-ratio-cap。多 teacher 和 teacher group 用 YAML 配置 teachers、teacher_groups；teacher_group_key 指定 prompt 行中选择 teacher group 的字段。

教程演示如何构造只有 prompt 的数据行、设置 token 预算并查看验证结果。[Prompt OPD 教程](../tutorials/opd-distillation.md)

### OPSD

```bash
triotune rl train --algorithm opsd --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/opsd/train.jsonl \
  --valid-dataset examples/opsd/valid.jsonl \
  --problem-key problem --solution-key solution \
  --kl-coef 1.0 --loss-type importance_sampling --max-steps 10
```

每行需要提供非空的 problem 和 solution 文本。student 只看到 problem。固定的 step-0 teacher 接收 problem 和 reference solution，再对同一条 student completion 评分。OPSD 专属参数包括 --problem-key、--solution-key、--student-prompt-template、--teacher-prompt-template、--student-enable-thinking、--teacher-enable-thinking、--num-generations、--max-completion-length、--max-length、--temperature、--top-p、--top-k、--max-concurrent-sampling、--max-concurrent-scoring、--kl-coef、--importance-ratio-cap 和 --loss-type。`--dataset-columns` 将源列映射到目标字段。

Thinking 参数为配置兼容保留；当前 prompt 渲染使用所提供的模板，不应用这两个参数。

仓库中的配方包含本地训练和验证 JSONL 文件。[OPSD 示例](../../../examples/opsd/README.md) · [OPSD 算法说明](../algorithms/opsd.md)

### 公共训练参数

| 参数 | 说明 |
| --- | --- |
| --config、--set、--print-config | 配置文件、重复的点路径覆盖、打印有效配置。 |
| --algorithm | 选择上述算法；Agent 命令另有算法限制。算法专属 flags 不适用时会被 parser 拒绝。 |
| --train-dataset、--valid-dataset | 可重复数据来源。PPO/OPD 要求 prompt rows，OPSD 要求 problem/solution rows，DPO 要求偏好对。 |
| --dataset-info、--dataset-split | 可重复 registry 路径；split 覆盖所有训练数据来源。 |
| --valid-dataset-split、--train-shuffle、--valid-shuffle | 覆盖所有验证数据源的分片。两个 shuffle 选项分别对所有训练或验证数据源生效，取值为 true 或 false。 |
| --split-dataset-ratio | 从训练数据拆分验证集的比例，范围为 [0, 1)。已有验证数据源时使用 0。 |
| --base-model、--lora-rank | 学生/策略基础模型和 LoRA rank。 |
| --batch-size、--max-steps、--seed、--learning-rate | 训练 batch、更新步数、seed 和学习率。 |
| --epochs | 完整遍历训练行的轮数，适用于 PPO-family、DPO、文本 OPD、OPSD 和 Agent 入口；设置后优先于 max_steps。 |
| --eval-steps、--save-steps | 验证和 Train checkpoint 的周期保存间隔。 |
| --eval-before-train、--eval-after-train、--eval-batch-size、--eval-max-batches | 用 true 或 false 控制训练前和训练后的验证。批大小和每次验证的最大批数均为正整数。 |
| --sampler-enabled、--sampler-save-steps | 用 `--sampler-enabled true` 开启 sampler 权重导出。间隔为 0 时只在训练成功结束时导出，设为正整数时也会每隔指定步数导出。 |
| --state-dir、--resume-from、--weights-from | 训练 checkpoint 目录、续训 manifest 或 PyTRIO Train URI，以及 sampler 权重初始化 URI。需要重放数据的恢复使用本地 manifest；Agent loop 恢复也需要本地 manifest。 |
| --output-dir、--run-name、--report-to | 运行产物目录、运行名和 reporting 目标。 |
| --project、--workspace、--tag | 指定项目名和 SwanLab 工作空间或 W&B entity。重复传入 `--tag` 可按顺序替换配置中的标签列表。 |
| --log-dir、--logging-steps | 日志目录和指标写入间隔，间隔按训练更新步数计算。 |
| --stop-after-step | 在指定更新数后暂停；异步训练暂停须配置完整 checkpoint。 |
| --async-rollouts | 开启 rollout prefetch。 |

PPO-family 专属 flags：--num-generations、--max-tokens、--eps-clip、--update-epochs、--kl-coef、--critic-enabled true/false、--reward module:callable。reward factory 使用 module:callable 形式，并返回 reward callable。

文本和 Agent 的 PPO 系列以及 DPO 均可用 `--reference-model` 设置参考模型。文本 PPO 系列支持显式传入 `--temperature 1.0 --top-p 1.0`。当前训练只返回目标 token 的对数概率，因此这两项都必须为 1.0。

Prompt OPD 和 Agent OPD 可在 `--teacher-model` 指定的单教师上用 `--teacher-model-path` 加载 sampler checkpoint URI。

--report-to 的可用值由 reporting 配置支持范围决定；当前为 swanlab、tensorboard、wandb 或 none。更细粒度的 actor、optimizer、rollout、evaluation 和 checkpoint 字段可放在配置文件对应 section，或通过 --set 传入。

## AgentRL 训练

```bash
triotune agent train --algorithm grpo --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/tasks.jsonl \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --max-turns 8 --max-generated-tokens 2048 --max-steps 100 \
  --sampler-enabled true --sampler-save-steps 0

# YAML 配置完整 Agent workflow 和工具
triotune agent train --config examples/agent/calculator/config.yaml --print-config
triotune agent train --config examples/agent/calculator/config.yaml
```

Agent 数据行由 workflow 定义，通常包含 task_id 和任务 payload。--workflow 必须是 module:callable，factory 接受 config 与 tokenizer，并返回 AgentRolloutWorkflow。

上面的命令在训练成功结束时导出 sampler 权重。Agent PPO-family 和 Agent OPD 均支持这两个参数。

Agent PPO-family 使用 agent train 的 PPO-family flags 和公共训练参数，另有：

| 参数 | 说明 |
| --- | --- |
| --workflow | 必需的 workflow factory。 |
| --max-concurrency | 同时运行的 episode 数上限。 |
| --trace | Agent episode trace 输出位置。 |
| --max-turns | 每个 episode 的 turn 上限。 |
| --max-tokens-per-turn | 每个 turn 的生成 token 上限。 |
| --max-generated-tokens | 每个 episode 累计生成 token 上限。 |
| --max-context-tokens | 每次请求允许的上下文 token 上限。 |
| --sampling-timeout、--tool-timeout、--episode-timeout | 采样、单次工具调用和整个 episode 的超时秒数。 |
| --async-rollouts | 开启 rollout prefetch。 |

其他 Agent 异步设置通过 YAML 或 --set：agent.rollout_prefetch_capacity 和 agent.max_policy_staleness。为了恢复一致性，resume 时 workflow factory/settings、训练算法和 async schedule 必须匹配保存的 manifest。

### Agent OPD

```bash
triotune agent train --algorithm opd --base-model Qwen/Qwen3.5-4B \
  --teacher-model Qwen/Qwen3.8-27B \
  --train-dataset data/tasks.jsonl \
  --workflow examples.agent.calculator.agent:calculator_workflow
```

Agent OPD 使用 teacher 评分和 Agent workflow，要求同步 rollout。设置 agent.async_rollouts=true 会在初始化服务前报错。它没有 PPO 的 --eps-clip、--update-epochs、--critic-enabled、--max-tokens 或 --max-concurrent-sampling 参数。Agent OPD 可配置 --teacher-model、--num-generations、--max-length、--max-concurrent-scoring、--kl-coef、--importance-ratio-cap 和 Agent runtime flags。Teacher group 通过 YAML 定义，并可用 teacher_group 选择。

## agent probe：检查 tokenizer 与 workflow

默认只检查 tokenizer/chat template，不运行模型采样：

```bash
triotune agent probe --base-model Qwen/Qwen3.5-4B
triotune agent probe --base-model Qwen/Qwen3.5-4B --tokenizer local/tokenizer --renderer chat_template --print-config
```

显式 live probe 才会加载 task 数据、sampling policy 和 workflow；任务数最多 10：

```bash
triotune agent probe --live true --base-model Qwen/Qwen3.5-4B \
  --dataset data/tasks.jsonl --dataset-split test --limit 2 \
  --workflow examples.agent.calculator.agent:calculator_workflow
```

离线检查和 live probe 均支持 `--renderer`，可选 `token_append`（默认）或 `chat_template`。

可用参数：--config、--set、--print-config、--base-model、--checkpoint、--dataset、--dataset-split、--dataset-info、--seed、--workflow、--max-concurrency、--trace、Agent 的 turn/token/context/timeout 参数、--live true/false、--limit 和 --tokenizer。live 默认 false。--checkpoint 只能是 sampler URI，且只适用于 --live true；live probe 使用策略 tokenizer，不能同时传 --tokenizer。Probe 不做 optimizer update。

## 文本推理与无评分 Agent 运行

单 prompt 和数据集输入互斥。文本数据支持规范 prompt、query、字符串 messages 或 chat message 数组：

```bash
# 单条文本；默认 JSONL 写到 stdout
triotune infer --base-model Qwen/Qwen3.5-4B --prompt 'Explain PPO briefly.'

# 批量生成并保存 run metadata 和 predictions
triotune infer --base-model Qwen/Qwen3.5-4B \
  --dataset data/prompts.jsonl --dataset-split test \
  --num-generations 3 --temperature 0.7 --seed 7 --output-dir output/infer/demo

# 加载训练导出的 sampler checkpoint
triotune infer --base-model Qwen/Qwen3.5-4B --checkpoint trio://sampler/abc \
  --prompt 'Hello'
```

Agent infer 使用任务行和 workflow，不要求 scorer：

```bash
triotune infer --task-type agent --base-model Qwen/Qwen3.5-4B \
  --dataset data/tasks.jsonl --dataset-split test \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --episodes-per-task 2 --output-dir output/agent-infer/demo
```

--output 指定 JSONL 文件或 -（stdout，默认）；--output-dir 创建带 metadata 的运行目录，二者互斥。已有输出文件/目录不会被覆盖。常用共享参数：

| 参数 | 说明 |
| --- | --- |
| --config、--set、--print-config | 配置文件、字段覆盖和无外部初始化的有效配置预览。 |
| --task-type | text 或 agent，默认 text。 |
| --model-source、--base-model、--checkpoint | base 或 sampler checkpoint 来源。Checkpoint 必须为 trio:// sampler URI，并提供匹配的 base model。训练 resume manifest 不可用于 infer/eval。 |
| --dataset、--dataset-split、--dataset-subset、--dataset-provider、--dataset-revision | 数据源与 split/subset/provider/revision。数据源可以是本地文件、Hub ID 或注册 alias。 |
| --dataset-info、--dataset-columns、--max-examples | 可重复 registry 文件、source-to-target 列映射、样本上限。 |
| --benchmark、--benchmark-args、--continue-on-error | 选择内置评测项；benchmark-args 为逐项 YAML mapping；continue-on-error true 仅用于组合评测。 |
| --temperature、--top-p、--seed、--max-tokens | 采样参数；temperature 必须大于 0，top-p 在 (0, 1]，seed 非负，max tokens 为正整数。 |
| --num-generations | 每条文本输入的候选数。Agent 使用 --episodes-per-task。 |
| Agent 参数 | --workflow、--episodes-per-task、--max-concurrency、--max-turns、--max-tokens-per-turn、--max-generated-tokens、--max-context-tokens、各 timeout。 |
| --omit-field | 可重复；从输出中省略指定字段或嵌套 key，避免记录不需要的输入/工具内容。 |

文本生成按输入顺序输出；Agent infer 保存 episode records，包括 turn/action/tool evidence。它跳过 workflow scorer 和训练 trajectory exporter，不构造 trainer/optimizer。Seed 会按输入/episode 位置派生，具体规则写入输出 metadata。

## eval：文本与 Agent 评估

### 通用文本评估

```bash
triotune eval --base-model Qwen/Qwen3.5-4B --dataset eval.jsonl \
  --dataset-split test --evaluator exact_match --reference-key answer \
  --output-dir output/eval/exact-match
```

自定义 evaluator 可用 --evaluator package.module:callable，其 settings 通过 --evaluator-config YAML mapping 提供。通用文本评估需要显式 split、prompt/messages，以及 evaluator 所需的字符串 reference 字段。

### GSM8K

```bash
triotune eval --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --output-dir output/eval/gsm8k
```

GSM8K 固定使用 Hugging Face openai/gsm8k、main subset 和官方 test split，CLI 会负责 answer 映射和评分；不要通过通用数据参数替换它的 split、subset 或列映射。

### MMLU 与组合评测

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k mmlu --max-examples 10 --seed 42 \
  --output-dir output/eval/basic-suite
~~~

MMLU 使用 Hugging Face cais/mmlu 的 all 配置和 test 分片，按选项字母评分并报告总体及学科准确率。gsm8k 与 mmlu 可单独运行，也可在一次评测中组合运行。组合运行共享模型和采样会话，每项分别限制题数并写入独立子目录，套件根目录保存运行状态和汇总指标。多基准评测不接受全局指定单一数据源、split、subset 或列映射。先用 --print-config 检查解析后的计划。

### WebShop Agent benchmark

```bash
python -m examples.gigpo.data_prepare \
  --config examples/gigpo/configs/gigpo-webshop-configs.yaml \
  --export-eval-tasks ../../../.cache/webshop-eval-tasks.jsonl
triotune eval --config examples/gigpo/configs/webshop-eval-cli.yaml
```

WebShop 要求 --task-type agent、prepared official eval task rows、dataset.split: eval 和实现固定环境 revision/verifier 的 workflow。WebShop 使用 workflow 的 task_score 评分，不传文本 evaluator。

### Eval 参数与结果

Eval 支持 infer 的共享策略、数据、采样和 Agent 参数，但不支持 --prompt 或 --output。额外参数：

| 参数 | 说明 |
| --- | --- |
| --benchmark | 32 个别名：gsm8k、mmlu、cmath、mgsm、math_qa、ceval、cmmlu、arc、boolq、gsm_symbolic、mmlu_pro、truthful_qa、math_500、competition_math、gsm8k_indic、svamp、asdiv、tabmwp、sciq、hellaswag、winogrande、piqa、commonsense_qa、race、logi_qa、drop、bbh、trivia_qa、ifeval、humaneval、mbpp 和 webshop。前 31 项是文本基准，可单独或组合运行；webshop 使用 Agent workflow，需独立运行。可选依赖与运行要求见[基准评测数据集](../guides/evaluation.md)。 |
| --evaluator | exact_match、gsm8k 或 module:callable，仅文本任务。 |
| --reference-key | 指定 reference 字段，例如 answer、response。 |
| --evaluator-config | evaluator settings 的 YAML mapping。 |
| --output-dir | 运行目录，默认 output/eval；写 predictions、metrics、配置和 completed/failed 状态。 |

Agent eval 要求 workflow 提供 scorer/verifier，按 task/episode 统计 success、pass@k、system failures 和工具错误。Agent pass_k 配置不能大于 episodes_per_task。Eval 只创建 sampling client，不实例化 optimizer；失败运行不会标记为 completed。

## 模型权重

运行 `triotune weights --help` 查看子命令，或运行 `triotune weights release --help` 等查看具体参数。安装 `triotune[weights]` 可获得模型准备所需的依赖。操作参数通过子命令选项传入，`--model-card` 单独读取 YAML 或 JSON 元数据。 [Python 权重 API](./python-api.md#模型权重-api)

| 命令 | 必填参数 | 可选参数 | 输出 |
| --- | --- | --- | --- |
| `triotune weights download` | `--checkpoint-id`、`--output-dir` | `--archive-only`、`--resume`／`--no-resume`、`--overwrite`、`--api-key` | 下载并解压得到的 adapter 目录路径，或原始归档路径。 |
| `triotune weights merge` | `--base-model`、`--adapter-path`、`--output-path` | `--base-source`、`--dtype`、`--merge-strategy`、`--trust-remote-code` | 合并后的完整模型目录路径。 |
| `triotune weights adapter` | `--base-model`、`--adapter-path`、`--output-path` | `--trust-remote-code`（兼容选项，导出只读取基座配置） | 可单独发布的 PEFT LoRA adapter 目录路径。 |
| `triotune weights publish` | `--model-path`、`--hub`、`--repo-id` | `--private`／`--public`、`--token`、`--model-card` | 已发布的模型或 adapter 的仓库 URL。 |
| `triotune weights release` | `--checkpoint-id`、`--base-model`、`--artifact`、`--hub`、`--repo-id`、`--output-dir` | `--private`／`--public`、`--token`、`--model-card`、`--api-key`、`--trust-remote-code`。完整模型还支持 `--base-source`、`--dtype`、`--merge-strategy`。 | 本地构建产物和发布结果，包含产物路径与仓库 URL。 |

`--base-source` 选择合并时的基座来源，`--hub` 选择发布目的地，两者都可选 `huggingface` 或 `modelscope`。`--dtype` 可选 `bfloat16`（默认）、`float16` 或 `float32`。`--merge-strategy` 可选 `auto`（默认）、`shard` 或 `full`。

`triotune weights download` 将下载进度和本地归档复用提示写到 stderr，将实际解压出的 adapter 路径写到 stdout。可用 `$(...)` 接收路径并传给 `--adapter-path`。只保留归档时加 `--archive-only`。默认复用通过校验的本地归档。用 `--resume` 续传，或用 `--overwrite` 重新下载并替换已有产物。PyTRIO 0.2.11 起支持显示续传进度。

```bash
ADAPTER="$(uv run --extra weights triotune weights download \
  --checkpoint-id ckpt_example --output-dir ./checkpoints)"
uv run --extra weights triotune weights merge --base-model Qwen/Qwen3.5-4B --base-source modelscope \
  --adapter-path "$ADAPTER" --output-path ./merged
uv run --extra weights triotune weights adapter --base-model Qwen/Qwen3.5-4B \
  --adapter-path "$ADAPTER" --output-path ./peft
uv run --extra weights triotune weights publish --hub modelscope \
  --model-path ./merged --repo-id namespace/my-model
```

合并默认使用 Hugging Face 基座，也可选择魔搭。adapter 转换沿用 Python API 的 Hugging Face 基座解析。

PyTRIO 的 Qwen4-35B-A3B checkpoint 默认按分片合并，可显式指定 `--merge-strategy shard`。`weights merge` 和 `weights release --artifact merged` 的 `full` 策略需要能加载 `qwen4_moe` 的 Transformers。Qwen3.5-4B 的两种策略都会为更新后的输出头保留独立权重。

`weights adapter` 和 `weights release --artifact adapter` 会把 Qwen4 的专家 LoRA 转换为 PEFT `target_parameters`。导出只读取基座配置。加载转换后的 adapter 时，使用 PEFT 0.22 和支持 `qwen4_moe` 的 Transformers，例如 5.27.1。

```bash
QWEN4_ADAPTER="$(uv run --extra weights triotune weights download \
  --checkpoint-id ckpt_qwen4_example --output-dir ./checkpoints)"

uv run --extra weights triotune weights adapter --base-model Qwen/Qwen4-35B-A3B \
  --adapter-path "$QWEN4_ADAPTER" --output-path ./qwen4-peft

uv run --extra weights --with 'transformers==5.27.1' triotune weights merge \
  --base-model Qwen/Qwen4-35B-A3B --adapter-path "$QWEN4_ADAPTER" \
  --merge-strategy full --output-path ./qwen4-merged
```

下载使用 `PYTRIO_API_KEY`。发布到 Hugging Face 使用 `HF_TOKEN`，发布到魔搭使用 `MODELSCOPE_API_TOKEN`。将 `namespace` 换成有写入权限的账号或组织。发布默认使用私有仓库，可用 `--public` 选择公开仓库。用 `--model-card PATH` 提供含 `base_model` 字段的 JSON 或 YAML 元数据。发布成功后会打印仓库 URL。

### 一体化发布

```bash
uv run --extra weights triotune weights release \
  --checkpoint-id ckpt_example --base-model Qwen/Qwen3.5-4B \
  --artifact merged --base-source modelscope --dtype bfloat16 --merge-strategy auto \
  --hub huggingface --repo-id namespace/my-model --output-dir ./release
```

用 `--artifact adapter` 发布 PEFT adapter，并省略 `--base-source`、`--dtype` 和 `--merge-strategy`。完整模型的基座来源默认是 Hugging Face。命令在 stderr 显示下载、构建和上传的阶段状态。PyTRIO 0.2.11 起还会显示下载字节进度。命令在 stdout 打印 checkpoint ID、本地路径、Hub、仓库名和 URL。上传失败时会提示保留的产物路径。使用相同参数和输出目录重试，release 会复用已完成并通过校验的阶段。

## 数据、checkpoint 与输出注意事项

### PyTRIO 资源参数

`sft`、`rl train` 和 `agent train` 均支持以下八个独立文本参数，设置时需要 PyTRIO 0.2.12 或更高版本。`--print-config` 保留模板原文。只填写 sampler 名称不会开启导出。

~~~bash
triotune sft \
  --service-session-display-name "SFT session" \
  --service-session-description "GSM8K experiment" \
  --training-run-display-name "GSM8K run" \
  --training-run-description "First run" \
  --train-checkpoint-display-name "{algorithm}-{component}-{step:08d}" \
  --train-checkpoint-description "Weights and optimizer" \
  --sampler-enabled true \
  --sampler-weights-display-name "{algorithm}-sample-{phase}-{step}" \
  --sampler-weights-description "Inference weights" \
  --print-config
~~~

可直接在 `config.yaml` 设置名称，使用文件时无需在命令行重复填写。也可以单独传入 `--training-run-display-name "SFT demo"`。专用长参数只覆盖同名字段，其他字段保留文件中的值。扁平别名与嵌套字段在同一文件中不能重复指定。

~~~yaml
pytrio:
  training_run:
    display_name: SFT demo
    description: 第一轮实验
~~~

专用参数优先于 RL 和 Agent 的 `--set`，后者优先于文件。重复传入同一长参数时取最后一次。旧 `--display-name` 和 `--description` 仅为会话和两类权重补充缺失字段。推理、评测和在线探测可用 `--service-session-display-name` 和 `--service-session-description`。这些命令检查所有资源和字段的拼写，只发送会话信息。[资源映射与模板](configuration.md)

### 数据与保存

- 数据源支持本地文件、Hugging Face、ModelScope 和 registry alias；SFT/RL 的数据参数说明见[数据集文档](../guides/datasets.md)。列映射始终是 source_column -> target_column。
- SFT 和 RL trainer 的 --resume-from 可接收完整状态 manifest 或 PyTRIO Train URI；Agent 恢复需要包含 loop 状态的 manifest。eval、infer、live probe 的 --checkpoint 指 trio:// sampler checkpoint。这些 checkpoint 用途不同。
- Agent task rows 必须符合 workflow 输入 schema；文本 prompt rows 和 DPO preference rows 不能直接替代 Agent task payload。RL/Agent CLI 会在创建训练 client 前检查基本数据契约。
- --dataset-split 在训练 CLI 中覆盖训练来源 split；独立 eval/infer 需显式指定 split，registry 默认 split 不代表官方 test split。
- --batch-size 是训练每次优化使用的数据规模；Agent --max-concurrency 是 workflow 同时执行 episode 的数量；PPO/OPD 的 sampling concurrency 是后端请求并发。三者控制不同阶段。
- 文本 --num-generations 是每行的文本候选数；Agent --episodes-per-task 是每个 task 的 episode 尝试数。
- eval 和 infer 支持重复 --omit-field。默认输出包含输入、生成或 episode 信息；对包含凭证或敏感工具参数的 task，应在运行前使用 omit 配置避免落盘。
- 完整训练产物由 trainer 管理，包括 run metadata、metrics、训练状态和可选 sampler checkpoint。不要把 sampler URI 当作可恢复 optimizer 状态。

## 相关文档

- [数据集来源与数据选项](../guides/datasets.md)
- [checkpoint 保存与恢复](../guides/checkpoint-resume.md)
- [SFT 算法与配置](../algorithms/sft.md)
- [PPO/GRPO 算法参数](../algorithms/ppo-family.md)、[GRPO 系列](../algorithms/grpo.md)
- [AgentRL 训练指南](../services/agentrl/rewards-and-trajectories.md)
