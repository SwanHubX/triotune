# 配置指南

[English](../../source_en/interfaces/configuration.md) · [文档目录](../index.md)

通过 --config 传入 YAML 文件。先填写[共享训练配置](#共享训练配置)，再添加所选算法的配置。各 YAML 示例展示可用的示例取值。同一份文件中，若多个示例包含同名配置段（如 data），请把字段合并到同一个配置段下。省略字段时由 Triotune 补齐。

| 训练方式 | 命令 | YAML 配置段 |
| --- | --- | --- |
| 监督微调 | triotune sft | [SFT](#sft) |
| PPO、GRPO、Dr.GRPO、LitePPO、RLOO、REINFORCE、REINFORCE Baseline、GSPO、SAPO、CISPO、DAPO | triotune rl train | [PPO 系列](#ppo-系列)和 reward |
| DPO | triotune rl train | [DPO](#dpo) |
| Prompt OPD | triotune rl train | [Prompt OPD](#prompt-opd)和 [OPD 教师配置](#opd-教师配置) |
| Agent PPO 系列 | triotune agent train | [Agent PPO 系列](#agent-ppo-系列)和 [Agent 运行配置](#agent-运行配置) |
| Agent OPD | triotune agent train | [Agent OPD](#agent-opd)、[OPD 教师配置](#opd-教师配置)和 [Agent 运行配置](#agent-运行配置) |

[推理、评测和 Agent probe](#独立命令)各有对应的 YAML 配置。[CLI 参数](./cli.md)

## 参数覆盖顺序

RL、Agent 和独立命令先加载配置文件，再按顺序应用重复传入的 --set SECTION.KEY=VALUE，最后应用显式 CLI 参数。SFT 接受 YAML 或 JSON，显式 CLI 参数覆盖配置文件。

RL 和 Agent 训练通过顶层 algorithm 选择算法，例如 grpo、dpo、opd 或 opsd。也可写成 algorithm: {name: grpo}。默认使用 grpo。用 --print-config 可在加载训练数据或启动服务客户端前预览生效配置。

配置文件中的本地数据集和输出路径以配置文件所在目录为基准。对于容易被识别成 Hub ID 的本地路径，请加上 ./ 前缀。CLI 直接传入的相对路径以当前工作目录为基准。SFT 的 YAML 输出路径此前以当前工作目录为基准，升级后请检查已有的 output.output_dir，必要时调整路径或使用绝对路径。--print-config 显示解析后的输出和 checkpoint 路径。

训练自动分配运行目录时，--print-config 会显示目录规则；显式 output_dir 默认按运行创建版本目录。eval 和 infer 的输出文件及目录在预览中显示为绝对路径；infer 的 - 表示标准输出。

## 图像输入

SFT 会自动识别 image、image_url 内容块和包含图片的 model_input。普通配置可以省略 media.enabled；设置为 false 可禁用图片。远程图片需要将 data.media.allow_remote 设为 true。本地相对路径按数据文件目录解析，内存数据需要绝对路径或 base_dir。配置预览不会读取图片或加载处理器。

## 服务能力与请求边界

创建服务客户端后，TrioTune 使用 PyTRIO 的 `get_server_capabilities()` 查询当前工作区可见模型的训练/采样可用性、上下文和已公布容量，并短时缓存结果。只有服务明确报告操作不可用时才会提前拒绝；模型未列出、字段为空、权限不足、查询接口不可用或暂时失败时，能力按未知处理，保留 PyTRIO 的最终校验和结构化错误。自定义模型 ID 不依赖本地模型名表。

每条 prompt 的 `num_generations`/`num_samples` 上限为 32，恰好 32 可用。infer、评测、PPO/OPD/OPSD rollout 和 Agent 的请求入口统一执行该检查；整次请求的体积按各个实际请求分别计算，不能把候选数上限套到整个数据集。生成预算还会结合已渲染 prompt 的 token 长度和上下文预算；Agent 每轮按当前 prompt 重新计算预算。服务没有报告长度时不会猜测上下文值，仍由 SDK/服务报告最终限制错误。

LoRA rank 必须是正整数。版本化的部署清单目前只对精确模型 ID `Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k`、`Qwen/Qwen3.8-27B` 和 `qwen4-35b-a3b` 提供已知上限（前三者 128，Qwen4 为 64）；其他或定制 ID 不按名称推断 rank 上限，服务端拒绝时保留其错误详情。服务总体在线 run 容量不会转成 TrioTune 本地默认并发。

## 保存并预览配方

准备好训练与验证用的 JSONL 文件后，将下方 YAML 保存为仓库根目录下的 sft-demo.yaml。[创建示例数据](../guides/datasets.md#用自己的数据训练)

~~~yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
data:
  train_dataset: [./data/triotune-demo/train.jsonl]
  valid_dataset: [./data/triotune-demo/valid.jsonl]
  max_length: 256
  completion_only_loss: true
training:
  batch_size: 2
  max_steps: 1
  seed: 42
optimizer:
  learning_rate: 0.0001
evaluation:
  before_train: false
  after_train: true
checkpoint:
  sampler:
    enabled: true
    save_every: 0
~~~

~~~bash
uv run triotune sft --config sft-demo.yaml --learning-rate 5e-5 --print-config
~~~

预览结果中 optimizer.learning_rate 为 0.00005，training.max_steps 为 1。移除 --print-config 即可启动训练。

## 共享训练配置

### 模型、训练、优化器与评估

~~~yaml
model:
  name: Qwen/Qwen3.5-4B
  lora_rank: 8
training:
  batch_size: 2
  max_steps: 100
  seed: 42
optimizer:
  learning_rate: 0.00001
  beta1: 0.9
  beta2: 0.95
  eps: 1.0e-8
  weight_decay: 0.0
  grad_clip_norm: 0.0
  scheduler:
    type: linear
    warmup_steps: 5
    total_steps: null
    min_lr: null
evaluation:
  steps: 10
  before_train: false
  after_train: true
  batch_size: 2
  max_batches: null
~~~

| 设置 | 取值 |
| --- | --- |
| model.name、model.lora_rank | PyTRIO 基础模型 ID 和正整数 LoRA rank。 |
| model.trust_remote_code | `true` 允许执行 tokenizer 自定义代码，`false` 明确拒绝；默认 `null` 沿用 SDK 行为。适用于 SFT、DPO、OPD、OPSD、全部 PPO 预设及 Agent 训练，并覆盖 reference、teacher 和内置 critic。 |
| training.batch_size | 每批的样本数。SFT 按序列计，DPO 按偏好对计，文本 RL 按提示词计，Agent 训练按任务计。 |
| training.epochs | 完整遍历训练数据的轮数，正整数或 null，默认 null。可用于可重建的 iterable，即使它没有长度或下标；每轮在 EOF 结束并保留独立尾批。设置后优先于 max_steps。 |
| training.max_steps、training.seed | 更新步数目标为正整数或 null。未设置 epochs 时，可重建的 iterable 会在 EOF 后从头继续，直到总更新数。一次性 iterator 可在首轮内达到目标，若先遇到 EOF 则报错。两者都为 null 时遍历一次。未知长度 iterable 配合线性或余弦 scheduler 时，需显式设置 `scheduler.total_steps`。随机种子为非负整数或 null。 |
| optimizer.scheduler.type | constant、linear 或 cosine。 |
| optimizer.scheduler.warmup_steps、total_steps、min_lr | 预热步数和总步数均按优化器更新计。total_steps 为 null 时从训练计划推算。linear 和 cosine 至少需要一次预热后的更新，显式设置 min_lr 时须为正值。 |
| evaluation.steps、before_train、after_train | 按训练更新步数设置评估间隔，0 表示关闭周期评估。两个布尔开关分别控制训练前、训练后的验证。 |
| evaluation.batch_size、max_batches | 正整数或 null。设为 null 时分别表示沿用训练批大小及不限批次数。 |

未知长度 iterable 的多轮训练可运行，但当前完整 checkpoint 需要可计数、可随机访问的数据集来验证数据身份和恢复行游标。此类数据源不能配置本地完整状态恢复；线性/余弦学习率还需显式设置总更新 horizon。Agent PPO 的未知长度 iterable 使用同步或 single-slot rollout；多 slot overlap 需要已知的数据边界。

`max_steps` 统计累计完成的训练步数；PPO 一步内可执行多次 actor / critic 优化器更新。过滤、补采和空批消耗的原始行都计入轮次游标，尾批保留在所属轮次内。Agent PPO 多槽异步在 EOF 时只要尚有剩余步数且数据可重放，就继续下一轮，即使目标不超过单轮理论批数。PPO / Agent PPO 若整轮没有有效更新会报错结束，避免无限重放；一次性输入提前耗尽时，错误包含目标步数和完成步数。

### 数据集来源

此处用 GSM8K 的问答数据举例。请按训练器需要的样本格式设置 source、format 和 columns。

~~~yaml
data:
  train_dataset:
    - source: openai/gsm8k
      hub: huggingface
      subset: main
      split: train
      revision: main
      sample: 1000
      shuffle: true
      seed: 42
      format: response
      columns: {question: query, answer: response}
      loader_options: {}
  valid_dataset: []
  test_dataset: []
  dataset_info: []
  dataset_plugins: []
  default_hub: huggingface
  split_dataset_ratio: 0.1
  dataset_seed: 42
  dataset_strict: true
  dataset_columns: {}
~~~

| 设置 | 取值 |
| --- | --- |
| data.train_dataset、valid_dataset、test_dataset | 可填路径、Hub ID、已注册别名、如上所示的结构化数据源，或混合这些形式的列表。训练中的定期评估使用验证数据。 |
| 数据源的 hub、subset、split、revision | hub 可为 huggingface、modelscope、local 或 null，null 表示自动选择提供方。其余字段用于指定数据集配置、划分和版本。 |
| 数据源的 sample、shuffle、seed | 样本行数上限为正整数或 null，shuffle 为布尔值，seed 为非负整数或 null。 |
| 数据源的 format | auto、native、messages、openai、sharegpt、alpaca、response、query_response、prompt_completion、preference、prompt、text、pretokenized，或已注册的转换器。自定义 Agent 任务行无法自动识别时可用 native。 |
| 数据源的 columns、loader_options | columns 将原始列名映射到规范列名。loader_options 是传给数据源提供方的选项映射。 |
| data.dataset_info、dataset_plugins | 分别指定注册表和插件的单个文件路径或路径列表。 |
| data.default_hub | huggingface 或 modelscope。数据源可用 hf:: 或 ms:: 前缀显式指定提供方。 |
| data.split_dataset_ratio | 从训练数据划入验证集的比例，范围为 [0, 1)。已提供 valid_dataset 时设为 0。 |
| data.dataset_seed、dataset_strict、dataset_columns | 分别为 training.seed 为 null 时使用的数据随机种子、严格校验开关和所有数据源共用的列映射。 |

[数据集格式、数据源语法与注册](../guides/datasets.md)

### 检查点、指标上报与输出

~~~yaml
pytrio:
  service_session: {display_name: null, description: null}
  training_run: {display_name: null, description: null}
  train_checkpoint: {display_name: null, description: null}
  sampler_weights: {display_name: null, description: null}
checkpoint:
  save_every: 0
  state_dir: null
  resume_from: null
  weights_from: null
  sampler:
    enabled: true
    save_every: 0
    ttl_seconds: null
reporting:
  report_to: null
  project: triotune-demo
  workspace: null
  tags: [demo]
  run_name: null
  log_dir: null
  logging_steps: 1
  record_histograms: false
output:
  enabled: true
  output_dir: null
  add_version: true
  save_config: true
  save_result: true
  save_train_log: true
~~~

| 设置 | 取值 |
| --- | --- |
| checkpoint.save_every、state_dir | 按更新步数设置训练检查点的保存间隔，0 表示关闭周期保存。state_dir 指定本地运行状态 manifest 的保存目录。 |
| checkpoint.resume_from | 本地运行状态 manifest 或 trio:// Train URI。Agent 训练需要本地 manifest。 |
| checkpoint.weights_from | 使用 trio:// sampler 权重 URI 初始化训练，优化器和数据游标从头开始。weights_from 和 resume_from 最多选一个。 |
| checkpoint.display_name、description | 旧字段为会话、Train 和 sampler 逐字段提供回退值。新字段优先，TrainingRun 不使用旧字段。 |
| checkpoint.sampler | 将 enabled 设为 true 可导出 sampler 权重。save_every 为 0 时只在训练成功结束时导出。ttl_seconds 为正数秒，设为 null 时沿用服务端保留策略。 |
| reporting.report_to | swanlab、tensorboard、wandb 或 null。W&B 需安装 `triotune[wandb]`；workspace 映射到 W&B entity。 |
| reporting.logging_steps、record_histograms | 正整数日志间隔和布尔型直方图开关。SFT 会向 TensorBoard 或 W&B 记录输入长度和监督 token 直方图。 |
| output.output_dir | 可选实验父目录；每次运行创建独立版本。未配置时使用当前目录的 output/<algorithm>/<run-id>/，也可用 TRIOTUNE_OUTPUT_DIR 指定默认根路径。 |
| output.add_version | 默认为 true，为 output_dir 或单独配置的 state_dir 创建版本目录。设为 false 时使用精确路径。 |
| output.enabled、save_config、save_result、save_train_log | 分别控制输出目录和各项产物的布尔开关。 |

### PyTRIO 资源名称

每个资源可独立设置 `display_name` 和 `description`。设置任一字段或使用 `checkpoint.weights_from` 需要 PyTRIO 0.2.12 或更新版本。默认值 `null` 表示不向 SDK 传递该字段，已有的旧字段可提供回退值。空白字符串无效。

版本按 PEP 440 比较，例如 `0.2.13.dev0` 高于 `0.2.12`，而 `0.2.12.dev1` 低于 `0.2.12`。使用内测包时还应确认该包提供所需的 SDK 接口。

| 配置段 | 控制台资源和 SDK 调用 | 未自定义名称时 |
| --- | --- | --- |
| `pytrio.service_session` | 会话列表中的 `session_…`，由 `ServiceClient` 创建 | PyTRIO 命名 |
| `pytrio.training_run` | 权重页父级 `run_…`，新建、加载权重或恢复优化器时创建 | PyTRIO 命名 |
| `pytrio.train_checkpoint` | Train 子项，`save_state` | `sft-trainer-step-00000002` |
| `pytrio.sampler_weights` | Sampler 子项，`save_weights_for_sampler` | `sft-sampler-step-00000002` |

Triotune 在发送给 PyTRIO 前将 `display_name` 截至前 200 个字符，将 `description` 截至前 512 个字符。超长文本不会中断训练。权重名称先展开模板再截断。建议将步数放在长名称的前面，以免不同权重显示成同名。配置文件和预览保留原文。

只有 Train 和 sampler 的显示名称支持模板。`{algorithm}` 使用具体算法名，如 `grpo`、`gigpo`、`reinforce-baseline`。直接构造 `PPOConfig` 时默认显示 `ppo`，可以传入 `algorithm_name`。`{component}` 为 `actor` 或 `critic`。`{step:08d}` 将全局步数补齐至八位。`{phase}` 在周期、手动和暂停保存时为 `step`，在收尾单独保存时为 `final`。描述中的占位符保持原样。

例如模板 `"{algorithm}-{component}-{step:08d}"` 会得到 `grpo-actor-00000002` 或 `ppo-critic-00000002`。PPO 系列的内部保存前缀仍用 `ppo` 和 `ppo-critic`，因此续训 URI 的解析规则不变。

在包含 `trainer` 外层的 Agent 或 GiGPO 示例中使用 `trainer.pytrio`。直接调用 SDK 的 `tests/recipes` 示例（`sft_huanhuan.py`、`dpo_rlhf.py`、`grpo_gsm8k.py`、`grpo_sudoku.py`、`opd_async.py`）通过 `--pytrio-config FILE` 读取顶层 `pytrio`，保留各脚本的保存策略。

[权重导出与续训状态](../guides/checkpoint-resume.md)

## SFT

在共享训练配置中加入以下字段，然后运行 triotune sft --config config.yaml。

~~~yaml
data:
  max_length: 1024
  dataset_text_field: text
  completion_only_loss: null
  assistant_only_loss: false
  add_eos_token: true
  chat_template_kwargs: {enable_thinking: false}
execution:
  max_in_flight: 32
~~~

max_length 设为 null 可取消显式 token 上限。completion_only_loss 可设为 true、false 或 null，null 表示由数据格式决定。assistant_only_loss 使用聊天模板提供的 assistant token 掩码。execution.max_in_flight 限制待完成的批次数。[监督与数据格式](../algorithms/sft.md)

## PPO 系列

将 algorithm 设为下列 11 个预设之一。所有预设共用 model、data、rollout、actor、critic 和 reference 配置段，显式设置的值会覆盖预设。[PPO 系列算法](../algorithms/ppo-family.md)

| algorithm | 预设配置 |
| --- | --- |
| ppo | critic.enabled: true，actor.reward_norm: null |
| grpo | 奖励归一化使用组内均值和组内标准差 |
| drgrpo | 使用组内均值，省略标准差缩放 |
| liteppo | 使用组内均值和批次标准差 |
| rloo | 使用留一组内均值，省略标准差缩放 |
| reinforce | actor.reward_norm: null |
| reinforce_baseline | 使用组内均值，省略标准差缩放 |
| gspo | actor.importance_sampling_level: sequence |
| sapo | actor.loss_type: sapo |
| cispo | actor.loss_type: cispo，eps_clip: 1.0，eps_clip_higher: 4.0 |
| dapo | actor.dynamic_sampling: true，eps_clip: 0.2，eps_clip_higher: 0.28，overlong_tokens: 128 |

只有 ppo 预设默认启用 critic。预设未覆盖奖励归一化时，使用组内均值和组内标准差。

### Rollout 与奖励

~~~yaml
algorithm: grpo
rollout:
  num_generations: 4
  max_tokens: 512
  temperature: 1.0
  top_p: 1.0
  prompt_key: messages
  chat_template_kwargs: {enable_thinking: false}
  async_rollouts: false
  rollout_prefetch_capacity: 1
  max_policy_staleness: 0
reward:
  factory: grpo_demo_reward:make_reward
  settings: {}
reference:
  name: Qwen/Qwen3.5-4B
~~~

- 文本 PPO 系列 CLI 需要 reward.factory。用 module:callable 指定工厂，工厂接收 reward.settings 中的关键字参数并返回奖励函数。[奖励工厂示例](../tutorials/grpo-gsm8k.md#准备数据)
- 训练要求 temperature 和 top_p 均为 1.0。使用异步文本 rollout 时，将 async_rollouts 设为 true，并将 rollout_prefetch_capacity 和 max_policy_staleness 均设为 1。续训时省略 async_rollouts 或设为 null 可沿用检查点中的调度设置。
- 省略 reference 时，复用策略的基础模型计算 KL。可选的顶层 algorithm_name 设置产物标签，algorithm 用于选择预设。

### Actor

~~~yaml
actor:
  reward_norm: null
  adv_norm:
    mean_level: batch
    std_level: batch
    mean_leave1out: false
    std_unbiased: true
    eps: 1.0e-5
  reward_bias: 0.0
  reward_scaling: 1.0
  reward_clip: 20.0
  discount: 1.0
  gae_lambda: 1.0
  gae_timestep_unit: token
  kl_ctl: 0.0
  kl_estimator: k1
  reference_kl_coef: 0.0
  mask_no_eos_with_zero: false
  loss_type: ppo
  importance_sampling_level: token
  eps_clip: 0.2
  eps_clip_higher: null
  c_clip: null
  loss_aggregation: token_mean
  loss_aggregation_divisor: null
  loss_backend: custom
  use_decoupled_loss: false
  recompute_logprob: false
  rejection_lower: null
  rejection_upper: null
  sapo_tau_pos: 1.0
  sapo_tau_neg: 1.05
  ppo_n_minibatches: 1
  update_epochs: 1
  dynamic_sampling: false
  max_empty_batches: 32
  overlong_tokens: 0
  overlong_penalty_factor: 1.0
~~~

| 设置 | 取值 |
| --- | --- |
| reward_norm、adv_norm | 可设为 null 或使用 adv_norm 示例中的归一化映射。mean_level 和 std_level 均可设为 batch、group 或 null。 |
| discount、gae_lambda、gae_timestep_unit | 系数取值范围为 [0, 1]。时间步单位可选 token、turn 或 trajectory。 |
| kl_estimator、kl_ctl、reference_kl_coef | 估计器可选 k1、k2 或 k3。选一个 KL 系数设为正值。独立的参考模型 KL 需要 custom 后端。 |
| loss_type、importance_sampling_level | 损失可选 ppo、sapo 或 cispo。重要性采样比率按 token 或 sequence 计算。CISPO 需要 token 比率和 eps_clip_higher。SAPO 要求 use_decoupled_loss 为 false。 |
| loss_aggregation、loss_aggregation_divisor | 可选 token_mean、seq_mean、prompt_mean 或 constant。使用 constant 时设置正值除数。 |
| loss_backend | custom 或 native。native 支持普通的 token 级 PPO 裁剪和 token_mean 聚合。 |
| rejection_lower、rejection_upper | 正值边界或 null。设置边界须启用 use_decoupled_loss。异步 rollout 下，解耦损失至少设置一个边界，普通损失将 recompute_logprob 设为 false。 |
| dynamic_sampling、max_empty_batches | 动态采样至少需要生成两个候选响应。max_empty_batches 限制尝试构造有效批次的次数。 |
| overlong_tokens、overlong_penalty_factor | 设置不超过 rollout.max_tokens 的 token 窗口，以及非负的惩罚系数。 |

### Critic

~~~yaml
critic:
  enabled: true
  lora_rank: null
  optimizer:
    learning_rate: 0.00001
  token_ids: null
  value_scale: 1.0
  value_bias: 0.0
  eps_clip: 0.2
  update_epochs: 1
~~~

critic.optimizer 支持全部优化器及调度器字段。省略 critic.optimizer 可沿用 actor 的优化器设置。actor.ppo_n_minibatches 控制双方共用的比较组分区数；critic.n_minibatches 是兼容字段，默认 null，显式值须与 actor.ppo_n_minibatches 相同。token_ids 可设为 null 或由两个不同的非负 token ID 组成的列表。[优化器和调度器字段](#模型训练优化器与评估)

## DPO

运行 triotune rl train --config config.yaml。训练和验证数据的每行包含一个共享提示词，以及 chosen 和 rejected 回复。

~~~yaml
algorithm: dpo
data:
  max_length: 1024
  prompt_key: messages
  add_eos_token: true
  chat_template_kwargs: {enable_thinking: false}
objective:
  beta: 0.1
reference:
  name: Qwen/Qwen3.5-4B
~~~

max_length 设为 null 可取消显式 token 上限。DPO 会拒绝超长的偏好对。objective.beta 为正值。省略 reference 时使用策略的基础模型。[偏好目标](../algorithms/dpo.md#reference-与偏好目标)

## Prompt OPD

准备提示词数据行并配置教师模型后，运行 triotune rl train --config config.yaml。[教师配置](#opd-教师配置)

~~~yaml
algorithm: opd
rollout:
  num_generations: 2
  max_completion_length: 512
  max_length: 2048
  prompt_key: messages
  add_generation_prompt: true
  chat_template_kwargs: {enable_thinking: false}
  stop: null
execution:
  max_concurrent_sampling: 16
  max_concurrent_scoring: 32
objective:
  kl_coef: 1.0
  discount_factor: 0.0
  importance_ratio_cap: 5.0
~~~

max_length 限制提示词与生成内容的 token 总数，也可设为 null。stop 可设为 null 或非空字符串列表。学生模型采样和教师模型评分分别使用各自的正整数并发上限。discount_factor 的范围为 [0, 1]。importance_ratio_cap 可设为正值，或设为 null 取消比率上限。[蒸馏目标](../algorithms/opd.md#teacher-与蒸馏目标)

## OPSD

OPSD 每行需要非空的 problem 和 solution 字段。student prompt 使用 problem。固定 teacher 的 prompt 可使用两个字段。teacher 默认使用相同基础模型的 step-0 权重。

~~~yaml
algorithm: opsd
model:
  name: Qwen/Qwen3.5-4B
training:
  batch_size: 2
  max_steps: 10
data:
  train_dataset: [examples/opsd/train.jsonl]
  valid_dataset: [examples/opsd/valid.jsonl]
problem_key: problem
solution_key: solution
student_prompt_template: "{problem}"
teacher_prompt_template: "{problem}\n参考答案：{solution}"
rollout:
  num_generations: 1
  max_completion_length: 512
  max_length: 2048
  temperature: 1.0
  top_p: 1.0
  top_k: -1
  stop: null
execution:
  max_concurrent_sampling: 16
  max_concurrent_scoring: 32
objective:
  kl_coef: 1.0
  loss_type: importance_sampling
  importance_ratio_cap: 5.0
teacher:
  weight_source: base_model
  fixed: true
reporting:
  report_to: null
~~~

`rollout.temperature`、`top_p` 和 `top_k` 配置 student 采样。`objective.loss_type` 可选 `importance_sampling` 或 `cispo`，importance ratio 上限只作用于 CISPO。源数据列名不同时，可通过 data.dataset_columns 做 source-to-target 映射，例如 `{question: problem, answer: solution}`。CLI 可用 OPSD 专属参数设置这些值，详见 [CLI 指南](./cli.md#opsd)。

当前 Trainer 要求固定 step-0 teacher。动态和 EMA teacher 字段会校验，但尚未执行。配置接受 `objective.token_stabilization` 和 student/teacher thinking 字段，但它们目前不会改变目标函数或渲染出的 prompt。[OPSD 算法说明](../algorithms/opsd.md)

## OPD 教师配置

配置单个教师时，指定 PyTRIO 模型 ID 和可选的检查点 URI。

~~~yaml
teacher:
  name: Qwen/Qwen3.8-27B
  model_path: null
~~~

配置多个教师时，用 teachers 列表替代 teacher。可用 teacher_groups 为各教师 ID 分配正权重。省略 teacher_groups 时，所有教师等权加入 default 组。

~~~yaml
teachers:
  - teacher_id: math
    model: Qwen/Qwen3.8-27B
    model_path: null
  - teacher_id: general
    model: Qwen/Qwen3.8-27B
    model_path: null
teacher_groups:
  - name: default
    teachers: {math: 1.0, general: 1.0}
  - name: math_only
    teachers: {math: 1.0}
~~~

| 训练方式 | 教师组选择 |
| --- | --- |
| Prompt OPD | 顶层 teacher_group_key 指定各提示词行中的教师组字段名，例如 teacher_group_key: route。默认字段名为 teacher_group。有 default 组或只配置了一组时，数据行可省略该字段。 |
| Agent OPD | 用顶层 teacher_group 为整次运行选择一个已配置的教师组。有 default 组或只配置了一组时可省略。 |

## Agent PPO 系列

运行 triotune agent train --config config.yaml，可使用任一 PPO 系列预设。配置 PPO 系列的共享字段，并添加下方 Agent 设置。[11 个 PPO 系列预设](#ppo-系列)

| 设置 | Agent PPO 系列 YAML 配置 |
| --- | --- |
| rollout.num_generations | 每个训练任务采集的 episode 数。 |
| 提示词处理和生成预算 | 为工作流设置 agent.prompt_key、agent.template_kwargs、agent.stop 和 agent.limits。 |
| 异步调度 | 在 agent 下设置 async_rollouts、rollout_prefetch_capacity 和 max_policy_staleness。异步采集时，允许滞后的策略版本数须大于或等于预取容量。保存完整检查点时最多支持一个预取槽位。 |
| 评分 | 设置 workflow.factory 和 workflow.settings。奖励由工作流提供。 |

~~~yaml
algorithm: grpo
rollout:
  num_generations: 4
agent:
  async_rollouts: true
  rollout_prefetch_capacity: 1
  max_policy_staleness: 1
~~~

## Agent OPD

加入共享训练配置、OPD 教师配置和 Agent 运行配置，再运行 triotune agent train --config config.yaml。[OPD 教师配置](#opd-教师配置) · [Agent 运行配置](#agent-运行配置)

~~~yaml
algorithm: opd
teacher_group: default
rollout:
  num_generations: 2
execution:
  max_concurrent_scoring: 32
objective:
  kl_coef: 1.0
  discount_factor: 0.0
  importance_ratio_cap: 5.0
~~~

Agent OPD 同步采集 episode。在 agent 下为工作流设置提示词渲染、停止条件、采样并发和 token 上限。CLI 接受 Prompt OPD 的完整 rollout 和 execution 配置。Agent 训练循环使用其中的 rollout.num_generations 和 execution.max_concurrent_scoring。[Prompt OPD](#prompt-opd)

## Agent 运行配置

Agent PPO 系列和 Agent OPD 都需要 workflow 和 agent。工厂接收 config、tokenizer 和 workflow.settings 中的关键字参数。下方 agent 字段对应内置工作流的配置接口。

~~~yaml
workflow:
  factory: examples.agent.calculator.agent:calculator_workflow
  settings: {}
agent:
  max_concurrency: 4
  on_system_failure: raise
  max_refill_batches: 8
  prompt_key: messages
  parser: strict_json
  renderer: token_append
  advertise_tools: false
  template_kwargs: {enable_thinking: false}
  stop: null
  log_path: null
  export_mode: concat
  min_usable_group_size: null
  shared_prefix_policy: deduplicate
  context_compaction: false
  compaction_keep_recent_interactions: 2
  compaction_summary_chars: 4096
  prefix_cache_size: 256
  async_rollouts: false
  rollout_prefetch_capacity: 1
  max_policy_staleness: 0
  limits:
    max_turns: 8
    max_tokens_per_turn: 256
    max_generated_tokens: 2048
    max_context_tokens: 8192
    sampling_timeout: 60
    tool_timeout: 10
    episode_timeout: 180
  retry:
    max_attempts: 1
    initial_delay: 0.1
    max_delay: 2.0
    multiplier: 2.0
    retry_tools: false
  evaluation:
    num_generations: null
    seed: 1729
    pass_ks: [1]
    temperature: 1.0
    top_p: 1.0
~~~

| 设置 | 取值 |
| --- | --- |
| parser、renderer | parser 可选 strict_json 或 json。renderer 可选 token_append 或 chat_template。 |
| on_system_failure、max_refill_batches | 失败处理方式可选 raise 或 drop_group。max_refill_batches 限制 Agent PPO 系列补采批次的次数。 |
| stop、log_path | stop 可设为 null、字符串、字符串列表或 token ID 列表。log_path 是可选的训练 JSONL 轨迹输出路径。 |
| export_mode、shared_prefix_policy | 导出模式可选 concat、individual 或 branch。共享前缀策略可选 deduplicate、repeat 或 weighted。 |
| min_usable_group_size、context_compaction、prefix_cache_size | 分别为最小可用组大小（正整数或 null，null 要求整组可用）、上下文压缩开关和缓存大小（0 表示关闭）。 |
| limits、retry | 超时和重试延迟以秒计。max_attempts 包含首次调用。retry_tools 适用于明确支持重试的工具。 |
| evaluation | 控制验证时每个任务的 episode 数、采样种子、pass@k 和采样分布。num_generations 为 null 时使用 rollout.num_generations。各 pass_ks 值均不得超过评估时的采样次数。 |
| async_rollouts、rollout_prefetch_capacity、max_policy_staleness | Agent PPO 系列的调度字段。Agent OPD 将 async_rollouts 保持为 false。 |

Agent 配方也可把训练器配置段放在顶层 trainer 映射中。每个配置段在文件中只写一次。

## 独立命令

以下配置适用于 triotune infer、triotune eval 和 triotune agent probe。[推理与评测示例](../guides/training-and-evaluation.md)

| 配置段 | YAML 字段与取值 |
| --- | --- |
| model | 必填 base_model。source 为 base 或 checkpoint，可根据是否设置 checkpoint 推断。checkpoint 接受 trio:// sampler URI。model.name 是 base_model 的别名。 |
| dataset | 数据源字符串，或包含 source 等字段的结构化映射。评测需要显式指定 split，benchmark 已指定时可省略。[结构化数据源字段](#数据集来源) |
| dataset_info | 注册表文件路径或路径列表。 |
| task_type | infer 和 eval 可选 text 或 agent。Agent probe 自动选择 agent。 |
| sampling | temperature、top_p、seed。文本任务还可设置 num_generations、max_tokens 和 chat_template_kwargs。 |
| workflow、agent、episodes_per_task | Agent 任务配置工作流、Agent 运行字段和每个任务的 episode 数。生成设置写在 agent.limits 和 agent.template_kwargs。独立 Agent 命令省略训练调度及训练轨迹路径。[Agent 运行配置](#agent-运行配置) |
| output_dir、omit_fields | 输出目录和从预测结果中省略的字段列表。 |
| infer | 单条文本输入用 prompt，批量输入用 dataset。output 可指定预测 JSONL 路径或用 "-" 写到标准输出，也可改用 output_dir 保存运行产物。 |
| eval | benchmark 支持 31 个文本基准：gsm8k、mmlu、cmath、mgsm、math_qa、ceval、cmmlu、arc、boolq、gsm_symbolic、mmlu_pro、truthful_qa、math_500、competition_math、gsm8k_indic、svamp、asdiv、tabmwp、sciq、hellaswag、winogrande、piqa、commonsense_qa、race、logi_qa、drop、bbh、trivia_qa、ifeval、humaneval 和 mbpp；另支持 Agent WebShop 的 webshop。benchmark 可为列表；benchmark_args 可按项设置 subsets、few_shot、max_examples、hub、revision 和受限 loader_options。continue_on_error 只适用于多项文本评测。通用文本评测的 evaluation.evaluator 可选 exact_match、gsm8k 或 module:callable，还可设置 evaluation.reference_key 和 evaluation.settings。Agent 由工作流评分。可选依赖和运行要求见[基准评测数据集](../guides/evaluation.md)。 |
| agent probe | live 默认为 false，此时检查 tokenizer，可用 tokenizer 覆盖其 ID 或目录。开启 live 时配置 dataset 和 workflow，并将 limit 设为 1 至 10。 |

独立命令也可用 agent.evaluation 下的 temperature、top_p、seed 和 num_generations 分别作为 sampling.temperature、sampling.top_p、sampling.seed 和 episodes_per_task 的后备值。

## 兼容字段

| 适用范围 | 兼容的 YAML 写法 |
| --- | --- |
| 所有训练方式 | 顶层 train_dataset 和 valid_dataset 分别接受一个结构化数据源。新配方可使用 data 下的对应字段。数据源内的 path 和 max_examples 分别是 source 和 sample 的别名。 |
| 所有训练方式 | optimizer.lr 是 optimizer.learning_rate 的别名。reporting.logging_step 是 reporting.logging_steps 的别名。 |
| RL 和 Agent 训练 | reporting.report_to 也接受 none，表示关闭指标上报。 |
| 所有训练方式 | 旧版顶层字段 batch_size、max_steps、seed、learning_rate、beta1、beta2、eps、weight_decay、grad_clip_norm 和 save_every 映射到 training、optimizer 和 checkpoint。eval_steps、eval_before_train、eval_after_train、eval_batch_size、eval_max_batches 映射到 evaluation。report_to、project、workspace、tags、run_name、log_dir、logging_steps、logging_step 和 record_histograms 映射到 reporting。 |
| SFT、DPO 和 OPD | data、execution、rollout 或 objective 下的算法专属字段，也可以用同名字段写在顶层。 |
| PPO 系列 | actor 的标量字段以及 rollout 下的 num_generations、max_tokens、temperature、top_p、prompt_key 和 chat_template_kwargs 可写在顶层。旧版 critic 字段为 use_critic、critic_lora_rank、critic_learning_rate、critic_token_ids、critic_value_scale、critic_value_bias、critic_eps_clip、critic_n_minibatches 和 critic_update_epochs。 |

## Python 配置

用 PPOConfig.for_algorithm("grpo", ...) 应用预设并覆盖指定字段，也可用 PPOConfig(...) 显式填写各模块设置。SFTConfig、DPOConfig、OPDConfig 和 OPSDConfig 使用上文对应的配置段。Python 配方还可传入 PPO 算法计划等运行时对象。[配置类定义](../../../triotune/api/cli_args.py)
