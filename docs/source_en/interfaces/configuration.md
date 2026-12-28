# Configuration guide

[中文](../../source_cn/interfaces/configuration.md) · [Documentation index](../index.md)

Pass a YAML file with --config. Start with the [shared training settings](#shared-training-settings), then add the sections for your algorithm. The YAML blocks show example values. When two blocks use the same section, such as data, put their keys under one section in your file. Omit keys you want Triotune to fill in.

| Training mode | Command | YAML sections |
| --- | --- | --- |
| Supervised fine-tuning | triotune sft | [SFT](#sft) |
| PPO, GRPO, Dr.GRPO, LitePPO, RLOO, REINFORCE, REINFORCE Baseline, GSPO, SAPO, CISPO, DAPO | triotune rl train | [PPO-family](#ppo-family) and reward |
| DPO | triotune rl train | [DPO](#dpo) |
| Prompt OPD | triotune rl train | [Prompt OPD](#prompt-opd) and [OPD teachers](#opd-teachers) |
| OPSD | triotune rl train | [OPSD](#opsd) |
| Agent PPO-family | triotune agent train | [Agent PPO-family](#agent-ppo-family) and [Agent runtime](#agent-runtime) |
| Agent OPD | triotune agent train | [Agent OPD](#agent-opd), [OPD teachers](#opd-teachers), and [Agent runtime](#agent-runtime) |

[Inference, evaluation, and Agent probe](#standalone-commands) have their own YAML settings. [CLI flags](./cli.md)

## Image input

SFT automatically detects image, image_url, and image-bearing model_input content. Omit media.enabled for automatic selection; set it to false to disable images. Remote images require data.media.allow_remote to be true. Relative paths use the data file directory, while in-memory rows require an absolute path or base_dir. Config previews do not read images or load processors.

## Override order

For RL, Agent, and standalone commands, values from the file are applied first, then repeated --set SECTION.KEY=VALUE overrides in order, then explicit CLI flags. SFT accepts YAML or JSON and applies explicit CLI flags after the file.

For RL and Agent training, set the top-level algorithm to a name such as grpo, dpo, opd, or opsd. A mapping such as algorithm: {name: grpo} also works. The default is grpo. Use --print-config to preview settings before loading training data or starting a service client.

Dataset paths in the file are resolved relative to the file's directory when identified as local sources. Use ./ for local paths that might look like Hub IDs. Output paths in configuration files are also relative to the file's directory. Relative CLI arguments use the current working directory. SFT previously resolved YAML output paths from the working directory; after upgrading, check output.output_dir and adjust it or use an absolute path. --print-config shows resolved output and checkpoint paths.

When training allocates a run directory, --print-config shows the directory rule. An explicit output_dir creates a version directory per run by default. Eval and infer show absolute output paths; infer uses - for standard output.

## Service capabilities and request limits

After creating a service client, TrioTune queries PyTRIO's `get_server_capabilities()` for the current workspace's model visibility, training/sampling availability, context, and published limits, and caches the result briefly. It rejects an operation early only when the service explicitly reports it unavailable. An unlisted model, empty field, denied or unsupported query, and transient query failure remain unknown so PyTRIO's final validation and structured errors stay authoritative. Custom model IDs do not depend on a local model-name table.

The `num_generations`/`num_samples` limit is 32 candidates per prompt; 32 is accepted. Infer, evaluation, PPO/OPD/OPSD rollouts, and Agent sampling share this check. Request bytes are considered per actual request, separately from the per-prompt candidate cap. Generation budgets use the rendered prompt length and available context; Agent requests recompute the budget on every turn. When the service omits length data, TrioTune does not guess a context value and keeps SDK/service validation as the final check.

LoRA rank must be a positive integer. The versioned deployment manifest currently has exact-ID limits for `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-4B:peft:256k`, `Qwen/Qwen3.8-27B` (128), and `qwen4-35b-a3b` (64). Other and customized IDs are not assigned a rank limit from their names; server rejection details are preserved. The service-wide active-run capacity does not become TrioTune's default local concurrency.

## Save and preview a recipe

Save this as sft-demo.yaml in the repository root after creating the training and validation JSONL files. [Create the sample files](../guides/datasets.md#train-on-your-own-data)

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

The preview shows optimizer.learning_rate as 0.00005 and training.max_steps as 1. Drop --print-config to start training.

## Shared training settings

### Model, training, optimizer, and evaluation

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

| Settings | Values |
| --- | --- |
| model.name, model.lora_rank | PyTRIO base model ID and positive LoRA rank. |
| model.trust_remote_code | `true` allows custom tokenizer code; `false` explicitly rejects it. Default `null` keeps SDK behavior. Applies to SFT, DPO, OPD, OPSD, every PPO preset and Agent training, including references, teachers and the built-in critic. |
| training.batch_size | Sequences for SFT, pairs for DPO, prompts for text RL, and tasks for Agent training. |
| training.epochs | Complete passes over training data, as a positive integer or null, defaulting to null. Re-iterable sources are supported even when they have no length or index access. Each pass ends at EOF and keeps its own short tail batch. When set, epochs takes precedence over max_steps. |
| training.max_steps, training.seed | Positive total update target or null. Without epochs, re-iterable sources restart at EOF until the total update target. A one-shot iterator can meet the target within its first pass, then training reports an error if it reaches EOF early. With both targets null, training consumes one pass from any iterable. Unknown-length sources with linear or cosine schedules require explicit `scheduler.total_steps`. A seed is a nonnegative integer or null. |
| optimizer.scheduler.type | constant, linear, or cosine. |
| optimizer.scheduler.warmup_steps, total_steps, min_lr | Warmup and total count optimizer updates. Null total_steps infers the horizon from the training plan. Linear and cosine require a positive explicit min_lr if supplied and at least one update after warmup. |
| evaluation.steps, before_train, after_train | Periodic interval in trainer updates, with 0 disabling periodic evaluation. Boolean switches control the initial and final validation runs. |
| evaluation.batch_size, max_batches | Positive integers or null. Null uses the training batch size and no batch cap, respectively. |

Unknown-length iterable sources can train for multiple epochs, but complete checkpoints currently require a sized, random-access dataset to verify data identity and restore the row cursor. Do not configure local full-state resume for these sources. Linear and cosine schedules also need an explicit total update horizon. Agent PPO supports synchronous or single-slot rollout for unknown-length sources. Multi-slot overlap requires known data boundaries.

`max_steps` counts completed training steps; one PPO step may perform multiple actor / critic optimizer updates. Raw rows consumed by filtering, refill, and empty batches count toward the epoch cursor, and each tail stays in its own epoch. At EOF, multi-slot Agent PPO continues with the next pass whenever steps remain and data can be replayed, even when the target does not exceed the theoretical batches per epoch. PPO / Agent PPO stop with an error if a whole pass yields no update, preventing endless replay. Early EOF on a one-shot source reports both the requested and completed steps.

### Dataset sources

This example uses GSM8K question and answer rows for SFT. Set source, format, and columns to match the rows your trainer needs.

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

| Settings | Values |
| --- | --- |
| data.train_dataset, valid_dataset, test_dataset | A path, Hub ID, registered alias, structured source as above, or a list mixing these forms. Scheduled training evaluation uses the validation split. |
| Source hub, subset, split, revision | hub can be huggingface, modelscope, local, or null for automatic provider selection. subset, split, and revision select the dataset configuration and version. |
| Source sample, shuffle, seed | Positive row limit or null, boolean shuffling switch, and nonnegative seed or null. |
| Source format | auto, native, messages, openai, sharegpt, alpaca, response, query_response, prompt_completion, preference, prompt, text, pretokenized, or a registered converter. Use native for custom Agent task rows when automatic detection cannot identify their format. |
| Source columns, loader_options | Map original column names to normalized names. Map provider-specific options under loader_options. |
| data.dataset_info, dataset_plugins | One file path or a list of registry and plugin paths, respectively. |
| data.default_hub | huggingface or modelscope. An hf:: or ms:: source prefix selects its provider explicitly. |
| data.split_dataset_ratio | Fraction in [0, 1) to reserve for validation. Use 0 when providing valid_dataset. |
| data.dataset_seed, dataset_strict, dataset_columns | Fallback data seed when training.seed is null, strict row validation switch, and column map shared by all sources. |

[Dataset formats, source syntax, and registry](../guides/datasets.md)

### Checkpoints, reporting, and output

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

| Settings | Values |
| --- | --- |
| checkpoint.save_every, state_dir | Periodic training checkpoint interval in updates, with 0 disabling periodic saves. Set state_dir to save local runtime manifests. |
| checkpoint.resume_from | Local runtime manifest or trio:// Train URI. Agent training requires a local manifest. |
| checkpoint.weights_from | trio:// sampler-weight URI for a fresh optimizer and data cursor. Choose at most one of weights_from and resume_from. |
| checkpoint.display_name, description | Legacy per-field defaults for the session, Train and sampler only. Explicit resource values take precedence. |
| checkpoint.sampler | Set enabled to true to export sampler weights. save_every: 0 exports only at successful completion. ttl_seconds is positive seconds or null for service-managed retention. |
| pytrio.service_session.display_name, description | Labels for the PyTRIO service session. The session has no custom default name. |
| pytrio.training_run.display_name, description | Labels for the parent training run shown on the PyTRIO weights page. |
| pytrio.train_checkpoint.display_name, description | Labels for Train checkpoints saved with optimizer state. The name supports `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| pytrio.sampler_weights.display_name, description | Labels for exported sampler weights used for inference. The name supports `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| reporting.report_to | swanlab, tensorboard, wandb, or null. W&B requires `triotune[wandb]`; workspace maps to the W&B entity. |
| reporting.logging_steps, record_histograms | Positive logging interval and a boolean histogram switch. SFT records histograms with TensorBoard or W&B. |
| output.output_dir | Optional experiment parent; each run gets a separate version directory. Without it, artifacts go under output/<algorithm>/<run-id> in the working directory. TRIOTUNE_OUTPUT_DIR can set the default root. |
| output.add_version | Defaults to true for output_dir and standalone state_dir. Set false to use exact paths. |
| output.enabled, save_config, save_result, save_train_log | Boolean switches for the output directory and individual artifacts. |

### PyTRIO resource names

Each resource accepts its own `display_name` and `description`. Setting metadata or using `checkpoint.weights_from` requires PyTRIO 0.2.12 or newer. A `null` field falls back to a legacy value if applicable, then the SDK default. Blank strings are invalid. Metadata text is limited to 200 characters for names and 512 for descriptions when sent to PyTRIO. Train and sampler names are expanded from their templates before those limits are applied.

Versions are compared according to PEP 440: for example, `0.2.13.dev0` is newer than `0.2.12`, while `0.2.12.dev1` is older. Verify that a prerelease SDK provides the required interfaces before using it.

| Section | Console resource and SDK operation | Default naming |
| --- | --- | --- |
| `pytrio.service_session` | `session_…` in the session list, created by `ServiceClient` | PyTRIO assigns the name |
| `pytrio.training_run` | Parent `run_…` on the weights page, created on fresh runs, weights initialization and optimizer resume | PyTRIO assigns the name |
| `pytrio.train_checkpoint` | Train entry from `save_state` | `sft-trainer-step-00000002` |
| `pytrio.sampler_weights` | Sampler entry from `save_weights_for_sampler` | `sft-sampler-step-00000002` |

Before sending metadata to PyTRIO, Triotune keeps the first 200 characters of `display_name` and the first 512 of `description`. Training continues when text is longer. Weight names are truncated after template expansion. Put the step near the start of long names to keep labels distinct. Configuration files and previews retain the original text.

Only Train and sampler display names support templates. `{algorithm}` identifies the algorithm, such as `grpo`, `gigpo` or `reinforce-baseline`. Directly constructed `PPOConfig` instances default to `ppo` unless you set `algorithm_name`. `{component}` is `actor` or `critic`. Use `{step:08d}` to pad the global step to eight digits. `{phase}` is `step` for periodic, manual and pause saves and `final` for a separate save at completion. Descriptions keep literal placeholders.

For example, `"{algorithm}-{component}-{step:08d}"` produces `grpo-actor-00000002` or `ppo-critic-00000002`. The PPO family keeps the internal prefixes `ppo` and `ppo-critic` so existing resume URI rules still apply.

Agent and GiGPO examples with a `trainer` wrapper use `trainer.pytrio`. The direct SDK scripts in `tests/recipes` (`sft_huanhuan.py`, `dpo_rlhf.py`, `grpo_gsm8k.py`, `grpo_sudoku.py` and `opd_async.py`) read the top-level `pytrio` section with `--pytrio-config FILE` and keep their own save schedules.

[Weight exports and training state](../guides/checkpoint-resume.md)

## SFT

Add these keys to the shared training settings and run triotune sft --config config.yaml.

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

Set max_length to null to remove the explicit token cap. completion_only_loss takes true, false, or null for dataset-dependent behavior. assistant_only_loss uses the assistant token mask from the chat template. execution.max_in_flight caps outstanding batches. [Supervision and data formats](../algorithms/sft.md)

## PPO-family

Set algorithm to one of the 11 preset names below. Every preset takes the same model, data, rollout, actor, critic, and reference sections. Explicit settings override preset values. [PPO-family algorithms](../algorithms/ppo-family.md)

| algorithm | Preset settings |
| --- | --- |
| ppo | critic.enabled: true, actor.reward_norm: null |
| grpo | Group mean and group standard deviation for reward normalization |
| drgrpo | Group mean, no standard deviation |
| liteppo | Group mean, batch standard deviation |
| rloo | Leave-one-out group mean, no standard deviation |
| reinforce | actor.reward_norm: null |
| reinforce_baseline | Group mean, no standard deviation |
| gspo | actor.importance_sampling_level: sequence |
| sapo | actor.loss_type: sapo |
| cispo | actor.loss_type: cispo, eps_clip: 1.0, eps_clip_higher: 4.0 |
| dapo | actor.dynamic_sampling: true, eps_clip: 0.2, eps_clip_higher: 0.28, overlong_tokens: 128 |

All presets other than ppo disable the critic by default. Where a preset leaves reward normalization unchanged, it uses group mean and group standard deviation.

### Rollout and reward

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

- The text PPO-family CLI requires reward.factory. Use module:callable for a factory that accepts the keyword arguments in reward.settings and returns a reward function. [Reward factory example](../tutorials/grpo-gsm8k.md#prepare-data)
- Training requires temperature and top_p to be 1.0. For asynchronous text rollouts, set async_rollouts to true and use 1 for both rollout_prefetch_capacity and max_policy_staleness. Omit async_rollouts or set it to null to inherit a saved schedule when resuming.
- Omit reference to reuse the policy's base model for KL scoring. The optional top-level algorithm_name sets the artifact label. algorithm selects the preset.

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

| Settings | Values |
| --- | --- |
| reward_norm, adv_norm | Each takes null or the normalization mapping shown under adv_norm. mean_level and std_level each take batch, group, or null. |
| discount, gae_lambda, gae_timestep_unit | Coefficients in [0, 1]. Timestep unit accepts token, turn, or trajectory. |
| kl_estimator, kl_ctl, reference_kl_coef | Estimator accepts k1, k2, or k3. Enable either KL coefficient by setting it above zero. Independent reference KL requires the custom backend. |
| loss_type, importance_sampling_level | Loss accepts ppo, sapo, or cispo. Ratios are token or sequence. CISPO requires token ratios and eps_clip_higher. SAPO requires use_decoupled_loss: false. |
| loss_aggregation, loss_aggregation_divisor | token_mean, seq_mean, prompt_mean, or constant. Set a positive divisor for constant. |
| loss_backend | custom or native. Native supports ordinary token-level PPO clipping and token_mean reduction. |
| rejection_lower, rejection_upper | Positive bounds or null. A bound requires use_decoupled_loss: true. Async rollouts require at least one bound for decoupled loss or recompute_logprob: false for the ordinary loss. |
| dynamic_sampling, max_empty_batches | Dynamic sampling requires at least two generations. max_empty_batches caps attempts to form an informative batch. |
| overlong_tokens, overlong_penalty_factor | Set a token window at or below rollout.max_tokens and a nonnegative penalty multiplier. |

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

critic.optimizer accepts all [optimizer and scheduler keys](#model-training-optimizer-and-evaluation). Omit critic.optimizer to inherit the actor optimizer settings. actor.ppo_n_minibatches controls the comparison-group partitions shared by both components. The compatibility field critic.n_minibatches defaults to null; an explicit value must equal actor.ppo_n_minibatches. Set token_ids to null or a list of two distinct nonnegative token IDs.

## DPO

Use triotune rl train --config config.yaml. Training and validation rows supply a shared prompt and chosen and rejected completions.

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

Set max_length to null to remove the explicit token cap. DPO rejects overlong pairs. objective.beta is positive. Omit reference to use the policy's base model. [Preference objective](../algorithms/dpo.md#reference-and-preference-objective)

## Prompt OPD

Use triotune rl train --config config.yaml with prompt rows and a [teacher configuration](#opd-teachers).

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

max_length caps the prompt plus generated tokens and accepts null. stop accepts null or a nonempty list of strings. Positive concurrency limits control student generation and teacher scoring independently. discount_factor is in [0, 1]. Set importance_ratio_cap to a positive value or null for uncapped ratios. [Distillation objective](../algorithms/opd.md#teacher-and-distillation)

## OPSD

OPSD rows need nonempty problem and solution fields. The student prompt uses the problem. The fixed teacher prompt can use both fields. The teacher defaults to the same base model at step zero.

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
teacher_prompt_template: "{problem}\nReference solution: {solution}"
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

`rollout.temperature`, `top_p`, and `top_k` configure student sampling. `objective.loss_type` accepts `importance_sampling` or `cispo`. The ratio cap applies to CISPO. Set data.dataset_columns as a source-to-target mapping when source rows use other names, for example `{question: problem, answer: solution}`. The CLI exposes these values as OPSD-specific options; see the [CLI guide](./cli.md#opsd).

The current Trainer requires a fixed step-zero teacher. Dynamic and EMA teacher fields are validated but not executed. `objective.token_stabilization` and the student/teacher thinking flags are accepted by configuration, but do not currently change the objective or rendered prompts. [OPSD algorithm](../algorithms/opsd.md)

## OPD teachers

Set one teacher with its PyTRIO model ID and optional checkpoint URI.

~~~yaml
teacher:
  name: Qwen/Qwen3.8-27B
  model_path: null
~~~

For multiple teachers, use a teachers sequence in place of teacher. teacher_groups optionally assigns positive weights to teacher IDs. Omitting teacher_groups puts all teachers in the default group with equal weight.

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

| Training mode | Group selection |
| --- | --- |
| Prompt OPD | Set the top-level teacher_group_key to the field in each prompt row that names its group, for example teacher_group_key: route. The default field name is teacher_group. Rows can omit the field when a default group or a single group is available. |
| Agent OPD | Set the top-level teacher_group to one configured group for the run. You can omit it if a group is named default or only one group is configured. |

## Agent PPO-family

Use triotune agent train --config config.yaml with any of the [11 PPO-family presets](#ppo-family). Use the shared PPO-family sections and the Agent settings below.

| Setting | Agent PPO-family YAML |
| --- | --- |
| rollout.num_generations | Episodes per training task. |
| Prompt handling and generation budgets | Set agent.prompt_key, agent.template_kwargs, agent.stop, and agent.limits for the workflow. |
| Asynchronous scheduling | Put async_rollouts, rollout_prefetch_capacity, and max_policy_staleness under agent. Set staleness at least as high as capacity for async collection. Complete checkpoints support at most one prefetch slot. |
| Scoring | Set workflow.factory and workflow.settings. The workflow supplies the reward. |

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

Use triotune agent train --config config.yaml with the shared training sections, an [OPD teacher configuration](#opd-teachers), and the [Agent runtime](#agent-runtime).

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

Agent OPD collects episodes synchronously. Set prompt rendering, stop conditions, sampling concurrency, and token limits under agent for the workflow. The CLI accepts the full [Prompt OPD](#prompt-opd) rollout and execution schema. The Agent loop uses rollout.num_generations and execution.max_concurrent_scoring from those sections.

## Agent runtime

Add workflow and agent for Agent PPO-family or Agent OPD. The factory receives config and tokenizer plus the keyword arguments in workflow.settings. The agent settings below match the built-in workflow configuration API.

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

| Settings | Values |
| --- | --- |
| parser, renderer | parser accepts strict_json or json. renderer accepts token_append or chat_template. |
| on_system_failure, max_refill_batches | raise or drop_group. max_refill_batches caps Agent PPO-family refill attempts. |
| stop, log_path | Stop accepts null, a string, a list of strings, or a list of token IDs. log_path is an optional JSONL trace path for training. |
| export_mode, shared_prefix_policy | concat, individual, or branch. Shared-prefix policy is deduplicate, repeat, or weighted. |
| min_usable_group_size, context_compaction, prefix_cache_size | A positive acceptance threshold or null to require the full group, a boolean compaction switch, and a cache size with 0 disabling the cache. |
| limits, retry | Timeouts and retry delays are in seconds. max_attempts includes the first call. retry_tools applies to tools that opt in to retries. |
| evaluation | Controls episodes per task, sampling seed, pass@k, and sampling distribution for validation. Null num_generations uses rollout.num_generations. Each pass_ks value must fit the evaluation generation count. |
| async_rollouts, rollout_prefetch_capacity, max_policy_staleness | Scheduling controls for Agent PPO-family. Keep async_rollouts false for Agent OPD. |

Agent recipes may also place their trainer sections under a top-level trainer mapping. Give each section only one location in the file.

## Standalone commands

These settings apply to triotune infer, triotune eval, and triotune agent probe. [Inference and evaluation examples](../guides/training-and-evaluation.md)

| Section | YAML keys and values |
| --- | --- |
| model | base_model is required. source is base or checkpoint, inferred from whether checkpoint is set. checkpoint takes a trio:// sampler URI. model.name is an alias for base_model. |
| dataset | A source string or a mapping with source and the [same structured keys as training](#dataset-sources). Evaluation requires an explicit split unless supplied by the benchmark. |
| dataset_info | Registry file path or list of paths. |
| task_type | text or agent for infer and eval. Agent probe selects agent automatically. |
| sampling | temperature, top_p, seed. For text runs also set num_generations, max_tokens, and chat_template_kwargs. |
| workflow, agent, episodes_per_task | For Agent runs, set the workflow and [Agent runtime](#agent-runtime) fields and the number of episodes per task. Use agent.limits and agent.template_kwargs for generation. Omit training schedules and the training trace path for standalone Agent runs. |
| output_dir, omit_fields | Output directory and list of fields to omit from predictions. |
| infer | Use prompt for a single text input or dataset for batch input. Use output for a predictions JSONL path or "-" for stdout, or set output_dir for run artifacts. |
| eval | benchmark accepts 31 text benchmarks: gsm8k, mmlu, cmath, mgsm, math_qa, ceval, cmmlu, arc, boolq, gsm_symbolic, mmlu_pro, truthful_qa, math_500, competition_math, gsm8k_indic, svamp, asdiv, tabmwp, sciq, hellaswag, winogrande, piqa, commonsense_qa, race, logi_qa, drop, bbh, trivia_qa, ifeval, humaneval, and mbpp. It also accepts webshop for Agent tasks. benchmark may be a list. Set per-item subsets, few_shot, max_examples, hub, revision, and restricted loader_options in benchmark_args. continue_on_error applies only to multi-item text evaluations. For generic text scoring, set evaluation.evaluator to exact_match, gsm8k, or module:callable, with optional evaluation.reference_key and evaluation.settings. Agent scoring comes from the workflow. See the [benchmark dataset guide](../guides/evaluation.md) for optional dependencies and runtime requirements. |
| agent probe | live defaults to false for a tokenizer check. tokenizer overrides the ID or directory for that check. For live: true, set dataset and workflow, and choose a limit from 1 through 10. |

Standalone recipes can also use agent.evaluation.temperature, top_p, seed, and num_generations as fallbacks for sampling.temperature, sampling.top_p, sampling.seed, and episodes_per_task, respectively.

## Compatibility keys

| Applies to | Accepted YAML forms |
| --- | --- |
| All training | Top-level train_dataset and valid_dataset accept one structured source each. Use the matching data section for new recipes. Within a source, path is an alias for source and max_examples is an alias for sample. |
| All training | optimizer.lr aliases optimizer.learning_rate. reporting.logging_step aliases reporting.logging_steps. |
| RL and Agent training | reporting.report_to also accepts none for disabled reporting. |
| All training | Older flat keys batch_size, max_steps, seed, learning_rate, beta1, beta2, eps, weight_decay, grad_clip_norm, and save_every map to training, optimizer, and checkpoint. Flat eval_steps, eval_before_train, eval_after_train, eval_batch_size, and eval_max_batches map to evaluation. Flat report_to, project, workspace, tags, run_name, log_dir, logging_steps, logging_step, and record_histograms map to reporting. |
| SFT, DPO, and OPD | The algorithm-specific fields can also be supplied at the root under the same names as their data, execution, rollout, or objective keys. |
| PPO-family | Actor scalar keys and the rollout keys num_generations, max_tokens, temperature, top_p, prompt_key, and chat_template_kwargs also have flat forms. Older critic keys are use_critic, critic_lora_rank, critic_learning_rate, critic_token_ids, critic_value_scale, critic_value_bias, critic_eps_clip, critic_n_minibatches, and critic_update_epochs. |

## Python configuration

Use PPOConfig.for_algorithm("grpo", ...) to apply a preset and override selected fields, or construct PPOConfig(...) with explicit module settings. SFTConfig, DPOConfig, OPDConfig, and OPSDConfig use their corresponding sections above. Python recipes can also pass runtime objects such as a PPO algorithm plan. [Configuration classes](../../../triotune/api/cli_args.py)
