# Triotune CLI Guide

[中文](../../source_cn/interfaces/cli.md)
[Documentation index](../index.md)

Use this page to look up command flags. If you are starting from an empty directory, first [create and train on sample data](../guides/datasets.md#train-on-your-own-data), then [preview configuration overrides](./configuration.md#save-and-preview-a-recipe) or [run a text evaluation](../guides/training-and-evaluation.md#text-evaluation).

Add `--help` to a command to see the options available in your installed version.

- triotune – Show available subcommands and global options.
- triotune sft – Run supervised fine-tuning on a model.
- triotune rl train – Train text models with one of 14 algorithms selected using --algorithm, including 11 PPO-family algorithms (ppo, grpo, drgrpo, liteppo, rloo, reinforce, reinforce_baseline, gspo, sapo, cispo, dapo), DPO (dpo), Prompt OPD (opd), and OPSD (opsd).
- triotune agent train – Train a model with an Agent workflow and use --algorithm to choose from 12 algorithms, including the 11 PPO-family algorithms listed above and synchronous Agent OPD (opd).
- triotune agent probe – Inspect the tokenizer and chat template or run a live Agent workflow probe.
- triotune eval – Evaluate text generation results or Agent episodes scored by the workflow.
- triotune infer – Generate text or run unscored Agent episodes.
- triotune weights – Download, merge, convert, and publish model weights.

## Contents

- [Command overview](#command-overview)
- [Configuration and overrides](#configuration-and-overrides)
- [SFT](#sft-supervised-fine-tuning)
- [PPO-family, DPO, OPD, and OPSD training](#rl-train-ppo-family-dpo-opd-and-opsd)
- [AgentRL training](#agent-train-agentrl-training)
- [Tokenizer and workflow probe](#agent-probe-tokenizer-and-workflow-diagnostics)
- [Inference](#infer-text-generation-and-unscored-agent-runs)
- [Evaluation](#eval-text-and-agent-evaluation)
- [Model weights](#model-weights)
- [Data and output notes](#data-checkpoints-and-output-notes)
- [Related guides](#related-documentation)

Use uv run triotune ... to run with the repository's locked environment. If the distribution is installed, you can invoke triotune directly.

## Command overview

| Command | Purpose |
| --- | --- |
| triotune sft | Supervised fine-tuning with YAML/JSON configuration and explicit CLI overrides. |
| triotune rl train | PPO-family, DPO, prompt OPD, or OPSD training. |
| triotune agent train | Agent workflow training with PPO-family or synchronous Agent OPD. |
| triotune agent probe | Inspect a tokenizer/template, or explicitly run a live probe on at most 10 tasks. |
| triotune infer | Generate text or run unscored Agent episodes. |
| triotune eval | Evaluate text generation or Agent episodes scored by a workflow. |
| triotune weights | Download PyTRIO checkpoints, merge full models, export PEFT adapters, or publish to Hugging Face or ModelScope. [Subcommands and options](#model-weights) |

The root options --version and --debug show the version and enable tracebacks for command failures. Each command's --help lists its available options. Training options vary by algorithm. Select the algorithm before requesting algorithm-specific help, for example: triotune rl train --algorithm dpo --help. Agent training does not support DPO.

## Configuration and overrides

rl train, agent train, eval, infer, and agent probe support --config, repeatable --set SECTION.KEY=VALUE overrides, and explicit CLI options. Precedence is: configuration file, --set values in order, then explicit CLI options. Values passed to --set use YAML syntax; write booleans as true/false and lists or mappings as YAML:

```bash
triotune rl train --config train.yaml \
  --set training.max_steps=100 \
  --set rollout.async_rollouts=true \
  --learning-rate 0.00002
```

Omitted CLI options do not override values from the configuration file. --print-config prints the effective configuration and exits before initializing a training client, sampling client, dataset download, or Agent environment. Use it to inspect option routing.

Training and standalone policy commands resolve local dataset, output, and related paths relative to the configuration file. Use plain Hub IDs for Hub datasets. Use --set to change individual nested fields. For multiple dataset sources, set the list in YAML or repeat the dataset flags.

SFT has its own configuration interface and does not accept the generic --set option. With SFT YAML/JSON, omitted CLI options preserve configuration values, and supplied CLI options override their matching values.

## sft: supervised fine-tuning

### Common usage

```bash
# Use a configuration file
triotune sft --config examples/sft/gsm8k_sft_args.yaml

# Override selected configuration values
triotune sft --config train.yaml --learning-rate 5e-5 --max-steps 200

# Set the experiment project, workspace, and tags
triotune sft --base-model Qwen/Qwen3.5-4B --train-dataset ./train.jsonl \
  --report-to swanlab --project cli-smoke --workspace my-team --tag smoke --tag baseline

# Run three complete passes. epochs takes precedence over max-steps.
triotune sft --config train.yaml --epochs 3
triotune rl train --config train.yaml --epochs 3
triotune agent train --config train.yaml --epochs 3

# Specify a model and one or more datasets
triotune sft --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/train.jsonl \
  --train-dataset openai/gsm8k:main#500 \
  --lora-rank 8

# Preview configuration and write the final result as JSON
triotune sft --config train.yaml --print-config
triotune sft --config train.yaml --output-format json --result-path output/result.json
```

### Options

| Option | Description |
| --- | --- |
| --config | YAML or JSON configuration file. |
| --base-model, --lora-rank | PyTRIO base model ID and LoRA rank. |
| --trust-remote-code | true/false controls custom tokenizer code for all training algorithms, infer, eval and agent probe. Omit to keep SDK behavior. |
| --train-dataset, --valid-dataset, --test-dataset | Training, validation, and test sources. Repeat to load multiple sources. A training source is required. See the [dataset guide](../guides/datasets.md) for source syntax and registries. |
| --train-dataset-split, --valid-dataset-split | Override the split for every CLI source in the corresponding role. This does not create validation data. |
| --train-shuffle, --valid-shuffle | Accept true or false. |
| --dataset-info, --dataset-plugin | Repeatable registry and dataset plugin paths. |
| --default-hub | Default provider for unprefixed Hub sources: huggingface or modelscope. The ms:: prefix explicitly selects ModelScope. |
| --split-dataset-ratio | Fraction of training data reserved for validation when no validation source is supplied. |
| --dataset-seed, --dataset-strict, --dataset-columns | Dataset shuffle seed, strict format validation, and column mapping. The column mapping is a JSON object from source column to target column. |
| --batch-size, --epochs, --max-steps, --seed, --learning-rate | Batch size, complete dataset passes, optimizer update limit, random seed, and learning rate. `--epochs` takes precedence over `--max-steps`. Without epochs, a replayable, sized dataset cycles until max steps. |
| --adam-beta1, --adam-beta2, --adam-eps, --weight-decay, --grad-clip-norm | AdamW and gradient clipping settings. |
| --lr-scheduler, --warmup-steps | Learning-rate schedule (constant, linear, or cosine) and warmup update count. |
| --max-length, --completion-only-loss, --assistant-only-loss, --add-eos-token | Sequence truncation, supervision masks, and EOS behavior. Truncation must leave at least one supervised token. |
| --max-in-flight | Maximum number of queued batches; this does not mean concurrent optimizer updates. |
| --eval-steps, --eval-before-train, --eval-after-train, --eval-batch-size, --eval-max-batches | Evaluation frequency, evaluation before/after training, rows per evaluation request, and maximum batches per evaluation pass. Periodic evaluation requires validation data. |
| --save-steps, --state-dir | Set the interval for periodic Train checkpoints and the local directory for training-state manifests. |
| --resume-from, --weights-from | Use --resume-from to resume training from a local training-state manifest or a PyTRIO Train URI. A Train URI restores optimizer state and estimates data position, so it only supports resumes that do not replay data. Use a local manifest for multiple epochs or runs that pass the first dataset length. Use --weights-from to load existing sampler weights and start training with a fresh optimizer. |
| --sampler-enabled, --sampler-save-steps | Enable or disable sampler weight exports and set the interval. When enabled, 0 exports only at successful completion. A positive interval also exports every N updates. |
| --service-session-display-name, --service-session-description | Set the PyTRIO service session name and description. |
| --training-run-display-name, --training-run-description | Set the parent training run name and description on the PyTRIO weights page. |
| --train-checkpoint-display-name, --train-checkpoint-description | Set labels for saved Train checkpoints, which contain optimizer state. The name accepts `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| --sampler-weights-display-name, --sampler-weights-description | Set labels for exported sampler weights used for inference. The name accepts `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| --display-name, --description | Legacy aliases that fill unset PyTRIO session and saved-weight labels. Prefer the resource-specific options above. |
| --report-to, --run-name, --log-dir, --logging-steps, --record-histograms | SwanLab/TensorBoard/W&B/disabled reporting, run name, log directory, logging frequency, and input-length histograms. Boolean options use true/false. W&B requires `triotune[wandb]`. |
| --project, --workspace, --tag | Project name and SwanLab workspace or W&B entity. Repeat `--tag` to replace the configured tag list in the order supplied. |
| --stop-after-step | End the current training call after the specified global step. Resuming later requires a compatible full training-state checkpoint. |
| --print-config | Print the effective SFT configuration without constructing a trainer. |
| --output-format, --result-path | Print text or JSON results; optionally write the final SFTState to a JSON file. |
| --output-dir | Select an experiment parent for versioned runs. Set output.add_version: false in YAML to use an exact empty directory. Without this option, artifacts go under output/<algorithm>/<run-id> in the current working directory. |

--dataset is a hidden legacy alias for the training dataset. Other hidden compatibility aliases are --dataset-split, --dataset-max-examples, --dataset-shuffle, --eval-dataset, --eval-dataset-split, and --eval-max-examples. They map to the training data split/sample limit/shuffle and validation data path/split/sample limit, respectively. New scripts should use the train/valid options listed above.

## rl train: PPO-family, DPO, OPD, and OPSD

### PPO-family

For a complete first run, including the JSONL inputs and reward factory, follow the GRPO tutorial. The command below uses the factory defined there. [GRPO tutorial](../tutorials/grpo-gsm8k.md#prepare-data)

```bash
PYTHONPATH=. uv run triotune rl train --algorithm grpo \
  --base-model Qwen/Qwen3.5-4B --train-dataset data/grpo-demo/train.jsonl \
  --reward grpo_demo_reward:make_reward \
  --batch-size 1 --num-generations 4 --max-tokens 128 --max-steps 1

# Preview effective settings without connecting to the training service
triotune rl train --config config.yaml --algorithm grpo --print-config
```

Available algorithms: ppo, grpo, drgrpo, liteppo, rloo, reinforce, reinforce_baseline, gspo, sapo, cispo, and dapo. The CLI defaults to GRPO when --algorithm is omitted. See the [PPO guide](../algorithms/ppo-family.md) and [GRPO guide](../algorithms/grpo.md) for algorithm presets and actor settings.

### DPO

```bash
triotune rl train --algorithm dpo --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/preferences.jsonl --beta 0.1 --max-length 2048
```

Each preference row must contain a valid prompt, chosen, and rejected values. DPO-specific options are --beta and --max-length, in addition to the common training options below.

The tutorial provides training and validation pairs, including an example that uses a registered dataset alias. [DPO data and training](../tutorials/dpo-preference-training.md#prepare-data)

### Prompt OPD

```bash
triotune rl train --algorithm opd --base-model Qwen/Qwen3.5-4B \
  --teacher-model Qwen/Qwen3.8-27B --train-dataset data/prompts.jsonl \
  --num-generations 2 --max-completion-length 512 --max-length 2048
```

OPD rows need a prompt and a valid teacher configuration. OPD-specific options are --teacher-model, --num-generations, --max-completion-length, --max-length, --max-concurrent-sampling, --max-concurrent-scoring, --kl-coef, and --importance-ratio-cap. Configure multiple teachers and teacher groups in YAML with teachers and teacher_groups. Set teacher_group_key to select the group field in prompt rows.

See how to prepare prompt-only rows, choose the token budget, and read validation results in the tutorial. [Prompt OPD tutorial](../tutorials/opd-distillation.md)

### OPSD

```bash
triotune rl train --algorithm opsd --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/opsd/train.jsonl \
  --valid-dataset examples/opsd/valid.jsonl \
  --problem-key problem --solution-key solution \
  --kl-coef 1.0 --loss-type importance_sampling --max-steps 10
```

Each row must provide nonempty problem and solution text. The student sees the problem. A fixed step-zero teacher sees the problem and reference solution, then scores the exact student completion. OPSD-specific options include --problem-key, --solution-key, --student-prompt-template, --teacher-prompt-template, --student-enable-thinking, --teacher-enable-thinking, --num-generations, --max-completion-length, --max-length, --temperature, --top-p, --top-k, --max-concurrent-sampling, --max-concurrent-scoring, --kl-coef, --importance-ratio-cap, and --loss-type. `--dataset-columns` maps source column names to target fields.

The thinking flags are accepted for configuration compatibility, but current prompt rendering uses the supplied templates and does not apply those flags.

The checked-in recipe includes local training and validation JSONL files. [OPSD example](../../../examples/opsd/README.md) · [OPSD algorithm](../algorithms/opsd.md)

### Common training options

| Option | Description |
| --- | --- |
| --config, --set, --print-config | Configuration file, repeatable dotted-path overrides, and effective configuration preview. |
| --algorithm | Select a supported algorithm from the list above. Agent training accepts the PPO-family presets and OPD. The parser rejects options that do not apply to the selected algorithm. |
| --train-dataset, --valid-dataset | Repeatable data sources. PPO/OPD require prompt rows, OPSD requires problem/solution rows, and DPO requires preference pairs. |
| --dataset-info, --dataset-split | Repeatable registry paths; override the split for all training sources. |
| --valid-dataset-split, --train-shuffle, --valid-shuffle | Override the split for all validation sources. Each shuffle option takes true or false and applies to every source in its role. |
| --split-dataset-ratio | Fraction of training rows to reserve for validation, in [0, 1). Use 0 with explicit validation sources. |
| --base-model, --lora-rank | Student/policy base model and LoRA rank. |
| --batch-size, --max-steps, --seed, --learning-rate | Training batch, update limit, seed, and learning rate. |
| --epochs | Number of complete passes over training rows, supported by PPO-family, DPO, text OPD, OPSD, and Agent entry points. When set, it takes precedence over max_steps. |
| --eval-steps, --save-steps | Intervals for evaluation and periodic Train checkpoints. |
| --eval-before-train, --eval-after-train, --eval-batch-size, --eval-max-batches | Use true or false to select evaluation before and after training. Batch size and the maximum number of batches per pass take positive integers. |
| --sampler-enabled, --sampler-save-steps | Use `--sampler-enabled true` to export sampler weights. An interval of 0 exports only at successful completion. A positive interval also exports every N updates. |
| --state-dir, --resume-from, --weights-from | Training checkpoint directory, resume manifest or PyTRIO Train URI, and sampler-weight initialization URI. Use a local manifest when resuming replayed data. Agent loop resume also requires a local manifest. |
| --service-session-display-name, --service-session-description | Set the PyTRIO service session name and description. |
| --training-run-display-name, --training-run-description | Set the parent training run name and description on the PyTRIO weights page. |
| --train-checkpoint-display-name, --train-checkpoint-description | Set labels for saved Train checkpoints, which contain optimizer state. The name accepts `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| --sampler-weights-display-name, --sampler-weights-description | Set labels for exported sampler weights used for inference. The name accepts `{algorithm}`, `{component}`, `{step}` and `{phase}` templates. |
| --display-name, --description | Legacy aliases that fill unset PyTRIO session and saved-weight labels. Prefer the resource-specific options above. |
| --output-dir, --run-name, --report-to | Run artifact directory, run name, and reporting target. |
| --project, --workspace, --tag | Project name and SwanLab workspace or W&B entity. Repeat `--tag` to replace the configured tag list in the order supplied. |
| --log-dir, --logging-steps | Log directory and number of training updates between metric writes. |
| --stop-after-step | Pause after the specified update count. Pausing asynchronous training requires a full training-state checkpoint. |
| --async-rollouts | Enable rollout prefetch. |

PPO-family-specific options are --num-generations, --max-tokens, --eps-clip, --update-epochs, --kl-coef, --critic-enabled true/false, and --reward module:callable. The reward factory must return a reward callable.

Use `--reference-model` for DPO or any text or Agent PPO-family preset. Text PPO-family rollouts accept `--temperature 1.0 --top-p 1.0`. Both values must be 1.0 because training returns only target-token log probabilities.

For prompt OPD and Agent OPD, pass a sampler checkpoint URI with `--teacher-model-path` to load weights for the single teacher selected by `--teacher-model`.

The report target is validated by the reporting configuration; supported values are swanlab, tensorboard, wandb, and none. More detailed actor, optimizer, rollout, evaluation, and checkpoint fields can be set in the corresponding YAML sections or with --set.

## agent train: AgentRL training

```bash
triotune agent train --algorithm grpo --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/tasks.jsonl \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --max-turns 8 --max-generated-tokens 2048 --max-steps 100 \
  --sampler-enabled true --sampler-save-steps 0

# Define the Agent workflow and tools in YAML
triotune agent train --config examples/agent/calculator/config.yaml --print-config
triotune agent train --config examples/agent/calculator/config.yaml
```

Agent rows follow the workflow's schema and commonly contain task_id and a task payload. --workflow uses module:callable syntax. The factory accepts config and tokenizer and returns an AgentRolloutWorkflow.

The command above exports sampler weights when training completes successfully. Both Agent PPO-family and Agent OPD support these two options.

Agent PPO-family uses the PPO-family and common training options above, plus:

| Option | Description |
| --- | --- |
| --workflow | Required workflow factory. |
| --max-concurrency | Maximum number of concurrently running episodes. |
| --trace | Agent episode trace path. |
| --max-turns | Maximum turns per episode. |
| --max-tokens-per-turn | Maximum generated tokens per turn. |
| --max-generated-tokens | Maximum generated tokens per episode. |
| --max-context-tokens | Maximum context tokens per request. |
| --sampling-timeout, --tool-timeout, --episode-timeout | Time limits in seconds for sampling, an individual tool call, and a complete episode. |
| --async-rollouts | Enable rollout prefetch. |

Set other Agent scheduling values in YAML or with --set: agent.rollout_prefetch_capacity and agent.max_policy_staleness. For resume, the workflow factory/settings, algorithm, and async schedule must match the saved manifest.

### Agent OPD

```bash
triotune agent train --algorithm opd --base-model Qwen/Qwen3.5-4B \
  --teacher-model Qwen/Qwen3.8-27B \
  --train-dataset data/tasks.jsonl \
  --workflow examples.agent.calculator.agent:calculator_workflow
```

Agent OPD uses teacher scoring and an Agent workflow, and requires synchronous rollouts. Setting agent.async_rollouts=true fails before service initialization. It does not accept PPO options such as --eps-clip, --update-epochs, --critic-enabled, --max-tokens, or --max-concurrent-sampling. Agent OPD supports --teacher-model, --num-generations, --max-length, --max-concurrent-scoring, --kl-coef, --importance-ratio-cap, and the Agent runtime options. Define teacher groups in YAML and select one with teacher_group.

## agent probe: tokenizer and workflow diagnostics

By default, probe checks the tokenizer/chat template without model sampling:

```bash
triotune agent probe --base-model Qwen/Qwen3.5-4B
triotune agent probe --base-model Qwen/Qwen3.5-4B --tokenizer local/tokenizer --renderer chat_template --print-config
```

Only an explicit live probe loads task data, a sampling policy, and a workflow. It is limited to 10 tasks:

```bash
triotune agent probe --live true --base-model Qwen/Qwen3.5-4B \
  --dataset data/tasks.jsonl --dataset-split test --limit 2 \
  --workflow examples.agent.calculator.agent:calculator_workflow
```

Both offline and live probes accept `--renderer` with `token_append` (default) or `chat_template`.

Available options: --config, --set, --print-config, --base-model, --checkpoint, --dataset, --dataset-split, --dataset-info, --seed, --workflow, --max-concurrency, --trace, Agent turn/token/context/timeout options, --live true/false, --limit, and --tokenizer. Live mode defaults to false. --checkpoint must be a sampler URI and is only used in live mode. Live probes use the sampling policy tokenizer, so --tokenizer cannot be supplied with --live true. Probe does not perform optimizer updates.

## infer: text generation and unscored Agent runs

Single-prompt and dataset input are mutually exclusive. Text rows can use prompt, query, string messages, or chat-message arrays:

```bash
# One prompt; JSONL is written to stdout by default
triotune infer --base-model Qwen/Qwen3.5-4B --prompt 'Explain PPO briefly.'

# Batch generation with run metadata and predictions
triotune infer --base-model Qwen/Qwen3.5-4B \
  --dataset data/prompts.jsonl --dataset-split test \
  --num-generations 3 --temperature 0.7 --seed 7 --output-dir output/infer/demo

# Load a sampler checkpoint exported by training
triotune infer --base-model Qwen/Qwen3.5-4B --checkpoint trio://sampler/abc \
  --prompt 'Hello'
```

Agent inference takes task rows and a workflow; it does not require a scorer:

```bash
triotune infer --task-type agent --base-model Qwen/Qwen3.5-4B \
  --dataset data/tasks.jsonl --dataset-split test \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --episodes-per-task 2 --output-dir output/agent-infer/demo
```

--output selects a JSONL file or - for stdout (the default). --output-dir creates a run directory with metadata; the options are mutually exclusive. Existing output files/directories are never overwritten. Common options include:

| Option | Description |
| --- | --- |
| --config, --set, --print-config | Configuration file, field overrides, and an effective configuration preview without external initialization. |
| --task-type | text or agent; defaults to text. |
| --model-source, --base-model, --checkpoint | Base model or sampler checkpoint source. A checkpoint must be a trio:// sampler URI and requires the matching base model. Training resume manifests cannot be used for infer/eval. |
| --dataset, --dataset-split, --dataset-subset, --dataset-provider, --dataset-revision | Dataset source and split/subset/provider/revision. Sources may be local files, Hub IDs, or registered aliases. |
| --dataset-info, --dataset-columns, --max-examples | Repeatable registry paths, source-to-target column mapping, and row limit. |
| --benchmark, --benchmark-args, --continue-on-error | Select built-in benchmarks; benchmark-args is a per-benchmark YAML mapping; continue-on-error true is for suites. |
| --temperature, --top-p, --seed, --max-tokens | Sampling settings; temperature must be positive, top-p in (0, 1], seed nonnegative, and max tokens a positive integer. |
| --num-generations | Text candidates per input. Agent runs use --episodes-per-task. |
| Agent options | --workflow, --episodes-per-task, --max-concurrency, --max-turns, --max-tokens-per-turn, --max-generated-tokens, --max-context-tokens, and timeouts. |
| --omit-field | Repeatable; omit an output field or nested key to avoid saving unneeded input/tool content. |

Text results preserve input order. Agent inference records episode turns, actions, and tool evidence. It skips the workflow scorer and training trajectory exporter and does not construct a trainer/optimizer. The seed derivation by input/episode position is recorded in run metadata.

## eval: text and Agent evaluation

### Generic text evaluation

```bash
triotune eval --base-model Qwen/Qwen3.5-4B --dataset eval.jsonl \
  --dataset-split test --evaluator exact_match --reference-key answer \
  --output-dir output/eval/exact-match
```

Load a custom evaluator with --evaluator package.module:callable and pass its settings as a YAML mapping through --evaluator-config. Generic text evaluation requires an explicit split, a prompt/messages field, and the string reference field required by the evaluator.

### GSM8K

```bash
triotune eval --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --output-dir output/eval/gsm8k
```

GSM8K is fixed to the Hugging Face openai/gsm8k dataset, main subset, and official test split. The CLI handles answer mapping and scoring; do not override its split, subset, or column mapping with generic dataset options.

### MMLU and benchmark suites

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k mmlu --max-examples 10 --seed 42 \
  --output-dir output/eval/basic-suite
~~~

MMLU uses the all configuration and test split from Hugging Face cais/mmlu. It scores generated option letters and reports overall and per-subject accuracy. Run gsm8k and mmlu separately or combine them in one evaluation. A suite shares the model and sampling session, applies the row limit to each benchmark, and writes each result to its own subdirectory. The suite root stores run status and aggregated metrics. Multi-benchmark runs do not accept one global dataset source, split, subset, or column mapping. Use --print-config to inspect the resolved plan.

### WebShop Agent benchmark

```bash
python -m examples.gigpo.data_prepare \
  --config examples/gigpo/configs/gigpo-webshop-configs.yaml \
  --export-eval-tasks ../../../.cache/webshop-eval-tasks.jsonl
triotune eval --config examples/gigpo/configs/webshop-eval-cli.yaml
```

WebShop requires --task-type agent, prepared rows from the official evaluation split, dataset.split: eval, and a workflow that uses the pinned environment revision and verifier. The workflow supplies task_score for evaluation.

### Evaluation options and output

Eval supports the policy, dataset, sampling, and Agent options described for infer, but does not accept --prompt or --output. Additional options:

| Option | Description |
| --- | --- |
| --benchmark | 32 aliases: gsm8k, mmlu, cmath, mgsm, math_qa, ceval, cmmlu, arc, boolq, gsm_symbolic, mmlu_pro, truthful_qa, math_500, competition_math, gsm8k_indic, svamp, asdiv, tabmwp, sciq, hellaswag, winogrande, piqa, commonsense_qa, race, logi_qa, drop, bbh, trivia_qa, ifeval, humaneval, mbpp, and webshop. The first 31 are text benchmarks and can run individually or together. Webshop uses an Agent workflow and runs independently. See the [benchmark dataset guide](../guides/evaluation.md) for optional dependencies and runtime requirements. |
| --evaluator | exact_match, gsm8k, or module:callable; text tasks only. |
| --reference-key | Reference field, such as answer or response. |
| --evaluator-config | YAML mapping of evaluator settings. |
| --output-dir | Run directory, default output/eval. Contains predictions, metrics, effective configuration, and completed/failed status. |

Agent evaluation requires a workflow scorer/verifier and reports task/episode success, pass@k, system failures, and tool errors. Agent pass_k cannot exceed episodes_per_task. Eval creates a sampling client without an optimizer; failed runs are not marked completed.

## Model weights

Run `triotune weights --help` to list subcommands. For a subcommand's options, run a command such as `triotune weights release --help`. Install `triotune[weights]` for model preparation dependencies. Pass operation settings as subcommand options and use `--model-card` to load YAML or JSON metadata. [Python weights API](./python-api.md#model-weights-api)

| Command | Required options | Optional settings | Output |
| --- | --- | --- | --- |
| `triotune weights download` | `--checkpoint-id`, `--output-dir` | `--archive-only`, `--resume` / `--no-resume`, `--overwrite`, `--api-key` | Path to the extracted adapter directory or raw archive. |
| `triotune weights merge` | `--base-model`, `--adapter-path`, `--output-path` | `--base-source`, `--dtype`, `--merge-strategy`, `--trust-remote-code` | Path to the merged model directory. |
| `triotune weights adapter` | `--base-model`, `--adapter-path`, `--output-path` | `--trust-remote-code` (compatibility option, since export reads only the base configuration) | Path to the portable PEFT LoRA adapter directory. |
| `triotune weights publish` | `--model-path`, `--hub`, `--repo-id` | `--private` / `--public`, `--token`, `--model-card` | Repository URL for the published model or adapter. |
| `triotune weights release` | `--checkpoint-id`, `--base-model`, `--artifact`, `--hub`, `--repo-id`, `--output-dir` | `--private` / `--public`, `--token`, `--model-card`, `--api-key`, `--trust-remote-code`. Merged models also accept `--base-source`, `--dtype`, and `--merge-strategy`. | Release details including the local artifact path and repository URL. |

Use `--base-source` to select the merge base and `--hub` to select the publishing destination. Both accept `huggingface` or `modelscope`. Set `--dtype` to `bfloat16` (default), `float16`, or `float32`, and `--merge-strategy` to `auto` (default), `shard`, or `full`.

`triotune weights download` writes download progress and local reuse messages to stderr and the actual extracted adapter path to stdout. Capture the path with `$(...)` and pass it to `--adapter-path`. To keep the archive, add `--archive-only`. Downloads reuse a valid local archive by default. Use `--resume` to resume a transfer or `--overwrite` to download again and replace existing output. PyTRIO 0.2.11 and newer report resume progress.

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

Merge uses Hugging Face as the default base source. Adapter conversion uses the Python API's Hugging Face base resolver.

PyTRIO Qwen4-35B-A3B checkpoints use a shard-based merge by default. You can also select it with `--merge-strategy shard`. The `full` strategy in `weights merge` and `weights release --artifact merged` requires a Transformers runtime that supports `qwen4_moe`. Both merge strategies save Qwen3.5-4B's updated output head as a separate weight.

`weights adapter` and `weights release --artifact adapter` convert Qwen4 expert LoRA weights to PEFT `target_parameters`. Export reads only the base configuration. Load the exported adapter with PEFT 0.22 and a Transformers runtime that supports `qwen4_moe`, such as 5.27.1.

```bash
QWEN4_ADAPTER="$(uv run --extra weights triotune weights download \
  --checkpoint-id ckpt_qwen4_example --output-dir ./checkpoints)"

uv run --extra weights triotune weights adapter --base-model Qwen/Qwen4-35B-A3B \
  --adapter-path "$QWEN4_ADAPTER" --output-path ./qwen4-peft

uv run --extra weights --with 'transformers==5.27.1' triotune weights merge \
  --base-model Qwen/Qwen4-35B-A3B --adapter-path "$QWEN4_ADAPTER" \
  --merge-strategy full --output-path ./qwen4-merged
```

Configure `PYTRIO_API_KEY` for downloads. For publishing, use `HF_TOKEN` for Hugging Face or `MODELSCOPE_API_TOKEN` for ModelScope. Replace `namespace` with an account or organization where you have write access. Publish defaults to a private repository. Use `--public` to select public visibility and `--model-card PATH` to supply JSON or YAML metadata with a `base_model` field. The command prints the repository URL.

### Release a checkpoint

```bash
uv run --extra weights triotune weights release \
  --checkpoint-id ckpt_example --base-model Qwen/Qwen3.5-4B \
  --artifact merged --base-source modelscope --dtype bfloat16 --merge-strategy auto \
  --hub huggingface --repo-id namespace/my-model --output-dir ./release
```

To publish a PEFT adapter, use `--artifact adapter` and omit `--base-source`, `--dtype`, and `--merge-strategy`. The default base source for merged models is Hugging Face. The command reports download, build, and upload stages on stderr. PyTRIO 0.2.11 and newer also report bytes downloaded. The command prints the checkpoint ID, local artifact path, Hub, repository ID, and URL on stdout. If the upload fails, the command reports the retained artifact path. Retry with the same arguments and output directory to reuse completed stages after validation.

## Data, checkpoints, and output notes

### PyTRIO resource options

`sft`, `rl train` and `agent train` accept these eight text options with PyTRIO 0.2.12 or newer. `--print-config` preserves templates. Naming Train checkpoints or sampler weights leaves their save schedules unchanged.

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

You can set labels in `config.yaml` without repeating them on the command line. You can also supply `--training-run-display-name "SFT demo"` on its own. A dedicated option overrides only its matching field. Avoid specifying both the flat alias and the nested field in the same file.

~~~yaml
pytrio:
  training_run:
    display_name: SFT demo
    description: First experiment
~~~

Dedicated options take precedence over RL and Agent `--set` values, which override file settings. The last repeated option wins. Legacy `--display-name` and `--description` fill missing session and weight fields only. Inference, evaluation and live probes accept `--service-session-display-name` and `--service-session-description`. They check all resource and field names and send only session metadata. [Resource mapping and templates](configuration.md)

### Data and saves

- Dataset sources support local files, Hugging Face, ModelScope, and registered aliases. See the [dataset guide](../guides/datasets.md) for SFT/RL data options. Column mappings always mean source_column to target_column.
- For SFT and RL trainer runs, --resume-from accepts a local full-state manifest or a PyTRIO Train URI. Agent resume requires a manifest with loop state. For eval, infer, and live probe, --checkpoint refers to a trio:// sampler checkpoint. These checkpoint types serve different purposes.
- Agent rows must follow the workflow's task schema. Text prompt rows and DPO preference rows cannot substitute for Agent task payloads. RL/Agent commands validate basic data contracts before creating a training client.
- In training commands, --dataset-split overrides the split of training sources. Standalone eval/infer requires an explicit split; a registry default does not imply an official test split.
- --batch-size is the amount of training data used per optimization step; Agent --max-concurrency is the number of simultaneously executed episodes; PPO/OPD sampling concurrency controls backend requests. They govern different stages.
- Text --num-generations is the number of candidates per input; Agent --episodes-per-task is the number of attempts per task.
- eval and infer support repeatable --omit-field options. Outputs may contain inputs, generated text, and tool payloads. Use omit settings before running when task records contain credentials or sensitive tool arguments.
- Trainers own training artifacts, including run metadata, metrics, training state, and optional sampler checkpoints. A sampler URI is not resumable optimizer state.

## Related documentation

- [Dataset sources and options](../guides/datasets.md)
- [Checkpoint save and resume](../guides/checkpoint-resume.md)
- [SFT algorithm and configuration](../algorithms/sft.md)
- [PPO/GRPO settings](../algorithms/ppo-family.md) and [GRPO variants](../algorithms/grpo.md)
- [AgentRL training guide](../services/agentrl/rewards-and-trajectories.md)
