# SFT Guide and GSM8K Example

[中文](../../source_cn/algorithms/sft.md)
[Documentation index](../index.md)

SFT learns the reference GSM8K solutions while masking the question tokens from the loss. For a smaller first run, see the [SFT tutorial](../get-started/quickstart.md).

## Example Usage

Add `--train-checkpoint-display-name "sft-{component}-{step:08d}"` to the TrioTune training command to label Train checkpoints by component and step. See [resource naming](../interfaces/configuration.md).

### Environment Setup

From the repository root, follow the [installation guide](../get-started/installation.md) to install dependencies and authenticate with PyTRIO. Training also requires access to the configured model.

### Quick Start

```bash
uv run python examples/sft/gsm8k_sft.py --config examples/sft/gsm8k_sft_args.yaml
```

First complete [Prepare GSM8K Data](#prepare-gsm8k-data). The example script
accepts only --config; the formal SFT CLI also supports explicit overrides.

### SFT CLI and experiment reporting

CLI options override matching YAML values. To use SwanLab:

```bash
uv run triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to swanlab \
  --run-name gsm8k-sft-swanlab \
  --log-dir output/sft-swanlab \
  --logging-steps 10 \
  --max-steps 100
```

Set project, workspace, and tags in the YAML reporting module. To use W&B,
install the optional dependency with `uv sync --extra wandb` and authenticate
with `wandb login`. The workspace setting maps to the W&B entity:

```bash
uv run --extra wandb triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to wandb \
  --run-name gsm8k-sft-wandb \
  --log-dir output/sft-wandb \
  --logging-steps 10 \
  --record-histograms true \
  --max-steps 100
```

To use TensorBoard:

```bash
uv run --extra tensorboard triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to tensorboard \
  --run-name gsm8k-sft-tensorboard \
  --log-dir output/sft-tensorboard \
  --logging-steps 10 \
  --record-histograms true \
  --max-steps 100
```

Start TensorBoard in another terminal:

```bash
uv run --extra tensorboard tensorboard \
  --logdir output/sft-tensorboard \
  --host 127.0.0.1 \
  --port 6006
```

Open http://127.0.0.1:6006. logging_steps controls training scalar and enabled
histogram writes. --record-histograms records only input-length and
supervised-token distributions, not remote parameters or gradients. Use
--report-to none to disable the experiment backend while retaining terminal
progress and local JSONL history.

### Configuration Interfaces

| Interface | Purpose |
| --- | --- |
| SFTConfig(**settings) | Read the complete explicit configuration used by this example. |
| SFTConfig.from_modules(settings) | Read a modular mapping with some legacy field compatibility. |

There is no algorithm selector or algorithm-name wrapper; load_yaml_config resolves ${model.name}. The complete configuration is [gsm8k_sft_args.yaml](../../../examples/sft/gsm8k_sft_args.yaml).

## Core Configuration Parameters

### Training and Supervision

The table lists example values, not all library defaults.

| Parameter | Example value | Purpose |
| --- | --- | --- |
| model.name, model.lora_rank | Qwen/Qwen3.5-4B, 32 | Trainable PyTRIO base model and LoRA rank. |
| training.batch_size, max_steps, seed | 4, 100, 42 | Batch size, maximum optimizer updates, and client seed. |
| optimizer.learning_rate | 1e-4 | Policy/student AdamW learning rate. |
| optimizer.beta1, beta2, eps | 0.9, 0.95, 1e-8 | Adam moments and numerical stabilizer. |
| optimizer.weight_decay, grad_clip_norm | 0.0, 1.0 | Weight decay and gradient norm limit; zero clip norm disables clipping. |
| data.train_dataset, data.valid_dataset | See YAML | Local paths or HF/ms:: Hub IDs; see the dataset-source guide. |
| train_dataset.split, valid_dataset.split | train, test | Logical split names for the official GSM8K train/test files. |
| train_dataset.max_examples, valid_dataset.max_examples | null, 100 | Maximum rows after loading/shuffling; null keeps the entire file. |
| train_dataset.shuffle, valid_dataset.shuffle | false, false | Preserve source order; true shuffles once. |
| train_dataset.seed, valid_dataset.seed | 42, 42 | Shuffle seed; null falls back to training.seed. |
| train_dataset.loader_options, valid_dataset.loader_options | {}, {} | Extra JSON-loader kwargs; do not duplicate data_files or split. |

max_steps counts total optimizer updates, and each batch item is one supervised sequence after chat-template rendering. Without training.epochs, sized, indexable datasets are replayed until max_steps. Set training.epochs to stop after complete passes, which takes precedence over max_steps. Each pass keeps its own short tail batch. The example loader applies row limits and shuffling.

### Prepare GSM8K Data

The example reads local JSONL and does not download automatically. This Python code prepares the official train/test splits and reuses existing files.

Like AReaL's GSM8K SFT example, the question is masked and the reference solution is supervised. Here question/solution are rendered as chat prompt/completion pairs, and the final #### answer is converted to the same boxed format requested by GRPO/PPO.

```python
import json
from pathlib import Path
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
for split in ("train", "test"):
    path = Path(f"data/gsm8k_sft_{split}.jsonl")
    if path.exists():
        continue
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    with path.open("w", encoding="utf-8") as output:
        for row in dataset:
            reasoning, answer = row["answer"].rsplit("####", 1)
            answer = answer.strip().replace(",", "")
            item = {
                "prompt": [{"role": "user", "content": row["question"]
                    + r" Provide a numerical answer without units, written inside \boxed{}."}],
                "completion": [{"role": "assistant", "content": reasoning.strip()
                    + "\n" + rf"\boxed{{{answer}}}"}],
            }
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
```

Each JSONL line stores one record. The minimal format is:

```json
{
  "prompt": [{"role": "user", "content": "What is 1 + 1? Give the answer inside \\boxed{}."}],
  "completion": [{"role": "assistant", "content": "1 + 1 = 2.\n\\boxed{2}"}]
}
```

### Supervision Masks and Asynchronous Execution

After rendering a row as tokens $z_1,\ldots,z_T$, SFT minimizes masked next-token cross-entropy:

$$
\mathcal{L}_{\mathrm{SFT}}
=-\frac{1}{\sum_{t=1}^{T}m_t}
\sum_{t=1}^{T}m_t\log \pi_\theta(z_t\mid z_{<t}),
$$

where $m_t=1$ for supervised targets and 0 for masked targets. In this paired dataset, data.completion_only_loss sets the prompt positions to 0 and the completion positions to 1. Evaluation uses the same mask, and perplexity is $\exp(\mathcal{L}_{\mathrm{SFT}})$ over supervised tokens.

| Parameter | Example value | Purpose |
| --- | --- | --- |
| data.max_length | 1024 | Right-truncate full sequences; at least one supervised next-token target must survive. |
| data.dataset_text_field | text | Raw-text fallback key; unused by the paired GSM8K rows. |
| data.completion_only_loss | true | Mask question tokens; null auto-enables this only for paired rows. |
| data.assistant_only_loss | false | Optional assistant span masks; requires a compatible chat template when enabled. |
| data.add_eos_token | true | EOS for raw text; chat pairs use the template's termination tokens. |
| data.chat_template_kwargs | {enable_thinking: false} | Shared prompt/full-conversation template options. |
| execution.max_in_flight | 32 | Bound pending batches; 1 disables cross-batch pipelining. |

The paired chat format masks question tokens without requiring assistant-mask support. Full messages rows need assistant_only_loss and a compatible template to train only assistant spans. Right truncation occurs before loss construction, so max_length must leave at least one supervised target. Requests preserve forward/backward → optimizer order; max_in_flight bounds queued batches, not independent optimizers.

### Qwen4 Multi-Turn SFT

When training multi-turn messages with the native Qwen4 tokenizer and computing
loss only on assistant replies, set both assistant_only_loss to true and
template_name to qwen4_moe. The first enables the assistant-span loss mask; the
second selects the conversation template that matches the Qwen4 tokenizer.
Triotune does not select a template based on the model name.

Other SFT data formats and RL training do not need template_name; they keep
their existing data and rendering behavior. Example SFT configuration:

```yaml
model:
  name: Qwen/Qwen4-35B-A3B
  trust_remote_code: true
data:
  template_name: qwen4_moe
  assistant_only_loss: true
  chat_template_kwargs:
    enable_thinking: false
```

Python callers can also pass template_name="qwen4_moe" to SFTTrainer. The
template uses the Qwen4 native encoder to produce tokens and an assistant-span
mask, keeping training aligned with the model's multi-turn conversation format.

To render a Qwen4 conversation prompt separately, explicitly select the same
template. This example assumes tokenizer is already available:

```python
from triotune.template import select_template

template = select_template(tokenizer, "qwen4_moe")
messages = [{"role": "user", "content": "What is 2 + 3?"}]
prompt_ids = template.render(messages, add_generation_prompt=True)
```

## Core Concepts and Interfaces

### Trainer Lifecycle

| Interface | Contract |
| --- | --- |
| SFTTrainer(args=config, train_dataset=rows, eval_dataset=valid_rows) | Create clients; the example loads data, while the config does not open files. |
| state = await trainer.train() | Train, evaluate periodically, save final state, and finish reporting. |
| await trainer.step(rows) | Update one batch; custom loops must manage final saving and reporting lifecycle. |
| await trainer.evaluate() | Evaluate held-out records without optimizer updates. |

The example calls the async entry point with asyncio.run; calls on one trainer must not overlap.

## Triotune Implementation Notes

- **Evaluation:** evaluation.steps: 20, before_train: true, and after_train: true; batch_size: 4 and max_batches: 4 bound each pass. Set data.valid_dataset to [] to disable validation. Forward-only validation reports supervised-token-weighted eval/loss and eval/perplexity, not generated-answer accuracy.
- **Logging:** reporting.report_to accepts swanlab, tensorboard, wandb, or null. SwanLab uses project, workspace, run_name, and tags; W&B maps workspace to entity and uses project, run_name, and tags; TensorBoard writes events below log_dir/run_name. A null value disables the experiment backend. logging_steps controls training scalar windows and enabled histograms; record_histograms opts into local input-length and supervised-token distributions, not remote parameter or gradient histograms. Evaluation and final summaries publish immediately.
- **Saving:** checkpoint.save_every: 20 counts updates; 0 still saves the final training state. The URI is recorded in checkpoint/path and the returned state's checkpoint_path. The example also enables checkpoint.sampler: enabled exports inference weights, sampler.save_every sets its independent global-step interval, and 0 means final-only. Omitted or null sampler.ttl_seconds uses PyTRIO's retention policy. The sampler URI is returned as sampler_checkpoint_path and does not contain optimizer state.

See the [configuration source](../../../triotune/api/cli_args.py) and [trainer implementation](../../../triotune/trainer/sft_trainer.py) for more details.
