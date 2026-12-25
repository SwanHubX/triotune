# DPO Guide and GSM8K Example

[中文](../../source_cn/algorithms/dpo.md)
[Documentation index](../index.md)

DPO learns to prefer a chosen solution over a rejected solution relative to a fixed reference policy. For the runnable preference recipe, see the [DPO tutorial](../tutorials/dpo-preference-training.md).

## Example Usage

Add `--train-checkpoint-display-name "dpo-{component}-{step:08d}"` to the TrioTune training command to label Train checkpoints by component and step. See [resource naming](../interfaces/configuration.md).

### Environment Setup

From the repository root, follow the [installation guide](../get-started/installation.md) to install dependencies and authenticate with PyTRIO. Training also requires access to the configured model.

### Quick Start

```bash
uv run python examples/dpo/gsm8k_dpo.py --config examples/dpo/gsm8k_dpo_args.yaml
```

First complete [Prepare GSM8K Data](#prepare-gsm8k-data). The entry point accepts only --config; edit hyperparameters in YAML.

### Configuration Interfaces

| Interface | Purpose |
| --- | --- |
| DPOConfig(**settings) | Read the complete explicit configuration used by this example. |
| DPOConfig.from_modules(settings) | Read a modular mapping with some legacy field compatibility. |

There is no algorithm selector or algorithm-name wrapper; load_yaml_config resolves ${model.name}. The complete configuration is [gsm8k_dpo_args.yaml](../../../examples/dpo/gsm8k_dpo_args.yaml).

## Core Configuration Parameters

### Training and Preference Data

The table lists example values, not all library defaults.

| Parameter | Example value | Purpose |
| --- | --- | --- |
| model.name, model.lora_rank | Qwen/Qwen3.5-4B, 32 | Trainable PyTRIO base model and LoRA rank. |
| training.batch_size, max_steps, seed | 2, 100, 42 | Batch size, maximum optimizer updates, and client seed. |
| optimizer.learning_rate | 1e-5 | Policy/student AdamW learning rate. |
| optimizer.beta1, beta2, eps | 0.9, 0.95, 1e-8 | Adam moments and numerical stabilizer. |
| optimizer.weight_decay, grad_clip_norm | 0.0, 1.0 | Weight decay and gradient norm limit; zero clip norm disables clipping. |
| data.train_dataset, data.valid_dataset | See YAML | Local paths or HF/ms:: Hub IDs; see the dataset-source guide. |
| train_dataset.split, valid_dataset.split | train, test | Logical split names for the official GSM8K train/test files. |
| train_dataset.max_examples, valid_dataset.max_examples | null, 100 | Maximum rows after loading/shuffling; null keeps the entire file. |
| train_dataset.shuffle, valid_dataset.shuffle | false, false | Preserve source order; true shuffles once. |
| train_dataset.seed, valid_dataset.seed | 42, 42 | Shuffle seed; null falls back to training.seed. |
| train_dataset.loader_options, valid_dataset.loader_options | {}, {} | Extra JSON-loader kwargs; do not duplicate data_files or split. |

max_steps counts total optimizer updates, and each batch item is one chosen/rejected pair. Without training.epochs, sized, indexable datasets are replayed until max_steps. Set training.epochs to stop after complete passes, which takes precedence over max_steps. Each pass keeps its own short tail batch. The example loader applies row limits and shuffling.

### Prepare GSM8K Data

The example reads local JSONL and does not download automatically. This Python code prepares the official train/test splits and reuses existing files.

GSM8K has no native preference pairs. This example uses the reference reasoning and final answer as the chosen response, then constructs the rejected response by retaining the reasoning and adding 1 to the final number. These are synthetic demonstration pairs, not human preference annotations.

```python
import json
from decimal import Decimal
from pathlib import Path
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
for split in ("train", "test"):
    path = Path(f"data/gsm8k_dpo_{split}.jsonl")
    if path.exists():
        continue
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    with path.open("w", encoding="utf-8") as output:
        for row in dataset:
            reasoning, answer = row["answer"].rsplit("####", 1)
            answer = answer.strip().replace(",", "")
            wrong_answer = format(Decimal(answer) + 1, "f")
            item = {
                "messages": [{"role": "user", "content": row["question"]
                    + r" Provide a numerical answer without units, written inside \boxed{}."}],
                "chosen": reasoning.strip() + "\n" + rf"\boxed{{{answer}}}",
                "rejected": reasoning.strip() + "\n" + rf"\boxed{{{wrong_answer}}}",
            }
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
```

Each JSONL line stores one record. The minimal format is:

```json
{
  "messages": [{"role": "user", "content": "What is 1 + 1? Give the answer inside \\boxed{}."}],
  "chosen": "1 + 1 = 2.\n\\boxed{2}",
  "rejected": "1 + 1 = 2.\n\\boxed{3}"
}
```

### Reference and Preference Objective

| Parameter | Example value | Purpose |
| --- | --- | --- |
| reference.name | ${model.name} | Frozen reference model; must share the policy token-to-ID vocabulary. |
| data.max_length | 2048 | Maximum prompt plus either response. Overlong pairs raise; null removes this limit. |
| data.prompt_key | messages | Shared prompt field. |
| data.add_eos_token | true | Append EOS when missing from a completion. |
| data.chat_template_kwargs | {enable_thinking: false} | Template options for rendering prompts. |
| objective.beta | 0.1 | Positive scale on the policy/reference preference margin. |

#### Pairwise Preference Loss

For prompt $x$, chosen response $y^+$, and rejected response $y^-$, Triotune first sums completion-token log probabilities and defines the implicit reward

$$
r_\theta(x,y)=\beta\left[\log \pi_\theta(y\mid x)-\log \pi_{\mathrm{ref}}(y\mid x)\right].
$$

The pairwise objective is

$$
\mathcal{L}_{\mathrm{DPO}}=-\log \sigma\left(r_\theta(x,y^+)-r_\theta(x,y^-)\right).
$$

Minimizing it increases the chosen response's policy-to-reference log-ratio relative to the rejected response. beta scales this margin and must be positive. Prompt tokens are excluded from both response sums, and the reference is never updated. Finite data.max_length rejects rather than truncates overlong pairs; prefilter both alternatives using the actual tokenizer or set it to null.

## Core Concepts and Interfaces

### Trainer Lifecycle

| Interface | Contract |
| --- | --- |
| DPOTrainer(args=config, train_dataset=rows, eval_dataset=valid_rows) | Create clients; the example loads data, while the config does not open files. |
| state = await trainer.train_async() | Train, evaluate periodically, save final state, and finish reporting. |
| await trainer.step_async(rows) | Update one batch; custom loops must manage final saving and reporting lifecycle. |
| await trainer.evaluate_async() | Evaluate held-out records without optimizer updates. |

The example calls the async entry point with asyncio.run; calls on one trainer must not overlap.
Synchronous train(), step(), and evaluate() are also available; use the methods above in async applications.

## Triotune Implementation Notes

- **Evaluation:** evaluation.steps: 20, before_train: true, and after_train: true; batch_size: 2 and max_batches: 4 bound each pass. Set data.valid_dataset to [] to disable validation. Current-policy/fixed-reference scoring reports eval/loss, eval/reward_accuracy, and eval/reward_margin; preference accuracy is not GSM8K answer accuracy.
- **Logging:** reporting.report_to accepts swanlab, tensorboard, wandb, or null. SwanLab uses project, workspace, run_name, and tags; W&B maps workspace to entity and uses project, run_name, and tags; TensorBoard writes events below log_dir/run_name. A null value disables the experiment backend. log_dir also stores unique JSONL history. logging_steps controls training metric windows.
- **Saving:** checkpoint.save_every: 20 counts updates; 0 still saves the final training state. The URI is recorded in checkpoint/path and the returned state's checkpoint_path. The example also enables checkpoint.sampler: enabled exports policy inference weights, sampler.save_every sets its independent global-step interval, and 0 means final-only. Omitted or null sampler.ttl_seconds uses PyTRIO's retention policy. The sampler URI is returned as sampler_checkpoint_path and does not include reference or optimizer state.

See the [configuration source](../../../triotune/api/cli_args.py) and [trainer implementation](../../../triotune/trainer/dpo_trainer.py) for more details.
