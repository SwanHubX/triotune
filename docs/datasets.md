# Dataset sources and registration

TrioTune can load local files, Hugging Face datasets, ModelScope datasets, and
registered aliases through one configuration contract. Data is loaded,
normalized, validated, shuffled, and sampled before it is passed to a trainer.

Training, validation, and test sources are intentionally separate:

    data:
      default_hub: huggingface
      train_dataset:
        - ./data/train.jsonl
        - openai/gsm8k:main#1000
        - ms::AI-ModelScope/alpaca-gpt4-data-zh#500
      valid_dataset:
        - source: openai/gsm8k
          subset: main
          split: test
          sample: 200
      test_dataset: []

train_dataset participates in gradient updates. valid_dataset is used for
training-time evaluation and best-checkpoint decisions. test_dataset is kept
for explicit final evaluation and never affects training decisions.

## Built-in registered datasets

The package includes a small registry of frequently used, representative
datasets. An alias without a Hub prefix selects its Hugging Face ID. Prefix the
alias with ms:: to select its ModelScope ID.

| Alias | Hugging Face ID | ModelScope ID | Format | Typical use |
| --- | --- | --- | --- | --- |
| gsm8k | openai/gsm8k | — | Query/Response | Default math SFT dataset |
| alpaca_gpt4_zh | llamafactory/alpaca_gpt4_zh | AI-ModelScope/alpaca-gpt4-data-zh | Alpaca | Chinese SFT |
| alpaca_gpt4_en | vicgalle/alpaca-gpt4 | AI-ModelScope/alpaca-gpt4-data-en | Alpaca | English SFT |
| open_o1_sft | O1-OPEN/OpenO1-SFT | AI-ModelScope/OpenO1-SFT | Automatic | Reasoning SFT |
| ultrachat_200k | HuggingFaceH4/ultrachat_200k | swift/ultrachat_200k | Messages | Multi-turn SFT |
| orca_dpo_pairs | Intel/orca_dpo_pairs | swift/orca_dpo_pairs | Preference | DPO |
| human_like_dpo | HumanLLMs/Human-Like-DPO-Dataset | HumanLLMs/Human-Like-DPO-Dataset | Preference | DPO |
| math_lighteval | DigitalLearningGmbH/MATH-lighteval | AI-ModelScope/MATH-lighteval | Prompt | GRPO and PPO-family training |
| zhihu_rlhf_3k | liyucheng/zhihu_rlhf_3k | AI-ModelScope/zhihu_rlhf_3k | Preference | Chinese DPO |
| verifiable_coding_python | open-r1/verifiable-coding-problems-python | open-r1/verifiable-coding-problems-python | Prompt | Code GRPO |
| math_instruct | TIGER-Lab/MathInstruct | AI-ModelScope/MathInstruct | Alpaca | Math CoT SFT |
| medical_o1_reasoning | FreedomIntelligence/medical-o1-reasoning-SFT | FreedomIntelligence/medical-o1-reasoning-SFT | Query/Response | English and Chinese medical reasoning SFT |
| sharegpt_gpt4 | — | AI-ModelScope/sharegpt_gpt4 | ShareGPT | Multilingual multi-turn SFT |
| cosmopedia_auto_math | HuggingFaceTB/cosmopedia | — | Text | auto_math_text pretraining-style data |
| ms_agent_for_agentfabric | — | AI-ModelScope/ms_agent_for_agentfabric | Automatic | Agent messages and multi-turn training |

Examples using built-in aliases:

    data:
      train_dataset:
        - alpaca_gpt4_zh#500
        - ms::open_o1_sft#200

The first source uses Hugging Face. The second source uses ModelScope. Registry
matching uses the complete alias or complete Hub ID and never guesses from the
last component of an ID.

The built-in list is intentionally limited. Any compatible Hub dataset can be
used directly without registration. Registration is needed when an alias,
column mapping, format declaration, revision, or provider pairing should be
reused across runs.

## Supported source types

Local sources support JSON, JSONL, NDJSON, CSV, Parquet, Arrow, TXT, and
directories containing those formats. Existing paths are always treated as
local sources.

Remote source syntax is:

    [hf::|ms::]dataset-id[:subset][#sample]

Examples:

    openai/gsm8k:main#1000
    hf::openai/gsm8k:main#1000
    ms::AI-ModelScope/alpaca-gpt4-data-zh#500

The first two examples both use Hugging Face because Hugging Face is the
default Hub. ModelScope must be selected with ms:: or with hub: modelscope in a
structured source. A failed Hugging Face lookup does not silently retry on
ModelScope.

The optional subset component selects a Hub dataset configuration. It is not a
train, validation, or test split. The optional sample component limits the
number of valid rows after format conversion and filtering.

Use a structured source when split, revision, mapping, or deterministic
shuffling must be controlled:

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
          columns:
            question: query
            answer: response

Supported structured fields are source, hub, subset, split, revision, sample,
shuffle, seed, format, columns, and loader_options.

When valid_dataset is present, split_dataset_ratio must be zero. If
valid_dataset is empty and split_dataset_ratio is positive, TrioTune creates a
deterministic validation subset from the combined training data.

## Supported dataset formats

Column mapping runs before format detection and conversion. The mapping
direction is original column name to normalized column name.

### TrioTune and OpenAI messages

Messages contain role and content fields. Text content is supported in this
release.

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"}
      ]
    }

This format is used directly by SFT and can also provide prompts for PPO,
GRPO, OPD, and agent training.

### Alpaca

    {
      "instruction": "Translate the sentence.",
      "input": "Hello world",
      "output": "Bonjour le monde"
    }

instruction and input are combined into the prompt. output becomes the
completion. input is optional.

### Query and response

    {
      "query": "What is the capital of France?",
      "response": "Paris"
    }

The common prompt/answer spelling can be adapted with columns:

    columns:
      prompt: query
      answer: response

### Prompt and completion

    {
      "prompt": "Complete the sequence: 1, 1, 2, 3, 5,",
      "completion": "8"
    }

This is the native paired format for completion-only SFT.

### ShareGPT

    {
      "conversations": [
        {"from": "human", "value": "Hello"},
        {"from": "gpt", "value": "Hello! How can I help?"}
      ]
    }

The human and gpt roles are converted to user and assistant. The alternative
conversation form with human and assistant keys per turn is also accepted.

### Preference pairs

    {
      "messages": "Explain why the sky is blue.",
      "chosen": "A clear and correct explanation.",
      "rejected": "An incorrect explanation."
    }

Preference data requires a shared prompt plus chosen and rejected responses.
It is the standard input contract for DPO.

### Prompt-only reinforcement learning

    {"prompt": "Solve the equation and provide the final answer."}

prompt, query, or user-ending messages can be converted to the messages field
used by PPO, GRPO, and OPD.

### Plain text

    {"text": "A document used for language-model training."}

content can be mapped or automatically converted to text. Plain text is useful
for pretraining-style or full-sequence SFT.

### Pretokenized SFT

    {
      "input_ids": [101, 102, 103],
      "labels": [-100, 102, 103]
    }

input_ids must be accompanied by labels or loss_mask. Pretokenized rows bypass
text-format conversion but still receive contract validation.

Automatic detection rejects ambiguous rows. Set format explicitly when a row
matches more than one possible contract. dataset_strict defaults to true and
stops before training on an invalid row. Setting dataset_strict to false
filters invalid rows and records the filtered count in dataset provenance.

Multimodal content blocks, grounding objects, KTO labels, embedding datasets,
reranker datasets, and arbitrary remote Python dataset scripts are not yet part
of the guaranteed contract.

## Registering a custom dataset

An external dataset_info.json contains a JSON list. Each record must provide at
least one of dataset_path, hf_dataset_id, or ms_dataset_id.

    [
      {
        "dataset_name": "company_alpaca",
        "hf_dataset_id": "company/alpaca-hf",
        "ms_dataset_id": "company/alpaca-ms",
        "hf_revision": "main",
        "ms_revision": "master",
        "default_split": "train",
        "format": "alpaca",
        "columns": {
          "question": "instruction",
          "context": "input",
          "answer": "output"
        },
        "tags": ["sft", "internal"]
      }
    ]

Load the registry from YAML:

    data:
      dataset_info:
        - ./data/dataset_info.json
      train_dataset:
        - company_alpaca#500
        - ms::company_alpaca#500

The first alias selects hf_dataset_id. The second selects ms_dataset_id.
Source-level configuration overrides subset registration, and subset
registration overrides dataset-level defaults. Duplicate aliases and duplicate
provider IDs are rejected during startup.

JSON registration selects built-in converters only. A custom Python converter
must be loaded explicitly:

    from triotune.dataset import register_dataset_converter

    @register_dataset_converter("company_format")
    def convert_company_row(row):
        return {
            "messages": row["dialogue"],
            "metadata": row.get("metadata")
        }

Configure the plugin and its format:

    data:
      dataset_plugins:
        - ./plugins/company_dataset.py
      train_dataset:
        - source: ./data/company.jsonl
          format: company_format

Plugins execute Python code and should only be loaded from trusted files.

## Complete YAML usage

    model:
      name: Qwen/Qwen3.5-4B
      lora_rank: 32

    data:
      default_hub: huggingface
      dataset_info:
        - ./data/dataset_info.json
      train_dataset:
        - ./data/private_train.jsonl
        - alpaca_gpt4_en#500
        - ms::open_o1_sft#200
      valid_dataset:
        - source: openai/gsm8k
          subset: main
          split: test
          sample: 100
      test_dataset: []
      split_dataset_ratio: 0.0
      dataset_seed: 42
      dataset_strict: true
      max_length: 1024

    training:
      batch_size: 4
      max_steps: 100
      seed: 42

## Python API usage

Load one source and inspect its provenance:

    from triotune.dataset import load_registered_dataset

    loaded = load_registered_dataset("openai/gsm8k:main#10")
    print(loaded.data[0])
    print(loaded.provenance)

Load all configured roles:

    from triotune.dataset import load_dataset_bundle
    from triotune.trainer import SFTConfig

    config = SFTConfig(
        data={
            "train_dataset": [
                "./data/train.jsonl",
                "ms::AI-ModelScope/alpaca-gpt4-data-zh#500"
            ],
            "valid_dataset": [
                {
                    "source": "openai/gsm8k",
                    "subset": "main",
                    "split": "test",
                    "sample": 100
                }
            ]
        }
    )

    bundle = load_dataset_bundle(config.data, seed=config.training.seed)

One-call SFT construction:

    from triotune.trainer import SFTTrainer

    trainer = SFTTrainer.from_config(config)
    state = await trainer.train()

To provide in-memory data, construct the trainer directly instead of using
from_config. Supplying both configured sources and explicit in-memory rows is
rejected rather than resolved by an implicit precedence rule.

## CLI usage

Use a configuration file:

    triotune sft --config examples/sft/gsm8k_sft_args.yaml

Provide multiple training sources directly:

    triotune sft \
      --base-model Qwen/Qwen3.5-4B \
      --train-dataset openai/gsm8k:main#1000 \
      --train-shuffle true \
      --train-dataset ms::AI-ModelScope/alpaca-gpt4-data-zh#500 \
      --valid-dataset openai/gsm8k:main#100 \
      --valid-dataset-split test \
      --eval-steps 10 \
      --eval-batch-size 1 \
      --dataset-info ./data/dataset_info.json

Useful dataset CLI options are:

| Option | Meaning |
| --- | --- |
| --train-dataset | Repeatable training source |
| --valid-dataset | Repeatable validation source |
| --test-dataset | Repeatable test source |
| --train-dataset-split | Override the split for every CLI training source |
| --valid-dataset-split | Override the split for every CLI validation source |
| --train-shuffle | true or false; shuffle every CLI training source |
| --valid-shuffle | true or false; shuffle every CLI validation source |
| --dataset-info | Repeatable external registry path |
| --dataset-plugin | Repeatable trusted Python converter path |
| --default-hub | huggingface or modelscope; defaults to huggingface |
| --dataset-columns | Global source-to-normalized JSON column mapping |
| --split-dataset-ratio | Derive validation data when valid_dataset is empty |
| --dataset-seed | Dataset shuffle and split seed |
| --dataset-strict | true fails on malformed rows; false filters them |
| --eval-steps | Evaluate every N completed updates; zero disables periodic evaluation |
| --eval-before-train | true or false; evaluate before the first optimizer update |
| --eval-after-train | true or false; evaluate the final model |
| --eval-batch-size | Rows in one validation batch; defaults to training batch size |
| --eval-max-batches | Maximum batches in one validation pass |
| --completion-only-loss | true, false, or omitted for automatic paired-row behavior |
| --assistant-only-loss | true or false; train only assistant spans in messages data |
| --add-eos-token | true or false; add EOS to raw non-conversational rows |
| --weight-decay | AdamW weight decay submitted to PyTRIO |
| --grad-clip-norm | Remote global gradient-norm ceiling; zero disables it |
| --lr-scheduler | constant, linear, or cosine |
| --warmup-steps | Optimizer updates used for LR warmup |

CLI dataset options replace the corresponding YAML lists instead of appending
to them. Use --print-config to inspect the complete effective configuration.

The deprecated top-level train_dataset.path, valid_dataset.path, and --dataset
spellings remain accepted for one migration release. New and deprecated
spellings cannot be mixed.

## Runtime records

TrioTune reports dataset handling in separate phases:

    dataset_registry: loaded
    train_dataset_registration: resolved
    train_dataset: ready

Registry loading confirms that metadata is valid. Resolution confirms the
provider and ID. Ready confirms that loading, conversion, validation, and
sampling succeeded.

Resolved provider, dataset ID, subset, split, requested and resolved revision,
format, original row count, filtered row count, and final row count are stored
in run.json and included in SwanLab or TensorBoard run configuration. Static
dataset identity is not repeated as a scalar at every training step.
