# Dataset sources and registration

[中文](../../source_cn/guides/datasets.md)
[Documentation index](../index.md)

Triotune can load local files, Hugging Face datasets, ModelScope datasets, and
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

## Contents

- [Train on your own data](#train-on-your-own-data)
- [Built-in registered datasets](#built-in-registered-datasets)
- [Supported source types](#supported-source-types)
- [Supported dataset formats](#supported-dataset-formats)
- [Registering a custom dataset](#registering-a-custom-dataset)
- [Complete YAML usage](#complete-yaml-usage)
- [Python API usage](#python-api-usage)
- [CLI usage](#cli-usage)
- [Runtime records](#runtime-records)

## Train on your own data

After the [SFT quickstart](../get-started/quickstart.md), replace the bundled rows with examples of the behavior you want to teach. Run the following commands from the repository root. Each line in a JSONL file is one JSON object. For prompt/completion SFT, the prompt supplies context and the completion is supervised by default.

```bash
mkdir -p data/triotune-demo

cat > data/triotune-demo/train.jsonl <<'JSONL'
{"prompt":"Classify as billing or delivery: I was charged twice.\nLabel: ","completion":"billing"}
{"prompt":"Classify as billing or delivery: My package is late.\nLabel: ","completion":"delivery"}
JSONL

cat > data/triotune-demo/valid.jsonl <<'JSONL'
{"prompt":"Classify as billing or delivery: Where is my parcel?\nLabel: ","completion":"delivery"}
JSONL
```

Preflight the local files before logging in or starting training. This uses the same dataset loader as the CLI. Expect two training rows and one validation row.

```bash
uv run python - <<'PY'
from triotune.api import DatasetSourcesConfig
from triotune.dataset import load_dataset_bundle

sources = DatasetSourcesConfig(
    train_dataset=["data/triotune-demo/train.jsonl"],
    valid_dataset=["data/triotune-demo/valid.jsonl"],
)
bundle = load_dataset_bundle(sources)
print("train:", len(bundle.train), "validation:", len(bundle.validation))
PY
```

After signing in to PyTRIO, use the files for one update and a final validation pass.

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/triotune-demo/train.jsonl \
  --valid-dataset data/triotune-demo/valid.jsonl \
  --batch-size 2 --max-steps 1 --eval-after-train true \
  --output-format json
```

The two training rows form one batch. The validation row measures how well the current model predicts the expected completion, and stays out of the update. Look for global step 1 and validation loss in the result. To experiment with repeatable settings and sampler export, save a YAML recipe. [Save a repeatable recipe](../interfaces/configuration.md#save-and-preview-a-recipe)

Use separate files for different row formats. For example, a DPO row needs both the preferred and rejected responses, while a GRPO row can carry an answer that only the reward function reads. Here are two separate JSONL examples.

```jsonl
{"messages":[{"role":"user","content":"How do I find my order?"}],"chosen":"Open Orders to see your tracking link.","rejected":"Your order might turn up eventually."}
```

```jsonl
{"messages":[{"role":"user","content":"What is 3 + 5? Reply with just the number."}],"answer":"8"}
```

The configuration determines which fields select the prompt and which fields the reward function reads. Compare the [DPO tutorial](../tutorials/dpo-preference-training.md) with the [GRPO tutorial](../tutorials/grpo-gsm8k.md) for examples.

### Reuse a file with different column names

Suppose an existing SFT file has question and answer columns. Set the mapping on that source so the loader can use the same file as prompt/completion data. The names on the left are the original columns. The values on the right are the names Triotune should read.

```yaml
data:
  train_dataset:
    - source: ./data/support.jsonl
      format: prompt_completion
      columns:
        question: prompt
        answer: completion
```

Use the same mapping for a validation source with the same columns. Keep the answer field separate when the data is for evaluation or reward scoring. In those workflows, the model should receive the question and the scorer should receive the answer.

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
valid_dataset is empty and split_dataset_ratio is positive, Triotune creates a
deterministic validation subset from the combined training data.

## Supported dataset formats

Column mapping runs before format detection and conversion. The mapping
direction is original column name to normalized column name.

Choose a row format based on the training signal your trainer expects.

| Workflow | What a row provides |
| --- | --- |
| SFT | Supervised text, chat messages, a prompt and completion, or pre-tokenized input_ids with optional labels. |
| DPO | A shared prompt with chosen and rejected responses. |
| PPO-family and GRPO | A prompt plus any fields the reward function reads. Keep reference answers in separate fields so they stay out of the rendered prompt. |
| Prompt OPD | A student prompt. The teacher scores the student's sampled response during training. |
| AgentRL | The task fields defined by the workflow. For standalone inference and evaluation, provide a unique task_id to preserve identity if rows are reordered. [Agent evaluation](./training-and-evaluation.md#agent-evaluation) |

### Triotune and OpenAI messages

Messages contain role and content fields. The data loader accepts strings or
ordered text/image/image_url blocks and normalizes both image forms to internal
image blocks.

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"}
      ]
    }

For an image, use an ordered content block list containing text and image blocks:

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image", "image": "images/cat.jpg"}
          ]
        },
        {"role": "assistant", "content": "A cat."}
      ]
    }

The image field specifies the image source. For local JSON or JSONL datasets,
relative image paths are resolved from the directory containing the data file;
in this example, the path is images/cat.jpg. You can also use the OpenAI-style
image block:

    {"type": "image_url", "image_url": {"url": "images/cat.jpg"}}

### Image SFT through CLI, Python, and HTTP

Set data.media.enabled: true to enable image input. Images are read during
preparation; loading datasets or previewing configuration does not fetch them.

Image mode currently rejects checkpoint.state_dir and checkpoint.resume_from:
image content behind a path or URL is not yet verified on resume.
Remote saves, sampler exports, and weights_from initialization of new runs
remain available. See [image SFT resume limitations](checkpoint-resume.md).

```yaml
model:
  name: your/image-training-model

data:
  train_dataset: [./train.jsonl]
  media:
    enabled: true
    allow_remote: false
    # Optional when the deployment ID differs from the local tokenizer/processor asset ID.
    # processor_model_id: organization/native-vision-processor
  assistant_only_loss: false

training:
  max_steps: 1
```

```bash
triotune sft --config vision.yaml
```

Use the messages example above in train.jsonl, or conversational prompt/completion
pairs. For example, a single-turn row that supervises only the answer is:

```json
{
  "prompt": [{"role": "user", "content": [
    {"type": "image", "image": "images/cat.jpg"},
    {"type": "text", "text": "What is in this image?"}
  ]}],
  "completion": [{"role": "assistant", "content": "A cat."}]
}
```

SFTTrainer uses shared prepare_sft preparation and the same supervision policies
as text SFT. With completion_only_loss set to null, prompt/completion pairs mask
the prompt by default; false supervises all available text targets. Messages
supervise all available text targets by default. To supervise assistant replies
across turns, set assistant_only_loss: true and use a native processor/template
that supports assistant masks. Combining both options supervises only assistant
spans within the completion. Image targets always use -100 and contribute no loss.

Datum construction preserves real ImageChunk objects, removes only the final
text input position, and uses labels[1:] as targets. The first answer token and
the template-provided EOS/end token are each supervised once. The chat template
owns terminators; add_eos_token does not append another one to image chats.
Image rows exceeding max_length raise an error rather than truncating images
or answers automatically.

Each local data file supplies its own image directory. Memory rows require
media.base_dir or absolute paths. Sources include paths, bytes, PIL, HF path/bytes
objects, data URLs, and explicitly enabled HTTP(S).
On the first image row, the trainer selects an adapter by exact model ID, then
obtains the SDK component once through `client.get_image_processor()` and reuses
the client's existing tokenizer.

| Model ID | SDK component adapter |
| --- | --- |
| `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-4B:peft:256k` | `_Qwen35SDKImageProcessorAdapter` |
| `Qwen/Qwen3.8-27B` | `_Qwen38SDKImageProcessorAdapter` |
| `Qwen/Qwen4-35B-A3B` | `_Qwen4SDKImageProcessorAdapter` |

ID matching ignores case and surrounding whitespace; model-name substrings do not
select an adapter. A matching mapping uses only its selected adapter. SDK lookup
or adapter incompatibility raises an error without falling back to another adapter.
Models without a matching mapping use a complete SDK processor or the shared
adapter combining the SDK image component with the tokenizer. The three Qwen
adapters share native patch counting: `get_number_of_image_patches(height, width)`
divided by the component's own `merge_size ** 2`, without hardcoded resizing settings.
Successful resolution is cached, and text-only rows never resolve image components.

Set `data.media.processor_model_id` for a separate local Transformers-compatible
asset, or inject a native processor through the Python trainer's `processor=`
argument. These explicit settings take precedence over SDK routing; deployment IDs
are never automatically treated as repository IDs. Conversation templates remain
independently selected through `data.template_name`, such as `qwen4_moe` for Qwen4.

```python
from transformers import AutoProcessor
from triotune.api import MediaConfig, SFTConfig
from triotune.dataset import MediaContext, prepare_sft
from triotune.trainer import SFTTrainer

async def train_images(rows, model_id):
    config = SFTConfig.from_modules({
        "model": {"name": model_id},
        "data": {"media": {"enabled": True, "base_dir": "/absolute/data"}},
        "training": {"max_steps": 1},
    })
    trainer = SFTTrainer(args=config, train_dataset=rows)
    try:
        return await trainer.train()
    finally:
        await trainer.close()

def prepare_one(row, tokenizer, processor_model_id):
    processor = AutoProcessor.from_pretrained(
        processor_model_id, tokenizer=tokenizer, local_files_only=True,
    )
    media = MediaContext(
        MediaConfig(
            enabled=True, base_dir="/absolute/data",
            processor_model_id=processor_model_id,
        ),
        processor=processor,
    )
    return prepare_sft(row, tokenizer, media=media)
```

This entry point does not filter model names with an allowlist. Each target deployment still needs its matching native processor/template, with image positions and visual-token counts checked separately. Current adapter status:

| PyTRIO deployment | Image processor/template status |
| --- | --- |
| Qwen/Qwen3.5-4B (64K) | One image SFT update, evaluation and checkpoint save passed on PyTRIO 0.2.13; per-image service counts still need separate verification |
| Qwen/Qwen3.5-4B (256K, `Qwen/Qwen3.5-4B:peft:256k`) | Pending separate validation; the 64K deployment does not establish this status |
| Qwen/Qwen3.8-27B | Native SDK processor/tokenizer checks passed locally; deployment training and per-image service counts still need separate verification |
| Qwen4-35B-A3B (`Qwen/Qwen4-35B-A3B`) | Native segments and SDK processor passed one image SFT update, evaluation and checkpoint save on PyTRIO 0.2.13; per-image service counts still need separate verification |

The one-update training checks ran on 2026-12-22 with LoRA rank 8 and sampler
weight exports disabled. The native component regression uses trusted local model
caches without downloading models or submitting training requests:

```bash
TRIOTUNE_TEST_NATIVE_IMAGE_MODELS=1 .venv/bin/python -m unittest discover -s tests -p test_processor_resolver.py
```

These states distinguish code adaptation from deployment acceptance; they do not indicate that the service models are unavailable. Record an image-training configuration as verified only after checking its target deployment's native processor/template and service token counts.


### Prepared SFT inputs and mixed batches

Python in-memory rows accept an explicit `model_input` (PreparedInput or SDK
ModelInput) with exactly one supervision field:

| Field | Length and meaning |
| --- | --- |
| labels | Full expanded input length, unshifted; image and ignored positions use -100. |
| target_tokens | Full expanded input length minus one, already labels[1:]. |

Both forms require the **complete input including its final text target**.
The shared Datum builder removes the last text input position without shifting
target_tokens again. For image results from prepare_sft, pass `example.input`
or `example.input.model_input`. The `example.model_input` property has already
removed the final position and must not be used as the complete input here.
The final position must be text. Every active label must match the text token
at its full-input position, with at least one active next-token target.

Prepared rows do not append EOS. Their labels define supervision, so
completion_only_loss does not infer prompt boundaries again. assistant_only_loss
requires raw conversations and cannot be enabled for prepared rows. Do not
combine labels and target_tokens, or combine model_input with input_ids,
messages, prompt/completion, or loss_mask. Image inputs require media to be
enabled and reject lengths above max_length. Text inputs retain joint right
truncation of inputs and labels.

```python
from triotune.dataset import MediaContext, prepare_sft
from triotune.api import MediaConfig

def prepare_sft_batch(image_row, tokenizer, processor):
    media = MediaContext(MediaConfig(enabled=True), processor=processor)
    example = prepare_sft(image_row, tokenizer, media=media)
    return [
        {"text": "A plain text example."},
        {"model_input": example.input, "labels": example.labels},
        {"model_input": example.input.model_input,
         "target_tokens": example.target_tokens},
        {"input_ids": [10, 11, 12], "labels": [-100, 11, 12]},
    ]
```

Here image_row uses image messages or conversational prompt/completion pairs.
Pass the returned rows directly as in-memory SFTTrainer data.
PreparedInput/ModelInput are runtime objects rather than serialized JSONL row
values. Legacy text input_ids remain supported. Training and validation use
the same preparation logic and accept mixed text/image batches. Validation
only calls forward; training retains forward_backward → optim → save ordering.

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

Grounding objects, KTO labels, embedding datasets, reranker datasets, and
arbitrary remote Python dataset scripts are not yet part of the guaranteed
contract.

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

Triotune reports dataset handling in separate phases:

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
