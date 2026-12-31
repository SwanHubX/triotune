# Python API guide

[中文](../../source_cn/interfaces/python-api.md) · [Documentation index](../index.md)

Use the Python API when you need to compose data loading, reward functions, trainers, or Agent workflows in application code. For command-line recipes, start with the [CLI guide](./cli.md). The package exports the main trainer and config classes from `triotune` and `triotune.trainer`.

## Model weights API

Import the weights API with `from triotune import weights`. Install `triotune[weights]` for merge, conversion, and publishing dependencies. [CLI subcommands and options](./cli.md#model-weights)

| CLI subcommand | Python entry point | Required arguments | Return value |
| --- | --- | --- | --- |
| `weights download` | `weights.download()` | `checkpoint_id`, `output_dir` | `Path` to the extracted adapter directory or archive. |
| `weights merge` | `weights.build_hf_model()` or `weights.build_ms_model()` | `base_model`, `adapter_path`, `output_path` | `Path` to the merged model directory. The function selects the base source. |
| `weights adapter` | `weights.build_lora_adapter()` | `base_model`, `adapter_path`, `output_path` | `Path` to the PEFT LoRA adapter directory. |
| `weights publish` | `weights.publish_to_hf_hub()` or `weights.publish_to_ms_hub()` | `model_path`, `repo_id` | Repository URL as a string. The function selects the destination Hub. |
| `weights release` | `weights.release()` | `checkpoint_id`, `base_model`, `artifact`, `hub`, `repo_id`, `output_dir` | `ReleaseResult` with `checkpoint_id`, `artifact`, `local_path`, `hub`, `repo_id`, and `url`. |

### Release checkpoint weights

A release downloads a checkpoint, builds a merged model or PEFT adapter, and publishes it to Hugging Face or ModelScope.

```python
from triotune import weights

result = weights.release(
    checkpoint_id="ckpt_example",
    base_model="Qwen/Qwen3.5-4B",
    artifact="adapter",
    hub="huggingface",
    repo_id="namespace/finetuned-adapter",
    output_dir="./runs/weights-release",
)
print(result.local_path, result.url)
```

`weights.release()` uses Hugging Face as the default base source. For a merged model, pass `dtype` or `merge_strategy` to override the merge defaults, and set `trust_remote_code=True` if you need to execute custom model code. The effective build settings are checked against the manifest when retrying. Pass `show_progress=True` to show download bytes with a PyTRIO SDK that provides progress callbacks.

### Download, build, and publish separately

Use `weights.build_hf_model()`, `weights.build_ms_model()`, or `weights.release(artifact="merged", ...)` to merge a PyTRIO Qwen4-35B-A3B checkpoint. The default shard-based merge preserves the Qwen4 tokenizer and processor files. `merge_strategy="full"` requires a Transformers runtime that supports `qwen4_moe`. `weights.build_lora_adapter()` only reads the base configuration and exports expert parameters loadable with PEFT 0.22.

When downloading and merging in separate steps, pass `show_progress=True` to `weights.download` and either `weights.build_hf_model` or `weights.build_ms_model` to see transferred bytes and merge progress. On download, use `extract=False` to return the archive itself and `reuse_existing=True` to reuse a local archive and validate an already extracted adapter. Explicitly enabling `overwrite` or `resume` takes precedence. PyTRIO 0.2.9 and 0.2.10 can show progress for fresh downloads. Progress for resumed downloads requires PyTRIO 0.2.11 or newer.

```python
from triotune import weights

adapter_path = weights.download(
    checkpoint_id="ckpt_example",
    output_dir="./runs/checkpoints",
    reuse_existing=True,
    show_progress=True,
)
model_path = weights.build_ms_model(
    base_model="Qwen/Qwen3.5-4B",
    adapter_path=adapter_path,
    output_path="./runs/merged-model",
    show_progress=True,
)
url = weights.publish_to_ms_hub(
    model_path=model_path,
    repo_id="namespace/finetuned-model",
    model_card=weights.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
)
print(url)
```

Publishing defaults to a private repository. For a public repository, pass `private=False` to `publish_to_hf_hub()` or `release()`, or `visibility="public"` to `publish_to_ms_hub()`. All three accept `model_card=weights.ModelCardConfig(...)`. Use `weights.generate_model_card(config=...)` to preview the Markdown before publishing. Pass `api_key` for PyTRIO downloads and `token` for Hub publishing, or configure credentials through environment variables. [Credentials and model card files](./cli.md#model-weights)

## Train from application data

Use the trainer directly when your app already holds the rows in memory. Install Triotune and sign in to PyTRIO first. Save this script as train_sft.py and run it from the checkout with uv. [Installation and login](../get-started/installation.md)

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer


async def main():
    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 2, "max_steps": 1, "seed": 42},
        data={"max_length": 256, "completion_only_loss": True},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    trainer = SFTTrainer(
        args=config,
        train_dataset=[
            {"prompt": "What is 2 + 2?\nAnswer: ", "completion": "4"},
            {"prompt": "What is 3 + 5?\nAnswer: ", "completion": "8"},
        ],
        eval_dataset=[
            {"prompt": "What is 7 + 5?\nAnswer: ", "completion": "12"},
        ],
    )
    state = await trainer.train()
    print("steps:", state.global_step)
    print("validation loss:", state.metrics.get("eval/loss"))
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python train_sft.py
```

The two training rows are one batch. The separate evaluation row supplies a validation loss after the update. The returned state also contains the sampler URI on successful export. Use this URI with the original base model to [generate from the checkpoint](../get-started/quickstart.md#generate-with-the-exported-checkpoint). For local files or Hub data, follow the [Python dataset guide](../guides/datasets.md#python-api-usage) and construct the trainer with SFTTrainer.from_config.

## Shared public entry point

Import preparation, Datum builders, sampling adapters, scoring, and token accounting from triotune.api. triotune.dataset continues to export PreparedInput, MediaContext, text/image example types, and prepare_prompt, prepare_sft, prepare_preference, and prepare_rows. triotune.utils exports the shared Datum, scoring, and accounting helpers. Existing submodule imports remain supported; these paths refer to the same objects.

This function uses the caller's tokenizer and matching native processor to prepare image messages as a Datum. The processor determines expanded image lengths.

```python
from triotune.api import (
    MediaConfig, MediaContext, SupervisedLossInput, prepare_sft,
)


def prepare_image_datum(messages, tokenizer, processor):
    prepared = prepare_sft(
        {"messages": messages}, tokenizer,
        media=MediaContext(MediaConfig(enabled=True), processor=processor),
        assistant_only_loss=True,
    )
    return SupervisedLossInput(
        prepared.model_input, target_tokens=prepared.target_tokens,
    ).to_datum()
```

prepared.model_input and prepared.target_tokens are already shifted and aligned. Submit through PyTRIO TrainingClient.forward_backward with auto_shift=False, then optim_step. The example uses the existing positional input argument without changing the loss input keyword contract.

The CLI delegates training to the same Trainer: SFT uses prepare_sft and causal_datum; DPO, OPD, and PPO Datum construction uses completion_datum. Direct Python API calls share these preparation and alignment implementations. Public helper support for image inputs does not imply image support throughout every Trainer rollout; capability checks still apply.

## Build a completion Datum

triotune.api.completion_datum accepts integer tokens, PreparedInput, or an SDK ModelInput as the prompt, followed by text completion token IDs. It preserves image chunks and uses expanded model positions for the next-token shift, condition masks, and auxiliary padding. For a full sequence with already shifted targets, use causal_datum(full_input, target_tokens) from the same public entry point; it also accepts mixed image/text inputs.

causal_datum requires the final expanded position of the full sequence to be text. An image occupying even one position cannot be removed as the final token, and an empty text chunk after the image does not change this rule. Pass an image-final prompt to completion_datum(prompt, completion_tokens) to append a nonempty text completion before constructing the shifted input.

```python
from triotune.api import PreparedInput, completion_datum

prompt = PreparedInput.from_tokens([10, 11])
datum = completion_datum(prompt, [12, 13])
# Model input: [10, 11, 12]; target_tokens: [-100, 12, 13]

policy_datum = completion_datum(
    prompt, [12, 13],
    completion_mask=[True, False],
    logprobs=[-0.5, -0.7],
    advantages=[1.0, 2.0],
)
# target_tokens: [-100, 12, -100]; advantages: [0.0, 1.0, 0.0]
```

For image prompts, pass the PreparedInput returned by the shared preparation flow, with image position counts supplied by the processor. A prompt with five expanded positions and a two-token completion produces targets [-100, -100, -100, -100, 12, 13]. The first text target predicted from the last image position stays active; image targets use -100.

Use optional weights for supervised loss, or supply both logprobs and advantages for policy loss. These families cannot be combined. Each field and the optional boolean completion_mask must match the completion length. The builder pads condition fields with zero and zeroes masked completion fields. An all-false mask can produce a Datum with no active targets. Submit it to PyTRIO with auto_shift=False.

When constructing loss inputs directly or calling LossSpec.validate_datum, all loss fields must match the expanded model length. Image targets must be -100; explicit weights and advantages at ignored targets must be zero. Invalid lengths, nonzero ignored weights, and nonfinite numbers raise errors. The shared builder validates text numbers before masking them. SFT, DPO, OPD, and PPO Datum construction reuse these helpers; support for multimodal inputs in other training stages depends on the corresponding Trainer capability checks.

## Score completion tokens at expanded positions

score_completion(sampling_client, prompt_tokens, completion_tokens) and its async counterpart score_completion_async accept a PreparedInput, SDK ModelInput, or integer sequence as the prompt. Completion tokens must be a nonempty text token sequence. Both helpers preserve image chunks, append the full completion, call SDK compute_logprobs, and return one score per completion token. An optional model_input_factory still converts raw integer sequences only.

Use completion_logprobs when you already have the full-sequence sampling scores. Pass prompt=prepared to derive the completion offset from the actual expanded input. The legacy prompt_length parameter remains supported but must count expanded positions and cannot be supplied alongside prompt.

```python
from triotune.api import (
    PreparedInput,
    completion_logprobs,
    score_completion,
    score_completion_async,
)

prompt = PreparedInput.from_tokens([10, 11])
scores = completion_logprobs(
    [None, -0.1, -0.5, -0.25], prompt=prompt, completion_length=2,
)
assert scores == [-0.5, -0.25]


def score_with_client(sampling_client):
    return score_completion(sampling_client, prompt, [12, 13])


async def score_with_client_async(sampling_client):
    return await score_completion_async(sampling_client, prompt, [12, 13])
```

For image prompts, replace the example prompt with the PreparedInput from the shared preparation flow. If a prompt contains one text position and three image positions, SDK scores [None, None, None, None, -0.5, -0.25] yield completion scores [-0.5, -0.25]. The first text score after the image is retained.

SDK 0.2.13 permits None at the first and image prompt positions. The client adapter preserves the response; extraction keeps positions and their validity before selecting the completion. Do not replace None with zero or remove it beforehand. Each completion text target needs a finite, nonpositive score. Missing scores, NaN, infinity, and positive values raise errors identifying the expanded position and completion offset. This contract applies to full-sequence sampling scores; shifted training forward/custom loss outputs have a separate contract.

## Training scores and token accounting

Training forward(auto_shift=False) logprobs align with Datum target_tokens and must match the expanded model length. Custom loss receives one-dimensional PyTorch tensors built by the SDK. These outputs omit sampling's extra initial position and must not use the full-sequence sampling extractor. The SDK converts scores to tensors before invoking custom loss, so callbacks cannot recover None rejected by the SDK. For NaN/infinity delivered to a callback, Triotune excludes image and condition targets by their mask before loss arithmetic; nonfinite active text scores fail explicitly. Fully masked rows keep zero gradients; a PPO batch with no active actions still fails.

PPO proximal/native scoring, OPD ratio diagnostics, and critic marker readouts validate their own training targets. Masked tool text does not contribute to active policy scores. Optional diagnostics may be omitted entirely; supplied outputs must have aligned lengths and finite scores at active targets.

Count input compute and active text targets separately. compute_train_tokens includes expanded image positions and repeated submitted compute. compute_target_tokens counts text targets other than -100, excluding explicit zero weights. A zero advantage remains a valid action and does not define a mask. Chosen/rejected preference lengths and advantage vectors count completion text, excluding image padding. Sampling accounting prefers SDK usage; its fallback accepts prompt=prepared for expanded input positions and counts only generated text as output.

SDK output_tokens defaults to zero. When sequences are available and output usage is missing or zero, accounting falls back to the generated text token count across all sequences. Positive usage retains precedence. Empty generation counts as zero; an explicit zero without sequence details also remains zero. Invalid usage such as negative numbers or booleans raises an error.

```python
from triotune.api import (
    PreparedInput,
    completion_datum,
    compute_sample_tokens,
    compute_target_tokens,
    compute_train_tokens,
)

prompt = PreparedInput.from_tokens([10, 11])
datum = completion_datum(prompt, [12, 13], completion_mask=[True, False])
assert compute_train_tokens([datum]) == 3
assert compute_target_tokens([datum]) == 1
usage = compute_sample_tokens(
    {"output_tokens": 0, "sequences": [{"tokens": [12, 13]}]}, prompt=prompt,
)
assert (usage.input_tokens, usage.output_tokens) == (2, 2)
```

Use a prepared image prompt in the same calls. A prompt with one text and three image positions plus two completion tokens produces five training input positions; active targets still depend on the text completion mask.

## Choose how to connect

Python trainer classes use the PyTRIO service and the active PyTRIO credentials. Use the AgentRL OpenAI integration when your goal is to call Chat Completions or Responses through an external provider and run local tools. The integration also documents how to use a PyTRIO sampling snapshot for training and how to pass an existing SDK client. [Connect an OpenAI-compatible client](../services/agentrl/openai-integration.md#supply-your-own-provider-client)

## Name PyTRIO resources

SFT, DPO, OPD, PPO presets and Agent trainers accept a `pytrio` mapping or a `PyTRIOConfig` instance. Metadata requires PyTRIO 0.2.12 or newer. TrioTune sets labels when it creates a resource. Injected clients retain their original names. The trainer can still label weights it saves through them. See [resource fields and templates](configuration.md).

Each experiment copies the supplied `PyTRIOConfig` and its `ResourceMetadata` instances. Finish editing the configuration before creating a trainer. The trainer validates templates and SDK compatibility before connecting and takes a snapshot of resource labels and legacy fallbacks. Later edits only affect new trainers. On PyTRIO versions below 0.2.12, omit metadata fields or set them to `None`.

~~~python
from triotune.trainer import PyTRIOConfig, ResourceMetadata, SFTConfig

config = SFTConfig(
    model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
    pytrio=PyTRIOConfig(
        service_session=ResourceMetadata(display_name="SFT session"),
        training_run={"display_name": "GSM8K run", "description": "First run"},
        train_checkpoint={"display_name": "{algorithm}-{component}-{step:08d}"},
        sampler_weights={"display_name": "sample-{phase}-{step}"},
    ),
    checkpoint={"sampler": {"enabled": True, "save_every": 0}},
)
~~~

## Run benchmark evaluations from Python

~~~python
from triotune.utils.evaluation import EvalRequest, evaluate, evaluate_async

request = EvalRequest.from_dict({
    "model": {"base_model": "Qwen/Qwen3.5-4B"},
    "benchmark": ["gsm8k", "mmlu"],
    "dataset": {"sample": 10},
    "sampling": {"seed": 42},
    "output_dir": "output/eval/python-suite",
})
result = evaluate(request)
print(result.metrics["mmlu"]["accuracy"])
~~~

Run gsm8k, mmlu, cmath, mgsm, math_qa, ceval, cmmlu, arc, boolq, gsm_symbolic, mmlu_pro, truthful_qa, math_500, competition_math, gsm8k_indic, svamp, asdiv, tabmwp, sciq, hellaswag, winogrande, piqa, commonsense_qa, race, logi_qa, drop, bbh, trivia_qa, ifeval, humaneval, and mbpp separately or together. Configure webshop as a standalone Agent task with the eval split and a workflow. Set per-item subsets, few_shot, max_examples, hub, revision, and restricted loader_options in benchmark_args. continue_on_error applies only to multi-item text evaluations. EvalRequest uses the same fields as eval YAML. Inside an active event loop, use await evaluate_async(request). To evaluate trained sampler weights, set model.checkpoint to the exported sampler URI and provide the training model in model.base_model. The result contains run status, output directory, per-benchmark results, and metrics. See the [benchmark dataset guide](../guides/evaluation.md) for optional dependencies and runtime requirements.

## Minimal PPO-family example

The following example runs one GRPO update with an inline prompt. A real run requires PyTRIO credentials and access to the configured model.

```python
import asyncio

from triotune import PPOConfig, PPOTrainer


def reward_fn(*, row, completion, completion_ids):
    del completion_ids
    return float(completion.strip() == row["answer"])


async def main():
    config = PPOConfig.for_algorithm(
        "grpo",
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 1, "max_steps": 1},
        rollout={"num_generations": 2, "max_tokens": 128},
    )
    trainer = PPOTrainer(
        args=config,
        train_dataset=[{
            "messages": "What is 2 + 2? Reply with just the number.",
            "answer": "4",
        }],
        reward_fn=reward_fn,
    )
    state = await trainer.train()
    print("steps:", state.global_step)


asyncio.run(main())
```

`PPOTrainer.train()` manages initialization, sampling, scoring, updates, and reporter cleanup. For custom trajectory collection, call `initialize()`, use `step()` with validated trajectories, and close the trainer when the custom lifecycle is complete. See the [AgentRL training-data guide](../services/agentrl/rewards-and-trajectories.md) for this pattern in multi-turn workflows.

Before running this script, install the PPO extra as described in [PPO-family setup](../get-started/installation.md). Each of the two responses receives one point for the exact answer and zero otherwise. If both responses receive the same reward, this prompt provides no group-relative preference. Use varied prompts and inspect rewards before scaling up with the [GRPO walkthrough](../tutorials/grpo-gsm8k.md).

## Other trainers

| Goal | Public entry | Guide |
| --- | --- | --- |
| Supervised fine-tuning | SFTConfig, SFTTrainer | [SFT algorithm and recipe](../algorithms/sft.md) |
| Preference optimization | DPOConfig, DPOTrainer | [DPO algorithm and recipe](../algorithms/dpo.md) |
| On-policy distillation | OPDConfig, OPDTrainer | [OPD algorithm and recipe](../algorithms/opd.md) |
| Tool-using agents | AgentConfig, AgentTrainingLoop | [AgentRL guide](../services/agentrl/index.md) |

Use the [dataset guide](../guides/datasets.md) for row formats and normalization, and the [configuration guide](./configuration.md) to choose between preset and explicit configs. Implementation details belong in the [trainer reference](../../../triotune/trainer/README.md).
