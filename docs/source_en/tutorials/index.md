# Training walkthrough

[中文](../../source_cn/tutorials/index.md) · [Documentation index](../index.md)

Work through one small training run, then use the same test set to compare a base model with your exported checkpoint. Each training tutorial includes a CLI command and a Python entry point. Pick either route for the first run, then try the other when you want to see how the options map to application code.

## Set up and run SFT

Sign in to PyTRIO and confirm that your account can train and sample with the model you plan to use. Run the bundled SFT example for one update, find the sampler URI, and generate a response from it. Then try your own prompt/completion rows and a separate validation file. [Installation and login](../get-started/installation.md) · [SFT quickstart](../get-started/quickstart.md) · [Bring your own data](../guides/datasets.md#train-on-your-own-data) · [Train SFT from Python](../interfaces/python-api.md#train-from-application-data)

## Practice with another training signal

Each exercise starts from the base models in its recipe. Use the small examples to learn which part of the data supplies the training signal.

- **GRPO.** Supply a question and a reward function. Inspect the scores of multiple responses to the same prompt and see how differences within that group drive the update. [GRPO exercise](grpo-gsm8k.md)
- **DPO.** Supply a prompt and two ranked answers. Read preference accuracy and reward margin on a separate validation pair. [DPO exercise](dpo-preference-training.md)
- **Prompt OPD.** Supply prompts and a fixed teacher. Follow how the teacher scores tokens sampled by the student, then locate the student's exported weights. [OPD exercise](opd-distillation.md)

## Compare base and trained weights

Set TRIOTUNE_EVAL_SAMPLER to the sampler URI from a completed run. Use the base model from that same run. The commands below use the first ten examples from the official GSM8K test split with the same token limit and seed. If your training data overlaps with GSM8K test, use a separate held-out set instead. The evaluation guide shows how to provide your own rows. [Prepare a held-out test file](../guides/training-and-evaluation.md#text-evaluation)

~~~bash
export TRIOTUNE_EVAL_SAMPLER='trio://YOUR_SAMPLER_URI'

uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --max-examples 10 --max-tokens 256 --seed 42 \
  --output-dir output/model-comparison/base

uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B --benchmark gsm8k \
  --checkpoint "$TRIOTUNE_EVAL_SAMPLER" \
  --max-examples 10 --max-tokens 256 --seed 42 \
  --output-dir output/model-comparison/trained
~~~

Check accuracy and parse_failures in each metrics.json, then inspect the corresponding predictions.jsonl rows to see which answers changed and which could be parsed. Choose fresh output directories when repeating the exercise. Ten rows and one update are enough to check the workflow. Use a larger held-out sample when measuring model quality. [Read evaluation outputs](../guides/logging-and-metrics.md#evaluation-runs)

## Extend the exercise to tool use

Run the Calculator workflow, inspect a tool call, and evaluate several attempts per task. The exercise shows where an Agent's task fields, tool output, and episode reward enter the training pipeline. [Calculator training](../services/agentrl/index.md#minimal-runnable-recipe) · [Agent evaluation](../guides/training-and-evaluation.md#agent-evaluation)
