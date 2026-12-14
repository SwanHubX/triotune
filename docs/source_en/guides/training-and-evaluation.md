# Inference and evaluation

[中文](../../source_cn/guides/training-and-evaluation.md) · [Documentation index](../index.md)

Use inference to inspect a model's responses and evaluation to score them against a reference or with an Agent workflow. Both use the PyTRIO sampling service. Run these examples from the repository root after installing Triotune and signing in. [Installation and login](../get-started/installation.md)

## Generate one response

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt 'What is 7 + 5? Reply with just the number.' \
  --max-tokens 32
```

Read the text in the first item of generations in the JSONL record printed to stdout. To use trained weights, add the sampler URI with the checkpoint option and keep the original base model ID. For a file of inputs, use the dataset and split options in place of the single prompt. [Inference options](../interfaces/cli.md#infer-text-generation-and-unscored-agent-runs)

## Text evaluation

Create a test file with one prompt and one string answer per row. Keep the answers in their own field so the model sees only the prompt. For this local file, the test split labels the rows you already put aside.

```bash
mkdir -p data/triotune-demo
cat > data/triotune-demo/eval.jsonl <<'JSONL'
{"prompt":"What is 7 + 5? Reply with just the number.","answer":"12"}
{"prompt":"What is 4 + 9? Reply with just the number.","answer":"13"}
JSONL

uv run triotune eval \
  --base-model Qwen/Qwen3.5-4B \
  --dataset data/triotune-demo/eval.jsonl --dataset-split test \
  --evaluator exact_match --reference-key answer \
  --max-tokens 32 --output-dir output/eval/exact-match
```

Exact match normalizes case and whitespace before comparing the strings. Extra words and punctuation can still cause a mismatch. With multiple generations per input, accuracy counts matching generations over all generations. Use a new output directory for each run. To compare base and trained weights, use the same held-out rows and sampling settings, and add the sampler checkpoint to the second run.

For GSM8K, select the built-in benchmark with the benchmark option. It loads the official Hugging Face test split and extracts numerical answers. A custom text evaluator can be selected with a module:callable reference, as described in the CLI guide. [Benchmark and evaluator options](../interfaces/cli.md#eval-text-and-agent-evaluation)

## Agent evaluation

Try the Calculator workflow on two bundled tasks. Each row supplies messages for the runner and an answer for the scorer. The CLI derives an ID from the source and row index when task_id is omitted. Add a unique task_id to each row if you want to match results after reordering the dataset.

```bash
uv sync --locked --extra ppo
PYTHONPATH=. uv run triotune eval \
  --task-type agent --base-model Qwen/Qwen3.5-4B \
  --dataset examples/agent/calculator/async_tasks.jsonl --dataset-split test \
  --workflow examples.agent.calculator.agent:calculator_workflow \
  --max-examples 2 --episodes-per-task 2 \
  --set 'agent.evaluation.pass_ks=[1,2]' \
  --output-dir output/eval/calculator
```

The scorer requires a successful calculator call and a correct final answer. Open the prediction records to inspect the tool calls. In the aggregate metrics, pass@1 estimates success on one attempt, and pass@2 estimates success within two attempts. The number of attempts per task must cover the largest requested k. When benchmarking a trained agent, use tasks held out from training. See the [Calculator workflow and scorer](../../../examples/agent/calculator/agent.py) for its implementation, and the [WebShop evaluation script](../../../examples/agent/webshop-tcod/eval/README.md) for a larger example.

## Results

Open predictions.jsonl for individual outputs and scores, metrics.json for aggregate results, and run.json to see whether the run finished. Prediction records can include the inputs and tool payloads. Use the repeatable omit-field option to exclude fields from persisted output. [File locations and failure states](./logging-and-metrics.md)
