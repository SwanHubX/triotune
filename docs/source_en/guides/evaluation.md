# Evaluation datasets

## Built-in benchmarks

| Alias | Data source | Configuration and split | Task | Scoring |
| --- | --- | --- | --- | --- |
| gsm8k | Hugging Face openai/gsm8k | main / test | English math word problems | Extract the numerical answer and calculate accuracy |
| mmlu | Hugging Face cais/mmlu | all / test | Multiple-choice knowledge questions across subjects | Zero-shot generation, score the option letter, report overall and per-subject accuracy |
| webshop | Prepared local WebShop official evaluation tasks | eval | Multi-turn shopping tasks | Workflow scoring, task success rate, and pass@k |

Use --benchmark to select a built-in benchmark. gsm8k and mmlu can run separately or together. The --max-examples option limits the number of rows for each benchmark. A suite run uses a new output directory. Each benchmark writes predictions and metrics to its own subdirectory. The suite root contains run.json with the run status and metrics.json with the completed metrics. Use --print-config to inspect the resolved data source and split.

WebShop runs independently through an Agent workflow. Provide prepared evaluation tasks and a workflow with a scorer. See the [Agent evaluation example](./training-and-evaluation.md#agent-evaluation).

## Custom datasets

Text evaluation can load rows from a local file or data Hub. Select the source with --dataset, provide an explicit --dataset-split, and include the prompt and reference fields required by the evaluator. Scoring can use exact match or a custom evaluator. See the [custom text evaluation example](./training-and-evaluation.md#text-evaluation).

## Python API

~~~python
from triotune.utils.evaluation import EvalRequest, evaluate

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

Inside an active event loop, await evaluate_async(request) and import evaluate_async. To evaluate a trained sampler checkpoint, set model.checkpoint to the sampler URI and provide the matching model.base_model.
