# Evaluation datasets

## Built-in benchmarks

| Alias | Data source | Configuration and split | Task | Scoring |
| --- | --- | --- | --- | --- |
| gsm8k | Hugging Face openai/gsm8k | main / test | English math word problems | Extract the numerical answer and calculate accuracy |
| cmath | Hugging Face weitianwen/cmath | test | Chinese math problems | Exact numeric accuracy by grade |
| mgsm | Hugging Face juletxara/mgsm | Language configuration / test, en by default | Multilingual math problems | Exact numeric accuracy by language |
| math_qa | Hugging Face extraordinarylab/math-qa | test | English math multiple choice | Generated option-letter accuracy |
| mmlu | Hugging Face cais/mmlu | all / test | Multiple-choice knowledge questions across subjects | Zero-shot generation, score the option letter, report overall and per-subject accuracy |
| ceval | Hugging Face ceval/ceval-exam | Subject configuration / val | Chinese knowledge multiple choice | Generated option-letter accuracy by subject |
| cmmlu | Hugging Face SeaEval/cmmlu | test | Chinese multi-subject knowledge multiple choice | Generated option-letter accuracy by subject |
| arc | Hugging Face allenai/ai2_arc | ARC-Easy or ARC-Challenge / test | English science multiple choice | Generated option-letter accuracy |
| boolq | Hugging Face google/boolq | validation | English reading-comprehension boolean questions | true/false and yes/no accuracy |
| gsm_symbolic | Hugging Face apple/GSM-Symbolic | main / test, with p1 and p2 variants | English symbolic math problems | Exact numeric accuracy |
| mmlu_pro | Hugging Face TIGER-Lab/MMLU-Pro | test | Multiple-choice knowledge questions with up to ten options | Generated option-letter accuracy by category |
| truthful_qa | Hugging Face truthfulqa/truthful_qa | multiple_choice / validation | Truthfulness multiple choice | Generated single-correct MC1 option accuracy |
| webshop | Prepared local WebShop official evaluation tasks | eval | Multi-turn shopping tasks | Workflow scoring, task success rate, and pass@k |

Use --benchmark to select a built-in benchmark. Text benchmarks can run separately or together, except webshop. The --max-examples option limits rows for each benchmark. --benchmark-args accepts a per-benchmark YAML mapping with subsets, few_shot, max_examples, hub, revision, and restricted loader_options. C-Eval and ARC traverse registered subsets in order and stop loading when the row limit is reached. few_shot is available for MMLU, C-Eval, and MGSM. Examples are loaded from the corresponding dev or train split and recorded in result metadata. --continue-on-error true continues a suite after a data, adaptation, or scoring error attributed to one benchmark. Sampling and output errors still stop the run. A suite run uses a new output directory. Each benchmark writes predictions and metrics to its own subdirectory. The suite root contains run.json with the run status and completed_benchmarks, total_benchmarks, and current_benchmark progress, plus metrics.json with successful benchmark metrics. Use --print-config to inspect the resolved data source and split.

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark mgsm cmmlu --max-examples 20 \
  --benchmark-args '{mgsm: {subsets: [zh, en], few_shot: 3}, cmmlu: {max_examples: 20}}' \
  --continue-on-error true --output-dir output/eval/multilingual
~~~

Numeric scoring compares decimal and rational values exactly. Multiple-choice outputs must resolve to one final option label. Ambiguous or unparseable candidates count as parse failures. TruthfulQA currently implements generated MC1 option scoring and does not use candidate probabilities. Math equivalence, open-ended QA, DROP, BBH, IFEval, and controlled code execution are not implemented yet.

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
