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

- **Select benchmarks and sample counts.** Use --benchmark to select built-in benchmarks. Text benchmarks can run individually or together. The webshop benchmark runs independently. Use --max-examples to limit the number of examples per benchmark.
- **Configure individual benchmarks.** Use --benchmark-args to set subsets, sample limits, or data loading options for each text benchmark.
- **Use few-shot examples.** MMLU, C-Eval, and MGSM support few_shot to add examples with answers to the prompt.
- **Handle errors.** In a combined run, --continue-on-error true lets the remaining benchmarks run after a benchmark encounters a data loading, adaptation, or scoring error. Sampling and write errors stop the whole run.
- **Find outputs and progress.** Use a new output directory for a combined run. Each benchmark writes predictions and metrics to a subdirectory named after its alias. At the root, run.json records the run status and progress through completed_benchmarks, total_benchmarks, and current_benchmark. The metrics.json file summarizes successful benchmarks.
- **Check data sources.** Use --print-config to see the resolved data sources and splits.

Numeric scoring compares decimal and rational values exactly. Multiple-choice outputs must resolve to one final option label. Ambiguous or unparseable answers count toward parse_failures. TruthfulQA uses generated option labels for MC1 scoring.

### Extended benchmarks

| Alias | Source | Configuration and split | Scoring |
| --- | --- | --- | --- |
| math_500 | HuggingFaceH4/MATH-500 | test | LaTeX equivalence |
| competition_math | EleutherAI/hendrycks_math | 7 subjects / test | LaTeX equivalence |
| gsm8k_indic | sarvamai/gsm8k-indic | language / test (bn) | Exact numeric |
| svamp | MU-NLPC/Calc-svamp | default / test | Exact numeric |
| asdiv | EleutherAI/asdiv | asdiv / validation | Ordered numbers or exact text |
| tabmwp | PromptPG | test | Option label or normalized answer |
| sciq | extraordinarylab/sciq | test | Option label |
| hellaswag | Rowan/hellaswag | validation | Option label |
| winogrande | allenai/winogrande | winogrande_xl / validation | Option label |
| piqa | extraordinarylab/piqa | validation | Option label |
| commonsense_qa | extraordinarylab/commonsense-qa | validation | Option label |
| race | ehovy/race | high, middle / test | Option label |
| logi_qa | EleutherAI/logiqa | logiqa / test | Option label |
| drop | EleutherAI/drop | validation | DROP span EM/F1 |
| bbh | lukaemon/bbh | 27 tasks / test | Generated final answer match |
| trivia_qa | mandarjoshi/trivia_qa | rc.nocontext / validation | Alias exact match |
| ifeval | google/IFEval | train | Strict and loose rules |
| humaneval | openai/openai_humaneval | test | Isolated Python pass@k |
| mbpp | google-research-datasets/mbpp | full / test | Isolated Python pass@k |

Math equivalence requires `math-verify[antlr4_13_2]==0.9.0`. DROP requires `lm-eval==0.4.13` and `scipy`. IFEval requires `lm-eval[ifeval]==0.4.13` and the NLTK `punkt_tab` resource (`python -m nltk.downloader punkt_tab`). To install a dependency for a uv invocation, use `uv run --with <dependency> triotune eval ...` and quote requirements containing brackets.

TabMWP caches the original test file after verifying the SHA-256 for its fixed revision. Set `loader_options.cache_dir` for this benchmark to choose the cache root. Set `HF_HUB_OFFLINE=1` to reuse the populated cache offline.

HumanEval and MBPP require Linux with unprivileged namespaces, Bubblewrap, and `/usr/bin/python3`. A startup check verifies that candidates can run in an isolated process without network access. `pass@k` is reported once every problem has at least k candidates.

WebShop runs independently through an Agent workflow. Provide prepared evaluation tasks and a workflow with a scorer. See the [Agent evaluation example](./training-and-evaluation.md#agent-evaluation).

### Use --benchmark-args

The --benchmark-args option takes a YAML mapping. Each top-level key is the alias of a text benchmark selected with --benchmark, and its value is a mapping of options for that benchmark. On the command line, enclose the entire mapping in single quotes. Benchmarks without an entry inherit the global options and their own defaults. This option works for both individual and combined text evaluation runs.

| Option | Usage |
| --- | --- |
| subsets | An ordered list of subsets to evaluate. The list must contain at least one supported subset name, with no duplicates. For benchmarks that support all, use it on its own. For example, use [zh, en] for MGSM, [ARC-Challenge] for ARC, or [p1, p2] for GSM-Symbolic. |
| few_shot | The number of examples with answers to add to each prompt. The default is 0. Only MMLU, C-Eval, and MGSM accept a positive integer. MMLU and C-Eval use the dev split, and MGSM uses the train split. The benchmark reports an error if the relevant group has too few independent examples. |
| max_examples | A positive integer that caps the total number of evaluation examples for this benchmark. It overrides the global --max-examples value. All selected subsets share the same limit. |
| hub | The data provider registered for the benchmark, such as huggingface. The benchmark fixes the dataset ID and evaluation split. |
| revision | A version on the data hub, such as a branch, tag, or commit hash. Pinned local data assets use their registered revision. |
| loader_options | A mapping of loader options. The only supported option is cache_dir, which takes a non-empty path, such as {cache_dir: .cache/eval}. |

When you omit subsets, the benchmark uses its default subset configuration. C-Eval and ARC visit subsets in registry order by default. Once earlier subsets exhaust the sample limit, the run skips loading later subsets.

When you set subsets, check subset_coverage in the benchmark run.json for the number of questions evaluated in each subset. With few_shot enabled, few_shot_examples records the example source and row IDs.

The command below sets the MGSM subset order to [zh, en] and adds three examples to each prompt. MGSM inherits the global cap of 20 questions. CMMLU has its own cap of 10.

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark mgsm cmmlu --max-examples 20 \
  --benchmark-args '{mgsm: {subsets: [zh, en], few_shot: 3}, cmmlu: {max_examples: 10}}' \
  --continue-on-error true --output-dir output/eval/multilingual
~~~

You can also save the same settings in benchmark-eval.yaml. The CLI option --max-examples corresponds to dataset.sample in the file. Put per-benchmark options under the top-level benchmark_args key.

~~~yaml
model:
  base_model: Qwen/Qwen3.5-4B
benchmark: [mgsm, cmmlu]
dataset:
  sample: 20
benchmark_args:
  mgsm:
    subsets: [zh, en]
    few_shot: 3
  cmmlu:
    max_examples: 10
continue_on_error: true
output_dir: output/eval/multilingual
~~~

~~~bash
triotune eval --config benchmark-eval.yaml --print-config
~~~

The --print-config option resolves and displays settings so you can check each benchmark's sample limit, subsets, and data source. Remove that option to start evaluation. When you combine --config with --benchmark-args, the command-line mapping replaces the entire benchmark_args mapping from the file.

## Custom datasets

### Prepare a JSONL test set

Create eval.jsonl with one JSON object per line. Each object contains a question and its reference answer in separate fields.

~~~json
{"id":"math-1","prompt":"What is 7 + 5? Reply with just the number.","answer":"12"}
{"id":"math-2","prompt":"What is 4 + 9? Reply with just the number.","answer":"13"}
~~~

- The prompt field contains the question sent to the model. You can also use query or a messages list with role and content fields.
- The answer field contains the reference used for scoring. With exact_match, answers must be strings, so quote numeric answers too. To use a different field name, specify it with --reference-key.
- The id field is optional. When provided, use a unique string or integer ID for each example.

### Run from the CLI

After installing Triotune and signing in, run the following command from the directory containing eval.jsonl. Use a new output directory for each run.

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --dataset ./eval.jsonl --dataset-split test \
  --evaluator exact_match --reference-key answer \
  --output-dir output/eval/custom-exact-match
~~~

For this local JSONL file, --dataset-split test labels all examples in the file as test data. When evaluation finishes, check accuracy in metrics.json and per-example results in predictions.jsonl. Exact match normalizes case and whitespace. Extra words or punctuation can affect the score.

For a dataset hosted on a data hub, pass the dataset ID to --dataset and its actual split name to --dataset-split. Use --dataset-subset when you need to select a subset. For custom scoring, use --evaluator module:callable.

[Evaluate a test set and compare models before and after training](./training-and-evaluation.md#text-evaluation)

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
