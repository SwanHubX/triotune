# 评测数据集

## 内置评测数据集

| 别名 | 数据来源 | 配置与分片 | 题型 | 评分方式 |
| --- | --- | --- | --- | --- |
| gsm8k | Hugging Face 的 openai/gsm8k | main / test | 英文数学应用题 | 提取数值答案并计算准确率 |
| cmath | Hugging Face 的 weitianwen/cmath | test | 中文数学题 | 精确数值准确率，按年级分组 |
| mgsm | Hugging Face 的 juletxara/mgsm | 语言配置 / test，默认 en | 多语言数学题 | 精确数值准确率，按语言分组 |
| math_qa | Hugging Face 的 extraordinarylab/math-qa | test | 英文数学单选题 | 生成选项字母准确率 |
| mmlu | Hugging Face 的 cais/mmlu | all / test | 多学科知识单选题 | 零样本生成，按选项字母判分，报告总体和各学科准确率 |
| ceval | Hugging Face 的 ceval/ceval-exam | 学科配置 / val | 中文知识单选题 | 生成选项字母准确率，按学科分组 |
| cmmlu | Hugging Face 的 SeaEval/cmmlu | test | 中文多学科知识单选题 | 生成选项字母准确率，按学科分组 |
| arc | Hugging Face 的 allenai/ai2_arc | ARC-Easy 或 ARC-Challenge / test | 英文科学单选题 | 生成选项字母准确率 |
| boolq | Hugging Face 的 google/boolq | validation | 英文阅读理解判断题 | true/false、yes/no 判断准确率 |
| gsm_symbolic | Hugging Face 的 apple/GSM-Symbolic | main / test，支持 p1、p2 | 英文符号数学题 | 精确数值准确率 |
| mmlu_pro | Hugging Face 的 TIGER-Lab/MMLU-Pro | test | 多学科知识单选题，最多十个选项 | 生成选项字母准确率，按类别分组 |
| truthful_qa | Hugging Face 的 truthfulqa/truthful_qa | multiple_choice / validation | 真实性知识单选题 | 生成式 MC1 单正确选项准确率 |
| webshop | 本地准备的 WebShop 官方评测任务 | eval | 多轮购物任务 | 由工作流评分，统计任务成功率和 pass@k |

- **选择基准和题数。** 用 --benchmark 选择内置基准。文本基准可单独或组合运行，webshop 独立运行。--max-examples 限制每项基准的题数。
- **逐项配置。** 用 --benchmark-args 为每项文本基准单独配置子集、样本上限或数据加载选项。
- **少样本示例。** MMLU、C-Eval 和 MGSM 支持用 few_shot 在提示词中加入带答案的示例。
- **错误处理。** 组合运行时，--continue-on-error true 允许在某项基准遇到数据加载、适配或评分错误后继续运行其余基准。采样或写盘错误会终止整次运行。
- **输出与进度。** 为组合评测指定一个新的输出目录。各项基准的预测和指标写入以基准别名命名的子目录。根目录的 run.json 记录运行状态和 completed_benchmarks、total_benchmarks、current_benchmark 进度，metrics.json 汇总成功项的指标。
- **检查数据来源。** 用 --print-config 查看实际的数据来源和分片。

数值评分使用十进制和有理数精确比较。选择题要求最终答案为选项标签，歧义或无法解析的候选计入 parse_failures。TruthfulQA 当前实现的是生成式 MC1 选项协议，不读取候选概率。

### 扩展评测

| 别名 | 来源 | 配置与分片 | 评分 |
| --- | --- | --- | --- |
| math_500 | HuggingFaceH4/MATH-500 | test | LaTeX 等价 |
| competition_math | EleutherAI/hendrycks_math | 7 subjects / test | LaTeX 等价 |
| gsm8k_indic | sarvamai/gsm8k-indic | language / test (bn) | 精确数值 |
| svamp | MU-NLPC/Calc-svamp | default / test | 精确数值 |
| asdiv | EleutherAI/asdiv | asdiv / validation | 有序数值或文本匹配 |
| tabmwp | PromptPG | test | 选项或归一化答案 |
| sciq | extraordinarylab/sciq | test | 选项字母 |
| hellaswag | Rowan/hellaswag | validation | 选项字母 |
| winogrande | allenai/winogrande | winogrande_xl / validation | 选项字母 |
| piqa | extraordinarylab/piqa | validation | 选项字母 |
| commonsense_qa | extraordinarylab/commonsense-qa | validation | 选项字母 |
| race | ehovy/race | high, middle / test | 选项字母 |
| logi_qa | EleutherAI/logiqa | logiqa / test | 选项字母 |
| drop | EleutherAI/drop | validation | DROP 多片段 EM/F1 |
| bbh | lukaemon/bbh | 27 tasks / test | 生成终答匹配 |
| trivia_qa | mandarjoshi/trivia_qa | rc.nocontext / validation | 别名精确匹配 |
| ifeval | google/IFEval | train | 严格与宽松规则 |
| humaneval | openai/openai_humaneval | test | 隔离执行 Python 并计算 pass@k |
| mbpp | google-research-datasets/mbpp | full / test | 隔离执行 Python 并计算 pass@k |

数学等价需要 `math-verify[antlr4_13_2]==0.9.0`。DROP 需要 `lm-eval==0.4.13` 和 `scipy`。IFEval 需要 `lm-eval[ifeval]==0.4.13` 及 NLTK 的 `punkt_tab`（可用 `python -m nltk.downloader punkt_tab` 安装）。需要用 `uv run` 临时安装时，使用 `uv run --with <依赖> triotune eval ...`（带中括号的参数请加引号）。

TabMWP 使用固定版本的原始测试文件，校验 SHA-256 后缓存。可用该基准的 `loader_options.cache_dir` 指定缓存根目录。完成首次缓存后可设置 `HF_HUB_OFFLINE=1` 离线读取。

HumanEval 和 MBPP 需要支持非特权命名空间的 Linux、Bubblewrap 和 `/usr/bin/python3`。启动时先自检沙箱，候选代码在无网络的隔离进程内执行。每题候选数都达到 k 时才报告对应的 `pass@k`。

webshop 通过 Agent 工作流独立运行，需要提供准备好的任务文件和带评分器的工作流。[Agent 评测示例](./training-and-evaluation.md#agent-评测)

### 使用 --benchmark-args

--benchmark-args 接收一个 YAML 映射。第一层键是已通过 --benchmark 选中的文本基准别名，第二层是该基准的参数。命令行上用单引号包住整个映射。省略某个基准的配置时，沿用该基准的默认值和全局选项。此参数适用于单项和组合文本评测。

| 参数 | 用法 |
| --- | --- |
| subsets | 按顺序评测的子集列表。列表必须非空，子集名须由该基准支持且不能重复。支持 all 的基准应将 all 单独使用。例如，MGSM 可用 [zh, en]，ARC 可用 [ARC-Challenge]，GSM-Symbolic 可用 [p1, p2]。 |
| few_shot | 每道题提示词中加入的带答案示例数，默认 0。正整数仅适用于 MMLU、C-Eval 和 MGSM。MMLU 和 C-Eval 使用 dev 分片，MGSM 使用 train 分片。对应分组的独立示例不足时，该基准报错。 |
| max_examples | 此基准的评测样本总上限，须为正整数，并覆盖全局 --max-examples。多个子集共享同一个上限。 |
| hub | 基准已注册的数据提供方，例如 huggingface。数据集 ID 和评测分片由基准固定。 |
| revision | 数据 Hub 上的版本，例如分支、标签或提交哈希。固定版本的本地数据资产使用其注册版本。 |
| loader_options | 加载器选项映射。目前只允许非空路径 cache_dir，例如 {cache_dir: .cache/eval}。 |

未指定 subsets 时，使用该基准的默认子集配置。C-Eval 和 ARC 默认按注册顺序遍历子集。前面的子集用完样本额度后，后续子集不会加载。

指定 subsets 后，可在对应基准的 run.json 中查看 subset_coverage，确认每个子集实际评测了多少题。启用 few_shot 时，few_shot_examples 记录示例来源和样本 ID。

下面的命令为 MGSM 设定 [zh, en] 的加载顺序和每题 3 条示例，沿用全局的 20 题上限。CMMLU 的上限单独设为 10 题。

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark mgsm cmmlu --max-examples 20 \
  --benchmark-args '{mgsm: {subsets: [zh, en], few_shot: 3}, cmmlu: {max_examples: 10}}' \
  --continue-on-error true --output-dir output/eval/multilingual
~~~

也可以将相同的设置保存为 benchmark-eval.yaml。命令行的 --max-examples 对应文件中的 dataset.sample，逐项设置写在顶层 benchmark_args 下。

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

--print-config 只解析并显示配置，便于检查各基准的样本上限、子集和数据来源。确认后去掉该选项即可开始评测。同时使用 --config 和 --benchmark-args 时，命令行传入的映射会替换文件中的整个 benchmark_args 映射。

## 自定义数据集

### 准备 JSONL 测试集

创建 eval.jsonl，每行写一个 JSON 对象，包含题目和独立的参考答案。

~~~json
{"id":"math-1","prompt":"7 + 5 等于多少？只输出数字。","answer":"12"}
{"id":"math-2","prompt":"4 + 9 等于多少？只输出数字。","answer":"13"}
~~~

- prompt 是发给模型的题目，也可使用 query 或包含 role 和 content 的 messages 列表。
- answer 是用于评分的参考答案。使用 exact_match 时，答案必须是字符串，数字答案也要加引号。字段名可以自定，并通过 --reference-key 指定。
- id 可选。填写时，每条样本使用唯一的字符串或整数 ID。

### 用 CLI 运行

安装并登录后，在 eval.jsonl 所在目录运行以下命令。每次评测使用新的输出目录。

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --dataset ./eval.jsonl --dataset-split test \
  --evaluator exact_match --reference-key answer \
  --output-dir output/eval/custom-exact-match
~~~

对于这个本地 JSONL 文件，--dataset-split test 将文件里的所有样本标记为测试集。评测完成后，在 metrics.json 中查看 accuracy，在 predictions.jsonl 中查看逐条结果。精确匹配会统一大小写和空白，多余的文字或标点会影响得分。

使用数据 Hub 时，将 --dataset 换成数据集 ID，--dataset-split 填写实际的分片名，按需用 --dataset-subset 指定子集。需要自定义评分时，使用 --evaluator module:callable。

[测试集评测与训练前后对比](./training-and-evaluation.md#文本评测)

## Python 用法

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

已有事件循环时使用 await evaluate_async(request)，并导入 evaluate_async。评测训练导出的采样权重时，将 URI 填入 model.checkpoint，并在 model.base_model 中指定训练时使用的基础模型。
