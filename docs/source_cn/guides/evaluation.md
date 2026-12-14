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

使用 --benchmark 选择内置基准。除 webshop 外，文本基准可以单独或组合运行，--max-examples 限制每项题数。--benchmark-args 接受逐项 YAML mapping，可配置 subsets、few_shot、max_examples、hub、revision 和受限的 loader_options。C-Eval 与 ARC 默认按注册顺序遍历子集，样本额度耗尽后停止加载。few_shot 目前适用于 MMLU、C-Eval 和 MGSM，示例从对应的 dev 或 train 分片读取，并写入结果 metadata。--continue-on-error true 仅在组合运行中继续可归属到单项的数据、适配或评分错误；采样和写盘错误仍会终止运行。组合评测使用新的输出目录，各项预测和指标写入同名子目录，根目录的 run.json 记录状态和 completed_benchmarks、total_benchmarks、current_benchmark 进度，metrics.json 汇总成功项。用 --print-config 查看实际数据来源和分片。

~~~bash
triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark mgsm cmmlu --max-examples 20 \
  --benchmark-args '{mgsm: {subsets: [zh, en], few_shot: 3}, cmmlu: {max_examples: 20}}' \
  --continue-on-error true --output-dir output/eval/multilingual
~~~

数值评分使用十进制和有理数精确比较。选择题要求最终答案为选项标签，歧义或无法解析的候选计入 parse_failures。TruthfulQA 当前实现的是生成式 MC1 选项协议，不读取候选概率。数学等价、开放式问答、DROP、BBH、IFEval 和受控代码执行尚未接入。

webshop 通过 Agent 工作流独立运行，需要提供准备好的任务文件和带评分器的工作流。[Agent 评测示例](./training-and-evaluation.md#agent-评测)

## 自定义数据集

文本评测可从本地文件或数据 Hub 加载题目。使用 --dataset 选择来源，显式指定 --dataset-split，并提供提示词和评分器所需的参考字段。评分可使用精确匹配或自定义评测器。[自定义文本评测示例](./training-and-evaluation.md#文本评测)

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
