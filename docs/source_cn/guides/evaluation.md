# 评测数据集

## 内置评测数据集

| 别名 | 数据来源 | 配置与分片 | 题型 | 评分方式 |
| --- | --- | --- | --- | --- |
| gsm8k | Hugging Face 的 openai/gsm8k | main / test | 英文数学应用题 | 提取数值答案并计算准确率 |
| mmlu | Hugging Face 的 cais/mmlu | all / test | 多学科知识单选题 | 零样本生成，按选项字母判分，报告总体和各学科准确率 |
| webshop | 本地准备的 WebShop 官方评测任务 | eval | 多轮购物任务 | 由工作流评分，统计任务成功率和 pass@k |

使用 --benchmark 选择内置基准。gsm8k 和 mmlu 可以单独或组合运行，--max-examples 限制每个基准的题数。组合评测使用新的输出目录，各项预测和指标写入同名子目录，根目录的 run.json 记录状态，metrics.json 汇总完成后的指标。用 --print-config 查看实际数据来源和分片。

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
