# 推理与评测指南

[English](../../source_en/guides/training-and-evaluation.md) · [文档目录](../index.md)

推理用来查看模型的回答。评测会把生成结果与参考答案比较，或通过 Agent 工作流给整次任务打分。两者都使用 PyTRIO 采样服务。先安装并登录，再在仓库根目录执行示例。[安装与登录](../get-started/installation.md)

## 生成一条回答

```bash
uv run triotune infer \
  --base-model Qwen/Qwen3.5-4B \
  --prompt 'What is 7 + 5? Reply with just the number.' \
  --max-tokens 32
```

命令把一条 JSONL 记录写到 stdout，生成文本在 generations 列表的第一项。使用训练后的权重时，通过 checkpoint 参数传入 sampler URI，并继续使用训练时的基础模型 ID。要批量推理，用数据集和 split 参数代替单条 prompt。[推理参数](../interfaces/cli.md#文本推理与无评分-agent-运行)

## 文本评测

创建一个测试文件，每行包含一个 prompt 和一个字符串答案。把参考答案放在独立字段，模型只接收 prompt。对这个本地文件，test split 用来标明这些行属于已单独准备的测试数据。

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

精确匹配会统一大小写和空白再比较字符串，多余的文字和标点仍可能导致不匹配。每条输入生成多个回答时，accuracy 的分母是生成回答总数。每次评测使用新的输出目录。对比基础模型和训练后的模型时，保持测试样本和采样参数一致，第二次运行时加上 sampler checkpoint。

评测 GSM8K 时，可用 benchmark 参数选择内置基准。它会加载 Hugging Face 的官方测试集，并提取数值答案。自定义文本评分器可通过 module:callable 指定，接口与参数见 CLI 参考。[基准与评分器参数](../interfaces/cli.md#eval文本与-agent-评估)

## Agent 评测

先用 Calculator 工作流评估两条仓库自带任务。每行的 messages 交给执行器，answer 供评分器读取。省略 task_id 时，CLI 根据数据源和行号生成 ID。如果重排数据后仍要按任务对比结果，请给每行设置唯一的 task_id。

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

评分器要求至少一次成功的计算器调用，并且最终答案正确。逐条预测中可以查看工具调用，汇总指标中的 pass@1 估计一次尝试的成功率，pass@2 估计两次内至少成功一次的概率。每个任务的尝试数需达到要求的最大 k。衡量训练后 Agent 的表现时，应使用独立于训练集的任务。可查看 [Calculator 工作流与评分器实现](../../../examples/agent/calculator/agent.py)，以及较完整的 [WebShop 评测示例](../../../examples/agent/webshop-tcod/eval/README.md)。

## 结果文件

在 predictions.jsonl 中查看逐条输出和分数，在 metrics.json 中查看汇总结果，在 run.json 中确认运行状态。预测记录可能包含输入和工具参数，可重复传入 omit-field 参数来省略指定字段。[文件位置及失败状态](./logging-and-metrics.md)
