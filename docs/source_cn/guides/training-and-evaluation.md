# 推理与评测指南

[English](../../source_en/guides/training-and-evaluation.md) · [文档目录](../index.md)

推理用来查看模型的回答。评测会把生成结果与参考答案比较，或通过 Agent 工作流给整次任务打分。两者都使用 PyTRIO 采样服务。先安装并登录，再在仓库根目录执行示例。[安装与登录](../get-started/installation.md)

## 按训练算法选择评测方式

训练内验证用训练器自身的目标观察训练过程。独立评测固定测试集和采样参数，对比基础模型和训练后的 sampler 在任务上的表现。

| 训练方式 | 训练内验证数据与指标 | 独立评测 |
| --- | --- | --- |
| SFT | 带目标回答的监督样本。用 eval/loss 和 eval/perplexity 观察模型在监督 token 上的预测。 | 用留出提示词和参考答案评测生成结果。 |
| PPO 系列（包括 GRPO） | 带评分所需字段的提示词。验证时对生成结果应用训练配方的 reward，查看 eval/reward_mean。 | 在同一留出数据集上比较任务正确率，也可用自定义评分器。 |
| DPO | 同一个提示词对应 chosen 和 rejected。用 eval/reward_accuracy 查看策略相对参考模型更偏好 chosen 的比例，用 eval/reward_margin 查看平均奖励差。 | 在独立提示词上比较生成质量。偏好对验证使用训练器的 DPO 指标。 |
| Prompt OPD | 留出的提示词。用固定教师为学生生成结果评分，查看 eval/reverse_kl_sampled。 | 用参考答案衡量任务正确率，并与蒸馏指标一起看。 |
| Agent PPO 系列与 Agent OPD | 满足工作流输入要求的留出任务。看 eval/agent/pass@k、任务成功和工具错误。Agent OPD 的任务验证由工作流评分。 | 用相同工作流、任务和尝试次数，对比基础模型和训练后的 Agent。 |

### CLI 配置训练内验证

在各算法已有配方上提供 --valid-dataset。以下命令使用各自配方中的训练数据、模型和奖励函数、教师或工作流。将路径替换为自己的配方和留出数据。

~~~bash
uv run triotune sft --config sft.yaml \
  --valid-dataset data/sft-valid.jsonl --eval-after-train true

uv run triotune rl train --algorithm grpo --config grpo.yaml \
  --valid-dataset data/rl-valid.jsonl --eval-steps 10

uv run triotune rl train --algorithm dpo --config dpo.yaml \
  --valid-dataset data/preferences-valid.jsonl --eval-steps 10

uv run triotune rl train --algorithm opd --config opd.yaml \
  --valid-dataset data/prompts-valid.jsonl --eval-steps 10

uv run triotune agent train --algorithm grpo --config agent-grpo.yaml \
  --valid-dataset data/tasks-valid.jsonl --eval-steps 10 \
  --set agent.evaluation.num_generations=2 --set 'agent.evaluation.pass_ks=[1,2]'

uv run triotune agent train --algorithm opd --config agent-opd.yaml \
  --valid-dataset data/tasks-valid.jsonl --eval-steps 10 \
  --set agent.evaluation.num_generations=2 --set 'agent.evaluation.pass_ks=[1,2]'
~~~

用 evaluation.before_train 对比训练前基线，用 evaluation.after_train 在训练结束时验证。--eval-steps 10 每完成 10 步验证一次。较短的实验可保留训练结束验证。评估批大小和批数上限分别在 evaluation.batch_size 和 evaluation.max_batches 配置。[训练评估配置](../interfaces/configuration.md#模型训练优化器与评估)

### Python 调用训练器验证

构造训练器时传入 eval_dataset，并在配置的 evaluation 中设置验证时机。已有训练器或训练循环时，也可传入验证集单独执行下列调用。异步调用放在 async 函数内。

| 实例 | 调用 |
| --- | --- |
| SFTTrainer、PPOTrainer | await trainer.evaluate(valid_rows) |
| DPOTrainer、OPDTrainer | trainer.evaluate(valid_rows)，或 await trainer.evaluate_async(valid_rows) |
| AgentTrainingLoop、AgentOPDTrainingLoop | await loop.evaluate(valid_tasks) |

这些调用返回当前模型的指标。PPO 系列的 trainer 需要 reward_fn。Agent 循环使用工作流评分，AgentConfig.evaluation 可指定采样种子、每个任务的尝试数和 pass_ks。可从[应用数据训练示例](../interfaces/python-api.md#用应用中的数据训练)创建训练器，也可复用已有的 [Agent 训练循环](../services/agentrl/index.md#可运行示例)。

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

### 用同一测试集比较基础模型和训练后的权重

将 DEMO_SAMPLER_URI 设为训练结果中实际的 sampler_checkpoint_path。下面两次运行使用相同数据、随机种子和生成上限，仅第二次加载训练权重。输出目录各用一个新路径。

~~~bash
DEMO_SAMPLER_URI='trio://replace-with-your-sampler-uri'

uv run triotune eval --base-model Qwen/Qwen3.5-4B \
  --benchmark gsm8k --max-examples 10 --seed 42 --max-tokens 256 \
  --output-dir output/eval/gsm8k-base

uv run triotune eval --base-model Qwen/Qwen3.5-4B \
  --checkpoint "$DEMO_SAMPLER_URI" \
  --benchmark gsm8k --max-examples 10 --seed 42 --max-tokens 256 \
  --output-dir output/eval/gsm8k-tuned
~~~

用 metrics.json 对比 accuracy 和 parse_failures，再从 predictions.jsonl 查看出错的回答。若训练见过 GSM8K 官方测试样本，换用独立准备的测试集。 [导出 sampler 权重](./checkpoint-resume.md)

### 用 Python 对留出样本评分

下面用 PyTRIO SDK 在应用代码中采样并计算简单的精确匹配率。把 sampler_uri 设为训练导出的 URI，可复用相同样本测评训练后的模型。

~~~python
import pytrio
from triotune.dataset import render_prompt


def evaluate_answers(rows, sampler_uri):
    if not sampler_uri:
        raise ValueError("sampler_uri is required for trained-weight evaluation")
    service = pytrio.ServiceClient()
    sampler = service.create_sampling_client("Qwen/Qwen3.5-4B", model_path=sampler_uri)
    tokenizer = sampler.get_tokenizer()
    predictions = []
    for index, row in enumerate(rows):
        prompt = render_prompt(row["prompt"], tokenizer)
        result = sampler.sample(
            prompt=pytrio.ModelInput.from_ints(prompt.tokens),
            sampling_params=pytrio.SamplingParams(max_tokens=32, seed=42 + index),
        ).result()
        sequence = result.sequences[0]
        answer = sequence.text or tokenizer.decode(sequence.tokens)
        predictions.append(answer.strip().casefold() == row["answer"].strip().casefold())
    return sum(predictions) / len(rows)


held_out = [{"prompt": "What is 7 + 5? Reply with just the number.", "answer": "12"}]
print(evaluate_answers(held_out))
~~~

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

评测 Agent PPO 系列和 Agent OPD 导出的权重时，沿用这个命令，加入 --checkpoint 和对应的 sampler URI，并为每轮指定新输出目录。用 Python 评测当前训练器时，在构造循环时传入下列配置并调用对应的 evaluate 方法。

~~~python
from triotune.agentrl import AgentConfig

agent_config = AgentConfig(
    evaluation={"num_generations": 2, "seed": 42, "pass_ks": [1, 2]},
)
~~~

## 结果文件

在 predictions.jsonl 中查看逐条输出和分数，在 metrics.json 中查看汇总结果，在 run.json 中确认运行状态。预测记录可能包含输入和工具参数，可重复传入 omit-field 参数来省略指定字段。[文件位置及失败状态](./logging-and-metrics.md)
