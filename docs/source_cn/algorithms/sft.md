# SFT 指南与 GSM8K 案例

[English](../../source_en/algorithms/sft.md)
[文档目录](../index.md)

SFT 学习 GSM8K 的标准解答，并屏蔽题目部分的训练损失。首次运行小数据集可参考 [SFT 教程](../get-started/quickstart.md)。

## 运行示例

在训练命令中添加 `--train-checkpoint-display-name "sft-{component}-{step:08d}"`，即可按组件和步数命名 Train checkpoint。详见[资源名称配置](../interfaces/configuration.md)。

### 环境安装

在仓库根目录按[安装指南](../get-started/installation.md)准备依赖并登录 PyTRIO。训练还需要配置模型的访问权限。

### 快速启动

```bash
uv run python examples/sft/gsm8k_sft.py --config examples/sft/gsm8k_sft_args.yaml
```

运行前先完成[准备 GSM8K 数据](#准备-gsm8k-数据)。上述案例脚本只接受
--config，超参数在 YAML 中修改；正式 SFT CLI 还支持显式覆盖参数。

### SFT CLI 与实验日志

CLI 参数覆盖 YAML 中的同名设置。使用 SwanLab：

```bash
uv run triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to swanlab \
  --run-name gsm8k-sft-swanlab \
  --log-dir output/sft-swanlab \
  --logging-steps 10 \
  --max-steps 100
```

project、workspace 和 tags 继续在 YAML 的 reporting 模块中设置。使用
W&B 时安装可选依赖 `uv sync --extra wandb`，并通过 `wandb login` 完成认证；workspace
会作为 W&B entity 传递：

```bash
uv run --extra wandb triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to wandb \
  --run-name gsm8k-sft-wandb \
  --log-dir output/sft-wandb \
  --logging-steps 10 \
  --record-histograms true \
  --max-steps 100
```

使用 TensorBoard：

```bash
uv run --extra tensorboard triotune sft \
  --config examples/sft/gsm8k_sft_args.yaml \
  --report-to tensorboard \
  --run-name gsm8k-sft-tensorboard \
  --log-dir output/sft-tensorboard \
  --logging-steps 10 \
  --record-histograms true \
  --max-steps 100
```

在另一个终端启动 TensorBoard：

```bash
uv run --extra tensorboard tensorboard \
  --logdir output/sft-tensorboard \
  --host 127.0.0.1 \
  --port 6006
```

浏览器访问 http://127.0.0.1:6006。logging_steps 控制训练 scalar 和已启用
histogram 的写入周期；--record-histograms 只记录输入长度和监督 token 数，
不包含远端参数或梯度。使用 --report-to none 可关闭实验后端，终端进度和本地
JSONL 仍然保留。

### 配置接口

| 接口 | 用途 |
| --- | --- |
| SFTConfig(**settings) | 直接读取完整显式配置，案例采用此接口。 |
| SFTConfig.from_modules(settings) | 读取模块化配置字典，兼容部分旧式字段。 |

配置不含 algorithm 选择器或算法名包装；${model.name} 由 load_yaml_config 解析。完整配置见 [gsm8k_sft_args.yaml](../../../examples/sft/gsm8k_sft_args.yaml)。

## 核心配置参数

### 训练与监督

下表列的是案例配置值，不是全部库默认值。

| 参数 | 案例值 | 作用 |
| --- | --- | --- |
| model.name, model.lora_rank | Qwen/Qwen3.5-4B, 32 | PyTRIO 可训练基座模型和 LoRA rank。 |
| training.batch_size, max_steps, seed | 4, 100, 42 | batch 大小、优化器更新次数上限和客户端 seed。 |
| optimizer.learning_rate | 1e-4 | 策略/学生的 AdamW 学习率。 |
| optimizer.beta1, beta2, eps | 0.9, 0.95, 1e-8 | Adam 动量与数值稳定项。 |
| optimizer.weight_decay, grad_clip_norm | 0.0, 1.0 | 权重衰减与梯度范数上限；clip norm 为 0 关闭裁剪。 |
| data.train_dataset, data.valid_dataset | 见 YAML | 本地路径或 HF/ms:: Hub ID，详见数据集来源文档。 |
| train_dataset.split, valid_dataset.split | train, test | GSM8K 官方训练/测试文件对应的逻辑 split。 |
| train_dataset.max_examples, valid_dataset.max_examples | null, 100 | 加载/打乱后的样本数上限；null 保留全部记录。 |
| train_dataset.shuffle, valid_dataset.shuffle | false, false | 保持源数据顺序；true 表示打乱一次。 |
| train_dataset.seed, valid_dataset.seed | 42, 42 | shuffle 的种子；null 回退到 training.seed。 |
| train_dataset.loader_options, valid_dataset.loader_options | {}, {} | JSON loader 的额外参数；不要重复 data_files 或 split。 |

max_steps 统计全局优化器更新，每个 batch item 是一条经过聊天模板渲染的监督序列。未设置 training.epochs 时，有长度且支持索引的数据集会循环到 max_steps。设置 training.epochs 后按完整数据轮数结束，并优先于 max_steps。每轮独立保留短尾批。样本上限与 shuffle 由案例加载器执行。

### 准备 GSM8K 数据

案例读取本地 JSONL，不自动下载。以下 Python 代码准备官方 train/test 两个 split，已有文件直接复用。

与 AReaL 的 GSM8K SFT 案例一样，题目部分不参与 loss，标准解答参与监督；此处用聊天 prompt/completion 渲染，并将 #### 最终答案改为与 GRPO/PPO 一致的 boxed 格式。

```python
import json
from pathlib import Path
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
for split in ("train", "test"):
    path = Path(f"data/gsm8k_sft_{split}.jsonl")
    if path.exists():
        continue
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    with path.open("w", encoding="utf-8") as output:
        for row in dataset:
            reasoning, answer = row["answer"].rsplit("####", 1)
            answer = answer.strip().replace(",", "")
            item = {
                "prompt": [{"role": "user", "content": row["question"]
                    + r" Provide a numerical answer without units, written inside \boxed{}."}],
                "completion": [{"role": "assistant", "content": reasoning.strip()
                    + "\n" + rf"\boxed{{{answer}}}"}],
            }
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
```

JSONL 每行一条记录，最小格式如下：

```json
{
  "prompt": [{"role": "user", "content": "What is 1 + 1? Give the answer inside \\boxed{}."}],
  "completion": [{"role": "assistant", "content": "1 + 1 = 2.\n\\boxed{2}"}]
}
```

### 监督 mask 与异步执行

将一条数据渲染为 token $z_1,\ldots,z_T$ 后，SFT 最小化带 mask 的 next-token 交叉熵：

$$
\mathcal{L}_{\mathrm{SFT}}
=-\frac{1}{\sum_{t=1}^{T}m_t}
\sum_{t=1}^{T}m_t\log \pi_\theta(z_t\mid z_{<t}),
$$

其中，监督 target 的 $m_t=1$，被屏蔽 target 的 $m_t=0$。在这组成对数据中，data.completion_only_loss 将 prompt 位置设为 0、completion 位置设为 1。评估使用相同的 mask，perplexity 是监督 token 上的 $\exp(\mathcal{L}_{\mathrm{SFT}})$。

| 参数 | 案例值 | 作用 |
| --- | --- | --- |
| data.max_length | 1024 | 完整序列右截断后，必须至少保留一个监督 next-token target。 |
| data.dataset_text_field | text | 纯文本回退字段，此 GSM8K 成对数据不使用。 |
| data.completion_only_loss | true | 屏蔽题目 token；null 仅对成对数据自动开启。 |
| data.assistant_only_loss | false | 可选 assistant span mask，开启时需兼容的聊天模板。 |
| data.add_eos_token | true | 为纯文本补 EOS；聊天对使用模板终止 token。 |
| data.chat_template_kwargs | {enable_thinking: false} | prompt 与完整对话共用的模板选项。 |
| execution.max_in_flight | 32 | 限制待收集的 batch 数，1 关闭跨 batch 流水线。 |

成对聊天格式无需 assistant mask 支持即可屏蔽题目。若换成完整 messages 并只训练 assistant，则需 assistant_only_loss 和兼容模板。loss 构造前会执行右截断，因此 max_length 必须至少保留一个监督 target。请求保持 forward/backward → optimizer 顺序；max_in_flight 限制排队 batch，不表示独立优化器并发更新。

### Qwen4 多轮对话 SFT

仅在使用原生 Qwen4 tokenizer 训练多轮 messages，并且只监督 assistant 回复时，
需要同时设置 assistant_only_loss 为 true 和 template_name 为 qwen4_moe。
前者启用 assistant 区域的损失 mask，后者选择与 Qwen4 tokenizer 匹配的对话模板。
Triotune 不会根据模型名称自动选择模板。

其他 SFT 数据形式以及 RL 训练无需设置 template_name，沿用各自现有的数据和渲染方式。
配置示例：

```yaml
model:
  name: Qwen/Qwen4-35B-A3B
  trust_remote_code: true
data:
  template_name: qwen4_moe
  assistant_only_loss: true
  chat_template_kwargs:
    enable_thinking: false
```

Python 调用也可以向 SFTTrainer 传入 template_name="qwen4_moe"。
模板使用 Qwen4 原生编码器生成 token 和 assistant 区域 mask，使训练与模型的多轮对话格式保持一致。

需要在代码中单独渲染 Qwen4 对话 prompt 时，也可以显式选择同一模板：

```python
from triotune.template import select_template

template = select_template(tokenizer, "qwen4_moe")
messages = [{"role": "user", "content": "2 + 3 等于多少？"}]
prompt_ids = template.render(messages, add_generation_prompt=True)
```


## 核心概念与接口

### Trainer 生命周期

| 接口 | 功能与约定 |
| --- | --- |
| SFTTrainer(args=config, train_dataset=rows, eval_dataset=valid_rows) | 创建客户端；数据由案例加载，配置对象不负责打开文件。 |
| state = await trainer.train() | 训练、周期验证、最终保存和日志收尾。 |
| await trainer.step(rows) | 单批更新；自定义循环需自行管理最终保存和日志生命周期。 |
| await trainer.evaluate() | 对配置的验证记录评估，不进行优化器更新。 |

案例通过 asyncio.run 调用异步入口；同一 trainer 不应并发调用这些方法。

## Triotune 实现说明

- **评估：**evaluation.steps: 20、before_train: true、after_train: true；batch_size: 4、max_batches: 4 限制每轮验证规模。设 data.valid_dataset: [] 关闭验证。只做 forward，记录按有效监督 token 加权的 eval/loss、eval/perplexity，不是生成答案准确率。
- **日志：**reporting.report_to 支持 swanlab、tensorboard、wandb 或 null。SwanLab 使用 project、workspace、run_name 和 tags；W&B 将 workspace 映射为 entity，并使用 project、run_name 和 tags；TensorBoard 将事件写入 log_dir/run_name。null 关闭实验后端。logging_steps 统一控制训练 scalar 窗口和已启用的 histogram；record_histograms 开启本地输入长度与监督 token 分布，不表示远端参数或梯度。评估和最终摘要仍立即上报。
- **保存：**checkpoint.save_every: 20 按更新次数保存，0 仍保存最终训练状态；URI 记录在 checkpoint/path 和返回状态的 checkpoint_path。案例还启用了 checkpoint.sampler：enabled 开启推理权重导出，sampler.save_every 使用独立的 global step 周期，0 表示只导出最终权重；sampler.ttl_seconds 省略或为 null 时使用 PyTRIO 的保留策略。sampler URI 返回在 sampler_checkpoint_path 中，不包含优化器状态。

更多接口细节见[配置源码](../../../triotune/api/cli_args.py)和[trainer 实现](../../../triotune/trainer/sft_trainer.py)。
