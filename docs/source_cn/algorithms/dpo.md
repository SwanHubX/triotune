# DPO 指南与 GSM8K 案例

[English](../../source_en/algorithms/dpo.md)
[文档目录](../index.md)

DPO 通过固定参考策略下的偏好对，学习提高 chosen 解答相对 rejected 解答的概率。可运行步骤见 [DPO 教程](../tutorials/dpo-preference-training.md)。

## 运行示例

在训练命令中添加 `--train-checkpoint-display-name "dpo-{component}-{step:08d}"`，即可按组件和步数命名 Train checkpoint。详见[资源名称配置](../interfaces/configuration.md)。

### 环境安装

在仓库根目录按[安装指南](../get-started/installation.md)准备依赖并登录 PyTRIO。训练还需要配置模型的访问权限。

### 快速启动

```bash
uv run python examples/dpo/gsm8k_dpo.py --config examples/dpo/gsm8k_dpo_args.yaml
```

运行前先完成[准备 GSM8K 数据](#准备-gsm8k-数据)。入口只接受 --config，超参数在 YAML 中修改。

### 配置接口

| 接口 | 用途 |
| --- | --- |
| DPOConfig(**settings) | 直接读取完整显式配置，案例采用此接口。 |
| DPOConfig.from_modules(settings) | 读取模块化配置字典，兼容部分旧式字段。 |

配置不含 algorithm 选择器或算法名包装；${model.name} 由 load_yaml_config 解析。完整配置见 [gsm8k_dpo_args.yaml](../../../examples/dpo/gsm8k_dpo_args.yaml)。

## 核心配置参数

### 训练与偏好数据

下表列的是案例配置值，不是全部库默认值。

| 参数 | 案例值 | 作用 |
| --- | --- | --- |
| model.name, model.lora_rank | Qwen/Qwen3.5-4B, 32 | PyTRIO 可训练基座模型和 LoRA rank。 |
| training.batch_size, max_steps, seed | 2, 100, 42 | batch 大小、优化器更新次数上限和客户端 seed。 |
| optimizer.learning_rate | 1e-5 | 策略/学生的 AdamW 学习率。 |
| optimizer.beta1, beta2, eps | 0.9, 0.95, 1e-8 | Adam 动量与数值稳定项。 |
| optimizer.weight_decay, grad_clip_norm | 0.0, 1.0 | 权重衰减与梯度范数上限；clip norm 为 0 关闭裁剪。 |
| data.train_dataset, data.valid_dataset | 见 YAML | 本地路径或 HF/ms:: Hub ID，详见数据集来源文档。 |
| train_dataset.split, valid_dataset.split | train, test | GSM8K 官方训练/测试文件对应的逻辑 split。 |
| train_dataset.max_examples, valid_dataset.max_examples | null, 100 | 加载/打乱后的样本数上限；null 保留全部记录。 |
| train_dataset.shuffle, valid_dataset.shuffle | false, false | 保持源数据顺序；true 表示打乱一次。 |
| train_dataset.seed, valid_dataset.seed | 42, 42 | shuffle 的种子；null 回退到 training.seed。 |
| train_dataset.loader_options, valid_dataset.loader_options | {}, {} | JSON loader 的额外参数；不要重复 data_files 或 split。 |

max_steps 统计全局优化器更新，每个 batch item 是一组 chosen/rejected 偏好对。未设置 training.epochs 时，有长度且支持索引的数据集会循环到 max_steps。设置 training.epochs 后按完整数据轮数结束，并优先于 max_steps。每轮独立保留短尾批。样本上限与 shuffle 由案例加载器执行。

### 准备 GSM8K 数据

案例读取本地 JSONL，不自动下载。以下 Python 代码准备官方 train/test 两个 split，已有文件直接复用。

GSM8K 原始数据没有偏好对。此案例将标准推理和正确答案作为 chosen 回答，再保持推理不变、将最终数字加 1 来构造 rejected 回答。这是用于演示的人工构造负例，不是人工偏好标注。

```python
import json
from decimal import Decimal
from pathlib import Path
from datasets import load_dataset

Path("data").mkdir(exist_ok=True)
for split in ("train", "test"):
    path = Path(f"data/gsm8k_dpo_{split}.jsonl")
    if path.exists():
        continue
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    with path.open("w", encoding="utf-8") as output:
        for row in dataset:
            reasoning, answer = row["answer"].rsplit("####", 1)
            answer = answer.strip().replace(",", "")
            wrong_answer = format(Decimal(answer) + 1, "f")
            item = {
                "messages": [{"role": "user", "content": row["question"]
                    + r" Provide a numerical answer without units, written inside \boxed{}."}],
                "chosen": reasoning.strip() + "\n" + rf"\boxed{{{answer}}}",
                "rejected": reasoning.strip() + "\n" + rf"\boxed{{{wrong_answer}}}",
            }
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
```

JSONL 每行一条记录，最小格式如下：

```json
{
  "messages": [{"role": "user", "content": "What is 1 + 1? Give the answer inside \\boxed{}."}],
  "chosen": "1 + 1 = 2.\n\\boxed{2}",
  "rejected": "1 + 1 = 2.\n\\boxed{3}"
}
```

### Reference 与偏好目标

| 参数 | 案例值 | 作用 |
| --- | --- | --- |
| reference.name | ${model.name} | 固定参考模型，token 到 ID 映射必须与策略相同。 |
| data.max_length | 2048 | prompt 加任一回答的长度上限，超长偏好对报错；null 不设上限。 |
| data.prompt_key | messages | 共同 prompt 的字段名。 |
| data.add_eos_token | true | 回答缺少 EOS 时补上。 |
| data.chat_template_kwargs | {enable_thinking: false} | 渲染 prompt 的模板参数。 |
| objective.beta | 0.1 | 缩放策略与 reference 偏好差距的正系数。 |

#### 成对偏好损失

对于 prompt $x$、chosen 回答 $y^+$ 和 rejected 回答 $y^-$，Triotune 先对回答 token 的 logprob 求和，并定义隐式奖励

$$
r_\theta(x,y)=\beta\left[\log \pi_\theta(y\mid x)-\log \pi_{\mathrm{ref}}(y\mid x)\right].
$$

成对目标函数为

$$
\mathcal{L}_{\mathrm{DPO}}=-\log \sigma\left(r_\theta(x,y^+)-r_\theta(x,y^-)\right).
$$

最小化该目标会提高 chosen 回答相对 rejected 回答的策略/reference 对数概率比。beta 缩放这一 margin，且必须为正。两个回答的求和都不计 prompt token，reference 始终不更新。有限的 data.max_length 会拒绝而非截断超长偏好对；请用实际 tokenizer 同时过滤两个候选，或设为 null。

## 核心概念与接口

### Trainer 生命周期

| 接口 | 功能与约定 |
| --- | --- |
| DPOTrainer(args=config, train_dataset=rows, eval_dataset=valid_rows) | 创建客户端；数据由案例加载，配置对象不负责打开文件。 |
| state = await trainer.train_async() | 训练、周期验证、最终保存和日志收尾。 |
| await trainer.step_async(rows) | 单批更新；自定义循环需自行管理最终保存和日志生命周期。 |
| await trainer.evaluate_async() | 对配置的验证记录评估，不进行优化器更新。 |

案例通过 asyncio.run 调用异步入口；同一 trainer 不应并发调用这些方法。
另有同步 train()、step()、evaluate()；异步应用使用上表方法。

## Triotune 实现说明

- **评估：**evaluation.steps: 20、before_train: true、after_train: true；batch_size: 2、max_batches: 4 限制每轮验证规模。设 data.valid_dataset: [] 关闭验证。用当前策略和固定 reference 评分，记录 eval/loss、eval/reward_accuracy、eval/reward_margin；偏好准确率不等于 GSM8K 解题准确率。
- **日志：**reporting.report_to 支持 swanlab、tensorboard、wandb 或 null。SwanLab 使用 project、workspace、run_name 和 tags；W&B 将 workspace 映射为 entity，并使用 project、run_name 和 tags；TensorBoard 将事件写入 log_dir/run_name。null 关闭实验后端。log_dir 还保存独立 JSONL 历史。logging_steps 控制训练指标聚合窗口。
- **保存：**checkpoint.save_every: 20 按更新次数保存，0 仍保存最终训练状态；URI 记录在 checkpoint/path 和返回状态的 checkpoint_path。案例还启用了 checkpoint.sampler：enabled 开启 policy 推理权重导出，sampler.save_every 使用独立的 global step 周期，0 表示只导出最终权重；sampler.ttl_seconds 省略或为 null 时使用 PyTRIO 的保留策略。sampler URI 返回在 sampler_checkpoint_path 中，不包含 reference 或优化器状态。

更多接口细节见[配置源码](../../../triotune/api/cli_args.py)和[trainer 实现](../../../triotune/trainer/dpo_trainer.py)。
