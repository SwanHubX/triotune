# Python API 指南

[English](../../source_en/interfaces/python-api.md) · [文档目录](../index.md)

当应用代码需要组合数据加载、奖励函数、trainer 或 Agent workflow 时，使用 Python API。命令行配方见 [CLI 使用指南](./cli.md)。主要 trainer 和 config 类从 `triotune` 或 `triotune.trainer` 导出。

## 模型权重 API

用 `from triotune import weights` 导入权重接口。安装 `triotune[weights]` 可获得合并、转换和发布所需的依赖。 [CLI 子命令与参数](./cli.md#模型权重)

| CLI 子命令 | Python 入口 | 必填入参 | 返回值 |
| --- | --- | --- | --- |
| `weights download` | `weights.download()` | `checkpoint_id`、`output_dir` | 解压后的 adapter 目录或归档的 `Path`。 |
| `weights merge` | `weights.build_hf_model()` 或 `weights.build_ms_model()` | `base_model`、`adapter_path`、`output_path` | 合并后的完整模型目录 `Path`。函数决定基座来源。 |
| `weights adapter` | `weights.build_lora_adapter()` | `base_model`、`adapter_path`、`output_path` | PEFT LoRA adapter 目录 `Path`。 |
| `weights publish` | `weights.publish_to_hf_hub()` 或 `weights.publish_to_ms_hub()` | `model_path`、`repo_id` | 仓库 URL 字符串。函数决定发布目的地。 |
| `weights release` | `weights.release()` | `checkpoint_id`、`base_model`、`artifact`、`hub`、`repo_id`、`output_dir` | `ReleaseResult`，含 `checkpoint_id`、`artifact`、`local_path`、`hub`、`repo_id`、`url`。 |

### 发布 checkpoint 权重

一次 release 会下载 checkpoint、构建完整模型或 PEFT adapter，再发布到 Hugging Face 或魔搭。

```python
from triotune import weights

result = weights.release(
    checkpoint_id="ckpt_example",
    base_model="Qwen/Qwen3.5-4B",
    artifact="adapter",
    hub="huggingface",
    repo_id="namespace/finetuned-adapter",
    output_dir="./runs/weights-release",
)
print(result.local_path, result.url)
```

`weights.release()` 的基座来源默认是 Hugging Face。构建完整模型时，可用 `dtype` 和 `merge_strategy` 覆盖合并默认值，需要执行自定义模型代码时可设置 `trust_remote_code=True`。有效的构建选项会用于校验重试时的 manifest。用 `show_progress=True` 可在支持进度回调的 SDK 上显示下载字节进度。

### 分步下载、构建与发布

PyTRIO 的 Qwen4-35B-A3B checkpoint 可通过 `weights.build_hf_model()`、`weights.build_ms_model()` 或 `weights.release(artifact="merged", ...)` 合并。默认按分片合并，并保留 Qwen4 的 tokenizer 和 processor 文件。`merge_strategy="full"` 需要能加载 `qwen4_moe` 的 Transformers。`weights.build_lora_adapter()` 会导出可用 PEFT 0.22 挂载的专家参数，只需读取基座配置。

分步下载和合并时，在 `weights.download` 和 `weights.build_hf_model` 或 `weights.build_ms_model` 中设置 `show_progress=True`，可查看下载字节数和合并进度。下载时设置 `extract=False` 可只返回归档，设置 `reuse_existing=True` 可复用本地归档并校验已解压的 adapter。显式启用 `overwrite` 或 `resume` 时，该次调用会走下载流程。PyTRIO 0.2.9 和 0.2.10 支持显示从头下载的进度，断点续传的进度需要 PyTRIO 0.2.11 或更高版本。

```python
from triotune import weights

adapter_path = weights.download(
    checkpoint_id="ckpt_example",
    output_dir="./runs/checkpoints",
    reuse_existing=True,
    show_progress=True,
)
model_path = weights.build_ms_model(
    base_model="Qwen/Qwen3.5-4B",
    adapter_path=adapter_path,
    output_path="./runs/merged-model",
    show_progress=True,
)
url = weights.publish_to_ms_hub(
    model_path=model_path,
    repo_id="namespace/finetuned-model",
    model_card=weights.ModelCardConfig(base_model="Qwen/Qwen3.5-4B"),
)
print(url)
```

发布默认使用私有仓库。公开仓库分别通过 `publish_to_hf_hub(private=False)`、`publish_to_ms_hub(visibility="public")` 或 `release(private=False)` 设置。`publish_to_hf_hub()`、`publish_to_ms_hub()` 和 `release()` 都接受 `model_card=weights.ModelCardConfig(...)`。可用 `weights.generate_model_card(config=...)` 在发布前预览 Markdown。下载可用 `api_key` 配置 PyTRIO 凭据，发布可用 `token` 配置 Hub 凭据，两者也可从环境变量读取。 [凭据与模型卡文件](./cli.md#模型权重)

## 用应用中的数据训练

应用已经持有训练样本时，可以直接把数据交给训练器。先安装 Triotune 并登录 PyTRIO，将脚本保存为 train_sft.py，再从仓库根目录用 uv 运行。[安装与登录](../get-started/installation.md)

```python
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer


async def main():
    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 2, "max_steps": 1, "seed": 42},
        data={"max_length": 256, "completion_only_loss": True},
        evaluation={"after_train": True},
        checkpoint={"sampler": {"enabled": True, "save_every": 0}},
    )
    trainer = SFTTrainer(
        args=config,
        train_dataset=[
            {"prompt": "What is 2 + 2?\nAnswer: ", "completion": "4"},
            {"prompt": "What is 3 + 5?\nAnswer: ", "completion": "8"},
        ],
        eval_dataset=[
            {"prompt": "What is 7 + 5?\nAnswer: ", "completion": "12"},
        ],
    )
    state = await trainer.train()
    print("steps:", state.global_step)
    print("validation loss:", state.metrics.get("eval/loss"))
    print("sampler:", state.sampler_checkpoint_path)


if __name__ == "__main__":
    asyncio.run(main())
```

```bash
uv run python train_sft.py
```

两条训练样本组成一批，单独的验证样本在更新后计算验证损失。成功导出后，返回状态还包含 sampler URI，可配合原基础模型[从 checkpoint 生成回答](../get-started/quickstart.md#使用导出的-checkpoint-生成文本)。需要读取文件或 Hub 数据时，按[Python 数据集指南](../guides/datasets.md#python-api-用法)在 data 配置中声明数据源，再用 SFTTrainer.from_config 创建训练器。

## 统一公开入口

图文准备、Datum 构造、采样适配、评分和 token 统计均可从 triotune.api 导入。triotune.dataset 继续导出 PreparedInput、MediaContext、文本/图文 example 类型以及 prepare_prompt、prepare_sft、prepare_preference、prepare_rows。triotune.utils 导出共享 Datum、评分和统计函数，原子模块的导入路径保持可用；这些入口引用同一对象。

下面使用调用者已有的 tokenizer 和对应的原生 processor，将含图片的 messages 转为 Datum；图片展开长度由 processor 确定。

```python
from triotune.api import (
    MediaConfig, MediaContext, SupervisedLossInput, prepare_sft,
)


def prepare_image_datum(messages, tokenizer, processor):
    prepared = prepare_sft(
        {"messages": messages}, tokenizer,
        media=MediaContext(MediaConfig(enabled=True), processor=processor),
        assistant_only_loss=True,
    )
    return SupervisedLossInput(
        prepared.model_input, target_tokens=prepared.target_tokens,
    ).to_datum()
```

prepared.model_input 和 prepared.target_tokens 已右移对齐；后续仍通过 PyTRIO TrainingClient.forward_backward（auto_shift=False）和 optim_step 执行。示例使用现有位置参数，不改变 loss input 的关键字契约。

CLI 将训练交给同一个 Trainer：SFT 使用 prepare_sft 和 causal_datum；DPO、OPD、PPO 的 Datum 构造使用 completion_datum。直接调用 Python API 使用相同的准备和对齐实现。公共函数支持图文输入不代表各 Trainer 的完整 rollout 均已支持图片，仍以能力检查为准。

## 构造 completion Datum

triotune.api.completion_datum 接受原整数序列、PreparedInput 或 SDK ModelInput 作为 prompt，completion 始终是文本 token ID。它保留图像 chunks，按视觉展开后的长度构造右移目标、条件掩码和辅助字段。已有完整序列及右移目标时，使用同一公开入口的 causal_datum(full_input, target_tokens)；它也接受图文输入。

causal_datum 要求完整序列的最后一个展开位置为文本；图片即使只有一个展开位置，也不能作为可移除的末尾 token，图片后的空文本 chunk 不改变这一限制。以图片结尾的 prompt 可交给 completion_datum(prompt, completion_tokens)，由它追加非空文本 completion 后完成右移构造。

```python
from triotune.api import PreparedInput, completion_datum

prompt = PreparedInput.from_tokens([10, 11])
datum = completion_datum(prompt, [12, 13])
# model input: [10, 11, 12]；target_tokens: [-100, 12, 13]

policy_datum = completion_datum(
    prompt, [12, 13],
    completion_mask=[True, False],
    logprobs=[-0.5, -0.7],
    advantages=[1.0, 2.0],
)
# target_tokens: [-100, 12, -100]；advantages: [0.0, 1.0, 0.0]
```

实际图文 prompt 使用统一 prepare 流程返回的 PreparedInput，图像位置数量由处理器确定。如果 prompt 含 5 个展开位置，两个 completion token 的目标为 [-100, -100, -100, -100, 12, 13]。图片末尾输出预测的首个文本目标保留有效；图片本身的目标为 -100。

weights 只用于监督损失；logprobs 和 advantages 必须一起提供，不能与 weights 混用。这些参数及可选布尔 completion_mask 的长度均为 completion 长度。共享构造会为条件位置补零，并将被 mask 的 completion 辅助字段置零；全 False mask 可以构造零有效目标 Datum。提交 PyTRIO 时使用 auto_shift=False。

直接构造 loss input 或调用 LossSpec.validate_datum 时，各 loss 字段长度必须等于模型展开位置数；图像目标必须为 -100，被忽略目标的显式 weights 和 advantages 必须为零。错误长度、非零忽略权重及非有限数值会明确报错。共享构造不会用零乘 NaN 来清理无效值，调用者应只提供有效的文本数值。SFT、DPO、OPD 和 PPO 的 Datum 构造复用上述实现；其他训练阶段的多模态支持以对应 Trainer 的能力检查为准。

## 按展开位置评分 completion

score_completion(sampling_client, prompt_tokens, completion_tokens) 和异步版本 score_completion_async 接受 PreparedInput、SDK ModelInput 或原整数序列作为 prompt。completion 始终是非空文本 token ID 序列。函数保留图像 chunks，追加完整 completion 后调用 SDK compute_logprobs，返回与 completion 一一对应的文本分数。model_input_factory 仍只转换原整数序列。

已经持有完整序列的采样评分时，可用 completion_logprobs 提取答案。推荐传 prompt=prepared，由输入中的实际展开位置确定偏移；旧参数 prompt_length 仍可用，但必须是展开长度，不能与 prompt 同时传入。

```python
from triotune.api import (
    PreparedInput,
    completion_logprobs,
    score_completion,
    score_completion_async,
)

prompt = PreparedInput.from_tokens([10, 11])
scores = completion_logprobs(
    [None, -0.1, -0.5, -0.25], prompt=prompt, completion_length=2,
)
assert scores == [-0.5, -0.25]


def score_with_client(sampling_client):
    return score_completion(sampling_client, prompt, [12, 13])


async def score_with_client_async(sampling_client):
    return await score_completion_async(sampling_client, prompt, [12, 13])
```

图文场景将示例中的 prompt 替换为统一 prepare 流程得到的 PreparedInput。例如 prompt 由 1 个文本位置和 3 个图像位置组成，SDK 返回 [None, None, None, None, -0.5, -0.25] 时，两个 completion 分数仍为 [-0.5, -0.25]，图片后的首个文本分数不会丢失。

SDK 0.2.13 的首位置和图像 prompt logprob 可以为 None。客户端适配层保留原始位置；提取函数先保留位置及有效性，再选择 completion。不要预先把 None 替换为零或删除它们。每个 completion 文本目标都必须有有限、非正的分数；缺失、NaN、无穷或正值会报错，并标明展开位置与 completion 内偏移。此契约适用于采样侧完整序列评分；训练 forward/custom loss 的右移输出应按其独立契约处理。

## 训练评分契约与 token 统计

训练 forward(auto_shift=False) 的 logprob 按 Datum 的 target_tokens 位置对齐，长度必须等于模型展开长度；custom loss 接收 SDK 构造的一维 PyTorch 张量。它们不包含采样评分的额外首位置，不能传给完整序列采样提取函数。SDK 在进入 custom loss 前即将结果转换为张量，因此回调不能恢复 SDK 已拒绝的 None。对于已交付回调的 NaN/无穷，Triotune 先按 target mask 排除图片和条件位置，再计算 loss；有效文本目标的非有限分数会明确失败。全掩码行保留零梯度；整个 PPO 批次没有有效 action 时仍报错。

PPO proximal/native、OPD ratio 诊断与 critic marker 读数也按各自训练目标校验。PPO masked 工具文本不参与有效策略评分。可选诊断输出整体省略时不生成该指标；提供输出后，错长度或有效目标缺分会明确失败。

输入计算量和有效文本目标分别统计：compute_train_tokens 包含图像展开位置及每次提交的重复计算；compute_target_tokens 只统计非 -100 且显式权重大于零的文本目标。advantage 为零仍是有效 action，不能作为掩码。preference 的 chosen/rejected 长度及 advantage 向量按 completion 文本计数，不包含图片 padding。采样统计优先使用 SDK usage，缺失时可传 prompt=prepared，从视觉展开长度计算输入，输出只数生成文本。

SDK 的 output_tokens 默认值为零。有返回序列且输出 usage 缺失或为零时，统计会回退到所有序列的生成文本 token 数；正数 usage 仍优先采用。空生成返回零；显式零且无序列详情也保留零。负数、布尔值等无效 usage 会报错。

```python
from triotune.api import (
    PreparedInput,
    completion_datum,
    compute_sample_tokens,
    compute_target_tokens,
    compute_train_tokens,
)

prompt = PreparedInput.from_tokens([10, 11])
datum = completion_datum(prompt, [12, 13], completion_mask=[True, False])
assert compute_train_tokens([datum]) == 3
assert compute_target_tokens([datum]) == 1
usage = compute_sample_tokens(
    {"output_tokens": 0, "sequences": [{"tokens": [12, 13]}]}, prompt=prompt,
)
assert (usage.input_tokens, usage.output_tokens) == (2, 2)
```

图文 prompt 可直接替换上例中的 prompt。若含 1 个文本位置、3 个图像位置及 2 个 completion token，对应训练输入为 5 个位置，有效目标仍由文本 completion mask 决定。

## 选择 API 接入方式

Python 训练器使用 PyTRIO 服务和当前 PyTRIO 凭据。若应用要通过外部服务调用 Chat Completions 或 Responses 并执行本地工具，可以使用 AgentRL 的 OpenAI 接入。接入指南还介绍如何复用已有 SDK client，以及如何将 PyTRIO 采样快照用于训练。[接入 OpenAI 兼容客户端](../services/agentrl/openai-integration.md#注入自己的服务客户端)

## 使用 Python 运行基准评测

~~~python
from triotune.utils.evaluation import EvalRequest, evaluate, evaluate_async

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

基准评测支持 gsm8k、mmlu、cmath、mgsm、math_qa、ceval、cmmlu、arc、boolq、gsm_symbolic、mmlu_pro、truthful_qa、math_500、competition_math、gsm8k_indic、svamp、asdiv、tabmwp、sciq、hellaswag、winogrande、piqa、commonsense_qa、race、logi_qa、drop、bbh、trivia_qa、ifeval、humaneval 和 mbpp 单独运行或组合运行。webshop 需要独立配置 Agent 任务、eval 分片和工作流。benchmark_args 可按项配置 subsets、few_shot、max_examples、hub、revision 和受限 loader_options；continue_on_error 只适用于多项文本评测。EvalRequest 使用与 eval YAML 相同的字段。已有事件循环时使用 await evaluate_async(request)。训练导出的 sampler URI 放入 model.checkpoint，并同时提供训练时使用的 model.base_model。结果对象包含运行状态、输出目录、逐项结果和指标。[基准评测数据集](../guides/evaluation.md)

## 在 Python 中配置训练

SFTConfig、PPOConfig、DPOConfig 和 OPDConfig 都接受嵌套字典。下表列出代码中常用的配置入口，完整字段和 YAML 结构可查阅[配置指南](./configuration.md)。

| 配置段 | 在 Python 中如何使用 |
| --- | --- |
| model、training | 用 model.name 和 lora_rank 选择模型与 LoRA rank，用 training.batch_size、max_steps 和 seed 设置批大小、总步数与随机种子。 |
| data | 在 data.train_dataset 和 data.valid_dataset 声明数据源。SFT 可用 SFTTrainer.from_config 加载，其他训练器可用 load_dataset_bundle 后传入数据。 |
| optimizer、evaluation | 在 optimizer.scheduler 设置学习率调度。在 evaluation 设置 before_train、after_train、steps、batch_size 和 max_batches，训练器从 eval_dataset 读取验证数据。 |
| checkpoint | save_every 控制 Train checkpoint 的周期保存。sampler.enabled、sampler.save_every 和 sampler.ttl_seconds 控制 sampler 导出。旧版 display_name 和 description 作为回退值。 |
| pytrio | 为会话、训练任务、Train checkpoint 和 sampler 权重分别配置名称与描述。 |
| reporting、output | 用 reporting.report_to 选择 SwanLab、TensorBoard 或 W&B，用 reporting.run_name 设置实验名，用 output.output_dir 设置产物路径。 |

SFT、DPO、OPD、PPO 系列和 Agent 训练都接受 `pytrio` 字典或 `PyTRIOConfig` 实例。设置元数据需要 PyTRIO 0.2.12 或更高版本。TrioTune 只在创建资源时设置元数据。外部注入的客户端保留原名，后续由训练器保存的权重仍可单独命名。

每份实验配置独立复制传入的 `PyTRIOConfig` 和各个 `ResourceMetadata` 实例。请在创建 Trainer 之前完成修改。Trainer 会在连接前重新检查模板和 SDK 版本，并固定本次运行的名称和描述，包括旧字段的回退值。后续修改原配置只影响新建的 Trainer。PyTRIO 低于 0.2.12 时，请省略这些字段或设为 `None`。

~~~python
from triotune.trainer import PyTRIOConfig, ResourceMetadata, SFTConfig

config = SFTConfig(
    model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
    pytrio=PyTRIOConfig(
        service_session=ResourceMetadata(display_name="SFT session"),
        training_run={"display_name": "GSM8K run", "description": "First run"},
        train_checkpoint={"display_name": "{algorithm}-{component}-{step:08d}"},
        sampler_weights={"display_name": "sample-{phase}-{step}"},
    ),
    checkpoint={"sampler": {"enabled": True, "save_every": 0}},
)
~~~

沿用上例的数据创建训练器后，训练结束可从返回状态读取 sampler_checkpoint_path。恢复已有训练时设置 checkpoint.resume_from，开启一轮新训练时可以用 checkpoint.weights_from 初始化模型。两种入口分别使用 Train checkpoint 或 manifest，以及 sampler URI，具体流程见[保存进度与断点续训](../guides/checkpoint-resume.md)。

当应用已经读入 YAML 时，可将映射交给对应配置类的 from_modules 方法。对于配置文件中的相对数据路径，先从预期的目录运行 Python，或在构造配置前把路径转成绝对路径。PPO 也可直接用 PPOConfig.for_algorithm(name, **overrides) 选择算法预设。

~~~python
from pathlib import Path

import yaml
from triotune.dataset import load_dataset_bundle
from triotune import PPOConfig, PPOTrainer


def build_trainer(reward_fn):
    settings = yaml.safe_load(Path("grpo.yaml").read_text(encoding="utf-8"))
    config = PPOConfig.from_modules(settings)
    datasets = load_dataset_bundle(config.data, seed=config.training.seed)
    return PPOTrainer(
        args=config,
        train_dataset=datasets.train,
        eval_dataset=datasets.validation,
        reward_fn=reward_fn,
    )
~~~

这段代码读取训练器字段。通过 Python 组合训练时，把奖励函数或 Agent workflow 作为对象交给对应入口。下面的 GRPO 示例给出了最小奖励函数。[GRPO 数据与奖励函数](../tutorials/grpo-gsm8k.md#准备数据)

## 最小 PPO 系列示例

下面的代码使用内联 prompt 运行一次 GRPO 更新。真实训练需要 PyTRIO 凭据和配置模型的访问权限。

```python
import asyncio

from triotune import PPOConfig, PPOTrainer


def reward_fn(*, row, completion, completion_ids):
    del completion_ids
    return float(completion.strip() == row["answer"])


async def main():
    config = PPOConfig.for_algorithm(
        "grpo",
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 1, "max_steps": 1},
        rollout={"num_generations": 2, "max_tokens": 128},
    )
    trainer = PPOTrainer(
        args=config,
        train_dataset=[{
            "messages": "What is 2 + 2? Reply with just the number.",
            "answer": "4",
        }],
        reward_fn=reward_fn,
    )
    state = await trainer.train()
    print("steps:", state.global_step)


asyncio.run(main())
```

`PPOTrainer.train()` 负责初始化、采样、评分、更新和 reporter 清理。若要自行组织轨迹采集，可调用 `initialize()`，用经过校验的轨迹调用 `step()`，并在自定义流程结束时关闭 trainer。多轮 workflow 的相关模式见 [AgentRL 训练数据指南](../services/agentrl/rewards-and-trajectories.md)。

运行脚本前，按 [PPO 系列安装说明](../get-started/installation.md)安装 PPO extra。两个采样回答分别评分，完全匹配参考答案得一分，其余得零分。如果两条回答奖励相同，这道题就没有组内相对偏好信号。扩大规模前，可先参考 [GRPO 教程](../tutorials/grpo-gsm8k.md)，用多样的题目检查奖励。

## 其他 trainer

| 目标 | 公共入口 | 指南 |
| --- | --- | --- |
| 监督微调 | SFTConfig、SFTTrainer | [SFT 算法与案例](../algorithms/sft.md) |
| 偏好优化 | DPOConfig、DPOTrainer | [DPO 算法与案例](../algorithms/dpo.md) |
| 在线蒸馏 | OPDConfig、OPDTrainer | [OPD 算法与案例](../algorithms/opd.md) |
| 工具调用 Agent | AgentConfig、AgentTrainingLoop、AgentOPDTrainingLoop | [AgentRL 指南](../services/agentrl/index.md) |

在 DPOConfig 中，用 reference.name 选择参考模型，用 objective.beta 设置偏好目标。在 OPDConfig 中，用 teacher.name 和可选的 teacher.model_path 指定单教师，并在 rollout、execution 和 objective 中配置采样和蒸馏。多教师通过 OPDTrainer 的 teachers、teacher_groups 和 teacher_group_key 参数传入，前两项分别接受 OPDTeacherSpec 和 OPDTeacherGroup 对象列表。

Agent PPO 系列把 PPOTrainer 和工作流交给 AgentTrainingLoop，Agent OPD 把 OPDTrainer 和工作流交给 AgentOPDTrainingLoop。可用 AgentConfig.from_dict 加载 limits、retry 和 evaluation 等设置。Agent PPO 系列的异步预取在 AgentConfig 中配置，Agent OPD 同步采集。

数据行格式和规范化方式见[数据集指南](../guides/datasets.md)，预设配置和显式配置的选择见[配置指南](./configuration.md)。实现细节见[训练器参考](../../../triotune/trainer/README_CN.md)。
