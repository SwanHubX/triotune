# 数据集来源与注册

[English](../../source_en/guides/datasets.md)
[文档目录](../index.md)

Triotune 使用同一套配置契约加载本地文件、Hugging Face 数据集、
ModelScope 数据集和已注册别名。数据交给 Trainer 之前，会依次完成加载、
格式转换、校验、随机化和采样。

训练、验证和测试数据源明确分开：

    data:
      default_hub: huggingface
      train_dataset:
        - ./data/train.jsonl
        - openai/gsm8k:main#1000
        - ms::AI-ModelScope/alpaca-gpt4-data-zh#500
      valid_dataset:
        - source: openai/gsm8k
          subset: main
          split: test
          sample: 200
      test_dataset: []

train_dataset 参与梯度更新。valid_dataset 用于训练期间的验证及最佳 checkpoint
选择。test_dataset 仅供显式最终评测使用，不会影响训练决策。

## 目录

- [用自己的数据训练](#用自己的数据训练)
- [内置注册数据集](#内置注册数据集)
- [支持的数据源](#支持的数据源)
- [支持的数据集格式](#支持的数据集格式)
- [注册自定义数据集](#注册自定义数据集)
- [完整 YAML 用法](#完整-yaml-用法)
- [Python API 用法](#python-api-用法)
- [CLI 用法](#cli-用法)
- [运行记录](#运行记录)

## 用自己的数据训练

完成 [SFT 快速开始](../get-started/quickstart.md)后，可以用自己的样本替换仓库示例。以下命令在仓库根目录执行。JSONL 每行写一个完整的 JSON 对象。对于 prompt/completion 格式，prompt 提供上下文，默认只有 completion 参与监督损失计算。

```bash
mkdir -p data/triotune-demo

cat > data/triotune-demo/train.jsonl <<'JSONL'
{"prompt":"Classify as billing or delivery: I was charged twice.\nLabel: ","completion":"billing"}
{"prompt":"Classify as billing or delivery: My package is late.\nLabel: ","completion":"delivery"}
JSONL

cat > data/triotune-demo/valid.jsonl <<'JSONL'
{"prompt":"Classify as billing or delivery: Where is my parcel?\nLabel: ","completion":"delivery"}
JSONL
```

先在本地检查文件。下面使用 CLI 同一套数据加载器，登录前即可执行。预期读到两条训练样本和一条验证样本。

```bash
uv run python - <<'PY'
from triotune.api import DatasetSourcesConfig
from triotune.dataset import load_dataset_bundle

sources = DatasetSourcesConfig(
    train_dataset=["data/triotune-demo/train.jsonl"],
    valid_dataset=["data/triotune-demo/valid.jsonl"],
)
bundle = load_dataset_bundle(sources)
print("train:", len(bundle.train), "validation:", len(bundle.validation))
PY
```

登录 PyTRIO 后，用这两个文件完成一次更新，并在训练结束时运行验证。

```bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset data/triotune-demo/train.jsonl \
  --valid-dataset data/triotune-demo/valid.jsonl \
  --batch-size 2 --max-steps 1 --eval-after-train true \
  --output-format json
```

两条训练样本组成一个 batch。验证行用于衡量模型对预期回答的预测表现，不参与参数更新。运行后查看训练步数是否为 1，并检查验证损失。若要复用设置或导出 sampler 权重，可以把参数保存为 YAML 配方。[保存可重复使用的配方](../interfaces/configuration.md#保存并预览配方)

不同格式分别保存。例如，DPO 一行包含更偏好的回答和另一个备选回答，GRPO 的参考答案可以放在仅供奖励函数读取的字段中。以下两行分别写入不同的 JSONL 文件。

```jsonl
{"messages":[{"role":"user","content":"How do I find my order?"}],"chosen":"Open Orders to see your tracking link.","rejected":"Your order might turn up eventually."}
```

```jsonl
{"messages":[{"role":"user","content":"What is 3 + 5? Reply with just the number."}],"answer":"8"}
```

prompt 和奖励函数读取哪些字段由配置决定。可对照 [DPO 教程](../tutorials/dpo-preference-training.md)与 [GRPO 教程](../tutorials/grpo-gsm8k.md)中的示例。

### 复用列名不同的现有文件

如果现有 SFT 文件使用 question 和 answer 两列，可以在该数据源上配置映射，直接按 prompt/completion 格式读取。左侧是原文件的列名，右侧是 Triotune 要读取的字段名。

```yaml
data:
  train_dataset:
    - source: ./data/support.jsonl
      format: prompt_completion
      columns:
        question: prompt
        answer: completion
```

如果验证文件也使用这些列，为验证数据源设置相同的映射。对于评测或奖励打分场景，保留独立的答案字段，让模型读取问题，让评分器读取答案。

## 内置注册数据集

包内提供了一组常用且具有代表性的数据集注册信息。无 Hub 前缀的别名默认
选择 Hugging Face ID；在别名前添加 ms:: 则选择 ModelScope ID。

| 别名 | Hugging Face ID | ModelScope ID | 格式 | 常见用途 |
| --- | --- | --- | --- | --- |
| gsm8k | openai/gsm8k | — | Query/Response | 默认数学 SFT 数据集 |
| alpaca_gpt4_zh | llamafactory/alpaca_gpt4_zh | AI-ModelScope/alpaca-gpt4-data-zh | Alpaca | 中文 SFT |
| alpaca_gpt4_en | vicgalle/alpaca-gpt4 | AI-ModelScope/alpaca-gpt4-data-en | Alpaca | 英文 SFT |
| open_o1_sft | O1-OPEN/OpenO1-SFT | AI-ModelScope/OpenO1-SFT | 自动识别 | 推理 SFT |
| ultrachat_200k | HuggingFaceH4/ultrachat_200k | swift/ultrachat_200k | Messages | 多轮 SFT |
| orca_dpo_pairs | Intel/orca_dpo_pairs | swift/orca_dpo_pairs | Preference | DPO |
| human_like_dpo | HumanLLMs/Human-Like-DPO-Dataset | HumanLLMs/Human-Like-DPO-Dataset | Preference | DPO |
| math_lighteval | DigitalLearningGmbH/MATH-lighteval | AI-ModelScope/MATH-lighteval | Prompt | GRPO 和 PPO 系列训练 |
| zhihu_rlhf_3k | liyucheng/zhihu_rlhf_3k | AI-ModelScope/zhihu_rlhf_3k | Preference | 中文 DPO |
| verifiable_coding_python | open-r1/verifiable-coding-problems-python | open-r1/verifiable-coding-problems-python | Prompt | 代码 GRPO |
| math_instruct | TIGER-Lab/MathInstruct | AI-ModelScope/MathInstruct | Alpaca | 数学 CoT SFT |
| medical_o1_reasoning | FreedomIntelligence/medical-o1-reasoning-SFT | FreedomIntelligence/medical-o1-reasoning-SFT | Query/Response | 中英文医疗推理 SFT |
| sharegpt_gpt4 | — | AI-ModelScope/sharegpt_gpt4 | ShareGPT | 多语言多轮 SFT |
| cosmopedia_auto_math | HuggingFaceTB/cosmopedia | — | Text | auto_math_text 预训练式数据 |
| ms_agent_for_agentfabric | — | AI-ModelScope/ms_agent_for_agentfabric | 自动识别 | Agent messages 和多轮训练 |

使用内置别名：

    data:
      train_dataset:
        - alpaca_gpt4_zh#500
        - ms::open_o1_sft#200

第一个数据源使用 Hugging Face，第二个数据源使用 ModelScope。注册表只按
完整别名或完整 Hub ID 精确匹配，不会根据 ID 的最后一段进行猜测。

内置列表有意保持精简。任何符合格式要求的 Hub 数据集都可以不经过注册直接
使用。只有需要复用别名、字段映射、格式声明、revision 或双 Hub 映射时，
才需要注册数据集。

## 支持的数据源

本地数据支持 JSON、JSONL、NDJSON、CSV、Parquet、Arrow、TXT，以及包含
这些文件的目录。实际存在的路径始终作为本地数据源处理。

远端数据源简写语法如下：

    [hf::|ms::]dataset-id[:subset][#sample]

示例：

    openai/gsm8k:main#1000
    hf::openai/gsm8k:main#1000
    ms::AI-ModelScope/alpaca-gpt4-data-zh#500

前两个示例都使用 Hugging Face，因为默认 Hub 是 Hugging Face。ModelScope
必须通过 ms:: 或结构化配置中的 hub: modelscope 显式指定。Hugging Face
加载失败时不会静默切换到 ModelScope。

可选的 subset 部分用于选择 Hub dataset config，不表示 train、validation
或 test split。可选的 sample 部分表示完成格式转换和无效行过滤后，最多
保留多少条有效数据。

需要控制 split、revision、字段映射或确定性随机化时，使用结构化配置：

    data:
      train_dataset:
        - source: openai/gsm8k
          hub: huggingface
          subset: main
          split: train
          revision: main
          sample: 1000
          shuffle: true
          seed: 42
          format: response
          columns:
            question: query
            answer: response

结构化条目支持 source、hub、subset、split、revision、sample、shuffle、
seed、format、columns 和 loader_options。

配置 valid_dataset 时，split_dataset_ratio 必须为零。如果 valid_dataset
为空且 split_dataset_ratio 大于零，Triotune 会从合并后的训练数据中按照
固定随机种子切分验证集。

## 支持的数据集格式

字段映射先于格式识别和格式转换执行。映射方向是原始字段名到标准字段名。

根据训练流程需要的监督信号选择数据行格式。

| 训练流程 | 每行提供什么 |
| --- | --- |
| SFT | 监督文本、对话消息、prompt 与 completion，或预分词的 input_ids 和可选的 labels。 |
| DPO | 共享 prompt 及 chosen、rejected 两个回答。 |
| PPO 系列与 GRPO | prompt 和奖励函数读取的字段。将参考答案放在独立字段中，避免渲染进模型看到的 prompt。 |
| Prompt OPD | 学生模型的 prompt。教师在训练时为学生采样得到的回答打分。 |
| AgentRL | workflow 定义的任务字段。独立推理和评测可为每行提供唯一的 task_id，以便重排行后仍能按任务关联结果。[Agent 评测](./training-and-evaluation.md#agent-评测) |

### Triotune 和 OpenAI Messages

每条消息包含 role 和 content。数据加载层接受字符串或有序的
text/image/image_url 内容块，并将两种图片块统一为内部 image 块。

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"}
      ]
    }

包含图像时，将 content 写为内容块列表，按顺序放入文字和图片：

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {
          "role": "user",
          "content": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "image", "image": "images/cat.jpg"}
          ]
        },
        {"role": "assistant", "content": "A cat."}
      ]
    }

image 字段指定图片来源。本地 JSON/JSONL 数据集中的相对图片路径以数据文件
所在目录为基准，例如上例中的 images/cat.jpg。也可以使用 OpenAI 风格的图片块：

    {"type": "image_url", "image_url": {"url": "images/cat.jpg"}}

### 图像 SFT：CLI、Python 和 HTTP

设置 data.media.enabled: true 启用图像输入。图片在 prepare 时读取，
加载数据或预览配置不会下载图片。

图像模式目前不支持 checkpoint.state_dir 或 checkpoint.resume_from；
恢复时尚不能校验路径/URL 对应的图片内容，初始化会明确拒绝这两项设置。
远端模型保存、sampler 导出和 weights_from 新运行初始化仍可使用。
详见[图像 SFT 的恢复限制](checkpoint-resume.md)。

```yaml
model:
  name: your/image-training-model

data:
  train_dataset: [./train.jsonl]
  media:
    enabled: true
    allow_remote: false
    # 可选：部署 ID 与本地 tokenizer/processor 资源 ID 不同时显式填写。
    # processor_model_id: organization/native-vision-processor
  assistant_only_loss: false

training:
  max_steps: 1
```

```bash
triotune sft --config vision.yaml
```

train.jsonl 使用上面的 messages 图文格式；也支持会话形式的 prompt/completion。
例如，只监督答案的单轮样本可以写成：

```json
{
  "prompt": [{"role": "user", "content": [
    {"type": "image", "image": "images/cat.jpg"},
    {"type": "text", "text": "What is in this image?"}
  ]}],
  "completion": [{"role": "assistant", "content": "A cat."}]
}
```

SFTTrainer 通过共享 prepare_sft 准备图文样本，沿用文本监督规则：
completion_only_loss 为 null 时，prompt/completion 默认屏蔽 prompt；
显式设为 false 时监督所有可用文本目标。messages 默认监督所有可用文本目标，
若只监督各轮 assistant 回答，需设置 assistant_only_loss: true 并使用支持
assistant mask 的原生 processor/模板。两项同时开启时只监督 completion 内的
assistant 区域。图片目标始终为 -100，不参与 loss。

构造 Datum 时保留真实 ImageChunk，只移除完整输入的最后一个文本位置，
target 使用 labels[1:]；因此首个答案 token 和模板提供的 EOS/结束 token
各监督一次。图文聊天的结束 token 由模板负责，add_eos_token 不额外追加。
图文样本超过 max_length 时会报错，不自动截断图片或回答。

每个本地数据文件独立解析相对图片路径。内存数据需提供 media.base_dir 或绝对路径。
图片块支持路径、bytes、PIL、HF path/bytes 对象、data URL 和显式启用的 HTTP(S)。
Trainer 首次遇到图片时，按精确模型 ID 选择适配器，再获取一次
`client.get_image_processor()` 返回的 SDK 组件，并复用客户端已有的 tokenizer。

| 模型 ID | SDK 组件适配器 |
| --- | --- |
| `Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k` | `_Qwen35SDKImageProcessorAdapter` |
| `Qwen/Qwen3.8-27B` | `_Qwen38SDKImageProcessorAdapter` |
| `Qwen/Qwen4-35B-A3B` | `_Qwen4SDKImageProcessorAdapter` |

ID 匹配忽略大小写和首尾空白，不按模型名子串推断。命中映射后只使用选中的适配器；
SDK 获取失败或适配器不兼容时直接报错，不回退到其他适配器。未命中映射的模型使用
SDK 完整 processor，或通过通用适配器组合 SDK 图像组件与 tokenizer。
三个 Qwen 适配器共享原生 patch 计数逻辑：调用 SDK 组件的
`get_number_of_image_patches(height, width)`，除以组件自身的 `merge_size ** 2`
得到视觉 token 数，不硬编码图片缩放配置。成功解析的 processor 会缓存复用，
纯文本样本不会触发图像组件解析。

若使用单独的本地 Transformers 兼容资源，填写 `data.media.processor_model_id`；
原生 processor 可通过 Python Trainer 的 `processor=` 参数注入。这两种显式配置
优先于上述 SDK 路由；部署 ID 不会自动被当作资源仓库。对话模板仍通过
`data.template_name` 独立选择，例如 Qwen4 的 `qwen4_moe`。

```python
from transformers import AutoProcessor
from triotune.api import MediaConfig, SFTConfig
from triotune.dataset import MediaContext, prepare_sft
from triotune.trainer import SFTTrainer

async def train_images(rows, model_id):
    config = SFTConfig.from_modules({
        "model": {"name": model_id},
        "data": {"media": {"enabled": True, "base_dir": "/absolute/data"}},
        "training": {"max_steps": 1},
    })
    trainer = SFTTrainer(args=config, train_dataset=rows)
    try:
        return await trainer.train()
    finally:
        await trainer.close()

# 独立 prepare：使用与 tokenizer 配套的 Transformers 兼容资源 ID。
def prepare_one(row, tokenizer, processor_model_id):
    processor = AutoProcessor.from_pretrained(
        processor_model_id, tokenizer=tokenizer, local_files_only=True,
    )
    media = MediaContext(
        MediaConfig(
            enabled=True, base_dir="/absolute/data",
            processor_model_id=processor_model_id,
        ),
        processor=processor,
    )
    return prepare_sft(row, tokenizer, media=media)
```

该入口不按模型名称白名单筛选；目标模型仍须提供与自身部署匹配的原生 processor/template，且其图片位置和视觉 token 计量需要单独核验。当前适配进度如下：

| PyTRIO 部署 | 图像 processor/template 状态 |
| --- | --- |
| Qwen/Qwen3.5-4B（64K） | PyTRIO 0.2.13 图像 SFT 单步训练、评估和 checkpoint 保存通过；服务逐图计量待单独核验 |
| Qwen/Qwen3.5-4B（256K，`Qwen/Qwen3.5-4B:peft:256k`） | 待单独核对；不能由 64K 部署推断 |
| Qwen/Qwen3.8-27B | 原生 SDK processor/tokenizer 本地验证通过；部署训练及服务逐图计量待单独核验 |
| Qwen4-35B-A3B（`Qwen/Qwen4-35B-A3B`） | 原生 segment 模板与 SDK processor 已通过 PyTRIO 0.2.13 单步图像 SFT、评估和 checkpoint 保存；服务逐图计量待单独核验 |

以上单步训练验证于 2026-12-22 执行，LoRA rank 为 8，并关闭 sampler 权重导出。
本地原生组件回归使用已信任的模型缓存，不下载模型或提交训练请求：

```bash
TRIOTUNE_TEST_NATIVE_IMAGE_MODELS=1 .venv/bin/python -m unittest discover -s tests -p test_processor_resolver.py
```

这些状态区分代码适配与部署验收，不表示上述服务模型不可用；只有完成目标部署的原生 processor/template 与服务计量核对后，才记录为已验证图像训练配置。


### SFT 的预处理输入与混合 batch

Python 内存行支持显式传入 `model_input`（PreparedInput 或 SDK ModelInput），
配合以下两种监督字段之一：

| 字段 | 长度与含义 |
| --- | --- |
| labels | 与完整输入展开长度相等，尚未右移；图片和不监督的位置为 -100。 |
| target_tokens | 完整输入展开长度减一，已经是 labels[1:]。 |

两种形式都必须传入**包含最后一个文本目标的完整输入**。共享 Datum 构造器
会去掉输入最后一个文本位置，不再右移 target_tokens。
使用 prepare_sft 的图文返回值时，应传 `example.input` 或
`example.input.model_input`；`example.model_input` 已移除了最后一个位置，
不能作为这里的完整输入。输入最后一个位置必须是文本，每个有效标签须与原位置
的文本 token 一致，并至少保留一个有效 next-token 目标。

预处理输入不补 EOS；传入的标签决定监督范围，completion_only_loss 不再重新推断
prompt 边界。assistant_only_loss 需要原始对话，不能对预处理行再次开启。
labels 与 target_tokens 不能同时填写，也不能与 input_ids、messages、
prompt/completion 或 loss_mask 混用。图文输入需启用 media，超过 max_length
会报错；纯文本输入仍按原规则将输入和标签一起右截断。

```python
from triotune.dataset import MediaContext, prepare_sft
from triotune.api import MediaConfig

def prepare_sft_batch(image_row, tokenizer, processor):
    media = MediaContext(MediaConfig(enabled=True), processor=processor)
    example = prepare_sft(image_row, tokenizer, media=media)
    return [
        {"text": "A plain text example."},
        {"model_input": example.input, "labels": example.labels},
        {"model_input": example.input.model_input,
         "target_tokens": example.target_tokens},
        {"input_ids": [10, 11, 12], "labels": [-100, 11, 12]},
    ]
```

上例 image_row 使用图文 messages 或会话 prompt/completion 格式；
返回值可直接作为 SFTTrainer 的内存数据。PreparedInput/ModelInput 是运行时对象，
不作为 JSONL 行中的序列化输入。旧 input_ids 文本格式保持可用。
训练和验证共用相同准备逻辑，支持文本与图片混合 batch；验证只 forward，
训练保持 forward_backward → optim → save 顺序。

### Alpaca

    {
      "instruction": "Translate the sentence.",
      "input": "Hello world",
      "output": "Bonjour le monde"
    }

instruction 和 input 会合并为 prompt，output 转换为 completion。input 可以
省略。

### Query 和 Response

    {
      "query": "What is the capital of France?",
      "response": "Paris"
    }

常见的 prompt/answer 字段可以通过 columns 转换：

    columns:
      prompt: query
      answer: response

### Prompt 和 Completion

    {
      "prompt": "Complete the sequence: 1, 1, 2, 3, 5,",
      "completion": "8"
    }

这是 completion-only SFT 使用的原生成对格式。

### ShareGPT

    {
      "conversations": [
        {"from": "human", "value": "Hello"},
        {"from": "gpt", "value": "Hello! How can I help?"}
      ]
    }

human 和 gpt 会分别转换为 user 和 assistant。每轮使用 human、assistant
字段的 conversation 形式也可以使用。

### 偏好对

    {
      "messages": "Explain why the sky is blue.",
      "chosen": "A clear and correct explanation.",
      "rejected": "An incorrect explanation."
    }

偏好数据需要一份共享提示词，以及 chosen 和 rejected 两种回答。这是 DPO
的标准输入契约。

### 强化学习 Prompt-only

    {"prompt": "Solve the equation and provide the final answer."}

prompt、query 或最后一条消息为 user 的 messages，可以转换为 PPO、GRPO
和 OPD 使用的 messages 字段。

### 纯文本

    {"text": "A document used for language-model training."}

content 可以通过字段映射或自动转换为 text。纯文本适合预训练式任务和
全序列 SFT。

### 预分词 SFT

    {
      "input_ids": [101, 102, 103],
      "labels": [-100, 102, 103]
    }

input_ids 必须同时提供 labels 或 loss_mask。预分词数据不会再次进行文本
格式转换，但仍会执行契约校验。

自动识别会拒绝存在歧义的行。如果一条数据同时符合多种结构，需要显式指定
format。dataset_strict 默认为 true，遇到无效数据时会在训练前失败；设置为
false 后会过滤无效行，并将过滤数量记录到数据集 provenance 中。

当前保证范围不包括 grounding objects、KTO 标签、
Embedding 数据集、Reranker 数据集以及任意远端 Python dataset script。

## 注册自定义数据集

外部 dataset_info.json 的根节点是 JSON list。每项至少提供 dataset_path、
hf_dataset_id、ms_dataset_id 中的一项。

    [
      {
        "dataset_name": "company_alpaca",
        "hf_dataset_id": "company/alpaca-hf",
        "ms_dataset_id": "company/alpaca-ms",
        "hf_revision": "main",
        "ms_revision": "master",
        "default_split": "train",
        "format": "alpaca",
        "columns": {
          "question": "instruction",
          "context": "input",
          "answer": "output"
        },
        "tags": ["sft", "internal"]
      }
    ]

在 YAML 中加载注册表：

    data:
      dataset_info:
        - ./data/dataset_info.json
      train_dataset:
        - company_alpaca#500
        - ms::company_alpaca#500

第一个别名选择 hf_dataset_id，第二个别名选择 ms_dataset_id。当前数据源条目
的设置优先于 subset 注册信息，subset 注册信息优先于数据集级默认值。启动时
会拒绝重复 alias 和重复 provider ID。

JSON 注册表只能选择内置转换器。自定义 Python 转换器必须显式加载：

    from triotune.dataset import register_dataset_converter

    @register_dataset_converter("company_format")
    def convert_company_row(row):
        return {
            "messages": row["dialogue"],
            "metadata": row.get("metadata")
        }

配置插件及对应格式：

    data:
      dataset_plugins:
        - ./plugins/company_dataset.py
      train_dataset:
        - source: ./data/company.jsonl
          format: company_format

插件会执行 Python 代码，只应加载可信文件。

## 完整 YAML 用法

    model:
      name: Qwen/Qwen3.5-4B
      lora_rank: 32

    data:
      default_hub: huggingface
      dataset_info:
        - ./data/dataset_info.json
      train_dataset:
        - ./data/private_train.jsonl
        - alpaca_gpt4_en#500
        - ms::open_o1_sft#200
      valid_dataset:
        - source: openai/gsm8k
          subset: main
          split: test
          sample: 100
      test_dataset: []
      split_dataset_ratio: 0.0
      dataset_seed: 42
      dataset_strict: true
      max_length: 1024

    training:
      batch_size: 4
      max_steps: 100
      seed: 42

## Python API 用法

加载单个数据源并查看 provenance：

    from triotune.dataset import load_registered_dataset

    loaded = load_registered_dataset("openai/gsm8k:main#10")
    print(loaded.data[0])
    print(loaded.provenance)

加载配置中的全部数据角色：

    from triotune.dataset import load_dataset_bundle
    from triotune.trainer import SFTConfig

    config = SFTConfig(
        data={
            "train_dataset": [
                "./data/train.jsonl",
                "ms::AI-ModelScope/alpaca-gpt4-data-zh#500"
            ],
            "valid_dataset": [
                {
                    "source": "openai/gsm8k",
                    "subset": "main",
                    "split": "test",
                    "sample": 100
                }
            ]
        }
    )

    bundle = load_dataset_bundle(config.data, seed=config.training.seed)

一键构造 SFT Trainer：

    from triotune.trainer import SFTTrainer

    trainer = SFTTrainer.from_config(config)
    state = await trainer.train()

需要传入内存数据时，应直接构造 Trainer，而不是使用 from_config。同时配置
数据源和显式内存数据会直接报错，不会通过隐式优先级进行选择。

## CLI 用法

使用配置文件：

    triotune sft --config examples/sft/gsm8k_sft_args.yaml

直接提供多个训练数据源：

    triotune sft \
      --base-model Qwen/Qwen3.5-4B \
      --train-dataset openai/gsm8k:main#1000 \
      --train-shuffle true \
      --train-dataset ms::AI-ModelScope/alpaca-gpt4-data-zh#500 \
      --valid-dataset openai/gsm8k:main#100 \
      --valid-dataset-split test \
      --eval-steps 10 \
      --eval-batch-size 1 \
      --dataset-info ./data/dataset_info.json

常用数据集 CLI 参数：

| 参数 | 含义 |
| --- | --- |
| --train-dataset | 可重复传入的训练数据源 |
| --valid-dataset | 可重复传入的验证数据源 |
| --test-dataset | 可重复传入的测试数据源 |
| --train-dataset-split | 覆盖所有 CLI 训练数据源的 split |
| --valid-dataset-split | 覆盖所有 CLI 验证数据源的 split |
| --train-shuffle | true 或 false，随机化所有 CLI 训练数据源 |
| --valid-shuffle | true 或 false，随机化所有 CLI 验证数据源 |
| --dataset-info | 可重复传入的外部注册表路径 |
| --dataset-plugin | 可重复传入的可信 Python 转换器路径 |
| --default-hub | huggingface 或 modelscope，默认 huggingface |
| --dataset-columns | 全局原始字段到标准字段的 JSON 映射 |
| --split-dataset-ratio | valid_dataset 为空时，从训练集切分验证集 |
| --dataset-seed | 数据随机化及切分种子 |
| --dataset-strict | true 遇错失败，false 过滤错误数据 |
| --eval-steps | 每 N 个已完成 update 验证一次，零表示关闭周期验证 |
| --eval-before-train | true 或 false，第一次优化前执行验证 |
| --eval-after-train | true 或 false，对最终模型执行验证 |
| --eval-batch-size | 单个验证 batch 的行数，默认复用训练 batch size |
| --eval-max-batches | 单轮验证最多执行的 batch 数 |
| --completion-only-loss | true、false 或省略后自动判断成对数据行为 |
| --assistant-only-loss | true 或 false，messages 数据仅训练 assistant 区间 |
| --add-eos-token | true 或 false，为非对话原始数据补充 EOS |
| --weight-decay | 提交给 PyTRIO AdamW 的 weight decay |
| --grad-clip-norm | 远端全局梯度范数上限，零表示关闭 |
| --lr-scheduler | constant、linear 或 cosine |
| --warmup-steps | 学习率 warmup 使用的 optimizer update 数 |

CLI 数据集参数会整体替换对应的 YAML 列表，不会在 YAML 后面隐式追加。
可以使用 --print-config 检查最终生效的完整配置。

旧顶层 train_dataset.path、valid_dataset.path 和 --dataset 保留一个迁移版本。
新旧写法不能混用。

## 运行记录

Triotune 将数据集处理分为三个独立阶段：

    dataset_registry: loaded
    train_dataset_registration: resolved
    train_dataset: ready

registry loaded 表示注册信息读取和校验成功；registration resolved 表示已确定
实际 provider 和 ID；dataset ready 表示加载、格式转换、校验和采样均已成功。

最终使用的 provider、数据集 ID、subset、split、请求 revision、实际 revision、
格式、原始行数、过滤行数和最终行数会写入 run.json，并同步到 SwanLab 或
TensorBoard 运行配置中。静态数据集身份不会在每个训练 step 重复写成标量。
