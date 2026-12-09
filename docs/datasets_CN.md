# 数据集来源与注册

TrioTune 使用同一套配置契约加载本地文件、Hugging Face 数据集、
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
为空且 split_dataset_ratio 大于零，TrioTune 会从合并后的训练数据中按照
固定随机种子切分验证集。

## 支持的数据集格式

字段映射先于格式识别和格式转换执行。映射方向是原始字段名到标准字段名。

### TrioTune 和 OpenAI Messages

每条消息包含 role 和 content。本版本保证支持文本 content。

    {
      "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"}
      ]
    }

该格式可以直接用于 SFT，也可以为 PPO、GRPO、OPD 和 Agent 训练提供提示词。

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

当前保证范围不包括多模态 content block、grounding objects、KTO 标签、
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

TrioTune 将数据集处理分为三个独立阶段：

    dataset_registry: loaded
    train_dataset_registration: resolved
    train_dataset: ready

registry loaded 表示注册信息读取和校验成功；registration resolved 表示已确定
实际 provider 和 ID；dataset ready 表示加载、格式转换、校验和采样均已成功。

最终使用的 provider、数据集 ID、subset、split、请求 revision、实际 revision、
格式、原始行数、过滤行数和最终行数会写入 run.json，并同步到 SwanLab 或
TensorBoard 运行配置中。静态数据集身份不会在每个训练 step 重复写成标量。
