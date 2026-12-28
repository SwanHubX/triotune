# 数据准备、行格式、来源语法与预检

Triotune 加载数据的固定流水线：**读取数据源 → 列映射（`源列名 -> 标准列名`）→ 格式识别与转换 → 校验 → 随机化 → 采样**。

如果用户给出下载 URL、Hub ID 或本地地址，需要把原始数据转换成某个算法的标准输入并保存到项目 `data/`，请先读取 [训练数据准备与落盘](dataset-prep.md)。它规定了 `prepare_<algorithm>_dataset.py` 的命名、原始文件与标准 JSONL 的目录、GSM8K 默认兜底以及各算法的最小行格式；本文件负责补充 Triotune loader 的来源语法和预检 API。

## 1. 按训练信号匹配数据形态与任务

不要仅凭存在 `answer` 字段就将偏好或 reward 任务误判为 SFT：

| 数据形态 | 典型字段 | 对应任务与入口 |
| --- | --- | --- |
| 问答 / 指令成对 | `prompt`+`completion`、`query`+`response`、`instruction`+[`input`]+`output` | SFT（`triotune sft`，默认屏蔽 prompt 损失） |
| 单轮/多轮对话 | `messages`（`role`/`content`）或 ShareGPT `conversations`（`from`/`value`） | SFT（默认训全序列；仅训 assistant 设 `assistant_only_loss: true`） |
| 图文对话 / 图文问答 | `messages` 或会话 `prompt`/`completion`，`content` 含 `image` / `image_url` 块 | 图像 SFT（`triotune sft`，自动检测图文） |
| 纯文本 / 预分词 | `text`（或 `content`）；`input_ids` + `labels`/`loss_mask` | 全序列 SFT / 预分词 SFT |
| 偏好回答对 | `messages`（或 `prompt`）+ `chosen` + `rejected` | DPO（`triotune rl train --algorithm dpo`） |
| 问题 + 评分字段 | `messages`/`prompt` + `answer` 等（不渲染进 prompt） | PPO 系列 / GRPO（需提供 `--reward`） |
| 纯 prompt（可选教师组） | `messages`/`prompt`（可选 `teacher_group`） | Prompt OPD（`triotune rl train --algorithm opd`） |
| 工具任务行 | `task_id` + `messages` + workflow 自定义字段 | AgentRL（`triotune agent train` / `infer` / `eval`） |

> DPO、PPO 和 OPD 的默认 `prompt_key` 均为 **`messages`**。若原始列叫 `prompt` 或 `question`，显式设置 `prompt_key` 或通过 `columns` 映射。

## 2. 数据源语法、结构化配置与内置别名

- **本地文件**：`JSON`、`JSONL`、`NDJSON`、`CSV`、`Parquet`、`Arrow`、`TXT` 或其目录。真实存在的路径按本地处理；易与 Hub ID 混淆的本地路径加 `./`。
- **远端简写**：`[hf::|ms::]dataset-id[:subset][#sample]`
  - 无前缀使用 `default_hub`（默认 `huggingface`）；HF 失败**不会**静默回退到 ModelScope，ModelScope 必写 `ms::` 或 `hub: modelscope`。
  - `:subset` 是 Hub config/subset（**不是** `train`/`test` split）；`#sample` 是格式转换与过滤后保留的最大有效样本数。
- **结构化 YAML 条目**（需要指定 `split`、`revision`、`format`、`columns`、`shuffle`、`seed`、`loader_options` 时使用）：

```yaml
data:
  train_dataset:
    - source: ./data/train.jsonl
      format: prompt_completion      # auto|native|messages|openai|sharegpt|alpaca|response|query_response|prompt_completion|preference|prompt|text|pretokenized
      columns: {question: prompt, answer: completion}
      shuffle: true
      seed: 42
    - source: openai/gsm8k
      hub: huggingface
      subset: main
      split: train
      sample: 1000
      format: response
      columns: {question: query, answer: response}
  valid_dataset: []
  split_dataset_ratio: 0.0           # 有显式 valid_dataset 时必须为 0
  dataset_strict: true
```

- **15 个内置注册别名**（默认 HF，加 `ms::` 切 ModelScope，如 `alpaca_gpt4_zh#500`）：
  - SFT：`gsm8k`、`alpaca_gpt4_zh`、`alpaca_gpt4_en`、`open_o1_sft`、`ultrachat_200k`、`math_instruct`、`medical_o1_reasoning`、`sharegpt_gpt4`、`cosmopedia_auto_math`
  - DPO：`orca_dpo_pairs`、`human_like_dpo`、`zhihu_rlhf_3k`
  - RL / Agent：`math_lighteval`、`verifiable_coding_python`、`ms_agent_for_agentfabric`
- **自定义注册表与插件**：外部 `dataset_info.json`（JSON list，每项至少含 `dataset_path` / `hf_dataset_id` / `ms_dataset_id` 之一）通过 `data.dataset_info` 加载；自定义转换器用 `@register_dataset_converter("name")` 并通过 `data.dataset_plugins` 加载（仅加载可信 Python 文件）。

## 3. 行格式与图文样例

```jsonl
{"prompt":"What is 2 + 2?\nAnswer: ","completion":"4"}
{"prompt":[{"role":"user","content":[{"type":"text","text":"Describe it."},{"type":"image","image":"images/cat.jpg"}]}],"completion":[{"role":"assistant","content":"A cat."}]}
{"messages":[{"role":"user","content":"Track my order?"}],"chosen":"Open Orders for tracking.","rejected":"Wait."}
{"messages":[{"role":"user","content":"6 * 7 = ? Put in \\boxed{}."}],"answer":"42"}
```

图片块同时支持 `{"type":"image_url","image_url":{"url":"images/cat.jpg"}}`；若使用整段对话格式，则将 `user` 与 `assistant` 合并放入同一个 `messages` 列表（不要把 `messages` 和 `completion` 混用）。本地 JSON/JSONL 中的相对图片路径相对**该数据文件所在目录**解析；内存数据需绝对路径或 `data.media.base_dir`；远程 HTTP(S) 图片需显式设 `data.media.allow_remote: true`。

## 4. 本地数据加载预检（无需登录 PyTRIO）

```bash
uv run python - <<'PY'
from triotune.api import DatasetSourcesConfig
from triotune.dataset import load_dataset_bundle

bundle = load_dataset_bundle(DatasetSourcesConfig(
    train_dataset=["data/train.jsonl"],
    valid_dataset=["data/valid.jsonl"],
))
print("train:", len(bundle.train) if bundle.train is not None else 0,
      "valid:", len(bundle.validation) if bundle.validation is not None else 0)
if bundle.train:
    print("first row keys:", list(dict(bundle.train[0]).keys()))
PY
```

> 敏感数据只打印列名、行数或脱敏样例；单源 provenance 可用 `load_registered_dataset("...").provenance` 查看。

## 5. 常见数据陷阱

- **CLI 替换而非追加**：CLI 传 `--train-dataset` 会整体替换 YAML 中的 `data.train_dataset`。
- **切分互斥**：`valid_dataset` 非空时 `split_dataset_ratio` 必须为 `0`；`test_dataset` 只用于最终评测，切勿混入训练。
- **格式歧义与严格模式**：`dataset_strict: true`（默认）会在行同时匹配多种结构或格式损坏时直接报错，请显式指定 `format`；JSONL 每行须是独立 JSON 对象而非数组。
- **截断与空监督**：文本 SFT 按 `max_length` 右截断后须至少保留 1 个有效监督 token；DPO 与图像 SFT 超 `max_length` 直接报错。
- **不支持范围**：grounding objects、KTO 标签、Embedding/Reranker 数据集及任意远端 Python dataset script。
