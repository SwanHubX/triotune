# 训练数据准备与落盘

本指南规定算法 Skill 如何把用户提供的 URL、Hub ID 或本地文件转换成 Triotune 可直接训练的 JSONL。用户给出数据源时，Agent 应先检查字段和切分，再在**当前项目的 `data/` 目录**生成可重复运行的准备脚本与标准数据文件；不要只在回答中临时拼一段内存数据。用户没有给数据集时，使用下面的 GSM8K 默认流程，并明确这是用于验证训练链路的示例数据。

## 必须执行的流程

1. 识别来源类型：本地路径、直接下载 URL、Hugging Face ID、ModelScope ID 或 Triotune 注册别名。
2. 检查用户指定算法需要的监督信号和原始字段。不要把 DPO 的 chosen/rejected、GRPO 的 reward 标签、OPD 的 prompt 混成一种格式。
3. 创建 `data/prepare_<algorithm>_dataset.py`。脚本负责下载或读取原始数据、转换列名、过滤坏行、固定切分和写出 JSONL；原始下载文件放在 `data/raw/`，标准文件放在 `data/<algorithm>/` 或用户指定的 `data/` 子目录。
4. 脚本完成后运行它，再用 Triotune loader 做本地预检。只打印行数、列名和脱敏样例，不打印完整数据或密钥。
5. 训练配置只引用脚本生成的标准文件，例如 `./data/grpo/train.jsonl` 和 `./data/grpo/valid.jsonl`。数据预处理脚本和生成文件都应保留在项目中，便于复现实验。

推荐文件布局：

```text
data/
├── raw/                         # 下载的原始文件，可加入 .gitignore
├── prepare_grpo_dataset.py     # 可重复运行的转换脚本
└── grpo/
    ├── train.jsonl
    └── valid.jsonl
```

脚本应支持 `--source`、`--valid-source`、`--train-split`、`--valid-split`、`--limit` 和 `--seed`；如果用户给了真实来源，把来源写入脚本默认值或配置，不要悄悄换成别的数据集。下载前检查 URL、文件类型和目标路径，已有原始文件可复用，不要重复覆盖用户文件。

## 来源处理规则

| 用户输入 | 脚本行为 |
| --- | --- |
| 已存在的 `./data/*.jsonl`、JSON、CSV、Parquet、Arrow 或 TXT | 直接读取，必要时用 `columns` 映射和格式转换；不要再次下载。 |
| `http://` / `https://` 文件 URL | 下载到 `data/raw/`，记录 URL，按扩展名读取；未知扩展名先保存后检查内容，不要假设是 JSONL。 |
| Hugging Face ID，如 `openai/gsm8k` | 用 `datasets.load_dataset` 指定 `name`/subset 和 split；也可以让 Triotune 直接加载 `openai/gsm8k:main`。 |
| ModelScope ID 或 `ms::...` | 必须显式使用 ModelScope；准备脚本可调用 Triotune 的 `load_registered_dataset` 读取 `ms::`，或根据用户要求使用 ModelScope 官方导出，不要静默切到 Hugging Face。 |
| Triotune 注册别名，如 `gsm8k`、`math_lighteval` | 先查 `references/data.md` 和仓库注册表，确认它实际映射的 Hub、格式和字段，再生成脚本或直接在 YAML 中使用别名。 |

直接 URL 不等同于 Hub ID。下载脚本至少应保存来源元数据（URL/ID、split、revision、转换时间和 seed），不要把访问令牌写进脚本或 JSONL。对受限数据集，使用环境变量或已有登录配置。

## 标准输入格式

### SFT

推荐输出 `messages` 或 `prompt` + `completion`。对话消息必须是 `role` 和 `content`；只训练 assistant 时由 Triotune 的模板和 `assistant_only_loss` 控制 mask。

```jsonl
{"prompt":"Solve 2 + 2. Give the final answer.","completion":"2 + 2 = 4."}
{"messages":[{"role":"user","content":"Solve 2 + 2."},{"role":"assistant","content":"2 + 2 = 4."}]}
```

不要把原始 `question`、`answer` 留在输出而期待 SFT 自动理解；要么转换为标准字段，要么在 YAML 中显式配置 `data.columns` / `format`。图像 SFT 使用 `messages` 的 `content` 块，图片路径相对 JSONL 文件所在目录。

### GRPO、PPO、Dr.GRPO、LitePPO、RLOO、REINFORCE、GSPO、SAPO、CISPO、DAPO

所有 PPO-family 变体共享同一行格式：模型看到 `messages` 或 `prompt`，reward factory 从独立字段读取答案、测试用例或标签。参考答案不得因为放在 `answer` 字段就自动进入 prompt。

```jsonl
{"messages":[{"role":"user","content":"What is 6 * 7? Put the final answer in \\boxed{}."}],"answer":"42"}
```

代码任务可以输出 `tests`、`reference_solution` 或 `language` 等 reward 所需字段；reward factory 必须明确读取这些字段并返回标量。每个 prompt 要能采样多个回答；二值 reward 全组相同会没有相对优势。

### DPO

每行必须有共享 prompt、`chosen` 和 `rejected`。回答字段可以是字符串；prompt 推荐使用 `messages`。

```jsonl
{"messages":[{"role":"user","content":"Explain 2 + 2."}],"chosen":"2 + 2 equals 4.","rejected":"2 + 2 equals 5."}
```

不要把只有一个答案的 SFT/GSM8K 行直接交给 DPO。若用户没有偏好标注但要求演示 DPO，可以用 GSM8K 生成一个**合成 rejected**，并在脚本注释和训练说明中明确它不是真实偏好标注。

### OPD

每行至少提供 student 的 prompt，默认字段是 `messages`；可保留 `answer` 供独立评估，但 OPD 的 teacher 会对 student 在线生成的 token 评分，不读取一个离线 chosen/rejected 对。

```jsonl
{"messages":[{"role":"user","content":"Solve 2 + 2 and show the reasoning."}],"answer":"4"}
```

## 默认 GSM8K 兜底

用户没有提供数据集时，默认直接使用 Hugging Face `openai/gsm8k` 的 `main` 配置：训练使用 `train`，验证使用 `test`。把来源和用途写入脚本注释，并说明 GSM8K 只是默认数学推理示例；用户随后给出真实数据时，用真实数据重生成文件和配置。

转换时从原始 `question` 和 `answer`（格式通常为推理文本 `#### final_answer`）构造标准行：

- SFT：`messages` + `completion`，completion 保留推理和最终答案；
- GRPO/PPO-family：`messages` + `answer`，模型只看到 question，reward 解析 completion 的最后答案；
- OPD：`messages` + 可选 `answer`，训练主要使用 prompt；
- DPO：`messages` + `chosen` + 合成的 `rejected`，必须标注为演示用合成偏好，不可声称是真实人类偏好。

不要把 GSM8K 的 `answer` 直接拼入 GRPO/OPD 的 prompt；这会泄漏 reward 目标。默认只生成少量可控样本进行 `--print-config` 和 smoke 训练，正式规模由用户确认。

## 可复用脚本骨架

Agent 为用户生成脚本时，保留下面的结构并替换 `transform_*`，不要在训练命令中临时写下载逻辑：

```python
from __future__ import annotations

import argparse
import json
import random
import urllib.request
from decimal import Decimal
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path(__file__).resolve().parent


def load_rows(source: str, split: str):
    if source == "gsm8k":
        source = "openai/gsm8k"
    if source.startswith("ms::"):
        from triotune.dataset import load_registered_dataset
        return load_registered_dataset({"source": source, "split": split}).data
    if source.startswith("hf::"):
        source = source[4:]
    subset = None
    if ":" in source and not source.startswith(("http://", "https://")):
        source, subset = source.rsplit(":", 1)
    if source.startswith(("http://", "https://")):
        raw_dir = DATA_DIR / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        filename = source.rsplit("/", 1)[-1].split("?", 1)[0] or "download.jsonl"
        raw_path = raw_dir / filename
        if not raw_path.exists():
            urllib.request.urlretrieve(source, raw_path)
        suffix = raw_path.suffix.lower()
        loader = {".json": "json", ".jsonl": "json", ".ndjson": "json",
                  ".csv": "csv", ".parquet": "parquet"}.get(suffix)
        if loader is None:
            raise ValueError(f"Inspect unsupported downloaded file before loading: {raw_path}")
        return load_dataset(loader, data_files=str(raw_path), split="train")

    local = Path(source).expanduser()
    if local.exists():
        suffix = local.suffix.lower()
        loader = {".json": "json", ".jsonl": "json", ".ndjson": "json",
                  ".csv": "csv", ".parquet": "parquet"}.get(suffix)
        if loader is None:
            raise ValueError(f"Add an explicit loader for {local}")
        return load_dataset(loader, data_files=str(local), split="train")

    if source == "openai/gsm8k":
        subset = subset or "main"
    if "/" not in source:
        from triotune.dataset import load_registered_dataset
        return load_registered_dataset({"source": source, "split": split}).data
    return load_dataset(source, name=subset, split=split)


def gsm8k_answer(raw_answer: str) -> str:
    return raw_answer.rsplit("####", 1)[-1].strip().replace(",", "")


def transform_row(row: dict, algorithm: str) -> dict:
    question = str(row["question"]).strip()
    answer_text = str(row["answer"]).strip()
    answer = gsm8k_answer(answer_text)
    if algorithm == "sft":
        return {"messages": [{"role": "user", "content": question},
                              {"role": "assistant", "content": answer_text}]}
    if algorithm in {"grpo", "ppo", "drgrpo", "liteppo", "rloo",
                     "reinforce", "reinforce_baseline", "gspo", "sapo",
                     "cispo", "dapo"}:
        return {"messages": [{"role": "user", "content": question}], "answer": answer}
    if algorithm == "opd":
        return {"messages": [{"role": "user", "content": question}], "answer": answer}
    if algorithm == "dpo":
        try:
            wrong_answer = str(Decimal(answer) + Decimal("1"))
        except Exception:
            wrong_answer = "unknown"
        reasoning = answer_text.rsplit("####", 1)[0].strip()
        rejected = reasoning + "\n#### " + wrong_answer + "\n\\boxed{" + wrong_answer + "}"
        return {"messages": [{"role": "user", "content": question}],
                "chosen": answer_text, "rejected": rejected}
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def write_jsonl(rows, path: Path, limit: int | None):
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            if limit is not None and count >= limit:
                break
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError(f"No rows written to {path}")
    print(f"wrote {count} rows to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="openai/gsm8k")
    parser.add_argument("--valid-source", default=None)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--valid-split", default="test")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train = [transform_row(dict(row), args.algorithm)
             for row in load_rows(args.source, args.train_split)]
    valid_source = args.valid_source or args.source
    valid = [transform_row(dict(row), args.algorithm)
             for row in load_rows(valid_source, args.valid_split)]
    if args.limit is not None:
        rng = random.Random(args.seed)
        train = rng.sample(train, min(args.limit, len(train)))
        valid = rng.sample(valid, min(args.limit, len(valid)))
    write_jsonl(train, DATA_DIR / args.algorithm / "train.jsonl", None)
    write_jsonl(valid, DATA_DIR / args.algorithm / "valid.jsonl", None)


if __name__ == "__main__":
    main()
```

上面的 GSM8K `dpo` 分支只适合 smoke/demo：真实项目必须根据用户的偏好标注规则构造 rejected，且不要用未经校验的数值加法处理带单位、分数或非数值答案。Agent 应根据用户数据类型替换转换函数并删除不适用的分支。

## 预检与引用

运行准备脚本后，用同一套 Triotune loader 检查输出：

```bash
uv run python data/prepare_grpo_dataset.py --algorithm grpo --limit 16
uv run python - <<'PY'
from triotune.api import DatasetSourcesConfig
from triotune.dataset import load_dataset_bundle

bundle = load_dataset_bundle(DatasetSourcesConfig(
    train_dataset=["./data/grpo/train.jsonl"],
    valid_dataset=["./data/grpo/valid.jsonl"],
))
print("train:", len(bundle.train), "valid:", len(bundle.validation))
print("keys:", sorted(dict(bundle.train[0]).keys()))
PY
```

如果用户提供的原始字段不符合目标算法，先修改并运行准备脚本，再运行 `triotune ... --print-config`。训练配置的 `data.train_dataset` / `--train-dataset` 只引用转换后的文件；不要把原始 URL 和标准 JSONL 同时塞进同一训练角色，避免重复样本。
