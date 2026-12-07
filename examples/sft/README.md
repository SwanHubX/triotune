# SFT 示例

本示例使用 GSM8K 的标准解答进行监督微调。题目作为 prompt，不参与损失计算；
解题过程和最终答案作为 completion，参与训练。

## 文件说明

| 文件 | 用途 |
| --- | --- |
| gsm8k_sft_args.yaml | 完整训练配置 |
| gsm8k_sft.py | Python API 启动入口 |
| run_cli.sh | triotune sft 命令行启动入口 |
| baseline.yaml | 最小参数基线，不包含数据源 |

## 准备工作

在仓库根目录安装锁定环境：

```bash
uv sync --locked
```

按照 [SFT 数据准备说明](../../docs/algorithms/sft_CN.md#准备-gsm8k-数据)生成：

```text
data/gsm8k_sft_train.jsonl
data/gsm8k_sft_test.jsonl
```

正式训练还需要有效的 PyTRIO 账号、模型权限和在线训练服务。

## CLI 启动

从任意目录执行：

```bash
bash examples/sft/run_cli.sh
```

命令行参数会覆盖 YAML 中的对应配置，例如：

```bash
bash examples/sft/run_cli.sh --max-steps 10 --dataset-max-examples 40
```

脚本默认读取 gsm8k_sft_args.yaml，并将训练集、验证集定位到仓库根目录的 data
目录。可通过 SFT_TRAIN_DATASET、SFT_EVAL_DATASET 和 TRIOTUNE_BIN 环境变量替换。

## CLI 测试

先检查 console script、配置解析、路径和参数覆盖。该命令不创建 PyTRIO client，
也不会发起训练请求：

```bash
bash examples/sft/run_cli.sh --print-config
```

具备 PyTRIO 服务权限后，可运行单步 smoke test：

```bash
bash examples/sft/run_cli.sh \
  --max-steps 1 \
  --dataset-max-examples 2 \
  --eval-max-examples 2 \
  --stop-after-step 1 \
  --output-format json
```

成功时进程退出码为 0，输出中的 global_step 为 1，并返回训练 checkpoint。

## Python API 启动

原有 Python 入口保持可用：

```bash
uv run python examples/sft/gsm8k_sft.py \
  --config examples/sft/gsm8k_sft_args.yaml
```

配置字段、数据格式和监督 mask 详见 [SFT 文档](../../docs/algorithms/sft_CN.md)。
