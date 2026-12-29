# 训练脚本

[Documentation index](../../docs/source_en/index.md) · [Examples catalog](../../examples/README.md)

## 目录

- [脚本、配置与算法入口](#脚本配置与算法入口)
- [输入数据集格式](#输入数据集格式)
- [HH-RLHF DPO 案例](#hh-rlhf-dpo-案例)
- [GSM8K GRPO 案例](#gsm8k-grpo-案例)
- [GSM8K PPO 20 步观测案例](#gsm8k-ppo-20-步观测案例)
- [嬛嬛 SFT 案例](#嬛嬛-sft-案例)
- [TensorBoard SFT 指标对照](#tensorboard-sft-指标对照)
- [ms-swift SFT 终端对照](#ms-swift-sft-终端对照)
- [DeepMath OPD 异步案例](#deepmath-opd-异步案例)

## 脚本、配置与算法入口

脚本调用 recipe，recipe 读取 YAML 并使用对应算法包的公开入口：

| 启动脚本 | Recipe | 配置 | Python 入口 |
| --- | --- | --- | --- |
| [train_grpo_gms8k.sh](./train_grpo_gms8k.sh) | [train_grpo.py](../recipes/train_grpo.py) | [grpo_gms8k.yaml](../configs/grpo_gms8k.yaml) | PPOConfig.from_modules (grpo) |
| [train_ppo_gms8k.sh](./train_ppo_gms8k.sh) | [train_ppo.py](../recipes/train_ppo.py) | [ppo_gsm8k.yaml](../configs/ppo_gsm8k.yaml) | PPOConfig.from_modules (ppo) |
| [train_dpo_rlhf.sh](./train_dpo_rlhf.sh) | [train_dpo.py](../recipes/train_dpo.py) | [dpo_rlhf.yaml](../configs/dpo_rlhf.yaml) | triotune.trainer.dpo |
| [train_sft_huanhuan.sh](./train_sft_huanhuan.sh) | [train_sft.py](../recipes/train_sft.py) | [sft_huanhuan.yaml](../configs/sft_huanhuan.yaml) | triotune.trainer.sft |
| [train_opd_deepmath.sh](./train_opd_deepmath.sh) | [train_opd.py](../recipes/train_opd.py) | [opd_deepmath.yaml](../configs/opd_deepmath.yaml) | triotune.trainer.opd |

各配置的算法段（`grpo`、`dpo`、`sft`、`opd`）与 `swanlab`
合并为对应的 Config；`[model]` 与 `[data]` 由 recipe 读取。
内置配置统一使用 YAML；为兼容旧实验，仍可通过 `--config` 显式传入历史 TOML 文件。
训练器目录调整不影响脚本路径和配置字段，原有启动命令仍可使用。

PPO-family 配置使用模块化结构：`algorithm` 选择固定预设，`training` 管理训练
步数和批大小，`optimizer` 管理 Adam 参数，`rollout` 管理采样，`actor` 管理
策略损失，`critic` 管理 PPO value client，`swanlab` 管理记录。recipe 会将这些
模块映射到一个经过校验的 `PPOConfig`；例如将 `algorithm` 改为 `ppo` 并把
`critic.enabled` 设为 `true` 即可使用独立 critic。

如果需要 reference policy 的 KL 约束，在 `actor.kl_ctl` 设置正数，并在
`reference.path` 指定模型（支持 `${model.name}` 这类 YAML 引用）。省略
`reference.path` 时，训练器使用学生的初始 base model 创建冻结 sampling client；
`actor.kl_ctl: 0` 时不会创建或请求 reference 打分。
DPO 脚本保留 `uv run --extra dpo`，用于安装本地损失计算需要的 PyTorch。

GRPO 由统一的 PPO trainer 执行；独立版 recipe 仍可直接调用 PyTRIO。
OPD 另有 `[teacher]` 配置教师模型，
`[runtime].timeout` 设置 PyTRIO 与数据下载超时。

## 输入数据集格式

### GRPO

`train_grpo.py` 的 `--data-file` 接收 UTF-8 JSONL，每行一条记录：

```jsonl
{"messages":[{"role":"user","content":"What is 6 times 7? Answer with \\boxed{}."}],"answer":"42","question":"What is 6 times 7?"}
```

- messages（必填）：字符串、非空的整数 token ID 列表，或非空的对话消息列表；
  对话消息的 `role` 和 `content` 应为字符串。
- answer（必填）：字符串形式的参考数值答案，例如 "42"。奖励函数提取生成文本
  中最后一个 `\boxed{}` 的内容，去掉千位逗号、首尾空白和末尾句点后比较；提示词
  应要求模型用 `\boxed{}` 作答。
- question（可选）：原始问题文本，用作 SwanLab 最终推理样例的标题；省略时使用
  渲染后的提示词。其他字段可保留在数据行中。

### DPO

`train_dpo.py` 的 `[data].file`（或 `--data-file`）接收 UTF-8 JSONL，
每行一组偏好数据：

```jsonl
{"messages":[{"role":"user","content":"你好"}],"chosen":[{"role":"assistant","content":"你好！"}],"rejected":[{"role":"assistant","content":"不想回答。"}]}
```

`messages` 是共同的对话前文；`chosen` 和 `rejected` 分别是更好和更差的回复，
三者均为必填。预处理脚本生成的回复字段各含一条 assistant 消息。

### SFT

`SFTTrainer` 的每条样本可使用以下一种格式，例如 `{"text":"你好，世界！"}`：

- text（或 dataset_text_field 指定的字段）：字符串。
- messages：非空聊天消息列表，每条包含非空字符串 role 和字符串 content。
- prompt 与 completion：两者同为字符串或聊天消息列表；默认只对 completion
  计算损失。
- input_ids：非空的非负整数 token 列表；可附等长 labels，其中 -100
  表示不参与损失。


以下命令默认从仓库根目录执行，启动脚本会切换到仓库根目录并使用 `uv`。

## HH-RLHF DPO 案例

数据集来自 ModelScope 的 `Anthropic/hh-rlhf`，具体参数配置见
[dpo_rlhf.yaml](../configs/dpo_rlhf.yaml)。

预处理数据：

```bash
bash tests/scripts/train_dpo_rlhf.sh --prepare-only
```

启动训练：

```bash
bash tests/scripts/train_dpo_rlhf.sh
```

## GSM8K GRPO 案例

数据集为 GSM8K，具体配置见 [grpo_gms8k.yaml](../configs/grpo_gms8k.yaml)。

预处理数据：

```bash
bash tests/scripts/train_grpo_gms8k.sh --prepare-only
```

训练启动：

```bash
bash tests/scripts/train_grpo_gms8k.sh
```

查看脚本支持的覆盖参数：

```bash
bash tests/scripts/train_grpo_gms8k.sh --help
```

## GSM8K PPO 20 步观测案例

该远程 smoke/benchmark 使用官方 GSM8K `train`/`test` 分割中的 64/32 条样本，
默认执行 20 个 PPO rollout step。训练采用独立 critic；第 10、20 步导出
actor-only sampler checkpoint，方便后续验证训推解耦。SwanLab 使用账号默认
workspace，并记录以下核心指标：

- 耗时：time/step、time/rollout、time/eval、time/train_runtime
- token：usage/train_tokens_total、usage/sample_*_tokens_total、
  `usage/eval_sample_*_tokens_total`
- 准确度：eval/success_rate（GSM8K boxed answer exact match）

只下载并检查数据，不创建远程训练客户端：

```bash
bash tests/scripts/train_ppo_gms8k.sh --prepare-only
```

启动默认 20 步训练：

```bash
bash tests/scripts/train_ppo_gms8k.sh
```

CLI 可临时覆盖步数、样本数以及 SwanLab 实验名，例如：

```bash
bash tests/scripts/train_ppo_gms8k.sh \
  --steps 5 --train-samples 16 --validation-samples 8 \
  --run-name gsm8k-ppo-debug
```

训练结束时还会输出一行 `PPO_SMOKE_RESULT=<json>`，便于后续测试程序直接提取
总耗时、token 总量和最终准确率。

## 嬛嬛 SFT 案例

训练数据下载：

```bash
mkdir -p data
curl --fail --location https://raw.githubusercontent.com/KMnO4-zx/huanhuan-chat/2d6c72909d6c3b35e3435cd7ce5658306737bfbd/dataset/train/lora/huanhuan.json --output data/huanhuan.json
```

训练启动：

```bash
bash tests/scripts/train_sft_huanhuan.sh
```

## TensorBoard SFT 指标对照

安装 TensorBoard 可选依赖后，可以分别通过 CLI 和公开 Python API 跑 10、20、30
步的 SFT 实验。每次运行都会把步数附加到 `run_name`，因此 TensorBoard 中会显示
三个独立实验，而不会把不同训练混入同一个事件目录。

CLI 方式：

```bash
bash tests/scripts/train_sft_tensorboard_cli.sh
uv run --extra tensorboard tensorboard --logdir output/tensorboard-sft-cli
```

Python API 方式（脚本直接构造 `SFTConfig` 和 `SFTTrainer`）：

```bash
uv run --extra tensorboard python tests/scripts/train_sft_tensorboard_api.py
uv run --extra tensorboard tensorboard --logdir output/tensorboard-sft-api
```

两个入口都支持自定义实验名前缀。CLI 使用环境变量，Python API 使用参数：

```bash
TENSORBOARD_RUN_PREFIX=my-cli-exp \
  bash tests/scripts/train_sft_tensorboard_cli.sh

uv run --extra tensorboard python tests/scripts/train_sft_tensorboard_api.py \
  --run-name my-api-exp --steps 5 10
```

最终事件目录分别类似 `my-cli-exp-10-step/` 和 `my-api-exp-10-step/`。
CLI 的日志根目录还可通过 `TENSORBOARD_LOG_DIR` 修改；Python API 使用
`--log-dir` 修改。

## ms-swift SFT 终端对照

下面的独立脚本使用仓库内的三条微型数据执行 5 个 ms-swift LoRA SFT
global step，并在每个 step 记录日志、每 2 个 step 执行验证。它只用于观察
ms-swift 的终端打印，不用于衡量模型质量。

```bash
uv pip install --upgrade ms-swift --torch-backend=auto
bash tests/scripts/train_ms_swift_sft.sh
```

默认模型为 `Qwen/Qwen2.5-0.5B-Instruct`，首次运行会下载模型，并要求可用的
CUDA 设备。可通过环境变量缩短或更换运行配置：

```bash
MS_SWIFT_STEPS=3 \
MS_SWIFT_MODEL=/path/to/local/model \
bash tests/scripts/train_ms_swift_sft.sh
```

## DeepMath OPD 异步案例

准备和检查数据，不创建 PyTRIO 客户端：

```bash
bash tests/scripts/train_opd_deepmath.sh --prepare-only
```

启动默认训练，或按独立案例的命令覆盖参数：

```bash
bash tests/scripts/train_opd_deepmath.sh

bash tests/scripts/train_opd_deepmath.sh \
  --steps 100 --batch-size 4 --group-size 4 --max-tokens 512 \
  --sample-size 5000 --base-model Qwen/Qwen3.5-4B \
  --teacher-base-model Qwen/Qwen3.8-27B

# 完整数据、关闭 SwanLab；已有分片会直接复用
bash tests/scripts/train_opd_deepmath.sh \
  --num-shards 10 --sample-size 0 --no-swanlab

bash tests/scripts/train_opd_deepmath.sh --help
```

## Weights 远端 smoke 测试

从仓库根目录运行。常规单测与 PR CI 使用本地 fixture 和 mock。远端用例需要显式设置
`TRIOTUNE_WEIGHTS_SMOKE=1`，并按各 SDK 的方式配置凭据。

下载指定 checkpoint 并检查解压后的 adapter 文件：

```bash
TRIOTUNE_WEIGHTS_SMOKE=1 TRIOTUNE_WEIGHTS_CHECKPOINT_ID=ckpt_example \
  uv run python -m unittest tests.weights_smoke.WeightsSmokeTests.test_download_checkpoint
```

发布现有的本地产物。以下命令会创建或更新指定的测试仓库。魔搭使用用例
`tests.weights_smoke.WeightsSmokeTests.test_publish_modelscope`。

```bash
TRIOTUNE_WEIGHTS_SMOKE=1 \
TRIOTUNE_WEIGHTS_MODEL_PATH=/path/to/local/artifact \
TRIOTUNE_WEIGHTS_REPO_ID=namespace/weights-smoke \
  uv run --extra weights python -m unittest tests.weights_smoke.WeightsSmokeTests.test_publish_huggingface
```
