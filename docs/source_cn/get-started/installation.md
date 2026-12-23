# 安装与运行环境

[English](../../source_en/get-started/installation.md) · [文档目录](../index.md)

Triotune 支持 Python 3.10 或更高版本，以及 PyTRIO `>=0.2.9`。模型执行和优化由 PyTRIO 完成，本地无需安装 CUDA。运行配方需要可访问兼容服务，并拥有对应模型的使用权限。

## 安装发行包

```bash
python -m pip install triotune
trio login
```

如果环境中已有兼容但较旧的 PyTRIO，pip 可能会保留旧版本。需要时请显式升级两个包：

```bash
python -m pip install --upgrade triotune pytrio
```

## 准备源码环境

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

该命令安装锁文件中的默认依赖。仓库的 `uv.lock` 也记录了可选依赖组；PPO 系列或 OPD 需要本地计算 PyTorch loss 时安装 `ppo` extra，DPO 则安装 `dpo` extra。TensorBoard、OpenAI、OpenAI proxy 和 ReViSQL 依赖只在使用对应集成时安装。

在仓库根目录运行对应命令来安装可选依赖：

```bash
uv sync --locked --extra ppo             # PPO 系列或 OPD
uv sync --locked --extra dpo             # DPO
uv sync --locked --extra tensorboard     # TensorBoard 日志
uv sync --locked --extra openai          # OpenAI SDK 集成
uv sync --locked --extra openai-proxy    # OpenAI proxy 服务
uv sync --locked --extra revisql         # ReViSQL 环境
```

需要多个可选依赖组时，在同一条命令中重复指定 `--extra`，例如 `uv sync --locked --extra ppo --extra openai-proxy`。

## 确认服务和模型权限

当前 PyTRIO profile 决定 Triotune CLI 和 Python 训练器连接的服务与登录身份。登录后先检查当前身份，再查看模型列表。把支持所需训练或采样能力的完整模型 ID 填入配方。

```bash
uv run trio status
uv run trio model list --name Qwen
```

如果工作区使用单独的 PyTRIO 服务地址，将示例 URL 替换为工作区提供的服务根地址，再切换到命名 profile。切换时可能提示登录。在通过 pip 安装的环境中，可以去掉命令前的 uv run。

```bash
uv run trio profile use my-workspace --base-url https://your-pytrio-service.example
uv run trio status
```

通过外部 OpenAI 兼容服务调用 Chat Completions 或 Responses 时，在 SDK 客户端配置该服务。[配置外部 API](../services/agentrl/openai-integration.md#注入自己的服务客户端)

## 运行环境兼容性

| 组件 | 支持版本 | 说明 |
| --- | --- | --- |
| Python | 3.10 或更高版本 | CI 覆盖 Python 3.10 至 3.14。 |
| PyTRIO | >=0.2.9 | CI 覆盖 0.2.9、0.2.10、0.2.11、0.2.12 和更高版本。 |
| datasets | 5.0.1 | 用于 Hugging Face 数据源。 |
| modelscope-hub | >=0.4.2,<0.5 | 用于 ModelScope 数据源。 |
| SwanLab | >=0.10.1 | CI 验证最低支持版本和最新稳定版本的日志兼容性。 |
| NumPy | 按 Python 版本锁定 | Python 3.10 使用 2.2.6，3.11 使用 2.4.2，3.12 及以上使用 2.5.3。 |
| PyTorch | 可选，2.3 或更高版本 | 本地计算 PPO/DPO loss 时需要。 |

SwanLab 仅限制最低版本，不再固定为某一个版本。Triotune 使用公开的
`swanlab.init` 和 run 的 `log`、`log_text`、`finish` 接口；升级 SwanLab
无需修改 `reporting` 配置。已安装的环境可显式升级：

```bash
python -m pip install --upgrade 'swanlab>=0.10.1'
```

源码环境使用 `uv.lock` 记录的确切版本（当前为 0.10.7），`uv sync --locked`
会保留该版本。需要升级时，先更新锁定文件再同步；如需可选依赖，在同步命令中保留对应的
`--extra` 参数：

```bash
uv lock --upgrade-package swanlab
uv sync --locked
```

在实际运行训练的环境中检查版本。使用源码环境时，在命令前加上 `uv run`。

```bash
python -c 'import sys; from importlib.metadata import version; print(sys.version.split()[0], version("triotune"), version("pytrio"))'
```

版本检查在本地完成。实际训练和推理还需要 PyTRIO 服务授予配置中模型的访问权限。Triotune 通过 PyTRIO 支持文本训练，职责边界见[架构说明](../concepts/architecture.md)，数据来源及凭据见[数据集指南](../guides/datasets.md)。首次运行可从[快速开始](./quickstart.md)进入。
