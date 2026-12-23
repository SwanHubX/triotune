# Installation and environment

[中文](../../source_cn/get-started/installation.md) · [Documentation index](../index.md)

Triotune supports Python 3.10 or newer and PyTRIO versions `>=0.2.9`. The project sends model execution and optimization through PyTRIO, so a local CUDA installation is not required. You need access to a compatible service and permission to use the models in your recipes.

## Install the published package

```bash
python -m pip install triotune
trio login
```

If the environment already has an older compatible PyTRIO release, pip may keep it. Upgrade both packages explicitly when needed:

```bash
python -m pip install --upgrade triotune pytrio
```

## Set up a source checkout

```bash
git clone https://github.com/SwanHubX/triotune.git
cd triotune
uv sync --locked
uv run trio login
```

This installs the locked default dependencies. The repository's uv.lock also records optional dependency groups. Use the ppo extra for PPO-family or OPD workflows and the dpo extra for DPO when local PyTorch loss computation is needed. Install the tensorboard, openai, openai-proxy, or revisql extras only for the matching integration.

Run the matching command from the repository root to install an optional dependency group:

```bash
uv sync --locked --extra ppo             # PPO-family or OPD
uv sync --locked --extra dpo             # DPO
uv sync --locked --extra tensorboard     # TensorBoard logging
uv sync --locked --extra openai          # OpenAI SDK integration
uv sync --locked --extra openai-proxy    # OpenAI proxy service
uv sync --locked --extra revisql         # ReViSQL environment
```

To install multiple optional groups, repeat --extra in one command, for example uv sync --locked --extra ppo --extra openai-proxy.

## Check the service and model access

The active PyTRIO profile selects the service and login used by the Triotune CLI and Python trainers. After logging in, check your identity and list available models. Copy the full ID of a model with the training or sampling capability you need into your recipe.

```bash
uv run trio status
uv run trio model list --name Qwen
```

If your workspace uses a separate PyTRIO service URL, replace the example URL with the service root supplied by the workspace and activate a named profile. The profile command can prompt for authentication. The installed-package commands work without the uv prefix when run from that environment.

```bash
uv run trio profile use my-workspace --base-url https://your-pytrio-service.example
uv run trio status
```

For Chat Completions or Responses from an external OpenAI-compatible provider, configure that provider on the SDK client instead of changing the training profile. [OpenAI provider setup](../services/agentrl/openai-integration.md#supply-your-own-provider-client)

## Runtime compatibility

| Component | Supported version | Notes |
| --- | --- | --- |
| Python | 3.10 or newer | CI covers Python 3.10 through 3.14. |
| PyTRIO | >=0.2.9 | CI covers 0.2.9, 0.2.10, 0.2.11, 0.2.12, and newer releases. |
| datasets | 5.0.1 | Used for Hugging Face sources. |
| modelscope-hub | >=0.4.2,<0.5 | Used for ModelScope dataset sources. |
| SwanLab | >=0.10.1 | CI checks reporting against the minimum and latest stable releases. |
| NumPy | Python-specific locked versions | 2.2.6 on Python 3.10, 2.4.2 on 3.11, and 2.5.3 on 3.12+. |
| PyTorch | Optional, 2.3 or newer | Needed for local PPO/DPO loss computation. |
| CUDA | Not required | Model execution and optimization run through PyTRIO. |

SwanLab has a minimum version requirement rather than an exact pin. Triotune uses
the public `swanlab.init` and run `log`, `log_text`, and `finish` APIs; upgrading
SwanLab does not require changes to `reporting` configuration. To upgrade an
installed environment explicitly:

```bash
python -m pip install --upgrade 'swanlab>=0.10.1'
```

Source checkouts use the exact version recorded in `uv.lock` (currently 0.10.7).
`uv sync --locked` preserves that version. To select a newer release, update the
lockfile and then sync, keeping any `--extra` options your workflow needs:

```bash
uv lock --upgrade-package swanlab
uv sync --locked
```

Check the versions in the environment where you run training. In a source checkout, run the command through `uv run`.

```bash
python -c 'import sys; from importlib.metadata import version; print(sys.version.split()[0], version("triotune"), version("pytrio"))'
```

The version check is local. Training and inference also require access to the configured model on your PyTRIO service. Triotune targets text training through PyTRIO. See the [architecture overview](../concepts/architecture.md) for service responsibilities, the [dataset guide](../guides/datasets.md) for provider credentials, and the [quickstart](./quickstart.md) for a first run.
