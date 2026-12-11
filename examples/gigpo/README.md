# WebShop GiGPO

[![Zhihu Tutorial](https://img.shields.io/badge/Zhihu-GiGPO_Tutorial-0084FF?style=flat-square&logo=zhihu&logoColor=white)](https://zhuanlan.zhihu.com/p/2099569957122196987)

[Documentation index](../../docs/source_en/index.md) · [AgentRL guide](../../docs/source_en/services/agentrl/index.md) · [Examples catalog](../README.md)

## Install the environment

Triotune requires Python 3.10 or newer. The WebShop simulator also requires Git and
Java 11. Install the project and the WebShop dependencies from the repository
root:

```bash
uv sync --extra ppo
uv pip install -r examples/gigpo/requirements-webshop.txt
uv run python -m spacy download en_core_web_sm
```

Set `JAVA_HOME` to a Java 11 installation. For example, a common Linux path is:

```bash
export JAVA_HOME=/usr/lib/jvm/java-11-openjdk-amd64
```

Clone the pinned Princeton WebShop source revision:

```bash
git clone https://github.com/princeton-nlp/WebShop.git .cache/webshop
git -C .cache/webshop checkout 64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd
```

## Prepare the data

Download the pinned WebShop assets, link them into the source checkout, and
build the local search index:

```bash
uv run python -m examples.gigpo.data_prepare \
  --config examples/gigpo/configs/gigpo-webshop-configs.yaml \
  --download
```

The command reuses the default Hugging Face cache and writes the search index
under `.cache/webshop/search_engine/indexes_1k`.

## Start training

Run the original GiGPO launcher from any working directory:

```bash
bash examples/gigpo/scripts/run-gigpo-webshop.sh
```

The launcher reads `checkpoint.sampler` from
`configs/gigpo-webshop-configs.yaml`. Its `enabled` switch activates actor-only
inference exports, `save_every` sets an interval in completed global steps, and
zero keeps only the successful-completion export. Omit `ttl_seconds` or set it
to `null` to use the PyTRIO retention policy. Configure these values in YAML;
there is no separate sampler flag for the launch command.

Extra command line arguments are forwarded to the training entry point. For
example, run a local dependency and environment check without starting remote
training:

```bash
bash examples/gigpo/scripts/run-gigpo-webshop.sh --mode check
```
