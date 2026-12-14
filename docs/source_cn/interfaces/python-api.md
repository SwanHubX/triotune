# Python API 指南

[English](../../source_en/interfaces/python-api.md) · [文档目录](../index.md)

当应用代码需要组合数据加载、奖励函数、trainer 或 Agent workflow 时，使用 Python API。命令行配方见 [CLI 使用指南](./cli.md)。主要 trainer 和 config 类从 `triotune` 或 `triotune.trainer` 导出。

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

## 选择 API 接入方式

Python 训练器使用 PyTRIO 服务和当前 PyTRIO 凭据。若应用要通过外部服务调用 Chat Completions 或 Responses 并执行本地工具，可以使用 AgentRL 的 OpenAI 接入。接入指南还介绍如何复用已有 SDK client，以及如何将 PyTRIO 采样快照用于训练。[接入 OpenAI 兼容客户端](../services/agentrl/openai-integration.md#注入自己的服务客户端)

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
| 工具调用 Agent | AgentConfig、AgentTrainingLoop | [AgentRL 指南](../services/agentrl/index.md) |

数据行格式和规范化方式见[数据集指南](../guides/datasets.md)，预设配置和显式配置的选择见[配置指南](./configuration.md)。实现细节见[训练器参考](../../../triotune/trainer/README_CN.md)。
