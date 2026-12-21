# 保存进度与断点续训

[English](../../source_en/guides/checkpoint-resume.md)
[文档目录](../index.md)

PyTRIO 将训练 checkpoint 和 sampler 权重保存在云端。checkpoint.resume_from 可以接收本地 JSON manifest，也可以接收 PyTRIO Train checkpoint URI，例如 trio://run-id/weights/ppo-trainer-step-00000020。manifest 会恢复完整本地运行状态；Train URI 会恢复模型和优化器状态，并根据 URI 中的 step 和 batch size 推算步数与数据游标。使用 checkpoint.weights_from 可从 sampler 权重初始化，但不恢复优化器状态。

**图像 SFT 限制：**当前尚未实现恢复时的图片来源内容校验。开启
`data.media.enabled: true` 的 SFT 运行不支持 `checkpoint.state_dir` 和
`checkpoint.resume_from`（包括本地 manifest 与 Train URI），初始化时会明确报错，
在读取 manifest、序列化数据行或创建远端客户端前停止。此限制按 media 配置生效，
也适用于启用图像模式但本次仅传入文本行的情况。单独比较路径或 URL 不能保证
恢复后仍使用同一张图片；bytes、PIL 和 PreparedInput/ModelInput 也不写入本地
checkpoint JSON。

图像 SFT 仍按原顺序执行 forward_backward → optim → save，支持
`checkpoint.save_every` 和最终远端模型/优化器保存，以及 sampler 权重导出。
保存成功不表示当前支持图像断点续训。`checkpoint.weights_from` 可用 sampler
权重初始化**新的运行**，步数、游标和优化器状态重新开始。运行的 run.json 在
`metadata.image_checkpoint_resume` 中记录 unsupported 状态。纯文本模式的
checkpoint 流程保持不变。

## 1. 准备环境和数据

在仓库根目录安装依赖并登录 PyTRIO：

~~~bash
uv sync --locked
uv run --no-sync trio login
~~~

首次训练和恢复训练使用相同的数据与顺序。可以使用 list、tuple 或固定顺序的 Hugging Face Dataset；训练和评估数据都需要能够按索引重复读取。

## 2. 配置进度保存

在实验 YAML 中设置：

~~~yaml
training:
  max_steps: 4
  seed: 42

pytrio:
  service_session: {display_name: SFT session}
  training_run: {display_name: SFT resume demo, description: Four updates on fixed samples}
  train_checkpoint: {display_name: "train-{phase}-{step:08d}"}
  sampler_weights: {display_name: "inference-{step:08d}"}

checkpoint:
  save_every: 2
  state_dir: output/checkpoints/sft-demo
  resume_from: null # manifest 路径或 trio:// Train checkpoint URI
  weights_from: null
  sampler:
    enabled: true
    save_every: 2
    ttl_seconds: null
~~~

CLI 从 YAML 读取的本地 state_dir 和 resume_from 相对于该文件所在目录解析。通过命令行或 Python 直接传入的相对路径以当前工作目录为基准。

checkpoint.save_every 保存用于续训的模型和优化器状态；嵌套的
checkpoint.sampler 独立导出推理权重：

- enabled: true 开启 sampler 导出。
- save_every 为正数时，每完成 N 个 global step 导出一次；如果最终 step
  尚未导出，成功训练结束时再导出一次。
- save_every: 0 只在成功训练结束时导出。
- 省略 ttl_seconds 或设为 null 都表示由 PyTRIO 决定保留期限；设置正整数可按秒指定期限。

将 **Train checkpoint URI** 填入 checkpoint.resume_from，可从 PyTRIO 恢复模型和优化器状态。训练器根据 URI 中的步数和 batch size 推算数据游标，因此续训时应保持数据顺序和 batch size 一致。

PPO 使用 Train URI 时只恢复 actor，critic 会创建新客户端。本地随机数状态和指标上报历史也不会随 URI 恢复。要恢复动态采样或 Agent 训练循环的状态，请将 **本地 manifest** 路径填入 checkpoint.resume_from。PPO 完整续训要求 manifest 的 minibatch 分区策略与当前实现兼容，并恢复各组件的实际优化器计数。

将 **sampler URI** 填入 checkpoint.weights_from，可用导出的权重启动新训练，需要 PyTRIO 0.2.12 或更高版本。sampler checkpoint 只含推理权重，PPO 系列导出 actor，OPD 导出 student。新运行的步数、数据游标、随机数状态和优化器状态均重新初始化。PPO 启用 critic 时，会为 critic 创建新客户端。

SFT、RL 和 Agent 训练均可通过 CLI 传入 --resume-from 或 --weights-from，也可在 YAML 中设置对应字段。两种方式只能选一种。

SFT 使用 Train checkpoint URI 时，可直接传入：

~~~bash
uv run triotune sft --config sft-demo.yaml \
  --resume-from 'trio://run-id/weights/sft-trainer-step-00000020' --max-steps 40
~~~

例如，从已导出的 sampler checkpoint 开启新的 SFT 训练：

~~~yaml
checkpoint:
  weights_from: trio://run_17sazsvt3aqy/sampler_weights/sft-sampler-step-00000020
~~~

这是权重初始化，不会恢复 optimizer。需要恢复全部运行状态，包括精确数据位置和 RNG
时，使用本地 manifest。

### 用 CLI 导出 sampler 并设置显示名称

下面的 SFT 示例训练一步，在成功结束后保存 Train checkpoint 并导出一次 sampler 权重。sft、rl train 和 agent train 的各算法均支持这些保存和命名参数，选项详见[训练 CLI 指南](../interfaces/cli.md)。

~~~bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --batch-size 3 --max-steps 1 \
  --save-steps 0 --sampler-enabled true --sampler-save-steps 0 \
  --training-run-display-name "SFT run" --sampler-weights-display-name "demo-{step:08d}" \
  --output-format json
~~~

--save-steps 控制 Train checkpoint 的周期保存，0 表示只在正常完成时保存最终训练状态。--sampler-save-steps 单独控制 sampler 权重导出。用返回结果中的 sampler_checkpoint_path 在[推理和评测](./training-and-evaluation.md)中传给 --checkpoint。若要从这些权重开始新训练，改用 --weights-from。

使用 PyTRIO 0.2.12 或更新版本可设置[资源名称和描述](../interfaces/configuration.md)。`display_name` 只改变控制台标签，保存用的 `name` 仍包含步数，URI 可用于恢复。新名称如 `sft-trainer-step-00000002`，旧的 `sft-step-00000002` URI 仍可读取。本地 manifest 文件名保持不变。恢复时可以更改显示名称。

最后一步恰逢周期保存时只保存一次，`{phase}` 为 `step`。成功结束时另行保存的权重使用 `final`，内部名称仍含步数。训练中的临时采样权重由 PyTRIO 管理。SwanLab 和 TensorBoard 使用独立的 `reporting.run_name`。

恢复时如果已达到目标步数，Triotune 复用原 Train URI。使用本地清单时，同一步已导出的 sampler 也会复用，启用导出后仍可补齐缺失的 sampler。单独的 Train URI 不含导出记录，因此没有新增训练步时跳过自动导出。PPO 仅从 actor URI 恢复且未继续更新时，不会生成缺少 critic 状态的完整清单。

### 用 CLI 暂停和恢复训练

仓库自带的样本有三行。以下命令每步训练一行，先在第 2 步写入本地 manifest，再恢复并完成第 3 步。

~~~bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --batch-size 1 --max-steps 3 --stop-after-step 2 \
  --state-dir output/checkpoints/sft-cli-demo

uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --batch-size 1 --max-steps 3 \
  --resume-from output/checkpoints/sft-cli-demo/sft-step-00000002.json
~~~

两次运行使用相同的数据顺序、批大小和总步数。日常使用可把共用参数写到一份 YAML，两条命令都传入 --config。用新目录保存另一轮实验的 manifest。

## 3. 运行一个完整的 SFT 示例

将下面的脚本保存为仓库根目录的 train_resume.py。它使用 4 条固定样本，计划训练 4 步，并接受暂停和恢复参数。

~~~python
import argparse
import asyncio

from triotune.trainer import SFTConfig, SFTTrainer


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-from")
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()

    questions = [
        ("What is 1 + 1?", "2"),
        ("What is 2 + 2?", "4"),
        ("What is 3 + 3?", "6"),
        ("What is 4 + 4?", "8"),
    ]
    rows = [
        {
            "prompt": [{"role": "user", "content": question}],
            "completion": [{"role": "assistant", "content": answer}],
        }
        for question, answer in questions
    ]
    config = SFTConfig(
        model={"name": "Qwen/Qwen3.5-4B", "lora_rank": 8},
        training={"batch_size": 1, "max_steps": 4, "seed": 42},
        data={
            "max_length": 256,
            "completion_only_loss": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        reporting={"report_to": None},
        pytrio={
            "training_run": {"display_name": "SFT resume demo"},
            "train_checkpoint": {"display_name": "train-{phase}-{step:08d}"},
        },
        checkpoint={
            "save_every": 2,
            "state_dir": "output/checkpoints/sft-demo",
            "resume_from": args.resume_from,
            "sampler": {
                "enabled": True,
                "save_every": 2,
                "ttl_seconds": None,
            },
        },
    )
    trainer = SFTTrainer(args=config, train_dataset=rows)
    state = await trainer.train(stop_after_step=args.stop_after_step)
    print(f"global_step={state.global_step}")
    print(f"resume_from={state.checkpoint_manifest_path}")
    print(f"sampler_uri={state.sampler_checkpoint_path}")


if __name__ == "__main__":
    asyncio.run(main())
~~~

### 先训练到第 2 步并退出

~~~bash
uv run --no-sync python train_resume.py --stop-after-step 2
~~~

脚本完成第 2 步后保存并退出，打印 global_step=2 和清单路径。清单位于 output/checkpoints/sft-demo/sft-step-00000002.json，也可以直接复制打印的完整路径。

stop_after_step 填写全局步数。暂停时会保存进度；按步数安排的评估照常进行，训练结束时才执行的评估和样本展示留到总目标完成后执行。

### 从第 2 步恢复，继续训练到第 4 步

在新的进程中运行：

~~~bash
uv run --no-sync python train_resume.py \
  --resume-from output/checkpoints/sft-demo/sft-step-00000002.json
~~~

脚本会加载云端模型和优化器状态，恢复数据位置与训练进度，继续完成第 3、4 步。完成后打印 global_step=4 和新的清单路径。

max_steps=4 始终表示总共完成 4 步，恢复后本次还需执行 2 步。固定 LR 或从第一次训练就显式设置 scheduler.total_steps 的调度，可以提高 max_steps；由 max_steps 自动推导衰减总步数时，保持原目标不变。

## 4. 在其他训练入口中使用

PPO、DPO、OPD 和 agent 使用相同的 checkpoint 配置。恢复时重新创建对应的配置和 trainer，设置 checkpoint.resume_from，再调用训练方法。

| 训练入口 | 保存进度并暂停 | 恢复后继续训练 |
| --- | --- | --- |
| SFTTrainer | await trainer.train(stop_after_step=K) | await trainer.train() |
| PPOTrainer | await trainer.train(stop_after_step=K) | await trainer.train() |
| DPOTrainer 异步 | await trainer.train_async(stop_after_step=K) | await trainer.train_async() |
| DPOTrainer 同步 | trainer.train(stop_after_step=K) | trainer.train() |
| OPDTrainer 异步 | await trainer.train_async(stop_after_step=K) | await trainer.train_async() |
| OPDTrainer 同步 | trainer.train(stop_after_step=K) | trainer.train() |
| AgentTrainingLoop | await loop.train(stop_after_step=K) | await loop.train() |
| AgentOPDTrainingLoop | await loop.train(stop_after_step=K) | await loop.train() |

Agent 续训用相同的 Agent 配置和 workflow 创建对应的训练循环，并使用本地 manifest。Agent PPO 系列的完整检查点支持同步或单槽异步 rollout，使用训练器默认的 snapshot factory。Agent OPD 使用同步 rollout。

数据集驱动的 PPO 在异步模式下也支持完整 checkpoint 和 stop_after_step。清单保存
有效模式，恢复时省略该配置或设为 null 会继承清单，显式冲突值会在创建远端客户端前
报错。暂停前提交已消耗的数据行，再保存状态，恢复时从空预取槽继续。完整恢复时训练集
须保持相同、固定且可索引。Agent rollout 仍由自己的 AgentConfig.async_rollouts 控制。

## 5. 日常使用要点

- 意外中断后，可用最近生成的 JSON 清单完整恢复本地状态，也可用 PyTRIO Train URI 恢复远端模型/优化器并推算数据游标。
- 恢复时保持模型、LoRA rank、batch size、seed、学习率与调度配置、采样与评估设置以及数据内容和顺序一致。
- stop_after_step 应大于当前已完成的步数，并且不超过 max_steps。预先安排暂停时，保持原来的总目标步数。
- 使用 output.output_dir 时，本地状态随输出版本隔离；单独设置 state_dir 时也会创建独立版本。续训未设置 state_dir 时，新 manifest 写入本次运行目录。设置 output.add_version: false 后，state_dir 使用指定的精确路径；已有同一步数的 manifest 不会被覆盖。
- 换机器时，携带 JSON 清单并准备相同的数据和配置，使用能访问对应云端 checkpoint 的 PyTRIO 账号登录。
- 将 JSON manifest 路径或 PyTRIO Train checkpoint URI 传给 resume_from；sampler URI 应传给 weights_from。
