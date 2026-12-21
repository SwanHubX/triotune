# Saving progress and resuming training

[中文](../../source_cn/guides/checkpoint-resume.md)
[Documentation index](../index.md)

PyTRIO saves training checkpoints and sampler weights in the cloud. checkpoint.resume_from accepts either a local JSON manifest or a PyTRIO Train checkpoint URI such as trio://run-id/weights/ppo-trainer-step-00000020. A manifest restores the complete local runtime state. A Train URI restores model and optimizer state and derives the step and data cursor from the URI and batch size. Use checkpoint.weights_from to initialize from sampler weights without restoring optimizer state.

**Image SFT limitation:** image source content is not yet verified on resume.
SFT runs with `data.media.enabled: true` reject `checkpoint.state_dir` and
`checkpoint.resume_from` (both local manifests and Train URIs) during
initialization, before reading manifests, serializing rows, or creating remote
clients. This restriction follows the media setting, including image-enabled
runs currently containing only text rows. Comparing paths or URLs alone cannot
prove that resumed training uses the same image. Bytes, PIL objects, and
PreparedInput/ModelInput objects are not written into local checkpoint JSON.

Image SFT retains forward_backward → optim → save ordering, periodic
`checkpoint.save_every` and final remote model/optimizer saves, and sampler
exports. A successful save does not imply image resume support.
`checkpoint.weights_from` can initialize a **new run** from sampler weights,
starting with fresh steps, data cursor, and optimizer state. The run.json record
stores an unsupported status under `metadata.image_checkpoint_resume`.
Text-only mode retains its existing checkpoint behavior.

## 1. Prepare the environment and data

Install the dependencies and log in to PyTRIO from the repository root:

~~~bash
uv sync --locked
uv run --no-sync trio login
~~~

Use the same data in the same order for the initial run and the resumed run. You can use a list, a tuple, or a Hugging Face Dataset with a fixed order; both training and evaluation data must support repeated reads by index.

## 2. Configure progress saving

Set the following fields in your experiment YAML:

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
  resume_from: null # A manifest path or trio:// Train checkpoint URI
  weights_from: null
  sampler:
    enabled: true
    save_every: 2
    ttl_seconds: null
~~~

The CLI resolves local state_dir and resume_from values in YAML relative to that file. Relative paths supplied directly through the CLI or Python are relative to the working directory.

checkpoint.save_every saves model and optimizer state for continuation. The
nested checkpoint.sampler block independently exports inference weights:

- enabled: true enables sampler exports.
- A positive save_every exports every N completed global steps and also at
  successful training completion when the final step was not already exported.
- save_every: 0 exports only after successful training completion.
- Omitting ttl_seconds or setting it to null delegates retention to PyTRIO;
  set a positive number of seconds to request an explicit lifetime.

Set checkpoint.resume_from to a **Train checkpoint URI** to restore model and optimizer state from PyTRIO. The trainer estimates the data cursor as step * batch_size using the step encoded in the URI. Use the same dataset order and batch size when resuming.

For PPO, a Train URI restores only the actor and starts a fresh critic client. Resuming from a URI also leaves local RNG state and reporting history behind. To restore dynamic sampling or Agent training loop state, set checkpoint.resume_from to the **local manifest** path. Complete PPO resume requires a compatible minibatch partition strategy in the manifest and restores each component's actual optimizer counter.

Set checkpoint.weights_from to a **sampler URI** to start a new training run from exported weights. This requires PyTRIO 0.2.12 or newer. Sampler checkpoints contain inference weights only. PPO-family trainers export the actor, and OPD exports the student. The new run starts with a fresh step count, data cursor, RNG state, and optimizer state. PPO creates a fresh critic client when the critic is enabled.

For SFT, RL, and Agent training, choose either --resume-from or --weights-from on the CLI, or set the corresponding field in YAML.

For an SFT Train checkpoint URI, pass the URI directly:

~~~bash
uv run triotune sft --config sft-demo.yaml \
  --resume-from 'trio://run-id/weights/sft-trainer-step-00000020' --max-steps 40
~~~

For example, start a new SFT run from an exported sampler checkpoint:

~~~yaml
checkpoint:
  weights_from: trio://run_17sazsvt3aqy/sampler_weights/sft-sampler-step-00000020
~~~

This is weight initialization, not optimizer continuation. Use a local manifest
when all runtime state, including exact data position and RNG, must be restored.

### Export sampler weights and set display metadata from the CLI

This SFT example runs one update, saves the final Train checkpoint, and exports sampler weights once at successful completion. Every algorithm under sft, rl train, and agent train supports these export and naming flags. See the [training CLI guide](../interfaces/cli.md) for options.

~~~bash
uv run triotune sft \
  --base-model Qwen/Qwen3.5-4B \
  --train-dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --batch-size 3 --max-steps 1 \
  --save-steps 0 --sampler-enabled true --sampler-save-steps 0 \
  --training-run-display-name "SFT run" --sampler-weights-display-name "demo-{step:08d}" \
  --output-format json
~~~

--save-steps sets the periodic Train checkpoint interval. Zero saves the final training state at successful completion. --sampler-save-steps controls the sampler export interval separately. Pass the returned sampler_checkpoint_path to --checkpoint for [inference and evaluation](./training-and-evaluation.md). To start a new training run with those weights, pass the URI to --weights-from.

PyTRIO 0.2.12 or newer supports [resource names and descriptions](../interfaces/configuration.md). `display_name` controls the console label. The internal `name` retains the step so the URI remains usable for resume. New Train URIs use names like `sft-trainer-step-00000002`. Older `sft-step-00000002` URIs still work. Local manifest filenames stay unchanged. You can change labels when resuming.

A periodic save on the last step runs once with `{phase}` set to `step`. A separate save at successful completion uses `final` and keeps the step in its internal name. PyTRIO manages temporary rollout weights. SwanLab and TensorBoard use `reporting.run_name` independently.

When resuming at the target step, Triotune reuses the saved Train URI. A local manifest also lets it reuse a sampler exported at that step or complete a missing export when enabled. A bare Train URI has no export history, so automatic export is skipped if training makes no progress. PPO cannot publish a complete manifest from an actor URI alone until it also saves critic state.

### Pause and resume training from the CLI

The bundled sample contains three rows. These commands consume one row per update, write a local manifest at step 2, and resume to finish step 3.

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

Both commands use the same data order, batch size, and total step limit. For recurring use, put shared parameters in one YAML file and pass it to both commands with --config. Save manifests for a separate experiment in a new directory.

## 3. Run a complete SFT example

Save the following script as train_resume.py in the repository root. It uses 4 fixed examples, targets 4 training steps, and accepts pause and resume arguments.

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

### Train through step 2 and exit

~~~bash
uv run --no-sync python train_resume.py --stop-after-step 2
~~~

After completing step 2, the script saves progress and exits, printing global_step=2 and the manifest path. The manifest is at output/checkpoints/sft-demo/sft-step-00000002.json; you can also copy the full path printed by the script.

stop_after_step takes a global step number. Pausing saves progress; evaluations scheduled at step intervals still run, while evaluations and sample displays scheduled for the end of training run after the total target is reached.

### Resume from step 2 and continue through step 4

Run the following in a new process:

~~~bash
uv run --no-sync python train_resume.py \
  --resume-from output/checkpoints/sft-demo/sft-step-00000002.json
~~~

The script loads the cloud model and optimizer states, restores the data position and training progress, and completes steps 3 and 4. It then prints global_step=4 and the new manifest path.

max_steps=4 always means 4 completed steps in total, so this resumed run performs 2 more steps. For constant LR or a schedule with scheduler.total_steps set explicitly from the first run, you can increase max_steps. Keep the original target when the decay horizon is inferred from max_steps.

## 4. Use other training entry points

PPO, DPO, OPD, and agents use the same checkpoint configuration. To resume, recreate the corresponding configuration and trainer, set checkpoint.resume_from, and call the training method.

| Training entry point | Save progress and pause | Continue after restoring |
| --- | --- | --- |
| SFTTrainer | await trainer.train(stop_after_step=K) | await trainer.train() |
| PPOTrainer | await trainer.train(stop_after_step=K) | await trainer.train() |
| DPOTrainer async | await trainer.train_async(stop_after_step=K) | await trainer.train_async() |
| DPOTrainer sync | trainer.train(stop_after_step=K) | trainer.train() |
| OPDTrainer async | await trainer.train_async(stop_after_step=K) | await trainer.train_async() |
| OPDTrainer sync | trainer.train(stop_after_step=K) | trainer.train() |
| AgentTrainingLoop | await loop.train(stop_after_step=K) | await loop.train() |
| AgentOPDTrainingLoop | await loop.train(stop_after_step=K) | await loop.train() |

To resume Agent training, use a local manifest and recreate the matching loop with the same Agent configuration and workflow. Complete Agent PPO-family checkpoints support synchronous or single-slot asynchronous rollouts with the trainer's default snapshot factory. Agent OPD uses synchronous rollouts.

Dataset-driven PPO supports complete checkpoints and stop_after_step with
asynchronous rollouts. The manifest records the effective mode. Resume inherits
it when the setting is omitted or null, and rejects a conflicting explicit
value before creating a remote client. A paused run commits its consumed rows
before saving, then resumes with an empty rollout slot. Keep the same fixed,
indexed dataset for complete resume. Agent rollouts continue to use their own
AgentConfig.async_rollouts setting.

## 5. Everyday usage

- After an unexpected interruption, use the latest complete JSON manifest for full local-state recovery, or a PyTRIO Train URI to restore remote model/optimizer state and infer the data cursor.
- Keep the model, LoRA rank, batch size, seed, learning rate and scheduler configuration, sampling and evaluation settings, and data content and order the same when resuming.
- Set stop_after_step above the current completed step count and no higher than max_steps. Keep the original total target when planning a pause.
- With output.output_dir, local state follows the output version. A standalone state_dir also receives independent versions. Resuming without state_dir writes new manifests under the current run directory. Set output.add_version: false to use the exact state_dir path; an existing same-step manifest is preserved.
- When moving to another machine, bring the JSON manifest, prepare the same data and configuration, and log in with a PyTRIO account that can access the corresponding cloud checkpoint.
- Pass a JSON manifest path or a PyTRIO Train checkpoint URI to resume_from. Sampler URIs belong in weights_from.
