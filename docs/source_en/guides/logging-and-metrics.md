# Run artifacts and metrics

[中文](../../source_cn/guides/logging-and-metrics.md) · [Documentation index](../index.md)

Start with the run directory to see which settings took effect, where the run stopped, and which checkpoint it produced.

## Training runs

The default artifact directory is output/<algorithm>/<run-id>/ under the current working directory. Set TRIOTUNE_OUTPUT_DIR to change the default root. When output.output_dir or --output-dir is set, each training launch creates a separate version directory and preserves earlier runs. [CLI reference](../interfaces/cli.md)

```yaml
output:
  output_dir: ./output/qwen4-ppo-demo
  add_version: true  # default
checkpoint:
  state_dir: ./output/qwen4-ppo-demo/state  # optional, enables local state saving
```

With output_dir set, artifacts go into separate version directories. A state_dir inside output_dir follows that run's version; an external or standalone state_dir receives its own version. A resume without state_dir writes manifests under the new run's state/ directory. Versioning alone does not enable local state saving.

Set output.add_version: false to use an exact directory; it must be empty. Each version's run.json records the start mode, resume source, and training progress.

SFT, DPO, OPD, PPO-family and AgentRL training report their first update, including direct trainer step calls. If the update takes longer, the English status repeats approximately every 30 seconds until it completes. Status messages go to stderr. Standalone evaluation and inference do not emit training update status.

Each completed training step also prints `step_tokens`, the model-input tokens processed for that update, alongside `train_tokens_total`, the cumulative count. PPO-family counts include actor and critic training work; Agent PPO-family and Agent OPD use the same per-update metric profiles. CLI progress and direct Python trainer `step()` calls report these values to stderr.

In YAML, output.output_dir is relative to the configuration file. The CLI --output-dir is relative to the working directory. Earlier SFT versions resolved YAML output paths from the working directory, so check existing configurations when upgrading. --print-config displays resolved absolute paths.

Run directories are checked and reserved before creating a remote training client. If an exact directory already contains files, select an empty directory or enable output.add_version. To resume training, also supply the checkpoint with --resume-from. A forced termination may leave .triotune-run.lock; remove it only after confirming no process is using the directory. Python API users should call close() if they create a trainer but do not train.

| File | What to look for |
| --- | --- |
| run.json | Run status, model, package versions, and progress. Look here first after a pause or failure. |
| config.json | Effective settings saved by the trainer. Compare it between runs to check which overrides took effect. |
| result.json | Trainer state at the end of the run, with metrics and checkpoint fields under state when available. An explicit result path can place it outside the run directory. |
| artifacts.json | Index of recorded local files and exact PyTRIO checkpoint URIs. Check the step and final flag before reusing a checkpoint from a failed run. |
| logs/train.log | Lifecycle events and per-step summaries when the training log is enabled. |
| logs/metrics-*.jsonl | Metric history. |
| episodes.jsonl | Agent episode records when file logging is active. The workflow can specify a separate trace path. |

File availability depends on the run stage and output settings. If you set `reporting.log_dir`, look there for the training log and metric history. Training runs can record `success`, `paused`, or `failed` in `run.json`. After a failure, check the last recorded step and use the artifact index to find any saved checkpoint.

## Read training metrics

| Workflow | Reading the validation metrics |
| --- | --- |
| SFT | eval/loss and eval/perplexity measure prediction of supervised tokens. |
| DPO | eval/reward_accuracy measures how often the chosen response has the higher implicit reward. eval/reward_margin measures the average reward difference. |
| PPO and GRPO | eval/reward_mean averages the recipe's reward over sampled responses. The reward function defines what it measures. |
| Prompt OPD | eval/reverse_kl_sampled estimates student–teacher divergence on sampled completions. Use standalone evaluation to measure task accuracy. |

SwanLab and TensorBoard can display the trainer's metrics when configured. Use the same validation split and settings when comparing runs. Use PyTRIO's server records for service token usage. [Standalone evaluation](./training-and-evaluation.md)

## Evaluation runs

With `--output-dir`, predictions go to `predictions.jsonl`, effective settings to `config.json`, and run counters and status to `run.json`. Evaluation also writes `metrics.json` when aggregation finishes. Inference defaults to JSONL on stdout. With `--output FILE`, inference saves predictions to FILE and writes FILE.config.json and FILE.run.json beside it.

Open `run.json` before interpreting partial predictions. A run can finish with `completed_with_errors` when some recorded Agent episodes have system failures. A failed or interrupted run may leave predictions already written without aggregate metrics. Use a fresh output path for a retry.

## Checkpoints

Use the sampler URI from `sampler_checkpoint_path` in `triotune infer` or `triotune eval` with the original base model ID. To continue exact training progress, set `checkpoint.resume_from` to the full training-state manifest. A PyTRIO Train URI also works with `resume_from` when only the remote model/optimizer state is available. To initialize a new run from sampler weights, set `checkpoint.weights_from`. [Checkpoint and resume](./checkpoint-resume.md)

## Persisted inputs

Prediction and Agent episode records may include original input rows and tool payloads. Use repeatable omit-field options where supported if those records contain credentials or sensitive data. Existing evaluation output directories are not overwritten.
