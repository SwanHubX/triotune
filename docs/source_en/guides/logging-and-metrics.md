# Run artifacts and metrics

[中文](../../source_cn/guides/logging-and-metrics.md) · [Documentation index](../index.md)

Start with the run directory to see which settings took effect, where the run stopped, and which checkpoint it produced.

## Training runs

Triotune defaults to `<cwd>/output/<algorithm>/<run-id>/`. Existing overrides through `output.root_dir` and `TRIOTUNE_OUTPUT_DIR` are unchanged. Setting `output.output_dir` or the training CLI's `--output-dir` selects an experiment parent: every launch creates a separate `v<index>-<timestamp>/` child. Reusing the same configuration preserves previous runs, including legacy files stored directly in the parent. [CLI reference](../interfaces/cli.md)

```yaml
output:
  output_dir: ./output/qwen4-ppo-demo
  add_version: true  # default
checkpoint:
  state_dir: ./output/qwen4-ppo-demo/state  # optional, enables complete local checkpoints
```

This writes artifacts to `output/qwen4-ppo-demo/v0-<timestamp>/` and manifests to that run's `state/`. Rerunning uses `v1-<timestamp>/state/`. A `state_dir` nested under the experiment parent keeps its relative layout; an external state directory becomes `<state_dir>/<current-version>/`. A local-manifest or Train-URI resume without `state_dir` writes new manifests into the new run's `state/`, preserving the source. When only `checkpoint.state_dir` is set, run artifacts still use `<cwd>/output/<algorithm>/<run-id>/` while manifests receive independent `<state_dir>/v<index>-<timestamp>/` directories. State remains isolated when run artifact output is disabled. Configuring `output_dir` alone does not enable complete local checkpoints.

Scripts that need an exact directory should set `output.add_version: false`; that mode still requires an empty directory and refuses to overwrite a run. Versioning changes where files such as `result.json` are stored; use the startup log and artifact index to find their effective paths. `config.json` records actual output and state destinations. In `run.json`, `start_mode` is `new_training`, `full_resume`, or `weights_warm_start`; `resume_from` / `weights_from` retain the source, `source_run_id` is filled only when locally identifiable, `start_step` records the initial step, and `global_step` tracks completed progress. Scan `v*/run.json` for history without a shared index.

SFT, DPO, OPD, PPO-family and AgentRL training report their first update, including direct trainer step calls. If the update takes longer, the English status repeats approximately every 30 seconds until it completes. Status messages go to stderr. Standalone evaluation and inference do not emit training update status.

In YAML, `output.output_dir` and `output.root_dir` are relative to the configuration file. The CLI `--output-dir` is relative to the working directory. Earlier SFT versions resolved YAML output paths from the working directory, so check existing configurations when upgrading. `--print-config` displays resolved absolute paths; an automatically allocated run ID is generated when training starts.

Run directories are checked and reserved before creating a remote training client. If an exact directory already contains files, select a new empty directory or enable `output.add_version` to allocate an independent version. To resume training, also supply the checkpoint with `--resume-from`. If a process is forcibly terminated before writing its run record, `.triotune-run.lock` may remain. After confirming no process is using the directory, remove that reservation file and inspect any remaining contents. Python API users should call the trainer's `close()` if they create a trainer but do not train.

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
