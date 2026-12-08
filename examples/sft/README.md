# SFT Example

This example performs supervised fine-tuning on the reference GSM8K solutions.
Questions are used as prompts and excluded from the loss, while the reasoning
and final answers are used as completions and included in the loss.

## Files

| File | Purpose |
| --- | --- |
| gsm8k_sft_args.yaml | Complete training configuration |
| gsm8k_sft.py | Python API entry point |
| run_cli.sh | `triotune sft` CLI entry point |
| baseline.yaml | Minimal baseline configuration without a dataset source |
| samples/tiny_prompt_completion.jsonl | Three prompt/completion sample rows |

## Minimal Dataset Example

The repository includes three ready-to-load prompt/completion examples:

```jsonl
{"prompt":"Question: What is 2 + 2?\nAnswer: ","completion":"4"}
{"prompt":"Question: What is the capital of Japan?\nAnswer: ","completion":"Tokyo"}
{"prompt":"Translate 'hello' into Chinese: ","completion":"你好"}
```

First, inspect the minimal configuration and dataset path. `--print-config`
does not create a PyTRIO client or submit any training requests:

```bash
triotune sft \
  --config examples/sft/baseline.yaml \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --print-config
```

With access to a PyTRIO training service, use the same sample dataset for a
single training step:

```bash
triotune sft \
  --config examples/sft/baseline.yaml \
  --dataset examples/sft/samples/tiny_prompt_completion.jsonl \
  --stop-after-step 1 \
  --output-format json
```

Prompt/completion rows include only the completion in the loss by default. To
try the `text`, `messages`, or pre-tokenized `input_ids` formats, create a
separate sample file for each format instead of mixing formats in one file.

## Setup

Install the locked environment from the repository root:

```bash
uv sync --locked
```

Follow [Prepare GSM8K Data](../../docs/algorithms/sft.md#prepare-gsm8k-data)
to generate:

```text
data/gsm8k_sft_train.jsonl
data/gsm8k_sft_test.jsonl
```

Training also requires a valid PyTRIO account, access to the selected model,
and an available training service.

## CLI Usage

Run from the repository root:

```bash
bash examples/sft/run_cli.sh
```

Command-line options override the corresponding YAML values. For example:

```bash
bash examples/sft/run_cli.sh --max-steps 10 --dataset-max-examples 40
```

The script is equivalent to the following command and forwards any additional
arguments to the CLI:

```bash
triotune sft --config examples/sft/gsm8k_sft_args.yaml
```

The referenced YAML enables `checkpoint.sampler` so inference weights are
exported every configured number of global steps and at successful completion.
Set `sampler.save_every: 0` for final-only export. `sampler.ttl_seconds` may be
omitted or set to `null` to use PyTRIO's retention policy. These are YAML fields,
not additional flags appended to the launch command.

## CLI Smoke Test

First, check the console script, configuration parsing, paths, and option
overrides. This command does not create a PyTRIO client or submit training
requests:

```bash
bash examples/sft/run_cli.sh --print-config
```

With access to a PyTRIO training service, run a single-step smoke test:

```bash
bash examples/sft/run_cli.sh \
  --max-steps 1 \
  --dataset-max-examples 2 \
  --eval-max-examples 2 \
  --stop-after-step 1 \
  --output-format json
```

On success, the process exits with status 0, reports `global_step` as 1, and
returns a training checkpoint. The first training operation also creates
`output/sft/<timestamp>-<short-id>/` with the effective configuration, run and
result manifests, a local metric history, and an artifact index containing the
exact PyTRIO checkpoint URI.

To keep stdout available for scripts while also saving the complete final
`SFTState`, provide an explicit result file. Training and evaluation progress
remain on stderr, and the parent directory is created when needed:

```bash
bash examples/sft/run_cli.sh \
  --result-path output/gsm8k-sft/train_results.json
```

The explicit result path replaces the run-local result destination and is
recorded as an external artifact. `--output-dir` selects one exact run
directory, while `--output-root` or `TRIOTUNE_OUTPUT_DIR` selects a root below
which a new SFT run is allocated. `--no-output` disables automatic run
artifacts; an explicit `--result-path` continues to work in that mode.

## Python API Usage

The Python entry point remains available:

```bash
uv run python examples/sft/gsm8k_sft.py \
  --config examples/sft/gsm8k_sft_args.yaml
```

See the [SFT documentation](../../docs/algorithms/sft.md) for configuration
fields, dataset formats, and supervision masks.
