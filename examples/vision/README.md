# Image SFT Example

This example trains on two generated local images using both supported content
forms. Install the vision dependencies, configure PyTRIO credentials, and set
`model.name` in `sft.yaml` to a deployment confirmed to support image training.
Run the commands below from the repository root.

## Data Format

The user prompt contains an `image` path and an `image_url` path in sequence;
the assistant completion describes both images. The accepted `image_url` forms
are shown here:

```json
{"type":"image","image":"./images/red.png"}
{"type":"image_url","image_url":{"url":"./images/blue.png"}}
```

Both paths are local and relative to `data.media.base_dir`. Remote image loading
is disabled. The data generator writes the images and train/validation JSONL:

```bash
python -m pip install -e '.[vision]'
python examples/vision/generate_data.py
```

## CLI Smoke Test

Preview the config without creating a PyTRIO client or submitting requests:

```bash
triotune sft --config examples/vision/sft.yaml --print-config
```

With access to an image-capable PyTRIO training service, run the one-step
training and forward-only validation:

```bash
triotune sft \
  --config examples/vision/sft.yaml \
  --output-format json
```

The config sets `batch_size: 1` and `max_steps: 1`. Training saves a Train
checkpoint and exports sampler weights after successful completion; both URIs
appear in the CLI JSON result. Validation reuses one training row to exercise
the forward path. SFT detects image inputs automatically and resolves the
processor for the selected deployment.

## Python SFTTrainer

Run the same one-step training and validation through `SFTTrainer`:

```bash
bash examples/vision/run.sh
```

The script regenerates the local images first. The Python entry point passes
rows directly to `SFTTrainer` and prints the Train checkpoint and sampler
weight URIs on success. If the processor resources do not match the deployment
ID, set `data.media.processor_model_id` in `sft.yaml` to the local processor
resource.
