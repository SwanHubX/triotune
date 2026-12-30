"""Opt-in smoke tests for live PyTRIO and model Hub services.

Run an individual test with `python -m unittest tests.weights_smoke.WeightsSmokeTests.<method>`.
Set TRIOTUNE_WEIGHTS_SMOKE=1 and configure credentials using the relevant SDK.
Use TRIOTUNE_WEIGHTS_CHECKPOINT_ID for the download test. For either upload,
set TRIOTUNE_WEIGHTS_MODEL_PATH to a local artifact and TRIOTUNE_WEIGHTS_REPO_ID
to a dedicated test repository. Uploads create or update that repository.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from triotune import weights


@unittest.skipUnless(os.environ.get("TRIOTUNE_WEIGHTS_SMOKE") == "1", "Live smoke tests require opt-in.")
class WeightsSmokeTests(unittest.TestCase):
    def test_download_checkpoint(self):
        checkpoint_id = os.environ["TRIOTUNE_WEIGHTS_CHECKPOINT_ID"]
        with tempfile.TemporaryDirectory() as directory:
            adapter = weights.download(checkpoint_id=checkpoint_id, output_dir=directory)
            self.assertTrue((adapter / "adapter_config.json").is_file())
            self.assertTrue((adapter / "adapter_model.safetensors").is_file())

    def test_publish_huggingface(self):
        repo_id = os.environ["TRIOTUNE_WEIGHTS_REPO_ID"]
        url = weights.publish_to_hf_hub(
            model_path=os.environ["TRIOTUNE_WEIGHTS_MODEL_PATH"], repo_id=repo_id
        )
        self.assertEqual(url, f"https://huggingface.co/{repo_id}")

    def test_publish_modelscope(self):
        repo_id = os.environ["TRIOTUNE_WEIGHTS_REPO_ID"]
        url = weights.publish_to_ms_hub(
            model_path=os.environ["TRIOTUNE_WEIGHTS_MODEL_PATH"], repo_id=repo_id
        )
        self.assertEqual(url, f"https://www.modelscope.cn/models/{repo_id}")
