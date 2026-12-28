"""OPSD sampler export naming and cadence tests."""

import unittest
from types import SimpleNamespace

from triotune.api import CheckpointConfig, PyTRIOConfig
from triotune.utils.sampler_checkpoint import SamplerCheckpoint


class OPSDSamplerCheckpointTests(unittest.TestCase):
    def test_opsd_sampler_uses_stable_algorithm_name(self):
        config = SimpleNamespace(
            checkpoint=SimpleNamespace(
                sampler=SimpleNamespace(enabled=True, save_every=2, ttl_seconds=60),
                metadata_kwargs=lambda: {},
            ),
            pytrio=PyTRIOConfig(),
        )
        checkpoint = SamplerCheckpoint.from_config(config, "opsd")
        self.assertEqual(checkpoint.label, "opsd")
        self.assertTrue(checkpoint.due(2))
        self.assertFalse(checkpoint.due(1))
        self.assertEqual(checkpoint._kwargs(2)["name"], "opsd-sampler-step-00000002")
