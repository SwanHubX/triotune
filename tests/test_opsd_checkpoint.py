"""OPSD checkpoint URI and algorithm identity tests."""

import unittest

from triotune.utils.checkpoint import training_checkpoint_uri


class OPSDCheckpointTests(unittest.TestCase):
    def test_opsd_train_uri_resolves_algorithm_and_step(self):
        self.assertEqual(
            training_checkpoint_uri("trio://run/weights/opsd-trainer-step-00000012"),
            ("opsd", 12),
        )

    def test_sampler_uri_is_not_accepted_as_train_checkpoint(self):
        with self.assertRaisesRegex(ValueError, "weights_from"):
            training_checkpoint_uri("trio://run/sampler_weights/opsd-sampler-step-00000012")
