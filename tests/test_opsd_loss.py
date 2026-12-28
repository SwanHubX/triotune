"""OPSD sampled-token loss and Datum tests."""

import unittest

from triotune.trainer.opd.datum import build_opsd_datum
from triotune.trainer.opd.loss import opsd_advantages


class OPSDLossTests(unittest.TestCase):
    def test_advantage_sign_and_kl_coefficient(self):
        self.assertEqual(opsd_advantages([-2.0, -1.0], [-1.0, -2.0], kl_coef=2), [2.0, -2.0])

    def test_invalid_alignment_and_logprobs_fail(self):
        with self.assertRaises(ValueError):
            opsd_advantages([-1.0], [-1.0, -2.0], kl_coef=1)
        with self.assertRaises(ValueError):
            opsd_advantages([-1.0], [0.5], kl_coef=1)

    def test_prompt_is_masked_and_completion_fields_align(self):
        datum = build_opsd_datum([10, 11], [12, 13], [-0.2, -0.3], [1.0, 0.5])
        self.assertEqual(datum.loss_fn_inputs["target_tokens"].data, [-100, 12, 13])
        self.assertEqual(datum.loss_fn_inputs["logprobs"].data[0], 0.0)
        self.assertAlmostEqual(datum.loss_fn_inputs["logprobs"].data[1], -0.2, places=6)
        self.assertAlmostEqual(datum.loss_fn_inputs["logprobs"].data[2], -0.3, places=6)
        self.assertEqual(datum.loss_fn_inputs["advantages"].data[0], 0.0)
        self.assertAlmostEqual(datum.loss_fn_inputs["advantages"].data[1], 1.0, places=6)
        self.assertAlmostEqual(datum.loss_fn_inputs["advantages"].data[2], 0.5, places=6)
