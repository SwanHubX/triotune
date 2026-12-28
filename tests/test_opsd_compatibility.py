"""OPSD compatibility checks for the declared Python and PyTRIO ranges."""

import sys
import unittest
from importlib.metadata import version

from packaging.version import Version

import pytrio

from triotune.api import OPSDConfig
from triotune.trainer.opd import OPSDExecutionPlan, OPSDTeacherPhase


class OPSDCompatibilityTests(unittest.TestCase):
    def test_python_version_matches_project_floor(self):
        self.assertGreaterEqual(sys.version_info[:2], (3, 10))

    def test_pytrio_version_matches_project_floor(self):
        self.assertGreaterEqual(Version(version("pytrio")), Version("0.2.9"))

    def test_required_sampled_token_api_surface_exists(self):
        self.assertTrue(callable(getattr(pytrio.SamplingClient, "compute_logprobs", None)))
        self.assertTrue(callable(getattr(pytrio.SamplingClient, "compute_logprobs_async", None)))
        self.assertTrue(callable(getattr(pytrio.TrainingClient, "forward_backward", None)))
        self.assertTrue(callable(getattr(pytrio.TrainingClient, "optim_step", None)))

    def test_opsd_configuration_and_execution_plan_import_on_supported_sdk(self):
        config = OPSDConfig(model={"name": "base"})
        self.assertEqual(config.problem_key, "problem")
        self.assertIsInstance(OPSDExecutionPlan(), OPSDExecutionPlan)
        self.assertIsInstance(OPSDTeacherPhase(), OPSDTeacherPhase)
