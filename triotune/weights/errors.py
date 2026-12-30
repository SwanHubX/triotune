"""Exceptions shared by the local model-weight lifecycle APIs.

This module deliberately depends only on the Python standard library. It can
be imported by lightweight callers without importing a model framework or a
Hub client.
"""

from pathlib import Path


class WeightsError(RuntimeError):
    """Base class for failures while downloading, building, or publishing weights."""


class WeightsDownloadError(WeightsError):
    """A PyTRIO checkpoint could not be downloaded or materialized locally."""


class WeightsArtifactError(WeightsError):
    """A local checkpoint or model directory does not meet its file contract."""


class WeightsBuildError(WeightsError):
    """A local adapter could not be converted into its requested model artifact."""


class _UnsupportedAdapterLayout(WeightsBuildError):
    """An adapter layout that the exporter cannot represent without losing weights."""


class WeightsPublishError(WeightsError):
    """A validated local artifact could not be published to a model Hub."""

    def __init__(self, message: str, *, local_path: Path | None = None) -> None:
        super().__init__(message)
        self.local_path = local_path
