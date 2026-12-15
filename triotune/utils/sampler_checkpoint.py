"""Persistent Playground exports with a cadence separate from Train saves."""

from ..api.client_api import call, submit_async, wait_async
from .checkpoint import checkpoint_path, display_algorithm, weight_metadata


class SamplerCheckpoint:
    """Export actor/student weights, never optimizer or critic state.

    Manual exports obey enabled and skip an already exported step. Automatic
    callers use due() for intervals and successful completion. State/reporting
    changes happen only after a valid SDK response has been received.
    """

    def __init__(self, config, algorithm, *, metadata=None, resource=None, label=None):
        self.config = config
        self.algorithm = algorithm
        self.label = label or algorithm
        self.resource = resource
        self._metadata = dict(metadata or {})
        self.saved_step = None
        self.saved_ttl_seconds = None

    @classmethod
    def from_config(cls, config, algorithm):
        return cls(
            config.checkpoint.sampler, algorithm,
            label=display_algorithm(config, algorithm),
            metadata=config.checkpoint.metadata_kwargs(),
            resource=config.pytrio.sampler_weights,
        )

    def restore(self, metadata):
        """Retain export cadence across processes without re-exporting weights."""
        self.saved_step = metadata["step"]
        self.saved_ttl_seconds = metadata["ttl_seconds"]

    def metadata(self, path):
        # Vendored manifests contain a URI without its original export step.
        # Preserve it without guessing which weights it represents.
        return dict(uri=path, step=self.saved_step, ttl_seconds=self.saved_ttl_seconds)

    def due(self, step, *, final=False):
        return (
            self.config.enabled
            and step > 0
            and step != self.saved_step
            and (
                final
                or bool(self.config.save_every and step % self.config.save_every == 0)
            )
        )

    def _kwargs(self, step, *, final=False):
        kwargs = {
            "name": f"{self.algorithm}-sampler-step-{step:08d}",
            "ttl_seconds": self.config.ttl_seconds,
            **self._metadata,
        }
        if self.resource is not None:
            kwargs.update(weight_metadata(self.resource, self.label, step, final=final))
        return kwargs

    def _publish(self, saved, state, reporter, step):
        path = checkpoint_path(saved, method="save_weights_for_sampler")
        state.sampler_checkpoint_path = path
        self.saved_step = step
        self.saved_ttl_seconds = self.config.ttl_seconds
        reporter.log_text(key="checkpoint/sampler_path", data=path, step=step)
        return path

    def save(self, client, state, reporter, *, final=False):
        step = state.global_step
        if not self.due(step, final=True):
            return state.sampler_checkpoint_path
        saved = call(client, "save_weights_for_sampler", **self._kwargs(step, final=final))
        return self._publish(saved, state, reporter, step)

    async def submit_async(self, client, step, *, final=False):
        """Submit immediately after the corresponding optimizer (SFT pipeline)."""
        return await submit_async(
            client, "save_weights_for_sampler", **self._kwargs(step, final=final)
        )

    async def collect_async(self, future, state, reporter, step):
        saved = await wait_async(future)
        return self._publish(saved, state, reporter, step)

    async def save_async(self, client, state, reporter, *, final=False):
        step = state.global_step
        if not self.due(step, final=True):
            return state.sampler_checkpoint_path
        future = await self.submit_async(client, step, final=final)
        return await self.collect_async(future, state, reporter, step)
