"""Route standalone operations and full releases to the public weights API.

Parser construction uses only the standard library. Each handler imports the
public API at execution time so help also works in a base wheel installation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..weights import ModelCardConfig, ReleaseResult


_HUBS = ("huggingface", "modelscope")
_CREDENTIAL_ENV = ("PYTRIO_API_KEY", "HF_TOKEN", "MODELSCOPE_API_TOKEN")
_URL_WITH_QUERY = re.compile(r"""https?://[^\s<>"'?]+\?[^\s<>"']+""", re.IGNORECASE)
_PARSE_CREDENTIALS: ContextVar[tuple[str, ...] | None] = ContextVar("weights_parse_credentials", default=None)


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------


class WeightsArgumentParser(argparse.ArgumentParser):
    """Keep argparse diagnostics safe for weights commands and their subparsers."""

    def parse_args(
        self, args: Sequence[str] | None = None, namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        argv = list(sys.argv[1:] if args is None else args)
        command = next((arg for arg in argv if not arg.startswith("-")), None)
        if command != "weights":
            return super().parse_args(argv, namespace)

        # argparse can echo an unrecognized argument before a handler runs.
        # Share the credential values with nested parsers for this parse only,
        # including a token flag supplied to the wrong weights action.
        credentials = []
        for index, arg in enumerate(argv):
            flag, separator, value = arg.partition("=")
            if flag in {"--token", "--api-key"}:
                if separator:
                    credentials.append(value)
                elif index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                    credentials.append(argv[index + 1])
        scope = _PARSE_CREDENTIALS.set(tuple(credentials))
        try:
            return super().parse_args(argv, namespace)
        finally:
            _PARSE_CREDENTIALS.reset(scope)

    def error(self, message: str) -> None:
        """Use argparse's standard usage and exit policy with a safe message."""

        credentials = _PARSE_CREDENTIALS.get()
        super().error(_redact(message, credentials) if credentials is not None else message)


def _nonempty(value: str) -> str:
    """Reject empty CLI values without echoing them or altering local paths."""

    if not value.strip():
        raise argparse.ArgumentTypeError("value must not be empty")
    return value


def _path(value: str) -> Path:
    """Preserve cwd-relative inputs and let the weights API validate artifacts."""

    return Path(_nonempty(value))


def add_parser(root_subparsers: Any) -> None:
    """Register the required weights action beneath the root CLI."""

    parser = root_subparsers.add_parser("weights", help="Prepare and publish model weights.")
    actions = parser.add_subparsers(dest="action", required=True)
    add_download_parser(actions)
    add_merge_parser(actions)
    add_adapter_parser(actions)
    add_publish_parser(actions)
    add_release_parser(actions)


def add_download_parser(action_subparsers: Any) -> None:
    """Register archive download and optional adapter extraction."""

    parser = action_subparsers.add_parser("download", help="Download a PyTRIO checkpoint.")
    parser.add_argument("--checkpoint-id", required=True, type=_nonempty, metavar="ID")
    parser.add_argument("--output-dir", required=True, type=_path, metavar="PATH")
    parser.add_argument("--archive-only", action="store_true", help="Keep the archive without extracting it.")
    # Older PyTRIO SDK releases default to resuming. Always pass the explicit
    # CLI value so a fresh transfer is consistent across supported versions.
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=False,
        help="Resume an existing archive download.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output.")
    parser.add_argument("--api-key", help="PyTRIO API key. Prefer the PYTRIO_API_KEY environment variable.")
    parser.set_defaults(command_handler=run_download)


def add_merge_parser(action_subparsers: Any) -> None:
    """Register full-model construction against either base-model source."""

    parser = action_subparsers.add_parser("merge", help="Merge a LoRA adapter into its base model.")
    parser.add_argument("--base-model", required=True, type=_nonempty, metavar="MODEL")
    parser.add_argument("--base-source", choices=_HUBS, default="huggingface")
    parser.add_argument("--adapter-path", required=True, type=_path, metavar="PATH")
    parser.add_argument("--output-path", required=True, type=_path, metavar="PATH")
    # Omitted options belong to the builders. SUPPRESS keeps their API
    # defaults effective without duplicating literal defaults in the CLI.
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=argparse.SUPPRESS)
    parser.add_argument("--merge-strategy", choices=("auto", "shard", "full"), default=argparse.SUPPRESS)
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code.")
    parser.set_defaults(command_handler=run_merge)


def add_adapter_parser(action_subparsers: Any) -> None:
    """Register PEFT export using the adapter API's base-model resolver."""

    parser = action_subparsers.add_parser("adapter", help="Convert a checkpoint to a PEFT LoRA adapter.")
    parser.add_argument("--base-model", required=True, type=_nonempty, metavar="MODEL")
    parser.add_argument("--adapter-path", required=True, type=_path, metavar="PATH")
    parser.add_argument("--output-path", required=True, type=_path, metavar="PATH")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom tokenizer code.")
    parser.set_defaults(command_handler=run_adapter)


def add_publish_parser(action_subparsers: Any) -> None:
    """Register publication with one explicit Hub and optional card metadata."""

    parser = action_subparsers.add_parser("publish", help="Upload a model or adapter to a Hub.")
    parser.add_argument("--model-path", required=True, type=_path, metavar="PATH")
    _add_hub_options(parser)
    parser.set_defaults(command_handler=run_publish)


def _add_hub_options(parser: argparse.ArgumentParser) -> None:
    """Use the same destination, visibility, and credential flags for both uploads."""

    parser.add_argument("--hub", required=True, choices=_HUBS)
    parser.add_argument("--repo-id", required=True, type=_nonempty, metavar="OWNER/NAME")
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument("--private", dest="private", action="store_true", help="Use a private repository (default).")
    visibility.add_argument("--public", dest="private", action="store_false", help="Use a public repository.")
    parser.add_argument(
        "--token",
        help="Hub token. Prefer HF_TOKEN for Hugging Face or MODELSCOPE_API_TOKEN for ModelScope.",
    )
    parser.add_argument("--model-card", type=_path, metavar="PATH", help="JSON or YAML model-card metadata.")
    parser.set_defaults(private=True)


def add_release_parser(action_subparsers: Any) -> None:
    """Register a resumable checkpoint-to-Hub release."""

    parser = action_subparsers.add_parser("release", help="Download, build, and publish a checkpoint.")
    parser.add_argument("--checkpoint-id", required=True, type=_nonempty, metavar="ID")
    parser.add_argument("--base-model", required=True, type=_nonempty, metavar="MODEL")
    parser.add_argument("--artifact", required=True, choices=("merged", "adapter"))
    parser.add_argument("--output-dir", required=True, type=_path, metavar="PATH",
                        help="Directory for the checkpoint, artifact, and release manifest.")
    _add_hub_options(parser)
    parser.add_argument("--api-key", help="PyTRIO API key. Prefer the PYTRIO_API_KEY environment variable.")
    # An adapter uses the API's Hugging Face resolver. Omit unset fields so
    # explicit merge flags can be rejected even when they match API defaults.
    parser.add_argument("--base-source", choices=_HUBS, default=argparse.SUPPRESS,
                        help="Base model source for a merged artifact (default: huggingface).")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default=argparse.SUPPRESS,
                        help="Weight dtype for a merged artifact.")
    parser.add_argument("--merge-strategy", choices=("auto", "shard", "full"), default=argparse.SUPPRESS,
                        help="Merge strategy for a merged artifact.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code.")
    parser.set_defaults(command_handler=run_release)


# ---------------------------------------------------------------------------
# Model-card input and CLI output
# ---------------------------------------------------------------------------


def _load_model_card(path: Path) -> ModelCardConfig:
    """Read metadata locally and report schema errors before contacting a Hub."""

    import yaml

    from ..weights import ModelCardConfig

    try:
        source = path.read_text(encoding="utf-8")
        metadata = json.loads(source) if path.suffix.lower() == ".json" else yaml.safe_load(source)
    except (OSError, ValueError, yaml.YAMLError):
        # Decoder exceptions can include the contents of the file, so only
        # include the path in CLI diagnostics.
        raise ValueError(f"Could not read model-card metadata as JSON or YAML: {path}") from None

    if not isinstance(metadata, Mapping):
        raise ValueError(f"Model-card metadata must be a mapping: {path}")
    unknown = metadata.keys() - {field.name for field in fields(ModelCardConfig)}
    if unknown:
        names = ", ".join(sorted(map(repr, unknown)))
        raise ValueError(f"Unknown model-card fields in {path}: {names}")
    if "base_model" not in metadata:
        raise ValueError(f"Missing model-card field 'base_model' in {path}")
    return ModelCardConfig(**metadata)


def _redact(text: str, credentials: tuple[str, ...]) -> str:
    """Remove signed links and the credential values known to this command."""

    text = _URL_WITH_QUERY.sub("[redacted URL]", text)
    for credential in sorted(set(credentials), key=len, reverse=True):
        if credential:
            text = text.replace(credential, "[redacted]")
    return text


def _run_operation(
    operation: Callable[..., Any], *, render_result: Callable[[Any], str] = str, **options: Any,
) -> int:
    """Print the API result or propagate a safe failure to the root CLI."""

    credentials = (
        options.get("token") or "", options.get("api_key") or "",
        *(os.environ.get(name, "") for name in _CREDENTIAL_ENV),
    )
    try:
        result = operation(**options)
    except Exception as error:
        original_message = str(error)
        message = _redact(original_message, credentials)
        local_path = getattr(error, "local_path", None)
        if local_path is not None and str(local_path) not in original_message:
            # Publication errors can expose a retained artifact separately
            # from their message. Keep the recovery path in the safe output.
            message += f"\nArtifact retained at {_redact(str(local_path), credentials)}."
        notes = tuple(getattr(error, "__notes__", ()))
        safe_notes = tuple(_redact(note, credentials) for note in notes)
        if (
            message == original_message
            and safe_notes == notes
            and error.__cause__ is None
            and error.__context__ is None
        ):
            raise
        # The SDK cause may contain credentials or a signed download URL.
        # Keep the operation's traceback for --debug without rendering that
        # cause or repeating unsanitized exception notes in the root CLI.
        safe_error = RuntimeError(message).with_traceback(error.__traceback__)
        if safe_notes:
            safe_error.__notes__ = list(safe_notes)
        raise safe_error from None
    print(_redact(render_result(result), credentials))
    return 0


# ---------------------------------------------------------------------------
# Command-local status logging
# ---------------------------------------------------------------------------


@contextmanager
def _show_status(logger_name: str):
    """Route one API module's status to stderr for the duration of a command."""

    logger = logging.getLogger(logger_name)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        yield
    finally:
        # Keep the logging setup local when callers invoke main repeatedly.
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        handler.close()


# ---------------------------------------------------------------------------
# Python API dispatch
# ---------------------------------------------------------------------------


def run_download(namespace: argparse.Namespace) -> int:
    """Download or reuse a checkpoint and print its archive or adapter path."""

    from ..weights import download

    # Use the API's own download and reuse messages. Send them to the same
    # stream as progress so stdout contains only the result path.
    with _show_status("triotune.weights.download"):
        return _run_operation(
            download,
            checkpoint_id=namespace.checkpoint_id,
            output_dir=namespace.output_dir,
            extract=not namespace.archive_only,
            resume=namespace.resume,
            overwrite=namespace.overwrite,
            api_key=namespace.api_key,
            show_progress=True,
            reuse_existing=True,
        )


def run_merge(namespace: argparse.Namespace) -> int:
    """Use the selected Hub only to resolve the base model for the local merge."""

    from .. import weights

    build = weights.build_hf_model if namespace.base_source == "huggingface" else weights.build_ms_model
    optional = {key: vars(namespace)[key] for key in ("dtype", "merge_strategy") if key in vars(namespace)}
    return _run_operation(
        build,
        base_model=namespace.base_model,
        adapter_path=namespace.adapter_path,
        output_path=namespace.output_path,
        trust_remote_code=namespace.trust_remote_code,
        **optional,
    )


def run_adapter(namespace: argparse.Namespace) -> int:
    """Convert a checkpoint through the public PEFT adapter builder."""

    from ..weights import build_lora_adapter

    return _run_operation(
        build_lora_adapter,
        base_model=namespace.base_model,
        adapter_path=namespace.adapter_path,
        output_path=namespace.output_path,
        trust_remote_code=namespace.trust_remote_code,
    )


def run_publish(namespace: argparse.Namespace) -> int:
    """Translate visibility to the selected Hub's public API convention."""

    from .. import weights

    card = _load_model_card(namespace.model_card) if namespace.model_card is not None else None
    if namespace.hub == "huggingface":
        publish = weights.publish_to_hf_hub
        visibility = {"private": namespace.private}
    else:
        publish = weights.publish_to_ms_hub
        visibility = {"visibility": "private" if namespace.private else "public"}
    return _run_operation(
        publish,
        model_path=namespace.model_path,
        repo_id=namespace.repo_id,
        token=namespace.token,
        model_card=card,
        **visibility,
    )


def _render_release(result: ReleaseResult) -> str:
    """Render the final receipt after the release API completes."""

    return (
        f"Checkpoint: {result.checkpoint_id}\n"
        f"Artifact: {result.local_path}\n"
        f"Hub: {result.hub}\n"
        f"Repository: {result.repo_id}\n"
        f"URL: {result.url}"
    )


def run_release(namespace: argparse.Namespace) -> int:
    """Submit one release request and leave stage transitions to the API."""

    from ..weights import release

    parsed = vars(namespace)
    merge_options = {
        key: parsed[key] for key in ("base_source", "dtype", "merge_strategy") if key in parsed
    }
    if namespace.artifact == "adapter" and merge_options:
        flags = ", ".join(f"--{key.replace('_', '-')}" for key in merge_options)
        raise ValueError(f"{flags} require --artifact merged.")

    def release_with_card(**options: Any) -> ReleaseResult:
        # Read metadata inside the same redaction boundary as the API call.
        card = _load_model_card(namespace.model_card) if namespace.model_card is not None else None
        return release(model_card=card, **options)

    # Status is reported by the API as each stage starts or is reused.
    # The CLI does not infer progress from the manifest or start stages itself.
    with _show_status("triotune.weights.release"):
        return _run_operation(
            release_with_card,
            render_result=_render_release,
            checkpoint_id=namespace.checkpoint_id,
            base_model=namespace.base_model,
            artifact=namespace.artifact,
            hub=namespace.hub,
            repo_id=namespace.repo_id,
            output_dir=namespace.output_dir,
            private=namespace.private,
            token=namespace.token,
            api_key=namespace.api_key,
            trust_remote_code=namespace.trust_remote_code,
            show_progress=True,
            **merge_options,
        )
