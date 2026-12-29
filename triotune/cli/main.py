"""Root parser, routing, and process exit policy for the TrioTune CLI.

The root command performs no data loading, trainer construction, PyTRIO
authentication, or event-loop creation. Subcommands own their orchestration
and return integer status codes to ``cli_main``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from . import agent, eval, infer, rl, weights
from .sft import add_sft_parser


def _version() -> str:
    """Return installed distribution metadata without importing PyTRIO."""

    try:
        return version("triotune")
    except PackageNotFoundError:
        return "unknown"


def build_parser(algorithm: str = "grpo") -> argparse.ArgumentParser:
    """Create the root parser and register the CLI commands."""

    parser = weights.WeightsArgumentParser(
        prog="triotune",
        description="PyTRIO-native training utilities.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show tracebacks for command failures.",
    )
    subparsers = parser.add_subparsers(dest="command")
    add_sft_parser(subparsers)
    actions = subparsers.add_parser("rl", help="Train RL policies.").add_subparsers(
        dest="action", required=True
    )
    rl.add_train_parser(actions, rl.run, algorithm=algorithm)
    agent.add_parser(subparsers, algorithm)
    eval.add_parser(subparsers)
    infer.add_parser(subparsers)
    weights.add_parser(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse, route, and translate command outcomes into process exit codes."""

    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        parser = build_parser(rl.selected_train_algorithm(argv))
        namespace = parser.parse_args(argv)
        handler: Any = getattr(namespace, "command_handler", None)
        if handler is None:
            parser.print_help()
            return 2
        return int(handler(namespace))
    except SystemExit as error:
        return int(error.code or 0)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        if "--debug" in argv:
            raise
        print(f"triotune: error: {error}", file=sys.stderr)
        for note in getattr(error, "__notes__", ()):
            print(note, file=sys.stderr)
        return 1


def cli_main() -> None:
    """Console-script adapter that terminates with ``main``'s status code."""

    raise SystemExit(main())


if __name__ == "__main__":
    cli_main()
