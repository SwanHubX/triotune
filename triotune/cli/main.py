"""Root parser, routing, and process exit policy for the TrioTune CLI.

The root command performs no data loading, trainer construction, PyTRIO
authentication, or event-loop creation. Subcommands own their orchestration
and return integer status codes to ``cli_main``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from . import agent, rl
from .sft import add_sft_parser


def _version() -> str:
    """Return installed distribution metadata without importing PyTRIO."""

    try:
        return version("triotune")
    except PackageNotFoundError:
        return "unknown"


def build_parser() -> argparse.ArgumentParser:
    """Create the root parser and register available training commands."""

    parser = argparse.ArgumentParser(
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
    rl.add_train_parser(subparsers, "rl", rl.run)
    rl.add_train_parser(subparsers, "agent", agent.run, options=agent.OPTIONS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse, route, and translate command outcomes into process exit codes."""

    parser = build_parser()
    try:
        namespace = parser.parse_args(argv)
    except SystemExit as error:
        return int(error.code or 0)
    handler: Any = getattr(namespace, "command_handler", None)
    if handler is None:
        parser.print_help()
        return 2
    try:
        return int(handler(namespace))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        if namespace.debug:
            raise
        print(f"triotune: error: {error}", file=sys.stderr)
        return 1


def cli_main() -> None:
    """Console-script adapter that terminates with ``main``'s status code."""

    raise SystemExit(main())


if __name__ == "__main__":
    cli_main()
