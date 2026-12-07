"""One-shot VeriEQL worker; JSON enters on stdin and JSON leaves on stdout."""

from __future__ import annotations

import builtins
import json
import os
import sys
from pathlib import Path


def main() -> None:
    """Keep solver imports and mutable Z3 state outside the training process."""

    payload = json.loads(sys.stdin.read())
    # VeriEQL is distributed as a flat source tree rather than a conventional
    # Python package. An explicit source path keeps that checkout outside this
    # repository and makes the imported revision visible to the operator.
    override = os.environ.get("VERIEQL_PATH")
    if override and Path(override, "environment.py").is_file():
        sys.path.insert(0, override)
        # VeriEQL v1.0 ships a small patched Z3 Python layer whose Boolean
        # constructors accept an explicit context. Use the binary library from
        # the pinned z3-solver wheel, but load the API shim from the checkout.
        import z3 as installed_z3

        builtins.Z3_LIB_DIRS = [str(Path(installed_z3.__file__).parent / "lib")]
        import z3py_libs as patched_z3

        sys.modules["z3"] = patched_z3
        os.chdir(override)
    try:
        from environment import Environment  # type: ignore[import-not-found]

        with Environment(
            generate_code=False, timer=False, show_counterexample=False
        ) as environment:
            for table, columns in payload["schema"].items():
                environment.create_database(
                    attributes=columns,
                    bound_size=int(payload["bound_size"]),
                    name=table,
                )
            environment.save_checkpoints()
            result = environment.analyze(payload["predicted_sql"], payload["gold_sql"])
        # VeriEQL may return -1 for a column-count mismatch. Treat every
        # non-boolean result as a definite mismatch only for this known case.
        output = result if isinstance(result, bool) else False if result == -1 else None
        print(json.dumps({"result": output}))
    # A solver or parser limitation is deliberately an unknown result. The
    # parent process applies no penalty unless VeriEQL returns definite False.
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"result": None, "error": f"{type(error).__name__}: {error}"}))


if __name__ == "__main__":
    main()
