"""Run Python benchmark candidates in a networkless Bubblewrap namespace."""

import ast
import asyncio
import json
import math
import re
import shutil
import sys
from pathlib import Path

_FENCE = re.compile(r"\x60{3}(?:python|py)?[^\S\n]*\n(.*?)\n\x60{3}", re.DOTALL | re.IGNORECASE)
_RUNNER = """
import json, os, resource, sys
for name, limit in (("CPU", 2), ("AS", 256 << 20), ("FSIZE", 0), ("CORE", 0), ("NOFILE", 32), ("NPROC", 0)):
    key = getattr(resource, "RLIMIT_" + name)
    hard = resource.getrlimit(key)[1]
    limit = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
    resource.setrlimit(key, (limit, limit))
source = json.load(sys.stdin)
exit_process = os._exit
try:
    exec(compile(source, "benchmark", "exec"), {"__name__": "__main__"})
except BaseException:
    exit_process(43)
exit_process(42)
"""


def pass_at_k(counts, k):
    return sum(1 - math.comb(n - c, k) / math.comb(n, k) for n, c in counts) / len(counts)


class CodeEvaluator:
    version = "python_bwrap_pass_at_k_v1"

    def __init__(self, rows, *, reference_key="reference"):
        self.reference_key = reference_key
        self.counts = []
        self.command = None
        for item in rows:
            if not isinstance(item.row.get(reference_key), str) or not item.row[reference_key].strip():
                raise ValueError(f"{item.location} requires a Python test harness.")

    async def preflight(self):
        bwrap = shutil.which("bwrap")
        if not sys.platform.startswith("linux") or not bwrap or not Path("/usr/bin/python3").is_file():
            raise RuntimeError("Code evaluation requires Linux, Bubblewrap, and /usr/bin/python3.")
        self.command = (
            bwrap, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--clearenv", "--ro-bind", "/usr/bin", "/usr/bin", "--ro-bind", "/usr/lib", "/usr/lib",
            "--ro-bind-try", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/usr/lib64", "/usr/lib64", "--dir", "/tmp", "--chdir", "/tmp",
            "--remount-ro", "/", "--", "/usr/bin/python3", "-I", "-B", "-S", "-c", _RUNNER,
        )
        if await self._execute("assert 2 + 2 == 4") != "passed":
            raise RuntimeError("Code evaluation sandbox failed its startup check.")

    async def _execute(self, source):
        if self.command is None:
            raise RuntimeError("Code evaluation sandbox must start before scoring.")
        start = asyncio.create_task(asyncio.create_subprocess_exec(
            *self.command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL, env={},
        ))
        try:
            process = await asyncio.shield(start)
        except asyncio.CancelledError:
            await self._terminate(await start)
            raise
        try:
            await asyncio.wait_for(process.communicate(json.dumps(source).encode()), timeout=5)
        except asyncio.TimeoutError:
            await self._terminate(process)
            return "timeout"
        except asyncio.CancelledError:
            await self._terminate(process)
            raise
        if process.returncode == 42:
            return "passed"
        if process.returncode in (0, 43):
            return "failed"
        if process.returncode < 0 or process.returncode >= 128:
            return "resource_limit"
        raise RuntimeError(f"Code evaluation sandbox exited with status {process.returncode}.")

    @staticmethod
    async def _terminate(process):
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()

    async def score(self, item, generations):
        scores = []
        for generation in generations:
            text = generation.text
            blocks = _FENCE.findall(text)
            code = blocks[0] if len(blocks) == 1 else text
            prefix = item.row.get("code_prefix", "")
            if prefix and _defines_entry_point(code, item.row["entry_point"]):
                prefix = ""
            source = "\n".join((item.row.get("code_setup", ""), prefix + code, item.row[self.reference_key]))
            status = await self._execute(source) if code.strip() and len(code) <= 65536 else "invalid_completion"
            scores.append(dict(passed=status == "passed", execution_status=status))
        self.counts.append((len(scores), sum(score["passed"] for score in scores)))
        return scores

    def metrics(self):
        result = dict(evaluator=self.version, protocol="python_unit_test_pass_at_k", samples=len(self.counts),
                      generations=sum(n for n, _ in self.counts), passed=sum(c for _, c in self.counts))
        for k in (1, 10, 100):
            if self.counts and all(n >= k for n, _ in self.counts):
                result[f"pass@{k}"] = pass_at_k(self.counts, k)
        return result


def _defines_entry_point(code, name):
    if len(code) > 65536:
        return False
    try:
        body = ast.parse(code).body
    except (SyntaxError, RecursionError, ValueError):
        return False
    return any(isinstance(node, ast.FunctionDef) and node.name == name for node in body)
