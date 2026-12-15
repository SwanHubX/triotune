"""Prepare pinned evaluation assets in a local cache."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

from ..artifacts import write_json_atomic

TABMWP_ASSET = {
    "revision": "5a1a52214521590b075f545b76a4f5ce666345e3",
    "file": "data/tabmwp/problems_test.json",
    "sha256": "c47607dad36477725087cb4e5317fe1e89a69dfed404eca430673bda36fda45c",
    "converter": "tabmwp_rows_v1",
    "rows": 7686,
}
_MAX_BYTES = 32 * 1024 * 1024


def _tabmwp_rows(raw):
    if hashlib.sha256(raw).hexdigest() != TABMWP_ASSET["sha256"]:
        raise ValueError("TabMWP test asset checksum mismatch.")
    data = json.loads(raw)
    if not isinstance(data, dict) or len(data) != TABMWP_ASSET["rows"]:
        raise ValueError("TabMWP test asset has an unexpected row count.")
    from .eval_benchmarks import tabmwp_row

    rows = []
    for key, row in data.items():
        if not isinstance(row, dict) or row.get("split") != "test":
            raise ValueError(f"TabMWP {key} is not a test row.")
        row = row | {"id": key}
        tabmwp_row(row, f"TabMWP {key}")
        rows.append(row)
    return {"test": rows}


def prepare_tabmwp(cache_dir=None):
    root = Path(cache_dir or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser().resolve()
    root = root / "triotune" / "eval"
    stem = f"{TABMWP_ASSET['converter']}-{TABMWP_ASSET['sha256']}"
    converted = root / f"{stem}.json"
    raw_cache = root / f"{stem}.source.json"
    if raw_cache.is_file():
        try:
            raw = raw_cache.read_bytes()
            if hashlib.sha256(raw).hexdigest() != TABMWP_ASSET["sha256"]:
                raise ValueError("Invalid cached source.")
        except (OSError, ValueError):
            raw = None
    else:
        raw = None
    if raw is not None and converted.is_file():
        try:
            if json.loads(converted.read_text(encoding="utf-8")) == _tabmwp_rows(raw):
                return converted
        except (OSError, ValueError):
            pass
    if raw is None:
        if any(os.environ.get(name, "").lower() in {"1", "true", "yes", "on"}
               for name in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")):
            raise FileNotFoundError(f"TabMWP test asset unavailable offline in {root}.")
        url = ("https://raw.githubusercontent.com/lupantech/PromptPG/"
               f"{TABMWP_ASSET['revision']}/{TABMWP_ASSET['file']}")
        with urlopen(url, timeout=30) as stream:
            raw = stream.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("TabMWP test asset exceeds its download limit.")
        rows = _tabmwp_rows(raw)
        from tempfile import NamedTemporaryFile

        root.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=root, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(raw)
                stream.close()
                temp.replace(raw_cache)
            finally:
                temp.unlink(missing_ok=True)
    else:
        rows = _tabmwp_rows(raw)
    write_json_atomic(converted, rows)
    return converted
