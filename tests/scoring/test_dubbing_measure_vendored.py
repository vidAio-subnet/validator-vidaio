"""The vendored measurement tool is the recorded copy, unchanged."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import vidaio.scoring_worker.dubbing_backend as backend

FOLDER = Path(backend.MEASURE_PACKAGE_DIR)


def test_every_vendored_file_is_the_recorded_one():
    record = json.loads((FOLDER / "vendored.json").read_text(encoding="utf-8"))
    on_disk = sorted(p.name for p in FOLDER.iterdir() if p.suffix in (".py", ".txt"))
    assert on_disk == sorted(record["sha256"])
    for name, want in record["sha256"].items():
        assert hashlib.sha256((FOLDER / name).read_bytes()).hexdigest() == want, name


def test_the_backend_names_the_vendored_version():
    record = json.loads((FOLDER / "vendored.json").read_text(encoding="utf-8"))
    assert backend.DUBBING_MEASURE_VERSION == f"dubbing-measure/{record['version']}"
    assert f'__version__ = "{record["version"]}"' in (FOLDER / "__init__.py").read_text(encoding="utf-8")
