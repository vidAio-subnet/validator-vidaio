"""The release image's dubbing measurement environment, as far as it can be held without
building the image: what the Dockerfile's `dubbing-measure` stage is made from, where the
worker's settings for it are stated, and the probe the image build and the release gate
run (`scripts/verify_release_dependencies.py`).

The image itself is proved by building it: the build ends in an error unless the
measurement interpreter loads its packages in the release stage's base and the worker can
state its runtime commitment there.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pytest

from scripts import verify_release_dependencies as release_dependencies
from tests.scoring_worker.dubbing_support import dubbing_scoring
from vidaio.scoring_worker.config import DubbingWorkerConfig
from vidaio.scoring_worker.dubbing_backend import MEASURE_LOCK_FILE, MEASURE_PACKAGE_DIR
from vidaio.scoring_worker.dubbing_runtime import tool_python_line

ROOT = Path(__file__).resolve().parents[2]

PYTHON = "/opt/vidaio/dubbing/venv/bin/python"
MODELS = "/opt/vidaio/dubbing/models"


@lru_cache(maxsize=1)
def _dockerfile() -> str:
    """The Dockerfile's text. The test image holds the tests and no Dockerfile: there
    the tests that read it are skipped, and the two of the probe still run."""
    path = ROOT / "Dockerfile"
    if not path.is_file():
        pytest.skip("this tree holds no Dockerfile (the test image ships none): run from a checkout")
    return path.read_text(encoding="utf-8")


def _stage(name: str) -> str:
    """The text of one build stage: from its FROM line to the next."""
    dockerfile = _dockerfile()
    match = re.search(rf"^FROM \S+ AS {re.escape(name)}$", dockerfile, flags=re.M)
    assert match is not None, f"the Dockerfile has no stage {name}"
    rest = dockerfile[match.start():]
    following = re.search(r"^FROM ", rest[1:], flags=re.M)
    return rest if following is None else rest[: following.start() + 1]


def _instructions(stage: str, keyword: str) -> list[str]:
    joined = stage.replace("\\\n", " ")
    return [" ".join(line.split()) for line in joined.splitlines() if line.startswith(keyword + " ")]


def test_the_measurement_interpreter_is_a_digest_pinned_image_of_the_tools_python_line() -> None:
    stage = _stage("dubbing-measure")
    base = stage.splitlines()[0]
    match = re.fullmatch(
        r"FROM python:(\d+\.\d+)\.\d+-slim-bookworm@sha256:[0-9a-f]{64} AS dubbing-measure", base
    )
    assert match is not None, base
    # the line the tool's own requirements say their pins are for
    assert match.group(1) == tool_python_line(MEASURE_PACKAGE_DIR)
    # the same Debian release as the stage the environment is copied into
    assert re.search(r"^FROM python:3\.13-slim-bookworm@sha256:[0-9a-f]{64} AS runtime$", _dockerfile(), flags=re.M)
    # never an interpreter fetched by the installer
    assert "UV_PYTHON_DOWNLOADS=never" in stage
    assert "uv python install" not in _dockerfile()


def test_the_environment_is_installed_from_the_committed_lock_with_hashes_required() -> None:
    stage = " ".join(_stage("dubbing-measure").replace("\\\n", " ").split())
    lock = MEASURE_LOCK_FILE.relative_to(ROOT).as_posix()
    assert f"COPY {lock} /opt/vidaio/dubbing/build/dubbing_measure.lock" in stage
    # the command of the lock's own head, with the environment named
    assert (
        f"uv pip install --python {PYTHON} --require-hashes "
        "--index-strategy unsafe-best-match "
        "--extra-index-url https://download.pytorch.org/whl/cpu "
        "-r /opt/vidaio/dubbing/build/dubbing_measure.lock"
    ) in stage
    head = MEASURE_LOCK_FILE.read_text(encoding="utf-8").split("anyio==", 1)[0]
    for option in ("--require-hashes", "--index-strategy unsafe-best-match",
                   "--extra-index-url https://download.pytorch.org/whl/cpu"):
        assert option in head


def test_the_models_are_fetched_by_the_tools_own_fetch_and_the_stage_reads_nothing_else() -> None:
    stage = _stage("dubbing-measure")
    joined = " ".join(stage.replace("\\\n", " ").split())
    tool = MEASURE_PACKAGE_DIR.relative_to(ROOT).as_posix()
    assert f"COPY {tool} /opt/vidaio/dubbing/build/dubbing_measure" in joined
    assert "runpy.run_module('dubbing_measure.fetch', run_name='__main__', alter_sys=True)" in joined
    assert f"/opt/vidaio/dubbing/build/dubbing_measure {MODELS}" in joined
    # started as the worker starts the tool: isolated, no byte code written
    assert f"{PYTHON} -I -B -c" in joined
    # what the stage takes from the build context: the lock and the tool's folder. A
    # change anywhere else leaves the stage, and its 5 GB layer, in the build cache.
    from_context = [line for line in _instructions(stage, "COPY") if "--from=" not in line]
    assert [line.split()[1] for line in from_context] == [
        MEASURE_LOCK_FILE.relative_to(ROOT).as_posix(),
        tool,
    ]
    # the copies it was built from do not ship a second time
    assert "rm -rf /opt/vidaio/dubbing/build" in joined


def test_the_release_takes_the_environment_as_one_layer_before_the_workers_own() -> None:
    runtime = _stage("runtime")
    copy = "COPY --from=dubbing-measure /opt/vidaio/dubbing /opt/vidaio/dubbing"
    assert copy in runtime
    assert runtime.index(copy) < runtime.index("COPY pyproject.toml uv.lock ./")
    # every native part of the environment is loaded in the stage it will run in
    load = next(line for line in _instructions(runtime, "RUN") if line.startswith(f"RUN {PYTHON} -I -B -c"))
    for module in ("ssl", "sqlite3", "torch", "torchaudio", "faster_whisper", "ctranslate2",
                   "onnxruntime", "numpy", "soundfile", "soxr", "pyloudnorm"):
        assert re.search(rf"\b{module}\b", load), module


def test_only_the_release_states_the_workers_dubbing_settings() -> None:
    settings = (
        f"ENV VIDAIO__SCORING_WORKER__DUBBING__PYTHON={PYTHON} "
        f"VIDAIO__SCORING_WORKER__DUBBING__MODELS={MODELS} "
        "VIDAIO__SCORING_WORKER__DUBBING__THREADS=8"
    )
    release = " ".join(_stage("release").replace("\\\n", " ").split())
    assert settings in release
    before_release = _dockerfile().split("FROM runtime AS release", 1)[0]
    assert "VIDAIO__SCORING_WORKER__DUBBING" not in before_release
    # they are a whole, valid section, and the thread count is the calibrated one
    section = DubbingWorkerConfig(python=PYTHON, models=MODELS, threads=8)
    assert section.threads == DubbingWorkerConfig(python=PYTHON, models=MODELS).threads
    # the build states the commitment under exactly those settings, before the image
    # drops to its unprivileged user
    check = "RUN python scripts/verify_release_dependencies.py --dubbing-runtime-only"
    assert release.index(settings) < release.index(check) < release.index("USER 10001:10001")
    # nothing in the image switches the track on
    assert "VIDAIO__COMPETITION__" not in _dockerfile()


def test_the_release_gate_requires_the_dubbing_runtime_in_the_shipped_image() -> None:
    ci_script = (ROOT / "scripts" / "ci.sh").read_text(encoding="utf-8")
    assert (
        "python scripts/verify_release_dependencies.py --preload-media \\\n"
        "      --require-runtime-manifest --require-canonical-runtime \\\n"
        "      --require-dubbing-runtime"
    ) in ci_script


def test_the_probe_refuses_a_worker_that_names_no_measurement_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("PYTHON", "MODELS", "THREADS"):
        monkeypatch.delenv(f"VIDAIO__SCORING_WORKER__DUBBING__{name}", raising=False)
    with pytest.raises(RuntimeError, match="names no dubbing measurement environment"):
        release_dependencies._verify_dubbing_runtime()


def test_the_probe_states_the_commitment_of_the_configured_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scoring = dubbing_scoring(tmp_path)
    monkeypatch.setattr("vidaio.scoring_worker.service.dubbing_scoring", lambda config: scoring)
    found = release_dependencies._verify_dubbing_runtime()
    assert found["measure_runtime"] == scoring.runtime_commitment()
    measure = scoring.runtime_attestation()["measure"]
    assert found["python"] == measure["python"]["version"]
    assert found["threads"] == measure["threads"]["count"]
    assert found["compute"] == "float32"
    assert found["lock_content_sha256"] == measure["lock"]["content_sha256"]
    assert found["model_files"] == len(measure["model_files"])


def test_the_probe_fails_when_the_environment_is_not_the_pinned_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the image's settings on a machine that has no such environment: the interpreter
    # does not answer, so no commitment is made and the probe says why
    monkeypatch.setenv("VIDAIO__SCORING_WORKER__DUBBING__PYTHON", str(tmp_path / "no-python"))
    monkeypatch.setenv("VIDAIO__SCORING_WORKER__DUBBING__MODELS", str(tmp_path / "no-models"))
    with pytest.raises(RuntimeError, match="cannot be identified"):
        release_dependencies._verify_dubbing_runtime()
