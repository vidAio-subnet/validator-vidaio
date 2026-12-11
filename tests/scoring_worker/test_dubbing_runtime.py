"""The dubbing measurement's own runtime commitment: what it binds, how a run is held to
it, when it refuses to be made, and that it is this track's alone."""

from __future__ import annotations

import copy
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import pytest

from tests.scoring_worker.dubbing_support import (
    MODEL_FILES,
    WavOnlyDecoder,
    dubbing_scoring,
    stand_in_backend,
    stand_in_lock,
    stand_in_models,
    stand_in_package,
)
from vidaio.scoring import ScoringConfig
from vidaio.scoring.dubbing_audio import voice_track_recipe, voice_track_recipe_digest
from vidaio.scoring_worker import ScoringWorkerConfig, effective_scorer_version
from vidaio.scoring_worker.config import DubbingWorkerConfig
from vidaio.scoring_worker.dubbing_backend import (
    MEASURE_ENV,
    MEASURE_LOCK_FILE,
    MEASURE_PACKAGE_DIR,
    DubbingInputError,
    DubbingMeasureSettings,
    SubprocessDubbingBackend,
)
from vidaio.scoring_worker.dubbing_pipeline import DubbingScoring
from vidaio.scoring_worker.dubbing_runtime import (
    DUBBING_RUNTIME_SCHEMA,
    REPORTED_MODEL_FIELDS,
    UNREPORTED_PACKAGES,
    compose_runtime,
    lock_content_digest,
    lock_pins,
    measure_attestation,
    model_file_hashes,
    probe_environment,
    runtime_digest,
    tool_block_problems,
    tool_files,
    tool_model_pins,
    tool_package_pins,
    tool_python_line,
    tool_version,
)
from vidaio.scoring_worker.runtime_identity import (
    _REQUIRED_PAYOUT_BACKENDS,
    payout_runtime_attestation,
    runtime_commitment_digest,
)
from vidaio.services.protocol import SCORER_REQUIRED_PAYOUT_BACKENDS

FIXTURE = Path(__file__).parents[1] / "scoring" / "fixtures" / "dubbing" / "tos_measures.json"


def attest(tmp_path: Path, **changes) -> dict:
    """The stand-in's measure attestation, with one thing changed."""
    made = {"package_dir": stand_in_package, "models_dir": stand_in_models, "lock_file": stand_in_lock}
    settings = {name: make(tmp_path) for name, make in made.items() if name not in changes}
    settings.update(python=sys.executable, compute="float32", threads=8, environment=MEASURE_ENV)
    settings.update(changes)
    return measure_attestation(**settings)


# --- the vendored tool, read without running it -----------------------------------------


def test_the_tools_pins_are_read_from_its_source():
    vendored = json.loads((MEASURE_PACKAGE_DIR / "vendored.json").read_text())
    assert tool_version(MEASURE_PACKAGE_DIR) == vendored["version"] == "0.1.0"
    assert tool_files(MEASURE_PACKAGE_DIR) == vendored["sha256"]  # no __pycache__, nothing else
    pins = tool_model_pins(MEASURE_PACKAGE_DIR)
    assert sorted(pins) == ["campplus", "utmos", "vad", "whisper"]
    assert pins["whisper"]["sha256"]["model.bin"].startswith("69f74147")
    assert pins["campplus"]["sha256"].startswith("a6ac6a63")
    assert pins["utmos"]["sha256"].startswith("38aa51ab")
    packages = tool_package_pins(MEASURE_PACKAGE_DIR)
    assert packages["ctranslate2"] == "4.8.1" and packages["torch"] == "2.11.0+cpu"
    assert packages["faster-whisper"] == "1.2.1" and len(packages) == 10
    assert tool_python_line(MEASURE_PACKAGE_DIR) == "3.12"


def test_what_the_tool_reports_is_what_the_check_expects():
    # a real run of the tool (its reference output): the fields it reports are exactly
    # the ones the check requires, so "every field is required" fits the real tool
    tool = json.loads(FIXTURE.read_text())["tool"]
    assert set(tool["models"]) == set(REPORTED_MODEL_FIELDS)
    for name, fields in REPORTED_MODEL_FIELDS.items():
        assert set(tool["models"][name]) == set(fields), name
    pinned = set(tool_package_pins(MEASURE_PACKAGE_DIR))
    assert set(tool["versions"]) == {"python"} | (pinned - UNREPORTED_PACKAGES)
    assert UNREPORTED_PACKAGES <= pinned


def test_pins_that_are_not_plain_values_are_not_run_to_find_out(tmp_path):
    package = stand_in_package(tmp_path)
    (package / "models.py").write_text("import os\nWHISPER = os.environ\n")
    with pytest.raises(ValueError):
        tool_model_pins(package)
    (package / "requirements.txt").write_text("# (Python 3.12)\nnumpy>=1\n")
    with pytest.raises(ValueError, match="not pinned"):
        tool_package_pins(package)
    (package / "requirements.txt").write_text("numpy==1.0\n")
    with pytest.raises(ValueError, match="which Python"):
        tool_python_line(package)


# --- what the commitment holds ----------------------------------------------------------


def test_the_commitment_binds_everything_a_number_depends_on(tmp_path):
    measure = attest(tmp_path)
    assert set(measure) == {
        "tool", "models", "model_files", "packages", "python", "lock",
        "compute", "threads", "environment",
    }  # fmt: skip
    # the tool as it is on disk, its pins, and the model files as they lie in the folder
    assert measure["tool"]["version"] == "0.0.1" and "__main__.py" in measure["tool"]["files"]
    assert sorted(measure["model_files"]) == [
        "campplus/campplus.onnx", "utmos-code/hubconf.py", "utmos/utmos.pt", "whisper/model.bin"
    ]  # fmt: skip
    assert measure["model_files"]["whisper/model.bin"] == measure["models"]["whisper"]["sha256"]["model.bin"]
    # the interpreter's version, and the packages through what the lock binds. Nothing
    # that depends on where the environment lies or on what installed it
    assert measure["python"] == {"version": platform.python_version(),
                                 "implementation": platform.python_implementation()}  # fmt: skip
    assert measure["lock"] == {"content_sha256": lock_content_digest(stand_in_lock(tmp_path / "again"))}
    assert sys.prefix not in json.dumps(measure) and str(tmp_path) not in json.dumps(measure)
    assert (measure["compute"], measure["threads"]["count"]) == ("float32", 8)
    assert "one run at a time" in measure["threads"]["policy"]
    assert measure["environment"] == {"CT2_USE_MKL": "0", "HF_HUB_OFFLINE": "1"}

    # with the voice track's recipe and the decoder's build it is the whole commitment
    whole = compose_runtime(measure, {"tool": "ffmpeg", "version": "ffmpeg 9", "build_sha256": "a" * 64})
    assert whole["schema"] == DUBBING_RUNTIME_SCHEMA
    assert whole["voice_track"] == {"recipe": voice_track_recipe(), "sha256": voice_track_recipe_digest()}
    assert whole["decoder"]["build_sha256"] == "a" * 64
    assert len(runtime_digest(whole)) == 64
    other = compose_runtime(measure, {"tool": "ffmpeg", "version": "ffmpeg 9", "build_sha256": "b" * 64})
    assert runtime_digest(other) != runtime_digest(whole)  # another ffmpeg build


@pytest.mark.parametrize(
    "change",
    [
        {"compute": "int8"},
        {"threads": 4},
        {"environment": {**MEASURE_ENV, "CT2_FORCE_CPU_ISA": "AVX2"}},
        {"environment": {"HF_HUB_OFFLINE": "1"}},
    ],
)
def test_every_setting_moves_the_commitment(tmp_path, change):
    base = attest(tmp_path / "a")
    assert runtime_digest(attest(tmp_path / "b", **change)) != runtime_digest(base)
    assert runtime_digest(attest(tmp_path / "c")) == runtime_digest(base)


def test_a_changed_file_moves_the_commitment(tmp_path):
    base = runtime_digest(attest(tmp_path / "base"))

    def changed(name: str, old: str, new: str) -> str:
        where = tmp_path / f"c-{name}-{len(new)}"
        package = stand_in_package(where)
        text = (package / name).read_text()
        assert old in text
        (package / name).write_text(text.replace(old, new))
        return runtime_digest(attest(where, package_dir=package))

    assert changed("__main__.py", "SPEECH = 0.01", "SPEECH = 0.02") != base  # a number moved
    assert changed("__init__.py", '"0.0.1"', '"0.0.2"') != base  # the version
    # the code a model is loaded with: nothing else hashes it
    where = tmp_path / "code"
    models = stand_in_models(where)
    code = models / "torch" / "stand-in_utmos_4444444444444444444444444444444444444444"
    (code / "hubconf.py").write_text("# other code\n")
    assert runtime_digest(attest(where, models_dir=models)) != base
    (code / "extra.py").write_text("# a file more\n")
    assert "utmos-code/extra.py" in attest(where, models_dir=models)["model_files"]
    # another lock for the same environment (a hash line changed)
    where = tmp_path / "lock"
    lock = stand_in_lock(where)
    lock.write_text(lock.read_text().replace("--hash=sha256:", "--hash=sha256:0", 1))
    assert runtime_digest(attest(where, lock_file=lock)) != base


def test_the_commitment_does_not_depend_on_where_things_lie(tmp_path):
    # the same tool, models, lock and settings in another folder: the same commitment.
    # (An installed-files record names the interpreter's path in every script it lists,
    # so binding those made two copies of one environment two runtimes.)
    here, there = attest(tmp_path / "here"), attest(tmp_path / "somewhere" / "else")
    assert runtime_digest(here) == runtime_digest(there)
    # the lock is bound by what it binds: comments (the command line and output path uv
    # writes at the top), blank lines and the order of a package's hashes are not it
    lock = stand_in_lock(tmp_path / "lock")
    text = lock.read_text()
    digest = lock_content_digest(lock)
    moved = tmp_path / "moved.lock"
    moved.write_text("# made with: uv pip compile ... -o /another/path.lock\n\n" + text.replace(
        "\n    --hash", "  \n    # via something\n    --hash", 1))  # fmt: skip
    assert lock_content_digest(moved) == digest
    assert runtime_digest(attest(tmp_path / "m", lock_file=moved)) == runtime_digest(here)
    # another version or another hash of one package is another lock
    name = next(iter(lock_pins(lock)))
    for change in (text.replace("--hash=sha256:", "--hash=sha256:f", 1),
                   text.replace(f"{name}==", f"{name}==9", 1)):  # fmt: skip
        other = tmp_path / "other.lock"
        other.write_text(change)
        assert lock_content_digest(other) != digest


#: the content digest of the lock uv made with ``--index-strategy unsafe-best-match`` for
#: Python 3.12 on x86_64 Linux
SHIPPED_LOCK_CONTENT = "899fd084cac9924b34776322dcebf904db2d3830db9746d371baaac301a23460"


def test_the_shipped_lock_is_the_tools_own_pins_with_hashes():
    # the lock the image installs the tool's environment from: every package of the
    # tool's requirements at its pinned version, every requirement with a hash
    locked = lock_pins(MEASURE_LOCK_FILE)
    pins = tool_package_pins(MEASURE_PACKAGE_DIR)
    assert {name: locked.get(name) for name in pins} == pins
    assert len(locked) > len(pins) and len(lock_content_digest(MEASURE_LOCK_FILE)) == 64
    heading = MEASURE_LOCK_FILE.read_text().split("\n\n")[0].splitlines()[:16]
    assert any("--index-strategy unsafe-best-match" in line for line in heading)
    assert any("--extra-index-url https://download.pytorch.org/whl/cpu" in line for line in heading)
    # none of the old copies the PyTorch index carries of packages the worker itself
    # rules out
    assert tuple(int(part) for part in locked["certifi"].split(".")[:1]) >= (2025,)
    # what it binds is what uv wrote for x86_64 Linux with the command in its heading
    # (only the heading was reworded since)
    assert lock_content_digest(MEASURE_LOCK_FILE) == SHIPPED_LOCK_CONTENT


# --- a commitment is only made to a runtime that is what it should be ---------------------


def _refused(tmp_path: Path, message: str, **changes) -> None:
    with pytest.raises(ValueError, match=message):
        attest(tmp_path, **changes)


def test_model_files_have_to_be_the_pinned_ones_and_all_there(tmp_path):
    pins = tool_model_pins(stand_in_package(tmp_path / "p"))
    models = stand_in_models(tmp_path / "ok")
    assert len(model_file_hashes(models, pins)) == len(MODEL_FILES)
    for name in MODEL_FILES:
        broken = stand_in_models(tmp_path / f"m{abs(hash(name))}")
        if name.endswith("hubconf.py"):
            (broken / name).unlink()
            with pytest.raises(ValueError, match="UTMOS code folder is missing"):
                model_file_hashes(broken, pins)
            continue
        (broken / name).write_bytes(b"other weights")
        with pytest.raises(ValueError, match="is not the pinned file"):
            model_file_hashes(broken, pins)
        (broken / name).unlink()
        with pytest.raises(ValueError, match="is missing from the models folder"):
            model_file_hashes(broken, pins)
    _refused(tmp_path / "none", "is missing from the models folder", models_dir=tmp_path / "nowhere")


def test_the_environment_has_to_be_the_pinned_and_locked_one(tmp_path):
    numpy = metadata.version("numpy")
    # no lock at all
    _refused(tmp_path / "a", "there is no lock file", lock_file=tmp_path / "missing.lock")
    # a lock that binds no file
    bare = tmp_path / "bare.lock"
    bare.write_text(f"numpy=={numpy}\n")
    _refused(tmp_path / "b", "the lock has no hash for numpy", lock_file=bare)
    # a package the tool pins at another version than is installed
    package = stand_in_package(tmp_path / "c")
    text = (package / "requirements.txt").read_text()
    (package / "requirements.txt").write_text(text.replace(f"numpy=={numpy}", "numpy==0.0.1"))
    _refused(tmp_path / "c2", "numpy is .* the tool pins '0.0.1'", package_dir=package)
    # a package that is installed at another version than the lock has, although the
    # tool neither pins nor reports it (scipy, tokenizers and the like in the real tool)
    lock = stand_in_lock(tmp_path / "d")
    other = next(name for name in sorted(lock_pins(lock)) if name not in ("numpy", "pydantic", "pip"))
    version = lock_pins(lock)[other]
    lock.write_text(lock.read_text().replace(f"{other}=={version} ", f"{other}==0.0.0 "))
    _refused(tmp_path / "d2", f"{other} is '{version}', the lock has '0.0.0'", lock_file=lock)
    # a package that is installed and not in the lock at all
    lines = stand_in_lock(tmp_path / "e").read_text().splitlines()
    at = lines.index(f"{other}=={version} \\")
    short = tmp_path / "short.lock"
    short.write_text("\n".join(lines[:at] + lines[at + 2 :]) + "\n")
    _refused(tmp_path / "e2", f"{other} {version} is installed and not in the lock", lock_file=short)
    # an installer the lock names is held to the lock's version like any other package
    # (one the lock does not name is allowed beside it, and committed nowhere)
    installers = sorted(set(lock_pins(stand_in_lock(tmp_path / "i"))) & {"pip", "setuptools", "wheel"})
    if installers:
        name = installers[0]
        lock = stand_in_lock(tmp_path / "i2")
        installed = lock_pins(lock)[name]
        lock.write_text(lock.read_text().replace(f"{name}=={installed} ", f"{name}==0.0.1 "))
        _refused(tmp_path / "i3", f"{name} is '{installed}', the lock has '0.0.1'", lock_file=lock)
    # an interpreter of another Python line than the pins were made for
    package = stand_in_package(tmp_path / "f")
    text = (package / "requirements.txt").read_text()
    (package / "requirements.txt").write_text(text.replace("(Python ", "(Python 9."))
    _refused(tmp_path / "f2", "the pins are for 9.", package_dir=package)
    # an interpreter that is not there
    _refused(tmp_path / "g", "did not answer", python=str(tmp_path / "no-python"))


def test_the_measurement_interpreter_is_asked_what_it_holds():
    found = probe_environment(sys.executable)
    assert found["version"] == platform.python_version()
    assert sorted(found) == ["distributions", "implementation", "version"]
    # versions only: nothing of where a package lies or what installed it
    assert found["distributions"]["numpy"] == {"version": metadata.version("numpy")}
    with pytest.raises(ValueError, match="did not answer"):
        probe_environment("/nowhere/python")


def test_a_lock_is_read_as_pins_with_hashes(tmp_path):
    lock = tmp_path / "x.lock"
    lock.write_text(
        "# made by a locking tool\n"
        "--extra-index-url https://example.invalid/simple\n"
        "Faster_Whisper==1.2.1 \\\n    --hash=sha256:aa \\\n    --hash=sha256:bb\n"
        "torch==2.11.0+cpu ; platform_machine == 'x86_64' \\\n    --hash=sha256:cc\n"
        "numpy==2.3.5 --hash=sha256:dd\n"
    )
    assert lock_pins(lock) == {"faster-whisper": "1.2.1", "torch": "2.11.0+cpu", "numpy": "2.3.5"}
    lock.write_text("numpy\n")
    with pytest.raises(ValueError, match="not pinned"):
        lock_pins(lock)
    lock.write_text("# nothing\n")
    with pytest.raises(ValueError, match="pins no package"):
        lock_pins(lock)


# --- a run is held to it ------------------------------------------------------------------


def _real_measure() -> tuple[dict, dict]:
    """The real tool's own report, and a commitment that it fits (the tool's real pins,
    the versions that run reported, int8 as that run was)."""
    tool = json.loads(FIXTURE.read_text())["tool"]
    measure = {
        "tool": {"version": "0.1.0"},
        "compute": "int8",
        "threads": {"count": 8},
        "models": tool_model_pins(MEASURE_PACKAGE_DIR),
        "packages": tool_package_pins(MEASURE_PACKAGE_DIR),
        "python": {"version": tool["versions"]["python"]},
    }
    return tool, measure


def test_the_tools_own_report_fits_its_commitment():
    tool, measure = _real_measure()
    assert tool_block_problems(tool, measure) == []
    assert tool_block_problems(tool, {**measure, "compute": "float32"}) == [
        "precision is 'int8', committed 'float32'"
    ]
    assert tool_block_problems(tool, {**measure, "threads": {"count": 4}}) == [
        "threads is 8, committed 4"
    ]
    assert tool_block_problems(None, measure) == ["the measurement output has no tool block"]


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.update(version="0.2.0"), "tool version is '0.2.0'"),
        (lambda t: t.pop("compute"), "precision is None"),
        (lambda t: t.pop("threads"), "threads is None"),
        # every field of the report is required: one that is missing is a difference
        (lambda t: t["versions"].pop("torch"), "does not report the version of torch"),
        (lambda t: t["models"].pop("utmos"), "does not report the model utmos"),
        (lambda t: t["models"]["campplus"].pop("sha256"), "model campplus is reported with the fields"),
        (lambda t: t.pop("models"), "reports no models"),
        (lambda t: t.pop("versions"), "reports no package versions"),
        # and every value has to be the committed one
        (lambda t: t["models"]["campplus"].update(sha256="0" * 64), "model campplus differs from its pin in sha256"),
        (lambda t: t["models"]["whisper"].update(revision="f" * 40), "model whisper differs from its pin in revision"),
        (lambda t: t["versions"].update(ctranslate2="4.8.2"), "ctranslate2 is '4.8.2', committed '4.8.1'"),
        (lambda t: t["versions"].update(python="3.12.9"), "Python is '3.12.9', committed '3.12.3'"),
        (lambda t: t["versions"].update(numpy=None), "numpy is None"),
        # nothing the commitment does not know
        (lambda t: t["models"].update(another={"repo": "x"}), "a model 'another' the commitment does not know"),
        (lambda t: t["versions"].update(scipy="1.0"), "reports scipy, which the commitment does not pin"),
    ],
)
def test_a_report_that_differs_or_lacks_a_field_is_refused(edit, message):
    tool, measure = _real_measure()
    changed = copy.deepcopy(tool)
    edit(changed)
    problems = tool_block_problems(changed, measure)
    assert any(message in problem for problem in problems), problems


def test_the_backend_states_what_it_measures_under(tmp_path):
    backend = stand_in_backend(tmp_path)
    measure = backend.runtime_attestation()
    assert measure["tool"]["version"] == "0.0.1" and measure["threads"]["count"] == 8
    assert backend.runtime_attestation() is measure  # made once: the model files are hashed
    scoring = DubbingScoring(measure=backend, decoder=WavOnlyDecoder())
    assert scoring.runtime_attestation()["measure"] == measure
    assert scoring.runtime_commitment() == runtime_digest(scoring.runtime_attestation())
    assert scoring.runtime_commitment() != dubbing_scoring(tmp_path / "t4", threads=4).runtime_commitment()
    # a tool that cannot be identified states nothing, and so measures nothing
    nowhere = SubprocessDubbingBackend(
        DubbingMeasureSettings(python=sys.executable, models=str(tmp_path / "nowhere")),
        package_dir=backend._package_dir,
        lock_file=backend._lock_file,
    )
    with pytest.raises(DubbingInputError, match="cannot be identified.*missing from the models folder"):
        nowhere.runtime_attestation()


# --- this track only --------------------------------------------------------------------


def test_no_other_tracks_identity_knows_about_the_dubbing_runtime(tmp_path):
    scoring = ScoringConfig()
    plain = ScoringWorkerConfig(backend="fake", work_dir=tmp_path / "work")
    with_dubbing = plain.model_copy(
        update={"dubbing": DubbingWorkerConfig(python="/opt/measure/bin/python", models="/models", threads=4)}
    )
    # the scorer version every packet and every anchored manifest carries is the same
    # with the dubbing tool configured, configured otherwise, or absent
    assert effective_scorer_version(with_dubbing, scoring) == effective_scorer_version(plain, scoring)
    a, b = payout_runtime_attestation(plain, scoring), payout_runtime_attestation(with_dubbing, scoring)
    assert runtime_commitment_digest(a) == runtime_commitment_digest(b)
    assert "dubbing" not in json.dumps(a)
    # and the set of backends every packet has to carry did not grow
    assert not any("dub" in name for name in _REQUIRED_PAYOUT_BACKENDS | SCORER_REQUIRED_PAYOUT_BACKENDS)
