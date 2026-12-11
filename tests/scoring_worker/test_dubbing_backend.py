"""The dubbing backend's subprocess plumbing, with a stand-in for the measurement tool."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

from tests.scoring_worker.dubbing_support import stand_in_backend
from vidaio.scoring_worker import dubbing_backend
from vidaio.scoring_worker.dubbing_backend import (
    MEASURE_ENV,
    MEASURE_LOCK_FILE,
    DubbingCancelled,
    DubbingInputError,
    DubbingMeasurementError,
    DubbingMeasureSettings,
    DubbingRunFailed,
    SubprocessDubbingBackend,
)

# The stand-in (tests/scoring_worker/stand_in_measure) answers like the tool's command
# line: it writes what it was asked and the environment it ran in, or fails the way the
# script file tells it to ("bad", "slow", "garbage"; "ok" for a plain answer).


@pytest.fixture()
def stand_in(tmp_path: Path) -> SubprocessDubbingBackend:
    return stand_in_backend(tmp_path)


def _script(tmp_path: Path, text: str = "ok") -> str:
    p = tmp_path / "script.json"
    p.write_text(text)
    return str(p)


def _track(tmp_path: Path, data: bytes = b"RIFF....") -> str:
    p = tmp_path / "voice.wav"
    p.write_bytes(data)
    return str(p)


def test_one_entry_is_measured_without_the_original(stand_in, tmp_path):
    out = stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    assert set(out["entries"]) == {"entry"} and "original" not in out
    argv = out["argv"]
    assert argv[argv.index("--compute") + 1] == "float32"
    assert argv[argv.index("--threads") + 1] == "8"
    assert argv[argv.index("--models") + 1].endswith("models")
    assert "--no-original" in argv
    assert out["helper"] == 7


def test_the_subprocess_runs_isolated_on_the_pinned_path(stand_in, tmp_path, monkeypatch):
    monkeypatch.setenv("CT2_FORCE_CPU_ISA", "GENERIC")  # an operator's shell must not leak in
    monkeypatch.setenv("CT2_USE_MKL", "1")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    out = stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    for key, value in MEASURE_ENV.items():
        assert out["env"][key] == value
    assert "PYTHONPATH" not in out["env"] and "CT2_FORCE_CPU_ISA" not in out["env"]
    assert set(out["env"]) - {"PATH", "HOME", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"} == set(MEASURE_ENV)
    assert out["vidaio_imported"] is False
    assert Path(out["cwd"]).resolve() != Path.cwd().resolve()
    assert out["path0"] not in ("", out["cwd"])


def test_the_original_is_measured_on_request(stand_in, tmp_path):
    out = stand_in.measure_original(script=_script(tmp_path))
    assert "original" in out and out["entries"] == {}


def test_the_stand_in_names_the_clip_as_the_tool_does(stand_in, tmp_path):
    # the tool's own rule (clip.py): the script's "id" when it has one, else the script
    # file's name without its extension. Nothing in the stand-in is fixed to "script".
    import json

    from tests.scoring.dubbing_items import write_sources

    sources = write_sources(tmp_path)
    folder = Path(sources["mix"]).parent
    script = dict(sources["script"])
    (folder / "another-name.json").write_text(json.dumps(script))
    (folder / "with-id.json").write_text(json.dumps({**script, "id": "clip-7"}))
    named = stand_in.measure_original(script=str(folder / "another-name.json"))
    assert named["clip"]["id"] == "another-name"
    assert stand_in.measure_original(script=str(folder / "with-id.json"))["clip"]["id"] == "clip-7"


def test_a_missing_or_empty_track_is_the_candidates_failure(stand_in, tmp_path):
    with pytest.raises(DubbingMeasurementError):
        stand_in.measure(script=_script(tmp_path), voice_track=str(tmp_path / "nope.wav"))
    with pytest.raises(DubbingMeasurementError):
        stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path, b""))


def test_a_run_that_ends_badly_says_how(stand_in, tmp_path):
    # a run that started and ended badly: whose failure it is, is found out by the
    # worker's pipeline (it repeats the run and measures the item's own original)
    with pytest.raises(DubbingRunFailed, match="status 1.*cannot be used") as crashed:
        stand_in.measure(script=_script(tmp_path, "bad"), voice_track=_track(tmp_path))
    assert crashed.value.kind == "crashed"
    with pytest.raises(DubbingRunFailed, match="no usable output") as garbage:
        stand_in.measure(script=_script(tmp_path, "garbage"), voice_track=_track(tmp_path))
    assert garbage.value.kind == "no_output"
    # it is still a failure on the validator's side for anybody who does not look closer
    assert issubclass(DubbingRunFailed, DubbingInputError)


def test_what_cannot_even_start_is_the_validators_failure(stand_in, tmp_path):
    with pytest.raises(DubbingInputError, match="script file is missing") as missing:
        stand_in.measure(script=str(tmp_path / "none.json"), voice_track=_track(tmp_path))
    assert not isinstance(missing.value, DubbingRunFailed)
    # an interpreter that is not there: the tool cannot be identified, nothing is run
    nowhere = SubprocessDubbingBackend(
        DubbingMeasureSettings(python=str(tmp_path / "no-python"), models=stand_in._settings.models),
        package_dir=stand_in._package_dir,
        lock_file=stand_in._lock_file,
    )
    with pytest.raises(DubbingInputError, match="cannot be identified.*did not answer"):
        nowhere.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    # without a lock file the backend states no commitment, and without a commitment it
    # measures nothing. The shipped tool's lock lies beside the backend; until it has
    # been generated there, that is the state of the shipped tool
    assert MEASURE_LOCK_FILE.parent == Path(dubbing_backend.__file__).parent
    assert MEASURE_LOCK_FILE.name == "dubbing_measure.lock"
    unlocked = SubprocessDubbingBackend(
        DubbingMeasureSettings(python=sys.executable, models=stand_in._settings.models),
        package_dir=stand_in._package_dir,
        lock_file=tmp_path / "no.lock",
    )
    with pytest.raises(DubbingInputError, match="there is no lock file"):
        unlocked.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    if not MEASURE_LOCK_FILE.exists():
        shipped = SubprocessDubbingBackend(
            DubbingMeasureSettings(python=sys.executable, models=stand_in._settings.models)
        )
        with pytest.raises(DubbingInputError, match="there is no lock file"):
            shipped.runtime_attestation()


def test_a_run_killed_from_outside_is_the_machines(stand_in, tmp_path):
    # SIGKILL is what the kernel's out-of-memory killer sends: the machine's failure,
    # never "the tool fell over on this track"
    with pytest.raises(DubbingInputError, match="killed") as killed:
        stand_in.measure(script=_script(tmp_path, "killed"), voice_track=_track(tmp_path))
    assert not isinstance(killed.value, DubbingRunFailed)


def test_a_run_over_its_time_is_stopped(tmp_path):
    slow = stand_in_backend(tmp_path, timeout_seconds=0.3)
    with pytest.raises(DubbingRunFailed, match="did not finish") as late:
        slow.measure(script=_script(tmp_path, "slow"), voice_track=_track(tmp_path))
    assert late.value.kind == "timed_out"
    # a caller may give a run less than the clip's own allowance, never more
    patient = stand_in_backend(tmp_path / "patient")
    started = time.monotonic()
    with pytest.raises(DubbingRunFailed, match="did not finish in 0 s"):
        patient.measure(script=_script(tmp_path, "slow"), voice_track=_track(tmp_path), time_limit=0.3)
    assert time.monotonic() - started < 10
    assert patient.time_allowance(40.0, 10) == 300.0 + 120.0 * 10 + 5.0 * 40.0


def test_no_bytecode_is_written_into_the_tools_folder(stand_in, tmp_path):
    # the subprocess runs with -I, which ignores the variable that says "write no
    # bytecode": without -B it left __pycache__ in the vendored folder, whose files are
    # what the runtime commitment hashes
    out = stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    assert out["helper"] == 7  # a sibling module was imported, and still:
    assert not list(Path(stand_in._package_dir).rglob("__pycache__"))
    assert not list(Path(stand_in._package_dir).rglob("*.pyc"))


def test_bytecode_that_lies_beside_the_tool_is_not_what_runs(stand_in, tmp_path):
    # the commitment hashes the tool's SOURCE. Python would run a cached .pyc beside it
    # instead, as long as the cache names the source's time and size: so somebody who can
    # write into the folder could run other code under an unchanged commitment
    import os
    import py_compile

    helper = Path(stand_in._package_dir) / "helper.py"
    honest = helper.read_text()
    assert honest == "VALUE = 7\n"
    stamp = 1_700_000_000
    helper.write_text("VALUE = 9\n")  # the same size, other code
    os.utime(helper, (stamp, stamp))
    cached = py_compile.compile(str(helper), doraise=True)
    helper.write_text(honest)
    os.utime(helper, (stamp, stamp))
    assert Path(cached).is_file() and Path(cached).parent.name == "__pycache__"
    # this interpreter, asked plainly, takes the cache: the trap is real
    import subprocess
    import sys

    plain = subprocess.run([sys.executable, "-c", "import helper; print(helper.VALUE)"],
                           cwd=stand_in._package_dir, capture_output=True, text=True)  # fmt: skip
    assert plain.stdout.strip() == "9"
    # the backend gives every run a cache folder of its own, empty: the source is what runs
    before = stand_in.runtime_attestation()["tool"]["files"]
    out = stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    assert out["helper"] == 7
    assert stand_in.runtime_attestation()["tool"]["files"] == before


@pytest.mark.parametrize("planted", ["helper.cpython-312-x86_64-linux-gnu.so", "helper.abi3.so",
                                     "helper.pyc", "helper/__init__.py", "linked.py"])  # fmt: skip
def test_nothing_python_could_import_in_place_of_the_source_may_lie_beside_it(tmp_path, planted):
    # a compiled extension, a sourceless cache file or a folder of a module's name is
    # imported in place of the .py file, and none of them is hashed: such a folder makes
    # no commitment, and a file put there after the commitment was made stops every run
    import subprocess

    early = stand_in_backend(tmp_path / "early")
    late = stand_in_backend(tmp_path / "late")
    late.runtime_attestation()
    for backend in (early, late):
        folder = Path(backend._package_dir)
        target = folder / planted
        target.parent.mkdir(exist_ok=True)
        if planted == "linked.py":
            target.symlink_to(folder / "helper.py")
        else:
            target.write_text("VALUE = 9\n")
    with pytest.raises(DubbingInputError, match="is not"):
        early.runtime_attestation()
    with pytest.raises(DubbingInputError, match="the measurement tool's folder holds what is not the tool"):
        late.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    if planted == "helper/__init__.py":
        # the trap is real: a folder of the module's name wins over the module
        plain = subprocess.run([sys.executable, "-B", "-c", "import helper; print(helper.VALUE)"],
                               cwd=early._package_dir, capture_output=True, text=True)  # fmt: skip
        assert plain.stdout.strip() == "9"


def test_cancellation_stops_the_run(stand_in, tmp_path):
    flag = threading.Event()
    threading.Timer(0.2, flag.set).start()
    with pytest.raises(DubbingCancelled):
        stand_in.measure(
            script=_script(tmp_path, "slow"), voice_track=_track(tmp_path), cancelled=flag.is_set
        )


def test_the_output_has_to_be_the_tools(stand_in, tmp_path):
    (Path(stand_in._package_dir) / "__main__.py").write_text(
        "import json, sys\nargs = sys.argv[1:]\njson.dump([1, 2], open(args[args.index('--out') + 1], 'w'))\n"
    )
    with pytest.raises(DubbingRunFailed, match="not the tool's output"):
        stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))


def test_the_time_a_run_may_take_follows_the_script_and_the_clip():
    settings = DubbingMeasureSettings(python="p", models="m")
    # an item of unknown size gets the longest any run may take
    assert settings.timeout_for(None) == settings.timeout_for(40.0) == 7200.0
    # the tool works line by line: 300 s, 120 s a line, 5 s a second of clip
    assert settings.timeout_for(56.63, 13) == pytest.approx(300.0 + 120.0 * 13 + 5.0 * 56.63)
    assert settings.timeout_for(82.84, 23) == pytest.approx(300.0 + 120.0 * 23 + 5.0 * 82.84)
    # what was measured, against it. The original of a 23-line, 83-second item took 357 s
    # on one machine and 769 s on a slower one; of a 13-line, 57-second one 214 s and
    # 420 s. Each fits in 0.3 of its run's time (the share an item may take when it is
    # brought in), so in half of it with room to spare (the share a worker needs to hold
    # a run that ran out of time against an entry)
    for seconds, lines, slow in ((82.84, 23, 768.7), (56.63, 13, 420.4), (87.63, 25, 2 * 400.8)):
        assert slow <= 0.3 * settings.timeout_for(seconds, lines)
    # never over the ceiling, whatever the item
    assert settings.timeout_for(100_000.0, 5000) == 7200.0
    # at 34 s a line an item fits the 0.3 share up to about 60 lines (the ceiling binds)
    assert 34.0 * 60 <= 0.3 * settings.timeout_for(240.0, 60) < 34.0 * 64


def test_a_run_is_stopped_at_the_time_it_is_given(tmp_path):
    quick = stand_in_backend(tmp_path)
    with pytest.raises(DubbingRunFailed, match="did not finish in 0 s"):
        quick.measure(script=_script(tmp_path, "slow"), voice_track=_track(tmp_path), time_limit=0.3)
    # the longest any run may take bounds a caller's limit too
    capped = stand_in_backend(tmp_path / "capped", timeout_seconds=0.3)
    with pytest.raises(DubbingRunFailed, match="did not finish in 0 s"):
        capped.measure(script=_script(tmp_path, "slow"), voice_track=_track(tmp_path), time_limit=60.0)


def test_one_run_at_a_time(tmp_path, stand_in):
    # the first run sleeps; the second has to wait its turn, and gives up when its
    # request is withdrawn instead of starting beside the first
    first_error: list[BaseException] = []
    stop_first = threading.Event()

    def first() -> None:
        try:
            stand_in.measure(
                script=_script(tmp_path, "slow"),
                voice_track=_track(tmp_path),
                cancelled=stop_first.is_set,
            )
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion below
            first_error.append(exc)

    thread = threading.Thread(target=first)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while not stand_in._one_run.locked() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert stand_in._one_run.locked()
        other = tmp_path / "other"
        other.mkdir()
        withdrawn = threading.Event()
        threading.Timer(0.2, withdrawn.set).start()
        started = time.monotonic()
        with pytest.raises(DubbingCancelled, match="waiting its turn"):
            stand_in.measure(
                script=_script(other), voice_track=_track(other), cancelled=withdrawn.is_set
            )
        assert time.monotonic() - started < 3
    finally:
        stop_first.set()
        thread.join(timeout=10)
    assert isinstance(first_error[0], DubbingCancelled)
    # and the turn is free again
    assert stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))["helper"] == 7


def test_a_run_under_another_runtime_is_refused(tmp_path, stand_in):
    # the backend commits to float32; a tool that reports another precision did not run
    # the committed measurement, whatever numbers it wrote. That is the validator's, and
    # not a failed run: repeating it would change nothing.
    models = Path(stand_in._package_dir) / "models.py"
    models.write_text(models.read_text().replace(
        'return {"compute": compute, "threads": threads,', 'return {"compute": "int8", "threads": threads,'
    ))
    with pytest.raises(DubbingInputError, match="committed runtime.*precision is 'int8'") as other:
        stand_in.measure(script=_script(tmp_path), voice_track=_track(tmp_path))
    assert not isinstance(other.value, DubbingRunFailed)
