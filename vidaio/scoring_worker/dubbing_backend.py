"""Dubbing measurement backend for the scoring worker (CPU).

Runs the vendored measurement tool (``vidaio/scoring/dubbing_measure``) on one entry's
voice track against an item's script and original dialogue, and hands back the tool's
output. The score is composed from it by :mod:`vidaio.scoring.dubbing_formula`.

The tool runs in its OWN interpreter. Its pinned packages (torch, numpy, faster-whisper,
CTranslate2, onnxruntime) are other versions than the worker's ``media`` extra, and the
worker's versions are part of the payout runtime identity, so the two cannot share an
environment. The image carries a second virtual environment built from
``vidaio/scoring/dubbing_measure/requirements.txt`` and the model files fetched and
hash-checked at build time; nothing is downloaded while scoring.

The subprocess never imports ``vidaio``: the tool's folder is loaded as a top-level package
by a short bootstrap under ``python -I -B``, so neither the working directory nor a sibling
module can shadow what the tool imports, and no bytecode file is written into the tool's
folder or its environment (``-I`` ignores the variable that would otherwise say so).

Every validator has to arrive at the same numbers, so the environment of the subprocess is
fixed here (:data:`MEASURE_ENV`) and the precision is part of the settings a release pins,
never something an operator tunes. What that rests on (the tool's sample, run on an AVX-512
machine and on an AVX2-only machine, 2026-12-04):

* ``float32`` gave the same output to the last digit on both machines, in a second run, and
  with 4 threads instead of 8;
* ``int8`` did not: five readings differed between the two machines and one line's
  similarity moved from 0.8 to 1.0, and holding both machines to AVX2 did not make them agree.

So the precision is float32, at about twice int8's time and 8 GB of memory. An Intel CPU has
not been tried.

That cost decides two more things here. One run at a time per backend: a second request
waits for the first (two runs side by side would need 16 GB and halve each other's speed).
And the time a run may take follows the clip's length (:meth:`DubbingMeasureSettings.timeout_for`):
the measured cost was 3.4 to 7.9 times the clip's length on 8 CPUs plus the model load,
and the allowance is several times that.

What a run depends on is one commitment (:mod:`vidaio.scoring_worker.dubbing_runtime`),
and every run's own report is compared with it before its numbers are handed back. The
environment the tool runs in is built from a hash-locked requirements file
(:data:`MEASURE_LOCK_FILE`); without that file the backend states no commitment and so
measures nothing.

A run that starts and ends badly (it crashes, runs out of time, writes nothing usable)
raises :class:`DubbingRunFailed`. Whose failure that is cannot be told from the run
alone, and it is not decided here: the worker's pipeline repeats the run and measures the
item's own original before it says so.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

from vidaio.scoring_worker.dubbing_runtime import (
    measure_attestation,
    tool_block_problems,
    tool_folder_problems,
)

__all__ = [
    "DUBBING_MEASURE_VERSION",
    "MEASURE_ENV",
    "MEASURE_LOCK_FILE",
    "DubbingCancelled",
    "DubbingInputError",
    "DubbingMeasureBackend",
    "DubbingMeasureSettings",
    "DubbingMeasurementError",
    "DubbingRunFailed",
    "SubprocessDubbingBackend",
]

#: The vendored tool's version (``vendored.json``). The commitment a packet carries
#: (vidaio/scoring_worker/dubbing_runtime.py) covers it.
DUBBING_MEASURE_VERSION = "dubbing-measure/0.1.0"

#: The hash-locked requirements file the measurement environment is built from: every
#: package the tool's ``requirements.txt`` pulls in, at one version, with the hashes of
#: its files, for Python 3.12 on x86_64 Linux. The commands that made it and that install
#: from it are in the file's own heading. The runtime commitment binds what the file
#: binds (names, versions, hashes), and making a commitment fails unless every installed
#: package is in it at its installed version.
MEASURE_LOCK_FILE = Path(__file__).resolve().with_name("dubbing_measure.lock")

#: The folder of the vendored tool, loaded by the subprocess as the package ``dubbing_measure``.
MEASURE_PACKAGE_DIR = Path(__file__).resolve().parent.parent / "scoring" / "dubbing_measure"

#: Environment of the measurement subprocess, the same on every validator.
#:
#: * no network: the model files were fetched and hash-checked when the image was built;
#: * Intel's MKL kept out of CTranslate2 (it runs Whisper), so an Intel CPU uses the same
#:   matrix library an AMD CPU does. Untested on Intel; it changes nothing on AMD.
#:
#: The instruction set is NOT capped: float32 read the same on an AVX-512 and an AVX2-only
#: machine without a cap, and a cap cost the AVX-512 machine half its speed.
MEASURE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "CT2_USE_MKL": "0",
}

# Loads the tool's folder (argv[1]) as the top-level package "dubbing_measure" and runs its
# command line with the remaining arguments.
_BOOTSTRAP = (
    "import importlib.util, runpy, sys\n"
    "folder = sys.argv[1]\n"
    "spec = importlib.util.spec_from_file_location("
    "'dubbing_measure', folder + '/__init__.py', submodule_search_locations=[folder])\n"
    "package = importlib.util.module_from_spec(spec)\n"
    "sys.modules['dubbing_measure'] = package\n"
    "spec.loader.exec_module(package)\n"
    "sys.argv = ['dubbing_measure'] + sys.argv[2:]\n"
    "runpy.run_module('dubbing_measure', run_name='__main__', alter_sys=True)\n"
)

_ENTRY_NAME = "entry"


class DubbingMeasurementError(RuntimeError):
    """CANDIDATE-side failure: the entry's voice track is missing or empty. Scored as a
    violation."""


class DubbingInputError(RuntimeError):
    """VALIDATOR-side failure: the script, the original dialogue, a model file or the
    measurement run itself. Never the miner's fault: the worker must refuse the request so
    the authority skips the item instead of zeroing it."""


class DubbingRunFailed(DubbingInputError):
    """A run of the tool that started and ended badly: ``kind`` is ``"crashed"`` (a
    non-zero status), ``"timed_out"`` or ``"no_output"`` (nothing usable written). The
    tool, the item or the track it was given may be the cause; the caller finds out."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class DubbingCancelled(RuntimeError):
    """The worker's deadline or cancellation fired while measuring."""


@dataclass(frozen=True)
class DubbingMeasureSettings:
    #: the interpreter of the measurement environment
    python: str
    #: the folder that holds the pinned model files
    models: str
    #: how Whisper holds its weights; float32 reads the same on CPUs where int8 does not
    compute: Literal["int8", "float32"] = "float32"
    threads: int = 8
    #: the longest any run may take, whatever the item
    timeout_seconds: float = 7200.0
    #: a run on an item of known size may take this long: the model load and start-up...
    timeout_base_seconds: float = 300.0
    #: ...plus this many seconds per line of the script (the tool works line by line:
    #: 15 to 19 s a line were measured on one machine and 32 to 34 s on a slower one)...
    timeout_per_line: float = 120.0
    #: ...plus this many seconds per second of clip
    timeout_per_clip_second: float = 5.0

    def timeout_for(self, clip_seconds: float | None, lines: int | None = None) -> float:
        """How long a run on an item of this size may take: by the script's lines and
        the clip's length. An item of unknown size gets the longest any run may take."""
        if clip_seconds is None or lines is None:
            return self.timeout_seconds
        allowance = (
            self.timeout_base_seconds
            + self.timeout_per_line * max(0, int(lines))
            + self.timeout_per_clip_second * max(0.0, float(clip_seconds))
        )
        return min(self.timeout_seconds, allowance)


class DubbingMeasureBackend(Protocol):
    def measure(
        self,
        *,
        script: str,
        voice_track: str,
        cancelled: Callable[[], bool] | None = None,
        time_limit: float | None = None,
    ) -> dict[str, Any]: ...

    def measure_original(
        self,
        *,
        script: str,
        cancelled: Callable[[], bool] | None = None,
        time_limit: float | None = None,
    ) -> dict[str, Any]: ...

    def time_allowance(self, clip_seconds: float | None, lines: int | None = None) -> float:
        """How long one run on an item of this size may take."""
        ...

    def runtime_attestation(self) -> dict[str, Any]:
        """What this backend measures under: the ``measure`` part of the dubbing runtime
        commitment (dubbing_runtime.py)."""
        ...


class SubprocessDubbingBackend:
    """The shipped backend: one run of the vendored tool per request."""

    VERSION = DUBBING_MEASURE_VERSION

    def __init__(
        self,
        settings: DubbingMeasureSettings,
        *,
        package_dir: str | os.PathLike[str] = MEASURE_PACKAGE_DIR,
        lock_file: str | os.PathLike[str] = MEASURE_LOCK_FILE,
        poll_seconds: float = 0.5,
    ) -> None:
        self._settings = settings
        self._package_dir = str(package_dir)
        self._lock_file = str(lock_file)
        self._poll_seconds = poll_seconds
        #: one run at a time: 8 GB and every CPU thread per run
        self._one_run = threading.Lock()
        self._attestation: dict[str, Any] | None = None

    def version(self) -> str:
        return self.VERSION

    def time_allowance(self, clip_seconds: float | None, lines: int | None = None) -> float:
        return self._settings.timeout_for(clip_seconds, lines)

    def runtime_attestation(self) -> dict[str, Any]:
        """What this backend measures under: the tool's files and pins, the model files and
        the model code, the interpreter's version, the content of the lock, and the
        settings and environment its runs get. Installed package versions are checked
        against the pins and the lock when it is made, and are not part of it. Made once
        (the model files are hashed) and kept; it fails when any of it is not what is
        pinned."""
        if self._attestation is None:
            try:
                self._attestation = measure_attestation(
                    package_dir=self._package_dir,
                    models_dir=self._settings.models,
                    python=self._settings.python,
                    lock_file=self._lock_file,
                    compute=self._settings.compute,
                    threads=self._settings.threads,
                    environment=MEASURE_ENV,
                )
            except (OSError, ValueError, SyntaxError) as exc:
                raise DubbingInputError(
                    f"the measurement tool cannot be identified: {exc}"
                ) from exc
        return self._attestation

    def measure(
        self,
        *,
        script: str,
        voice_track: str,
        cancelled: Callable[[], bool] | None = None,
        time_limit: float | None = None,
    ) -> dict[str, Any]:
        """Measure one voice track against the script. Returns the tool's output; the
        entry's block is ``output["entries"]["entry"]``. The original dialogue is not
        measured as an entry here (see :meth:`measure_original`). ``time_limit`` is how
        long the run may take (``None``: the longest any run may)."""
        track = Path(voice_track)
        if not track.is_file() or track.stat().st_size == 0:
            raise DubbingMeasurementError(f"voice track is missing or empty: {track.name}")
        out = self._run(
            script,
            ["--entry", f"{_ENTRY_NAME}={track}", "--no-original"],
            cancelled,
            self._limit(time_limit),
        )
        if _ENTRY_NAME not in (out.get("entries") or {}):
            raise DubbingRunFailed("no_output", "the measurement output has no entry block")
        return out

    def _limit(self, time_limit: float | None) -> float:
        longest = self._settings.timeout_seconds
        return longest if time_limit is None else min(longest, float(time_limit))

    def measure_original(
        self,
        *,
        script: str,
        cancelled: Callable[[], bool] | None = None,
        time_limit: float | None = None,
    ) -> dict[str, Any]:
        """Measure the item's own dialogue as an entry: the yardstick every entry of the
        item is held against, made when the item is ingested and sealed with it."""
        out = self._run(script, [], cancelled, self._limit(time_limit))
        if "original" not in out:
            raise DubbingRunFailed("no_output", "the measurement output has no original block")
        return out

    def _run(
        self,
        script: str,
        extra: list[str],
        cancelled: Callable[[], bool] | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        if not Path(script).is_file():
            raise DubbingInputError(f"script file is missing: {Path(script).name}")
        attestation = self.runtime_attestation()
        # the commitment was made once; what lies in the tool's folder is looked at for
        # every run (a file put there later would be imported in place of the source)
        stray = tool_folder_problems(self._package_dir)
        if stray:
            raise DubbingInputError(
                "the measurement tool's folder holds what is not the tool: " + "; ".join(stray)
            )
        # one run at a time; a request that is withdrawn while it waits stops waiting
        while not self._one_run.acquire(timeout=self._poll_seconds):
            if cancelled is not None and cancelled():
                raise DubbingCancelled("dubbing measurement cancelled while waiting its turn")
        try:
            out = self._run_once(script, extra, cancelled, timeout_seconds)
        finally:
            self._one_run.release()
        problems = tool_block_problems(out.get("tool"), attestation)
        if problems:
            raise DubbingInputError(
                "the measurement did not run under the committed runtime: " + "; ".join(problems)
            )
        return out

    def _run_once(
        self,
        script: str,
        extra: list[str],
        cancelled: Callable[[], bool] | None,
        timeout_seconds: float,
    ) -> dict[str, Any]:
        settings = self._settings
        with tempfile.TemporaryDirectory(prefix="vidaio-dub-") as tmp:
            out_path = Path(tmp) / "measures.json"
            # -B writes no bytecode; the cache prefix, a folder made for this run, means
            # none that lies beside the tool's source (or anywhere else) is READ either:
            # what runs is the hashed source
            pycache = Path(tmp) / "pycache"
            pycache.mkdir()
            command = [
                settings.python, "-I", "-B", "-X", f"pycache_prefix={pycache}",
                "-c", _BOOTSTRAP, self._package_dir,
                str(script), *extra,
                "--out", str(out_path),
                "--compute", settings.compute,
                "--threads", str(int(settings.threads)),
                "--models", settings.models,
            ]  # fmt: skip
            env = {"PATH": os.environ.get("PATH", ""), "HOME": tmp, **MEASURE_ENV}
            try:
                process = subprocess.Popen(
                    command,
                    cwd=tmp,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            except OSError as exc:
                raise DubbingInputError(f"the measurement interpreter did not start: {exc}") from exc
            waited = 0.0
            while True:
                try:
                    _, stderr = process.communicate(timeout=self._poll_seconds)
                    break
                except subprocess.TimeoutExpired:
                    waited += self._poll_seconds
                    stop = cancelled is not None and cancelled()
                    if stop or waited >= timeout_seconds:
                        process.kill()
                        process.communicate()
                        if stop:
                            raise DubbingCancelled("dubbing measurement cancelled") from None
                        raise DubbingRunFailed(
                            "timed_out",
                            f"the measurement did not finish in {timeout_seconds:.0f} s",
                        ) from None
            if process.returncode == -signal.SIGKILL:
                # killed from outside (the kernel's out-of-memory killer, an operator):
                # this machine's, never the track's. (This worker's own time-out and
                # cancellation kill the run too, and are answered above.)
                raise DubbingInputError(
                    "the measurement was killed (SIGKILL) by something outside it: this "
                    "machine's failure, not the track's"
                )
            if process.returncode != 0:
                tail = " | ".join((stderr or "").strip().splitlines()[-3:])
                raise DubbingRunFailed(
                    "crashed",
                    f"the measurement ended with status {process.returncode}: {tail[:400]}",
                )
            try:
                with open(out_path, encoding="utf-8") as fh:
                    out = json.load(fh)
            except (OSError, json.JSONDecodeError) as exc:
                raise DubbingRunFailed(
                    "no_output", f"the measurement wrote no usable output: {exc}"
                ) from exc
        if not isinstance(out, dict) or not {"clip", "lines", "tool"} <= set(out):
            raise DubbingRunFailed("no_output", "the measurement output is not the tool's output")
        return out
