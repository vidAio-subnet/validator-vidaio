"""What a dubbing measurement ran under, as one commitment (this track only).

The scoring worker's payout runtime identity (:mod:`vidaio.scoring_worker.runtime_identity`)
names the worker's own interpreter, packages and media tools, and every track's packets
and every anchored ``scoring_version`` carry it. The dubbing measurement does not run in
that interpreter: it is the vendored tool in its own environment, with its own packages
and four pinned models. Folding those into the worker's identity would move the scorer
version of every other track for a tool they never run.

So the measurement has its own commitment, used by this track alone. It has three parts
(:func:`compose_runtime`):

``measure`` (:func:`measure_attestation`), everything the tool's numbers depend on:

    tool          the vendored tool's version and the SHA-256 of each of its files
    models        the pins the tool checks its weight files against, read from its
                  ``models.py`` as text
    model_files   the SHA-256 of every model file as it lies in the models folder, and of
                  every file of the UTMOS code folder (the tool hashes the weights; nothing
                  else hashes that code)
    python        the measurement interpreter's version
    lock          the SHA-256 of what the hash-locked requirements file binds: every
                  package's name, version and file hashes
                  (:data:`~vidaio.scoring_worker.dubbing_backend.MEASURE_LOCK_FILE`,
                  :func:`lock_content_digest`)
    compute       how Whisper holds its weights (``float32``)
    threads       the thread count and what it is applied to
    environment   the fixed environment of the subprocess

``voice_track``, the recipe that turns an entry's file into the track that is measured
(:func:`vidaio.scoring.dubbing_audio.voice_track_recipe`).

``decoder``, the identity of the ffmpeg build that runs that recipe.

Its digest (:func:`runtime_digest`) is anchored in a dubbing competition's manifest
(``dubbing.measure_runtime``), stated in every dubbing packet's breakdown and compared by
the worker before it measures: a worker whose own commitment differs refuses the request,
it never scores under another runtime.

Nothing in it depends on where the environment lies or on what installed it. The
packages are bound through the lock, not through what an installer wrote to disk (an
installed-files record holds the interpreter's path in every script it lists, so the same
packages at another path, or installed by another tool, would be another commitment).
That the environment on disk IS the locked one is what the validator image is for: the
image is built from the lock with hashes required, and the image is the unit that makes
two validators' environments equal. Here it is checked as far as versions go: making the
commitment fails unless every installed package is in the lock at its installed version.

A commitment is a claim until something checks it. Three things do. Making the
commitment fails unless the model files have the pinned hashes, the installed packages
are the pinned and locked versions, and the interpreter is of the Python line the pins
were made for. The tool refuses a model file whose hash is not the pinned one, on every
run. And after every run the worker compares what the tool reports about itself with the
commitment (:func:`tool_block_problems`): every field the tool reports has to be there
and has to be the committed value.

Nothing here imports the tool: its pins are read from its source text, and its
environment is asked what it holds by a few lines run in its own interpreter.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Mapping

from vidaio.audit.canonical import canonical_json_bytes
from vidaio.scoring.dubbing_audio import voice_track_recipe, voice_track_recipe_digest

__all__ = [
    "DUBBING_RUNTIME_SCHEMA",
    "REPORTED_MODEL_FIELDS",
    "UNLOCKED_DISTRIBUTIONS",
    "UNREPORTED_PACKAGES",
    "compose_runtime",
    "lock_content_digest",
    "lock_pins",
    "measure_attestation",
    "model_file_hashes",
    "probe_environment",
    "runtime_digest",
    "tool_block_problems",
    "tool_files",
    "tool_folder_problems",
    "tool_model_pins",
    "tool_package_pins",
    "tool_python_line",
    "tool_version",
]

DUBBING_RUNTIME_SCHEMA = "vidaio-dubbing-runtime/3"

#: The model pins in the tool's ``models.py``, by the name the tool reports them under.
_MODEL_PINS = {"whisper": "WHISPER", "campplus": "CAMPPLUS", "utmos": "UTMOS", "vad": "VAD"}

#: What the tool's own report (its output's ``tool.models``) says about each model: these
#: fields of the pin, no more and no fewer. The speech detector is not in the report (its
#: file is part of an installed package, whose files the lock's hashes bind).
REPORTED_MODEL_FIELDS: Mapping[str, tuple[str, ...]] = {
    "whisper": ("repo", "revision", "licence"),
    "campplus": ("repo", "revision", "file", "sha256", "licence"),
    "utmos": ("repo", "commit", "weights", "sha256", "licence"),
}

#: Pinned packages the tool does not report the version of. Every other pinned package
#: has to be in the report.
UNREPORTED_PACKAGES = frozenset({"huggingface-hub"})

#: Installers a hash-locked environment holds without their being in the lock. They are
#: allowed beside it when the lock does not name them (and are then in no commitment: an
#: installer cannot change a measured number); one the lock names is held to its version
#: like any other package.
UNLOCKED_DISTRIBUTIONS = frozenset({"pip", "setuptools", "wheel"})

_PIN = re.compile(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)")
_PYTHON_LINE = re.compile(r"Python (\d+\.\d+)")
_COPY = 1 << 22

# Run in the measurement interpreter: what it is and what is installed in it.
_PROBE = (
    "import json, platform, re\n"
    "from importlib import metadata\n"
    "found = {}\n"
    "for dist in metadata.distributions():\n"
    "    name = re.sub(r'[-_.]+', '-', dist.metadata['Name'] or '').lower()\n"
    "    found[name] = {'version': dist.version}\n"
    "print(json.dumps({'version': platform.python_version(),\n"
    "                  'implementation': platform.python_implementation(),\n"
    "                  'distributions': found}, sort_keys=True))\n"
)


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(_COPY), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_blob(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 - git's own id


# --- the tool, from its source text ----------------------------------------------------


#: What the tool's folder may hold beside its ``.py`` files: its requirements and the
#: vendoring notes, which nothing imports.
_TOOL_FOLDER_EXTRAS = frozenset({"requirements.txt", "VENDORED.md", "vendored.json"})


def tool_folder_problems(package_dir: str | Path) -> list[str]:
    """What lies in the tool's folder that is not the tool's source. Python imports a
    compiled extension or a folder of the same name in place of a ``.py`` file, and
    neither is in the commitment (the source files are), so the folder holds plain
    ``.py`` files, the files of :data:`_TOOL_FOLDER_EXTRAS` and at most a ``__pycache__``
    folder (never read: every run gets a byte-code cache of its own) and nothing else."""
    found: list[str] = []
    for path in sorted(Path(package_dir).iterdir()):
        if path.name == "__pycache__" and path.is_dir() and not path.is_symlink():
            continue
        if path.is_symlink() or not path.is_file():
            found.append(f"{path.name} is not a plain file")
        elif path.suffix != ".py" and path.name not in _TOOL_FOLDER_EXTRAS:
            found.append(f"{path.name} is not part of the tool")
    return found


def tool_files(package_dir: str | Path) -> dict[str, str]:
    """SHA-256 of every source file of the tool and of its requirements file, by name:
    the files as they are on disk, which is what will run. Refused when the folder holds
    anything Python could import in their place (:func:`tool_folder_problems`)."""
    folder = Path(package_dir)
    stray = tool_folder_problems(folder)
    if stray:
        raise ValueError(f"the tool's folder holds what is not the tool: {'; '.join(stray)}")
    names = sorted(
        path.name
        for path in folder.iterdir()
        if path.is_file() and (path.suffix == ".py" or path.name == "requirements.txt")
    )
    if "__main__.py" not in names:
        raise ValueError(f"{folder} does not hold the measurement tool (no __main__.py)")
    return {name: _sha256(folder / name) for name in names}


def _module_constants(path: Path, wanted: set[str]) -> dict[str, Any]:
    """Module-level constants of a source file that are plain literals, without running it."""
    out: dict[str, Any] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in wanted:
            out[target.id] = ast.literal_eval(node.value)
    return out


def tool_version(package_dir: str | Path) -> str:
    """The tool's own ``__version__``."""
    found = _module_constants(Path(package_dir) / "__init__.py", {"__version__"})
    version = found.get("__version__")
    if not isinstance(version, str) or not version:
        raise ValueError("the measurement tool states no __version__")
    return version


def tool_model_pins(package_dir: str | Path) -> dict[str, dict[str, Any]]:
    """The tool's model pins (repositories, revisions, file hashes), by reported name."""
    found = _module_constants(Path(package_dir) / "models.py", set(_MODEL_PINS.values()))
    missing = sorted(set(_MODEL_PINS.values()) - set(found))
    if missing:
        raise ValueError(f"the measurement tool's models.py has no pin {', '.join(missing)}")
    pins: dict[str, dict[str, Any]] = {}
    for name, constant in _MODEL_PINS.items():
        if not isinstance(found[constant], dict):
            raise ValueError(f"the measurement tool's pin {constant} is not a mapping")
        pins[name] = found[constant]
    return pins


def tool_package_pins(package_dir: str | Path) -> dict[str, str]:
    """The tool's pinned package versions (``name==version`` lines of its requirements)."""
    pins: dict[str, str] = {}
    text = (Path(package_dir) / "requirements.txt").read_text(encoding="utf-8")
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        match = _PIN.match(line)
        if match is None or match.end() != len(line):
            raise ValueError(f"the measurement tool's requirement {line!r} is not pinned")
        pins[_normal(match.group(1))] = match.group(2)
    if not pins:
        raise ValueError("the measurement tool pins no package")
    return pins


def tool_python_line(package_dir: str | Path) -> str:
    """The Python line the tool's pins were made for ("3.12"), as its requirements file
    says in its heading."""
    text = (Path(package_dir) / "requirements.txt").read_text(encoding="utf-8")
    for raw in text.splitlines():
        if raw.lstrip().startswith("#"):
            match = _PYTHON_LINE.search(raw)
            if match:
                return match.group(1)
    raise ValueError("the measurement tool's requirements do not say which Python they are for")


# --- the model files, as they lie on disk ----------------------------------------------


def model_file_hashes(models_dir: str | Path, pins: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """SHA-256 of every model file in the models folder and of every file of the UTMOS
    code folder, by a name that does not depend on where the folder is.

    The layout is the tool's (its ``models.py``): Hugging Face snapshots under
    ``huggingface/``, the UTMOS weights and code under ``torch/``. A file that is missing
    or is not the pinned one is an error here, before any run. The code folder has to be
    there: without it the tool would fetch that code from the network when it runs."""
    root = Path(models_dir)

    def snapshot(pin: Mapping[str, Any]) -> Path:
        folder = "models--" + str(pin["repo"]).replace("/", "--")
        return root / "huggingface" / folder / "snapshots" / str(pin["revision"])

    out: dict[str, str] = {}

    def take(label: str, path: Path, want: str | None = None, blob: str | None = None) -> None:
        if not path.is_file():
            raise ValueError(f"model file {label} is missing from the models folder")
        got = _sha256(path)
        if want is not None and got != want:
            raise ValueError(f"model file {label} is not the pinned file")
        if blob is not None and _git_blob(path) != blob:
            raise ValueError(f"model file {label} is not the pinned file")
        out[label] = got

    whisper = pins["whisper"]
    for name, want in sorted(dict(whisper.get("sha256") or {}).items()):
        take(f"whisper/{name}", snapshot(whisper) / name, want=want)
    for name, blob in sorted(dict(whisper.get("blob") or {}).items()):
        take(f"whisper/{name}", snapshot(whisper) / name, blob=blob)
    campplus = pins["campplus"]
    take(
        f"campplus/{campplus['file']}",
        snapshot(campplus) / str(campplus["file"]),
        want=str(campplus["sha256"]),
    )
    utmos = pins["utmos"]
    take(
        f"utmos/{utmos['weights']}",
        root / "torch" / "checkpoints" / str(utmos["weights"]),
        want=str(utmos["sha256"]),
    )
    code = root / "torch" / f"{str(utmos['repo']).replace('/', '_')}_{utmos['commit']}"
    files = sorted(
        path
        for path in code.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    ) if code.is_dir() else []
    if not files:
        raise ValueError(
            "the UTMOS code folder is missing from the models folder: the tool would fetch "
            "that code from the network when it runs"
        )
    for path in files:
        out[f"utmos-code/{path.relative_to(code).as_posix()}"] = _sha256(path)
    return out


# --- the measurement environment -------------------------------------------------------


def probe_environment(python: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Ask the measurement interpreter what it is and what is installed in it: its
    version, and every distribution's version. Nothing that depends on WHERE the
    environment lies or on what installed it is asked for (an installed-files record
    holds the interpreter's path in every script it lists)."""
    try:
        done = subprocess.run(  # noqa: S603 - a fixed script in the configured interpreter
            [python, "-I", "-B", "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"the measurement interpreter did not answer: {exc}") from exc
    if done.returncode != 0:
        raise ValueError(
            f"the measurement interpreter ended with status {done.returncode}: "
            f"{done.stderr.strip()[-200:]}"
        )
    try:
        found = json.loads(done.stdout)
        if not isinstance(found["distributions"], dict) or not isinstance(found["version"], str):
            raise KeyError("distributions")
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("the measurement interpreter's answer cannot be read") from exc
    return found


def lock_pins(lock_file: str | Path) -> dict[str, str]:
    """{package: version} of a hash-locked requirements file. Every requirement in it has
    to carry at least one ``--hash``: a lock without hashes binds no file."""
    pins: dict[str, str] = {}
    hashed: dict[str, bool] = {}
    current: str | None = None
    for raw in Path(lock_file).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if raw[:1] not in (" ", "\t") and not line.startswith("-"):
            match = _PIN.match(line)
            if match is None:
                raise ValueError(f"the lock's requirement {line!r} is not pinned")
            current = _normal(match.group(1))
            pins[current] = match.group(2)
            hashed[current] = "--hash=" in line
        elif "--hash=" in line and current is not None:
            hashed[current] = True
    unhashed = sorted(name for name, ok in hashed.items() if not ok)
    if unhashed:
        raise ValueError(f"the lock has no hash for {', '.join(unhashed)}")
    if not pins:
        raise ValueError("the lock pins no package")
    return pins


def lock_content_digest(lock_file: str | Path) -> str:
    """SHA-256 of what a hash-locked requirements file BINDS: every requirement's name,
    version and hashes. Comments (the heading holds the command line and the output
    path it was made with), blank lines, option lines and the order of hashes are not
    part of it: the same lock written to another path is the same lock."""
    entries: dict[str, dict[str, Any]] = {}
    current: str | None = None
    for raw in Path(lock_file).read_text(encoding="utf-8").splitlines():
        line = raw.split(" #", 1)[0].strip().rstrip("\\").strip()
        if not line or line.startswith("#"):
            continue
        if raw[:1] not in (" ", "\t") and not line.startswith("-"):
            match = _PIN.match(line)
            if match is None:
                raise ValueError(f"the lock's requirement {line!r} is not pinned")
            current = _normal(match.group(1))
            entries[current] = {"version": match.group(2), "hashes": []}
            line = line[match.end():]
        if current is not None:
            entries[current]["hashes"] += re.findall(r"--hash=([a-z0-9]+:[0-9a-f]+)", line)
    for entry in entries.values():
        entry["hashes"] = sorted(set(entry["hashes"]))
    return hashlib.sha256(canonical_json_bytes(entries)).hexdigest()


def _environment_problems(
    installed: Mapping[str, Any], *, pins: Mapping[str, str], locked: Mapping[str, str], line: str
) -> list[str]:
    problems: list[str] = []
    if not str(installed["version"]).startswith(line + "."):
        problems.append(f"the interpreter is Python {installed['version']}, the pins are for {line}")
    found = {name: str(entry.get("version")) for name, entry in installed["distributions"].items()}
    for name, version in sorted(pins.items()):
        if found.get(name) != version:
            problems.append(f"{name} is {found.get(name)!r}, the tool pins {version!r}")
        if locked.get(name) != version:
            problems.append(f"the lock has {name} at {locked.get(name)!r}, the tool pins {version!r}")
    for name, version in sorted(found.items()):
        if name in UNLOCKED_DISTRIBUTIONS and name not in locked:
            continue  # an installer the lock does not name; a locked one is held to it
        if name not in locked:
            problems.append(f"{name} {version} is installed and not in the lock")
        elif locked[name] != version:
            problems.append(f"{name} is {version!r}, the lock has {locked[name]!r}")
    return problems


def measure_attestation(
    *,
    package_dir: str | Path,
    models_dir: str | Path,
    python: str,
    lock_file: str | Path,
    compute: str,
    threads: int,
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """Everything a dubbing measurement's numbers depend on, as found on this machine.

    Raises ``ValueError`` when the tool, its models or its environment are not the
    pinned ones: a commitment is only made to a runtime that is what it should be."""
    pins = tool_package_pins(package_dir)
    models = tool_model_pins(package_dir)
    lock = Path(lock_file)
    if not lock.is_file():
        raise ValueError(
            f"there is no lock file for the measurement environment ({lock.name}): it is "
            "generated with hashes from the tool's requirements when the image is built"
        )
    locked = lock_pins(lock)
    installed = probe_environment(python)
    problems = _environment_problems(
        installed, pins=pins, locked=locked, line=tool_python_line(package_dir)
    )
    if problems:
        raise ValueError(
            "the measurement environment is not the pinned one: " + "; ".join(problems[:6])
        )
    count = int(threads)
    return {
        "tool": {"version": tool_version(package_dir), "files": tool_files(package_dir)},
        "models": models,
        "model_files": model_file_hashes(models_dir, models),
        "packages": pins,
        "python": {key: installed[key] for key in ("version", "implementation")},
        "lock": {"content_sha256": lock_content_digest(lock)},
        "compute": str(compute),
        "threads": {
            "count": count,
            "policy": (
                "the tool is given exactly this many threads for every model (Whisper's "
                "CPU threads with one worker, the speaker model's intra-op threads with "
                "one inter-op thread, torch's threads for the quality model); one run at "
                "a time per worker; no thread variable is set in the tool's environment"
            ),
        },
        "environment": dict(sorted(environment.items())),
    }


def compose_runtime(measure: Mapping[str, Any], decoder: Mapping[str, Any]) -> dict[str, Any]:
    """The whole commitment of a worker that scores dubbing: what the tool runs under,
    the voice track's recipe, and the build that decodes it."""
    return {
        "schema": DUBBING_RUNTIME_SCHEMA,
        "measure": dict(measure),
        "voice_track": {"recipe": voice_track_recipe(), "sha256": voice_track_recipe_digest()},
        "decoder": dict(decoder),
    }


def runtime_digest(attestation: Mapping[str, Any]) -> str:
    """The commitment: sha256 over the attestation as canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(dict(attestation))).hexdigest()


def tool_block_problems(tool: Any, measure: Mapping[str, Any]) -> list[str]:
    """Where a run's own report (the output's ``tool`` block) differs from the
    commitment's ``measure`` part; empty when the run was the committed one.

    Every field the tool reports is required: its version, precision and threads, each
    reported model with exactly its reported fields, and the version of Python and of
    every package the tool reports. A field that is missing is a difference, as is one
    the commitment does not know."""
    if not isinstance(tool, Mapping):
        return ["the measurement output has no tool block"]
    problems: list[str] = []
    expected = measure["tool"]["version"]
    if tool.get("version") != expected:
        problems.append(f"tool version is {tool.get('version')!r}, committed {expected!r}")
    if tool.get("compute") != measure["compute"]:
        problems.append(f"precision is {tool.get('compute')!r}, committed {measure['compute']!r}")
    count = measure["threads"]["count"]
    if tool.get("threads") != count:
        problems.append(f"threads is {tool.get('threads')!r}, committed {count!r}")

    reported = tool.get("models")
    if not isinstance(reported, Mapping):
        problems.append("the tool reports no models")
    else:
        for name in sorted(set(REPORTED_MODEL_FIELDS) - set(reported)):
            problems.append(f"the tool does not report the model {name}")
        for name in sorted(set(reported) - set(REPORTED_MODEL_FIELDS)):
            problems.append(f"the tool reports a model {name!r} the commitment does not know")
        for name, fields in REPORTED_MODEL_FIELDS.items():
            block = reported.get(name)
            if not isinstance(block, Mapping):
                continue
            pin = measure["models"][name]
            if set(block) != set(fields):
                problems.append(
                    f"model {name} is reported with the fields {sorted(block)}, "
                    f"not {sorted(fields)}"
                )
            moved = sorted(key for key in fields if key in block and block[key] != pin.get(key))
            if moved:
                problems.append(f"model {name} differs from its pin in {', '.join(moved)}")

    versions = tool.get("versions")
    if not isinstance(versions, Mapping):
        problems.append("the tool reports no package versions")
    else:
        wanted = {"python", *(name for name in measure["packages"] if name not in UNREPORTED_PACKAGES)}
        for name in sorted(wanted - set(versions)):
            problems.append(f"the tool does not report the version of {name}")
        for name in sorted(set(versions) - wanted):
            problems.append(f"the tool reports {name}, which the commitment does not pin")
        if "python" in versions and versions["python"] != measure["python"]["version"]:
            problems.append(
                f"Python is {versions['python']!r}, committed {measure['python']['version']!r}"
            )
        for name in sorted(wanted & set(versions) - {"python"}):
            # the pinned version: a commitment is only made when it is the installed one
            committed = measure["packages"].get(name)
            if versions[name] != committed:
                problems.append(f"{name} is {versions[name]!r}, committed {committed!r}")
    return problems
