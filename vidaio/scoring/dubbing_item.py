"""A dubbing item on disk: its script and its two bundles.

Every other track gives an entry one file per item and scores it against one sealed
reference file, and the whole competition machinery (the item table, the sandbox runners,
the scoring request, the audit bundle, publication) addresses exactly those two files by
their SHA-256. A dubbing item has several files. They travel as two **bundles**, so that
machinery is used unchanged:

    the served bundle     what an entry gets          script.json, mix.wav,
                          (the item's miner input)    dialogue.wav or dialogue.<speaker>.wav,
                                                      video.mp4 when the item has a picture
    the scoring bundle    what the validator scores   script.json, the same dialogue stems,
                          and mixes with (sealed      original.json (the measurement of the
                          until the result)           item's own dialogue), me.wav when the
                                                      item has a music-and-effects stem

A bundle is an uncompressed tar archive in ONE canonical form (:func:`write_bundle`):
members in name order, fixed header fields, nothing but regular files with the names
above. A set of files therefore has exactly one bundle and one digest, so the item
commitment, which names the two bundle digests, covers every file of the item; and an
entry opens the served bundle with ``tar -xf``.

``script.json`` is the file the measurement tool reads (its ``language``, ``lines`` and
``dialogue`` keys), held to a strict schema here (:class:`DubbingScript`): the entry and
the scorer read the same bytes, and :func:`shared_member_problems` checks that the two
bundles of an item agree on them.

``original.json`` is the measurement tool's output for the item's own original dialogue,
made when the item was ingested, with the runtime it was made under
(:func:`original_measurement_bytes`). It is the yardstick every entry is held against
(:mod:`vidaio.scoring.dubbing_formula`), and it is sealed with the item: the scoring
bundle's digest, which the item commitment binds, covers it.

:func:`check_item` is the one set of checks an item has to pass, run by the worker before
it scores and by the ingest before anything is anchored.

Dependency-light (pydantic and the standard library): the competition tooling and the
auditor import it without the audio stack.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Mapping

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from vidaio.scoring.dubbing_audio import (
    WAV_FLOAT_BITS,
    WAV_PCM_BITS,
    AudioFormatError,
    WavInfo,
    wav_info,
    wav_info_of,
)
from vidaio.scoring.dubbing_formula import same_words

__all__ = [
    "BUNDLE_VERSION",
    "DIALOGUE_NAME",
    "MAX_SCRIPT_BYTES",
    "MAX_STEM_CHANNELS",
    "MIN_LINE_GAP_SECONDS",
    "MIX_NAME",
    "MUSIC_EFFECTS_NAME",
    "HANDED_BACK_NAME",
    "HANDED_BACK_SCHEMA",
    "ORIGINAL_NAME",
    "SCRIPT_WORKING_KEYS",
    "ORIGINAL_SCHEMA",
    "SCRIPT_NAME",
    "VIDEO_NAME",
    "WHISPER_LANGUAGES",
    "BundleError",
    "BundleMember",
    "CheckedItem",
    "DubbingItemFiles",
    "DubbingScript",
    "ItemError",
    "ScriptError",
    "ScriptLine",
    "build_item_bundles",
    "bundle_clip_seconds",
    "bundle_item_size",
    "dropped_working_keys",
    "handed_back_bytes",
    "load_handed_back",
    "normal_measures",
    "bundle_members",
    "check_item",
    "check_served_bundle",
    "clip_seconds",
    "dialogue_name",
    "extract_members",
    "load_original",
    "load_script",
    "member_digests",
    "member_wav_info",
    "original_measurement_bytes",
    "read_member",
    "read_script",
    "scoring_bundle_problems",
    "script_from_source",
    "script_review",
    "served_bundle_problems",
    "shared_member_problems",
    "stem_members",
    "write_bundle",
]

#: Part of the item commitment: a change to the bundle form or the member names is a new
#: version, and an item committed under one version is never read under another.
BUNDLE_VERSION = 1

SCRIPT_NAME = "script.json"
MIX_NAME = "mix.wav"
DIALOGUE_NAME = "dialogue.wav"
MUSIC_EFFECTS_NAME = "me.wav"
VIDEO_NAME = "video.mp4"
ORIGINAL_NAME = "original.json"
#: The item's own dialogue measured as an ENTRY (read against the dub's text): what a rule
#: set is tried on so that handing the original back cannot score. Sealed with the item;
#: nothing in scoring reads it.
HANDED_BACK_NAME = "handed_back.json"
HANDED_BACK_SCHEMA = "vidaio-dubbing-handed-back/1"
#: Keys a script's author may carry in the working file. They are dropped when an item
#: is brought in (the ingest says so); any other unknown key is refused.
SCRIPT_WORKING_KEYS: tuple[str, ...] = ("draft", "mix", "entries")

#: The form of ``original.json``.
ORIGINAL_SCHEMA = "vidaio-dubbing-original/1"

#: A stem (dialogue, music and effects, the full mix) has one channel or two. The
#: measurement tool averages whatever it is given, but the mix is made for one or two.
MAX_STEM_CHANNELS = 2

#: The measurement tool's window for a line ends this long before the next line starts
#: (``EARLY`` in its ``clip.py``): lines closer than this share what is found near them.
MIN_LINE_GAP_SECONDS = 0.3

#: The languages Whisper large-v3 knows, as the codes its tokenizer uses. The tool reads
#: every line and names the language of the found speech with this model, so a script in
#: any other code (or with a region, "pt-BR") could never be read as written. A literal
#: list: validation must not import the model's library. tests/scoring/test_dubbing_item.py
#: compares it with the library where the library is installed.
WHISPER_LANGUAGES: frozenset[str] = frozenset(
    """
    en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta
    no th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk
    sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb
    my bo tl mg as tt haw ln ha ba jw su yue
    """.split()
)

_SPEAKER = r"[A-Za-z0-9_-]{1,32}"
_SPEAKER_RE = re.compile(_SPEAKER)
_DIALOGUE_RE = re.compile(rf"dialogue\.({_SPEAKER})\.wav")

_BLOCK = 512
_RECORD = 20 * _BLOCK
_COPY = 1 << 20
#: A script is text: a larger one is a mistake, and it is read into memory.
MAX_SCRIPT_BYTES = 4 * 1024 * 1024
#: The same for the measurement of the original.
MAX_ORIGINAL_BYTES = 16 * 1024 * 1024


class ScriptError(ValueError):
    """A script that cannot be used; the message says what is wrong with it."""


class BundleError(ValueError):
    """A file that is not a bundle in the canonical form, or members that do not make one."""


def dialogue_name(speaker: str) -> str:
    """The member that holds one speaker's dialogue stem."""
    if _SPEAKER_RE.fullmatch(speaker) is None:
        raise ScriptError(
            f"speaker {speaker!r} cannot name a stem: letters, digits, '_' and '-' only, "
            "at most 32"
        )
    return f"dialogue.{speaker}.wav"


class ScriptLine(BaseModel):
    """One line of the script: who speaks, when, and the words to say."""

    model_config = {"frozen": True, "extra": "forbid"}

    speaker: str = Field(pattern=f"^{_SPEAKER}$")
    #: the line's slot in the clip, seconds from its start
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    #: the words to say, in the dub's language; absent on a wordless line
    text: str | None = None
    #: the words the actor says, in the original's language
    source: str | None = None
    #: a scream, a laugh, a breath: a line without words
    nonverbal: bool = False

    @model_validator(mode="after")
    def _usable(self) -> "ScriptLine":
        if not self.end > self.start:
            raise ValueError("a line ends after it starts")
        if not self.nonverbal and not (self.text or "").strip():
            raise ValueError('a line with words has "text"; one without is "nonverbal": true')
        return self


class DubbingScript(BaseModel):
    """The script of one item, as the entry and the measurement tool both read it."""

    model_config = {"frozen": True, "extra": "forbid"}

    id: str | None = Field(default=None, min_length=1, max_length=128)
    #: the dub's language, as a code Whisper large-v3 knows ("es", "fr", "pt")
    language: str
    #: the original's language
    source_language: str
    lines: tuple[ScriptLine, ...] = Field(min_length=1)
    #: the original dialogue: one member for everybody, or one per speaker
    dialogue: str | dict[str, str]

    @field_validator("language", "source_language")
    @classmethod
    def _a_language_the_tool_reads(cls, value: str) -> str:
        if value not in WHISPER_LANGUAGES:
            raise ValueError(
                f"{value!r} is not a language code Whisper large-v3 knows (plain codes "
                'such as "es" or "pt", no region)'
            )
        return value

    @field_validator("dialogue")
    @classmethod
    def _named_as_members(cls, value: str | dict[str, str]) -> str | dict[str, str]:
        if isinstance(value, str):
            if value != DIALOGUE_NAME:
                raise ValueError(f'one dialogue stem for everybody is named "{DIALOGUE_NAME}"')
            return value
        if not value:
            raise ValueError("a dialogue map names at least one speaker")
        for speaker, name in value.items():
            if _SPEAKER_RE.fullmatch(speaker) is None or name != f"dialogue.{speaker}.wav":
                raise ValueError(
                    f'the stem of speaker {speaker!r} is named "dialogue.{speaker}.wav", '
                    f"not {name!r}"
                )
        return dict(sorted(value.items()))

    @model_validator(mode="after")
    def _consistent(self) -> "DubbingScript":
        previous = -math.inf
        for index, line in enumerate(self.lines):
            if line.start < previous:
                raise ValueError(f"line {index}: lines are in the order they start")
            previous = line.start
        if isinstance(self.dialogue, dict):
            speakers = {line.speaker for line in self.lines}
            if set(self.dialogue) != speakers:
                missing = sorted(speakers - set(self.dialogue))
                unused = sorted(set(self.dialogue) - speakers)
                raise ValueError(
                    "with one stem per speaker, the stems are exactly the speakers of the "
                    f"lines (no stem for {missing}, no line for {unused})"
                )
        return self

    @property
    def per_speaker(self) -> bool:
        return isinstance(self.dialogue, dict)

    @property
    def dialogue_members(self) -> tuple[str, ...]:
        """The bundle members that hold the original dialogue, in name order."""
        if isinstance(self.dialogue, dict):
            return tuple(sorted(self.dialogue.values()))
        return (self.dialogue,)

    def canonical_bytes(self) -> bytes:
        """The script as the bytes a bundle holds: sorted keys, one line, UTF-8."""
        payload = self.model_dump(mode="json", exclude_none=True)
        return (
            json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
        ).encode("utf-8")


def load_script(data: bytes) -> DubbingScript:
    """Read a bundle's ``script.json``. It must already be in the canonical form: a
    script that parses to the same lines from other bytes is refused, so the entry and
    the scorer cannot be given two spellings of one script."""
    if len(data) > MAX_SCRIPT_BYTES:
        raise ScriptError(f"the script is over {MAX_SCRIPT_BYTES} bytes")
    try:
        script = DubbingScript.model_validate_json(data)
    except ValidationError as exc:
        raise ScriptError(f"the script cannot be used: {exc}") from exc
    if script.canonical_bytes() != data:
        raise ScriptError("the script is not in its canonical form (see canonical_bytes)")
    return script


def dropped_working_keys(raw: Mapping[str, Any]) -> list[str]:
    """Which working keys (:data:`SCRIPT_WORKING_KEYS`) a script file carries, at the top
    and in its lines: what :func:`script_from_source` leaves out."""
    found = [key for key in SCRIPT_WORKING_KEYS if key in raw]
    lines = raw.get("lines")
    if isinstance(lines, list):
        found += sorted(
            {f"lines[].{key}" for line in lines if isinstance(line, dict)
             for key in SCRIPT_WORKING_KEYS if key in line}
        )  # fmt: skip
    return found


def script_from_source(raw: Mapping[str, Any]) -> DubbingScript:
    """A script from the form its author wrote it in (the measurement tool's script file).

    File names are replaced by the bundle's member names, the working keys an author's
    file may carry (:data:`SCRIPT_WORKING_KEYS`: drafts of a line, the mix's file name,
    the tool's own ``entries``) are dropped at the top and in every line, and
    ``source_language`` takes the tool's default when absent. Any other key this schema
    does not know is refused, not dropped."""
    data = {key: value for key, value in raw.items() if key not in SCRIPT_WORKING_KEYS}
    if isinstance(data.get("lines"), list):
        data["lines"] = [
            {key: value for key, value in line.items() if key not in SCRIPT_WORKING_KEYS}
            if isinstance(line, dict)
            else line
            for line in data["lines"]
        ]
    data.setdefault("source_language", "en")
    dialogue = data.get("dialogue")
    if isinstance(dialogue, dict):
        data["dialogue"] = {str(speaker): dialogue_name(str(speaker)) for speaker in dialogue}
    elif isinstance(dialogue, str):
        data["dialogue"] = DIALOGUE_NAME
    try:
        return DubbingScript.model_validate(data)
    except ValidationError as exc:
        raise ScriptError(f"the script cannot be used: {exc}") from exc


# --- the canonical bundle ------------------------------------------------------------


@dataclass(frozen=True)
class BundleMember:
    name: str
    #: where the member's bytes start in the bundle, and how many there are
    offset: int
    size: int


def _member_name_problem(name: str) -> str | None:
    if name in (
        SCRIPT_NAME, MIX_NAME, DIALOGUE_NAME, MUSIC_EFFECTS_NAME, VIDEO_NAME, ORIGINAL_NAME,
        HANDED_BACK_NAME,
    ):  # fmt: skip
        return None
    if _DIALOGUE_RE.fullmatch(name) is not None:
        return None
    return f"{name!r} is not a member name of a dubbing bundle"


def _header(name: str, size: int) -> bytes:
    """The one header a member of this name and size has."""
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.type = tarfile.REGTYPE
    return info.tobuf(format=tarfile.USTAR_FORMAT, encoding="ascii", errors="strict")


def _padding(size: int) -> int:
    return -size % _BLOCK


def _bundle_length(sizes: Iterable[int]) -> int:
    body = sum(_BLOCK + size + _padding(size) for size in sizes) + 2 * _BLOCK
    return body + (-body % _RECORD)


def write_bundle(dest: str | Path, members: Mapping[str, str | Path]) -> tuple[str, int]:
    """Write the canonical bundle of ``members`` ({member name: file}) and return its
    (sha256, size). The same files always give the same bytes."""
    if not members:
        raise BundleError("a bundle has at least one member")
    for name in members:
        problem = _member_name_problem(name)
        if problem:
            raise BundleError(problem)
    digest = hashlib.sha256()
    written = 0
    with open(dest, "wb") as out:

        def emit(block: bytes) -> None:
            nonlocal written
            out.write(block)
            digest.update(block)
            written += len(block)

        sizes = []
        for name in sorted(members):
            source = Path(members[name])
            size = source.stat().st_size
            if size < 1:
                raise BundleError(f"{name} is empty")
            sizes.append(size)
            emit(_header(name, size))
            copied = 0
            with open(source, "rb") as handle:
                while chunk := handle.read(_COPY):
                    copied += len(chunk)
                    emit(chunk)
            if copied != size:
                raise BundleError(f"{name} changed while it was read")
            emit(b"\x00" * _padding(size))
        emit(b"\x00" * (_bundle_length(sizes) - written))
    return digest.hexdigest(), written


def bundle_members(path: str | Path) -> dict[str, BundleMember]:
    """The members of a bundle, after checking that the file is in the canonical form.

    Every header must be the one header its name and size have, the names must be member
    names in rising order, and the file must end exactly where the canonical bundle of
    those members ends. Nothing is extracted and no member byte is read."""
    members: dict[str, BundleMember] = {}
    total = os.stat(path).st_size
    previous = ""
    with open(path, "rb") as handle:
        position = 0
        while True:
            block = handle.read(_BLOCK)
            if len(block) != _BLOCK:
                raise BundleError("the bundle ends inside a header")
            if block == b"\x00" * _BLOCK:
                break
            name = block[:100].split(b"\x00", 1)[0].decode("ascii", errors="replace")
            problem = _member_name_problem(name)
            if problem:
                raise BundleError(problem)
            try:
                size = int(block[124:135].decode("ascii"), 8)
            except ValueError:
                raise BundleError(f"{name} has an unreadable size") from None
            if size < 1 or block != _header(name, size):
                raise BundleError(f"{name} does not have the canonical header")
            if name <= previous:
                raise BundleError("the members are not in name order")
            previous = name
            offset = position + _BLOCK
            end = offset + size + _padding(size)
            if end > total:
                raise BundleError(f"{name} runs past the end of the bundle")
            members[name] = BundleMember(name=name, offset=offset, size=size)
            handle.seek(end)
            position = end
        if not members:
            raise BundleError("the bundle has no member")
        if total != _bundle_length(member.size for member in members.values()):
            raise BundleError("the bundle does not end where its canonical form ends")
        handle.seek(position)
        while chunk := handle.read(_COPY):
            if chunk.count(0) != len(chunk):
                raise BundleError("the bundle has bytes after its last member")
        # the padding after each member is part of the form too
        for member in members.values():
            pad = _padding(member.size)
            if pad:
                handle.seek(member.offset + member.size)
                if handle.read(pad) != b"\x00" * pad:
                    raise BundleError(f"{member.name} is not padded with zeros")
    return members


def _copy_member(
    handle: BinaryIO,
    member: BundleMember,
    sink: Callable[[bytes], object],
    cancelled: Callable[[], bool] | None = None,
) -> None:
    handle.seek(member.offset)
    left = member.size
    while left:
        if cancelled is not None and cancelled():
            raise InterruptedError("reading a bundle was cancelled")
        chunk = handle.read(min(_COPY, left))
        if not chunk:
            raise BundleError(f"{member.name} is shorter than its header says")
        sink(chunk)
        left -= len(chunk)


def member_digests(
    path: str | Path,
    names: Iterable[str] | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, str]:
    """sha256 of the named members (all of them by default)."""
    members = bundle_members(path)
    wanted = sorted(members) if names is None else sorted(names)
    out: dict[str, str] = {}
    with open(path, "rb") as handle:
        for name in wanted:
            if name not in members:
                raise BundleError(f"the bundle has no member {name}")
            digest = hashlib.sha256()
            _copy_member(handle, members[name], digest.update, cancelled)
            out[name] = digest.hexdigest()
    return out


def extract_members(
    path: str | Path,
    dest_dir: str | Path,
    names: Iterable[str] | None = None,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> dict[str, Path]:
    """Write the named members (all by default) into ``dest_dir`` as plain files and
    return {member name: file}. Member names are fixed names without a folder, so
    nothing can be written outside ``dest_dir``; a file already there is an error."""
    members = bundle_members(path)
    wanted = sorted(members) if names is None else sorted(names)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    with open(path, "rb") as handle:
        for name in wanted:
            if name not in members:
                raise BundleError(f"the bundle has no member {name}")
            target = dest / name
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as sink:
                _copy_member(handle, members[name], sink.write, cancelled)
            out[name] = target
    return out


def read_member(path: str | Path, name: str, *, max_bytes: int) -> bytes:
    """One member of a bundle as bytes (for the members that are text)."""
    members = bundle_members(path)
    if name not in members:
        raise BundleError(f"the bundle has no {name}")
    if members[name].size > max_bytes:
        raise BundleError(f"{name} is over {max_bytes} bytes")
    parts: list[bytes] = []
    with open(path, "rb") as handle:
        _copy_member(handle, members[name], parts.append)
    return b"".join(parts)


def read_script(path: str | Path) -> DubbingScript:
    """The script of a bundle (either one)."""
    return load_script(read_member(path, SCRIPT_NAME, max_bytes=MAX_SCRIPT_BYTES))


class _Window:
    """One member of an open bundle as a file of its own: position 0 is its first byte."""

    def __init__(self, handle: BinaryIO, member: BundleMember) -> None:
        self._handle, self._start, self._size, self._at = handle, member.offset, member.size, 0

    def read(self, count: int = -1) -> bytes:
        left = self._size - self._at
        count = left if count < 0 else min(count, left)
        if count <= 0:
            return b""
        self._handle.seek(self._start + self._at)
        data = self._handle.read(count)
        self._at += len(data)
        return data

    def seek(self, position: int, whence: int = 0) -> int:
        base = (0, self._at, self._size)[whence]
        self._at = max(0, min(self._size, base + position))
        return self._at

    def tell(self) -> int:
        return self._at


def member_wav_info(path: str | Path, name: str) -> WavInfo:
    """The WAV header of one member, read in place (nothing is extracted)."""
    members = bundle_members(path)
    if name not in members:
        raise BundleError(f"the bundle has no {name}")
    with open(path, "rb") as handle:
        return wav_info_of(_Window(handle, members[name]), name)  # type: ignore[arg-type]


def _member_set_problems(
    names: Iterable[str], script: DubbingScript, *, required: set[str], optional: set[str]
) -> list[str]:
    have = set(names)
    need = required | set(script.dialogue_members)
    problems = [f"no {name}" for name in sorted(need - have)]
    problems += [f"{name} does not belong here" for name in sorted(have - need - optional)]
    return problems


def served_bundle_problems(names: Iterable[str], script: DubbingScript) -> list[str]:
    """What is wrong with the member set of a served bundle; empty when it is right: the
    script, the full mix, the dialogue stems the script names, and at most a picture."""
    return _member_set_problems(
        names, script, required={SCRIPT_NAME, MIX_NAME}, optional={VIDEO_NAME}
    )


def scoring_bundle_problems(names: Iterable[str], script: DubbingScript) -> list[str]:
    """The same for a scoring bundle: the script, the dialogue stems it names, the
    measurement of the original, and at most a music-and-effects stem."""
    return _member_set_problems(
        names,
        script,
        required={SCRIPT_NAME, ORIGINAL_NAME, HANDED_BACK_NAME},
        optional={MUSIC_EFFECTS_NAME},
    )


def shared_member_problems(
    served: str | Path,
    scoring: str | Path,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> list[str]:
    """Whether the two bundles of an item hold the same script and the same dialogue:
    the entry must have voiced the script the scorer reads, against the dialogue the
    scorer measures with. Empty when they agree."""
    script = read_script(scoring)
    shared = (SCRIPT_NAME, *script.dialogue_members)
    try:
        ours = member_digests(scoring, shared, cancelled=cancelled)
        theirs = member_digests(served, shared, cancelled=cancelled)
    except BundleError as exc:
        return [str(exc)]
    return [
        f"{name} differs between the two bundles" for name in shared if ours[name] != theirs[name]
    ]


def _clip_seconds(infos: Mapping[str, WavInfo]) -> float:
    rates = {info.rate for info in infos.values()}
    if len(rates) != 1:
        raise ScriptError("the speakers' stems have different sample rates")
    seconds = max(info.frames for info in infos.values()) / rates.pop()
    if not seconds > 0:
        raise ScriptError("the dialogue stems hold no sound")
    return seconds


def clip_seconds(stems: Mapping[str, str | Path]) -> float:
    """The clip's length from its dialogue stems ({member name: WAV file}), as the
    measurement tool takes it: the longest stem (they share one sample rate)."""
    if not stems:
        raise ScriptError("an item has at least one dialogue stem")
    try:
        return _clip_seconds({name: wav_info(path) for name, path in stems.items()})
    except AudioFormatError as exc:
        raise ScriptError(str(exc)) from exc


def bundle_item_size(bundle: str | Path) -> tuple[float, int]:
    """(the clip's length in seconds, the script's number of lines) read from one of an
    item's bundles: its script and the headers of its dialogue stems, nothing else. For
    whoever has to know how big an item is before anything is scored (the time a scoring
    request is given follows both). Raises :class:`BundleError` or :class:`ScriptError`
    for a file that is not such a bundle."""
    script = read_script(bundle)
    try:
        infos = {name: member_wav_info(bundle, name) for name in script.dialogue_members}
    except (AudioFormatError, KeyError) as exc:
        raise BundleError(f"a dialogue stem of the bundle cannot be read: {exc}") from exc
    return _clip_seconds(infos), len(script.lines)


def bundle_clip_seconds(bundle: str | Path) -> float:
    """The clip's length alone (:func:`bundle_item_size`)."""
    return bundle_item_size(bundle)[0]


# --- the measurement of the original ------------------------------------------------


def normal_measures(value: Any) -> Any:
    """A piece of the tool's output as it is sealed and compared: zero written one way
    (``-0.0`` is ``0.0``), and no number that is not finite. Raises :class:`ScriptError`
    for such a number: a measurement of the validator's own material holds none."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScriptError("the measurement holds a value that is not a finite number")
        return value + 0.0
    if isinstance(value, Mapping):
        return {key: normal_measures(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normal_measures(item) for item in value]
    return value


def _canonical_json(doc: Any) -> bytes:
    return (
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def handed_back_bytes(measures: Mapping[str, Any], *, measure_runtime: str) -> bytes:
    """The item's own dialogue measured as an entry, as the bytes a scoring bundle holds
    (``handed_back.json``). ``measures`` is the tool's output for a run whose entry was
    the item's dialogue stem (its ``entries.entry`` block is kept)."""
    if re.fullmatch(r"[0-9a-f]{64}", measure_runtime) is None:
        raise ScriptError("measure_runtime must be lowercase sha256 hex")
    try:
        entry = measures["entries"]["entry"]
    except (KeyError, TypeError) as exc:
        raise ScriptError("the measurement has no entry block for the dialogue stem") from exc
    data = _canonical_json(
        {"schema": HANDED_BACK_SCHEMA, "measure_runtime": measure_runtime, "entry": normal_measures(entry)}
    )
    load_handed_back(data)
    return data


def load_handed_back(data: bytes) -> dict[str, Any]:
    """Read a scoring bundle's ``handed_back.json`` and return its entry block."""
    if len(data) > MAX_ORIGINAL_BYTES:
        raise ScriptError(f"the handed-back measurement is over {MAX_ORIGINAL_BYTES} bytes")
    try:
        doc = json.loads(data)
    except ValueError as exc:
        raise ScriptError(f"the handed-back measurement is not JSON: {exc}") from exc
    entry = doc.get("entry") if isinstance(doc, dict) else None
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != HANDED_BACK_SCHEMA
        or not isinstance(entry, dict)
        or not isinstance(entry.get("lines"), list)
        or not isinstance(entry.get("track"), dict)
    ):
        raise ScriptError(f"the handed-back measurement is not {HANDED_BACK_SCHEMA}")
    if _canonical_json(normal_measures(doc)) != data:
        raise ScriptError("the handed-back measurement is not in its canonical form")
    return entry


def original_measurement_bytes(measures: Mapping[str, Any], *, measure_runtime: str) -> bytes:
    """An item's measurement of its own original dialogue as the bytes a scoring bundle
    holds (``original.json``).

    ``measures`` is the measurement tool's output with its ``original`` block (the
    original measured as an entry); ``measure_runtime`` is the commitment to the runtime
    it was made under. What the tool says about the run itself (the machine, how long it
    took) is left out: the same item measured twice under one runtime gives the same
    bytes."""
    if re.fullmatch(r"[0-9a-f]{64}", measure_runtime) is None:
        raise ScriptError("measure_runtime must be lowercase sha256 hex")
    for key in ("clip", "lines", "original", "tool"):
        if key not in measures:
            raise ScriptError(f"the measurement of the original has no {key} block")
    doc = {
        "schema": ORIGINAL_SCHEMA,
        "measure_runtime": measure_runtime,
        "tool_version": str(measures["tool"].get("version", "")),
        "clip": normal_measures(measures["clip"]),
        "lines": normal_measures(measures["lines"]),
        "original": normal_measures(measures["original"]),
    }
    data = _canonical_json(doc)
    load_original(data)
    return data


def load_original(data: bytes) -> dict[str, Any]:
    """Read a scoring bundle's ``original.json``: checked for its form and for being in
    its one canonical spelling."""
    if len(data) > MAX_ORIGINAL_BYTES:
        raise ScriptError(f"the measurement of the original is over {MAX_ORIGINAL_BYTES} bytes")
    try:
        doc = json.loads(data)
    except ValueError as exc:
        raise ScriptError(f"the measurement of the original is not JSON: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != ORIGINAL_SCHEMA:
        raise ScriptError(f"the measurement of the original is not {ORIGINAL_SCHEMA}")
    runtime = doc.get("measure_runtime")
    if not isinstance(runtime, str) or re.fullmatch(r"[0-9a-f]{64}", runtime) is None:
        raise ScriptError("the measurement of the original names no measurement runtime")
    clip, lines, original = doc.get("clip"), doc.get("lines"), doc.get("original")
    if (
        not isinstance(clip, dict)
        or not isinstance(lines, list)
        or not isinstance(original, dict)
        or not isinstance(original.get("lines"), list)
        or not isinstance(original.get("track"), dict)
        or len(original["lines"]) != len(lines)
        or not lines
    ):
        raise ScriptError("the measurement of the original lacks its clip, lines or original block")
    try:
        canonical = _canonical_json(normal_measures(doc))
    except ValueError as exc:
        raise ScriptError(f"the measurement of the original cannot be used: {exc}") from exc
    if canonical != data:
        raise ScriptError("the measurement of the original is not in its canonical form")
    return doc


# --- what a person should look at before an item is anchored --------------------------


def script_review(
    script: DubbingScript, *, keep_original_nonverbal: bool
) -> tuple[list[str], list[str]]:
    """(problems, flags) of a script, beyond its form.

    A problem makes the item unusable as it is. A flag is something an operator has to
    look at and may accept: it is reported, never decided here.

    * every worded line carries the original's words (``source``): the original is read
      against them, and the original is what entries are held against;
    * a wordless line that overlaps a worded line in time is a problem while the
      competition keeps the actors' wordless sounds: the mix fades the entry out over the
      whole wordless line, so the overlapping words would be lost;
    * other overlaps, and lines closer than :data:`MIN_LINE_GAP_SECONDS` (the measurement
      tool's window for a line ends that long before the next line starts, so what is
      found near one such line is partly the other's), are flags;
    * a line whose words are the same in the dub as in the original
      (:func:`~vidaio.scoring.dubbing_formula.same_words`) is a flag, so that the operator
      knows it does not count: nothing measured tells a dub of such a line from the
      original's own recording of it, so the score leaves such lines out of every aspect
      for every entry.
    """
    problems: list[str] = []
    flags: list[str] = []
    lines = script.lines
    for n, line in enumerate(lines):
        if line.nonverbal:
            if (line.text or "").strip():
                flags.append(f"line {n} is wordless and carries text, which nothing reads")
            continue
        if not (line.source or "").strip():
            problems.append(
                f"line {n} has no \"source\": the original's own words are what it is read against"
            )
        elif same_words({"text": line.text, "source": line.source}):
            flags.append(
                f"line {n} is said the same in the dub as in the original ({line.text!r}): "
                "it is left out of every aspect, for every entry"
            )
    for n, line in enumerate(lines):
        for m in range(n + 1, len(lines)):
            other = lines[m]
            if other.start >= line.end:
                gap = other.start - line.end
                if m == n + 1 and gap < MIN_LINE_GAP_SECONDS:
                    flags.append(
                        f"line {m} starts {gap:.2f} s after line {n} ends: under "
                        f"{MIN_LINE_GAP_SECONDS} s apart the tool reads timing on both "
                        "from one stretch of sound"
                    )
                continue
            if line.nonverbal != other.nonverbal:
                wordless, worded = (n, m) if line.nonverbal else (m, n)
                text = (
                    f"wordless line {wordless} overlaps worded line {worded}: the mix keeps "
                    "the original over the whole wordless line"
                )
                (problems if keep_original_nonverbal else flags).append(text)
            else:
                flags.append(f"lines {n} and {m} overlap in time")
    wordless_count = sum(1 for line in lines if line.nonverbal)
    if wordless_count and not keep_original_nonverbal:
        flags.append(
            f"{wordless_count} wordless line(s) and the competition does not keep the actors' "
            "own sound: an entry's sound stays on them in the mix"
        )
    return problems, flags


# --- the checks an item has to pass ---------------------------------------------------


class ItemError(ValueError):
    """An item that cannot be used. ``side`` says which bundle is at fault: ``"scoring"``
    (the sealed one) or ``"served"`` (the one entries are given)."""

    def __init__(self, side: str, message: str) -> None:
        super().__init__(message)
        self.side = side


@dataclass(frozen=True)
class CheckedItem:
    """An item whose two bundles passed :func:`check_item`."""

    script: DubbingScript
    #: the clip's length, from its dialogue stems
    seconds: float
    #: the item's sealed measurement of its own original dialogue
    original: dict[str, Any]
    #: the item's own dialogue measured as an entry (its ``track`` and ``lines``)
    handed_back: dict[str, Any]
    scoring_members: dict[str, BundleMember]
    served_members: dict[str, BundleMember]

    @property
    def has_music_effects(self) -> bool:
        return MUSIC_EFFECTS_NAME in self.scoring_members

    @property
    def has_picture(self) -> bool:
        return VIDEO_NAME in self.served_members


def _stem_info(path: str | Path, name: str) -> WavInfo:
    """The header of one stem of a bundle, checked: one or two channels, 16-bit or 24-bit
    PCM or 32-bit float, some sound, and (float samples) every sample a finite number."""
    members = bundle_members(path)
    if name not in members:
        raise BundleError(f"the bundle has no {name}")
    with open(path, "rb") as handle:
        window = _Window(handle, members[name])
        info = wav_info_of(window, name)  # type: ignore[arg-type]
        if info.channels > MAX_STEM_CHANNELS:
            raise BundleError(f"{name} has {info.channels} channels: a stem has one or two")
        if info.bits not in (WAV_FLOAT_BITS if info.is_float else WAV_PCM_BITS):
            kind = "float" if info.is_float else "integer"
            raise BundleError(
                f"{name} holds {info.bits}-bit {kind} samples: a stem is 16-bit or 24-bit PCM "
                "or 32-bit float"
            )
        if info.frames < 1:
            raise BundleError(f"{name} holds no sound")
        if info.is_float:
            import numpy as np

            window.seek(info.data_offset)
            left = info.data_bytes
            while left > 0:
                chunk = window.read(min(left, 1 << 22))
                if not chunk:
                    break
                left -= len(chunk)
                if not np.isfinite(np.frombuffer(chunk[: len(chunk) // 4 * 4], dtype="<f4")).all():
                    raise BundleError(f"{name} holds a sample that is not a finite number")
    return info


def check_item(
    served: str | Path,
    scoring: str | Path,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> CheckedItem:
    """Everything an item's two bundles have to be, in one place: the worker runs this
    before it scores, and the ingest runs it before anything is anchored.

    * both bundles in the canonical form, each with exactly the members of its side;
    * the same script and the same dialogue stems in both;
    * every stem a WAV file of one or two channels with sound in it, the dialogue stems
      at one sample rate, every line inside the clip;
    * the measurement of the original in its form, for this script (as many lines, the
      same two languages).

    Raises :class:`ItemError`, which says which bundle is at fault."""
    try:
        members = bundle_members(scoring)
        script = read_script(scoring)
        problems = scoring_bundle_problems(members, script)
        if problems:
            raise BundleError("; ".join(problems))
        infos = {name: _stem_info(scoring, name) for name in script.dialogue_members}
        seconds = _clip_seconds(infos)
        for index, line in enumerate(script.lines):
            if line.end > seconds + 1e-6:
                raise ScriptError(
                    f"line {index} ends at {line.end} s, after the clip's {seconds:.3f} s"
                )
        if MUSIC_EFFECTS_NAME in members:
            _stem_info(scoring, MUSIC_EFFECTS_NAME)
        original = load_original(read_member(scoring, ORIGINAL_NAME, max_bytes=MAX_ORIGINAL_BYTES))
        if len(original["lines"]) != len(script.lines):
            raise ScriptError(
                f"the measurement of the original has {len(original['lines'])} lines, "
                f"the script {len(script.lines)}"
            )
        measured = (original["clip"].get("language"), original["clip"].get("source_language"))
        if measured != (script.language, script.source_language):
            raise ScriptError(
                f"the original was measured for the languages {measured}, the script is in "
                f"{(script.language, script.source_language)}"
            )
        handed_back = load_handed_back(
            read_member(scoring, HANDED_BACK_NAME, max_bytes=MAX_ORIGINAL_BYTES)
        )
        if len(handed_back["lines"]) != len(script.lines):
            raise ScriptError(
                f"the handed-back measurement has {len(handed_back['lines'])} lines, the "
                f"script {len(script.lines)}"
            )
    except (BundleError, ScriptError, AudioFormatError, OSError) as exc:
        raise ItemError("scoring", f"the scoring bundle: {exc}") from exc
    try:
        served_members = bundle_members(served)
        problems = served_bundle_problems(served_members, read_script(served))
        if not problems:
            problems = shared_member_problems(served, scoring, cancelled=cancelled)
        if problems:
            raise BundleError("; ".join(problems))
        _stem_info(served, MIX_NAME)
    except (BundleError, ScriptError, AudioFormatError, OSError) as exc:
        raise ItemError("served", f"the served bundle: {exc}") from exc
    return CheckedItem(
        script=script,
        seconds=seconds,
        original=original,
        handed_back=handed_back,
        scoring_members=members,
        served_members=served_members,
    )


def check_served_bundle(served: str | Path) -> tuple[DubbingScript, float]:
    """A served bundle on its own, as far as it can be checked without the item's
    scoring bundle: the canonical form, exactly the members of its side, the script in
    its canonical spelling, every stem and the mix a WAV file of one or two channels
    with sound in it, the dialogue stems at one sample rate and every line inside the
    clip. Returns the script and the clip's length.

    For a served bundle that has no scoring bundle beside it (a practice item, built
    without the measurement tool). An item of a competition is held to
    :func:`check_item`, which also holds the two bundles against each other.

    Raises :class:`ItemError`."""
    try:
        members = bundle_members(served)
        script = read_script(served)
        problems = served_bundle_problems(members, script)
        if problems:
            raise BundleError("; ".join(problems))
        infos = {name: _stem_info(served, name) for name in script.dialogue_members}
        seconds = _clip_seconds(infos)
        for index, line in enumerate(script.lines):
            if line.end > seconds + 1e-6:
                raise ScriptError(
                    f"line {index} ends at {line.end} s, after the clip's {seconds:.3f} s"
                )
        _stem_info(served, MIX_NAME)
    except (BundleError, ScriptError, AudioFormatError, OSError) as exc:
        raise ItemError("served", f"the served bundle: {exc}") from exc
    return script, seconds


@dataclass(frozen=True)
class DubbingItemFiles:
    """The two bundles of one item, built and checked."""

    language: str
    seconds: float
    served_path: Path
    served_sha256: str
    served_bytes: int
    scoring_path: Path
    scoring_sha256: str
    scoring_bytes: int
    #: sha256 of every file of the item, by member name
    files: dict[str, str]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_COPY):
            digest.update(chunk)
    return digest.hexdigest()


def stem_members(
    script: DubbingScript, dialogue: str | Path | Mapping[str, str | Path]
) -> dict[str, Path]:
    """{member name: file} of an item's dialogue stems, checked against the script:
    ``dialogue`` is one stem, or {speaker: stem}, as the script's ``dialogue`` says."""
    if isinstance(dialogue, Mapping) != script.per_speaker:
        raise ScriptError("the dialogue files do not match the script's \"dialogue\" key")
    if isinstance(dialogue, Mapping):
        stems = {dialogue_name(str(speaker)): Path(path) for speaker, path in dialogue.items()}
    else:
        stems = {DIALOGUE_NAME: Path(dialogue)}
    if set(stems) != set(script.dialogue_members):
        raise ScriptError("the dialogue files are not the stems the script names")
    return stems


def build_item_bundles(
    *,
    script: Mapping[str, Any] | DubbingScript,
    mix: str | Path,
    dialogue: str | Path | Mapping[str, str | Path],
    original: bytes,
    handed_back: bytes,
    out_dir: str | Path,
    music_effects: str | Path | None = None,
    video: str | Path | None = None,
    name: str = "item",
) -> DubbingItemFiles:
    """Make the served and the scoring bundle of one item from its files, and check them.

    ``script`` is the script as its author wrote it (:func:`script_from_source`);
    ``dialogue`` is one stem, or {speaker: stem}, matching the script's ``dialogue``;
    ``original`` is the measurement of the item's own dialogue
    (:func:`original_measurement_bytes`) and ``handed_back`` that dialogue measured as an
    entry (:func:`handed_back_bytes`). The stems and the mix are WAV files (the
    measurement tool reads them as they are). Writes ``<name>.served.tar`` and
    ``<name>.scoring.tar`` into ``out_dir``, and removes them again when the pair does
    not pass :func:`check_item`.

    This builds; it does not measure. The ingest
    (:func:`vidaio.scoring_worker.dubbing_ingest.ingest_item`) measures the original,
    calls this and checks the rules, and is what an operator runs."""
    parsed = script if isinstance(script, DubbingScript) else script_from_source(script)
    stems = stem_members(parsed, dialogue)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    script_file = out / f"{name}.script.json"
    original_file = out / f"{name}.original.json"
    handed_back_file = out / f"{name}.handed_back.json"
    served_path, scoring_path = out / f"{name}.served.tar", out / f"{name}.scoring.tar"
    for target in (script_file, original_file, handed_back_file, served_path, scoring_path):
        # nothing is written over, and nothing through a link somebody left there
        if target.exists() or target.is_symlink():
            raise ScriptError(f"{target} exists: an item is built once")
    script_file.write_bytes(parsed.canonical_bytes())
    original_file.write_bytes(original)
    handed_back_file.write_bytes(handed_back)
    served: dict[str, str | Path] = {SCRIPT_NAME: script_file, MIX_NAME: Path(mix), **stems}
    scoring: dict[str, str | Path] = {
        SCRIPT_NAME: script_file, ORIGINAL_NAME: original_file,
        HANDED_BACK_NAME: handed_back_file, **stems,
    }  # fmt: skip
    if video is not None:
        served[VIDEO_NAME] = Path(video)
    if music_effects is not None:
        scoring[MUSIC_EFFECTS_NAME] = Path(music_effects)
    try:
        served_sha, served_bytes = write_bundle(served_path, served)
        scoring_sha, scoring_bytes = write_bundle(scoring_path, scoring)
        checked = check_item(served_path, scoring_path)
        files = {
            member: _sha256_file(Path(path))
            for member, path in {**served, **scoring}.items()
        }
    except (ItemError, BundleError, OSError) as exc:
        for path in (served_path, scoring_path):
            path.unlink(missing_ok=True)
        raise ScriptError(str(exc)) from exc
    finally:
        script_file.unlink(missing_ok=True)
        original_file.unlink(missing_ok=True)
        handed_back_file.unlink(missing_ok=True)
    return DubbingItemFiles(
        language=parsed.language,
        seconds=checked.seconds,
        served_path=served_path,
        served_sha256=served_sha,
        served_bytes=served_bytes,
        scoring_path=scoring_path,
        scoring_sha256=scoring_sha,
        scoring_bytes=scoring_bytes,
        files=dict(sorted(files.items())),
    )
