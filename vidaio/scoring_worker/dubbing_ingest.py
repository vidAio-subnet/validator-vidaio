"""Bringing a dubbing item in: check it, measure its original, build its two bundles.

This is what an operator runs for every item BEFORE a competition's manifest is written
and anchored. Scoring checks an item too, but by then a mistake costs a competition: an
item that cannot be scored is refused request by request, and one that cannot be mixed
is found when the finalists are to be heard. Everything that can be known beforehand is
decided here, in one function (:func:`ingest_item`):

1. the script, beyond its form (:func:`vidaio.scoring.dubbing_item.script_review`):
   problems refuse the item, flags are handed back for a person to look at;
2. the stems: WAV files of one or two channels, the dialogue stems at one sample rate,
   every line inside the clip, and every one of them decoded by the pinned ffmpeg to
   samples that are all finite numbers (the mix reads them through it);
3. the item's own original dialogue through the measurement tool, under this worker's
   runtime: the yardstick every entry will be held against, sealed into the scoring
   bundle;
4. the competition's rules on that measurement
   (:func:`vidaio.scoring.dubbing_formula.rules_problems`): the original must not fail
   more than the stated share of its own lines, an entry that says nothing must score 0,
   and some aspect must apply to some line;
5. the two bundles, built and passed through the worker's own item checks
   (:func:`vidaio.scoring.dubbing_item.check_item`).

:func:`competition_problems` then looks across the items of a competition, and
:func:`manifest_values` gives the values the manifest takes from them.

:func:`manifest_problems` is the last look before anchoring: the written manifest against
the built bundles, read from those alone (no tool is run). The rules, the stated share and
the runtime a manifest carries may be other values than an item was ingested with; this is
where that is found.

The operator's commands (``scripts/competition_operator.py dubbing ...``) are thin
wrappers over these functions: :func:`item_sources` reads an item's folder,
:func:`built_items` lists a folder of built bundles in item order, and :func:`built_item`
reads one built pair back as what the ingest returned. Nothing here decides a score.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from vidaio.competition.item_commitment import dubbing_item_commitment
from vidaio.scoring.backends_real import BackendError
from vidaio.scoring.dubbing_audio import (
    AUDIO_RATE,
    WAV_FLOAT_BITS,
    WAV_PCM_BITS,
    AudioFormatError,
    canonical_voice,
    decoded_bytes_bound,
    read_float_wav,
    wav_info,
    write_float_wav,
)
from vidaio.scoring.dubbing_formula import (
    DubbingRules,
    check_label,
    check_lines,
    lines_that_may_count,
    original_share,
    rules_problems,
    score_silent,
)
from vidaio.scoring.dubbing_item import (
    MAX_ORIGINAL_BYTES,
    MAX_STEM_CHANNELS,
    MIX_NAME,
    MUSIC_EFFECTS_NAME,
    ORIGINAL_NAME,
    SCRIPT_NAME,
    DubbingItemFiles,
    DubbingScript,
    ItemError,
    ScriptError,
    build_item_bundles,
    check_item,
    dropped_working_keys,
    extract_members,
    handed_back_bytes,
    member_digests,
    original_measurement_bytes,
    read_member,
    script_from_source,
    script_review,
    stem_members,
)
from vidaio.scoring_worker.dubbing_backend import DubbingInputError
from vidaio.scoring_worker.dubbing_pipeline import (
    AudioDecodeError,
    DubbingScoring,
    reproduce_original,
)

if TYPE_CHECKING:
    from vidaio.competition.manifest import CompetitionManifest

__all__ = [
    "ITEM_MIX_FILE",
    "ITEM_MUSIC_EFFECTS_FILE",
    "ITEM_NAME",
    "ITEM_SCRIPT_FILE",
    "ITEM_VIDEO_FILE",
    "SCORING_SUFFIX",
    "SERVED_SUFFIX",
    "IngestError",
    "IngestedItem",
    "built_item",
    "built_items",
    "competition_problems",
    "ingest_item",
    "item_sources",
    "manifest_problems",
    "manifest_values",
    "originals_reproduced",
    "unread_check_flags",
    "unread_check_problems",
]

#: An item's folder, as its author lays it out (and as the measurement tool reads it):
#: the script, which names the dialogue stem or stems beside it, the full mix, and, when
#: the item has them, the music-and-effects stem and the picture.
ITEM_SCRIPT_FILE = "script.json"
ITEM_MIX_FILE = "mix.wav"
ITEM_MUSIC_EFFECTS_FILE = "me.wav"
ITEM_VIDEO_FILE = "video.mp4"
#: The two bundles of a built item ``<name>``, side by side in one folder.
SERVED_SUFFIX = ".served.tar"
SCORING_SUFFIX = ".scoring.tar"


class IngestError(ValueError):
    """An item that is refused. ``problems`` lists every reason found, ``flags`` what a
    person should look at besides."""

    def __init__(self, problems: Sequence[str], flags: Sequence[str] = ()) -> None:
        super().__init__("; ".join(problems))
        self.problems = tuple(problems)
        self.flags = tuple(flags)


@dataclass(frozen=True)
class IngestedItem:
    """An item that passed: its two bundles and what was found on the way."""

    files: DubbingItemFiles
    language: str
    seconds: float
    #: the runtime the original was measured under: the manifest has to anchor this one
    measure_runtime: str
    #: what an operator should look at and may accept (never decided here)
    flags: tuple[str, ...]
    #: the share of its own lines the original fails under the rules
    original_failed_share: float
    #: how many lines of this item each aspect of the rules applies to
    aspect_lines: dict[str, int]
    #: how many lines of this item each check of each aspect is read on, per aspect in
    #: the aspect's own order of checks (:func:`~vidaio.scoring.dubbing_formula.check_lines`)
    check_lines: dict[str, tuple[int, ...]] = field(default_factory=dict)
    #: how long the original took to measure on the machine that brought the item in,
    #: and the time one run is given for an item of this size (``None`` for an item read
    #: back from its bundles: nothing was measured then)
    original_seconds: float | None = None
    run_seconds: float | None = None
    #: how long the item's own dialogue took to measure as an entry (the second run of
    #: the ingest; ``None`` as above). Its score under the rules is 0, or nothing is built
    handed_back_seconds: float | None = None
    #: working keys of the author's script file that were left out (never in a bundle)
    dropped_keys: tuple[str, ...] = ()


def _plain_file(path: Path) -> bool:
    """A regular file that is itself in its folder: not a link to something elsewhere."""
    return path.is_file() and not path.is_symlink()


def item_sources(folder: str | Path, script_file: str | Path | None = None) -> dict[str, Any]:
    """The source files of one item, from its folder (see :data:`ITEM_SCRIPT_FILE`), as
    the keyword arguments :func:`ingest_item` takes. The script's ``dialogue`` names one
    stem file or ``{speaker: file}``; every file lies in the folder itself, as a plain
    file. A symbolic link is refused: what goes into a bundle is published, and a link
    would put a file from somewhere else into it.

    ``script_file`` is a script that lies elsewhere and is read in place of the folder's
    own: one clip's folder then serves an item per language, each with its own script.
    The files the script names are still the folder's."""
    root = Path(folder)
    script_file = root / ITEM_SCRIPT_FILE if script_file is None else Path(script_file)
    if script_file.is_symlink():
        raise IngestError([f"{script_file} is a symbolic link: an item's files are plain files"])
    try:
        script = json.loads(script_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IngestError([f"{script_file} cannot be read as a script: {exc}"]) from exc
    if not isinstance(script, dict):
        raise IngestError([f"{script_file} is not a script"])

    def beside(name: Any) -> Path:
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise IngestError([f"the script names a dialogue file that is not a file of the folder: {name!r}"])
        return root / name

    named = script.get("dialogue")
    dialogue: Any
    if isinstance(named, dict):
        dialogue = {str(speaker): beside(name) for speaker, name in named.items()}
    else:
        dialogue = beside(named)
    music_effects, video = root / ITEM_MUSIC_EFFECTS_FILE, root / ITEM_VIDEO_FILE
    needed = [root / ITEM_MIX_FILE, *(dialogue.values() if isinstance(dialogue, dict) else [dialogue])]
    optional = [path for path in (music_effects, video) if path.exists() or path.is_symlink()]
    links = [str(path) for path in (*needed, *optional) if path.is_symlink()]
    if links:
        raise IngestError([f"{name} is a symbolic link: an item's files are plain files" for name in links])
    missing = [str(path) for path in needed if not _plain_file(path)]
    if missing:
        raise IngestError([f"the item's folder lacks {name}" for name in missing])
    return {
        "script": script,
        "mix": root / ITEM_MIX_FILE,
        "dialogue": dialogue,
        "music_effects": music_effects if _plain_file(music_effects) else None,
        "video": video if _plain_file(video) else None,
    }


def built_items(folder: str | Path) -> list[tuple[str, Path, Path]]:
    """The built items of a folder as ``(name, served bundle, scoring bundle)``, in item
    order: sorted by name, as every other track's hidden items are ordered."""
    root = Path(folder)
    served = {p.name[: -len(SERVED_SUFFIX)]: p for p in root.glob(f"*{SERVED_SUFFIX}") if p.is_file()}
    scoring = {p.name[: -len(SCORING_SUFFIX)]: p for p in root.glob(f"*{SCORING_SUFFIX}") if p.is_file()}
    lone = sorted(set(served) ^ set(scoring))
    if lone:
        raise ValueError(f"items with one bundle only in {root}: {', '.join(lone)}")
    if not served:
        raise ValueError(f"no built items (<name>{SERVED_SUFFIX} with <name>{SCORING_SUFFIX}) in {root}")
    return [(name, served[name], scoring[name]) for name in sorted(served)]


def built_item(
    served: str | Path,
    scoring: str | Path,
    *,
    rules: DubbingRules | None = None,
    keep_original_nonverbal: bool = True,
) -> IngestedItem:
    """A built pair of bundles read back as what :func:`ingest_item` returned for it,
    without running the tool: the pair through the worker's own item checks
    (:func:`check_item`, raising :class:`~vidaio.scoring.dubbing_item.ItemError`), its
    digests, its language and length, the runtime its original was measured under, and
    the script's flags. With ``rules``, also the share of its own lines the original
    fails under them and the lines each aspect counts."""
    item = check_item(served, scoring)
    served_path, scoring_path = Path(served), Path(scoring)
    files = {
        **member_digests(served_path, sorted(item.served_members)),
        **member_digests(scoring_path, sorted(item.scoring_members)),
    }
    _problems, flags = script_review(item.script, keep_original_nonverbal=keep_original_nonverbal)
    failed_share, aspect_lines = 0.0, {}
    read: dict[str, tuple[int, ...]] = {}
    if rules is not None:
        failed_share = original_share(measures=item.original, rules=rules)
        try:
            counted = score_silent(measures=item.original, rules=rules)
            aspect_lines = {aspect.name: aspect.applicable for aspect in counted.aspects}
        except ValueError:
            aspect_lines = {aspect.name: 0 for aspect in rules.aspects}
        read = check_lines(measures=item.original, rules=rules)
        flags = [*flags, *unread_check_flags(rules, aspect_lines, read)]
    return IngestedItem(
        files=DubbingItemFiles(
            language=item.script.language,
            seconds=item.seconds,
            served_path=served_path,
            served_sha256=_sha256(served_path),
            served_bytes=served_path.stat().st_size,
            scoring_path=scoring_path,
            scoring_sha256=_sha256(scoring_path),
            scoring_bytes=scoring_path.stat().st_size,
            files=dict(sorted(files.items())),
        ),
        language=item.script.language,
        seconds=item.seconds,
        measure_runtime=str(item.original["measure_runtime"]),
        flags=tuple(flags),
        original_failed_share=failed_share,
        aspect_lines=aspect_lines,
        check_lines=read,
    )


def unread_check_flags(
    rules: DubbingRules, aspect_lines: Mapping[str, int], read: Mapping[str, Sequence[int]]
) -> list[str]:
    """For a person to look at: the checks that are read on no line of ONE item although
    their aspect counts lines there (the original's value lies outside the range the
    check states on every such line). On that item the check asks nothing of an entry.
    It is no refusal of the item: a check has to be read on a line of SOME item of the
    competition (:func:`competition_problems`), as an aspect has."""
    return [
        f"the check {check_label(aspect, n)} is read on no line of this item (its aspect "
        f"counts {aspect_lines.get(aspect.name, 0)}): here it asks nothing of an entry"
        for aspect in rules.aspects
        if aspect_lines.get(aspect.name, 0)
        for n, lines in enumerate(read.get(aspect.name, ()))
        if not lines
    ]


def unread_check_problems(
    rules: DubbingRules, read_per_item: Sequence[Mapping[str, Sequence[int]]], counted: Mapping[str, int]
) -> list[str]:
    """The checks that are read on no line of ANY item, in an aspect that does count
    lines (an aspect that counts none is reported as such): a limit that limits nothing,
    which no manifest may anchor. ``read_per_item`` is :func:`check_lines` of every item,
    ``counted`` the lines each aspect counts over all of them."""
    problems = []
    for aspect in rules.aspects:
        if not counted.get(aspect.name, 0):
            continue
        for n in range(len(aspect.checks)):
            if not any(read.get(aspect.name, (0,) * len(aspect.checks))[n] for read in read_per_item):
                problems.append(
                    f"the check {check_label(aspect, n)} is read on no line of any item: it "
                    "limits nothing (on every line its aspect counts, the original's own value "
                    "lies outside the range the check states)"
                )
    return problems


#: A built item's name: a plain file name, nothing that could leave the output folder.
ITEM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _stem_problems(label: str, path: Path) -> tuple[list[str], Any]:
    try:
        info = wav_info(path)
    except (AudioFormatError, OSError) as exc:
        return [f"{label}: {exc}"], None
    problems = []
    if info.channels > MAX_STEM_CHANNELS:
        problems.append(f"{label} has {info.channels} channels: a stem has one or two")
    if info.bits not in (WAV_FLOAT_BITS if info.is_float else WAV_PCM_BITS):
        kind = "float" if info.is_float else "integer"
        problems.append(
            f"{label} holds {info.bits}-bit {kind} samples: a stem is 16-bit or 24-bit PCM "
            "or 32-bit float"
        )
    if info.frames < 1:
        problems.append(f"{label} holds no sound")
    return problems, info


def ingest_item(
    *,
    script: Mapping[str, Any] | DubbingScript,
    mix: str | Path,
    dialogue: str | Path | Mapping[str, str | Path],
    out_dir: str | Path,
    scoring: DubbingScoring,
    rules: DubbingRules,
    keep_original_nonverbal: bool,
    original_max_failed_share: float,
    music_effects: str | Path | None = None,
    video: str | Path | None = None,
    name: str = "item",
) -> IngestedItem:
    """Check one item, measure its original and build its bundles (module docstring).

    ``script``, ``mix``, ``dialogue``, ``music_effects`` and ``video`` are the item's
    source files (``dialogue`` is one stem or {speaker: stem}); ``scoring`` is the
    worker's own measurement tool and decoder; ``rules``, ``keep_original_nonverbal``
    and ``original_max_failed_share`` are the values the competition's manifest will
    anchor. Writes ``<name>.served.tar`` and ``<name>.scoring.tar`` into ``out_dir``.

    Raises :class:`IngestError` with every problem found; nothing is built then."""
    if ITEM_NAME.fullmatch(name) is None:
        raise IngestError([f"{name!r} is not an item's name: letters, digits, dot, - and _ only"])
    problems: list[str] = []
    dropped: list[str] = []
    try:
        if isinstance(script, DubbingScript):
            parsed = script
        else:
            dropped = dropped_working_keys(script)
            parsed = script_from_source(script)
        stems = stem_members(parsed, dialogue)
    except ScriptError as exc:
        raise IngestError([str(exc)]) from exc
    script_problems, flags = script_review(parsed, keep_original_nonverbal=keep_original_nonverbal)
    problems += script_problems
    if not lines_that_may_count([line.model_dump() for line in parsed.lines], rules):
        # known from the script: refused before the tool spends two runs on it
        problems.append(
            "no line of the script can be counted under the rules: every worded line is said "
            "the same in both languages, or no aspect is for the lines it has"
        )

    # the stems, by their headers
    sounds: dict[str, Path] = {**stems, MIX_NAME: Path(mix)}
    if music_effects is not None:
        sounds[MUSIC_EFFECTS_NAME] = Path(music_effects)
    infos = {}
    for label, path in sounds.items():
        found, info = _stem_problems(label, path)
        problems += found
        infos[label] = info
    dialogue_infos = [infos[label] for label in stems if infos[label] is not None]
    seconds = 0.0
    if len(dialogue_infos) == len(stems):
        if len({info.rate for info in dialogue_infos}) != 1:
            problems.append("the speakers' stems have different sample rates")
        else:
            seconds = max(info.seconds for info in dialogue_infos)
            for index, line in enumerate(parsed.lines):
                if line.end > seconds + 1e-6:
                    problems.append(
                        f"line {index} ends at {line.end} s, after the clip's {seconds:.3f} s"
                    )
    if problems:
        raise IngestError(problems, flags)
    off_rate = sorted(label for label, info in infos.items() if info.rate != AUDIO_RATE)
    if off_rate:
        flags = [
            *flags,
            f"{', '.join(off_rate)} not at {AUDIO_RATE} Hz: the finished mix resamples such a "
            "stem, which two CPUs may do differently in the last bit (no score depends on it)",
        ]

    with tempfile.TemporaryDirectory(prefix="vidaio-dub-ingest-") as tmp:
        work = Path(tmp)
        # every stem through the pinned decoder: the mix will read them through it. The
        # dialogue is kept: handed back as an entry, it is what the rules are tried on
        spoken: list[np.ndarray] = []
        for label, path in sounds.items():
            limit = infos[label].seconds + 1.0
            decoded = work / f"decoded-{label}"
            try:
                scoring.decoder.decode(
                    str(path), str(decoded), max_seconds=limit, max_bytes=decoded_bytes_bound(limit)
                )
                samples, _rate = read_float_wav(decoded)
                if not np.isfinite(samples).all():
                    problems.append(f"{label} holds a sample that is not a finite number")
                elif label in stems:
                    spoken.append(canonical_voice(samples))
            except (AudioDecodeError, AudioFormatError, BackendError) as exc:
                problems.append(f"{label} does not decode with the pinned ffmpeg: {exc}")
            finally:
                decoded.unlink(missing_ok=True)
        if problems:
            raise IngestError(problems, flags)

        # the item laid out as the worker will find it
        item_dir = work / "item"
        item_dir.mkdir()
        (item_dir / SCRIPT_NAME).write_bytes(parsed.canonical_bytes())
        for member, path in stems.items():
            shutil.copyfile(path, item_dir / member)
        # the dialogue as one track, as an entry would hand it back
        frames = max(len(track) for track in spoken)
        together = np.zeros(frames, dtype=np.float64)
        for track in spoken:
            together[: len(track)] += track
        stem_track = work / "handed-back.wav"
        write_float_wav(stem_track, canonical_voice(together.astype(np.float32)), AUDIO_RATE)

        run_seconds = scoring.run_seconds(seconds, len(parsed.lines))
        try:
            runtime = scoring.runtime_commitment()
            # 1. the item's own original through the tool: the yardstick
            started = time.monotonic()
            measured = scoring.measure.measure_original(
                script=str(item_dir / SCRIPT_NAME), time_limit=run_seconds
            )
            original_seconds = time.monotonic() - started
            original = original_measurement_bytes(measured, measure_runtime=runtime)
        except (DubbingInputError, ScriptError, ValueError) as exc:
            raise IngestError(
                [f"the item's own original could not be measured: {exc}"], flags
            ) from exc

        # the time rule: a worker lays a run that ran out of time at an entry's door only
        # when the original fits in half of a run's time. An item whose original is slow
        # on THIS machine would be scored by slower ones without that protection. Known
        # after the first run: an item that breaks it is refused before the second
        share = scoring.ingest_original_max_share
        if original_seconds > share * run_seconds:
            raise IngestError(
                [
                    f"the item's own original took {original_seconds:.0f} s to measure here, over "
                    f"{share:.0%} of the {run_seconds:.0f} s one run is given for "
                    f"{len(parsed.lines)} lines and {seconds:.0f} s: shorten the item or raise "
                    "the worker's time settings on every validator",
                    # what the rules say of the original, so one ingest reports all it can
                    *rules_problems(
                        measures=json.loads(original),
                        rules=rules,
                        max_original_failed_share=original_max_failed_share,
                    ),
                ],
                flags,
            )

        try:
            # 2. the same dialogue as an entry: what the rules must give nothing for
            started = time.monotonic()
            returned = scoring.measure.measure(
                script=str(item_dir / SCRIPT_NAME), voice_track=str(stem_track),
                time_limit=run_seconds,
            )  # fmt: skip
            handed_back_seconds = time.monotonic() - started
            handed_back = handed_back_bytes(returned, measure_runtime=runtime)
        except (DubbingInputError, ScriptError, ValueError) as exc:
            raise IngestError(
                [f"the item's own dialogue could not be measured as an entry: {exc}"], flags
            ) from exc

        # the rules on the original, on silence and on the dialogue handed back
        measures = json.loads(original)
        problems += rules_problems(
            measures=measures,
            rules=rules,
            max_original_failed_share=original_max_failed_share,
            handed_back=json.loads(handed_back)["entry"],
        )
        if problems:
            raise IngestError(problems, flags)
        failed_share = original_share(measures=measures, rules=rules)
        # which lines each aspect counts for an entry (the wordless ones included), and
        # which each check is read on
        counted = score_silent(measures=measures, rules=rules)
        aspect_counts = {aspect.name: aspect.applicable for aspect in counted.aspects}
        read = check_lines(measures=measures, rules=rules)
        flags = [*flags, *unread_check_flags(rules, aspect_counts, read)]

        try:
            files = build_item_bundles(
                script=parsed,
                mix=mix,
                dialogue=dialogue,
                original=original,
                handed_back=handed_back,
                out_dir=out_dir,
                music_effects=music_effects,
                video=video,
                name=name,
            )
        except ScriptError as exc:
            raise IngestError([str(exc)], flags) from exc
    return IngestedItem(
        files=files,
        language=parsed.language,
        seconds=files.seconds,
        measure_runtime=runtime,
        flags=tuple(flags),
        original_failed_share=failed_share,
        aspect_lines=aspect_counts,
        check_lines=read,
        original_seconds=round(original_seconds, 3),
        run_seconds=run_seconds,
        handed_back_seconds=round(handed_back_seconds, 3),
        dropped_keys=tuple(dropped),
    )


def competition_problems(items: Sequence[IngestedItem], *, rules: DubbingRules) -> list[str]:
    """What is wrong with a set of ingested items as one competition; empty when it can
    be anchored: one measurement runtime for all of them, no bundle twice, every aspect
    of the rules applying to a line of at least one item (an aspect that applies nowhere
    cannot fail, and says nothing about anybody), and every check read on a line of at
    least one item (a check that is read nowhere limits nothing). The items carry the
    counts under these rules (:func:`built_item` with ``rules``, or the ingest)."""
    problems: list[str] = []
    if not items:
        return ["a competition has at least one item"]
    if len({item.measure_runtime for item in items}) != 1:
        problems.append("the items were measured under different runtimes")
    digests = [d for item in items for d in (item.files.served_sha256, item.files.scoring_sha256)]
    if len(set(digests)) != len(digests):
        problems.append("a bundle appears twice among the items")
    counted = {
        aspect.name: sum(item.aspect_lines.get(aspect.name, 0) for item in items)
        for aspect in rules.aspects
    }
    for aspect in rules.aspects:
        if not counted[aspect.name]:
            problems.append(f"the aspect {aspect.name!r} applies to no line of any item")
    problems += unread_check_problems(rules, [item.check_lines for item in items], counted)
    return problems


def manifest_values(competition_id: str, items: Sequence[IngestedItem]) -> dict[str, Any]:
    """What a competition's manifest takes from its items, in item order: the languages,
    the item commitments, the measurement runtime and the speed term's unit (the clips'
    lengths added up, in seconds)."""
    if not items:
        raise ValueError("a competition has at least one item")
    return {
        "languages": [item.language for item in items],
        "evaluation_item_commitments": [
            dubbing_item_commitment(
                competition_id=competition_id,
                item_index=index,
                input_sha256=item.files.served_sha256,
                reference_sha256=item.files.scoring_sha256,
                language=item.language,
            )
            for index, item in enumerate(items)
        ],
        "measure_runtime": items[0].measure_runtime,
        "speed_clip_seconds": round(sum(item.seconds for item in items), 3),
    }


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_problems(
    manifest: "CompetitionManifest", bundles: Sequence[tuple[str | Path, str | Path]]
) -> list[str]:
    """What stands between a written dubbing manifest and its anchoring; empty when
    nothing does. ``bundles`` are the items' (served bundle, scoring bundle) files in
    item order. Everything is read from the manifest and the bundles; no tool is run.

    * every item passes the worker's own checks (:func:`check_item`) and is the item the
      manifest commits to at its place: its two bundles, its language;
    * its original was measured under the manifest's measurement runtime;
    * its script has no problem under the manifest's ``keep_original_nonverbal``;
    * the manifest's rules on its sealed measurement: the original within the manifest's
      ``original_max_failed_share``, an entry that says nothing at 0, some aspect applying;
    * across the items: no bundle twice, every aspect applying to a line of some item,
      every check read on a line of some item, and the speed term's unit equal to the
      clips' lengths added up.
    """
    block = getattr(manifest, "dubbing", None)
    if getattr(manifest, "track", None) != "dubbing" or block is None:
        return ["not a dubbing manifest"]
    commitments = list(manifest.evaluation_item_commitments or ())
    if len(bundles) != len(commitments):
        return [f"the manifest commits to {len(commitments)} item(s), {len(bundles)} given"]
    problems: list[str] = []
    counted = {aspect.name: 0 for aspect in block.rules.aspects}
    read_per_item: list[dict[str, tuple[int, ...]]] = []
    digests: list[str] = []
    total = 0.0
    for index, (served, scoring) in enumerate(bundles):
        where = f"item {index}"
        try:
            item = check_item(served, scoring)
        except ItemError as exc:
            problems.append(f"{where}: {exc}")
            continue
        served_sha256, scoring_sha256 = _sha256(served), _sha256(scoring)
        digests += [served_sha256, scoring_sha256]
        total += item.seconds
        language = block.languages[index]
        if item.script.language != language:
            problems.append(
                f"{where}: the script is in {item.script.language!r}, the manifest says {language!r}"
            )
        try:
            commitment = dubbing_item_commitment(
                competition_id=manifest.competition_id,
                item_index=index,
                input_sha256=served_sha256,
                reference_sha256=scoring_sha256,
                language=language,
            )
        except ValueError as exc:
            commitment = None
            problems.append(f"{where}: {exc}")
        if commitment is not None and commitment != commitments[index]:
            problems.append(f"{where}: these bundles are not the ones the manifest commits to")
        if item.original["measure_runtime"] != block.measure_runtime:
            problems.append(
                f"{where}: the original was measured under another runtime than the manifest's"
            )
        script_problems, _flags = script_review(
            item.script, keep_original_nonverbal=block.keep_original_nonverbal
        )
        problems += [f"{where}: {problem}" for problem in script_problems]
        found = rules_problems(
            measures=item.original,
            rules=block.rules,
            max_original_failed_share=block.original_max_failed_share,
            handed_back=item.handed_back,
        )
        problems += [f"{where}: {problem}" for problem in found]
        if not found:
            for aspect in score_silent(measures=item.original, rules=block.rules).aspects:
                counted[aspect.name] += aspect.applicable
            read_per_item.append(check_lines(measures=item.original, rules=block.rules))
    if len(set(digests)) != len(digests):
        problems.append("a bundle appears twice among the items")
    if not problems:
        for name, lines in counted.items():
            if not lines:
                problems.append(f"the aspect {name!r} applies to no line of any item")
        problems += unread_check_problems(block.rules, read_per_item, counted)
        rules = manifest.result_rules
        if rules is not None and rules.speed_clip_seconds is not None:
            if abs(rules.speed_clip_seconds - round(total, 3)) > 1e-6:
                problems.append(
                    f"result_rules.speed_clip_seconds is {rules.speed_clip_seconds}, the "
                    f"clips add up to {round(total, 3)} s"
                )
    return problems


def originals_reproduced(
    scoring: DubbingScoring, bundles: Sequence[tuple[str | Path, str | Path]]
) -> tuple[list[str], list[dict[str, Any]]]:
    """Does THIS machine measure every item's own original as the item's sealed
    measurement states it? ``(problems, rows)``: the tool is run on each item's original
    once, and the result has to be the sealed file byte for byte, under the runtime the
    item was sealed under. It is the check every worker makes before it scores anything
    on an item, done for all of them beforehand; a row says how long each run took and
    how much of one run's time that is on this machine."""
    problems: list[str] = []
    rows: list[dict[str, Any]] = []
    try:
        runtime = scoring.runtime_commitment()
    except DubbingInputError as exc:
        return [f"the dubbing measurement runtime cannot be identified: {exc}"], rows
    for index, (served, sealed_bundle) in enumerate(bundles):
        where = f"item {index}"
        try:
            item = check_item(served, sealed_bundle)
        except ItemError as exc:
            problems.append(f"{where}: {exc}")
            continue
        if item.original["measure_runtime"] != runtime:
            problems.append(f"{where}: the original was measured under another runtime than this worker's")
            continue
        lines = len(item.script.lines)
        run_seconds = scoring.run_seconds(item.seconds, lines)
        with tempfile.TemporaryDirectory(prefix="vidaio-dub-verify-") as tmp:
            try:
                files = extract_members(
                    sealed_bundle, Path(tmp), (SCRIPT_NAME, *item.script.dialogue_members)
                )
                sealed = read_member(sealed_bundle, ORIGINAL_NAME, max_bytes=MAX_ORIGINAL_BYTES)
            except (ValueError, OSError) as exc:
                problems.append(f"{where}: {exc}")
                continue
            refusal, why, seconds = reproduce_original(
                scoring, script=str(files[SCRIPT_NAME]), sealed=sealed, runtime=runtime,
                time_limit=run_seconds, cancelled=None,
            )  # fmt: skip
        row: dict[str, Any] = {"item_index": index, "reproduced": refusal is None}
        if refusal is None:
            row.update(
                original_seconds=round(seconds, 3),
                run_seconds=run_seconds,
                share_of_run=round(seconds / run_seconds, 3),
            )
            if seconds > scoring.ingest_original_max_share * run_seconds:
                problems.append(
                    f"{where}: the original took {seconds:.0f} s here, over "
                    f"{scoring.ingest_original_max_share:.0%} of the {run_seconds:.0f} s one run is given"
                )
        else:
            problems.append(f"{where}: {why}")
        rows.append(row)
    return problems, rows
