"""The finished mix of one entry, from files: the listening round's and the published sound.

:mod:`vidaio.scoring.dubbing_mix` holds the recipe on samples. This module feeds it from
what the validator has on disk: the item's scoring bundle (the original dialogue, the
music-and-effects stem when there is one, the script) and the entry's output file. Every
sound is read through the same decode as the voice track that was measured (the pinned
ffmpeg to 48 kHz float, channels averaged where one channel is wanted), so the voice in
the mix is the track the score was made on.

What comes out is the mix and a record beside it (``<mix>.json``): what the recipe did,
and the SHA-256 of everything it was made from and of what it made (the scoring bundle,
the entry's file, the canonical voice track, the mix, the picture). A mix shown to
listeners or published can so be traced to the item and the entry it belongs to, and
made again from them.

The picture is not copied anywhere for this. It lies in the item's served bundle; given
that bundle, the record names the picture's digest and :func:`render_mix` can write the
picture out for whoever shows the mix with it.

It is not part of scoring: the automatic score never reads a mix. The listening round
(finalists only) and publication call it. It decides nothing.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from vidaio.scoring.dubbing_audio import (
    AUDIO_RATE,
    AudioFormatError,
    decoded_bytes_bound,
    downmix,
    read_float_wav,
    write_float_wav,
)
from vidaio.scoring.dubbing_item import (
    MUSIC_EFFECTS_NAME,
    VIDEO_NAME,
    BundleError,
    ScriptError,
    bundle_members,
    clip_seconds,
    extract_members,
    member_digests,
    read_script,
    scoring_bundle_problems,
    served_bundle_problems,
    shared_member_problems,
)
from vidaio.scoring.dubbing_mix import mix_item
from vidaio.scoring_worker.dubbing_pipeline import (
    AudioDecodeError,
    AudioDecoder,
    canonical_voice_track,
)

__all__ = ["EntryTrackError", "MixdownError", "render_mix"]

#: A stem is decoded up to this long past the clip (a resampler's rounding, no more).
_STEM_SLACK_SECONDS = 1.0


class MixdownError(RuntimeError):
    """The mix could not be made; the message says whose file is at fault."""


class EntryTrackError(MixdownError):
    """The entry's voice track is what cannot be mixed: it is the entry's failure, read
    by the same recipe and the same sandwich around a decode as for scoring. Every other
    :class:`MixdownError` is the item's or this machine's."""


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _decode_stem(decoder: AudioDecoder, source: Path, dest: Path, *, clip: float):
    limit = clip + _STEM_SLACK_SECONDS
    try:
        # stems are the validator's own files: up to two channels, as the bound assumes
        bound = decoded_bytes_bound(limit)
        decoder.decode(str(source), str(dest), max_seconds=limit, max_bytes=bound)
        samples, rate = read_float_wav(dest)
    except (AudioDecodeError, AudioFormatError, OSError) as exc:
        raise MixdownError(f"the item's {source.name} does not decode: {exc}") from exc
    if rate != AUDIO_RATE:
        raise MixdownError(f"the item's {source.name} decoded at {rate} Hz")
    return samples


def render_mix(
    *,
    decoder: AudioDecoder,
    scoring_bundle: str | Path,
    entry_output: str | Path,
    dest: str | Path,
    keep_original_nonverbal: bool,
    work_dir: str | Path,
    served_bundle: str | Path | None = None,
    picture_dest: str | Path | None = None,
) -> dict[str, Any]:
    """Write the finished mix of one entry's output to ``dest`` (48 kHz float WAV, as
    many channels as the item's music-and-effects stem, one without it) and return its
    record, which is also written beside it (``<dest>.json``): the facts of the recipe
    and the digests of what went in and what came out.

    ``keep_original_nonverbal`` is the competition's manifest value. ``work_dir`` is an
    empty folder for the decoded stems; the caller removes it. ``served_bundle`` is the
    item's served bundle, where the picture is: with it the record names the picture,
    and ``picture_dest`` has it written out. Raises :class:`MixdownError` when the
    item's own files or the entry's file cannot be used (an entry whose track did not
    decode has no mix and no place in a listening round)."""
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    picture_sha256: str | None = None
    try:
        script = read_script(scoring_bundle)
        members = bundle_members(scoring_bundle)
        problems = scoring_bundle_problems(members, script)
        if served_bundle is not None and not problems:
            served = bundle_members(served_bundle)
            problems = served_bundle_problems(served, read_script(served_bundle))
            problems = problems or shared_member_problems(served_bundle, scoring_bundle)
            if not problems and VIDEO_NAME in served:
                picture_sha256 = member_digests(served_bundle, [VIDEO_NAME])[VIDEO_NAME]
        if problems:
            raise BundleError("; ".join(problems))
        wanted = [*script.dialogue_members]
        if MUSIC_EFFECTS_NAME in members:
            wanted.append(MUSIC_EFFECTS_NAME)
        files = extract_members(scoring_bundle, work / "item", wanted)
        clip = clip_seconds({name: files[name] for name in script.dialogue_members})
    except (BundleError, ScriptError, OSError) as exc:
        raise MixdownError(f"the item's bundles cannot be used: {exc}") from exc

    decoded = work / "decoded"
    decoded.mkdir()
    stems = {
        name: downmix(_decode_stem(decoder, files[name], decoded / name, clip=clip))
        for name in script.dialogue_members
    }
    if isinstance(script.dialogue, dict):
        dialogue = {speaker: stems[name] for speaker, name in script.dialogue.items()}
    else:
        dialogue = stems[script.dialogue]
    music_effects = None
    if MUSIC_EFFECTS_NAME in files:
        music_effects = _decode_stem(
            decoder, files[MUSIC_EFFECTS_NAME], decoded / MUSIC_EFFECTS_NAME, clip=clip
        )
        if music_effects.shape[1] > 2:
            raise MixdownError("the item's music-and-effects stem has more than two channels")

    voice_path, violation, _facts = canonical_voice_track(
        decoder,
        str(entry_output),
        work,
        clip=clip,
        control=str(files[script.dialogue_members[0]]),
    )
    if voice_path is None or violation is not None:
        reason = "unknown" if violation is None else f"{violation.code.value}: {violation.detail}"
        raise EntryTrackError(f"the entry's voice track cannot be mixed ({reason})")
    voice, _rate = read_float_wav(voice_path)

    try:
        mix, facts = mix_item(
            voice=voice[:, 0],
            dialogue=dialogue,
            music_effects=music_effects,
            lines=[line.model_dump() for line in script.lines],
            keep_original_nonverbal=keep_original_nonverbal,
        )
    except ValueError as exc:
        # the voice track is finite by its recipe: what is left is a stem of the item
        raise MixdownError(f"the item's stems cannot be mixed: {exc}") from exc
    write_float_wav(dest, mix, AUDIO_RATE)
    if picture_sha256 is not None and picture_dest is not None and served_bundle is not None:
        # only beside a mix that was made: the very bytes of the item's picture
        try:
            written = extract_members(served_bundle, work / "picture", [VIDEO_NAME])
            shutil.copyfile(written[VIDEO_NAME], picture_dest)
        except (BundleError, OSError) as exc:
            raise MixdownError(f"the item's picture cannot be written out: {exc}") from exc
    record: dict[str, Any] = {
        "scoring_bundle_sha256": _sha256(scoring_bundle),
        "entry_output_sha256": _sha256(entry_output),
        "voice_track_sha256": _sha256(voice_path),
        "mix_sha256": _sha256(dest),
        "picture_sha256": picture_sha256,
        "keep_original_nonverbal": bool(keep_original_nonverbal),
        "facts": facts.as_dict(),
    }
    Path(f"{dest}.json").write_text(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    return record
