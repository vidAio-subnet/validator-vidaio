"""Dubbing example contender: one item in, one voice track out.

Usage: python3 dubbing_example.py INPUT_PATH OUTPUT_PATH

The input is one item's bundle, an uncompressed tar archive that holds

    script.json                the lines to say: speaker, start, end, text
    mix.wav                    the clip's full sound
    dialogue.wav               the original dialogue without music and effects,
      or dialogue.<speaker>.wav  one file per speaker when the script says so
    video.mp4                  the picture, when the item has one

The output is ONE voice-only track as long as the clip: speech alone, no music, no
effects. This example writes silence of the clip's length. That honours the contract
and scores 0 by design: every line the original actors could be measured on fails.
Replace ``voice_track`` with a real dubbing system to earn.

Standard library only. It needs no ffmpeg: the stems are WAV files, read here by their
headers, and the track is written as 16-bit PCM WAV at 48 kHz, one channel (the forms the
validator reads: WAV at 48 kHz with 16-bit or 24-bit PCM or 32-bit float samples, or FLAC
at 48 kHz with 16 or 24 bits; one or two channels).
"""

from __future__ import annotations

import json
import os
import re
import struct
import sys
import tarfile
import tempfile
import wave

RATE = 48_000  # the only rate the validator reads: nothing is resampled
MEMBER = re.compile(r"script\.json|mix\.wav|video\.mp4|dialogue\.wav|dialogue\.[A-Za-z0-9_-]{1,32}\.wav")


def open_item(bundle: str, folder: str) -> dict:
    """Unpack one item into ``folder`` and return its script. Only the plain files a
    bundle may hold are taken, under their own names."""
    with tarfile.open(bundle, "r:") as archive:  # "r:" = uncompressed only
        for member in archive:
            if not member.isfile() or MEMBER.fullmatch(member.name) is None:
                raise ValueError(f"unexpected member in the bundle: {member.name!r}")
            source = archive.extractfile(member)
            assert source is not None
            with open(os.path.join(folder, member.name), "wb") as target:
                while chunk := source.read(1 << 20):
                    target.write(chunk)
    with open(os.path.join(folder, "script.json"), encoding="utf-8") as handle:
        return json.load(handle)


def wav_seconds(path: str) -> float:
    """Length of a WAV file from its header (PCM or float, any sample size)."""
    with open(path, "rb") as handle:
        riff = handle.read(12)
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"{path} is not a WAV file")
        rate = block = 0
        while True:
            header = handle.read(8)
            if len(header) < 8:
                raise ValueError(f"{path} has no sound data")
            name, size = header[:4], struct.unpack("<I", header[4:])[0]
            if name == b"fmt ":
                fmt = handle.read(size + (size & 1))
                _tag, _channels, rate, _bytes_per_second, block = struct.unpack("<HHIIH", fmt[:14])
            elif name == b"data":
                if not rate or not block:
                    raise ValueError(f"{path} has its data before its format")
                return (size // block) / rate
            else:
                handle.seek(size + (size & 1), os.SEEK_CUR)


def dialogue_files(script: dict, folder: str) -> dict[str, str]:
    """{speaker or "": path} of the original dialogue stem(s) the script names."""
    named = script["dialogue"]
    if isinstance(named, dict):
        return {speaker: os.path.join(folder, name) for speaker, name in named.items()}
    return {"": os.path.join(folder, named)}


def voice_track(script: dict, folder: str, frames: int) -> bytes:
    """The whole voice track as 16-bit mono samples at ``RATE``: ``frames`` samples.

    THIS IS WHERE YOUR SYSTEM GOES. For every line of ``script["lines"]`` that is not
    marked ``nonverbal``, say ``line["text"]`` in the voice of ``line["speaker"]``
    between ``line["start"]`` and ``line["end"]`` (seconds from the start of the
    clip), and stay silent everywhere else, wordless lines included. ``folder`` holds
    the item's files: the original dialogue is the voice to match.

    The example says nothing: silence, which scores 0.
    """
    return bytes(2 * frames)


def dub(bundle: str, output: str) -> None:
    with tempfile.TemporaryDirectory(prefix="dubbing-example-") as folder:
        script = open_item(bundle, folder)
        # the clip is as long as its longest dialogue stem; the track has to be as long
        seconds = max(wav_seconds(path) for path in dialogue_files(script, folder).values())
        frames = int(round(seconds * RATE))
        samples = voice_track(script, folder, frames)
        if len(samples) != 2 * frames:
            raise ValueError("the voice track is not as long as the clip")
    partial = os.path.join(os.path.dirname(output) or ".", f".dubbing-partial-{os.getpid()}")
    try:
        with wave.open(partial, "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes(samples)
        os.chmod(partial, 0o644)
        os.replace(partial, output)  # the output appears whole or not at all
    finally:
        if os.path.exists(partial):
            os.unlink(partial)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: dubbing_example.py INPUT_PATH OUTPUT_PATH")
    dub(sys.argv[1], sys.argv[2])
