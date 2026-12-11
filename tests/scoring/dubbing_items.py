"""Synthetic dubbing items for tests: a script of four lines, stems that are a tone on
each line, and the two bundles built from them. Nothing here needs the scoring worker."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vidaio.scoring.dubbing_audio import AUDIO_RATE, write_float_wav
from vidaio.scoring.dubbing_formula import AspectRule, DubbingRules, LineCheck, TrackLimits
from vidaio.scoring.dubbing_item import (
    DubbingItemFiles,
    build_item_bundles,
    handed_back_bytes,
    original_measurement_bytes,
)

#: Two speakers, three worded lines (one under a second) and a wordless cry, in 6 s.
LINES: list[dict[str, Any]] = [
    {"speaker": "A", "start": 0.5, "end": 1.8, "text": "hola, Celia", "source": "hello, Celia"},
    {"speaker": "B", "start": 2.2, "end": 2.8, "text": "no", "source": "nope"},
    {"speaker": "A", "start": 3.2, "end": 3.7, "nonverbal": True},
    {"speaker": "B", "start": 4.2, "end": 5.6, "text": "ya probamos eso", "source": "we tried that"},
]
CLIP_SECONDS = 6.0
#: The pitch the actors of a synthetic item speak at. The stand-in tool takes speech at
#: this pitch for the source language and speech at any other pitch (a test's entries
#: are at 220 Hz) for the dub's.
ORIGINAL_HZ = 330.0

#: Made-up limits for tests: the real rules are fitted to listeners' ratings.
RULES = DubbingRules(
    aspects=(
        AspectRule(name="words", checks=(LineCheck(value="words.sim", min=0.8),)),
        AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.6),)),
        AspectRule(name="cries", lines="nonverbal", checks=(LineCheck(value="speech", max=0),)),
    ),
    track=TrackLimits(max_length_difference_seconds=0.05, max_speech_outside_lines_seconds=0.3),
)


def tone(seconds: float, *, rate: int, level: float = 0.2, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(seconds * rate))) / rate
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def bursts(
    lines: list[dict[str, Any]],
    *,
    rate: int,
    seconds: float = CLIP_SECONDS,
    level: float = 0.2,
    hz: float = 220.0,
    only: set[int] | None = None,
) -> np.ndarray:
    """A track with a tone on each given line (all of them by default), silence elsewhere."""
    x = np.zeros(int(round(seconds * rate)), dtype=np.float32)
    for index, line in enumerate(lines):
        if only is not None and index not in only:
            continue
        lo = int(round(line["start"] * rate))
        burst = tone(line["end"] - line["start"], rate=rate, level=level, hz=hz)
        x[lo : lo + len(burst)] = burst[: len(x) - lo]
    return x


def write_sources(
    tmp_path: Path,
    *,
    language: str = "es",
    per_speaker: bool = False,
    stereo_dialogue: bool = False,
    music_effects: bool = True,
    video: bool = False,
    rate: int = AUDIO_RATE,
    name: str = "item",
    lines: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The source files of a synthetic item (the dialogue is a tone on every line), as
    the keyword arguments :func:`build_item_bundles` and the ingest take."""
    lines = LINES if lines is None else lines
    src = tmp_path / f"{name}-src"
    src.mkdir(parents=True, exist_ok=True)
    script: dict[str, Any] = {"language": language, "source_language": "en", "lines": lines}
    if per_speaker:
        dialogue: Any = {}
        for speaker in sorted({line["speaker"] for line in lines}):
            own = {i for i, line in enumerate(lines) if line["speaker"] == speaker}
            # a per-speaker stem far quieter than a full mix, as real ones are
            write_float_wav(
                src / f"{speaker}.wav",
                bursts(lines, rate=rate, only=own, level=0.02, hz=ORIGINAL_HZ),
                rate,
            )
            dialogue[speaker] = src / f"{speaker}.wav"
        script["dialogue"] = {speaker: f"{speaker}.wav" for speaker in dialogue}
    else:
        x = bursts(lines, rate=rate, hz=ORIGINAL_HZ)
        write_float_wav(src / "dialogue.wav", np.stack([x, x], axis=1) if stereo_dialogue else x, rate)
        dialogue = src / "dialogue.wav"
        script["dialogue"] = "dialogue.wav"
    write_float_wav(src / "mix.wav", tone(CLIP_SECONDS, rate=rate, level=0.3, hz=110.0), rate)
    stem = None
    if music_effects:
        stem = src / "me.wav"
        write_float_wav(stem, tone(CLIP_SECONDS, rate=rate, level=0.1, hz=110.0), rate)
    picture = None
    if video:
        picture = src / "video.mp4"
        picture.write_bytes(b"not really a picture: the scorer never opens it")
    return {
        "script": script,
        "mix": src / "mix.wav",
        "dialogue": dialogue,
        "music_effects": stem,
        "video": picture,
        "name": name,
    }


def placeholder_original(script: dict[str, Any], *, runtime: str = "0" * 64) -> bytes:
    """A measurement of the original that has the right form and measures nothing: for
    tests of the bundles themselves. The worker's tests ingest items with the stand-in
    tool instead (tests/scoring_worker/dubbing_support.py)."""
    lines = script["lines"]
    measures = {
        "clip": {
            "id": "script",
            "language": script["language"],
            "source_language": script.get("source_language", "en"),
            "seconds": CLIP_SECONDS,
        },
        "lines": [
            {"idx": n, "speaker": line["speaker"], "start": line["start"], "end": line["end"],
             "text": line.get("text"), "source": line.get("source"),
             "nonverbal": bool(line.get("nonverbal")), "actor": {}}
            for n, line in enumerate(lines)
        ],
        "original": {
            "track": {"seconds_diff": 0.0, "speech_outside_lines": 0.0},
            "lines": [{"idx": n, "speech": None, "words": None, "copy": None} for n in range(len(lines))],
        },
        "tool": {"version": "placeholder"},
    }  # fmt: skip
    return original_measurement_bytes(measures, measure_runtime=runtime)


def placeholder_handed_back(script: dict[str, Any], *, runtime: str = "0" * 64) -> bytes:
    """The same for the item's dialogue measured as an entry."""
    entry = {
        "track": {"seconds_diff": 0.0, "speech_outside_lines": 0.0},
        "lines": [{"idx": n, "speech": None, "words": None, "copy": None} for n in range(len(script["lines"]))],
    }
    return handed_back_bytes({"entries": {"entry": entry}}, measure_runtime=runtime)


def make_item(tmp_path: Path, **shape: Any) -> DubbingItemFiles:
    """The two bundles of a synthetic item, with a placeholder for the measurement of
    the original."""
    sources = write_sources(tmp_path, **shape)
    return build_item_bundles(
        **sources,
        original=placeholder_original(sources["script"]),
        handed_back=placeholder_handed_back(sources["script"]),
        out_dir=tmp_path / f"{sources['name']}-bundles",
    )


def write_voice(path: Path, samples: np.ndarray, rate: int = AUDIO_RATE) -> Path:
    write_float_wav(path, samples, rate)
    return path
