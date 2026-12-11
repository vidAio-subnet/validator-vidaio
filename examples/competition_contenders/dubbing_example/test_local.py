"""Local self-test of the dubbing example (no Docker needed; standard library only).

    python3 test_local.py

Builds a synthetic item bundle (a script of three lines, a full mix, one dialogue stem
per speaker and a stand-in picture), runs ``run.sh`` on it as the evaluator does and
checks the contract: one output under the item's name, a sound file with one channel, as
long as the clip. When the VidAIO repository is importable it also reads the bundle and
the output with the validator's own readers.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE, SECONDS = 44_100, 5.0  # stems come at their own sample rate
SCRIPT = {
    "language": "es",
    "source_language": "en",
    "dialogue": {"A": "dialogue.A.wav", "B": "dialogue.B.wav"},
    "lines": [
        {"speaker": "A", "start": 0.4, "end": 1.6, "text": "hola, Celia", "source": "hello, Celia"},
        {"speaker": "B", "start": 2.0, "end": 2.6, "nonverbal": True},
        {"speaker": "B", "start": 3.1, "end": 4.5, "text": "ya probamos eso", "source": "we tried that"},
    ],
}


def tone_wav(spans: list[tuple[float, float]], hz: float) -> bytes:
    """A 32-bit float mono WAV, a tone inside the given spans and silence elsewhere."""
    frames = int(SECONDS * RATE)
    samples = [0.0] * frames
    for start, end in spans:
        for n in range(int(start * RATE), int(end * RATE)):
            samples[n] = 0.2 * math.sin(2 * math.pi * hz * n / RATE)
    data = struct.pack(f"<{frames}f", *samples)
    fmt = struct.pack("<HHIIHH", 3, 1, RATE, RATE * 4, 4, 32)
    return b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data


def plain_bundle(members: dict[str, bytes]) -> bytes:
    """An uncompressed tar archive of the members, in name order."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:", format=tarfile.USTAR_FORMAT) as archive:
        for name in sorted(members):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(members[name]), 0o644
            archive.addfile(info, io.BytesIO(members[name]))
    return out.getvalue()


def validator_bundle(members: dict[str, bytes], folder: Path) -> bytes | None:
    """The same item in the exact form the evaluator mounts, written by the validator's
    own code; ``None`` outside the VidAIO repository."""
    try:
        sys.path.insert(0, str(HERE.parents[2]))
        from vidaio.scoring.dubbing_item import script_from_source, write_bundle
    except ImportError:
        return None
    files = {}
    for name, data in members.items():
        if name == "script.json":
            data = script_from_source(SCRIPT).canonical_bytes()
        (folder / name).write_bytes(data)
        files[name] = folder / name
    write_bundle(folder / "served.tar", files)
    return (folder / "served.tar").read_bytes()


def main() -> int:
    lines = SCRIPT["lines"]
    members = {
        "script.json": json.dumps(SCRIPT).encode(),
        "mix.wav": tone_wav([(0.0, SECONDS)], 110.0),
        "dialogue.A.wav": tone_wav([(ln["start"], ln["end"]) for ln in lines if ln["speaker"] == "A"], 220.0),
        "dialogue.B.wav": tone_wav([(ln["start"], ln["end"]) for ln in lines if ln["speaker"] == "B"], 330.0),
        "video.mp4": b"a stand-in for the picture: this example never opens it",
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        inputs, outputs, staging = root / "in", root / "out", root / "staging"
        for folder in (inputs, outputs, staging):
            folder.mkdir()
        canonical = validator_bundle(members, staging)
        data = canonical if canonical is not None else plain_bundle(members)
        name = hashlib.sha256(data).hexdigest()
        (inputs / name).write_bytes(data)
        env = {**os.environ, "CONTENDER_APP_DIR": str(HERE), "PYTHON": sys.executable}
        subprocess.run(["/bin/sh", str(HERE / "run.sh"), str(inputs), str(outputs)], check=True, env=env)

        assert [p.name for p in outputs.iterdir()] == [name], "exactly one output, under the item's name"
        out = outputs / name
        with wave.open(str(out), "rb") as track:
            channels, rate, frames = track.getnchannels(), track.getframerate(), track.getnframes()
            samples = track.readframes(frames)
        assert channels == 1, channels
        assert rate == 48_000, f"the validator reads 48 kHz only, the track is at {rate} Hz"
        length = frames / rate
        assert abs(length - SECONDS) < 0.001, f"the track is {length} s, the clip {SECONDS} s"
        assert not any(samples), "the example writes silence"
        print(f"contract ok: one track of {length:.3f} s for a clip of {SECONDS:.3f} s ({rate} Hz, mono)")
        print("the example is silent: it scores 0 until voice_track() says the lines")

        if canonical is None:
            print("validator readers skipped (run from the VidAIO repository to use them)")
            return 0
        from vidaio.scoring.dubbing_audio import voice_info, wav_info
        from vidaio.scoring.dubbing_item import bundle_clip_seconds, read_script

        script = read_script(inputs / name)
        assert script.language == "es" and len(script.lines) == 3
        assert bundle_clip_seconds(inputs / name) == SECONDS
        assert wav_info(out).seconds == SECONDS
        voice_info(out)  # a form the validator reads (else VoiceFormatError says why)
        print("the item was in the form the evaluator mounts, and the validator reads the track")
    return 0


if __name__ == "__main__":
    sys.exit(main())
