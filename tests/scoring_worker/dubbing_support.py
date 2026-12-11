"""Shared helpers of the dubbing worker tests: the stand-in measurement tool with the
model files, lock and requirements it needs to be identified, a voice-track decoder that
needs no ffmpeg, a worker that scores dubbing, items ingested through it, and the files
an entry could send to break a validator. The synthetic sources themselves are in
tests/scoring/dubbing_items.py and are passed on."""

from __future__ import annotations

import hashlib
import re
import shutil
import struct
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np

from tests.scoring.dubbing_items import (  # noqa: F401 - passed on to the worker tests
    CLIP_SECONDS,
    LINES,
    RULES,
    bursts,
    tone,
    write_sources,
    write_voice,
)
from vidaio.scoring.dubbing_audio import AUDIO_RATE, AudioFormatError, wav_info
from vidaio.scoring.dubbing_formula import DubbingRules, rules_json
from vidaio.scoring_worker.dubbing_backend import DubbingMeasureSettings, SubprocessDubbingBackend
from vidaio.scoring_worker.dubbing_ingest import IngestedItem, ingest_item
from vidaio.scoring_worker.dubbing_pipeline import (
    AudioDecodeError,
    AudioDecodeTooLarge,
    DubbingScoring,
)

STAND_IN_DIR = Path(__file__).parent / "stand_in_measure"
#: the local ffmpeg, where there is one: the tests of real files need it
FFMPEG = shutil.which("ffmpeg")
#: The stand-in's model files: a few bytes each, pinned by hash in its models.py.
MODEL_FILES = {
    "huggingface/models--stand-in--whisper/snapshots/"
    "0000000000000000000000000000000000000000/model.bin": b"stand-in whisper weights\n",
    "huggingface/models--stand-in--campplus/snapshots/"
    "2222222222222222222222222222222222222222/campplus.onnx": b"stand-in speaker model\n",
    "torch/checkpoints/utmos.pt": b"stand-in quality model\n",
    "torch/stand-in_utmos_4444444444444444444444444444444444444444/hubconf.py": (
        b"# the code a quality model is loaded with\n"
    ),
}
#: How much of its own lines the stand-in's "original" may fail in these tests.
ORIGINAL_MAX_FAILED_SHARE = 0.0


def _python_line() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def stand_in_package(tmp_path: Path) -> Path:
    """A private copy of the stand-in tool (a test may rewrite its files), with its
    requirements written for the interpreter the test runs in: the stand-in "pins" the
    versions that are really installed, as the tool's own file pins its own."""
    package = tmp_path / "stand_in_measure"
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        STAND_IN_DIR, package, ignore=shutil.ignore_patterns("__pycache__"), dirs_exist_ok=True
    )
    (package / "requirements.txt").write_text(
        f"# The stand-in's pinned packages (Python {_python_line()}).\n"
        f"numpy=={metadata.version('numpy')}\n"
        f"pydantic=={metadata.version('pydantic')}\n"
    )
    return package


def stand_in_models(tmp_path: Path) -> Path:
    """The models folder the stand-in is identified with, laid out as the tool's."""
    root = tmp_path / "models"
    for name, data in MODEL_FILES.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def stand_in_lock(tmp_path: Path) -> Path:
    """A hash-locked requirements file for the environment the test runs in: every
    installed distribution at its installed version (the hashes are made up; what is
    compared is which versions the lock holds)."""
    lines = ["# a lock of the test interpreter's own environment"]
    found: dict[str, str] = {}
    for dist in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", dist.metadata["Name"] or "").lower()
        found[name] = dist.version
    for name, version in sorted(found.items()):
        digest = hashlib.sha256(f"{name}=={version}".encode()).hexdigest()
        lines += [f"{name}=={version} \\", f"    --hash=sha256:{digest}"]
    tmp_path.mkdir(parents=True, exist_ok=True)
    lock = tmp_path / "measure.lock"
    lock.write_text("\n".join(lines) + "\n")
    return lock


def stand_in_backend(tmp_path: Path, **settings: Any) -> SubprocessDubbingBackend:
    """The real subprocess backend, running the stand-in tool."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    return SubprocessDubbingBackend(
        DubbingMeasureSettings(
            python=sys.executable, models=str(stand_in_models(tmp_path)), **settings
        ),
        package_dir=stand_in_package(tmp_path),
        lock_file=stand_in_lock(tmp_path),
        poll_seconds=0.05,
    )


class WavOnlyDecoder:
    """A stand-in for ffmpeg in tests without it: it "decodes" one of an item's stems (a
    48 kHz float WAV) by copying it and fails on everything else, with the real decoder's
    errors. An entry's WAV file never reaches a decoder; FLAC needs the real one."""

    def identity(self) -> dict[str, Any]:
        return {"tool": "test decoder: 48 kHz float WAV, copied"}

    def decode(self, source: str, dest: str, *, max_seconds: float, max_bytes: int) -> None:
        try:
            info = wav_info(source)
        except (AudioFormatError, OSError) as exc:
            raise AudioDecodeError(str(exc)) from exc
        if not info.is_float or info.bits != 32 or info.rate != AUDIO_RATE:
            raise AudioDecodeError("the test decoder reads 48 kHz float WAV only")
        if Path(source).stat().st_size > max_bytes:
            raise AudioDecodeTooLarge("past the size bound")
        shutil.copyfile(source, dest)

    def decode_flac(self, source: str, dest: str, *, bits: int, max_seconds: float, max_bytes: int) -> None:
        raise AudioDecodeError("the test decoder reads no FLAC: use the real ffmpeg for that")


class OtherReading:
    """A machine's tool that measures an item's own original a little differently than
    the item was sealed with (as a CPU the competition was not tried on might): the last
    digit of one value on one line. Everything else is the tool it wraps."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.original_runs = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def measure_original(self, **kwargs: Any) -> dict[str, Any]:
        self.original_runs += 1
        measured = self._inner.measure_original(**kwargs)
        line = measured["original"]["lines"][0]
        line["quality"] = round(line["quality"] + 0.001, 3)
        return measured


# --- a worker that scores dubbing ------------------------------------------------------


def dubbing_scoring(tmp_path: Path, *, decoder: Any | None = None, **settings: Any) -> DubbingScoring:
    """The dubbing pipeline's two parts: the stand-in tool and a decoder."""
    return DubbingScoring(
        measure=stand_in_backend(tmp_path, **settings),
        decoder=decoder if decoder is not None else WavOnlyDecoder(),
    )


def dubbing_backends(tmp_path: Path, *, decoder: Any | None = None, **settings: Any):
    """Fake backends for every other track (never called on a dubbing request) plus the
    real dubbing pipeline on the stand-in tool."""
    from tests.scoring_worker.conftest import RoleKeyedBackend
    from vidaio.scoring_worker import ScoringBackends

    fake = RoleKeyedBackend()
    return ScoringBackends(
        probe=fake,
        vmaf_primary=fake,
        vmaf_secondary=fake,
        pieapp=fake.pieapp,
        perceptual=fake,
        canonicalizer=None,
        versions=fake.versions(),
        dubbing=dubbing_scoring(tmp_path, decoder=decoder, **settings),
    )


def ingest(
    tmp_path: Path,
    scoring: DubbingScoring,
    *,
    rules: DubbingRules = RULES,
    keep_original_nonverbal: bool = True,
    original_max_failed_share: float = ORIGINAL_MAX_FAILED_SHARE,
    **shape: Any,
) -> IngestedItem:
    """A synthetic item through the real ingest: checked, its original measured by the
    stand-in under ``scoring``'s runtime, its bundles built."""
    sources = write_sources(tmp_path, **shape)
    return ingest_item(
        **sources,
        out_dir=tmp_path / f"{sources['name']}-bundles",
        scoring=scoring,
        rules=rules,
        keep_original_nonverbal=keep_original_nonverbal,
        original_max_failed_share=original_max_failed_share,
    )


def score_params(backends: Any, *, language: str = "es", rules: DubbingRules = RULES) -> dict[str, str]:
    """What the scoring client sends for one item of a competition anchored with these
    rules and this worker's measurement runtime."""
    return {
        "language": language,
        "rules": rules_json(rules),
        "measure_runtime": backends.dubbing.runtime_commitment(),
    }


def sha256_of(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- files an entry could send ---------------------------------------------------------


def flac_bytes(*, rate: int = 48000, channels: int = 1, bits: int = 16, total: int = 6 * 48000) -> bytes:
    """The start of a FLAC file: enough for its form to be read (no frames follow)."""
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | total
    block = struct.pack(">HH", 4096, 4096) + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(block).to_bytes(3, "big") + block


def pcm16_wav(path: Path, samples: np.ndarray) -> Path:
    whole = np.round(np.asarray(samples, dtype=np.float64) * 32767).astype("<i2")
    payload = whole.tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(payload))
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body) + len(payload)) + body + payload)
    return path


def encode(source: Path, dest: Path, *args: str) -> Path | None:
    made = subprocess.run(
        [FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(source), *args, str(dest)],
        capture_output=True, timeout=60,
    )  # fmt: skip
    return dest if made.returncode == 0 else None


def flac_blocks(data: bytes) -> tuple[list[list], bytes]:
    """A FLAC file's metadata blocks ([type, body], ...) and its frames."""
    position, blocks = 4, []
    while True:
        head = data[position]
        length = int.from_bytes(data[position + 1 : position + 4], "big")
        blocks.append([head & 0x7F, data[position + 4 : position + 4 + length]])
        position += 4 + length
        if head & 0x80:
            return blocks, data[position:]


def flac_assemble(blocks: list[list], frames: bytes) -> bytes:
    out = b"fLaC"
    for n, (kind, body) in enumerate(blocks):
        out += bytes([(0x80 if n == len(blocks) - 1 else 0) | kind]) + len(body).to_bytes(3, "big") + body
    return out + frames


def flac_with_comments(data: bytes, count: int) -> bytes:
    """The FLAC file with a VORBIS_COMMENT block of ``count`` distinct tags."""
    blocks, frames = flac_blocks(data)
    comments = [b"k%07d=v" % n for n in range(count)]
    body = struct.pack("<I", 1) + b"x" + struct.pack("<I", count) + b"".join(
        struct.pack("<I", len(c)) + c for c in comments
    )
    return flac_assemble([blocks[0], [4, body], *[b for b in blocks[1:] if b[0] != 4]], frames)


def flac_spliced(first: bytes, *more: bytes) -> bytes:
    """The frames of several FLAC files behind the first one's metadata, with the stated
    length and checksum cleared (a stream whose frames change part way)."""
    blocks, frames = flac_blocks(first)
    info = bytearray(blocks[0][1])
    packed = int.from_bytes(info[10:18], "big") & ~((1 << 36) - 1)
    info[10:18] = packed.to_bytes(8, "big")
    info[18:34] = bytes(16)
    info[4:10] = bytes(6)
    blocks[0][1] = bytes(info)
    for other in more:
        frames += flac_blocks(other)[1]
    return flac_assemble([b for b in blocks if b[0] != 1], frames)


def hostile_files(tmp: Path) -> dict[str, tuple[Path, set[str]]]:
    """Files an entry could send, each with the outcomes that are acceptable for it: a
    reason code of the entry's own, or "scored". Never a refusal of the request. The
    files made from a real FLAC file are there when the local ffmpeg can encode one."""
    tmp.mkdir(parents=True, exist_ok=True)
    good_wav = pcm16_wav(tmp / "good.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    files: dict[str, tuple[Path, set[str]]] = {}

    def add(name: str, content: bytes, *outcomes: str) -> None:
        path = tmp / name
        path.write_bytes(content)
        files[name] = (path, set(outcomes))

    undecodable = ("VOICE_TRACK_UNDECODABLE", "VOICE_TRACK_EMPTY", "scored")
    flac = encode(good_wav, tmp / "good.flac", "-c:a", "flac") if FFMPEG else None
    if flac is not None:
        data = flac.read_bytes()
        # a FLAC file cut short, at every kind of place
        for cut in (38, 42, 100, 300, len(data) // 2, len(data) - 7):
            add(f"flac-cut-{cut}", data[:cut], *undecodable, "VOICE_TRACK_FORMAT")
        # its frames overwritten, and its header claiming a long life
        broken = bytearray(data)
        broken[len(data) // 3 : len(data) // 3 + 4000] = bytes(4000)
        add("flac-zeroed-frames", bytes(broken), *undecodable)
        flipped = bytearray(data)
        for position in range(200, len(flipped), 997):
            flipped[position] ^= 0xFF
        add("flac-flipped-bytes", bytes(flipped), *undecodable)
        add("flac-claims-ten-minutes", flac_bytes(total=48000 * 600) + data[42:], "VOICE_TRACK_TOO_LONG")
        # thousands of tags (a decoder parses every one: slow, and slower on a slow machine)
        add("flac-heavy-tags", flac_with_comments(data, 20000), "VOICE_TRACK_FORMAT")
        # frames that change their rate part way (a decoder would resample them silently)
        at_44 = encode(good_wav, tmp / "at44.flac", "-c:a", "flac", "-ar", "44100")
        if at_44 is not None:
            add("flac-rate-switch", flac_spliced(data, at_44.read_bytes()), "VOICE_TRACK_UNDECODABLE")
    add("flac-header-only", flac_bytes(), *undecodable)
    add("flac-unknown-length-junk", flac_bytes(total=0) + bytes(5000), *undecodable)
    # other containers, cut and whole: never decoded at all
    add("matroska-cut-at-100", b"\x1aE\xdf\xa3" + bytes(96), "VOICE_TRACK_FORMAT")
    stts = bytes(4) + b"ftypM4A " + bytes(8) + b"stts" + (0x3FFFFFFF).to_bytes(4, "big") + bytes(700)
    add("mp4-with-a-huge-table", stts, "VOICE_TRACK_FORMAT")
    add("id3-tag-killed", b"ID3\x03\x00\x00\x00\x00\x00\x20APIC" + b"killed\x00" + bytes(4096), "VOICE_TRACK_FORMAT")
    add("playlist", b"ffconcat version 1.0\nfile dialogue.wav\n", "VOICE_TRACK_FORMAT")
    add("hls", b"#EXTM3U\n#EXTINF:2,\ndialogue.wav\n#EXT-X-ENDLIST\n", "VOICE_TRACK_FORMAT")
    add("empty", b"", "VOICE_TRACK_FORMAT")
    add("garbage", bytes(range(256)) * 20, "VOICE_TRACK_FORMAT")
    # WAV files that are not what they say
    wav = good_wav.read_bytes()
    add("wav-cut-short", wav[: len(wav) // 2], "scored")  # a shorter track: the rules see its length
    add("wav-header-only", wav[:44], "VOICE_TRACK_EMPTY")
    add("wav-cut-in-the-header", wav[:20], "VOICE_TRACK_FORMAT")
    add("wav-claims-4-gigabytes", wav[:40] + (0xFFFFFFF0).to_bytes(4, "little") + wav[44:], "scored")
    add("wav-three-channels", wav[:22] + (3).to_bytes(2, "little") + wav[24:], "VOICE_TRACK_FORMAT")
    add("wav-8-bits", wav[:34] + (8).to_bytes(2, "little") + wav[36:], "VOICE_TRACK_FORMAT")
    add("wav-44100", wav[:24] + (44100).to_bytes(4, "little") + wav[28:], "VOICE_TRACK_FORMAT")
    # 36 bytes whose fmt chunk claims 4 GiB (read into memory, it stopped a worker)
    add("wav-fmt-4-gib", b"RIFF" + (28).to_bytes(4, "little") + b"WAVE" + b"fmt " + (0xFFFFFFFF).to_bytes(4, "little")
        + struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16), "VOICE_TRACK_FORMAT")
    # two fmt chunks: the parser and ffmpeg would each take another
    two = wav[:36] + wav[12:20] + struct.pack("<HHIIHH", 3, 1, 48000, 192000, 4, 32) + wav[36:]
    add("wav-two-fmt", two, "VOICE_TRACK_FORMAT")
    return files
