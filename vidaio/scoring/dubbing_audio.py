"""Canonical audio for the dubbing track: what a voice track may be, and how it is read.

An entry returns its voice track as **48 kHz PCM in a WAV file (16-bit, 24-bit or 32-bit
float) or as FLAC (16 or 24 bits), one or two channels**. Nothing else is read. These are
the forms whose samples are the same numbers on every machine: no resampling and no
lossy codec stands between the file and the measurement, so nothing depends on which
vector code a CPU runs. A file in any other form is the entry's failure.

The recipe that turns the file into the canonical voice track (mono, 48 000 Hz, 32-bit
float), stated as data by :func:`voice_track_recipe` and bound by digest into the
measurement runtime a competition commits to:

1. **The form** (:func:`voice_info`), from the file's own header, read by this module and
   by no other program: WAV or FLAC, 48 kHz, one or two channels, a sample size above.
2. **The samples.** A WAV file's samples are read as they are (:func:`read_wav_samples`:
   integers divided by their full scale, floats taken as given). A FLAC file is decoded
   by the pinned ffmpeg to PCM of its own sample size (:func:`flac_decode_plan`; FLAC is
   lossless, the decode is integer arithmetic) and then read the same way. Time is
   counted in samples: neither form carries a time stamp that could move the sound.
3. A track with a sample that is not a finite number is refused (the entry's failure).
4. Every sample is clipped to the range -1 to 1 (a float file may hold anything, and one
   sample of 3e38 would otherwise overflow every sum after it).
5. The channels are averaged sample by sample (:func:`downmix`), which is what the
   measurement tool's own reader does with a stereo file.

Steps 3 to 5 are :func:`canonical_voice`.

An item's own stems are WAV files as well. The finished mix reads them at 48 kHz
(:func:`decode_plan` resamples a stem recorded at another rate with the pinned ffmpeg;
that resampling is the one place left where two CPUs may differ in the last bit, and it
touches the mix only, never a score).

This module holds the forms, the readers and the plans only. Running ffmpeg, the size
bound and the split between an entry's failure and the validator's are the scoring
worker's (:mod:`vidaio.scoring_worker.dubbing_pipeline`).
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from vidaio.scoring.canonicalize import INPUT_TOKEN, OUTPUT_TOKEN

if TYPE_CHECKING:  # numpy is imported where samples are touched, never to build a plan
    import numpy as np

__all__ = [
    "AUDIO_DEMUXERS",
    "AUDIO_INPUT_ARGS",
    "AUDIO_RATE",
    "FLAC_BITS",
    "MAX_AUDIO_CHANNELS",
    "VOICE_CLIP",
    "WAV_FLOAT_BITS",
    "WAV_PCM_BITS",
    "AudioFormatError",
    "NonFiniteAudioError",
    "VoiceFormatError",
    "VoiceInfo",
    "WavInfo",
    "canonical_voice",
    "decode_plan",
    "decoded_bytes_bound",
    "downmix",
    "flac_decode_plan",
    "read_float_wav",
    "read_wav_samples",
    "voice_info",
    "voice_track_recipe",
    "voice_track_recipe_digest",
    "wav_info",
    "wav_info_of",
    "write_float_wav",
]

#: Sample rate of every canonical sound of the track.
AUDIO_RATE = 48_000

#: A voice track has one channel or two; one with more is refused (it is one voice, and
#: the decode's size bound is made for this many).
MAX_AUDIO_CHANNELS = 2

#: The sample sizes a voice track may have: integer PCM in WAV, float in WAV, FLAC.
WAV_PCM_BITS: tuple[int, ...] = (16, 24)
WAV_FLOAT_BITS: tuple[int, ...] = (32,)
FLAC_BITS: tuple[int, ...] = (16, 24)

#: What the stem decode reads: WAV files only. A stem is the validator's own file, and
#: no container that could make ffmpeg open another file is ever read.
AUDIO_DEMUXERS: tuple[str, ...] = ("wav",)

#: In front of the input of every decode: local files only, the containers above only.
AUDIO_INPUT_ARGS: tuple[str, ...] = (
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    ",".join(AUDIO_DEMUXERS),
)

#: Stands for the length limit when the recipe is digested (it differs per item).
LIMIT_TOKEN = "{limit}"

#: Every sample of a voice track is clipped to this magnitude before anything else.
VOICE_CLIP = 1.0

_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
#: The tail every KSDATAFORMAT subtype GUID of a plain WAVE format shares; an
#: extensible fmt chunk names PCM or IEEE float as the two bytes of the tag followed by
#: two zero bytes and this, and nothing else is read as either.
_KSDATAFORMAT_TAIL = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
#: A fmt chunk holds at most this much that is read (the extensible form is 40 bytes);
#: a larger stated size is skipped past, never read into memory.
_FMT_READ_BYTES = 40
_FMT_MAX_BYTES = 1024
#: The chunks a WAV file may have before its samples (fmt, fact, LIST and the like):
#: walking more is refused, so no file costs more than this to read the header of.
_MAX_WAV_CHUNKS = 64


class AudioFormatError(ValueError):
    """A file that is not a WAV this module reads, or samples that cannot be written."""


class NonFiniteAudioError(ValueError):
    """Samples that are not all finite numbers (a NaN or an infinity among them)."""


class VoiceFormatError(ValueError):
    """A voice track that is not in one of the forms this track reads. The message is
    one of a fixed few, so the same file gives the same reason everywhere."""


@dataclass(frozen=True)
class VoiceInfo:
    """What a voice track's own header says it holds."""

    container: str  # "wav" or "flac"
    rate: int
    channels: int
    bits: int
    is_float: bool
    #: frames the header states; ``None`` when a FLAC file does not say
    frames: int | None

    @property
    def seconds(self) -> float | None:
        return None if self.frames is None else self.frames / self.rate


#: FLAC metadata a voice track may carry beside STREAMINFO: PADDING and SEEKTABLE of any
#: size (a decoder skips them), and at most this much of every other kind together
#: (VORBIS_COMMENT, PICTURE, CUESHEET, APPLICATION): a decoder parses those, and a few
#: MiB of comments take ffmpeg tens of seconds, so whether a track scores would follow
#: the machine. A track carrying more is refused as the entry's (``VOICE_TRACK_FORMAT``)
#: before anything is decoded.
FLAC_OTHER_METADATA_MAX_BYTES = 16 * 1024
_FLAC_MAX_METADATA_BLOCKS = 64
_FLAC_PADDING, _FLAC_SEEKTABLE = 1, 3


def _flac_info(handle: BinaryIO) -> VoiceInfo:
    """A FLAC file's STREAMINFO block (the first block after the ``fLaC`` marker), with
    the rest of its metadata walked and held to what a voice track may carry."""
    handle.seek(0, 2)
    size = handle.tell()
    handle.seek(4)
    header = handle.read(4)
    block = handle.read(34)
    if len(header) < 4 or (header[0] & 0x7F) != 0 or len(block) < 34:
        raise VoiceFormatError("the voice track is not a WAV or FLAC file")
    packed = int.from_bytes(block[10:18], "big")
    rate = packed >> 44
    channels = ((packed >> 41) & 0x7) + 1
    bits = ((packed >> 36) & 0x1F) + 1
    total = packed & ((1 << 36) - 1)
    last = bool(header[0] & 0x80)
    position = 4 + 4 + int.from_bytes(header[1:4], "big")
    other = 0
    for _block in range(_FLAC_MAX_METADATA_BLOCKS):
        if last:
            break
        handle.seek(position)
        head = handle.read(4)
        if len(head) < 4:
            raise VoiceFormatError("the voice track is not a WAV or FLAC file")
        kind, length = head[0] & 0x7F, int.from_bytes(head[1:4], "big")
        if kind == 0 or kind == 127:
            raise VoiceFormatError("the voice track's FLAC metadata is not one stream's")
        position += 4 + length
        if position > size:
            raise VoiceFormatError("the voice track is not a WAV or FLAC file")
        if kind not in (_FLAC_PADDING, _FLAC_SEEKTABLE):
            other += length
            if other > FLAC_OTHER_METADATA_MAX_BYTES:
                raise VoiceFormatError(
                    "the voice track carries more than "
                    f"{FLAC_OTHER_METADATA_MAX_BYTES // 1024} KiB of FLAC tags or pictures"
                )
        last = bool(head[0] & 0x80)
    else:
        if not last:
            raise VoiceFormatError("the voice track's FLAC metadata has too many blocks")
    return VoiceInfo("flac", rate, channels, bits, False, total or None)


def voice_info(path: str | Path) -> VoiceInfo:
    """The form of a voice track, from its header alone: no sample is read and no other
    program is run. Raises :class:`VoiceFormatError` for a file that is neither a WAV
    nor a FLAC file, or is one in a form this track does not read."""
    with open(path, "rb") as handle:
        magic = handle.read(4)
        if magic == b"fLaC":
            info = _flac_info(handle)
        elif magic == b"RIFF":
            try:
                wav = wav_info_of(handle, "the voice track")
            except AudioFormatError as exc:
                raise VoiceFormatError("the voice track is not a WAV file this track reads") from exc
            info = VoiceInfo("wav", wav.rate, wav.channels, wav.bits, wav.is_float, wav.frames)
        else:
            raise VoiceFormatError("the voice track is not a WAV or FLAC file")
    if info.rate != AUDIO_RATE:
        raise VoiceFormatError(f"the voice track is at {info.rate} Hz, not {AUDIO_RATE} Hz")
    if not 1 <= info.channels <= MAX_AUDIO_CHANNELS:
        raise VoiceFormatError(
            f"the voice track has {info.channels} channels; one or two are read"
        )
    allowed = (
        FLAC_BITS if info.container == "flac" else WAV_FLOAT_BITS if info.is_float else WAV_PCM_BITS
    )
    if info.bits not in allowed:
        kind = "float" if info.is_float else "integer"
        raise VoiceFormatError(
            f"the voice track holds {info.bits}-bit {kind} samples in {info.container.upper()}; "
            "16-bit or 24-bit PCM (WAV or FLAC) or 32-bit float (WAV) is read"
        )
    return info


def flac_decode_plan(
    input_path: str, output_path: str, *, bits: int, max_seconds: float
) -> list[str]:
    """The ffmpeg argv that decodes a FLAC file to PCM WAV of the same sample size: no
    resampling, no change of sample format, the first stream only, FLAC input only, and
    no frame whose rate or channels differ from the stream's first (``-reinit_filter 0``
    makes such a frame a failure of the decode, which is then the entry's).

    ``max_seconds`` stops the decode (the header's length is the file's own claim)."""
    if bits not in FLAC_BITS:
        raise ValueError(f"FLAC of {bits} bits is not read")
    if not max_seconds > 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-format_whitelist",
        "flac",
        # a stream whose frames change their rate or channels part way is an error, not
        # something to resample on the fly (which two CPUs may do differently)
        "-reinit_filter",
        "0",
        "-f",
        "flac",
        "-i",
        input_path,
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-t",
        _seconds(max_seconds),
        "-c:a",
        f"pcm_s{bits}le",
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-f",
        "wav",
        output_path,
    ]


def decode_plan(input_path: str, output_path: str, *, max_seconds: float) -> list[str]:
    """The ffmpeg argv that decodes one of an item's own stems (a WAV file at any rate)
    to 48 kHz float WAV, channels kept. Entries' voice tracks never go through it.

    ``max_seconds`` stops the decode: a few bytes of a compressed file can decode to hours
    of sound, so the caller names the longest sound it will accept and treats an output
    that reaches the limit as too long. The plan is built with the portable ``"ffmpeg"``
    as argv[0]; the executing backend puts its pinned binary there.
    """
    if not max_seconds > 0:
        raise ValueError(f"max_seconds must be positive, got {max_seconds!r}")
    return [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        *AUDIO_INPUT_ARGS,
        "-i",
        input_path,
        # the first audio stream only: no picture, subtitles, data or tags
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-t",
        _seconds(max_seconds),
        "-ar",
        str(AUDIO_RATE),
        "-c:a",
        "pcm_f32le",
        # no encoder name or date in the header: the same samples give the same bytes
        "-fflags",
        "+bitexact",
        "-flags:a",
        "+bitexact",
        "-f",
        "wav",
        output_path,
    ]


def _seconds(value: float) -> str:
    return f"{float(value):.3f}"


def voice_track_recipe() -> dict[str, Any]:
    """The whole recipe that turns an entry's file into the canonical voice track, as
    data: the forms that are read, how each is read, and the steps after. One value for
    every item."""
    plan = flac_decode_plan(INPUT_TOKEN, OUTPUT_TOKEN, bits=FLAC_BITS[0], max_seconds=1.0)
    plan[plan.index("-t") + 1] = LIMIT_TOKEN
    plan[plan.index("-c:a") + 1] = "pcm_s{bits}le"
    return {
        "forms": {
            "wav": {"pcm_bits": list(WAV_PCM_BITS), "float_bits": list(WAV_FLOAT_BITS)},
            "flac": {"bits": list(FLAC_BITS)},
        },
        "rate": AUDIO_RATE,
        "max_channels": MAX_AUDIO_CHANNELS,
        "header": "read by the validator's own code",
        "wav": "samples read as stored: integers over their full scale, floats as given",
        "flac": plan,
        "resampling": "none",
        "non_finite_samples": "refused",
        "clip": [-VOICE_CLIP, VOICE_CLIP],
        "downmix": "mean",
        "channels": 1,
        "samples": "f32le",
    }


def voice_track_recipe_digest() -> str:
    """sha256 of :func:`voice_track_recipe` as canonical JSON: recorded in a packet as
    its canonicalization plan and bound by the measurement runtime commitment."""
    text = json.dumps(voice_track_recipe(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def decoded_bytes_bound(max_seconds: float, *, channels: int = MAX_AUDIO_CHANNELS) -> int:
    """The most bytes a decode limited to ``max_seconds`` may write: the bound the worker
    reserves and enforces before ffmpeg starts."""
    frames = int(max_seconds * AUDIO_RATE) + AUDIO_RATE  # a second of slack for rounding
    return frames * channels * 4 + 4096


@dataclass(frozen=True)
class WavInfo:
    """What a WAV file's header says about its samples."""

    rate: int
    channels: int
    #: bits per sample of one channel
    bits: int
    #: True for IEEE float samples, False for integer PCM
    is_float: bool
    frames: int
    data_offset: int
    data_bytes: int

    @property
    def seconds(self) -> float:
        return self.frames / self.rate


def wav_info(path: str | Path) -> WavInfo:
    """Read a WAV header (PCM or float, plain or extensible). No samples are read."""
    with open(path, "rb") as handle:
        return wav_info_of(handle, Path(path).name)


def wav_info_of(handle: BinaryIO, name: str) -> WavInfo:
    """The same from an open, seekable binary file whose position 0 is the WAV's first
    byte (a file, or a window onto a member of a bundle). ``name`` is for messages."""
    handle.seek(0)
    head = handle.read(12)
    if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        raise AudioFormatError(f"{name} is not a RIFF/WAVE file")
    fmt: tuple[int, int, int, bool] | None = None
    for _chunk in range(_MAX_WAV_CHUNKS):
        chunk = handle.read(8)
        if len(chunk) < 8:
            raise AudioFormatError(f"{name} has no data chunk")
        tag_name, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
        if tag_name == b"fmt ":
            if fmt is not None:
                # readers disagree on which of two fmt chunks counts: none is read
                raise AudioFormatError(f"{name} has more than one fmt chunk")
            if not 16 <= size <= _FMT_MAX_BYTES:
                raise AudioFormatError(f"{name} has a fmt chunk of an implausible size")
            body = handle.read(min(size, _FMT_READ_BYTES))
            if len(body) < 16:
                raise AudioFormatError(f"{name} has a short fmt chunk")
            handle.seek(size - len(body), 1)
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == _WAVE_FORMAT_EXTENSIBLE:
                if len(body) < 40:
                    raise AudioFormatError(f"{name} has a short extensible fmt chunk")
                tag = struct.unpack("<H", body[24:26])[0]
                if body[26:40] != _KSDATAFORMAT_TAIL:
                    raise AudioFormatError(
                        f"{name} names a sample format by a GUID that is not PCM or float"
                    )
            if tag not in (_WAVE_FORMAT_PCM, _WAVE_FORMAT_IEEE_FLOAT):
                raise AudioFormatError(
                    f"{name} holds WAVE format {tag:#06x}, not PCM or float samples"
                )
            if channels < 1 or rate < 1 or bits not in (8, 16, 24, 32, 64):
                raise AudioFormatError(f"{name} has an unusable fmt chunk")
            fmt = (rate, channels, bits, tag == _WAVE_FORMAT_IEEE_FLOAT)
            if size & 1:
                handle.seek(1, 1)
        elif tag_name == b"data":
            if fmt is None:
                raise AudioFormatError(f"{name} has data before fmt")
            rate, channels, bits, is_float = fmt
            offset = handle.tell()
            handle.seek(0, 2)
            available = handle.tell() - offset
            # A writer that could not seek back leaves the size at 0 or all ones:
            # the samples then run to the end of the file.
            data_bytes = available if size in (0, 0xFFFFFFFF) else min(size, available)
            frame_bytes = channels * bits // 8
            return WavInfo(
                rate=rate,
                channels=channels,
                bits=bits,
                is_float=is_float,
                frames=data_bytes // frame_bytes,
                data_offset=offset,
                data_bytes=data_bytes - data_bytes % frame_bytes,
            )
        else:
            handle.seek(size + (size & 1), 1)
    raise AudioFormatError(f"{name} has more than {_MAX_WAV_CHUNKS} chunks before its samples")


def read_float_wav(path: str | Path) -> "tuple[np.ndarray, int]":
    """(samples as float32 with shape (frames, channels), sample rate) of a 32-bit float
    WAV: what :func:`decode_plan` and :func:`write_float_wav` write."""
    import numpy as np

    info = wav_info(path)
    if not info.is_float or info.bits != 32:
        raise AudioFormatError(
            f"{Path(path).name} holds {info.bits}-bit "
            f"{'float' if info.is_float else 'integer'} samples, not 32-bit float"
        )
    with open(path, "rb") as handle:
        handle.seek(info.data_offset)
        raw = handle.read(info.data_bytes)
    samples = np.frombuffer(raw, dtype="<f4").reshape(-1, info.channels)
    return samples.astype(np.float32, copy=True), info.rate


def read_wav_samples(path: str | Path) -> "tuple[np.ndarray, WavInfo]":
    """(samples as float32 with shape (frames, channels), header) of a WAV file with
    16-bit or 24-bit PCM or 32-bit float samples, at whatever rate it has. Integers are
    divided by their full scale (32768, 8388608), which is exact in float32; floats are
    taken as stored, so they may be outside -1 to 1 or not finite."""
    import numpy as np

    info = wav_info(path)
    wanted = WAV_FLOAT_BITS if info.is_float else WAV_PCM_BITS
    if info.bits not in wanted:
        raise AudioFormatError(
            f"{Path(path).name} holds {info.bits}-bit "
            f"{'float' if info.is_float else 'integer'} samples"
        )
    with open(path, "rb") as handle:
        handle.seek(info.data_offset)
        raw = handle.read(info.data_bytes)
    if info.is_float:
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    elif info.bits == 16:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    else:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        whole = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        whole = np.where(whole >= 1 << 23, whole - (1 << 24), whole)
        samples = whole.astype(np.float32) / np.float32(8388608.0)
    return samples.reshape(-1, info.channels), info


def write_float_wav(path: str | Path, samples: "np.ndarray", rate: int = AUDIO_RATE) -> None:
    """Write float32 samples, shape (frames,) or (frames, channels), as a 32-bit float
    WAV. The bytes depend on the samples and the rate only."""
    import numpy as np

    data = np.asarray(samples)
    if data.ndim == 1:
        data = data[:, None]
    if data.ndim != 2 or data.shape[1] < 1:
        raise AudioFormatError("samples have the shape (frames,) or (frames, channels)")
    if not np.isfinite(data).all():
        raise AudioFormatError("samples are not all finite")
    frames, channels = data.shape
    payload = np.ascontiguousarray(data, dtype="<f4").tobytes()
    if len(payload) > 0xFFFFFF00:
        raise AudioFormatError("too many samples for one WAV file")
    block = channels * 4  # bytes of one frame
    fmt = struct.pack("<HHIIHHH", _WAVE_FORMAT_IEEE_FLOAT, channels, rate, rate * block, block, 32, 0)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"fact" + struct.pack("<II", 4, frames)
        + b"data" + struct.pack("<I", len(payload))
    )  # fmt: skip
    with open(path, "wb") as handle:
        handle.write(b"RIFF" + struct.pack("<I", len(body) + len(payload)) + body)
        handle.write(payload)
        if len(payload) & 1:
            handle.write(b"\x00")


def downmix(samples: "np.ndarray") -> "np.ndarray":
    """One channel from several: their average, sample by sample, as float32.

    This is the measurement tool's own reading of a file with more than one channel
    (``x.mean(axis=1)`` on float32 samples), so a stereo entry is measured as the tool
    would have read it."""
    import numpy as np

    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 1:
        return np.ascontiguousarray(data)
    return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)


def canonical_voice(samples: "np.ndarray") -> "np.ndarray":
    """Steps 2 to 4 of the recipe on decoded samples, shape (frames, channels): refuse a
    sample that is not finite (:class:`NonFiniteAudioError`), clip to the range
    -:data:`VOICE_CLIP` to :data:`VOICE_CLIP`, average the channels. One channel of
    float32 comes back, every sample finite and within the range."""
    import numpy as np

    data = np.asarray(samples, dtype=np.float32)
    if not np.isfinite(data).all():
        raise NonFiniteAudioError("the samples are not all finite numbers")
    return downmix(np.clip(data, -VOICE_CLIP, VOICE_CLIP))
