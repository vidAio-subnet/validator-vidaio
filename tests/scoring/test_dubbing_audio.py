"""The forms a voice track may have, how each is read, and the recipe as data.

What an entry returns is 48 kHz PCM in a WAV file or FLAC, one or two channels: the forms
whose samples are the same numbers on every machine. Tests marked for ffmpeg use the local
one for the FLAC decode and for an item's own stems.
"""

from __future__ import annotations

import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vidaio.scoring.dubbing_audio import (
    AUDIO_DEMUXERS,
    AUDIO_RATE,
    FLAC_BITS,
    VOICE_CLIP,
    WAV_FLOAT_BITS,
    WAV_PCM_BITS,
    AudioFormatError,
    NonFiniteAudioError,
    VoiceFormatError,
    canonical_voice,
    decode_plan,
    decoded_bytes_bound,
    downmix,
    flac_decode_plan,
    read_float_wav,
    read_wav_samples,
    voice_info,
    voice_track_recipe,
    voice_track_recipe_digest,
    wav_info,
    write_float_wav,
)

FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")


def tone(seconds: float = 1.0, *, rate: int = AUDIO_RATE, level: float = 0.25, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(round(seconds * rate))) / rate
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def write_pcm_wav(path: Path, samples: np.ndarray, *, bits: int, rate: int = AUDIO_RATE,
                  extensible: bool = False) -> Path:  # fmt: skip
    """An integer PCM WAV from whole-number samples of shape (frames,) or (frames, channels)."""
    data = np.asarray(samples)
    if data.ndim == 1:
        data = data[:, None]
    frames, channels = data.shape
    width = bits // 8
    if bits == 8:
        payload = (data.astype(np.int16) + 128).astype(np.uint8).tobytes()
    elif bits == 16:
        payload = data.astype("<i2").tobytes()
    elif bits == 24:
        whole = data.astype(np.int32).reshape(-1)
        payload = b"".join(int(v).to_bytes(3, "little", signed=True) for v in whole)
    else:
        payload = data.astype("<i4").tobytes()
    block = channels * width
    fmt = struct.pack("<HHIIHH", 0xFFFE if extensible else 1, channels, rate, rate * block, block, bits)
    if extensible:
        # cbSize, valid bits, channel mask, and the PCM subtype GUID
        fmt += struct.pack("<HHI", 22, bits, 0) + struct.pack("<H", 1) + KSDATAFORMAT_TAIL
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(payload))
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body) + len(payload)) + body + payload)
    return path


KSDATAFORMAT_TAIL = bytes.fromhex("000000001000800000aa00389b71")


def flac_header(*, rate: int = AUDIO_RATE, channels: int = 1, bits: int = 16, total: int = 48000) -> bytes:
    """The first bytes of a FLAC file: the marker and a STREAMINFO block (no frames)."""
    packed = (rate << 44) | ((channels - 1) << 41) | ((bits - 1) << 36) | total
    block = struct.pack(">HH", 4096, 4096) + bytes(6) + packed.to_bytes(8, "big") + bytes(16)
    return b"fLaC" + bytes([0x80]) + len(block).to_bytes(3, "big") + block


def _two_fmt(path: Path) -> None:
    write_pcm_wav(path, np.zeros(100, dtype=np.int32), bits=16)
    data = path.read_bytes()
    fmt = data[12:36]  # the first fmt chunk, header and body
    other = fmt[:8] + struct.pack("<HHIIHH", 3, 1, 48000, 192000, 4, 32)
    path.write_bytes(data[:36] + other + data[36:])


def _odd_guid(path: Path) -> None:
    write_pcm_wav(path, np.zeros(100, dtype=np.int32), bits=24, extensible=True)
    data = bytearray(path.read_bytes())
    data[20 + 26 : 20 + 40] = bytes(14)  # the GUID's tail zeroed
    path.write_bytes(bytes(data))


# --- the forms -------------------------------------------------------------------------


def test_a_voice_track_is_48k_pcm_in_wav_or_flac_with_one_or_two_channels(tmp_path):
    assert (WAV_PCM_BITS, WAV_FLOAT_BITS, FLAC_BITS, AUDIO_RATE) == ((16, 24), (32,), (16, 24), 48000)
    whole = (tone() * 20000).astype(np.int32)
    for bits in (16, 24):
        for channels in (1, 2):
            samples = whole if channels == 1 else np.stack([whole, whole], axis=1)
            info = voice_info(write_pcm_wav(tmp_path / f"p{bits}-{channels}.wav", samples, bits=bits))
            assert (info.container, info.rate, info.channels, info.bits, info.is_float) == (
                "wav", 48000, channels, bits, False
            )  # fmt: skip
            assert info.frames == 48000 and info.seconds == 1.0
    # the extensible header some writers use for 24 bits says the same
    assert voice_info(write_pcm_wav(tmp_path / "ext.wav", whole, bits=24, extensible=True)).bits == 24
    write_float_wav(tmp_path / "f.wav", np.stack([tone(), tone()], axis=1))
    info = voice_info(tmp_path / "f.wav")
    assert (info.container, info.bits, info.is_float, info.channels) == ("wav", 32, True, 2)
    # FLAC says what it holds in its first block; a length it does not state is unknown
    (tmp_path / "a.flac").write_bytes(flac_header(bits=24, channels=2, total=96000))
    info = voice_info(tmp_path / "a.flac")
    assert (info.container, info.rate, info.channels, info.bits, info.frames) == ("flac", 48000, 2, 24, 96000)
    (tmp_path / "b.flac").write_bytes(flac_header(total=0))
    assert voice_info(tmp_path / "b.flac").frames is None and voice_info(tmp_path / "b.flac").seconds is None


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda p: write_pcm_wav(p, np.zeros(100, dtype=np.int32), bits=16, rate=44100),
         "the voice track is at 44100 Hz, not 48000 Hz"),
        (lambda p: p.write_bytes(flac_header(rate=44100)), "the voice track is at 44100 Hz, not 48000 Hz"),
        (lambda p: write_pcm_wav(p, np.zeros((100, 3), dtype=np.int32), bits=16),
         "the voice track has 3 channels; one or two are read"),
        (lambda p: p.write_bytes(flac_header(channels=6)), "the voice track has 6 channels; one or two are read"),
        (lambda p: write_pcm_wav(p, np.zeros(100, dtype=np.int32), bits=8), "holds 8-bit integer samples in WAV"),
        (lambda p: write_pcm_wav(p, np.zeros(100, dtype=np.int32), bits=32), "holds 32-bit integer samples in WAV"),
        (lambda p: p.write_bytes(flac_header(bits=20)), "holds 20-bit integer samples in FLAC"),
        (lambda p: p.write_bytes(b"ID3\x03" + bytes(200)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b"\x1aE\xdf\xa3" + bytes(96)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b"OggS" + bytes(200)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(bytes(8) + b"ftypM4A " + bytes(200)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_text("ffconcat version 1.0\nfile dialogue.wav\n"),
         "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b""), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b"fLaC" + bytes(3)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b"fLaC" + bytes([0x84]) + bytes(40)), "the voice track is not a WAV or FLAC file"),
        (lambda p: p.write_bytes(b"RIFF" + bytes(4) + b"WAVE" + b"fmt " + struct.pack("<I", 4) + bytes(4)),
         "the voice track is not a WAV file this track reads"),
        (lambda p: p.write_bytes(b"RIFF" + bytes(4) + b"AVI " + bytes(64)),
         "the voice track is not a WAV file this track reads"),
        # a fmt chunk that claims 4 GiB: refused from its stated size, never read into memory
        (lambda p: p.write_bytes(b"RIFF" + struct.pack("<I", 28) + b"WAVE" + b"fmt " + struct.pack("<I", 0xFFFFFFFF)
                                 + struct.pack("<HHIIHH", 1, 1, 48000, 96000, 2, 16)),
         "the voice track is not a WAV file this track reads"),
        # two fmt chunks: readers disagree on which counts, so none is read
        (lambda p: _two_fmt(p), "the voice track is not a WAV file this track reads"),
        # an extensible header naming a subtype by a GUID that is not PCM's or float's
        (lambda p: _odd_guid(p), "the voice track is not a WAV file this track reads"),
        # more chunks before the samples than any writer makes
        (lambda p: p.write_bytes(b"RIFF" + bytes(4) + b"WAVE" + (b"junk" + bytes(4)) * 100),
         "the voice track is not a WAV file this track reads"),
    ],
)
def test_any_other_form_is_refused_with_one_of_a_few_fixed_reasons(tmp_path, make, reason):
    path = tmp_path / "voice"
    make(path)
    with pytest.raises(VoiceFormatError) as caught:
        voice_info(path)
    assert reason in str(caught.value)
    # the reason names nothing of the machine: no path, the same words everywhere
    assert str(tmp_path) not in str(caught.value)


def test_a_float64_wav_is_not_read(tmp_path):
    data = np.zeros(100, dtype="<f8").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 48000, 48000 * 8, 8, 64)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data))
    (tmp_path / "d.wav").write_bytes(b"RIFF" + struct.pack("<I", len(body) + len(data)) + body + data)
    with pytest.raises(VoiceFormatError, match="64-bit float samples in WAV"):
        voice_info(tmp_path / "d.wav")


# --- the samples -----------------------------------------------------------------------


def test_integer_samples_are_read_over_their_full_scale_exactly(tmp_path):
    whole16 = np.array([0, 1, -1, 16384, -16384, 32767, -32768], dtype=np.int32)
    samples, info = read_wav_samples(write_pcm_wav(tmp_path / "16.wav", whole16, bits=16))
    assert samples.dtype == np.float32 and samples.shape == (7, 1) and info.bits == 16
    assert samples[:, 0].tolist() == [v / 32768.0 for v in whole16.tolist()]
    whole24 = np.array([0, 1, -1, 4194304, -4194304, 8388607, -8388608], dtype=np.int32)
    samples, info = read_wav_samples(write_pcm_wav(tmp_path / "24.wav", whole24, bits=24))
    assert samples[:, 0].tolist() == [v / 8388608.0 for v in whole24.tolist()]
    assert float(samples.min()) == -1.0 and float(samples.max()) < 1.0
    # two channels stay two channels, in file order
    stereo = np.stack([whole16, -whole16.clip(-32767)], axis=1)
    samples, _ = read_wav_samples(write_pcm_wav(tmp_path / "s.wav", stereo, bits=16))
    assert samples.shape == (7, 2) and samples[3].tolist() == [0.5, -0.5]
    # a stem may be at another rate: the samples are read as stored, the header says the rate
    samples, info = read_wav_samples(write_pcm_wav(tmp_path / "44.wav", whole16, bits=16, rate=44100))
    assert info.rate == 44100 and len(samples) == 7


def test_float_samples_are_read_as_stored(tmp_path):
    x = tone(0.1)
    write_float_wav(tmp_path / "f.wav", x)
    samples, info = read_wav_samples(tmp_path / "f.wav")
    assert info.is_float and np.array_equal(samples[:, 0], x)
    # a float file may hold anything: values past full scale and values that are no
    # numbers come back as they are (the recipe deals with them afterwards)
    data = bytearray((tmp_path / "f.wav").read_bytes())
    data[-8:] = np.array([3e38, np.nan], dtype="<f4").tobytes()
    (tmp_path / "wild.wav").write_bytes(bytes(data))
    samples, _ = read_wav_samples(tmp_path / "wild.wav")
    assert samples[-2, 0] == np.float32(3e38) and np.isnan(samples[-1, 0])
    with pytest.raises(AudioFormatError, match="8-bit integer"):
        read_wav_samples(write_pcm_wav(tmp_path / "8.wav", np.zeros(10, dtype=np.int32), bits=8))


def test_the_samples_are_made_safe_before_they_are_averaged():
    wild = np.array([[3e38, 3e38], [-3e38, 0.5], [0.25, 0.75]], dtype=np.float32)
    mono = canonical_voice(wild)
    assert mono.dtype == np.float32 and mono.tolist() == [1.0, -0.25, 0.5]
    assert VOICE_CLIP == 1.0
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(NonFiniteAudioError):
            canonical_voice(np.array([0.1, bad, 0.2], dtype=np.float32))
    # one channel in, the same samples out
    assert np.array_equal(canonical_voice(tone(0.01)), tone(0.01))


def test_the_downmix_is_the_average_the_measurement_tool_reads():
    left, right = tone(0.05, hz=220.0), tone(0.05, hz=330.0)
    stereo = np.stack([left, right], axis=1)
    assert np.array_equal(downmix(stereo), stereo.mean(axis=1).astype(np.float32))
    assert np.array_equal(downmix(left), left)


def test_float_wav_round_trips_and_its_bytes_depend_on_the_samples_only(tmp_path):
    x = np.stack([tone(0.2), tone(0.2, hz=330.0)], axis=1)
    write_float_wav(tmp_path / "a.wav", x)
    write_float_wav(tmp_path / "b.wav", x)
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()
    back, rate = read_float_wav(tmp_path / "a.wav")
    assert rate == 48000 and np.array_equal(back, x)
    info = wav_info(tmp_path / "a.wav")
    assert (info.rate, info.channels, info.bits, info.is_float, info.frames) == (48000, 2, 32, True, 9600)
    with pytest.raises(AudioFormatError, match="not all finite"):
        write_float_wav(tmp_path / "bad.wav", np.array([0.0, np.nan], dtype=np.float32))


# --- the recipe as data ----------------------------------------------------------------


def test_the_recipe_states_the_forms_and_resamples_nothing():
    recipe = voice_track_recipe()
    assert recipe["forms"] == {"wav": {"pcm_bits": [16, 24], "float_bits": [32]}, "flac": {"bits": [16, 24]}}
    assert (recipe["rate"], recipe["max_channels"], recipe["resampling"]) == (48000, 2, "none")
    assert recipe["non_finite_samples"] == "refused" and recipe["clip"] == [-1.0, 1.0]
    assert recipe["downmix"] == "mean" and recipe["samples"] == "f32le"
    plan = recipe["flac"]
    # FLAC in, PCM of the same size out, local files only, no rate anywhere in the plan
    assert plan[plan.index("-format_whitelist") + 1] == "flac" and plan[plan.index("-f") + 1] == "flac"
    assert plan[plan.index("-protocol_whitelist") + 1] == "file"
    assert plan[plan.index("-c:a") + 1] == "pcm_s{bits}le" and "-ar" not in plan and "-ac" not in plan
    assert plan[plan.index("-map") + 1] == "0:a:0" and plan[plan.index("-t") + 1] == "{limit}"
    # one digest whatever the item
    assert voice_track_recipe_digest() == voice_track_recipe_digest() and len(voice_track_recipe_digest()) == 64


def test_the_flac_plan_keeps_the_sample_size():
    plan = flac_decode_plan("in.flac", "out.wav", bits=24, max_seconds=36.0)
    assert plan[0] == "ffmpeg" and plan[plan.index("-i") + 1] == "in.flac" and plan[-1] == "out.wav"
    assert plan[plan.index("-c:a") + 1] == "pcm_s24le" and plan[plan.index("-t") + 1] == "36.000"
    short = flac_decode_plan("a", "b", bits=16, max_seconds=1.0)
    assert short[short.index("-t") + 1] == "1.000" and short[short.index("-c:a") + 1] == "pcm_s16le"
    for bad in (8, 20, 32):
        with pytest.raises(ValueError):
            flac_decode_plan("a", "b", bits=bad, max_seconds=1.0)
    with pytest.raises(ValueError):
        flac_decode_plan("a", "b", bits=16, max_seconds=0)


def test_the_stem_plan_reads_wav_files_only():
    # an item's own stems are WAV files; nothing that could name another file is read
    assert AUDIO_DEMUXERS == ("wav",)
    plan = decode_plan("stem.wav", "out.wav", max_seconds=7.0)
    assert plan[plan.index("-format_whitelist") + 1] == "wav"
    assert plan[plan.index("-ar") + 1] == "48000" and plan[plan.index("-c:a") + 1] == "pcm_f32le"
    assert "-ac" not in plan  # channels are kept: the average is taken afterwards
    assert decoded_bytes_bound(10.0) >= 10 * 48000 * 2 * 4


# --- with ffmpeg -----------------------------------------------------------------------


def _ffmpeg(*args: str) -> None:
    subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", *args], check=True, capture_output=True, timeout=60)


def _run(plan: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([FFMPEG, *plan[1:]], capture_output=True, timeout=60)


@requires_ffmpeg
@pytest.mark.parametrize("bits", [16, 24])
def test_flac_decodes_to_the_very_samples_it_was_made_from(tmp_path, bits):
    scale = 1 << (bits - 1)
    whole = (np.stack([tone(0.5), tone(0.5, hz=330.0)], axis=1) * (scale - 1)).astype(np.int32)
    wav = write_pcm_wav(tmp_path / "in.wav", whole, bits=bits)
    _ffmpeg("-i", str(wav), "-c:a", "flac", str(tmp_path / "in.flac"))
    info = voice_info(tmp_path / "in.flac")
    assert (info.container, info.bits, info.channels, info.frames) == ("flac", bits, 2, 24000)
    done = _run(flac_decode_plan(str(tmp_path / "in.flac"), str(tmp_path / "out.wav"), bits=bits, max_seconds=5.0))
    assert done.returncode == 0, done.stderr
    decoded, header = read_wav_samples(tmp_path / "out.wav")
    direct, _ = read_wav_samples(wav)
    assert (header.rate, header.bits, header.channels) == (48000, bits, 2)
    assert np.array_equal(decoded, direct)  # lossless: not close, the same
    # and twice the same bytes
    _run(flac_decode_plan(str(tmp_path / "in.flac"), str(tmp_path / "again.wav"), bits=bits, max_seconds=5.0))
    assert (tmp_path / "again.wav").read_bytes() == (tmp_path / "out.wav").read_bytes()


@requires_ffmpeg
def test_the_flac_plan_reads_flac_and_nothing_else(tmp_path):
    wav = write_pcm_wav(tmp_path / "in.wav", (tone(0.2) * 20000).astype(np.int32), bits=16)
    # a WAV file handed to the FLAC plan, a playlist that names another file, garbage
    (tmp_path / "list.txt").write_text(f"ffconcat version 1.0\nfile '{wav}'\n")
    (tmp_path / "junk").write_bytes(b"\x00\x01\x02 junk" * 100)
    for source in (wav, tmp_path / "list.txt", tmp_path / "junk"):
        done = _run(flac_decode_plan(str(source), str(tmp_path / "o.wav"), bits=16, max_seconds=5.0))
        assert done.returncode != 0, source
    # the limit stops a decode
    long = write_pcm_wav(tmp_path / "long.wav", (tone(3.0) * 20000).astype(np.int32), bits=16)
    _ffmpeg("-i", str(long), "-c:a", "flac", str(tmp_path / "long.flac"))
    done = _run(flac_decode_plan(str(tmp_path / "long.flac"), str(tmp_path / "cut.wav"), bits=16, max_seconds=1.0))
    assert done.returncode == 0 and wav_info(tmp_path / "cut.wav").seconds == pytest.approx(1.0, abs=0.1)


@requires_ffmpeg
def test_a_stem_is_resampled_with_its_channels_kept(tmp_path):
    left, right = tone(1.0, rate=44100), tone(1.0, rate=44100, hz=330.0)
    write_float_wav(tmp_path / "stem.wav", np.stack([left, right], axis=1), 44100)
    for name in ("a.wav", "b.wav"):
        done = _run(decode_plan(str(tmp_path / "stem.wav"), str(tmp_path / name), max_seconds=5.0))
        assert done.returncode == 0, done.stderr
    assert (tmp_path / "a.wav").read_bytes() == (tmp_path / "b.wav").read_bytes()
    samples, rate = read_float_wav(tmp_path / "a.wav")
    assert rate == 48000 and samples.shape == (48000, 2)
    # a 48 kHz stem comes through as it was
    write_float_wav(tmp_path / "same.wav", tone(0.5))
    _run(decode_plan(str(tmp_path / "same.wav"), str(tmp_path / "c.wav"), max_seconds=5.0))
    assert np.array_equal(read_float_wav(tmp_path / "c.wav")[0][:, 0], tone(0.5))
    # ffmpeg's own mono would not be the average: on float samples it adds a stereo pair
    # with sqrt(1/2) each, 3 dB over it. The stem plan never asks for it.
    done = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-y", "-i", str(tmp_path / "stem.wav"), "-ac", "1",
                           "-ar", "48000", "-c:a", "pcm_f32le", str(tmp_path / "mono.wav")], capture_output=True)  # fmt: skip
    if done.returncode == 0:
        folded = read_float_wav(tmp_path / "mono.wav")[0][:, 0]
        average = downmix(samples)
        assert float(np.sqrt(np.mean(folded**2))) > 1.2 * float(np.sqrt(np.mean(average**2)))
    # anything that is not a WAV file is not a stem
    (tmp_path / "list.txt").write_text(f"ffconcat version 1.0\nfile '{tmp_path / 'stem.wav'}'\n")
    assert _run(decode_plan(str(tmp_path / "list.txt"), str(tmp_path / "x.wav"), max_seconds=5.0)).returncode != 0
