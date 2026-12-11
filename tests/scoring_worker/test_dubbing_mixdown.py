"""The finished mix from files: the item's scoring bundle and an entry's output in, one
WAV and its record out, the same bytes every time."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests.scoring.dubbing_items import (
    ORIGINAL_HZ,
    make_item,
    placeholder_handed_back,
    placeholder_original,
)
from tests.scoring.dubbing_items import bursts as _bursts
from tests.scoring_worker.dubbing_support import (
    CLIP_SECONDS,
    LINES,
    WavOnlyDecoder,
    sha256_of,
    tone,
    write_voice,
)
from vidaio.scoring.dubbing_audio import read_float_wav, wav_info, write_float_wav
from vidaio.scoring.dubbing_item import build_item_bundles, member_digests
from vidaio.scoring.dubbing_mix import CEILING_DB, MAX_VOICE_GAIN_DB
from vidaio.scoring_worker.dubbing_mixdown import MixdownError, render_mix
from vidaio.scoring_worker.dubbing_pipeline import FfmpegAudioDecoder

def bursts(lines, **kwargs):
    """Tones at the pitch of the synthetic items' actors: the loudness match is then a
    matter of level alone, which is what these tests reason about."""
    return _bursts(lines, **{"hz": ORIGINAL_HZ, **kwargs})


FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")
CEILING = 10 ** (CEILING_DB / 20)


def _render(tmp: Path, item, voice: Path, name: str = "mix", decoder=None, keep: bool = True, **more):
    return render_mix(
        decoder=decoder or WavOnlyDecoder(),
        scoring_bundle=item.scoring_path,
        entry_output=voice,
        dest=tmp / f"{name}.wav",
        keep_original_nonverbal=keep,
        work_dir=tmp / f"{name}-work",
        **more,
    )


def _raw_float_wav(path: Path, samples: np.ndarray) -> Path:
    """A float WAV with whatever samples are given (the writer refuses what is not finite)."""
    write_float_wav(path, np.zeros_like(samples))
    data = bytearray(path.read_bytes())
    payload = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    data[-len(payload) :] = payload
    path.write_bytes(bytes(data))
    return path


def test_the_mix_is_made_from_the_scoring_bundle_and_the_entrys_file(tmp_path):
    item = make_item(tmp_path, rate=48000)
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.05))
    record = _render(tmp_path, item, voice)
    facts = record["facts"]
    info = wav_info(tmp_path / "mix.wav")
    assert (info.rate, info.channels, info.is_float, info.seconds) == (48000, 1, True, CLIP_SECONDS)
    # the entry spoke at a quarter of the actors' level: one gain brings it to theirs
    assert facts["voice_gain_db"] == pytest.approx(12.04, abs=0.05) and not facts["voice_gain_capped"]
    assert (facts["kept_lines"], facts["channels"], facts["seconds"]) == (1, 1, CLIP_SECONDS)
    assert json.loads((tmp_path / "mix.wav.json").read_text()) == record
    mix = read_float_wav(tmp_path / "mix.wav")[0][:, 0]
    assert np.abs(mix).max() <= CEILING + 1e-6
    # the wordless line (3.2 to 3.7 s) holds the actor's sound although the entry was silent
    cry = mix[int(3.3 * 48000) : int(3.6 * 48000)]
    stem_only = tone(CLIP_SECONDS, rate=48000, level=0.1, hz=110.0)[int(3.3 * 48000) : int(3.6 * 48000)]
    assert np.abs(cry - stem_only).max() > 0.1
    # and twice the same bytes, record included
    _render(tmp_path, item, voice, "again")
    assert (tmp_path / "again.wav").read_bytes() == (tmp_path / "mix.wav").read_bytes()
    assert (tmp_path / "again.wav.json").read_bytes() == (tmp_path / "mix.wav.json").read_bytes()
    # without the manifest's value the entry's own silence stays there
    off = _render(tmp_path, item, voice, "off", keep=False)
    assert off["facts"]["kept_lines"] == 0 and off["keep_original_nonverbal"] is False
    kept_off = read_float_wav(tmp_path / "off.wav")[0][int(3.3 * 48000) : int(3.6 * 48000), 0]
    assert np.allclose(kept_off, stem_only, atol=1e-6)


def test_the_record_binds_the_mix_to_what_it_was_made_from(tmp_path):
    item = make_item(tmp_path, rate=48000)
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    record = _render(tmp_path, item, voice)
    assert sorted(record) == [
        "entry_output_sha256", "facts", "keep_original_nonverbal", "mix_sha256", "picture_sha256",
        "scoring_bundle_sha256", "voice_track_sha256",
    ]  # fmt: skip
    assert record["scoring_bundle_sha256"] == item.scoring_sha256 == sha256_of(item.scoring_path)
    assert record["entry_output_sha256"] == sha256_of(voice)
    assert record["mix_sha256"] == sha256_of(tmp_path / "mix.wav")
    # the voice in the mix is the canonical track the score is made on (a mono 48 kHz
    # float file is its own canonical track here)
    assert record["voice_track_sha256"] == sha256_of(voice)
    assert record["picture_sha256"] is None  # no served bundle given: nothing is said of it
    # another entry, another item: other digests, so a mix cannot pass for another's
    quieter = write_voice(tmp_path / "quieter.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.1))
    other = _render(tmp_path, item, quieter, "other")
    assert other["entry_output_sha256"] != record["entry_output_sha256"]
    assert other["scoring_bundle_sha256"] == record["scoring_bundle_sha256"]


def test_the_picture_is_taken_from_the_served_bundle(tmp_path):
    item = make_item(tmp_path, rate=48000, video=True)
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    picture = member_digests(item.served_path, ["video.mp4"])["video.mp4"]
    # named in the record once the served bundle is given...
    record = _render(tmp_path, item, voice, served_bundle=item.served_path)
    assert record["picture_sha256"] == picture
    assert not (tmp_path / "picture.mp4").exists()
    # ...and written out on request, the very bytes of the item
    record = _render(tmp_path, item, voice, "with", served_bundle=item.served_path,
                     picture_dest=tmp_path / "picture.mp4")  # fmt: skip
    assert sha256_of(tmp_path / "picture.mp4") == picture == record["picture_sha256"]
    # an item without a picture has none to name
    plain = make_item(tmp_path, rate=48000, name="plain")
    assert _render(tmp_path, plain, voice, "plain", served_bundle=plain.served_path)["picture_sha256"] is None
    # a served bundle of another item is refused: the picture would not be this item's
    other = make_item(tmp_path, rate=48000, video=True, language="fr", name="other")
    with pytest.raises(MixdownError, match="the item's bundles cannot be used"):
        _render(tmp_path, item, voice, "mixed", served_bundle=other.served_path)
    assert not (tmp_path / "mixed.wav").exists()
    # no mix, no picture: an entry whose track cannot be mixed leaves nothing behind
    junk = tmp_path / "junk"
    junk.write_bytes(b"not sound" * 100)
    with pytest.raises(MixdownError, match="VOICE_TRACK_FORMAT"):
        _render(tmp_path, item, junk, "none", served_bundle=item.served_path,
                picture_dest=tmp_path / "none.mp4")  # fmt: skip
    assert not (tmp_path / "none.mp4").exists() and not (tmp_path / "none.wav").exists()


@pytest.mark.parametrize("shape", [dict(per_speaker=True), dict(stereo_dialogue=True),
                                   dict(music_effects=False)])  # fmt: skip
def test_items_of_every_shape_mix(tmp_path, shape):
    item = make_item(tmp_path, rate=48000, **shape)
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    facts = _render(tmp_path, item, voice)["facts"]
    assert facts["kept_lines"] == 1 and facts["seconds"] == CLIP_SECONDS
    assert wav_info(tmp_path / "mix.wav").channels == 1
    if shape.get("per_speaker"):
        # stems recorded 20 dB under the entry: the voice is brought down to them
        assert facts["voice_gain_db"] == pytest.approx(-20.0, abs=0.1)
    if shape.get("stereo_dialogue"):
        # two equal channels read as their average: the same loudness as the mono stem
        assert facts["voice_gain_db"] == pytest.approx(0.0, abs=0.05)


def test_a_voice_far_too_quiet_is_mixed_at_the_cap_and_flagged(tmp_path):
    # 32 dB under the actors: matching the level would bring the entry's noise floor up
    # with it. It is mixed at the cap, and the record says so.
    item = make_item(tmp_path, rate=48000)
    whisper = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.005))
    facts = _render(tmp_path, item, whisper)["facts"]
    assert facts["voice_gain_db"] == MAX_VOICE_GAIN_DB == 20.0 and facts["voice_gain_capped"] is True
    mix = read_float_wav(tmp_path / "mix.wav")[0][:, 0]
    line = slice(int(0.8 * 48000), int(1.5 * 48000))
    stem = tone(CLIP_SECONDS, rate=48000, level=0.1, hz=110.0)
    assert np.abs(mix[line] - stem[line]).max() == pytest.approx(0.05, rel=0.01)  # 0.005 x 10
    # just inside the cap nothing is flagged
    inside = write_voice(tmp_path / "inside.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.03))
    facts = _render(tmp_path, item, inside, "inside")["facts"]
    assert facts["voice_gain_db"] == pytest.approx(16.5, abs=0.1) and facts["voice_gain_capped"] is False


def test_a_stereo_stem_gives_a_stereo_mix_and_loud_stems_are_held_under_the_ceiling(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    dialogue = bursts(LINES, rate=48000, level=0.6)
    write_float_wav(src / "d.wav", dialogue)
    write_float_wav(src / "mix.wav", tone(CLIP_SECONDS, rate=48000, level=0.3))
    stem = np.stack([tone(CLIP_SECONDS, rate=48000, level=0.8, hz=60.0),
                     tone(CLIP_SECONDS, rate=48000, level=0.7, hz=90.0)], axis=1)  # fmt: skip
    write_float_wav(src / "me.wav", stem)
    script = {"language": "es", "source_language": "en", "lines": LINES, "dialogue": "d.wav"}
    item = build_item_bundles(
        script=script, original=placeholder_original(script),
        handed_back=placeholder_handed_back(script),
        mix=src / "mix.wav", dialogue=src / "d.wav", music_effects=src / "me.wav",
        out_dir=tmp_path / "bundles",
    )  # fmt: skip
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}, level=0.6))
    facts = _render(tmp_path, item, voice)["facts"]
    assert facts["channels"] == 2 and wav_info(tmp_path / "mix.wav").channels == 2
    # the plain sum would be over full scale; the mix is not, and only where it had to be
    assert facts["sum_peak_db"] > 0 and facts["peak_db"] <= CEILING_DB + 0.01
    assert 0 < facts["limited_seconds"] < CLIP_SECONDS and facts["max_reduction_db"] > 1.0
    mix = read_float_wav(tmp_path / "mix.wav")[0]
    assert np.abs(mix).max() <= CEILING + 1e-6
    quiet = slice(int(1.9 * 48000), int(2.1 * 48000))  # between two lines: the stem alone
    assert np.allclose(mix[quiet], stem[quiet], atol=1e-6)


def test_an_entry_or_an_item_that_cannot_be_used_has_no_mix(tmp_path):
    item = make_item(tmp_path, rate=48000)
    junk = tmp_path / "junk"
    junk.write_bytes(b"not sound" * 100)
    with pytest.raises(MixdownError, match="VOICE_TRACK_FORMAT"):
        _render(tmp_path, item, junk, "a")
    # an entry with a sample that is not a number has no mix either, and no traceback
    x = bursts(LINES, rate=48000, only={0, 1, 3})
    x[500] = np.nan
    with pytest.raises(MixdownError, match="VOICE_TRACK_NOT_FINITE"):
        _render(tmp_path, item, _raw_float_wav(tmp_path / "nan.wav", x), "n")
    voice = write_voice(tmp_path / "voice.wav", bursts(LINES, rate=48000, only={0, 1, 3}))
    with pytest.raises(MixdownError, match="the item's bundles cannot be used"):
        render_mix(decoder=WavOnlyDecoder(), scoring_bundle=item.served_path, entry_output=voice,
                   dest=tmp_path / "b.wav", keep_original_nonverbal=True, work_dir=tmp_path / "b-work")  # fmt: skip
    for name in ("a", "n", "b"):
        assert not (tmp_path / f"{name}.wav").exists() and not (tmp_path / f"{name}.wav.json").exists()


def test_an_item_with_a_stem_that_is_not_all_numbers_is_never_built(tmp_path):
    # a stem with a sample that is not a finite number cannot be mixed. It never gets as
    # far as a mix: the item checks, which the builder and the worker both run, refuse it
    from vidaio.scoring.dubbing_item import ScriptError

    src = tmp_path / "src"
    src.mkdir()
    write_float_wav(src / "d.wav", bursts(LINES, rate=48000))
    write_float_wav(src / "mix.wav", tone(CLIP_SECONDS, rate=48000, level=0.3))
    stem = tone(CLIP_SECONDS, rate=48000, level=0.1, hz=110.0)
    stem[1234] = np.inf
    _raw_float_wav(src / "me.wav", stem)
    script = {"language": "es", "source_language": "en", "lines": LINES, "dialogue": "d.wav"}
    with pytest.raises(ScriptError, match="me.wav holds a sample that is not a finite number"):
        build_item_bundles(
            script=script, original=placeholder_original(script),
            handed_back=placeholder_handed_back(script),
            mix=src / "mix.wav", dialogue=src / "d.wav", music_effects=src / "me.wav",
            out_dir=tmp_path / "bundles",
        )  # fmt: skip
    assert list((tmp_path / "bundles").iterdir()) == []


@requires_ffmpeg
def test_with_the_pinned_ffmpeg_stems_at_another_rate_mix(tmp_path):
    item = make_item(tmp_path, rate=44100, per_speaker=True)  # 44.1 kHz stems, one per speaker
    mono = bursts(LINES, rate=48000, only={0, 1, 3})
    write_float_wav(tmp_path / "voice.wav", np.stack([mono, mono], axis=1))  # a stereo entry
    decoder = FfmpegAudioDecoder(FFMPEG, timeout=60.0)
    record = _render(tmp_path, item, tmp_path / "voice.wav", decoder=decoder)
    info = wav_info(tmp_path / "mix.wav")
    assert (info.rate, info.seconds) == (48000, CLIP_SECONDS)
    assert record["facts"]["voice_gain_db"] == pytest.approx(-20.0, abs=0.2)
    assert record["facts"]["kept_lines"] == 1
    # the canonical voice track is not the entry's own file here: two channels were averaged
    assert record["voice_track_sha256"] != record["entry_output_sha256"]
    again = _render(tmp_path, item, tmp_path / "voice.wav", "again", decoder=decoder)
    assert again == record
    assert (tmp_path / "again.wav").read_bytes() == (tmp_path / "mix.wav").read_bytes()
    # an entry at another rate has no mix: it has no score either
    at_44 = write_voice(tmp_path / "v44.wav", bursts(LINES, rate=44100, only={0, 1, 3}), 44100)
    with pytest.raises(MixdownError, match="VOICE_TRACK_FORMAT"):
        _render(tmp_path, item, at_44, "none", decoder=decoder)
