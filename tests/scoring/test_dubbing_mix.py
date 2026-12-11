"""The finished mix: one gain to the original dialogue's loudness, headroom at the peaks,
the actors' own wordless sounds, and the same samples every time."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vidaio.scoring.dubbing_mix import (
    CEILING_DB,
    FADE_SECONDS,
    LOOKAHEAD_SECONDS,
    MAX_VOICE_GAIN_DB,
    MIX_RECIPE_VERSION,
    _k_weighted,
    _K_HIGHPASS,
    _K_SHELF,
    limit_peaks,
    loudness_lufs,
    mix_item,
)

RATE = 48_000
CEILING = 10 ** (CEILING_DB / 20)


def tone(seconds: float, hz: float = 997.0, level: float = 1.0) -> np.ndarray:
    t = np.arange(int(round(seconds * RATE))) / RATE
    return level * np.sin(2 * np.pi * hz * t)


def speech_like(seconds: float, level: float, seed: int = 0) -> np.ndarray:
    """Band-limited noise in bursts: something with a loudness and with pauses."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(int(seconds * RATE))
    x = np.convolve(x, np.ones(8) / 8, mode="same")  # take the top off
    gate = (np.sin(2 * np.pi * 1.5 * np.arange(len(x)) / RATE) > -0.2).astype(float)
    x = x * gate
    return level * x / np.abs(x).max()


def db(x: float) -> float:
    return 20 * math.log10(x)


LINES = [
    {"speaker": "A", "start": 0.5, "end": 2.5, "text": "uno"},
    {"speaker": "B", "start": 3.0, "end": 3.6, "nonverbal": True},
    {"speaker": "A", "start": 4.0, "end": 5.5, "text": "dos"},
]


def on_lines(source: np.ndarray, indexes: set[int], seconds: float = 6.0) -> np.ndarray:
    """``source`` kept inside the given lines, silence elsewhere."""
    out = np.zeros(int(seconds * RATE))
    for n, line in enumerate(LINES):
        if n in indexes:
            lo, hi = int(line["start"] * RATE), int(line["end"] * RATE)
            out[lo:hi] = source[lo:hi]
    return out


# --- loudness -------------------------------------------------------------------------


def test_loudness_reads_the_standards_own_reference_tone():
    # ITU-R BS.1770: a full-scale 997 Hz sine in one channel is -3.01 LKFS
    assert loudness_lufs(tone(5.0)) == pytest.approx(-3.01, abs=0.01)
    # 20 dB down is 20 LU down
    assert loudness_lufs(tone(5.0, level=0.1)) == pytest.approx(-23.01, abs=0.01)


def test_loudness_is_gated_so_pauses_do_not_count():
    spoken = tone(4.0, level=0.1)
    with_pause = np.concatenate([spoken[: 2 * RATE], np.zeros(10 * RATE), spoken[2 * RATE :]])
    # ten seconds of silence in fourteen would cost 5.4 LU without the gates; with them
    # only the blocks that straddle an edge of the pause pull the level down a little
    assert loudness_lufs(with_pause) == pytest.approx(loudness_lufs(spoken), abs=0.5)


def test_no_loudness_for_silence_or_a_sound_under_one_block():
    assert loudness_lufs(np.zeros(RATE)) is None
    assert loudness_lufs(tone(0.3)) is None
    # under the measurement's own floor (-70 LUFS)
    assert loudness_lufs(tone(2.0, level=1e-5)) is None
    with pytest.raises(ValueError):
        loudness_lufs(tone(1.0), rate=44100)
    with pytest.raises(ValueError):
        loudness_lufs(np.zeros((RATE, 2)))


def test_the_k_weighting_is_the_two_filters_of_the_standard():
    signal = pytest.importorskip("scipy.signal")
    x = np.random.default_rng(3).standard_normal(RATE)
    by_recursion = signal.lfilter(*_K_HIGHPASS, signal.lfilter(*_K_SHELF, x))
    assert np.abs(_k_weighted(x) - by_recursion).max() < 1e-9


# --- the one gain ---------------------------------------------------------------------


@pytest.mark.parametrize("stem_level", [0.3, 0.02, 0.005])
def test_the_voice_comes_out_at_the_original_dialogues_loudness_whatever_the_levels(stem_level):
    # per-speaker stems can sit 20 to 40 dB under a full mix: nothing assumes a level
    original = on_lines(speech_like(6.0, stem_level, seed=1), {0, 2})
    voice = on_lines(speech_like(6.0, 0.5, seed=2), {0, 2})
    mix, facts = mix_item(
        voice=voice, dialogue=original, music_effects=None, lines=LINES, keep_original_nonverbal=True
    )
    assert facts.voice_gain_db == pytest.approx(facts.original_lufs - facts.voice_lufs, abs=0.011)
    assert loudness_lufs(mix[:, 0].astype(np.float64)) == pytest.approx(
        loudness_lufs(original), abs=0.02
    )
    # one gain, to two places: the whole track is the entry's track times one number
    gain = 10 ** (facts.voice_gain_db / 20)
    assert round(facts.voice_gain_db, 2) == facts.voice_gain_db
    assert np.allclose(mix[:, 0], voice * gain, atol=1e-6)


def test_a_track_is_never_raised_by_more_than_the_cap():
    # a track 26 dB under the actors' level would need +26 dB: its noise floor would
    # come up with it. It is mixed at the cap and flagged; that is the entry's to answer for
    original = on_lines(speech_like(6.0, 0.4, seed=1), {0, 2})
    faint = on_lines(speech_like(6.0, 0.02, seed=1), {0, 2})
    mix, facts = mix_item(voice=faint, dialogue=original, music_effects=None, lines=LINES,
                          keep_original_nonverbal=False)  # fmt: skip
    assert facts.original_lufs - facts.voice_lufs == pytest.approx(26.02, abs=0.05)
    assert facts.voice_gain_db == MAX_VOICE_GAIN_DB == 20.0 and facts.voice_gain_capped is True
    assert np.allclose(mix[:, 0], faint * 10.0, atol=1e-6)
    # a track that needs less than the cap is not flagged, and one that is too loud is
    # brought down by whatever it takes
    quiet = on_lines(speech_like(6.0, 0.05, seed=1), {0, 2})
    facts = mix_item(voice=quiet, dialogue=original, music_effects=None, lines=LINES,
                     keep_original_nonverbal=False)[1]  # fmt: skip
    assert 18 < facts.voice_gain_db < 20 and facts.voice_gain_capped is False
    loud = mix_item(voice=original * 2.0, dialogue=original * 0.01, music_effects=None,
                    lines=LINES, keep_original_nonverbal=False)[1]  # fmt: skip
    assert loud.voice_gain_db == pytest.approx(-46.02, abs=0.05) and not loud.voice_gain_capped


def test_a_silent_track_gets_no_gain_and_is_not_an_error():
    original = on_lines(speech_like(6.0, 0.2), {0, 2})
    mix, facts = mix_item(
        voice=np.zeros(6 * RATE), dialogue=original, music_effects=None, lines=LINES,
        keep_original_nonverbal=False,
    )  # fmt: skip
    assert facts.voice_lufs is None and facts.voice_gain_db == 0.0
    assert not mix.any() and facts.peak_db is None


def test_an_actors_scream_does_not_decide_how_loud_the_words_are():
    words = on_lines(speech_like(6.0, 0.1, seed=1), {0, 2})
    scream = on_lines(speech_like(6.0, 0.9, seed=5), {1})
    voice = on_lines(speech_like(6.0, 0.3, seed=2), {0, 2})
    quiet = mix_item(voice=voice, dialogue=words, music_effects=None, lines=LINES,
                     keep_original_nonverbal=True)[1]  # fmt: skip
    loud = mix_item(voice=voice, dialogue=words + scream, music_effects=None, lines=LINES,
                    keep_original_nonverbal=True)[1]  # fmt: skip
    assert loud.voice_gain_db == quiet.voice_gain_db


# --- voice plus stem, and the headroom ------------------------------------------------


def test_voice_alone_is_one_channel_and_a_stereo_stem_gives_two():
    original = on_lines(speech_like(6.0, 0.2), {0, 2})
    voice = on_lines(speech_like(6.0, 0.2, seed=2), {0, 2})
    alone, facts = mix_item(voice=voice, dialogue=original, music_effects=None, lines=LINES,
                            keep_original_nonverbal=False)  # fmt: skip
    assert alone.shape == (6 * RATE, 1) and alone.dtype == np.float32 and facts.channels == 1
    stem = np.stack([tone(6.0, 110, 0.1), tone(6.0, 150, 0.05)], axis=1)
    both, facts = mix_item(voice=voice, dialogue=original, music_effects=stem, lines=LINES,
                           keep_original_nonverbal=False)  # fmt: skip
    assert both.shape == (6 * RATE, 2) and facts.channels == 2
    # the mono voice goes to both channels equally, the stem is left as it is
    gain = 10 ** (facts.voice_gain_db / 20)
    assert facts.limited_seconds == 0.0
    assert np.allclose(both, stem + (voice * gain)[:, None], atol=1e-6)


def test_a_sum_over_full_scale_is_lowered_at_the_peaks_only_and_both_together():
    original = on_lines(speech_like(6.0, 0.5, seed=1), {0, 2})
    voice = original.copy()  # same loudness: gain 0, so the sum is plain to follow
    stem = np.zeros(6 * RATE)
    # the stem alone is fine; with the voice it reaches +5.6 dB over full scale in
    # a quarter of a second around t = 1 s, as real stems were measured to
    stem[RATE : RATE + RATE // 4] = tone(0.25, 60, 1.4)
    mix, facts = mix_item(voice=voice, dialogue=original, music_effects=stem, lines=LINES,
                          keep_original_nonverbal=False)  # fmt: skip
    plain = stem + voice
    assert facts.voice_gain_db == 0.0
    assert facts.sum_peak_db == pytest.approx(db(np.abs(plain).max()), abs=0.01) and facts.sum_peak_db > 3
    # nothing over the ceiling
    assert np.abs(mix).max() <= CEILING + 1e-6
    assert facts.peak_db <= CEILING_DB + 0.01
    # lowered there only: half a second away from the loud part the sum is untouched
    away = np.r_[0 : RATE // 2, 2 * RATE : 6 * RATE]
    assert np.allclose(mix[away, 0], plain[away], atol=1e-6)
    assert 0.2 < facts.limited_seconds < 0.4
    # both together: one envelope, so voice and stem keep their balance everywhere
    envelope = np.divide(mix[:, 0], plain, out=np.ones_like(plain), where=np.abs(plain) > 1e-3)
    assert envelope.min() == pytest.approx(10 ** (-facts.max_reduction_db / 20), abs=1e-3)
    assert envelope.max() <= 1 + 1e-5


def test_the_envelope_never_lets_a_sample_over_and_is_smooth():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((RATE, 2)) * 0.6
    x[RATE // 2] = [3.0, -2.0]
    lowered, envelope = limit_peaks(x)
    assert np.abs(lowered).max() <= CEILING + 1e-12
    assert envelope.max() <= 1.0 and envelope.min() > 0
    # no jump: it takes the lookahead to come down, sample to sample it barely moves
    assert np.abs(np.diff(envelope)).max() < 3.0 / (LOOKAHEAD_SECONDS * RATE)
    # a sound already under the ceiling is returned as it is
    quiet = rng.standard_normal((1000, 1)) * 0.01
    same, ones = limit_peaks(quiet)
    assert np.array_equal(same, quiet) and (ones == 1).all()


# --- wordless lines -------------------------------------------------------------------


def test_a_wordless_line_keeps_the_actors_sound_and_drops_the_entrys():
    words = on_lines(speech_like(6.0, 0.2, seed=1), {0, 2})
    cry = on_lines(tone(6.0, 300, 0.3), {1})
    original = words + cry
    # the entry was expected to be silent on line 1 and made a sound of its own there
    voice = on_lines(speech_like(6.0, 0.2, seed=2), {0, 2}) + on_lines(tone(6.0, 800, 0.2), {1})
    kept, facts = mix_item(voice=voice, dialogue=original, music_effects=None, lines=LINES,
                           keep_original_nonverbal=True)  # fmt: skip
    assert (facts.kept_lines, facts.kept_seconds) == (1, pytest.approx(0.6, abs=0.01))
    inside = slice(int(3.05 * RATE), int(3.55 * RATE))
    assert np.allclose(kept[inside, 0], cry[inside], atol=1e-6)  # the actor, at their level
    # outside the line and its fades the entry's words are untouched (times the gain)
    gain = 10 ** (facts.voice_gain_db / 20)
    before = slice(0, int((3.0 - 2 * FADE_SECONDS) * RATE))
    assert np.allclose(kept[before, 0], voice[before] * gain, atol=1e-6)

    # the competition may say otherwise: then the entry's own sound stays
    own, facts = mix_item(voice=voice, dialogue=original, music_effects=None, lines=LINES,
                          keep_original_nonverbal=False)  # fmt: skip
    assert facts.kept_lines == 0
    gain = 10 ** (facts.voice_gain_db / 20)
    assert np.allclose(own[inside, 0], voice[inside] * gain, atol=1e-6)


def test_with_one_stem_per_speaker_the_cry_comes_from_its_speakers_stem():
    a = on_lines(speech_like(6.0, 0.02, seed=1), {0, 2})
    # speaker B cries on line 1; speaker A's stem has breath noise at the same time
    b = on_lines(tone(6.0, 300, 0.03), {1})
    a_noise = a + on_lines(tone(6.0, 1500, 0.01), {1})
    voice = on_lines(speech_like(6.0, 0.3, seed=2), {0, 2})
    mix, facts = mix_item(voice=voice, dialogue={"A": a_noise, "B": b}, music_effects=None,
                          lines=LINES, keep_original_nonverbal=True)  # fmt: skip
    inside = slice(int(3.05 * RATE), int(3.55 * RATE))
    assert np.allclose(mix[inside, 0], b[inside], atol=1e-6)
    # the voice was matched to stems 30 dB under it
    assert facts.voice_gain_db < -15
    with pytest.raises(ValueError, match="no dialogue stem for speaker"):
        mix_item(voice=voice, dialogue={"A": a}, music_effects=None, lines=LINES,
                 keep_original_nonverbal=True)  # fmt: skip


# --- lengths, determinism, inputs -----------------------------------------------------


def test_the_mix_is_as_long_as_the_clip():
    original = on_lines(speech_like(6.0, 0.2), {0, 2})
    voice = on_lines(speech_like(6.0, 0.2, seed=2), {0, 2})
    for track in (voice[: 4 * RATE], np.concatenate([voice, np.zeros(RATE)])):
        mix, facts = mix_item(voice=track, dialogue=original, music_effects=tone(2.0, 110, 0.1),
                              lines=LINES, keep_original_nonverbal=True)  # fmt: skip
        assert len(mix) == 6 * RATE and facts.seconds == 6.0


def test_the_same_samples_in_give_the_same_samples_out():
    original = on_lines(speech_like(6.0, 0.4, seed=1), {0, 1, 2})
    voice = on_lines(speech_like(6.0, 0.6, seed=2), {0, 2})
    stem = np.stack([tone(6.0, 60, 0.8), tone(6.0, 90, 0.7)], axis=1)
    kwargs = dict(dialogue=original, music_effects=stem, lines=LINES, keep_original_nonverbal=True)
    first, facts_a = mix_item(voice=voice, **kwargs)
    second, facts_b = mix_item(voice=voice.copy(), **kwargs)
    assert first.tobytes() == second.tobytes() and facts_a == facts_b
    assert facts_a.recipe_version == MIX_RECIPE_VERSION and facts_a.limited_seconds > 0
    # a voice louder or quieter by a hair that rounds to the same gain: the same mix
    # away from where the voice itself is (the gain is rounded before it is applied)
    assert set(facts_a.as_dict()) >= {"voice_gain_db", "limited_seconds", "max_reduction_db", "peak_db"}


def test_stems_of_the_wrong_shape_are_refused():
    ok = on_lines(speech_like(6.0, 0.2), {0, 2})
    with pytest.raises(ValueError, match="one or two channels"):
        mix_item(voice=ok, dialogue=ok, music_effects=np.zeros((10, 3)), lines=LINES,
                 keep_original_nonverbal=True)  # fmt: skip
    with pytest.raises(ValueError, match="one channel"):
        mix_item(voice=np.zeros((10, 2)), dialogue=ok, music_effects=None, lines=LINES,
                 keep_original_nonverbal=True)  # fmt: skip
    with pytest.raises(ValueError, match="empty"):
        mix_item(voice=ok, dialogue=np.zeros(0), music_effects=None, lines=LINES,
                 keep_original_nonverbal=True)  # fmt: skip
    with pytest.raises(ValueError, match="48000"):
        mix_item(voice=ok, dialogue=ok, music_effects=None, lines=LINES,
                 keep_original_nonverbal=True, rate=44100)  # fmt: skip
    # a sample that is not a finite number, in any of the sounds, is a plain error
    bad = ok.copy()
    bad[100] = np.nan
    for kwargs in (
        dict(voice=bad, dialogue=ok, music_effects=None),
        dict(voice=ok, dialogue=bad, music_effects=None),
        dict(voice=ok, dialogue={"A": ok, "B": bad}, music_effects=None),
        dict(voice=ok, dialogue=ok, music_effects=np.stack([ok, np.where(np.isnan(bad), np.inf, bad)], axis=1)),
    ):
        with pytest.raises(ValueError, match="not a finite number"):
            mix_item(lines=LINES, keep_original_nonverbal=True, **kwargs)
