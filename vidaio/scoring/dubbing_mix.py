"""The finished mix of a dubbed item: one recipe for every entry.

An entry returns a voice-only track. What listeners hear in the listening round, and what
is published, is made here from that track and the item's own stems, the same way for
everybody. The recipe, in order (every number below is a constant of this module):

1. **Lengths.** The mix is as long as the clip (the original dialogue). A voice track or
   a music-and-effects stem that is shorter is padded with silence, a longer one is cut.
2. **Wordless lines.** Lines the script marks as wordless (a scream, a laugh) keep the
   actor's own sound when the competition says so (``keep_original_nonverbal``, a manifest
   value): inside such a line the entry's track is faded out and the original dialogue is
   faded in, over :data:`FADE_SECONDS` on either side of the line. With one stem per
   speaker the sound is taken from that speaker's stem.
3. **One gain.** The voice track is set to the loudness of the original dialogue with a
   single gain for the whole track: the difference of the two integrated loudnesses
   (ITU-R BS.1770-4, :func:`loudness_lufs`), rounded to 0.01 dB. Both are measured with
   the wordless lines of step 2 silenced, so that an actor's scream does not decide how
   loud the dubbed words are. Nothing is assumed about the level: a stem recorded 20 dB
   under the full mix gives a voice 20 dB under it. A track with nothing over the
   measurement's own floor gets no gain. A track is never raised by more than
   :data:`MAX_VOICE_GAIN_DB`: one that would need more is mixed at that gain and flagged
   (a near-silent track brought up to dialogue level is its noise floor, and that is the
   entry's to answer for, not something the mix should manufacture).
4. **Sum.** Voice plus the music-and-effects stem when the item has one, else the voice
   alone. The voice is mono and goes to every channel of the stem equally.
5. **Headroom.** Where the sum would go over :data:`CEILING_DB`, voice and stem are
   lowered together, there only: a gain envelope that is 1 away from the peaks, reaches
   what each peak needs :data:`LOOKAHEAD_SECONDS` before it and returns as slowly after
   it. A plain sum of real stems was measured at 5.6 dB over full scale, so this step is
   not optional; lowering the whole clip instead would make an entry with one loud
   syllable quieter throughout than the entry beside it.

The recipe is deterministic: the same samples in give the same samples out. The gain is
rounded before it is applied and the envelope is made of minima and a fixed weighted
average, so a last-digit difference in the loudness measurement between two machines
does not move a sample of the mix (except when it falls exactly on a rounding step).

Every sound here is at :data:`~vidaio.scoring.dubbing_audio.AUDIO_RATE` (decoded by
:func:`vidaio.scoring.dubbing_audio.decode_plan`). The mix decides nothing about a score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from vidaio.scoring.dubbing_audio import AUDIO_RATE

__all__ = [
    "CEILING_DB",
    "FADE_SECONDS",
    "LOOKAHEAD_SECONDS",
    "MAX_VOICE_GAIN_DB",
    "MIX_RECIPE_VERSION",
    "MixFacts",
    "limit_peaks",
    "loudness_lufs",
    "mix_item",
]

#: Bump when a step or a constant of the recipe changes: mixes made by two versions are
#: not the same sound.
MIX_RECIPE_VERSION = 1

#: Highest sample of a finished mix, in dB relative to full scale.
CEILING_DB = -1.0
#: How long before a peak the envelope starts down, and how long after it it is back.
LOOKAHEAD_SECONDS = 0.005
#: Length of the fade between the entry's track and the original at a wordless line.
FADE_SECONDS = 0.010
#: The most the one gain may raise a voice track, dB.
MAX_VOICE_GAIN_DB = 20.0

# ITU-R BS.1770-4, K weighting at 48 kHz: a high shelf, then a high-pass (b, a).
_K_SHELF = (
    (1.53512485958697, -2.69169618940638, 1.19839281085285),
    (1.0, -1.69065929318241, 0.73248077421585),
)
_K_HIGHPASS = ((1.0, -2.0, 1.0), (1.0, -1.99004745483398, 0.99007225036621))
_BLOCK_SECONDS = 0.4
_BLOCK_STEP_SECONDS = 0.1
_ABSOLUTE_GATE_LUFS = -70.0
_RELATIVE_GATE_LU = -10.0
#: Samples of silence after the sound while it is filtered in the frequency domain: the
#: filters' ringing has fallen under 1e-17 of its start long before this many samples.
_FILTER_TAIL = 16_384


@dataclass(frozen=True)
class MixFacts:
    """What the recipe did to one entry's track: published beside the mix."""

    recipe_version: int
    seconds: float
    channels: int
    #: integrated loudness of the original dialogue and of the entry's track, wordless
    #: lines silenced (``None``: nothing over the measurement's floor)
    original_lufs: float | None
    voice_lufs: float | None
    #: the one gain given to the voice track, dB
    voice_gain_db: float
    #: True when the track would have needed more than the cap and was mixed at it
    voice_gain_capped: bool
    #: wordless lines whose sound was kept from the original, and their total length
    kept_lines: int
    kept_seconds: float
    #: highest sample of the plain sum, dB over full scale (``None`` for silence)
    sum_peak_db: float | None
    #: how long the envelope was under 1, and the most it took off, dB
    limited_seconds: float
    max_reduction_db: float
    #: highest sample of the finished mix
    peak_db: float | None

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _biquad_response(coefficients, omega: np.ndarray) -> np.ndarray:
    (b0, b1, b2), (a0, a1, a2) = coefficients
    z1 = np.exp(-1j * omega)
    z2 = z1 * z1
    return (b0 + b1 * z1 + b2 * z2) / (a0 + a1 * z1 + a2 * z2)


def _k_weighted(x: np.ndarray) -> np.ndarray:
    """A mono sound through the two K-weighting filters, as float64.

    The filters are applied in the frequency domain over the sound followed by
    :data:`_FILTER_TAIL` samples of silence, which gives the filters' own output (from
    rest) to well under the precision anything here is rounded to, without a loop over
    samples and without a signal-processing package."""
    n = len(x)
    size = 1 << int(math.ceil(math.log2(n + _FILTER_TAIL)))
    spectrum = np.fft.rfft(x.astype(np.float64), size)
    omega = 2.0 * np.pi * np.arange(len(spectrum)) / size
    spectrum *= _biquad_response(_K_SHELF, omega) * _biquad_response(_K_HIGHPASS, omega)
    return np.fft.irfft(spectrum, size)[:n]


def loudness_lufs(samples: np.ndarray, rate: int = AUDIO_RATE) -> float | None:
    """Integrated loudness of a mono sound in LUFS (ITU-R BS.1770-4: K weighting, 400 ms
    blocks every 100 ms, the absolute gate at -70 LUFS and the relative gate 10 LU under
    the level of what the absolute gate lets through).

    ``None`` when the sound is shorter than one block or nothing passes the gates: there
    is then no loudness to speak of, and the caller must not treat it as a number."""
    if rate != AUDIO_RATE:
        raise ValueError(f"loudness is measured at {AUDIO_RATE} Hz, got {rate}")
    x = np.asarray(samples)
    if x.ndim != 1:
        raise ValueError("loudness_lufs takes one channel")
    block = int(_BLOCK_SECONDS * rate)
    step = int(_BLOCK_STEP_SECONDS * rate)
    if len(x) < block:
        return None
    weighted = _k_weighted(x)
    # mean square of every block from one running sum of squares
    running = np.concatenate(([0.0], np.cumsum(weighted * weighted)))
    starts = np.arange(0, len(x) - block + 1, step)
    power = (running[starts + block] - running[starts]) / block
    with np.errstate(divide="ignore"):
        level = -0.691 + 10.0 * np.log10(power)
    heard = power[level > _ABSOLUTE_GATE_LUFS]
    if not len(heard):
        return None
    relative = -0.691 + 10.0 * math.log10(float(heard.mean())) + _RELATIVE_GATE_LU
    kept = power[(level > _ABSOLUTE_GATE_LUFS) & (level > relative)]
    if not len(kept):
        return None
    return -0.691 + 10.0 * math.log10(float(kept.mean()))


def _peak_db(x: np.ndarray) -> float | None:
    peak = float(np.abs(x).max()) if x.size else 0.0
    return 20.0 * math.log10(peak) if peak > 0.0 else None


def _sliding_min(x: np.ndarray, width: int) -> np.ndarray:
    """The minimum of every ``width`` samples in a row (len(x) - width + 1 values), by
    doubling: minima over 2, 4, 8... samples, then two of them side by side."""
    if width <= 1:
        return x.copy()
    out, span = x, 1
    while span * 2 <= width:
        out = np.minimum(out[:-span], out[span:])
        span *= 2
    rest = width - span
    return np.minimum(out[: len(out) - rest], out[rest:]) if rest else out


def limit_peaks(
    mix: np.ndarray, *, ceiling_db: float = CEILING_DB, rate: int = AUDIO_RATE
) -> tuple[np.ndarray, np.ndarray]:
    """Lower ``mix`` (frames, channels) where a sample would go over the ceiling.

    Returns the lowered sound and the gain envelope (one value per frame, 1 where
    nothing was done). Every channel gets the same envelope, so the balance between the
    voice and the stem under it never moves. The envelope at a frame is a weighted
    average of the lowest gain needed within :data:`LOOKAHEAD_SECONDS` of each frame
    around it, which is never more than the gain that frame itself needs: no sample of
    the result is over the ceiling."""
    data = np.asarray(mix, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("limit_peaks takes samples of shape (frames, channels)")
    ceiling = 10.0 ** (ceiling_db / 20.0)
    peak = np.abs(data).max(axis=1) if data.size else np.zeros(0)
    envelope = np.ones(len(data))
    over = peak > ceiling
    if not over.any():
        return data, envelope
    need = np.ones(len(data))
    need[over] = ceiling / peak[over]
    half = max(1, int(round(LOOKAHEAD_SECONDS * rate)))
    width = 2 * half + 1
    held = _sliding_min(np.pad(need, half, constant_values=1.0), width)
    window = np.hanning(width + 2)[1:-1]
    window /= window.sum()
    envelope = np.convolve(np.pad(held, half, mode="edge"), window, mode="valid")
    # the average of values that are each at most 1 and at most what this frame needs
    envelope = np.minimum(envelope, need)
    return data * envelope[:, None], envelope


def _fit(x: np.ndarray, frames: int) -> np.ndarray:
    """``x`` cut or padded with silence to ``frames`` (along the first axis)."""
    if len(x) >= frames:
        return x[:frames]
    pad = [(0, frames - len(x))] + [(0, 0)] * (x.ndim - 1)
    return np.pad(x, pad)


def _keep_weight(lines: Sequence[Mapping[str, Any]], frames: int, rate: int) -> np.ndarray:
    """Per frame, how much of the original is kept: 1 inside the given lines, 0 away
    from them, a straight fade of :data:`FADE_SECONDS` on either side."""
    weight = np.zeros(frames)
    fade = max(1, int(round(FADE_SECONDS * rate)))
    for line in lines:
        first = max(0, int(round(float(line["start"]) * rate)))
        last = min(frames, int(round(float(line["end"]) * rate)))
        if last <= first:
            continue
        shape = np.ones(last - first + 2 * fade)
        shape[:fade] = (np.arange(fade) + 1) / (fade + 1)
        shape[-fade:] = shape[:fade][::-1]
        lo, hi = first - fade, last + fade
        cut_lo, cut_hi = max(0, lo), min(frames, hi)
        np.maximum(
            weight[cut_lo:cut_hi], shape[cut_lo - lo : len(shape) - (hi - cut_hi)],
            out=weight[cut_lo:cut_hi],
        )  # fmt: skip
    return weight


def mix_item(
    *,
    voice: np.ndarray,
    dialogue: np.ndarray | Mapping[str, np.ndarray],
    music_effects: np.ndarray | None,
    lines: Sequence[Mapping[str, Any]],
    keep_original_nonverbal: bool,
    rate: int = AUDIO_RATE,
) -> tuple[np.ndarray, MixFacts]:
    """Make the finished mix of one entry's voice track.

    ``voice`` is the canonical voice track (mono). ``dialogue`` is the original dialogue,
    mono: one array, or one per speaker (their sum is the dialogue, as the measurement
    tool reads it). ``music_effects`` is the stem with one or two channels, shape
    (frames,) or (frames, channels), or ``None`` for an item without one. ``lines`` are
    the script's lines (``start``, ``end``, ``speaker``, ``nonverbal``).

    Returns the mix as float32 with shape (frames, channels) and what was done."""
    if rate != AUDIO_RATE:
        raise ValueError(f"the mix is made at {AUDIO_RATE} Hz, got {rate}")
    voice = np.asarray(voice)
    if voice.ndim != 1:
        raise ValueError("the voice track is one channel")
    sounds = [voice, *(dialogue.values() if isinstance(dialogue, Mapping) else [dialogue])]
    if music_effects is not None:
        sounds.append(music_effects)
    if not all(np.isfinite(np.asarray(sound)).all() for sound in sounds):
        raise ValueError("a sound to mix holds a sample that is not a finite number")
    if isinstance(dialogue, Mapping):
        if not dialogue:
            raise ValueError("an item has at least one dialogue stem")
        stems = {str(k): np.asarray(v, dtype=np.float64) for k, v in dialogue.items()}
        if any(stem.ndim != 1 for stem in stems.values()):
            raise ValueError("a dialogue stem is one channel")
        frames = max(len(stem) for stem in stems.values())
        stems = {k: _fit(stem, frames) for k, stem in stems.items()}
        original = np.sum([stems[k] for k in sorted(stems)], axis=0)
    else:
        original = np.asarray(dialogue, dtype=np.float64)
        if original.ndim != 1:
            raise ValueError("the dialogue stem is one channel")
        stems = None
        frames = len(original)
    if frames < 1:
        raise ValueError("the original dialogue is empty")

    stem = None
    if music_effects is not None:
        stem = np.asarray(music_effects, dtype=np.float64)
        if stem.ndim == 1:
            stem = stem[:, None]
        if stem.ndim != 2 or not 1 <= stem.shape[1] <= 2:
            raise ValueError("the music-and-effects stem has one or two channels")
        stem = _fit(stem, frames)
    track = _fit(voice.astype(np.float64), frames)

    # 2. wordless lines: the actor's own sound, when the competition keeps it
    kept = [line for line in lines if line.get("nonverbal")] if keep_original_nonverbal else []
    keep = _keep_weight(kept, frames, rate)
    if stems is None:
        actors = original * keep
    else:
        actors = np.zeros(frames)
        for speaker in sorted({str(line["speaker"]) for line in kept}):
            if speaker not in stems:
                raise ValueError(f"no dialogue stem for speaker {speaker!r}")
            own = _keep_weight([ln for ln in kept if str(ln["speaker"]) == speaker], frames, rate)
            actors += stems[speaker] * own
    words = 1.0 - keep

    # 3. one gain: the entry's words at the loudness of the actors' words
    original_lufs = loudness_lufs(original * words, rate)
    voice_lufs = loudness_lufs(track * words, rate)
    gain_db, capped = 0.0, False
    if original_lufs is not None and voice_lufs is not None:
        gain_db = round(original_lufs - voice_lufs, 2)
        if gain_db > MAX_VOICE_GAIN_DB:
            gain_db, capped = MAX_VOICE_GAIN_DB, True
    spoken = track * words * (10.0 ** (gain_db / 20.0)) + actors

    # 4. sum, 5. headroom
    summed = spoken[:, None] if stem is None else stem + spoken[:, None]
    limited, envelope = limit_peaks(summed, rate=rate)
    out = limited.astype(np.float32)
    lowered = envelope < 1.0
    facts = MixFacts(
        recipe_version=MIX_RECIPE_VERSION,
        seconds=round(frames / rate, 6),
        channels=int(out.shape[1]),
        original_lufs=None if original_lufs is None else round(original_lufs, 2),
        voice_lufs=None if voice_lufs is None else round(voice_lufs, 2),
        voice_gain_db=gain_db,
        voice_gain_capped=capped,
        kept_lines=len(kept),
        kept_seconds=round(float((keep >= 1.0).sum()) / rate, 3),
        sum_peak_db=_round(_peak_db(summed)),
        limited_seconds=round(float(lowered.sum()) / rate, 3),
        max_reduction_db=(
            round(-20.0 * math.log10(float(envelope.min())), 2) if lowered.any() else 0.0
        ),
        peak_db=_round(_peak_db(out)),
    )
    return out, facts


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 2)
