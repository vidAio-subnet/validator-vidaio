# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""Reading sound files and the measures that need no model.

numpy only; soundfile, soxr and pyloudnorm are imported where they are used.

Throughout this package: a sound is a mono float32 array between -1 and 1
with its sample rate beside it, a time is in seconds from the clip's start, a
level is in dB, and None means "this cannot be measured here" (too short,
silent, no such band). None is never written as zero.
"""
import math

import numpy as np

SR16 = 16000     # the rate every model here reads
HOP = 0.01       # seconds per frame of the pitch and level measures


def read(path) -> tuple[np.ndarray, int, int]:
    """(mono float32, sample rate, channels in the file). WAV, FLAC or
    whatever else libsndfile reads."""
    import soundfile as sf
    x, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(x.mean(axis=1), dtype=np.float32), int(rate), x.shape[1]


def to16k(x, rate) -> np.ndarray:
    """The sound at 16 kHz, for the models (soxr, "HQ"). It stays float: a
    detour through a 16-bit file moves the quality and voice measures
    (README.md, "Limits")."""
    if rate == SR16:
        return x.astype(np.float32)
    import soxr
    return soxr.resample(x, rate, SR16, quality="HQ").astype(np.float32)


def cut(x, sr, a, b) -> np.ndarray:
    """The samples from second `a` to second `b`; a start before 0 is 0."""
    return x[max(0, int(a * sr)):max(0, int(b * sr))]


def yin_f0(x, sr, fmin=60.0, fmax=600.0, frame_sec=0.04, threshold=0.3) -> np.ndarray:
    """Pitch per 10 ms frame in Hz, 0 where unvoiced or silent, by YIN
    (de Cheveigné and Kawahara, 2002): the first trough of the cumulative
    mean normalised difference under `threshold`, refined by a parabola."""
    x = np.asarray(x, dtype=np.float64)
    tau_min = max(2, int(sr / fmax))
    tau_max = int(sr / fmin) + 1
    w = max(int(frame_sec * sr), tau_max + 1)
    hop = max(1, int(HOP * sr))
    if len(x) < w + tau_max + 1:
        return np.zeros(0)
    # one row per frame: a window of w samples and the longest lag after it
    starts = np.arange(0, len(x) - w - tau_max, hop)
    fr = x[starts[:, None] + np.arange(w + tau_max + 1)[None, :]]
    # r: each frame's correlation with itself at every lag, by FFT
    nfft = 1 << int(np.ceil(np.log2(2 * fr.shape[1])))
    r = np.fft.irfft(np.conj(np.fft.rfft(fr[:, :w], nfft)) * np.fft.rfft(fr, nfft), nfft)[:, :tau_max + 1]
    sq = np.concatenate([np.zeros((len(fr), 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
    # d: YIN's difference function; cmnd: its cumulative mean normalised form
    taus = np.arange(tau_max + 1)
    e0 = sq[:, w] - sq[:, 0]
    d = e0[:, None] + (sq[:, taus + w] - sq[:, taus]) - 2 * r
    d[:, 0] = 0.0
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
    # the first trough under the threshold, between the lags of fmax and fmin
    c = cmnd[:, tau_min - 1:tau_max + 1]
    mid = c[:, 1:-1]
    ok = (mid < c[:, :-2]) & (mid <= c[:, 2:]) & (mid < threshold)
    has = ok.any(axis=1)
    tau = np.argmax(ok, axis=1) + tau_min
    # a parabola through the trough and its neighbours gives a lag between samples
    rows = np.arange(len(fr))
    y0, y1, y2 = cmnd[rows, tau - 1], cmnd[rows, tau], cmnd[rows, np.minimum(tau + 1, tau_max)]
    den = y0 - 2 * y1 + y2
    shift = np.clip(np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0.0), -1.0, 1.0)
    f0 = sr / (tau + shift)
    # unvoiced: no trough found, or more than 30 dB under the loudest frame
    level = 10 * np.log10(e0 / w + 1e-18)
    f0[~has | (level < level.max() - 30)] = 0.0
    return f0


def pitch(x, sr):
    """Median pitch of the voiced frames in Hz; None with under 0.1 s voiced."""
    f0 = yin_f0(x, sr)
    v = f0[f0 > 0]
    return float(np.median(v)) if len(v) >= 10 else None


def effort_db(x, sr) -> float:
    """Spectral balance: energy at 1 to 5 kHz against 50 Hz to 1 kHz, in dB.
    It rises as a voice is pushed toward a shout."""
    s = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    hi = s[(f >= 1000) & (f < 5000)].sum()
    lo = s[(f >= 50) & (f < 1000)].sum()
    return float(10 * np.log10((hi + 1e-12) / (lo + 1e-12)))


def level_db(x, sr) -> float:
    """Mean level of the sounding 10 ms frames (those within 25 dB of the loudest)."""
    n = max(1, int(HOP * sr))
    k = len(x) // n
    if k == 0:
        return -120.0
    rms = np.sqrt(np.mean(np.asarray(x[:k * n], dtype=np.float64).reshape(k, n) ** 2, axis=1))
    level = 20 * np.log10(rms + 1e-9)
    return float(np.mean(level[level > level.max() - 25]))


def hf_db(x, sr):
    """Energy at 8 to 16 kHz against 100 Hz to 8 kHz, in dB: how much of the
    top band a voice has. None under 32 kHz, where the band does not exist."""
    if sr < 32000 or len(x) < 1024:
        return None
    s = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64))) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    top = s[(f >= 8000) & (f < 16000)].sum()
    rest = s[(f >= 100) & (f < 8000)].sum()
    return float(10 * np.log10(top + 1e-12) - 10 * np.log10(rest + 1e-12))


def peak_db(x):
    """The highest sample in dBFS; None for an empty sound."""
    return float(20 * math.log10(max(float(np.abs(x).max()), 1e-9))) if len(x) else None


def loudness(x, rate):
    """Integrated loudness in LUFS (ITU-R BS.1770); None for silence or under 0.4 s."""
    import pyloudnorm
    if len(x) < int(0.4 * rate) + 1:
        return None
    v = float(pyloudnorm.Meter(rate).integrated_loudness(x.astype(np.float64)))
    return v if math.isfinite(v) else None


def span_in(spans, lo, hi):
    """(first speech, last speech, seconds of speech) inside [lo, hi), or None."""
    got = [(max(a, lo), min(b, hi)) for a, b in spans if min(b, hi) - max(a, lo) > 0.02]
    if not got:
        return None
    return got[0][0], got[-1][1], sum(b - a for a, b in got)


def mask(spans, dur, hop=HOP) -> np.ndarray:
    """Spans as one flag per 10 ms frame of `dur` seconds: True under a span."""
    m = np.zeros(int(math.ceil(dur / hop)) + 1, dtype=bool)
    for a, b in spans:
        m[int(a / hop):int(b / hop) + 1] = True
    return m


def overlap(spans_a, spans_b, dur) -> float:
    """Time both have speech over time either has (0 to 1)."""
    a, b = mask(spans_a, dur), mask(spans_b, dur)
    return float((a & b).sum() / max(1, (a | b).sum()))


def copy_peak(x, y):
    """How much of `x` is in `y` sample for sample: the highest normalised
    cross-correlation of `x` slid along `y`, 0 to 1. A copy of the original
    recording reads near 1 wherever it sits in `y`, the same words spoken by
    another voice near 0. None when `x` is under 0.2 s or silent."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < int(0.2 * SR16) or len(y) < n:
        return None
    ex = math.sqrt(float(np.sum(x * x)))
    if ex < 1e-4 * math.sqrt(n):
        return None
    # num: x against every position of y, by FFT; ey: y's energy under x there
    size = 1 << int(math.ceil(math.log2(len(y) + n)))
    num = np.fft.irfft(np.fft.rfft(y, size) * np.conj(np.fft.rfft(x, size)), size)[:len(y) - n + 1]
    c = np.concatenate([[0.0], np.cumsum(y * y)])
    ey = np.sqrt(np.maximum(c[n:] - c[:-n], 0.0))
    quiet = ey < 1e-4 * math.sqrt(n)        # near silence matches nothing
    ncc = np.abs(num) / (ex * np.where(quiet, 1.0, ey))
    ncc[quiet] = 0.0
    return float(min(1.0, ncc.max()))
