# Copyright 2026 VIDAIO.IO
# SPDX-License-Identifier: Apache-2.0
"""One clip: its script, the original dialogue and the voice tracks made for it.

Everything here is a measurement. Nothing is passed, failed or added up:
which numbers count, and from where, is set once listeners have rated dubs.

The path through this file:

    load_script(path)      the script file, checked, its file names made absolute
    Clip(script, models)   reads the dialogue, finds its speech, cuts each line
                           as the actor spoke it (_actors) and embeds the lines
                           that make up each speaker's voice profile
    clip.track(x, rate)    one voice track against the script: a row per line
                           and a block for the whole track
    clip.original()        the original dialogue through that same code
    run(...)               all of it, as the dictionary the command line writes

Every field of the output is described in README.md, "What comes out". The
constants below are quoted there: changing one changes the README and
sample/tos/measures.json with it (AGENTS.md, "Recipes").
"""
import json
import math
from pathlib import Path

import numpy as np

from . import sound
from .sound import SR16
from .text import word_similarity

REACH = 1.0          # a line's window reaches this far before its start and after its end
EARLY = 0.3          # ... and ends this long before the next line starts
SLOT_PADS = ((0.2, 0.3), (0.05, 0.1))   # two readings of a line's own slot, the better one kept
FOUND_PAD = 0.15     # around the speech found in a line's window, for its reading
MIN_CUT = 0.4        # speech this short gets no pitch, level or quality measure
MIN_VOICE = 1.0      # ... and under this no voice likeness and no language
MAX_CUT = 12.0       # a longer stretch is measured on its first 12 s
COPY_REACH = 0.5     # the copy check looks this far on either side of the line


class BadScript(ValueError):
    """A script that cannot be used; the message lists every problem found."""


def _r(v, n=3):
    """A number rounded for the output (3 places unless told); None stays None."""
    return None if v is None else round(float(v), n)


def load_script(path) -> dict:
    """Read and check a script file; file names in it are taken from its folder."""
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    bad = problems(s)
    if bad:
        raise BadScript(f"{path.name}:\n  " + "\n  ".join(bad))
    base = path.parent
    d = s["dialogue"]
    s["dialogue"] = ({k: str(base / v) for k, v in d.items()} if isinstance(d, dict) else str(base / d))
    s["entries"] = {k: str(base / v) for k, v in (s.get("entries") or {}).items()}
    s.setdefault("id", path.stem)
    s.setdefault("source_language", "en")
    return s


def problems(s) -> list[str]:
    """Everything wrong with a script, as sentences for its author; empty when
    it can be used. It checks the shape only and opens no sound file."""
    out = []
    if not isinstance(s, dict):
        return ["the script is a JSON object"]
    if not isinstance(s.get("language"), str) or not s["language"]:
        out.append('no "language" (the dub\'s, as a code: "es", "fr", "de", "pt", "ja")')
    lines = s.get("lines")
    if not isinstance(lines, list) or not lines:
        return out + ['no "lines"']
    prev = -math.inf
    for n, ln in enumerate(lines):
        if not isinstance(ln, dict):
            out.append(f"line {n}: not an object")
            continue
        a, e = ln.get("start"), ln.get("end")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (a, e)) or not 0 <= a < e:
            out.append(f"line {n}: \"start\" and \"end\" are seconds, start before end")
            continue
        if a < prev:
            out.append(f"line {n}: lines are in the order they start")
        prev = a
        if not isinstance(ln.get("speaker"), str) or not ln["speaker"]:
            out.append(f"line {n}: no \"speaker\"")
        if not ln.get("nonverbal") and not (isinstance(ln.get("text"), str) and ln["text"].strip()):
            out.append(f"line {n}: no \"text\" (a cry or a laugh with no words is marked \"nonverbal\": true)")
    d = s.get("dialogue")
    if isinstance(d, dict):
        missing = sorted({ln.get("speaker") for ln in lines if isinstance(ln, dict)} - set(d))
        if missing:
            out.append(f"\"dialogue\" has no stem for {', '.join(map(str, missing))}")
    elif not isinstance(d, str) or not d:
        out.append('no "dialogue" (the original dialogue stem, or one stem per speaker)')
    if not isinstance(s.get("entries") or {}, dict):
        out.append('"entries" is {name: file}')
    return out


def windows(lines, dur) -> list[tuple[float, float]]:
    """For each line, the stretch of a track that belongs to it: from just
    before the actor starts to just before the next line, no two overlapping."""
    out, prev_b = [], 0.0
    for n, ln in enumerate(lines):
        a, e = ln["start"], ln["end"]
        nxt = lines[n + 1]["start"] if n + 1 < len(lines) else dur + 1.0
        b = min(e + REACH, max(nxt - EARLY, (a + e) / 2), dur)
        s = max(prev_b, a - REACH, 0.0)
        out.append((s, max(b, s)))
        prev_b = max(b, s)
    return out


def _voice_measures(x16, x, rate, a, b) -> dict:
    """Pitch, effort, level and top band of the stretch from `a` to `b`.
    Pitch, effort and level are taken at 16 kHz (`x16`), the top band from
    the sound at its own rate (`x`): 8 to 16 kHz does not exist at 16 kHz."""
    c16 = sound.cut(x16, SR16, a, b)
    return {"f0": _r(sound.pitch(c16, SR16), 1), "effort": _r(sound.effort_db(c16, SR16), 2),
            "level": _r(sound.level_db(c16, SR16), 2), "hf": _r(sound.hf_db(sound.cut(x, rate, a, b), rate), 2)}


class Clip:
    """A script with its original dialogue, measured once; then any number of
    voice tracks against it.

    What it holds once made:

        lines             the script's lines (copies)
        lang, src_lang    the dub's language and the original's, as codes
        x, rate, channels the original dialogue, mono, at its own rate
        x16               the same at 16 kHz
        stems, stems16    {speaker: sound} when the script gave one stem per
                          speaker, else None; `x` is then their sum
        dur               the clip's length in seconds
        windows           each line's window in a track (windows(), above)
        speech            where the original has speech: [(start, end), ...]
        actor             per line, the actor's own measures (lines[n].actor)
        emb               {line number: embedding} of the lines that are in
                          a speaker's voice profile
    """

    def __init__(self, script, models, log=None):
        self.script, self.models = script, models
        self.log = log or (lambda *_a: None)
        self.lines = [dict(ln) for ln in script["lines"]]
        self.lang, self.src_lang = script["language"], script["source_language"]
        d = script["dialogue"]
        if isinstance(d, dict):
            stems = {k: sound.read(p) for k, p in d.items()}
            rates = {rate for _x, rate, _c in stems.values()}
            if len(rates) != 1:
                raise BadScript("the speakers' stems have different sample rates")
            self.rate = rates.pop()
            n = max(len(x) for x, _rate, _c in stems.values())
            self.stems = {k: np.pad(x, (0, n - len(x))) for k, (x, _rate, _c) in stems.items()}
            self.x = np.sum(list(self.stems.values()), axis=0).astype(np.float32)
            self.channels = 1
        else:
            self.x, self.rate, self.channels = sound.read(d)
            self.stems = None
        self.x16 = sound.to16k(self.x, self.rate)
        self.stems16 = {k: sound.to16k(x, self.rate) for k, x in self.stems.items()} if self.stems else None
        self.dur = len(self.x) / self.rate
        self.windows = windows(self.lines, self.dur)
        self.speech = models.speech(self.x16)
        self._actors()

    def _own(self, speaker):
        """(16 kHz, full rate) sound a speaker's lines are cut from."""
        if self.stems:
            return self.stems16[speaker], self.stems[speaker]
        return self.x16, self.x

    def _actors(self):
        """Each line as the actor spoke it, cut at the script's own times."""
        m = self.models
        spans = {k: m.speech(x) for k, x in self.stems16.items()} if self.stems else None
        self.actor, self.emb = [], {}
        for n, ln in enumerate(self.lines):
            a, e = ln["start"], ln["end"]
            x16, x = self._own(ln["speaker"])
            sp = sound.span_in(spans[ln["speaker"]] if spans else self.speech, a - 0.1, e + 0.1)
            row = {"seconds": _r(e - a), "speech_share": _r(min(1.0, sp[2] / (e - a)) if sp else 0.0)}
            c16 = sound.cut(x16, SR16, a, e)
            if e - a >= MIN_CUT:
                row.update(_voice_measures(x16, x, self.rate, a, e))
                row["quality"] = _r(m.quality(c16))
            profile = e - a >= MIN_VOICE and not ln.get("nonverbal")
            if profile:
                self.emb[n] = m.embed(c16)
            row["in_profile"] = profile
            self.actor.append(row)
        self.log(f"original: {len(self.lines)} lines, {len(self.emb)} of them in a voice profile")

    def profile(self, speaker, without=None):
        """A speaker's voice: the mean embedding of their lines of 1 s and
        more, optionally without one line. None when no line is left."""
        got = [e for n, e in self.emb.items() if self.lines[n]["speaker"] == speaker and n != without]
        if not got:
            return None
        v = np.mean(got, axis=0)
        return v / (np.linalg.norm(v) + 1e-12)

    def speakers(self) -> dict:
        """Per speaker: the number of lines, the seconds they add up to, how
        many are in the voice profile and the median of the lines' pitches
        (the output's clip.speakers)."""
        out = {}
        for n, ln in enumerate(self.lines):
            s = out.setdefault(ln["speaker"], {"lines": 0, "seconds": 0.0, "profile_lines": 0, "f0": []})
            s["lines"] += 1
            s["seconds"] += ln["end"] - ln["start"]
            s["profile_lines"] += n in self.emb
            if self.actor[n].get("f0"):
                s["f0"].append(self.actor[n]["f0"])
        for s in out.values():
            f0 = s.pop("f0")
            s["seconds"] = _r(s["seconds"])
            s["f0_median"] = _r(np.median(f0), 1) if f0 else None
        return out

    # ------------------------------------------------------------ one track

    def reading(self, x16, start, end, text, lang) -> dict:
        """A line read from its own slot in the track: two cuts a little
        wider than the slot, and the reading nearer the script kept."""
        best = {"heard": "", "sim": 0.0}
        for n, (before, after) in enumerate(SLOT_PADS):
            heard = self.models.hear(sound.cut(x16, SR16, start - before, end + after), lang)
            sim = word_similarity(text, heard) if heard else 0.0
            if n == 0 or sim > best["sim"]:
                best = {"heard": heard, "sim": sim}
            if best["sim"] >= 1.0:
                break                   # the second reading could not change it
        return {"heard": best["heard"], "sim": _r(best["sim"])}

    def track(self, x, rate, channels=1, original=False) -> dict:
        """Measure one voice track against the script. With `original`, the
        track is the original dialogue itself: it is read against the source
        text in the source language, and each line's voice is compared with
        its speaker's profile made without that line."""
        m = self.models
        lang = self.src_lang if original else self.lang
        x16 = sound.to16k(x, rate)
        dur = len(x) / rate
        spans = m.speech(x16)
        rows = []
        for n, (ln, (lo, hi)) in enumerate(zip(self.lines, self.windows, strict=True)):
            a, e = ln["start"], ln["end"]
            text = (ln.get("source") if original else ln.get("text")) or ""
            row = {"idx": n, "speech": None, "words": None}
            sp = sound.span_in(spans, lo, hi)
            # the script's words are read in the line's own slot, speech found or not
            if text.strip() and not ln.get("nonverbal"):
                row["words"] = {"slot": self.reading(x16, a, e, text, lang), "found": None}
            # everything else is measured on the speech found in the line's window
            if sp:
                d0, d1, voiced = sp
                row["speech"] = {"start": _r(d0), "end": _r(d1), "voiced": _r(voiced)}
                if row["words"]:
                    heard = m.hear(sound.cut(x16, SR16, d0 - FOUND_PAD, d1 + FOUND_PAD), lang)
                    row["words"]["found"] = {"heard": heard,
                                             "sim": _r(word_similarity(text, heard) if heard else 0.0)}
                stop = min(d1, d0 + MAX_CUT)
                c16 = sound.cut(x16, SR16, d0, stop)
                if d1 - d0 >= MIN_CUT:
                    row.update(_voice_measures(x16, x, rate, d0, stop))
                    row["quality"] = _r(m.quality(c16))
                if d1 - d0 >= MIN_VOICE:
                    got, p = m.language(c16)
                    row["language"] = {"id": got, "p": _r(p)}
                    e_line = m.embed(c16)
                    voice = {}
                    for spk in sorted({ln2["speaker"] for ln2 in self.lines}):
                        prof = self.profile(spk, without=n if original else None)
                        if prof is not None:
                            voice[spk] = _r(float(e_line @ prof))
                    row["voice"] = voice
                full = sound.cut(x, rate, d0, d1)
                row["clipped"] = bool(len(full) and np.mean(np.abs(full) >= 0.999) > 1e-4)
            if row["words"]:
                sims = [r["sim"] for r in (row["words"]["slot"], row["words"]["found"]) if r]
                row["words"]["sim"] = max(sims)
            # how much of the actor's own recording of the line is in the track
            own16, _own = self._own(ln["speaker"])
            row["copy"] = _r(sound.copy_peak(sound.cut(own16, SR16, a, e),
                                             sound.cut(x16, SR16, a - COPY_REACH, e + COPY_REACH)))
            rows.append(row)

        # the track as a whole
        inside = sound.mask([w for w in self.windows if w[1] > w[0]], max(dur, self.dur))
        said = sound.mask(spans, max(dur, self.dur))
        info = {"seconds": _r(dur), "seconds_diff": _r(dur - self.dur), "rate": rate, "channels": channels,
                "lufs": _r(sound.loudness(x, rate), 2), "peak_db": _r(sound.peak_db(x), 2),
                "speech": [[_r(a), _r(b)] for a, b in spans],
                "speech_seconds": _r(sum(b - a for a, b in spans)),
                "speech_outside_lines": _r(float((said & ~inside).sum()) * sound.HOP),
                "overlap_with_original": _r(sound.overlap(self.speech, spans, max(dur, self.dur))),
                "lines_with_speech": sum(1 for r in rows if r["speech"])}
        return {"track": info, "lines": rows}

    def file(self, path) -> dict:
        """Measure the voice track in a sound file (see track())."""
        x, rate, channels = sound.read(path)
        return self.track(x, rate, channels)

    def original(self) -> dict:
        """The original dialogue, measured as if it were an entry (see track())."""
        return self.track(self.x, self.rate, self.channels, original=True)

    def header(self) -> dict:
        """The part of the output no entry changes: the clip block, and the
        script's lines with their windows and the actor's own measures."""
        lines = []
        for n, (ln, w) in enumerate(zip(self.lines, self.windows, strict=True)):
            lines.append({"idx": n, "speaker": ln["speaker"], "start": ln["start"], "end": ln["end"],
                          "text": ln.get("text"), "source": ln.get("source"),
                          "nonverbal": bool(ln.get("nonverbal")),
                          "window": [_r(w[0]), _r(w[1])], "actor": self.actor[n]})
        return {"clip": {"id": self.script["id"], "language": self.lang, "source_language": self.src_lang,
                         "seconds": _r(self.dur), "rate": self.rate,
                         "per_speaker_stems": bool(self.stems),
                         "speech": [[_r(a), _r(b)] for a, b in self.speech],
                         "speakers": self.speakers()},
                "lines": lines}


def run(script, entries, models, original=True, log=None) -> dict:
    """Measure a clip's original and every entry. `entries` is {name: file}.

    Returns the whole output (README.md, "What comes out"): `clip`, `lines`,
    `original` (unless switched off), `entries` and `tool`, which says what
    ran. The command line adds tool.seconds.all."""
    log = log or (lambda *_a: None)
    clip = Clip(script, models, log=log)
    out = clip.header()
    if original:
        out["original"] = clip.original()
        log(f"original as an entry: {out['original']['track']['lines_with_speech']} lines with speech")
    out["entries"] = {}
    for name, path in entries.items():
        got = clip.file(path)
        got["file"] = Path(path).name
        out["entries"][name] = got
        log(f"{name}: {got['track']['lines_with_speech']} of {len(clip.lines)} lines with speech")
    from . import __version__
    out["tool"] = {"name": "measure", "version": __version__, **models.describe()}
    return out
