"""The dubbing score: checks on each script line's measured values, a pass rate per aspect.

Dependency-light (pydantic and the standard library), like the other ``*_formula`` modules:
packet models and auditors import it without the audio stack.

The measurements come from :mod:`vidaio.scoring.dubbing_measure`: for every line of the
script, what a recogniser reads in the entry's voice track, whose voice it sounds like, how
clean it is and where it starts and ends. That tool decides nothing. The decision is made
here, and this module holds NO limit of its own: every number is a :class:`DubbingRules`
value anchored in the competition manifest. The rules are fitted to listeners' ratings
before a competition is created (measure, rate, fit, freeze), so nothing here is a default.

    line value   a number taken from the measurements of one line (:data:`LINE_VALUES`)
    check        a line value with limits: absolute ones, and ones written against the
                 original's own value on that line
    aspect       a named group of checks; a line passes it when every check passes
    pass rate    passed lines / lines the aspect applies to
    final        the geometric mean of the aspects' pass rates, 0 on a broken track limit

**The original is the yardstick.** Every item carries the tool's measurement of its own
original dialogue, made with the same tool, runtime and script as an entry's and sealed with
the item. It decides, for every line and every check, whether the check applies at all:

    the original has the value, the entry has it      the limits decide
    the original has the value, the entry does not    the check FAILS
    the original does not have the value              the check is left out on this line

So an entry cannot take a line out of an aspect by leaving nothing to measure there (staying
silent, speaking for half a second): the lines an aspect counts are the same for every entry
of an item, and they are the lines the actors themselves could be measured on. No rule can
turn this off. A shouted line on which even the actors have no speech found is left out for
everybody, and a limit may be written against the original's own value (the quality at least
the original's minus half a point; the length within a ratio of the original's) where an
absolute number would be wrong for such lines.

An aspect that applies to no line of an item is left out of that item's mean;
:func:`score_dubbing` refuses an item on which no aspect applies to any line. That depends
on the item and the rules alone, never on the entry, and :func:`rules_problems` finds it
before a competition is anchored, together with rules the original itself fails and rules
under which an entry that says nothing would score.

An auditor measures the same track again and compares value by value
(:func:`compare_breakdowns`). The comparison is exact unless the manifest states a
tolerance for a value (:func:`audit_tolerances`); a packet is accepted when its values
agree with the auditor's AND its own verdicts and score follow from its own values
(:func:`rescore`). With a stated tolerance a pass or fail may differ between the two where
a value lies within its tolerance of the limit: every such verdict is reported.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, Field, field_validator, model_validator

from vidaio.scoring.finite import require_finite

__all__ = [
    "LINE_VALUES",
    "TRACK_MEASURES",
    "VALUE_RANGES",
    "AspectRule",
    "DubbingAspect",
    "DubbingBreakdown",
    "DubbingComparison",
    "DubbingLine",
    "DubbingRules",
    "LineCheck",
    "TrackLimits",
    "AUDIT_MAX_FLIPS_CEILING",
    "AUDIT_TOLERANCE_CEILING",
    "VALUE_PLACES",
    "audit_tolerances",
    "check_label",
    "check_lines",
    "compare_breakdowns",
    "handed_back_problems",
    "line_values",
    "plain_words",
    "same_words",
    "original_failed_share",
    "original_share",
    "rescore",
    "rules_digest",
    "rules_json",
    "rules_problems",
    "score_dubbing",
    "score_original",
    "score_silent",
]

#: Every value a check may name, and what it is. All of them come from one line's row in the
#: measurement output and that line's entry in the script (its times, its speaker, the
#: actor's own measures). ``None`` means "could not be measured on this line" (too short, no
#: speech found, no words), never zero.
LINE_VALUES: Mapping[str, str] = {
    "speech": "1 when speech was found in the line's window, else 0",
    "words.sim": "how close the best reading of the line is to the script, 0 to 1",
    "words.slot_sim": "the same for the reading of the line's own time slot only",
    "words.found_sim": "the same for the reading of the speech found in the line's window",
    "language.match": "1 when the found speech is taken for the dub's language, else 0",
    "voice.own": "likeness of the found speech to the line's own speaker, cosine",
    "voice.margin": "voice.own minus the likeness to the most similar other speaker",
    "quality": "predicted listener rating of the found speech, 1 to 5",
    "quality.vs_actor": "quality minus the same measure of the actor's own line",
    "timing.start": "seconds the speech starts after the actor does (negative: early)",
    "timing.end": "seconds the speech ends after the actor does (negative: early)",
    "timing.length_ratio": "length of the found speech over the length of the actor's line",
    "pitch.semitones": "median pitch against the actor's own line, in semitones",
    "effort.vs_actor": "vocal effort (spectral balance, dB) minus the actor's own line's",
    "hf": "energy of the top band (8 to 16 kHz) against the band below, dB",
    "copy": "how much of the actor's own recording of the line is in the track, 0 to 1",
    "clipped": "1 when the line's samples sit at full scale, else 0",
}

#: The values that are bounded by what they are (a flag, a similarity, a share). A limit
#: that no value in the range can break is refused: a check has to be able to fail.
VALUE_RANGES: Mapping[str, tuple[float, float]] = {
    "speech": (0.0, 1.0),
    "words.sim": (0.0, 1.0),
    "words.slot_sim": (0.0, 1.0),
    "words.found_sim": (0.0, 1.0),
    "language.match": (0.0, 1.0),
    "copy": (0.0, 1.0),
    "clipped": (0.0, 1.0),
}

#: The two measures of the whole voice track, as the breakdown names them.
TRACK_MEASURES = ("length_difference_seconds", "speech_outside_lines_seconds")

#: The tool writes its values to this many decimal places. A value this module derives
#: from them (a difference, a ratio, a pitch interval) is rounded the same way before it
#: is recorded or compared, so that no last digit of a machine's arithmetic is sealed.
VALUE_PLACES = 3
#: The most a manifest may state as an audit tolerance for any value: five steps of the
#: last digit the values are written to. A tolerance is room for the validator too.
AUDIT_TOLERANCE_CEILING = 0.005
#: The most verdicts a manifest may let differ at their limit before a packet is disputed.
AUDIT_MAX_FLIPS_CEILING = 3

#: Line values that say nothing about the original measured as an entry: it IS the actor's
#: recording, at the actor's own times.
_ORIGINAL_SKIPS = frozenset({"copy"})


class LineCheck(BaseModel):
    """Limits on one measured value of a line.

    ``min`` and ``max`` are absolute. The other four are written against the original's
    own value on the same line: ``min_vs_original`` and ``max_vs_original`` bound the
    entry's value minus the original's, ``min_ratio_to_original`` and
    ``max_ratio_to_original`` bound the entry's value over the original's.

    A limit against the original takes the original's own reading as true, and a
    reading can be wrong (a pitch an octave off). So a check with such a limit states
    the range in which the original's value is believed, ``original_min`` to
    ``original_max``: on a line where the original's value lies outside it (or is not
    above zero, for a ratio), the whole check is left out.

    A check with fixed limits only may state the same range. It then says where the
    check is read at all: on a line where the original's own value lies outside it (a
    start the tool reads 0.3 s early because the line before runs into it) the fixed
    limit is left out for every entry, instead of failing everybody there. The range
    is stated whole (both ends) or not at all, and a check without one is read on
    every line the original has the value on, as it always was.

    ``must_apply`` makes the check a condition for the line being scored at all: on a
    line where it cannot be applied (the original has no such value, or one outside the
    stated range) the line is left out of the check's aspect, and of every aspect when
    that aspect is a gate. This is how rules say "the words AND the language, where a
    language could be read; a line with no language reading is not scored"."""

    model_config = {"frozen": True, "extra": "forbid"}

    value: str
    min: float | None = Field(default=None, allow_inf_nan=False)
    max: float | None = Field(default=None, allow_inf_nan=False)
    min_vs_original: float | None = Field(default=None, allow_inf_nan=False)
    max_vs_original: float | None = Field(default=None, allow_inf_nan=False)
    min_ratio_to_original: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_ratio_to_original: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    original_min: float | None = Field(default=None, allow_inf_nan=False)
    original_max: float | None = Field(default=None, allow_inf_nan=False)
    must_apply: bool = False

    @field_validator("value")
    @classmethod
    def _known_value(cls, value: str) -> str:
        if value not in LINE_VALUES:
            raise ValueError(f"unknown line value {value!r}; known: {', '.join(LINE_VALUES)}")
        return value

    @model_validator(mode="after")
    def _has_a_limit_that_can_be_broken(self) -> "LineCheck":
        pairs = (
            ("min", "max"),
            ("min_vs_original", "max_vs_original"),
            ("min_ratio_to_original", "max_ratio_to_original"),
        )
        if all(getattr(self, name) is None for pair in pairs for name in pair):
            raise ValueError(f"check on {self.value!r} has no limit")
        for low, high in pairs:
            a, b = getattr(self, low), getattr(self, high)
            if a is not None and b is not None and a > b:
                raise ValueError(f"check on {self.value!r} has {low} above {high}")
        if not self._can_fail():
            raise ValueError(
                f"check on {self.value!r} cannot fail: no value it can take breaks a limit"
            )
        stated = (self.original_min, self.original_max)
        if self.relative and None in stated:
            raise ValueError(
                f"check on {self.value!r} has a limit against the original: it states the "
                "range in which the original's own value is believed (original_min, "
                "original_max)"
            )
        if stated != (None, None):
            # beside a limit against the original or beside fixed limits alone: the
            # range is stated whole, and it is a range
            if None in stated:
                raise ValueError(
                    f"check on {self.value!r} states one end of the range for the original's "
                    "value: original_min and original_max are stated together"
                )
            if self.original_min > self.original_max:
                raise ValueError(f"check on {self.value!r} has original_min above original_max")
            # a range the original's value can never lie in makes the check apply to no
            # line of any item: it would stand in a manifest and limit nothing
            lo, hi = VALUE_RANGES.get(self.value, (-math.inf, math.inf))
            if self.original_max < lo or self.original_min > hi:
                raise ValueError(
                    f"check on {self.value!r} states a range for the original's value "
                    f"({self.original_min:g} to {self.original_max:g}) that no value of it lies in "
                    f"({lo:g} to {hi:g}): the check could apply to no line"
                )
            ratio = self.min_ratio_to_original is not None or self.max_ratio_to_original is not None
            if ratio and not self.original_max > 0:
                raise ValueError(
                    f"check on {self.value!r} holds a ratio to the original's value and believes "
                    "it only where it is not above zero: a ratio is left out there, so the check "
                    "could apply to no line"
                )
        return self

    @property
    def relative(self) -> bool:
        """Whether a limit of the check is written against the original's value."""
        return any(
            getattr(self, name) is not None
            for name in ("min_vs_original", "max_vs_original", "min_ratio_to_original",
                         "max_ratio_to_original")
        )  # fmt: skip

    def _can_fail(self) -> bool:
        """Whether some value the measure can take breaks one of the limits."""
        lo, hi = VALUE_RANGES.get(self.value, (-math.inf, math.inf))
        if (self.min is not None and self.min > lo) or (self.max is not None and self.max < hi):
            return True
        # the entry's value minus the original's lies between lo - hi and hi - lo
        if (self.min_vs_original is not None and self.min_vs_original > lo - hi) or (
            self.max_vs_original is not None and self.max_vs_original < hi - lo
        ):
            return True
        if self.min_ratio_to_original is not None and self.min_ratio_to_original > 0:
            return True
        return self.max_ratio_to_original is not None

    def verdict(self, value: float | None, original: float | None) -> bool | None:
        """Pass or fail for one line, or ``None`` when the check is left out there.

        ``original`` is the same value of the item's own original dialogue on that
        line. Without it there is no yardstick and the check is left out, whatever the
        entry has; so it is when the check states a range for the original's value and
        the original's value lies outside it (or is not above zero, for a ratio). Where
        the check applies, an entry that has no value fails."""
        if original is None:
            return None
        if self.original_min is not None and not self.original_min <= original <= self.original_max:
            return None
        ratio = self.min_ratio_to_original is not None or self.max_ratio_to_original is not None
        if ratio and not original > 0:
            return None
        if value is None:
            return False
        if self.min is not None and value < self.min:
            return False
        if self.max is not None and value > self.max:
            return False
        difference = _settled(value - original)
        if self.min_vs_original is not None and difference < self.min_vs_original:
            return False
        if self.max_vs_original is not None and difference > self.max_vs_original:
            return False
        if ratio:
            share = _settled(value / original)
            if self.min_ratio_to_original is not None and share < self.min_ratio_to_original:
                return False
            if self.max_ratio_to_original is not None and share > self.max_ratio_to_original:
                return False
        return True


class AspectRule(BaseModel):
    """A named group of checks. A line passes the aspect when every check that applies to
    it passes; a line on which no check applies is left out of the aspect."""

    model_config = {"frozen": True, "extra": "forbid"}

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,23}$")
    #: Which script lines the aspect looks at: lines with words, wordless cries, or both.
    lines: Literal["worded", "nonverbal", "all"] = "worded"
    checks: tuple[LineCheck, ...] = Field(min_length=1)
    #: A gate: a line that fails this aspect fails every aspect that counts it. An
    #: aspect's score is its pass rate, so without a gate a track that passes one aspect
    #: on some lines and another aspect on other lines scores on both; with the words
    #: (and the language) as a gate, a line that was not said in the dub's language
    #: counts for nothing.
    gate: bool = False


class TrackLimits(BaseModel):
    """Limits on the voice track as a whole. Breaking one scores the item 0."""

    model_config = {"frozen": True, "extra": "forbid"}

    #: The track's length may differ from the clip's by this many seconds at most.
    max_length_difference_seconds: float = Field(ge=0, allow_inf_nan=False)
    #: Seconds of speech that lie in no line's window, at most.
    max_speech_outside_lines_seconds: float = Field(ge=0, allow_inf_nan=False)


class DubbingRules(BaseModel):
    """What a competition's manifest anchors: the aspects, their checks and the track limits."""

    model_config = {"frozen": True, "extra": "forbid"}

    rules_version: Literal[1] = 1
    aspects: tuple[AspectRule, ...] = Field(min_length=1)
    track: TrackLimits

    @model_validator(mode="after")
    def _unique_aspects(self) -> "DubbingRules":
        names = [a.name for a in self.aspects]
        if len(set(names)) != len(names):
            raise ValueError("aspect names must be unique")
        return self


class DubbingLine(BaseModel):
    """One script line of the audit-recompute record: the entry's values, the original's
    values they were held against, and each aspect's verdict (``None``: the aspect does
    not look at this line, or the original has nothing there to hold an entry to)."""

    model_config = {"frozen": True}

    idx: int
    nonverbal: bool
    #: the line is said the same in the dub as in the original: left out of every aspect
    same_text: bool = False
    values: dict[str, float | None]
    #: the same values of the item's own original dialogue on this line: the yardstick
    original: dict[str, float | None]
    passed: dict[str, bool | None]


class DubbingAspect(BaseModel):
    """One aspect's pass rate on an item; ``rate`` is ``None`` when it applied to no line."""

    model_config = {"frozen": True}

    name: str
    applicable: int
    passed: int
    rate: float | None


class DubbingBreakdown(BaseModel):
    """Every term of the dubbing score of one item: the audit-recompute record."""

    model_config = {"frozen": True}

    kind: Literal["dubbing"] = "dubbing"
    rules_version: int
    #: version of the measurement tool that produced the values (its ``tool.version``)
    measure_version: str
    #: commitment to everything the measurement ran under (the tool's files, the model
    #: hashes, precision, threads, environment: vidaio/scoring_worker/dubbing_runtime.py);
    #: ``None`` when the caller measured outside a committed runtime
    measure_runtime: str | None = None
    #: the language the lines were read in
    language: str | None = None
    lines: tuple[DubbingLine, ...]
    aspects: tuple[DubbingAspect, ...]
    length_difference_seconds: float
    speech_outside_lines_seconds: float
    #: codes of the track limits the entry broke; any of them makes ``final`` 0
    violations: tuple[str, ...]
    final: float

    @field_validator("final")
    @classmethod
    def _final_bounded(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"final must be finite, got {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"final must be in [0, 1], got {value!r}")
        return value


def _number(name: str, value: Any) -> float | None:
    """A value of the item itself (the script, the actor's own measures) as a finite
    float, or ``None`` when it was not measured. One that is not finite is an error: the
    item is the validator's."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    return require_finite(name, float(value))


def _measured(name: str, value: Any) -> float | None:
    """A value measured on a track as a finite float, or ``None`` when it was not
    measured. A number that is not finite counts as not measured: what a track makes the
    tool write must never stop the scoring, and a value that is not there fails wherever
    the original has it."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number or null, got {value!r}")
    number = float(value)
    return number + 0.0 if math.isfinite(number) else None  # + 0.0: zero has one sign


def _settled(value: float) -> float:
    """A value derived here, as it is recorded: rounded like the tool's own values, and
    zero written one way."""
    return round(value, VALUE_PLACES) + 0.0


def plain_words(text: str | None) -> str:
    """Words only: case folded, punctuation and spacing dropped."""
    import unicodedata

    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text or "").casefold() if ch.isalnum()
    )


def same_words(line: Mapping[str, Any]) -> bool:
    """Whether a worded line is said the same in the dub as in the original (its target
    text is its source text, up to case and punctuation). Nothing measured tells a dub
    of such a line from the original's own recording of it, so it is left out of every
    aspect."""
    if line.get("nonverbal"):
        return False
    text = plain_words(line.get("text"))
    return bool(text) and text == plain_words(line.get("source"))


def line_values(
    script_line: Mapping[str, Any],
    row: Mapping[str, Any],
    *,
    language: str,
) -> dict[str, float | None]:
    """Every :data:`LINE_VALUES` entry for one line.

    ``script_line`` is the line's entry in the measurement output's ``lines`` (speaker,
    start, end and the ``actor`` block); ``row`` is the same line in an entry's ``lines``;
    ``language`` is the language the speech has to be in."""
    start = require_finite("line.start", float(script_line["start"]))
    end = require_finite("line.end", float(script_line["end"]))
    if not end > start:
        raise ValueError(f"line {script_line.get('idx')} ends before it starts")
    speaker = script_line["speaker"]
    actor = script_line.get("actor") or {}
    speech = row.get("speech")
    words = row.get("words") or {}
    voice = row.get("voice") or {}
    detected = row.get("language")

    out: dict[str, float | None] = dict.fromkeys(LINE_VALUES)
    out["speech"] = 1.0 if speech else 0.0
    if words:
        out["words.sim"] = _measured("words.sim", words.get("sim"))
        out["words.slot_sim"] = _measured("words.slot.sim", (words.get("slot") or {}).get("sim"))
        out["words.found_sim"] = _measured("words.found.sim", (words.get("found") or {}).get("sim"))
    if detected:
        out["language.match"] = 1.0 if detected.get("id") == language else 0.0
    own = _measured("voice.own", voice.get(speaker))
    out["voice.own"] = own
    others = [_measured(f"voice.{k}", v) for k, v in voice.items() if k != speaker]
    others = [v for v in others if v is not None]
    if own is not None and others:
        out["voice.margin"] = _settled(own - max(others))
    quality = _measured("quality", row.get("quality"))
    out["quality"] = quality
    actor_quality = _number("actor.quality", actor.get("quality"))
    if quality is not None and actor_quality is not None:
        out["quality.vs_actor"] = _settled(quality - actor_quality)
    if speech:
        s0 = _measured("speech.start", speech.get("start"))
        s1 = _measured("speech.end", speech.get("end"))
        if s0 is not None and s1 is not None:
            out["timing.start"] = _settled(s0 - start)
            out["timing.end"] = _settled(s1 - end)
            out["timing.length_ratio"] = _settled((s1 - s0) / (end - start))
    f0, actor_f0 = _measured("f0", row.get("f0")), _number("actor.f0", actor.get("f0"))
    if f0 is not None and actor_f0 is not None and f0 > 0 and actor_f0 > 0:
        out["pitch.semitones"] = _settled(12.0 * math.log2(f0 / actor_f0))
    effort = _measured("effort", row.get("effort"))
    actor_effort = _number("actor.effort", actor.get("effort"))
    if effort is not None and actor_effort is not None:
        out["effort.vs_actor"] = _settled(effort - actor_effort)
    out["hf"] = _measured("hf", row.get("hf"))
    out["copy"] = _measured("copy", row.get("copy"))
    if "clipped" in row and row["clipped"] is not None:
        out["clipped"] = 1.0 if row["clipped"] else 0.0
    return out


def _applies(aspect: AspectRule, nonverbal: bool) -> bool:
    return aspect.lines == "all" or (aspect.lines == "nonverbal") == nonverbal


def lines_that_may_count(script_lines: Sequence[Mapping[str, Any]], rules: DubbingRules) -> int:
    """How many lines of a script some aspect of ``rules`` may count, known from the script
    alone: a line said the same in both languages is left out of every aspect, and an
    aspect counts only the kind of line it is for. Measuring can leave out more lines
    (a check that must apply and cannot), never fewer, so an item on which this is 0
    has nothing that can be scored, whatever the tool finds."""
    return sum(
        1
        for line in script_lines
        if not same_words(line)
        and any(_applies(aspect, bool(line.get("nonverbal"))) for aspect in rules.aspects)
    )


def _decide(
    *,
    values: Sequence[Mapping[str, float | None]],
    originals: Sequence[Mapping[str, float | None]],
    nonverbal: Sequence[bool],
    rules: DubbingRules,
    skip: frozenset[str],
    length_difference: float,
    outside: float,
    enforce_track_limits: bool,
    measure_version: str,
    measure_runtime: str | None,
    language: str | None,
    same_text: Sequence[bool],
    wordless_lines: bool = True,
) -> DubbingBreakdown:
    """Verdicts, pass rates and the final score from the lines' values and the original's.
    Everything a score depends on enters here: an auditor calls it on a packet's own
    values. ``same_text`` marks the lines said the same in both languages (left out of
    every aspect); ``wordless_lines`` false leaves the wordless lines out altogether."""
    lines: list[DubbingLine] = []
    counts = {a.name: [0, 0] for a in rules.aspects}  # name -> [applicable, passed]
    for n, (line, original, wordless, same) in enumerate(
        zip(values, originals, nonverbal, same_text, strict=True)
    ):
        passed: dict[str, bool | None] = {}
        unscored = bool(same)  # the line is left out of every aspect
        for aspect in rules.aspects:
            verdict: bool | None = None
            if not same and _applies(aspect, wordless) and (wordless_lines or not wordless):
                results = [
                    (c, c.verdict(line[c.value], original[c.value]))
                    for c in aspect.checks
                    if c.value not in skip
                ]
                if any(c.must_apply and v is None for c, v in results):
                    # a check the line's scoring depends on cannot be applied here
                    unscored = unscored or aspect.gate
                else:
                    verdicts = [v for _c, v in results if v is not None]
                    if verdicts:
                        verdict = all(verdicts)
            passed[aspect.name] = verdict
        if unscored:
            passed = dict.fromkeys(passed)
        elif any(passed[a.name] is False for a in rules.aspects if a.gate):
            # a line that fails a gate fails every aspect that counts it
            passed = {name: (None if v is None else False) for name, v in passed.items()}
        for name, verdict in passed.items():
            if verdict is not None:
                counts[name][0] += 1
                counts[name][1] += int(verdict)
        lines.append(
            DubbingLine(
                idx=n, nonverbal=wordless, same_text=bool(same), values=dict(line),
                original=dict(original), passed=passed,
            )  # fmt: skip
        )

    aspects = tuple(
        DubbingAspect(
            name=a.name,
            applicable=counts[a.name][0],
            passed=counts[a.name][1],
            rate=(counts[a.name][1] / counts[a.name][0]) if counts[a.name][0] else None,
        )
        for a in rules.aspects
    )
    rates = [a.rate for a in aspects if a.rate is not None]
    if not rates:
        raise ValueError("no aspect applies to any line of this item: nothing can be scored")

    violations: list[str] = []
    if enforce_track_limits:
        if abs(length_difference) > rules.track.max_length_difference_seconds:
            violations.append("DUB_LENGTH_MISMATCH")
        if outside > rules.track.max_speech_outside_lines_seconds:
            violations.append("DUB_SPEECH_OUTSIDE_LINES")

    if violations or min(rates) <= 0.0:
        final = 0.0
    else:
        final = math.exp(sum(math.log(r) for r in rates) / len(rates))
    return DubbingBreakdown(
        rules_version=rules.rules_version,
        measure_version=measure_version,
        measure_runtime=measure_runtime,
        language=language,
        lines=tuple(lines),
        aspects=aspects,
        length_difference_seconds=length_difference,
        speech_outside_lines_seconds=outside,
        violations=tuple(violations),
        final=min(1.0, max(0.0, final)),
    )


def _values(
    script_lines: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], language: str
) -> list[dict[str, float | None]]:
    if len(rows) != len(script_lines):
        raise ValueError(f"the track has {len(rows)} lines, the script {len(script_lines)}")
    out = []
    for n, (script_line, row) in enumerate(zip(script_lines, rows, strict=True)):
        if row.get("idx", n) != n or script_line.get("idx", n) != n:
            raise ValueError(f"line {n} is out of order in the measurements")
        out.append(line_values(script_line, row, language=language))
    return out


def original_values(measures: Mapping[str, Any]) -> list[dict[str, float | None]]:
    """The yardstick: every line value of the item's original dialogue, measured as an
    entry and read against the source text in the source language. ``measures`` is the
    tool's output with its ``original`` block (what an item's sealed measurement holds)."""
    if "original" not in measures:
        raise ValueError("the measurement holds no original block: there is no yardstick")
    return _values(
        measures["lines"], measures["original"]["lines"], str(measures["clip"]["source_language"])
    )


def _score(
    measures: Mapping[str, Any],
    entry: Mapping[str, Any],
    originals: Sequence[Mapping[str, float | None]],
    rules: DubbingRules,
    *,
    language: str,
    skip: frozenset[str],
    enforce_track_limits: bool,
    runtime: str | None,
    wordless_lines: bool = True,
) -> DubbingBreakdown:
    script_lines = measures["lines"]
    values = _values(script_lines, entry["lines"], language)
    if len(originals) != len(values):
        raise ValueError(f"the original has {len(originals)} lines, the script {len(values)}")
    track = entry["track"]
    return _decide(
        values=values,
        originals=originals,
        nonverbal=[bool(line.get("nonverbal")) for line in script_lines],
        rules=rules,
        skip=skip,
        length_difference=require_finite("track.seconds_diff", float(track["seconds_diff"])) + 0.0,
        outside=require_finite(
            "track.speech_outside_lines", float(track["speech_outside_lines"])
        )
        + 0.0,
        enforce_track_limits=enforce_track_limits,
        measure_version=str((measures.get("tool") or {}).get("version", "")),
        measure_runtime=runtime,
        language=language,
        same_text=[same_words(line) for line in script_lines],
        wordless_lines=wordless_lines,
    )


def score_dubbing(
    *,
    measures: Mapping[str, Any],
    entry: Mapping[str, Any],
    original: Mapping[str, Any],
    rules: DubbingRules,
    runtime: str | None = None,
) -> DubbingBreakdown:
    """Score one entry's voice track on one item.

    ``measures`` is the measurement tool's output for the item (its ``clip`` and ``lines``
    blocks are used); ``entry`` is the entry's block in it (``track`` and ``lines``);
    ``original`` is the item's sealed measurement of its own dialogue (the tool's output
    with its ``original`` block): the yardstick; ``runtime`` is the commitment to what
    the measurement ran under, recorded as it is."""
    return _score(
        measures,
        entry,
        original_values(original),
        rules,
        language=str(measures["clip"]["language"]),
        skip=frozenset(),
        enforce_track_limits=True,
        runtime=runtime,
    )


def score_original(*, measures: Mapping[str, Any], rules: DubbingRules) -> DubbingBreakdown:
    """The item's own dialogue put through the same rules, as if the actors had entered.

    It is its own yardstick, so the limits written against the original hold by
    themselves and the absolute ones are what it can fail. Left out: the checks that say
    nothing about it (:data:`_ORIGINAL_SKIPS`), the track limits, and the wordless lines
    (there the original is the actor's own sound, and what rules ask of an entry on
    such a line, to stay silent or to make a sound of its own, is nothing the original
    can pass or fail). Rules are only worth anchoring when the original clears them."""
    originals = original_values(measures)
    return _score(
        measures,
        measures["original"],
        originals,
        rules,
        language=str(measures["clip"]["source_language"]),
        skip=_ORIGINAL_SKIPS,
        enforce_track_limits=False,
        runtime=None,
        wordless_lines=False,
    )


def score_silent(*, measures: Mapping[str, Any], rules: DubbingRules) -> DubbingBreakdown:
    """An entry that says nothing, scored against the item's original: no speech found on
    any line, nothing read, nothing measured. What rules have to score 0."""
    rows = []
    for n, (line, row) in enumerate(zip(measures["lines"], measures["original"]["lines"], strict=True)):
        silent: dict[str, Any] = {"idx": n, "speech": None, "words": None}
        if not line.get("nonverbal") and (line.get("text") or "").strip():
            silent["words"] = {"slot": {"heard": "", "sim": 0.0}, "found": None, "sim": 0.0}
        # nothing of the actor's recording is in silence, wherever the tool could look
        silent["copy"] = None if row.get("copy") is None else 0.0
        rows.append(silent)
    entry = {"track": {"seconds_diff": 0.0, "speech_outside_lines": 0.0}, "lines": rows}
    return _score(
        measures,
        entry,
        original_values(measures),
        rules,
        language=str(measures["clip"]["language"]),
        skip=frozenset(),
        enforce_track_limits=True,
        runtime=None,
    )


def check_lines(*, measures: Mapping[str, Any], rules: DubbingRules) -> dict[str, tuple[int, ...]]:
    """How many lines of an item each check is read on, for any entry: per aspect, one
    count per check, in the aspect's own order. ``measures`` is the item's measurement of
    its own original.

    Whether a check is read on a line depends on the item and the rules alone, never on
    the entry: the line is one the aspect looks at and is not said the same in both
    languages; no check that must apply takes the line out (of its aspect, or of every
    aspect when that aspect is a gate); and the original has the check's value, inside
    the range the check states (above zero, for a ratio). An aspect's own count
    (:func:`score_silent`) is the lines on which at least one of its checks is read. A
    check that is read on no line of any item of a competition limits nothing in it."""
    originals = original_values(measures)
    counts = {aspect.name: [0] * len(aspect.checks) for aspect in rules.aspects}
    for line, original in zip(measures["lines"], originals, strict=True):
        if same_words(line):
            continue
        wordless = bool(line.get("nonverbal"))
        read: dict[str, list[bool]] = {}
        unscored = False
        for aspect in rules.aspects:
            if not _applies(aspect, wordless):
                continue
            # a verdict is None exactly where the check is left out, whatever the entry has
            applies = [check.verdict(None, original[check.value]) is not None for check in aspect.checks]
            if any(check.must_apply and not on for check, on in zip(aspect.checks, applies)):
                unscored = unscored or aspect.gate
                continue
            read[aspect.name] = applies
        if unscored:
            continue
        for name, applies in read.items():
            for n, on in enumerate(applies):
                counts[name][n] += int(on)
    return {name: tuple(found) for name, found in counts.items()}


def check_label(aspect: AspectRule, index: int) -> str:
    """How a check is named to a person: its aspect and its value, with its place among
    the aspect's checks when the aspect holds the value more than once."""
    value = aspect.checks[index].value
    same = [n for n, check in enumerate(aspect.checks) if check.value == value]
    place = f" (check {same.index(index) + 1} of {len(same)} on it)" if len(same) > 1 else ""
    return f"{aspect.name}: {value}{place}"


def original_failed_share(breakdown: DubbingBreakdown) -> float:
    """The share of the lines any aspect counts that fail at least one aspect."""
    counted = [line for line in breakdown.lines if any(v is not None for v in line.passed.values())]
    if not counted:
        return 0.0
    failed = sum(1 for line in counted if any(v is False for v in line.passed.values()))
    return failed / len(counted)


def original_share(*, measures: Mapping[str, Any], rules: DubbingRules) -> float:
    """The share of its own lines the item's original fails under ``rules``; 0 when the
    rules judge nothing of the original (they hold only checks that say nothing about
    it, or look at wordless lines only)."""
    try:
        return original_failed_share(score_original(measures=measures, rules=rules))
    except ValueError:
        return 0.0


def handed_back_problems(
    *, measures: Mapping[str, Any], handed_back: Mapping[str, Any], rules: DubbingRules
) -> list[str]:
    """Whether the item's own dialogue, handed back as an entry, scores under ``rules``.

    ``handed_back`` is the tool's measurement of the original dialogue stem as an ENTRY
    (read against the dub's text, in the dub's language); ``measures`` is the item's
    sealed measurement of its original. An entry holds that stem. The measure of how
    much of the actor's recording is in a track recognises it as it is and not a
    processed copy, so the stem is scored here as if that measure had seen nothing
    (every ``copy`` at 0), without the limits on the whole track and without the
    wordless lines (the stem keeps the actor's cries; an entry would mute them). It has
    to score exactly 0: rules under which it scores let an entry return the original.
    The problem names the lines the stem passes on, per aspect."""
    if not any(aspect.lines in ("worded", "all") for aspect in rules.aspects):
        # nothing over the worded lines: the stem's words cannot score under these rules
        # (rules of wordless lines alone are refused by the silent entry's check)
        return []
    rows = [{**row, "copy": None if row.get("copy") is None else 0.0} for row in handed_back["lines"]]
    try:
        got = _score(
            measures,
            {"track": handed_back["track"], "lines": rows},
            original_values(measures),
            rules,
            language=str(measures["clip"]["language"]),
            skip=frozenset(),
            enforce_track_limits=False,
            runtime=None,
            # the wordless lines are left out, as for the original itself: the raw stem
            # keeps the actor's cries, so an aspect over them would fail it there and
            # zero its score whatever the words gate does, and the guard would pass
            # without having tried the gate at all
            wordless_lines=False,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return [f"the rules cannot be applied to the item's own dialogue as an entry: {exc}"]
    if got.final <= 0.0:
        return []
    passing = "; ".join(
        f"{aspect.name} on lines "
        + ", ".join(str(line.idx) for line in got.lines if line.passed.get(aspect.name))
        for aspect in got.aspects
    )
    return [
        f"the item's own dialogue handed back as an entry scores {got.final:.3f}: it passes "
        f"{passing}"
    ]


def rules_problems(
    *,
    measures: Mapping[str, Any],
    rules: DubbingRules,
    max_original_failed_share: float,
    handed_back: Mapping[str, Any] | None = None,
) -> list[str]:
    """What is wrong with ``rules`` on one item, given the item's measurement of its own
    original (``measures``); empty when they can be anchored for it.

    * some aspect has to apply to some line (else nothing about an entry would be known);
    * the original must not fail more than ``max_original_failed_share`` of its own lines
      (rules the actors fail are wrong rules);
    * an entry that says nothing must score 0 (else not speaking would be a way to score);
    * the item's own dialogue handed back as an entry must score 0
      (:func:`handed_back_problems`; checked when ``handed_back`` is given).
    """
    try:
        silent = score_silent(measures=measures, rules=rules)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"the rules cannot be applied to the item: {exc}"]
    problems: list[str] = []
    share = original_share(measures=measures, rules=rules)
    if share > max_original_failed_share:
        own = score_original(measures=measures, rules=rules)
        failed = [
            f"line {line.idx} ({', '.join(a for a, v in line.passed.items() if v is False)})"
            for line in own.lines
            if any(v is False for v in line.passed.values())
        ]
        problems.append(
            f"the original itself fails {share:.0%} of its lines, over the stated "
            f"{max_original_failed_share:.0%}: {'; '.join(failed)}"
        )
    if silent.final > 0.0:
        passing = [a.name for a in silent.aspects if a.rate]
        problems.append(
            f"an entry that says nothing scores {silent.final:.3f} "
            f"(it passes lines of: {', '.join(passing)})"
        )
    if handed_back is not None:
        problems += handed_back_problems(measures=measures, handed_back=handed_back, rules=rules)
    return problems


def rules_json(rules: DubbingRules) -> str:
    """The rules as canonical JSON text: how a rule set travels as one scoring parameter
    (the scoring client and the auditor both build it from the anchored manifest)."""
    return json.dumps(
        rules.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )


def rules_digest(rules: DubbingRules) -> str:
    """sha256 of :func:`rules_json`: names the rule set in a packet without repeating it."""
    return hashlib.sha256(rules_json(rules).encode("utf-8")).hexdigest()


def rescore(breakdown: DubbingBreakdown, rules: DubbingRules) -> DubbingBreakdown:
    """What ``breakdown``'s own line values, original values and track measures score
    under ``rules``.

    A packet is honest about its arithmetic exactly when this equals the packet: the
    verdicts, the pass rates, the broken track limits and the final score all follow
    from the values it publishes."""
    names = set(LINE_VALUES)
    for line in breakdown.lines:
        if set(line.values) != names or set(line.original) != names:
            raise ValueError(f"line {line.idx} does not carry exactly the known line values")
    return _decide(
        values=[line.values for line in breakdown.lines],
        originals=[line.original for line in breakdown.lines],
        nonverbal=[line.nonverbal for line in breakdown.lines],
        rules=rules,
        skip=frozenset(),
        length_difference=breakdown.length_difference_seconds,
        outside=breakdown.speech_outside_lines_seconds,
        enforce_track_limits=True,
        measure_version=breakdown.measure_version,
        measure_runtime=breakdown.measure_runtime,
        language=breakdown.language,
        same_text=[line.same_text for line in breakdown.lines],
    )


def audit_tolerances(stated: Mapping[str, float] | None = None) -> dict[str, float]:
    """How far an auditor's value may lie from the packet's, per value (absolute).

    Zero for every value unless the manifest states otherwise: on the two machines the
    tool was run on, ``float32`` gave identical values, so nothing but equality has a
    measurement behind it. ``stated`` is the manifest's ``dubbing.audit_tolerances``:
    line values by name, the two track measures as ``track.<name>``. A tolerance is room
    for the validator as much as for the auditor, which is why none is given away here."""
    known = {**dict.fromkeys(LINE_VALUES, 0.0), **{f"track.{n}": 0.0 for n in TRACK_MEASURES}}
    for name, value in (stated or {}).items():
        if name not in known:
            raise ValueError(f"no tolerance can be stated for {name!r}")
        tolerance = float(value)
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError(f"the tolerance of {name!r} must be finite and not negative")
        if tolerance > AUDIT_TOLERANCE_CEILING:
            raise ValueError(
                f"the tolerance of {name!r} is {tolerance}, over the ceiling of "
                f"{AUDIT_TOLERANCE_CEILING}"
            )
        known[name] = tolerance
    return known


class DubbingComparison(BaseModel):
    """An auditor's comparison of a packet's breakdown with its own measurement."""

    model_config = {"frozen": True}

    #: why the packet's values or arithmetic cannot be accepted; empty when they can
    problems: tuple[str, ...]
    #: verdicts that differ between the packet and the auditor although every value
    #: agrees within its stated tolerance, as "line 3 voice": the value sits at the limit
    flips: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        return not self.problems


def _within(a: float | None, b: float | None, tolerance: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tolerance


def compare_breakdowns(
    *,
    recorded: DubbingBreakdown,
    fresh: DubbingBreakdown,
    rules: DubbingRules,
    tolerances: Mapping[str, float] | None = None,
) -> DubbingComparison:
    """Compare a packet's breakdown (``recorded``) with an auditor's own (``fresh``).

    The packet's values and arithmetic are accepted when

    1. its verdicts, pass rates, violations and final score are what its own values give
       under the anchored ``rules`` (:func:`rescore`),
    2. the original's values it was held against are the auditor's, exactly (both read
       the item's one sealed measurement), and
    3. every line value and track measure agrees with the auditor's within its tolerance
       (``tolerances``: the manifest's, zero where it states none; a value one side
       measured and the other could not is a disagreement).

    With zero tolerances that is equality, and no verdict can differ. With a stated
    tolerance a verdict may: the limit then lies between two values that agree within
    tolerance. Each one is listed in ``flips``; what a caller makes of them (the
    manifest caps how many a packet may have) is not decided here."""
    allowed = audit_tolerances(tolerances)
    problems: list[str] = []
    try:
        own = rescore(recorded, rules)
    except ValueError as exc:
        return DubbingComparison(problems=(f"the packet cannot be rescored: {exc}",), flips=())
    if own.rules_version != recorded.rules_version:
        problems.append("the packet names another rules version than the manifest")
    if [(line.nonverbal, line.same_text, line.passed) for line in own.lines] != [
        (line.nonverbal, line.same_text, line.passed) for line in recorded.lines
    ]:
        problems.append("the packet's verdicts do not follow from its own values")
    if own.aspects != recorded.aspects:
        problems.append("the packet's pass rates do not follow from its own verdicts")
    if own.violations != recorded.violations:
        problems.append("the packet's track violations do not follow from its own measures")
    if abs(own.final - recorded.final) > 1e-9:
        problems.append("the packet's final score does not follow from its own pass rates")

    if (recorded.measure_version, recorded.measure_runtime, recorded.language) != (
        fresh.measure_version,
        fresh.measure_runtime,
        fresh.language,
    ):
        problems.append("the packet was measured with another tool, runtime or language")
    if len(recorded.lines) != len(fresh.lines):
        problems.append(
            f"the packet has {len(recorded.lines)} lines, the recompute {len(fresh.lines)}"
        )
        return DubbingComparison(problems=tuple(problems), flips=())
    for name in TRACK_MEASURES:
        a, b = getattr(recorded, name), getattr(fresh, name)
        tolerance = allowed[f"track.{name}"]
        if not _within(a, b, tolerance):
            problems.append(f"{name}: packet {a}, recompute {b} (tolerance {tolerance})")
    flips: list[str] = []
    for ours, theirs in zip(recorded.lines, fresh.lines, strict=True):
        if (ours.nonverbal, ours.same_text) != (theirs.nonverbal, theirs.same_text):
            problems.append(f"line {ours.idx}: not the same kind of line in the packet and the recompute")
            continue
        if ours.original != theirs.original:
            problems.append(
                f"line {ours.idx}: the packet's original values are not the item's sealed ones"
            )
        for name in LINE_VALUES:
            a, b = ours.values.get(name), theirs.values.get(name)
            if not _within(a, b, allowed[name]):
                problems.append(
                    f"line {ours.idx} {name}: packet {a}, recompute {b} "
                    f"(tolerance {allowed[name]})"
                )
        flips.extend(
            f"line {ours.idx} {aspect}"
            for aspect, verdict in ours.passed.items()
            if theirs.passed.get(aspect) != verdict
        )
    if set(recorded.violations) != set(fresh.violations):
        flips.append("track limits")
    return DubbingComparison(problems=tuple(problems), flips=tuple(flips) if not problems else ())
