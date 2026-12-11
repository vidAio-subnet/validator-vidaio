"""The dubbing score on the measurement tool's own sample output (no audio, no models).

Every limit below is made up for these tests: the real rules are fitted to listeners'
ratings and anchored in a competition's manifest.
"""

from __future__ import annotations

import copy
import copy as copy_module
import hashlib
import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from vidaio.scoring.dubbing_formula import (
    AUDIT_MAX_FLIPS_CEILING,
    AUDIT_TOLERANCE_CEILING,
    handed_back_problems,
    plain_words,
    same_words,
    LINE_VALUES,
    TRACK_MEASURES,
    VALUE_RANGES,
    AspectRule,
    DubbingBreakdown,
    DubbingRules,
    LineCheck,
    TrackLimits,
    audit_tolerances,
    check_label,
    check_lines,
    original_values,
    compare_breakdowns,
    line_values,
    original_failed_share,
    rescore,
    rules_digest,
    rules_json,
    rules_problems,
    score_dubbing,
    score_original,
    score_silent,
)

FIXTURE = Path(__file__).parent / "fixtures" / "dubbing" / "tos_measures.json"
TRACK = TrackLimits(max_length_difference_seconds=0.05, max_speech_outside_lines_seconds=0.5)


@pytest.fixture()
def measures() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def rules(*aspects: AspectRule, track: TrackLimits = TRACK) -> DubbingRules:
    return DubbingRules(aspects=aspects, track=track)


def score(measures: dict, rule_set: DubbingRules, entry: dict | str = "entry_a", **kwargs):
    block = measures["entries"][entry] if isinstance(entry, str) else entry
    return score_dubbing(measures=measures, entry=block, original=measures, rules=rule_set, **kwargs)


WORDS = AspectRule(name="words", checks=(LineCheck(value="words.sim", min=0.8),))
VOICE = AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.5),))
# a limit against the original states the range in which the original's value is believed
SOUND = AspectRule(
    name="sound",
    checks=(LineCheck(value="quality", min_vs_original=-0.5, original_min=1.0, original_max=5.0),),
)
LENGTH = AspectRule(
    name="timing",
    checks=(
        LineCheck(value="timing.length_ratio", min_ratio_to_original=0.7, max_ratio_to_original=1.4,
                  original_min=0.0, original_max=10.0),
    ),  # fmt: skip
)


def silent_row(n: int, line: dict) -> dict:
    row = {"idx": n, "speech": None, "words": None, "copy": 0.0}
    if not line["nonverbal"]:
        row["words"] = {"slot": {"heard": "", "sim": 0.0}, "found": None, "sim": 0.0}
    return row


def with_silence(measures: dict, lines: set[int], entry: str = "entry_a") -> dict:
    block = copy.deepcopy(measures["entries"][entry])
    for n in lines:
        block["lines"][n] = silent_row(n, measures["lines"][n])
    return block


# --- the values of a line ----------------------------------------------------------------


def test_line_values_of_a_sample_line(measures):
    row = measures["entries"]["entry_a"]["lines"][0]
    values = line_values(measures["lines"][0], row, language="es")
    assert set(values) == set(LINE_VALUES)
    assert values["speech"] == 1.0
    assert values["words.sim"] == 1.0
    assert values["language.match"] == 1.0
    assert values["voice.own"] == pytest.approx(0.656)
    assert values["voice.margin"] == pytest.approx(0.656 - 0.293)
    assert values["quality.vs_actor"] == pytest.approx(2.923 - 2.851)
    assert values["timing.start"] == pytest.approx(row["speech"]["start"] - 2.92)
    # what is derived here is rounded as the tool rounds its own values: no last digit
    # of one machine's arithmetic is recorded
    assert values["timing.length_ratio"] == round(
        (row["speech"]["end"] - row["speech"]["start"]) / (6.62 - 2.92), 3
    )
    assert values["pitch.semitones"] == round(
        12 * math.log2(row["f0"] / measures["lines"][0]["actor"]["f0"]), 3
    )
    for name in ("voice.margin", "quality.vs_actor", "timing.start", "timing.end", "effort.vs_actor"):
        assert values[name] == round(values[name], 3), name
    assert values["copy"] == pytest.approx(0.077)
    assert values["clipped"] == 0.0


def test_a_value_that_was_not_measured_is_none_never_zero(measures):
    # line 4 of this track: no speech found in the window, a slot reading only
    values = line_values(
        measures["lines"][4], measures["entries"]["entry_a"]["lines"][4], language="es"
    )
    assert values["speech"] == 0.0
    assert values["words.sim"] == 0.0 and values["words.found_sim"] is None
    for name in ("voice.own", "voice.margin", "quality", "timing.start", "language.match", "clipped"):
        assert values[name] is None, name


def test_a_wrong_language_is_seen(measures):
    # the tool takes line 13 of this Spanish track for Italian
    values = line_values(
        measures["lines"][13], measures["entries"]["entry_a"]["lines"][13], language="es"
    )
    assert values["language.match"] == 0.0


def test_a_number_of_the_track_that_is_not_finite_was_not_measured(measures):
    # what a track makes the tool write must never stop the scoring: the value counts
    # as absent, which fails wherever the original has it
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"][0]["quality"] = float("nan")
    entry["lines"][1]["voice"]["A"] = float("inf")
    got = score(measures, rules(WORDS, VOICE, SOUND), entry)
    assert got.lines[0].values["quality"] is None and got.lines[0].passed["sound"] is False
    assert got.lines[1].values["voice.own"] is None and got.lines[1].passed["voice"] is False
    # a number of the ITEM that is not finite is the validator's, and an error
    broken = copy.deepcopy(measures)
    broken["lines"][0]["actor"]["quality"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        score_dubbing(measures=broken, entry=broken["entries"]["entry_a"], original=broken,
                      rules=rules(WORDS))  # fmt: skip


# --- the original is the yardstick ------------------------------------------------------


def test_the_lines_an_aspect_counts_are_the_ones_the_original_could_be_measured_on(measures):
    got = score(measures, rules(WORDS, VOICE))
    words, voice = got.aspects
    # the eleven worded lines all have a reading in the original
    assert (words.applicable, words.passed) == (11, 10)  # line 4 is read as another word
    # the actors' own voices could be compared on five lines (a second of speech and more)
    assert (voice.applicable, voice.passed) == (5, 4)
    assert got.final == pytest.approx(math.sqrt(10 / 11 * 4 / 5))
    assert got.violations == () and got.measure_version == "0.1.0"
    # a cry has no words: the aspect does not look at it
    assert got.lines[6].nonverbal and got.lines[6].passed == {"words": None, "voice": None}
    # each line keeps the original's values it was held against
    assert got.lines[0].original["voice.own"] == pytest.approx(0.676)
    assert got.lines[2].original["voice.own"] is None and got.lines[2].passed["voice"] is None
    # the same lines are counted for another entry of the item
    other = score(measures, rules(WORDS, VOICE), "entry_b")
    assert [a.applicable for a in other.aspects] == [11, 5]
    assert other.final == pytest.approx(math.sqrt(10 / 11 * 2 / 5))


def test_an_entry_cannot_take_a_line_out_by_leaving_nothing_to_measure(measures):
    rule_set = rules(WORDS, VOICE, SOUND, LENGTH)
    base = score(measures, rule_set)
    weak = {line.idx for line in base.lines if any(v is False for v in line.passed.values())}
    assert weak
    quiet = score(measures, rule_set, with_silence(measures, weak))
    # the same lines are counted, and the silenced ones now fail everything they are in
    assert [a.applicable for a in quiet.aspects] == [a.applicable for a in base.aspects]
    assert quiet.final < base.final
    for n in weak:
        verdicts = [v for v in quiet.lines[n].passed.values() if v is not None]
        assert verdicts and not any(verdicts)


def test_words_read_without_speech_found_do_not_score(measures):
    # every line read in its slot and no speech "found" anywhere, so
    # nothing but the reading is measured
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    for n, row in enumerate(entry["lines"]):
        kept = row["words"]
        entry["lines"][n] = {"idx": n, "speech": None, "copy": row.get("copy"), "words": kept and {
            "slot": kept["slot"], "found": None, "sim": kept["slot"]["sim"]
        }}  # fmt: skip
    got = score(measures, rules(WORDS, VOICE, SOUND, LENGTH), entry)
    passed = {a.name: a.passed for a in got.aspects}
    assert passed["words"] > 0  # the words are there to be read...
    assert (passed["voice"], passed["sound"], passed["timing"]) == (0, 0, 0)  # ...nothing else
    assert got.final == 0.0  # it scored 0.95 when an unmeasured value took a line out


def test_an_entry_that_says_nothing_scores_zero(measures):
    rule_set = rules(WORDS, VOICE, SOUND, LENGTH)
    silent = score_silent(measures=measures, rules=rule_set)
    assert [a.passed for a in silent.aspects] == [0, 0, 0, 0] and silent.final == 0.0
    assert score(measures, rule_set, with_silence(measures, set(range(14)))).final == 0.0


def test_where_the_original_has_nothing_the_check_is_left_out_for_everybody(measures):
    # lines 4 and 5 are shouted: no speech is found there even for the actors, so there
    # is no quality, no likeness and no timing to hold an entry to
    got = score(measures, rules(SOUND, LENGTH))
    for n in (4, 5):
        assert got.lines[n].original["quality"] is None
        assert got.lines[n].passed == {"sound": None, "timing": None}
    # ...even for an entry that does have a value there
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"][4]["quality"] = 4.5
    assert score(measures, rules(SOUND), entry).lines[4].passed == {"sound": None}


def test_a_limit_can_be_written_against_the_originals_own_value(measures):
    # the actors' own quality reads 1.3 to 3.1 here: an absolute floor of 2.5 would fail
    # the actors on half their lines, "at most half a point under the original" does not
    absolute = AspectRule(name="sound", checks=(LineCheck(value="quality", min=2.5),))
    assert score_original(measures=measures, rules=rules(absolute)).aspects[0].passed == 3
    assert score_original(measures=measures, rules=rules(SOUND)).aspects[0].passed == 7
    got = score(measures, rules(SOUND), "entry_b")
    assert (got.aspects[0].applicable, got.aspects[0].passed) == (7, 6)
    failed = next(line for line in got.lines if line.passed["sound"] is False)
    assert failed.values["quality"] < failed.original["quality"] - 0.5
    # a ratio: the found speech within 0.7 to 1.4 times the original's
    ratio = score(measures, rules(LENGTH))
    for line in ratio.lines:
        if line.passed["timing"] is not None:
            r = line.values["timing.length_ratio"] / line.original["timing.length_ratio"]
            assert line.passed["timing"] == (0.7 <= r <= 1.4)


def test_a_check_verdict_by_hand():
    check = LineCheck(value="quality", min=2.0, min_vs_original=-0.5, max_ratio_to_original=1.5,
                      original_min=0.0, original_max=10.0)  # fmt: skip
    assert check.verdict(3.0, 3.2) is True
    assert check.verdict(1.9, 2.0) is False  # under the absolute floor
    assert check.verdict(2.5, 3.2) is False  # more than half a point under the original
    assert check.verdict(4.9, 3.0) is False  # over one and a half times the original
    assert check.verdict(None, 3.0) is False  # the original has it, the entry does not
    assert check.verdict(3.0, None) is None and check.verdict(None, None) is None
    # a ratio to an original value that is not above zero gives no yardstick
    only_ratio = LineCheck(value="timing.start", max_ratio_to_original=2.0,
                           original_min=-10.0, original_max=10.0)  # fmt: skip
    assert only_ratio.verdict(0.5, 0.0) is None and only_ratio.verdict(0.5, -0.1) is None
    assert only_ratio.verdict(0.5, 0.2) is False and only_ratio.verdict(0.3, 0.2) is True


def test_every_check_of_an_aspect_has_to_pass(measures):
    timing = AspectRule(
        name="timing",
        checks=(
            LineCheck(value="timing.start", min=-0.3, max=0.3),
            LineCheck(value="timing.end", min=-0.3, max=0.3),
        ),
    )
    got = score(measures, rules(timing))
    by_hand = counted = 0
    rows = measures["entries"]["entry_a"]["lines"]
    for line, row, actor in zip(measures["lines"], rows, measures["original"]["lines"]):
        if line["nonverbal"] or not actor["speech"]:
            continue  # nobody is held to the timing of a line the actor is not found on
        counted += 1
        if not row["speech"]:
            continue  # the actor is found there and the entry is not: both checks fail
        start = row["speech"]["start"] - line["start"]
        end = row["speech"]["end"] - line["end"]
        by_hand += -0.3 <= start <= 0.3 and -0.3 <= end <= 0.3
    assert (got.aspects[0].applicable, got.aspects[0].passed) == (counted, by_hand)
    assert 0 < by_hand < counted == 9  # the nine lines the actors are found on


def test_an_aspect_can_look_at_the_cries_only(measures):
    own_cries = AspectRule(name="cries", lines="nonverbal", checks=(LineCheck(value="copy", max=0.9),))
    got = score(measures, rules(own_cries))
    # this track keeps the actor's own recording of the three cries
    assert (got.aspects[0].applicable, got.aspects[0].passed) == (3, 0)
    assert got.final == 0.0


def test_an_aspect_with_no_line_is_left_out_of_the_mean(measures):
    never = AspectRule(name="top", checks=(LineCheck(value="hf", min=-100.0),))
    lacking = copy.deepcopy(measures)
    for row in lacking["original"]["lines"]:
        row.pop("hf", None)
    got = score_dubbing(measures=measures, entry=measures["entries"]["entry_a"], original=lacking,
                        rules=rules(WORDS, never))  # fmt: skip
    assert got.aspects[1].rate is None
    assert got.final == pytest.approx(10 / 11)
    # nothing to score at all is refused; it depends on the item and the rules alone
    with pytest.raises(ValueError, match="no aspect applies"):
        score_dubbing(measures=measures, entry=measures["entries"]["entry_a"], original=lacking,
                      rules=rules(never))  # fmt: skip


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("seconds_diff", 0.5, "DUB_LENGTH_MISMATCH"),
        ("seconds_diff", -0.5, "DUB_LENGTH_MISMATCH"),
        ("speech_outside_lines", 2.0, "DUB_SPEECH_OUTSIDE_LINES"),
    ],
)
def test_a_broken_track_limit_scores_zero(measures, field, value, code):
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["track"][field] = value
    got = score(measures, rules(WORDS), entry)
    assert got.violations == (code,)
    assert got.final == 0.0
    assert got.aspects[0].passed == 10  # the lines are still measured and recorded


def test_line_count_and_order_are_checked(measures):
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"].pop()
    with pytest.raises(ValueError, match="lines"):
        score(measures, rules(WORDS), entry)
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"][2]["idx"] = 7
    with pytest.raises(ValueError, match="out of order"):
        score(measures, rules(WORDS), entry)
    without = {k: v for k, v in measures.items() if k != "original"}
    with pytest.raises(ValueError, match="no yardstick"):
        score_dubbing(measures=measures, entry=measures["entries"]["entry_a"], original=without,
                      rules=rules(WORDS))  # fmt: skip


# --- the original through the rules -----------------------------------------------------


def test_the_original_goes_through_the_same_rules(measures):
    copied = AspectRule(name="own", lines="all", checks=(LineCheck(value="copy", max=0.9),))
    cries = AspectRule(name="cries", lines="nonverbal", checks=(LineCheck(value="speech", max=0),))
    got = score_original(measures=measures, rules=rules(WORDS, VOICE, copied, cries))
    words, voice, own, silent_cries = got.aspects
    # Whisper misreads two shouted one-word lines of the actors themselves
    assert (words.applicable, words.passed) == (11, 9)
    # one actor's own line is under 0.5 like that actor's profile made from the others
    assert (voice.applicable, voice.passed) == (5, 4)
    # it IS the actor's recording: the copy check is left out, and so are the track limits
    assert own.applicable == 0 and own.rate is None
    # and its wordless lines are the actors' own sound: nothing there to pass or fail
    assert silent_cries.applicable == 0
    assert got.violations == ()
    assert original_failed_share(got) == pytest.approx(3 / 11)


def test_rules_the_original_fails_or_that_silence_passes_are_found_before_anchoring(measures):
    good = rules(WORDS, VOICE, SOUND, LENGTH)
    problems = rules_problems(measures=measures, rules=good, max_original_failed_share=0.1)
    assert len(problems) == 1 and "the original itself fails 27% of its lines" in problems[0]
    assert "line 4 (words); line 5 (words); line 13 (voice)" in problems[0]
    assert rules_problems(measures=measures, rules=good, max_original_failed_share=0.3) == []
    # limits written against the original's own reading clear it entirely
    relative = rules(
        AspectRule(
            name="words",
            checks=(LineCheck(value="words.sim", min_vs_original=-0.2, original_min=0.0, original_max=1.0),),
        ),
        SOUND,
        LENGTH,
    )
    assert rules_problems(measures=measures, rules=relative, max_original_failed_share=0.0) == []
    # rules under which saying nothing scores: only "none of the actor's recording"
    only_copy = rules(AspectRule(name="own", lines="all", checks=(LineCheck(value="copy", max=0.9),)))
    problems = rules_problems(measures=measures, rules=only_copy, max_original_failed_share=1.0)
    assert problems == ["an entry that says nothing scores 1.000 (it passes lines of: own)"]
    # rules that apply to no line of the item
    lacking = copy.deepcopy(measures)
    for row in lacking["original"]["lines"]:
        row.pop("hf", None)
    never = rules(AspectRule(name="top", checks=(LineCheck(value="hf", min=-100.0),)))
    problems = rules_problems(measures=lacking, rules=never, max_original_failed_share=1.0)
    assert len(problems) == 1 and "no aspect applies" in problems[0]


# --- the rules as data -------------------------------------------------------------------


def test_rules_are_checked():
    with pytest.raises(ValidationError, match="unknown line value"):
        LineCheck(value="words.vibes", min=0.5)
    with pytest.raises(ValidationError, match="no limit"):
        LineCheck(value="words.sim")
    with pytest.raises(ValidationError, match="min above max"):
        LineCheck(value="words.sim", min=0.9, max=0.1)
    with pytest.raises(ValidationError, match="min_vs_original above max_vs_original"):
        LineCheck(value="quality", min_vs_original=0.5, max_vs_original=-0.5)
    with pytest.raises(ValidationError):
        LineCheck(value="quality", min_ratio_to_original=-1.0)
    # whether a value that was not measured counts is not a rule any more
    with pytest.raises(ValidationError, match="missing"):
        LineCheck(value="voice.own", min=0.5, missing="skip")
    with pytest.raises(ValidationError, match="unique"):
        rules(WORDS, WORDS)
    with pytest.raises(ValidationError):
        DubbingRules(aspects=(), track=TRACK)
    with pytest.raises(ValidationError):
        AspectRule(name="Words", checks=(LineCheck(value="words.sim", min=0.8),))
    # there is no default rule set: a manifest has to anchor every limit
    with pytest.raises(ValidationError):
        DubbingRules()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "limits",
    [
        {"value": "speech", "min": 0},  # speech is 0 or 1: never under 0
        {"value": "words.sim", "max": 1},
        {"value": "copy", "min": 0, "max": 1},
        {"value": "speech", "max_vs_original": 1},  # a flag minus a flag is never over 1
        {"value": "clipped", "min_vs_original": -1},
        {"value": "quality", "min_ratio_to_original": 0},
    ],
)
def test_a_check_that_cannot_fail_is_refused(limits):
    with pytest.raises(ValidationError, match="cannot fail"):
        LineCheck(**limits)


def test_a_check_that_can_fail_is_accepted():
    assert set(VALUE_RANGES) <= set(LINE_VALUES)
    for limits in (
        {"value": "speech", "min": 1},
        # at least as much speech as the original
        {"value": "speech", "min_vs_original": 0, "original_min": 0, "original_max": 1},
        {"value": "words.sim", "min": 0.01},
        {"value": "quality", "min": -5},  # a model's number has no range to be vacuous in
        {"value": "timing.length_ratio", "max_ratio_to_original": 1.3, "original_min": 0, "original_max": 10},
    ):
        LineCheck(**limits)


def test_rules_round_trip_as_json_and_travel_as_one_canonical_text():
    r = rules(WORDS, VOICE, SOUND, LENGTH)
    assert DubbingRules.model_validate_json(r.model_dump_json()) == r
    text = rules_json(r)
    assert DubbingRules.model_validate_json(text) == r
    assert text == rules_json(DubbingRules.model_validate_json(text))
    assert len(rules_digest(r)) == 64 and rules_digest(r) != rules_digest(rules(WORDS, VOICE))


# --- what an auditor compares ---------------------------------------------------------

QUALITY = AspectRule(name="sound", checks=(LineCheck(value="quality", min=2.9),))
AUDIT_RULES = rules(WORDS, VOICE, QUALITY)


def _entry_with(measures: dict, line: int, **changes) -> dict:
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"][line].update(changes)
    return entry


def _scored(measures: dict, entry: dict | None = None, rule_set: DubbingRules = AUDIT_RULES):
    return score(measures, rule_set, entry if entry is not None else "entry_a", runtime="a" * 64)


def test_no_value_has_a_tolerance_unless_the_manifest_states_one():
    known = audit_tolerances()
    assert set(known) == set(LINE_VALUES) | {f"track.{name}" for name in TRACK_MEASURES}
    assert set(known.values()) == {0.0}
    stated = audit_tolerances({"quality": 0.0015, "track.length_difference_seconds": 0.001})
    assert stated["quality"] == 0.0015 and stated["voice.own"] == 0.0
    assert stated["track.length_difference_seconds"] == 0.001
    for bad in ({"vibes": 0.1}, {"quality": -0.1}, {"quality": float("nan")}):
        with pytest.raises(ValueError):
            audit_tolerances(bad)


def test_a_packets_outcome_follows_from_its_own_values(measures):
    recorded = _scored(measures)
    assert recorded.measure_runtime == "a" * 64 and recorded.language == "es"
    assert rescore(recorded, AUDIT_RULES) == recorded
    # under other rules the same values give another outcome
    stricter = rules(WORDS, AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.9),)), QUALITY)
    assert rescore(recorded, stricter).final != recorded.final
    # a packet that travelled as JSON rescored to itself
    assert rescore(DubbingBreakdown.model_validate_json(recorded.model_dump_json()), AUDIT_RULES) == recorded


def test_the_same_measurement_is_accepted_without_a_flip(measures):
    got = compare_breakdowns(recorded=_scored(measures), fresh=_scored(measures), rules=AUDIT_RULES)
    assert got.accepted and got.problems == () and got.flips == ()


def test_without_a_stated_tolerance_any_difference_is_a_mismatch(measures):
    # 2.923 against 2.924: one step of the digit the tool writes, both pass the limit
    recorded = _scored(measures, _entry_with(measures, 0, quality=2.924))
    got = compare_breakdowns(recorded=recorded, fresh=_scored(measures), rules=AUDIT_RULES)
    assert not got.accepted and got.flips == ()
    assert got.problems[0] == "line 0 quality: packet 2.924, recompute 2.923 (tolerance 0.0)"
    # three values moved by a hair each, three verdicts flipped
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    entry["lines"][0]["quality"] = 2.9004
    recorded = _scored(measures, entry)
    fresh = _scored(measures, _entry_with(measures, 0, quality=2.8996))
    assert recorded.final != fresh.final
    assert not compare_breakdowns(recorded=recorded, fresh=fresh, rules=AUDIT_RULES).accepted


def test_with_a_stated_tolerance_a_verdict_at_its_limit_is_listed_as_a_flip(measures):
    stated = {"quality": 0.0015, "quality.vs_actor": 0.003}
    # line 0: the limit is 2.9. The packet read 2.9004 (pass), the auditor 2.8996 (fail)
    recorded = _scored(measures, _entry_with(measures, 0, quality=2.9004))
    fresh = _scored(measures, _entry_with(measures, 0, quality=2.8996))
    assert recorded.lines[0].passed["sound"] is True and fresh.lines[0].passed["sound"] is False
    got = compare_breakdowns(recorded=recorded, fresh=fresh, rules=AUDIT_RULES, tolerances=stated)
    assert got.accepted and got.flips == ("line 0 sound",)
    got = compare_breakdowns(recorded=fresh, fresh=recorded, rules=AUDIT_RULES, tolerances=stated)
    assert got.accepted and got.flips == ("line 0 sound",)
    # a difference inside the tolerance that crosses no limit is no flip
    near = _scored(measures, _entry_with(measures, 0, quality=2.924))
    got = compare_breakdowns(recorded=near, fresh=_scored(measures), rules=AUDIT_RULES, tolerances=stated)
    assert got.accepted and got.flips == ()
    # one outside it is a mismatch, whatever the verdicts
    far = _scored(measures, _entry_with(measures, 0, quality=3.5))
    got = compare_breakdowns(recorded=far, fresh=_scored(measures), rules=AUDIT_RULES, tolerances=stated)
    assert not got.accepted and got.flips == ()
    assert [p.split(":")[0] for p in got.problems] == ["line 0 quality", "line 0 quality.vs_actor"]


def test_a_value_one_side_could_not_measure_is_a_mismatch(measures):
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    del entry["lines"][0]["quality"]
    recorded = _scored(measures, entry)
    got = compare_breakdowns(recorded=recorded, fresh=_scored(measures), rules=AUDIT_RULES,
                             tolerances={"quality": 0.005})  # fmt: skip
    assert not got.accepted
    assert any("line 0 quality: packet None, recompute 2.923" in p for p in got.problems)


def test_a_packet_whose_verdicts_or_score_were_edited_is_refused(measures):
    honest = _scored(measures)
    fresh = _scored(measures)
    # a failed line marked as passed
    lines = list(honest.lines)
    failed = next(n for n, line in enumerate(lines) if line.passed["voice"] is False)
    lines[failed] = lines[failed].model_copy(update={"passed": {**lines[failed].passed, "voice": True}})
    forged = honest.model_copy(update={"lines": tuple(lines)})
    got = compare_breakdowns(recorded=forged, fresh=fresh, rules=AUDIT_RULES)
    assert "the packet's verdicts do not follow from its own values" in got.problems
    # the final score raised with everything else left alone
    got = compare_breakdowns(recorded=honest.model_copy(update={"final": 1.0}), fresh=fresh, rules=AUDIT_RULES)
    assert got.problems == ("the packet's final score does not follow from its own pass rates",)
    # a pass rate edited
    aspects = (honest.aspects[0].model_copy(update={"passed": 11, "rate": 1.0}), *honest.aspects[1:])
    got = compare_breakdowns(recorded=honest.model_copy(update={"aspects": aspects}), fresh=fresh, rules=AUDIT_RULES)
    assert "the packet's pass rates do not follow from its own verdicts" in got.problems
    # a line's value edited to pass: its verdicts then follow, and the value disagrees
    values = {**honest.lines[failed].values, "voice.own": 0.9}
    lines = list(honest.lines)
    lines[failed] = lines[failed].model_copy(update={"values": values})
    edited = rescore(honest.model_copy(update={"lines": tuple(lines)}), AUDIT_RULES)
    got = compare_breakdowns(recorded=edited, fresh=fresh, rules=AUDIT_RULES)
    assert not got.accepted and f"line {failed} voice.own" in got.problems[0]


def test_a_packet_held_against_another_original_is_refused(measures):
    # the yardstick moved: the original's likeness on a failed line written down, so
    # that... nothing: an absolute limit does not read it. With a limit against the
    # original it would, so the original's values in a packet have to be the item's own.
    honest = _scored(measures)
    lines = list(honest.lines)
    lines[0] = lines[0].model_copy(update={"original": {**lines[0].original, "quality": 1.0}})
    moved = rescore(honest.model_copy(update={"lines": tuple(lines)}), AUDIT_RULES)
    got = compare_breakdowns(recorded=moved, fresh=honest, rules=AUDIT_RULES)
    assert got.problems == ("line 0: the packet's original values are not the item's sealed ones",)
    # and a line taken out by blanking the original's value there
    lines = list(honest.lines)
    failed = next(n for n, line in enumerate(lines) if line.passed["voice"] is False)
    lines[failed] = lines[failed].model_copy(update={"original": {**lines[failed].original, "voice.own": None}})
    hidden = rescore(honest.model_copy(update={"lines": tuple(lines)}), AUDIT_RULES)
    assert hidden.final > honest.final
    got = compare_breakdowns(recorded=hidden, fresh=honest, rules=AUDIT_RULES)
    assert not got.accepted and f"line {failed}: the packet's original values" in got.problems[0]


def test_track_measures_are_compared_too(measures):
    def with_track(**changes):
        entry = copy.deepcopy(measures["entries"]["entry_a"])
        entry["track"].update(changes)
        return _scored(measures, entry)

    got = compare_breakdowns(recorded=with_track(seconds_diff=0.0), fresh=with_track(seconds_diff=0.001), rules=AUDIT_RULES)
    assert not got.accepted and "length_difference_seconds" in got.problems[0]
    stated = {"track.length_difference_seconds": 0.0015}
    # the limit on the length is 0.05 s: 0.0504 breaks it, 0.0496 does not
    recorded, fresh = with_track(seconds_diff=0.0496), with_track(seconds_diff=0.0504)
    assert recorded.violations == () and fresh.violations == ("DUB_LENGTH_MISMATCH",)
    got = compare_breakdowns(recorded=recorded, fresh=fresh, rules=AUDIT_RULES, tolerances=stated)
    assert got.accepted and got.flips == ("track limits",)
    got = compare_breakdowns(recorded=with_track(speech_outside_lines=0.0), fresh=with_track(speech_outside_lines=0.2), rules=AUDIT_RULES, tolerances=stated)
    assert not got.accepted and "speech_outside_lines_seconds" in got.problems[0]


def test_another_tool_runtime_language_or_line_count_is_a_mismatch(measures):
    honest = _scored(measures)
    other = honest.model_copy(update={"measure_runtime": "b" * 64})
    got = compare_breakdowns(recorded=honest, fresh=other, rules=AUDIT_RULES)
    assert got.problems == ("the packet was measured with another tool, runtime or language",)
    fewer = rescore(honest.model_copy(update={"lines": honest.lines[:-1]}), AUDIT_RULES)
    got = compare_breakdowns(recorded=fewer, fresh=honest, rules=AUDIT_RULES)
    assert any("13 lines, the recompute 14" in p for p in got.problems)
    # a packet line that does not carry every known value cannot be rescored
    lines = list(honest.lines)
    lines[0] = lines[0].model_copy(update={"values": {"speech": 1.0}})
    got = compare_breakdowns(recorded=honest.model_copy(update={"lines": tuple(lines)}), fresh=honest, rules=AUDIT_RULES)
    assert not got.accepted and "cannot be rescored" in got.problems[0]


# --- zero one way, and the ceilings -------------------------------------------------------


def test_zero_is_written_one_way(measures):
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    row, line = entry["lines"][0], measures["lines"][0]
    # the speech starts exactly with the actor's line, from the other side of zero
    row["speech"]["start"] = line["start"] - 1e-9
    row["hf"] = -0.0
    values = line_values(line, row, language="es")
    for name in ("timing.start", "hf"):
        assert values[name] == 0.0 and math.copysign(1.0, values[name]) == 1.0, name
    got = score(measures, rules(WORDS), entry)
    for line in got.lines:
        for value in (*line.values.values(), *line.original.values()):
            assert value is None or value != 0 or math.copysign(1.0, value) == 1.0


def test_a_stated_tolerance_and_a_flip_cap_have_ceilings():
    assert AUDIT_TOLERANCE_CEILING == 0.005 and AUDIT_MAX_FLIPS_CEILING == 3
    assert audit_tolerances({"voice.own": 0.005})["voice.own"] == 0.005
    for name in ("voice.own", "track.length_difference_seconds"):
        with pytest.raises(ValueError, match="over the ceiling of 0.005"):
            audit_tolerances({name: 0.0051})


# --- gates, lines that are not scored, the range of the original ---------------------------


def _line(measures, n: int):
    return measures["lines"][n], measures["entries"]["entry_a"]["lines"][n]


def test_a_line_that_fails_a_gate_fails_every_aspect(measures):
    # entry_a reads 10 of its 11 counted lines right; on the one it misses, its voice passes
    plain = score(measures, rules(WORDS, VOICE))
    missed = [line.idx for line in plain.lines if line.passed["words"] is False]
    assert len(missed) == 1 and plain.lines[missed[0]].passed["voice"] is not False
    gate = AspectRule(name="words", gate=True, checks=WORDS.checks)
    gated = score(measures, rules(gate, VOICE))
    line = gated.lines[missed[0]]
    # with the words as a gate, a line whose words are wrong counts for nothing
    assert line.passed == {"words": False, "voice": None if plain.lines[missed[0]].passed["voice"] is None else False}
    for n, (before, after) in enumerate(zip(plain.lines, gated.lines)):
        if n != missed[0]:
            assert before.passed == after.passed
    # the denominators are what they were: a gate changes verdicts, never which lines count
    assert [(a.name, a.applicable) for a in gated.aspects] == [(a.name, a.applicable) for a in plain.aspects]
    assert gated.final <= plain.final
    assert rescore(gated, rules(gate, VOICE)) == gated


def test_without_a_gate_passing_different_aspects_on_different_lines_scores(measures):
    # what the geometric mean does with few passing lines: a track that is right in the
    # words on half of its lines and has the right voice on the OTHER half passes no line
    # altogether, and scores 0.5 all the same. As a gate, the words make that 0.
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    plain = score(measures, rules(WORDS, VOICE))
    voiced = [line.idx for line in plain.lines if None not in (line.passed["words"], line.passed["voice"])]
    half = set(voiced[: len(voiced) // 2])
    for n in voiced:
        speaker, row = measures["lines"][n]["speaker"], entry["lines"][n]
        right = n in half
        row["words"] = {**(row.get("words") or {}), "sim": 1.0 if right else 0.0}
        row["voice"] = {**(row.get("voice") or {}), speaker: 0.0 if right else 1.0}
    only = {"name": "words", "lines": "worded", "checks": [{"value": "words.sim", "min": 0.8}]}
    voice = {"name": "voice", "checks": [{"value": "voice.own", "min": 0.5}]}

    def on_voiced(got):
        return [(got.lines[n].passed["words"], got.lines[n].passed["voice"]) for n in voiced]

    loose = score(measures, DubbingRules.model_validate({"aspects": [only, voice], "track": TRACK.model_dump()}), entry)
    assert all(a != b for a, b in on_voiced(loose))  # never both on one line
    assert loose.final > 0.3
    gated = score(measures, DubbingRules.model_validate(
        {"aspects": [{**only, "gate": True}, voice], "track": TRACK.model_dump()}), entry)  # fmt: skip
    assert all(b is False for _a, b in on_voiced(gated)) and gated.final == 0.0


def test_a_check_that_must_apply_takes_the_line_out_where_it_cannot(measures):
    # "the words AND the language, where a language could be read; a line with no
    # language reading is not scored": the tool reads a language only with a second of
    # found speech, for the original as for an entry
    language = LineCheck(value="language.match", min=1, must_apply=True)
    gate = AspectRule(name="said", gate=True, checks=(WORDS.checks[0], language))
    got = score(measures, rules(gate, VOICE))
    originals = original_values(measures)
    read = [n for n, values in enumerate(originals) if values["language.match"] is not None]
    unread = [n for n, line in enumerate(measures["lines"])
              if not line["nonverbal"] and originals[n]["language.match"] is None]  # fmt: skip
    assert read and unread
    for n in unread:
        # no language reading of the original on this line: it is in no aspect at all
        assert set(got.lines[n].passed.values()) == {None}
    assert got.aspects[0].applicable == len(read)
    for aspect in got.aspects:
        assert aspect.applicable <= len(read)
    # an entry with no language reading where the original has one fails the gate there
    entry = copy.deepcopy(measures["entries"]["entry_a"])
    del entry["lines"][read[0]]["language"]
    short = score(measures, rules(gate, VOICE), entry)
    assert short.lines[read[0]].passed["said"] is False
    assert short.lines[read[0]].passed["voice"] in (False, None)
    # without must_apply the same check is simply left out on such a line (the words decide)
    loose = AspectRule(name="said", gate=True, checks=(WORDS.checks[0], LineCheck(value="language.match", min=1)))
    assert score(measures, rules(loose, VOICE)).aspects[0].applicable > len(read)
    assert rescore(got, rules(gate, VOICE)) == got


def test_a_line_said_the_same_in_both_languages_is_in_no_aspect(measures):
    assert same_words({"text": "OK, Celia!", "source": "ok celia"})
    assert not same_words({"text": "Hola, Celia", "source": "Hello, Celia"})
    assert not same_words({"text": "", "source": ""}) and not same_words({"nonverbal": True})
    assert plain_words("¡Sí!  Vale…") == "sívale"
    before = score(measures, rules(WORDS, VOICE))
    counted = next(line.idx for line in before.lines if line.passed["words"] is not None)
    same = copy.deepcopy(measures)
    same["lines"][counted]["text"] = same["lines"][counted]["source"].upper() + "!"
    after = score_dubbing(measures=same, entry=same["entries"]["entry_a"], original=same, rules=rules(WORDS, VOICE))
    line = after.lines[counted]
    assert line.same_text and set(line.passed.values()) == {None}
    assert after.aspects[0].applicable == before.aspects[0].applicable - 1
    assert not any(other.same_text for other in after.lines if other.idx != counted)
    # the mark is in the packet, so the arithmetic can be redone from the packet alone,
    # and a packet that drops it does not follow from its own values
    assert rescore(after, rules(WORDS, VOICE)) == after
    lines = list(after.lines)
    lines[counted] = lines[counted].model_copy(update={"same_text": False})
    edited = after.model_copy(update={"lines": tuple(lines)})
    assert rescore(edited, rules(WORDS, VOICE)) != edited


def test_a_limit_against_the_original_states_where_the_original_is_believed(measures):
    with pytest.raises(ValidationError, match=r"states the\s+range in which the original's own value is believed"):
        LineCheck(value="pitch.semitones", min_vs_original=-2.0)
    with pytest.raises(ValidationError, match="original_min above original_max"):
        LineCheck(value="quality", min_vs_original=-0.5, original_min=4.0, original_max=1.0)
    for one_end in ({"original_min": 1.0}, {"original_max": 5.0}):
        with pytest.raises(ValidationError, match=r"states the\s+range in which the original's own value is believed"):
            LineCheck(value="quality", min_vs_original=-0.5, **one_end)
    check = LineCheck(value="quality", min_vs_original=-0.5, original_min=2.0, original_max=4.5)
    assert check.verdict(3.0, 3.2) is True and check.verdict(2.0, 3.2) is False
    assert check.verdict(None, 3.2) is False  # the original has it, the entry does not
    # the original's own reading is outside what the rule believes (a quality of 1.2 for
    # a studio recording, a pitch an octave off): the check is left out, whatever the entry
    assert check.verdict(3.0, 1.2) is None and check.verdict(None, 4.9) is None
    assert check.verdict(3.0, None) is None
    # the difference is settled like every derived value before it meets the limit
    assert check.verdict(2.7, 3.2) is True and check.verdict(2.6999, 3.2) is True
    assert check.verdict(2.699, 3.2) is False
    ratio = LineCheck(value="timing.length_ratio", min_ratio_to_original=0.7, original_min=0.0, original_max=3.0)
    assert ratio.verdict(0.5, 1.0) is False and ratio.verdict(0.8, 1.0) is True
    assert ratio.verdict(0.8, 0.0) is None  # a ratio to nothing


def test_a_fixed_limit_can_state_where_the_original_is_believed_too(measures):
    # "the start within a quarter of a second, where the actors' own start is": on a line
    # the tool reads the actor a third of a second early (the line before runs into it)
    # the fixed limit says nothing about anybody, and is left out for everybody
    start = LineCheck(value="timing.start", min=-0.25, max=0.25, original_min=-0.25, original_max=0.25)
    assert start.relative is False
    assert start.verdict(0.1, 0.0) is True and start.verdict(0.3, 0.0) is False
    assert start.verdict(-0.26, 0.2) is False and start.verdict(-0.25, -0.25) is True
    assert start.verdict(None, 0.0) is False  # the original has it, the entry does not
    for entry in (0.0, 0.3, None):
        assert start.verdict(entry, -0.3) is None and start.verdict(entry, 0.26) is None
        assert start.verdict(entry, None) is None
    # it is the check a rule set had to write with a limit against the original that
    # could never bind: the two give every pair of values the same verdict
    padded = LineCheck(value="timing.start", min=-0.25, max=0.25, min_vs_original=-1.0,
                       original_min=-0.25, original_max=0.25)  # fmt: skip
    grid = [None, *(round(-0.5 + 0.05 * step, 2) for step in range(21))]
    for entry in grid:
        for original in grid:
            assert start.verdict(entry, original) == padded.verdict(entry, original), (entry, original)
    # without a range a fixed limit is read wherever the original has the value, as ever
    plain = LineCheck(value="timing.start", min=-0.25, max=0.25)
    assert plain.verdict(0.0, -0.3) is True and plain.verdict(0.3, 5.0) is False
    assert plain.verdict(0.0, None) is None

    # on the tool's sample: a floor on the quality, read where the actors' own quality
    # is believed. The lines it counts are the original's lines inside the range, for
    # every entry, and a line inside it is decided by the floor alone
    floor = LineCheck(value="quality", min=2.0, original_min=2.5, original_max=5.0)
    sound = AspectRule(name="sound", checks=(floor,))
    originals = original_values(measures)
    inside = [n for n, values in enumerate(originals)
              if values["quality"] is not None and 2.5 <= values["quality"] <= 5.0]  # fmt: skip
    outside = [n for n, values in enumerate(originals)
               if values["quality"] is not None and values["quality"] < 2.5]  # fmt: skip
    assert inside and outside
    for entry in ("entry_a", "entry_b"):
        got = score(measures, rules(WORDS, sound), entry)
        assert got.aspects[1].applicable == len(inside)
        for n in outside:
            assert got.lines[n].passed["sound"] is None
        for n in inside:
            value = got.lines[n].values["quality"]
            assert got.lines[n].passed["sound"] is (value is not None and value >= 2.0)
        assert rescore(got, rules(WORDS, sound)) == got
    assert score_silent(measures=measures, rules=rules(WORDS, sound)).final == 0.0
    # with must_apply, a line outside the range is out of the aspect, and of every
    # aspect when the aspect is a gate
    gate = AspectRule(name="sound", gate=True, checks=(floor.model_copy(update={"must_apply": True}),))
    gated = score(measures, rules(gate, WORDS))
    for n in outside:
        assert set(gated.lines[n].passed.values()) == {None}
    assert gated.aspects[0].applicable == len(inside) and gated.aspects[1].applicable <= len(inside)
    # the range travels with the rules and is under their digest
    text = rules_json(rules(WORDS, sound))
    assert DubbingRules.model_validate_json(text) == rules(WORDS, sound)
    assert rules_digest(rules(WORDS, sound)) != rules_digest(
        rules(WORDS, AspectRule(name="sound", checks=(LineCheck(value="quality", min=2.0),)))
    )


def test_what_a_range_cannot_be_is_still_refused():
    # no limit at all: a range decides where a check is read, never what it asks
    with pytest.raises(ValidationError, match="has no limit"):
        LineCheck(value="quality", original_min=1.0, original_max=5.0)
    # one end of a range, beside a fixed limit as beside a limit against the original
    for one_end in ({"original_min": 1.0}, {"original_max": 5.0}):
        with pytest.raises(ValidationError, match="original_min and original_max are stated together"):
            LineCheck(value="quality", min=2.0, **one_end)
    # a range no value lies in
    with pytest.raises(ValidationError, match="original_min above original_max"):
        LineCheck(value="quality", min=2.0, original_min=4.0, original_max=1.0)
    # a range does not make a limit that cannot be broken a limit
    with pytest.raises(ValidationError, match="cannot fail"):
        LineCheck(value="speech", max=1, original_min=0, original_max=1)
    with pytest.raises(ValidationError, match="min above max"):
        LineCheck(value="quality", min=3.0, max=2.0, original_min=1.0, original_max=5.0)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            LineCheck(value="quality", min=2.0, original_min=1.0, original_max=bad)
    # a limit against the original still has to state its range
    with pytest.raises(ValidationError, match=r"states the\s+range in which the original's own value is believed"):
        LineCheck(value="quality", min=2.0, min_vs_original=-0.5)
    with pytest.raises(ValidationError, match="unknown line value"):
        LineCheck(value="quality.vibes", min=2.0, original_min=1.0, original_max=5.0)


@pytest.mark.parametrize(
    "check",
    [
        # a similarity is 0 to 1: no original reads 1.5, so the check would apply to no line
        {"value": "words.sim", "min": 0.65, "original_min": 1.5, "original_max": 2.0},
        {"value": "words.sim", "min_vs_original": -0.2, "original_min": 1.5, "original_max": 2.0},
        {"value": "language.match", "min": 1, "original_min": 2, "original_max": 3, "must_apply": True},
        {"value": "copy", "max": 0.2, "original_min": -1.0, "original_max": -0.5},
        {"value": "speech", "min": 1, "original_min": 1.01, "original_max": 9.0},
    ],
)
def test_a_range_the_originals_value_cannot_lie_in_is_refused(check):
    with pytest.raises(ValidationError, match="that no value of it lies in"):
        LineCheck(**check)


def test_a_range_that_touches_what_the_value_can_be_is_a_range():
    # one end inside what the value can be is enough: the original can lie there
    for check in (
        {"value": "words.sim", "min": 0.65, "original_min": 1.0, "original_max": 1.5},
        {"value": "words.sim", "min": 0.65, "original_min": -1.0, "original_max": 0.0},
        {"value": "language.match", "min_vs_original": 0, "original_min": 1, "original_max": 1},
        # a model's number has no range of its own to be held to
        {"value": "quality", "min": 2.0, "original_min": 9.0, "original_max": 10.0},
        {"value": "timing.end", "max": 0.3, "original_min": -30.0, "original_max": 0.3},
    ):
        LineCheck(**check)
    # a ratio to the original is left out where the original is not above zero: a ratio
    # believed only there could apply to no line either
    for bad in ({"original_min": -3.0, "original_max": 0.0}, {"original_min": -3.0, "original_max": -1.0}):
        with pytest.raises(ValidationError, match="holds a ratio to the original's value"):
            LineCheck(value="timing.start", max_ratio_to_original=2.0, **bad)
    LineCheck(value="timing.start", max_ratio_to_original=2.0, original_min=-3.0, original_max=0.1)


def test_the_lines_each_check_is_read_on_follow_from_the_item_and_the_rules(measures):
    full = rules(WORDS, VOICE, SOUND, LENGTH)
    read = check_lines(measures=measures, rules=full)
    silent = score_silent(measures=measures, rules=full)
    # an aspect of one check counts the lines its check is read on
    assert read == {aspect.name: (aspect.applicable,) for aspect in silent.aspects}
    assert read == {"words": (11,), "voice": (5,), "sound": (7,), "timing": (9,)}
    # whatever an entry holds, the counts are these: they are the item's and the rules'
    for entry in ("entry_a", "entry_b"):
        got = score(measures, full, entry)
        assert {a.name: (a.applicable,) for a in got.aspects} == read

    # several checks in one aspect: each has its own count, and the aspect counts the
    # lines at least one of them is read on. A fixed limit on how much of the actor's
    # own recording is in a track, believed where the original reads under a half, is
    # read nowhere: the original IS that recording, and reads 1.0 on every line
    copy = LineCheck(value="copy", max=0.2, original_min=0.0, original_max=0.5)
    floor = LineCheck(value="quality", min=2.0, original_min=2.5, original_max=5.0)
    own = AspectRule(name="own", checks=(WORDS.checks[0], copy, floor))
    counts = check_lines(measures=measures, rules=rules(own, VOICE))
    originals = original_values(measures)
    worded = [n for n, line in enumerate(measures["lines"]) if not line["nonverbal"]]
    assert all(originals[n]["copy"] == 1.0 for n in worded)
    inside = [n for n in worded if originals[n]["quality"] is not None and 2.5 <= originals[n]["quality"] <= 5.0]
    assert counts == {"own": (11, 0, len(inside)), "voice": (5,)} and 0 < len(inside) < 11
    assert score_silent(measures=measures, rules=rules(own, VOICE)).aspects[0].applicable == 11
    assert check_label(own, 1) == "own: copy" and check_label(VOICE, 0) == "voice: voice.own"
    twice = AspectRule(name="sound", checks=(floor, LineCheck(value="quality", max=4.9)))
    assert [check_label(twice, n) for n in (0, 1)] == [
        "sound: quality (check 1 of 2 on it)", "sound: quality (check 2 of 2 on it)"
    ]  # fmt: skip

    # a check that must apply takes its line out before any check is read on it: out of
    # its aspect, and out of every aspect when the aspect is a gate
    language = LineCheck(value="language.match", min=1, must_apply=True)
    gate = AspectRule(name="said", gate=True, checks=(WORDS.checks[0], language))
    read_language = sum(1 for values in originals if values["language.match"] is not None)
    gated = check_lines(measures=measures, rules=rules(gate, VOICE))
    assert gated["said"] == (read_language, read_language) and gated["voice"][0] <= read_language
    loose = AspectRule(name="said", checks=(WORDS.checks[0], language))
    assert check_lines(measures=measures, rules=rules(loose, VOICE)) == {"said": gated["said"], "voice": (5,)}
    # a line said the same in both languages is read by no check
    same = copy_module.deepcopy(measures)
    counted = next(n for n in worded if originals[n]["words.sim"] is not None)
    same["lines"][counted]["text"] = same["lines"][counted]["source"]
    assert check_lines(measures=same, rules=full)["words"] == (10,)


def test_rule_sets_that_were_valid_before_keep_their_digest_and_every_score(measures):
    # Letting a fixed limit state a range accepts rule sets that were refused; it moves
    # nothing for one that was valid. The numbers below were taken before the change.
    from tests.scoring.dubbing_items import RULES as ITEM_RULES

    full = rules(WORDS, VOICE, SOUND, LENGTH)
    assert rules_digest(full) == "f6d494a436c3ff005c96d5c2050973c1ae194aea534df1f8dd718bcf0a8170e1"
    assert rules_digest(ITEM_RULES) == "5ffc784f99f3c8d0acc44b0895641bf818741fa8f4582d76d835eb84f0449b7e"
    before = {
        "entry_a": (0.7972714256536028, [(11, 10), (5, 4), (7, 7), (9, 5)], "f021a68522f209c9"),
        "entry_b": (0.7016879391277372, [(11, 10), (5, 2), (7, 6), (9, 7)], "fc9d84879734a060"),
    }
    for entry, (final, counts, verdicts) in before.items():
        got = score(measures, full, entry)
        assert got.final == pytest.approx(final, abs=1e-12)
        assert [(a.applicable, a.passed) for a in got.aspects] == counts
        passed = json.dumps([line.passed for line in got.lines], sort_keys=True).encode()
        assert hashlib.sha256(passed).hexdigest()[:16] == verdicts
    original = score_original(measures=measures, rules=full)
    assert original.final == pytest.approx(0.8994664168027011, abs=1e-12)
    assert [(a.applicable, a.passed) for a in original.aspects] == [(11, 9), (5, 4), (7, 7), (9, 9)]
    # a check valid before reads exactly as before: a limit against the original inside
    # its range, a fixed limit wherever the original has the value
    relative = LineCheck(value="quality", min_vs_original=-0.5, original_min=2.0, original_max=4.5)
    assert relative.model_dump() == {
        "value": "quality", "min": None, "max": None, "min_vs_original": -0.5, "max_vs_original": None,
        "min_ratio_to_original": None, "max_ratio_to_original": None,
        "original_min": 2.0, "original_max": 4.5, "must_apply": False,
    }  # fmt: skip
    assert relative.verdict(3.0, 1.2) is None and relative.verdict(3.0, 3.2) is True
    fixed = LineCheck(value="quality", min=2.0)
    assert fixed.verdict(3.0, 1.2) is True and fixed.verdict(1.0, 9.0) is False


# --- the original handed back as an entry ---------------------------------------------------


def _handed_back(measures: dict) -> dict:
    """The dialogue stem as an entry: the tool reads it against the DUB's text, so on
    most lines the words do not match; on a few they do (a name, a short word: the
    recogniser, told the dub's language, sometimes translates)."""
    block = copy.deepcopy(measures["original"])
    worded = [n for n, line in enumerate(measures["lines"]) if not line["nonverbal"]]
    for position, n in enumerate(worded):
        row = block["lines"][n]
        if row.get("words"):
            sim = 1.0 if position < 2 else 0.2
            row["words"] = {**row["words"], "sim": sim}
        if row.get("language") and position >= 1:
            row["language"] = {**row["language"], "id": measures["clip"]["source_language"]}
        elif row.get("language"):
            row["language"] = {**row["language"], "id": measures["clip"]["language"]}
        row["copy"] = 0.97
    return block


def test_the_original_handed_back_must_score_nothing(measures):
    stem = _handed_back(measures)
    voice_only = rules(VOICE)
    # the actors pass a voice check on their own lines: without the words, the stem scores
    problems = handed_back_problems(measures=measures, handed_back=stem, rules=voice_only)
    assert len(problems) == 1 and problems[0].startswith(
        "the item's own dialogue handed back as an entry scores "
    )
    assert "voice on lines " in problems[0]
    # a ceiling on the copy measure does not help: the stem is scored as if that measure
    # had seen nothing, because a processed copy is not recognised by it
    own_work = AspectRule(name="own_work", checks=(LineCheck(value="copy", max=0.5),))
    assert handed_back_problems(measures=measures, handed_back=stem, rules=rules(VOICE, own_work))
    # the words as one aspect among others: the stem reads right on two lines, so every
    # aspect has passing lines and the mean is above zero. The problem names them
    words_beside = handed_back_problems(measures=measures, handed_back=stem, rules=rules(WORDS, VOICE))
    assert words_beside and "words on lines " in words_beside[0]
    # the words AND the language as a gate: of the two lines the stem reads right, the
    # one whose language could be read is caught by it; the other is not scored at all
    # when it has no language reading, or fails with it
    gate = AspectRule(name="said", gate=True, checks=(
        WORDS.checks[0], LineCheck(value="language.match", min=1, must_apply=True)))  # fmt: skip
    left = handed_back_problems(measures=measures, handed_back=stem, rules=rules(gate, VOICE))
    originals = original_values(measures)
    worded = [n for n, line in enumerate(measures["lines"]) if not line["nonverbal"]]
    if originals[worded[0]]["language.match"] is None:
        assert left == []
    else:
        # the first worded line was "read" in the dub's language by this made-up stem
        assert left and f"said on lines {worded[0]}" in left[0]
    # rules_problems runs the guard when it is given the stem's measurement
    assert rules_problems(measures=measures, rules=voice_only, max_original_failed_share=1.0) == []
    with_stem = rules_problems(measures=measures, rules=voice_only, max_original_failed_share=1.0,
                               handed_back=stem)  # fmt: skip
    assert len(with_stem) == 1 and "handed back as an entry scores" in with_stem[0]
