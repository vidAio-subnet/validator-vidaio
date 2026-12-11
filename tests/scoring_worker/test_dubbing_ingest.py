"""Bringing a dubbing item in: the one function an operator's command will call before
anything is anchored. It runs the worker's own item checks, looks at the script and the
stems, measures the item's own original with the worker's tool and holds the rules
against it. The tool is the stand-in."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.scoring.dubbing_items import write_sources
from tests.scoring_worker.dubbing_support import (
    CLIP_SECONDS,
    LINES,
    RULES,
    bursts,
    dubbing_scoring,
    ingest,
    tone,
)
from vidaio.competition import CompetitionManifest, dubbing_item_commitment
from vidaio.scoring.dubbing_audio import write_float_wav
from vidaio.scoring.dubbing_formula import AspectRule, DubbingRules, LineCheck
from vidaio.scoring.dubbing_item import (
    ORIGINAL_SCHEMA,
    bundle_members,
    check_item,
    load_original,
    read_member,
)
from vidaio.scoring.dubbing_item import ItemError
from vidaio.scoring_worker.dubbing_ingest import (
    IngestError,
    built_item,
    built_items,
    competition_problems,
    ingest_item,
    item_sources,
    manifest_problems,
    manifest_values,
)


@pytest.fixture()
def scoring(tmp_path: Path):
    return dubbing_scoring(tmp_path / "tool")


def _ingest_sources(scoring, sources: dict[str, Any], out: Path, **values: Any):
    return ingest_item(
        **sources,
        out_dir=out,
        scoring=scoring,
        rules=values.pop("rules", RULES),
        keep_original_nonverbal=values.pop("keep_original_nonverbal", True),
        original_max_failed_share=values.pop("original_max_failed_share", 0.0),
        **values,
    )


def _refused(scoring, tmp_path: Path, name: str = "bad", **shape: Any) -> IngestError:
    with pytest.raises(IngestError) as caught:
        ingest(tmp_path / name, scoring, **shape)
    # nothing is built from an item that is refused
    out = tmp_path / name / "item-bundles"
    assert not out.exists() or not list(out.iterdir())
    return caught.value


def _lines(*changes: tuple[int, dict[str, Any]], extra: list[dict[str, Any]] | None = None) -> list[dict]:
    lines = [dict(line) for line in LINES]
    for index, change in changes:
        lines[index] = {**lines[index], **change}
    return lines + (extra or [])


def _raw_float_wav(path: Path, samples: np.ndarray) -> Path:
    write_float_wav(path, np.zeros_like(samples))
    data = bytearray(path.read_bytes())
    payload = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    data[-len(payload) :] = payload
    path.write_bytes(bytes(data))
    return path


# --- an item that passes ---------------------------------------------------------------


def test_an_item_is_checked_measured_and_built(scoring, tmp_path):
    item = ingest(tmp_path / "item", scoring, video=True)
    assert (item.language, item.seconds) == ("es", CLIP_SECONDS)
    assert item.measure_runtime == scoring.runtime_commitment()
    assert item.original_failed_share == 0.0
    # how many lines of this item each aspect of the rules will count for an entry
    assert item.aspect_lines == {"words": 3, "voice": 2, "cries": 1}
    assert item.flags == () and item.dropped_keys == ()
    # how long the original took here, against the time one run is given for the item
    assert 0 < item.original_seconds < 0.3 * item.run_seconds
    assert item.run_seconds == scoring.run_seconds(CLIP_SECONDS, len(LINES)) == 810.0

    # the two bundles pass the checks the worker runs on every request
    checked = check_item(item.files.served_path, item.files.scoring_path)
    assert checked.seconds == CLIP_SECONDS and checked.has_picture and checked.has_music_effects
    assert checked.original["measure_runtime"] == item.measure_runtime

    # the original's measurement is sealed in the scoring bundle, and only there; beside
    # it, the same dialogue measured as an entry (what the rules were tried on)
    assert {"original.json", "handed_back.json"} <= set(bundle_members(item.files.scoring_path))
    assert not {"original.json", "handed_back.json"} & set(bundle_members(item.files.served_path))
    # handed back, the actors' own recording is read against the dub's text: no match
    assert [row["words"]["sim"] for row in checked.handed_back["lines"] if row["words"]] == [0.25, 0.25, 0.25]
    sealed = load_original(read_member(item.files.scoring_path, "original.json", max_bytes=1 << 22))
    assert sealed["schema"] == ORIGINAL_SCHEMA
    assert sealed["measure_runtime"] == item.measure_runtime
    assert len(sealed["lines"]) == len(sealed["original"]["lines"]) == len(LINES)
    # the actors read their own words: the yardstick every entry is held against
    assert sealed["original"]["lines"][0]["words"]["sim"] == 1.0
    assert sealed["original"]["lines"][0]["voice"]["A"] == pytest.approx(0.641)

    # the same sources give the same bundles (nothing of the run is in them)
    again = ingest(tmp_path / "again", scoring, video=True)
    assert (again.files.served_sha256, again.files.scoring_sha256) == (
        item.files.served_sha256, item.files.scoring_sha256
    )  # fmt: skip


@pytest.mark.parametrize("shape", [dict(per_speaker=True), dict(stereo_dialogue=True),
                                   dict(music_effects=False)])  # fmt: skip
def test_items_of_every_shape_come_in(scoring, tmp_path, shape):
    # per-speaker stems are quiet, and the stand-in's likeness follows the level: the
    # voice is held against the original's own value, as a real rule set would
    rules = DubbingRules(
        aspects=(RULES.aspects[0],
                 AspectRule(name="voice", checks=(
                     LineCheck(value="voice.own", min_vs_original=-0.02, original_min=0.0, original_max=1.0),)),
                 RULES.aspects[2]),
        track=RULES.track,
    )  # fmt: skip
    item = ingest(tmp_path / "item", scoring, rules=rules, **shape)
    assert item.aspect_lines == {"words": 3, "voice": 2, "cries": 1}
    check_item(item.files.served_path, item.files.scoring_path)


# --- the stems -------------------------------------------------------------------------


def test_a_stem_with_more_than_two_channels_is_refused(scoring, tmp_path):
    # a 5.1 stem would be read by the measurement as two channels' average and by the
    # mix as a mistake: found here, not when the finalists are to be heard
    sources = write_sources(tmp_path)
    surround = np.stack([tone(CLIP_SECONDS, rate=48000, level=0.1)] * 6, axis=1)
    write_float_wav(sources["music_effects"], surround)
    with pytest.raises(IngestError, match="me.wav has 6 channels: a stem has one or two"):
        _ingest_sources(scoring, sources, tmp_path / "out")
    sources = write_sources(tmp_path, name="d")
    write_float_wav(sources["dialogue"], np.stack([bursts(LINES, rate=48000)] * 6, axis=1))
    with pytest.raises(IngestError, match="dialogue.wav has 6 channels"):
        _ingest_sources(scoring, sources, tmp_path / "out-d")
    assert not (tmp_path / "out").exists() and not (tmp_path / "out-d").exists()


def test_every_stem_has_to_decode_to_finite_sound(scoring, tmp_path):
    # the test decoder reads 48 kHz float only: a stem it refuses is a stem the mix
    # could not read
    error = _refused(scoring, tmp_path, "rate", rate=44100)
    assert any("does not decode with the pinned ffmpeg" in problem for problem in error.problems)
    # a sample that is not a number
    sources = write_sources(tmp_path, name="nan")
    stem = tone(CLIP_SECONDS, rate=48000, level=0.1)
    stem[77] = np.nan
    _raw_float_wav(sources["music_effects"], stem)
    with pytest.raises(IngestError, match="me.wav holds a sample that is not a finite number"):
        _ingest_sources(scoring, sources, tmp_path / "out")
    # not a sound file at all
    sources = write_sources(tmp_path, name="junk")
    Path(sources["mix"]).write_bytes(b"not a mix" * 100)
    with pytest.raises(IngestError, match="mix.wav"):
        _ingest_sources(scoring, sources, tmp_path / "out")
    # an empty stem
    sources = write_sources(tmp_path, name="empty")
    write_float_wav(sources["dialogue"], np.zeros(0, dtype=np.float32))
    with pytest.raises(IngestError, match="dialogue.wav holds no sound"):
        _ingest_sources(scoring, sources, tmp_path / "out")


def test_a_line_past_the_end_of_the_clip_is_refused(scoring, tmp_path):
    error = _refused(scoring, tmp_path, lines=_lines((3, {"end": 7.5})))
    assert "line 3 ends at 7.5 s, after the clip's 6.000 s" in error.problems


# --- the script ------------------------------------------------------------------------


@pytest.mark.parametrize("language", ["pt-BR", "xx", "Spanish"])
def test_the_language_has_to_be_one_the_tools_speech_model_knows(scoring, tmp_path, language):
    error = _refused(scoring, tmp_path, language=language)
    assert "the script cannot be used" in error.problems[0]
    assert "language" in error.problems[0]


def test_a_worded_line_needs_the_originals_words(scoring, tmp_path):
    lines = _lines()
    del lines[0]["source"]
    error = _refused(scoring, tmp_path, lines=lines)
    assert error.problems == ('line 0 has no "source": the original\'s own words are what it is read against',)


def test_a_wordless_line_over_a_worded_one_is_refused_while_the_original_is_kept(scoring, tmp_path):
    # the cry (3.2 to 3.7 s) moved onto line 1 (2.2 to 2.8 s): the mix would put the
    # actor over the whole cry and lose the entry's words there
    lines = _lines((2, {"start": 2.5, "end": 3.0}))
    error = _refused(scoring, tmp_path, lines=lines)
    assert error.problems == (
        "wordless line 2 overlaps worded line 1: the mix keeps the original over the whole wordless line",
    )
    # a competition that does not keep the actors' sound gets it as a flag, with the
    # other thing that follows from that choice
    rules = DubbingRules(aspects=RULES.aspects[:2], track=RULES.track)
    item = ingest(tmp_path / "off", scoring, lines=lines, keep_original_nonverbal=False, rules=rules)
    assert "wordless line 2 overlaps worded line 1: the mix keeps the original over the whole wordless line" in item.flags
    assert any(flag.startswith("1 wordless line(s) and the competition does not keep") for flag in item.flags)


def test_what_an_operator_should_look_at_is_handed_back(scoring, tmp_path):
    lines = _lines(
        # two worded lines over each other, and the second 0.1 s before the cry
        (1, {"start": 1.5, "end": 3.1, "source": "nope"}),
        # a wordless line that carries words nobody reads
        (2, {"text": "aaah"}),
        # the same words in both languages
        (3, {"text": "OK, Celia!", "source": "ok Celia"}),
    )
    rules = DubbingRules(aspects=RULES.aspects[:1] + RULES.aspects[2:], track=RULES.track)
    item = ingest(tmp_path / "item", scoring, lines=lines, rules=rules)
    assert set(item.flags) == {
        "line 2 is wordless and carries text, which nothing reads",
        "line 3 is said the same in the dub as in the original ('OK, Celia!'): "
        "it is left out of every aspect, for every entry",
        "lines 0 and 1 overlap in time",
        "line 2 starts 0.10 s after line 1 ends: under 0.3 s apart the tool reads timing on both "
        "from one stretch of sound",
    }
    # flags travel with a refusal too
    error = _refused(scoring, tmp_path, lines=_lines((2, {"text": "aaah"}), (3, {"end": 9.0})))
    assert error.problems and "line 2 is wordless and carries text, which nothing reads" in error.flags


# --- the rules on the original ---------------------------------------------------------


def _rules(*aspects: AspectRule) -> DubbingRules:
    return DubbingRules(aspects=aspects, track=RULES.track)


def test_rules_the_original_fails_are_refused(scoring, tmp_path):
    # a likeness limit the actors themselves are under (they measure 0.641)
    strict = _rules(RULES.aspects[0], AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.7),)))
    error = _refused(scoring, tmp_path, rules=strict)
    assert error.problems == (
        "the original itself fails 67% of its lines, over the stated 0%: line 0 (voice); line 3 (voice)",
    )
    # the share is the manifest's to state: with it stated, the item comes in and says
    # how much of itself the original fails
    item = ingest(tmp_path / "stated", scoring, rules=strict, original_max_failed_share=0.7)
    assert item.original_failed_share == pytest.approx(2 / 3)
    _refused(scoring, tmp_path, "under", rules=strict, original_max_failed_share=0.6)


def test_rules_under_which_saying_nothing_scores_are_refused(scoring, tmp_path):
    # only "stay silent on the wordless lines": a track of silence passes everything
    quiet = _rules(RULES.aspects[2])
    error = _refused(scoring, tmp_path, rules=quiet)
    assert error.problems == ("an entry that says nothing scores 1.000 (it passes lines of: cries)",)
    # a ceiling on the copy measure alone is passed by silence as well
    copy = _rules(AspectRule(name="own_work", checks=(LineCheck(value="copy", max=0.5),)))
    error = _refused(scoring, tmp_path, "copy", rules=copy)
    assert "an entry that says nothing scores" in error.problems[0]
    # beside an aspect silence fails, the same aspects are fine: the score is their
    # geometric mean, and one aspect at zero is zero
    ingest(tmp_path / "both", scoring, rules=_rules(RULES.aspects[0], RULES.aspects[2]))


def test_rules_that_apply_to_nothing_of_the_item_are_refused(scoring, tmp_path):
    # the stand-in measures no language on a line under a second, and none on a cry:
    # an item of short lines only has no line a language rule could count
    short = [
        {"speaker": "A", "start": 0.5, "end": 1.1, "text": "hola", "source": "hello"},
        {"speaker": "B", "start": 2.0, "end": 2.6, "text": "no", "source": "nope"},
    ]
    language = _rules(AspectRule(name="language", checks=(LineCheck(value="language.match", min=1),)))
    error = _refused(scoring, tmp_path, rules=language, lines=short)
    assert error.problems[0].startswith("the rules cannot be applied to the item")


def test_an_original_the_tool_cannot_measure_is_refused(tmp_path):
    scoring = dubbing_scoring(tmp_path / "tool")
    main = Path(scoring.measure._package_dir) / "__main__.py"
    main.write_text("import sys\nsys.exit('the weights of a model are not the pinned ones')\n")
    error = _refused(scoring, tmp_path)
    assert error.problems[0].startswith("the item's own original could not be measured")


# --- across the items of a competition -------------------------------------------------


def test_the_items_of_a_competition_are_looked_at_together(scoring, tmp_path):
    first = ingest(tmp_path / "a", scoring)
    second = ingest(tmp_path / "b", scoring, language="fr")
    assert competition_problems([first, second], rules=RULES) == []
    assert competition_problems([], rules=RULES) == ["a competition has at least one item"]
    assert competition_problems([first, first], rules=RULES) == ["a bundle appears twice among the items"]
    # an item measured by another runtime (another thread count is another runtime)
    other = ingest(tmp_path / "c", dubbing_scoring(tmp_path / "tool4", threads=4), language="de")
    assert competition_problems([first, other], rules=RULES) == [
        "the items were measured under different runtimes"
    ]
    # an aspect that counts no line of any item cannot fail and says nothing of anybody
    worded = [line for line in LINES if not line.get("nonverbal")]
    plain_rules = DubbingRules(aspects=RULES.aspects[:2], track=RULES.track)
    plain = ingest(tmp_path / "d", scoring, lines=worded, rules=plain_rules)
    assert plain.aspect_lines == {"words": 3, "voice": 2}
    assert competition_problems([plain], rules=RULES) == ["the aspect 'cries' applies to no line of any item"]
    assert competition_problems([plain, first], rules=RULES) == []


def test_a_check_that_is_read_on_no_line_of_any_item_cannot_be_anchored(scoring, tmp_path):
    # A limit on how much of the actor's own recording is in a track, believed where the
    # original's own value is under a half: the original IS that recording and reads 1.0
    # on every line, so the limit is read nowhere. It stands in the rules and limits
    # nothing: beside another check its aspect still counts lines, and nothing else
    # would say so
    unread = LineCheck(value="copy", max=0.2, original_min=0.0, original_max=0.5)
    words = AspectRule(name="words", checks=(RULES.aspects[0].checks[0], unread))
    rules = DubbingRules(aspects=(words, *RULES.aspects[1:]), track=RULES.track)
    assert RULES.aspects[0].checks[0].value == "words.sim"
    first = ingest(tmp_path / "a", scoring, rules=rules)
    second = ingest(tmp_path / "b", scoring, rules=rules, language="fr")
    # the item is built, and says so itself: per check, the lines it is read on
    assert first.aspect_lines == {"words": 3, "voice": 2, "cries": 1}
    assert first.check_lines == {"words": (3, 0), "voice": (2,), "cries": (1,)}
    assert first.flags == (
        "the check words: copy is read on no line of this item (its aspect counts 3): here it "
        "asks nothing of an entry",
    )
    # read back from its bundles it says the same
    again = built_item(first.files.served_path, first.files.scoring_path, rules=rules)
    assert (again.check_lines, again.flags) == (first.check_lines, first.flags)
    # as a competition it is refused: no item has a line the check is read on
    problem = (
        "the check words: copy is read on no line of any item: it limits nothing (on every line "
        "its aspect counts, the original's own value lies outside the range the check states)"
    )
    assert competition_problems([first, second], rules=rules) == [problem]
    bundles = [(item.files.served_path, item.files.scoring_path) for item in (first, second)]
    values = manifest_values("comp-dubbing-ingest", [first, second])
    assert manifest_problems(_manifest(values, rules=json.loads(rules.model_dump_json())), bundles) == [problem]
    # the same rules without that check, and the items as they are: nothing stands in the way
    sound = [built_item(served, sealed, rules=RULES) for served, sealed in bundles]
    assert [item.check_lines for item in sound] == [{"words": (3,), "voice": (2,), "cries": (1,)}] * 2
    assert competition_problems(sound, rules=RULES) == []
    assert manifest_problems(_manifest(values), bundles) == []
    assert [item.flags for item in sound] == [(), ()]
    # a check read on a line of one item is a limit, though another item has no line for
    # it (there it is a flag for a person, as an aspect without a line is no refusal)
    floor = LineCheck(value="quality", min=1.0, original_min=3.0, original_max=5.0)
    voiced = AspectRule(name="voice", checks=(RULES.aspects[1].checks[0], floor))
    ranged = DubbingRules(aspects=(RULES.aspects[0], voiced, RULES.aspects[2]), track=RULES.track)
    loud, quiet = (built_item(served, sealed, rules=ranged) for served, sealed in bundles)
    assert loud.check_lines["voice"] == quiet.check_lines["voice"] == (2, 3)
    assert loud.aspect_lines["voice"] == 3 and loud.flags == ()
    quiet = dataclasses.replace(quiet, check_lines={**quiet.check_lines, "voice": (2, 0)})
    assert competition_problems([loud, quiet], rules=ranged) == []
    assert competition_problems([quiet, quiet], rules=ranged)[-1].startswith(
        "the check voice: quality is read on no line of any item"
    )


def _manifest(values: dict[str, Any], **dubbing: Any) -> CompetitionManifest:
    block = {
        "rules": json.loads(RULES.model_dump_json()),
        "languages": values["languages"],
        "measure_runtime": values["measure_runtime"],
        "original_max_failed_share": 0.0,
        **dubbing,
    }
    return CompetitionManifest.model_validate(
        {
            "competition_id": "comp-dubbing-ingest",
            "track": "dubbing",
            "start_time": "2026-12-01T01:00:00+00:00",
            "enrollment_deadline": "2026-12-01T02:00:00+00:00",
            "finalization_time": "2026-12-01T03:00:00+00:00",
            "end_time": "2026-12-01T04:00:00+00:00",
            "minimum_alpha_stake": 1.0,
            "scoring_factors": {"quality": 1.0, "cost_efficiency": 0.0, "length_coverage": 0.0},
            "vmaf_threshold": 90.0,
            "sealed_vmaf_variants": [90.0],
            "allowed_gpus": ["L4"],
            "evaluation_item_commitments": values["evaluation_item_commitments"],
            "evaluation_batch_size": {"min": 1, "max": 1},
            "scoring_seed_commitment": "a" * 64,
            "container_size_limit_gb": 25.0,
            "scoring_version": "scorer-under-test",
            "result_rules": {
                "crown_margin": 0.05, "crown_min_score": 0.7, "podium_min_score": 0.3,
                "speed_weight": 0.2, "speed_fast_spf": 1.0, "speed_slow_spf": 30.0,
                "speed_clip_seconds": values["speed_clip_seconds"],
            },
            "sandbox_resources": {"cpu": 16.0, "memory_mb": 65536, "batch_timeout_seconds": 3600},
            "dubbing": block,
        }
    )  # fmt: skip


def test_the_manifest_takes_its_values_from_the_ingested_items(scoring, tmp_path):
    items = [ingest(tmp_path / "a", scoring), ingest(tmp_path / "b", scoring, language="fr")]
    values = manifest_values("comp-dubbing-ingest", items)
    assert values == {
        "languages": ["es", "fr"],
        "evaluation_item_commitments": [
            dubbing_item_commitment(
                competition_id="comp-dubbing-ingest", item_index=index,
                input_sha256=item.files.served_sha256, reference_sha256=item.files.scoring_sha256,
                language=item.language,
            )  # fmt: skip
            for index, item in enumerate(items)
        ],
        "measure_runtime": scoring.runtime_commitment(),
        "speed_clip_seconds": 12.0,
    }
    with pytest.raises(ValueError, match="at least one item"):
        manifest_values("comp-dubbing-ingest", [])
    # and a manifest written with them validates, and has nothing against its items
    manifest = _manifest(values)
    assert manifest.dubbing.languages == ("es", "fr")
    bundles = [(item.files.served_path, item.files.scoring_path) for item in items]
    assert manifest_problems(manifest, bundles) == []


def test_a_written_manifest_is_held_against_its_items_before_it_is_anchored(scoring, tmp_path):
    # the last look: the manifest may carry other rules, another share or another runtime
    # than the items were brought in with, and other bundles than the ones built
    items = [ingest(tmp_path / "a", scoring), ingest(tmp_path / "b", scoring, language="fr")]
    values = manifest_values("comp-dubbing-ingest", items)
    bundles = [(item.files.served_path, item.files.scoring_path) for item in items]

    # rules the actors fail (they measure 0.641), written into the manifest after the ingest
    strict = {**json.loads(RULES.model_dump_json())}
    strict["aspects"] = [strict["aspects"][0],
                         {"name": "voice", "checks": [{"value": "voice.own", "min": 0.7}]},
                         strict["aspects"][2]]  # fmt: skip
    found = manifest_problems(_manifest(values, rules=strict), bundles)
    assert found == [
        f"item {n}: the original itself fails 67% of its lines, over the stated 0%: "
        "line 0 (voice); line 3 (voice)"
        for n in (0, 1)
    ]
    assert manifest_problems(_manifest(values, rules=strict, original_max_failed_share=0.7), bundles) == []
    # rules under which silence scores
    quiet = {**strict, "aspects": [strict["aspects"][2]]}
    assert manifest_problems(_manifest(values, rules=quiet), bundles) == [
        f"item {n}: an entry that says nothing scores 1.000 (it passes lines of: cries)" for n in (0, 1)
    ]
    # another measurement runtime than the items' originals were measured under
    found = manifest_problems(_manifest(values, measure_runtime="e" * 64), bundles)
    assert found == [
        f"item {n}: the original was measured under another runtime than the manifest's" for n in (0, 1)
    ]
    # the items in another order than the manifest commits to
    found = manifest_problems(_manifest(values), bundles[::-1])
    assert "item 0: the script is in 'fr', the manifest says 'es'" in found
    assert "item 0: these bundles are not the ones the manifest commits to" in found
    # one item missing, one twice
    assert manifest_problems(_manifest(values), bundles[:1]) == ["the manifest commits to 2 item(s), 1 given"]
    assert "a bundle appears twice among the items" in manifest_problems(_manifest(values), [bundles[0]] * 2)
    # a bundle that is not the item's (the two sides swapped)
    served, scoring_bundle = bundles[0]
    found = manifest_problems(_manifest(values), [(scoring_bundle, served), bundles[1]])
    assert len(found) == 1 and found[0].startswith("item 0: the scoring bundle")
    # the speed term's unit is not the clips' lengths added up
    found = manifest_problems(_manifest({**values, "speed_clip_seconds": 90.0}), bundles)
    assert found == ["result_rules.speed_clip_seconds is 90.0, the clips add up to 12.0 s"]
    # an aspect that counts no line of any item
    worded = [line for line in LINES if not line.get("nonverbal")]
    plain_rules = DubbingRules(aspects=RULES.aspects[:2], track=RULES.track)
    plain = ingest(tmp_path / "c", scoring, lines=worded, rules=plain_rules)
    only = manifest_values("comp-dubbing-ingest", [plain])
    assert manifest_problems(_manifest(only), [(plain.files.served_path, plain.files.scoring_path)]) == [
        "the aspect 'cries' applies to no line of any item"
    ]


# --- an item's folder, and a folder of built items -------------------------------------


def _folder(tmp_path: Path, name: str = "item", **shape: Any) -> Path:
    """An item's folder as its author lays it out: the script beside the files it names."""
    sources = write_sources(tmp_path, name=name, **shape)
    folder = Path(sources["mix"]).parent
    (folder / "script.json").write_text(json.dumps(sources["script"]))
    return folder


def test_an_items_folder_is_read_as_the_script_lays_it_out(scoring, tmp_path):
    folder = _folder(tmp_path, video=True)
    sources = item_sources(folder)
    assert sources["mix"] == folder / "mix.wav" and sources["dialogue"] == folder / "dialogue.wav"
    assert sources["music_effects"] == folder / "me.wav" and sources["video"] == folder / "video.mp4"
    assert sources["script"]["language"] == "es"
    # what the folder gives is what the ingest takes
    item = _ingest_sources(scoring, sources, tmp_path / "out")
    assert item.aspect_lines == {"words": 3, "voice": 2, "cries": 1}
    # one stem per speaker, no music-and-effects stem, no picture
    apart = item_sources(_folder(tmp_path, "apart", per_speaker=True, music_effects=False))
    assert apart["dialogue"] == {"A": apart["mix"].parent / "A.wav", "B": apart["mix"].parent / "B.wav"}
    assert apart["music_effects"] is None and apart["video"] is None
    # a script that lies elsewhere is read in place of the folder's own (one clip's folder
    # then serves an item per language); the files it names are still the folder's
    french = tmp_path / "scripts" / "script.fr.json"
    french.parent.mkdir()
    french.write_text(json.dumps({**sources["script"], "language": "fr"}))
    other = item_sources(folder, french)
    assert other["script"]["language"] == "fr" and item_sources(folder)["script"]["language"] == "es"
    assert {key: value for key, value in other.items() if key != "script"} == {
        key: value for key, value in sources.items() if key != "script"
    }
    (tmp_path / "scripts" / "linked.json").symlink_to(french)
    with pytest.raises(IngestError, match="linked.json is a symbolic link"):
        item_sources(folder, tmp_path / "scripts" / "linked.json")
    with pytest.raises(IngestError, match="absent.json cannot be read as a script"):
        item_sources(folder, tmp_path / "scripts" / "absent.json")


def test_a_folder_that_is_not_an_item_says_what_it_lacks(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(IngestError, match="cannot be read as a script"):
        item_sources(tmp_path / "empty")
    folder = _folder(tmp_path)
    (folder / "dialogue.wav").unlink()
    (folder / "mix.wav").unlink()
    with pytest.raises(IngestError) as caught:
        item_sources(folder)
    assert sorted(Path(p.split("lacks ")[1]).name for p in caught.value.problems) == ["dialogue.wav", "mix.wav"]
    # the script names its stems as files of the folder, nothing else
    other = _folder(tmp_path, "other")
    script = json.loads((other / "script.json").read_text())
    for bad in ("../elsewhere.wav", "/etc/passwd", "", 7):
        (other / "script.json").write_text(json.dumps({**script, "dialogue": bad}))
        with pytest.raises(IngestError, match="not a file of the folder"):
            item_sources(other)
    (other / "script.json").write_text("[]")
    with pytest.raises(IngestError, match="is not a script"):
        item_sources(other)


def test_built_items_are_listed_in_name_order_and_read_back_without_the_tool(scoring, tmp_path):
    out = tmp_path / "items"
    made = {}
    for name, language in (("item-001", "fr"), ("item-000", "es")):
        sources = item_sources(_folder(tmp_path, name, language=language))
        made[name] = _ingest_sources(scoring, sources, out, name=name)
    pairs = built_items(out)
    assert [name for name, _served, _scoring in pairs] == ["item-000", "item-001"]
    for name, served, scoring_bundle in pairs:
        back = built_item(served, scoring_bundle, rules=RULES)
        # read back from the two files alone: what the ingest returned for the item,
        # but for the time the measuring took (nothing was measured this time)
        assert (back.original_seconds, back.run_seconds, back.handed_back_seconds) == (None, None, None)
        assert back == dataclasses.replace(
            made[name], original_seconds=None, run_seconds=None, handed_back_seconds=None
        )
    # without rules nothing is said about them
    plain = built_item(pairs[0][1], pairs[0][2])
    assert plain.aspect_lines == {} and plain.original_failed_share == 0.0
    assert plain.files == made["item-000"].files and plain.flags == made["item-000"].flags
    assert manifest_values("c", [built_item(s, r) for _n, s, r in pairs]) == manifest_values(
        "c", [made["item-000"], made["item-001"]]
    )
    # a pair that is not an item, half an item, no item
    with pytest.raises(ItemError):
        built_item(pairs[0][2], pairs[0][1])
    pairs[1][2].unlink()
    with pytest.raises(ValueError, match="items with one bundle only .*: item-001"):
        built_items(out)
    with pytest.raises(ValueError, match="no built items"):
        built_items(tmp_path)


# --- the handed-back guard, the time rule, the author's working file, the operator's folder ---


def test_rules_under_which_the_original_handed_back_scores_are_refused(scoring, tmp_path):
    # an entry holds the original dialogue. Under rules without a check on the words it
    # could hand it back: the actors' own voice passes every voice check there is
    voice_only = _rules(AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.6),)))
    error = _refused(scoring, tmp_path, rules=voice_only)
    assert error.problems == (
        "the item's own dialogue handed back as an entry scores 1.000: it passes voice on lines 0, 3",
    )
    # a ceiling on the copy measure is no guard: the stem is tried as if that measure had
    # seen nothing, since a processed copy is not what it recognises
    own_work = AspectRule(name="own_work", checks=(LineCheck(value="copy", max=0.5),))
    error = _refused(scoring, tmp_path, "copy", rules=_rules(voice_only.aspects[0], own_work))
    assert "handed back as an entry scores" in error.problems[-1]
    # with the words in the rules the stem scores nothing, and the item comes in: the
    # stand-in, like the tool, reads the actors' words against the dub's text
    ingest(tmp_path / "ok", scoring, rules=_rules(RULES.aspects[0], voice_only.aspects[0]))


def test_an_aspect_on_the_cries_does_not_stand_in_for_the_words_gate(scoring, tmp_path):
    # a words gate too weak to stop the original (the stand-in reads 0.25 for speech in the
    # other language), a voice aspect, and the cries aspect of the repository's own test
    # rules. The raw stem keeps the actor's cry and so fails the cries aspect, which used
    # to zero its score and let these rules through untried: an entry muting the cry
    # would have handed the original back for a score. The guard leaves the wordless
    # lines out, as for the original itself, and refuses them
    weak = AspectRule(name="words", gate=True, checks=(LineCheck(value="words.sim", min=0.2),))
    voice = AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.6),))
    error = _refused(scoring, tmp_path, rules=_rules(weak, voice, RULES.aspects[2]))
    assert "handed back as an entry scores 1.000" in error.problems[-1]
    # the repository's own test rules (a words check the stem fails) still come in
    ingest(tmp_path / "ok", scoring, rules=RULES)


def test_an_item_whose_original_is_slow_to_measure_here_is_refused(scoring, tmp_path, monkeypatch):
    # a worker holds a run that ran out of time against an entry only when the original
    # fits in half of a run's time. An item is brought in with less than that (0.3 by
    # default), so that validators slower than this machine still have the half
    assert scoring.ingest_original_max_share == 0.3
    strict = dataclasses.replace(scoring, ingest_original_max_share=1e-6)
    # known after the first run: the second (the dialogue handed back) is not run
    second = []
    real = scoring.measure.measure
    monkeypatch.setattr(scoring.measure, "measure", lambda **kw: second.append(kw) or real(**kw))
    error = _refused(strict, tmp_path)
    assert second == []
    assert len(error.problems) == 1
    assert "the item's own original took 0 s to measure here, over 0% of the 810 s one run is given" in error.problems[0]
    assert "for 4 lines and 6 s" in error.problems[0]
    # what the rules say of the original comes with it, so one ingest reports all it can
    strict_voice = _rules(RULES.aspects[0], AspectRule(name="voice", checks=(LineCheck(value="voice.own", min=0.7),)))
    error = _refused(strict, tmp_path, name="both", rules=strict_voice)
    assert second == []
    assert error.problems[0].startswith("the item's own original took")
    assert error.problems[1].startswith("the original itself fails")


def test_an_item_with_no_line_that_can_count_is_refused_before_the_tool_runs(scoring, tmp_path, monkeypatch):
    # every worded line said the same in both languages is left out of every aspect: with
    # no aspect for the cry, nothing is left to score, and the script alone says so
    runs = []
    monkeypatch.setattr(scoring.measure, "measure_original", lambda **kw: runs.append(kw))
    monkeypatch.setattr(scoring.measure, "measure", lambda **kw: runs.append(kw))
    same = [dict(line, text=line["source"]) if not line.get("nonverbal") else dict(line) for line in LINES]
    worded = _rules(RULES.aspects[0], RULES.aspects[1])
    error = _refused(scoring, tmp_path, rules=worded, lines=same)
    assert runs == []
    assert any(problem.startswith("no line of the script can be counted under the rules") for problem in error.problems)
    # one line said differently is enough to go on to the tool
    monkeypatch.undo()
    one = [dict(line) for line in same]
    one[0] = dict(LINES[0])
    item = ingest(tmp_path / "one", scoring, rules=worded, lines=one)
    assert item.aspect_lines["words"] == 1
    assert item.handed_back_seconds is not None and item.handed_back_seconds >= 0


def test_the_working_keys_of_a_script_are_dropped_and_said(scoring, tmp_path):
    sources = write_sources(tmp_path)
    working = {
        **sources["script"],
        "draft": True,
        "mix": "mix.wav",
        "entries": {"somebody": "voice.wav"},
        "lines": [{**line, "draft": "an earlier wording"} for line in sources["script"]["lines"]],
    }
    item = _ingest_sources(scoring, {**sources, "script": working}, tmp_path / "out")
    assert item.dropped_keys == ("draft", "mix", "entries", "lines[].draft")
    # nothing of them is in a bundle: the script there is the one a clean file gives
    clean = _ingest_sources(scoring, write_sources(tmp_path / "clean"), tmp_path / "clean-out")
    assert clean.dropped_keys == ()
    assert item.files.files["script.json"] == clean.files.files["script.json"]
    # any other key the schema does not know is still refused, by name
    with pytest.raises(IngestError, match="notes"):
        _ingest_sources(scoring, {**sources, "script": {**sources["script"], "notes": "x"}}, tmp_path / "o2")


def test_a_link_in_an_items_folder_is_refused(scoring, tmp_path):
    # what goes into a served bundle is published when the competition completes: a
    # link named video.mp4 would put some other file of this machine into it
    secret = tmp_path / "secret.key"
    secret.write_bytes(b"not for publication")
    for name in ("video.mp4", "me.wav", "mix.wav", "dialogue.wav", "script.json"):
        folder = _folder(tmp_path, f"link-{name.split('.')[0]}", video=True)
        target = folder / name
        kept = target.read_bytes()
        target.unlink()
        (folder / f"real-{name}").write_bytes(kept)
        target.symlink_to(secret if name == "video.mp4" else folder / f"real-{name}")
        with pytest.raises(IngestError, match="is a symbolic link: an item's files are plain files"):
            item_sources(folder)


@pytest.mark.parametrize("name", ["../escape", "a/b", "", ".hidden", "x" * 80, "item name"])
def test_an_items_name_is_a_plain_name(scoring, tmp_path, name):
    with pytest.raises(IngestError, match="is not an item's name"):
        _ingest_sources(scoring, {**write_sources(tmp_path), "name": name}, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "escape.served.tar").exists()


def test_nothing_is_built_over_what_is_there(scoring, tmp_path):
    sources = write_sources(tmp_path)
    _ingest_sources(scoring, sources, tmp_path / "out")
    with pytest.raises(IngestError, match="exists: an item is built once"):
        _ingest_sources(scoring, sources, tmp_path / "out")
    # nor through a link somebody left where a bundle would go
    out = tmp_path / "linked"
    out.mkdir()
    elsewhere = tmp_path / "elsewhere.bin"
    elsewhere.write_bytes(b"keep me")
    (out / "item.served.tar").symlink_to(elsewhere)
    with pytest.raises(IngestError, match="exists: an item is built once"):
        _ingest_sources(scoring, sources, out)
    assert elsewhere.read_bytes() == b"keep me"


def test_a_measurement_with_a_value_that_is_not_a_number_is_refused_cleanly(scoring, tmp_path, monkeypatch):
    real = scoring.measure.measure_original

    def with_nan(**kwargs: Any):
        out = real(**kwargs)
        out["original"]["lines"][0]["quality"] = float("nan")
        return out

    monkeypatch.setattr(scoring.measure, "measure_original", with_nan)
    error = _refused(scoring, tmp_path)
    assert error.problems == (
        "the item's own original could not be measured: the measurement holds a value that is not a "
        "finite number",
    )


def test_a_stem_in_a_form_the_track_does_not_read_is_refused(scoring, tmp_path):
    import struct

    sources = write_sources(tmp_path)
    data = np.zeros(48000, dtype="<i4").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, 48000, 48000 * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data))
    Path(sources["music_effects"]).write_bytes(b"RIFF" + struct.pack("<I", len(body) + len(data)) + body + data)
    with pytest.raises(IngestError, match="me.wav holds 32-bit integer samples: a stem is 16-bit or 24-bit PCM"):
        _ingest_sources(scoring, sources, tmp_path / "out")
    # a stem at another rate is brought in (the tool reads it as it is) and flagged: the
    # mix resamples it. The stand-in decoder reads 48 kHz only, so this is the real one's test
    assert not (tmp_path / "out").exists()
