"""A dubbing item on disk: the script schema and the two canonical bundles."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest

from tests.scoring.dubbing_items import (
    CLIP_SECONDS,
    LINES,
    make_item,
    placeholder_handed_back,
    placeholder_original,
    tone,
    write_sources,
)
from vidaio.scoring.dubbing_audio import write_float_wav
from vidaio.scoring.dubbing_item import (
    MIN_LINE_GAP_SECONDS,
    ORIGINAL_SCHEMA,
    WHISPER_LANGUAGES,
    BundleError,
    DubbingScript,
    ItemError,
    ScriptError,
    build_item_bundles,
    bundle_members,
    check_item,
    check_served_bundle,
    clip_seconds,
    dialogue_name,
    extract_members,
    load_original,
    load_script,
    member_digests,
    member_wav_info,
    original_measurement_bytes,
    read_member,
    read_script,
    scoring_bundle_problems,
    script_from_source,
    script_review,
    served_bundle_problems,
    shared_member_problems,
    write_bundle,
)

SCRIPT = {"language": "es", "source_language": "en", "lines": LINES, "dialogue": "dialogue.wav"}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- the script ----------------------------------------------------------------------


def test_a_script_parses_and_has_one_canonical_spelling():
    script = DubbingScript.model_validate(SCRIPT)
    assert script.language == "es" and not script.per_speaker
    assert script.dialogue_members == ("dialogue.wav",)
    assert [line.nonverbal for line in script.lines] == [False, False, True, False]
    data = script.canonical_bytes()
    assert load_script(data) == script
    # the same script spelled otherwise is refused: the entry and the scorer read bytes
    with pytest.raises(ScriptError, match="canonical"):
        load_script(json.dumps(json.loads(data), indent=1).encode())
    # the measurement tool reads these keys, with these names
    assert set(json.loads(data)) == {"language", "source_language", "lines", "dialogue"}
    assert set(json.loads(data)["lines"][0]) == {"speaker", "start", "end", "text", "source", "nonverbal"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"language": "Spanish"}, "Whisper"),
        ({"language": "pt-BR"}, "no region"),  # the tool names languages by plain code
        ({"language": "xx"}, "Whisper"),
        ({"source_language": "en-GB"}, "Whisper"),
        ({"lines": []}, "lines"),
        ({"lines": [{"speaker": "A", "start": 1.0, "end": 1.0, "text": "x"}]}, "ends after it starts"),
        ({"lines": [{"speaker": "A", "start": 0.0, "end": 1.0}]}, "nonverbal"),
        ({"lines": [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "  "}]}, "nonverbal"),
        (
            {"lines": [{"speaker": "A", "start": 2.0, "end": 3.0, "text": "x"},
                       {"speaker": "A", "start": 1.0, "end": 1.5, "text": "y"}]},
            "order they start",
        ),
        ({"lines": [{"speaker": "A/../x", "start": 0.0, "end": 1.0, "text": "x"}]}, "speaker"),
        ({"dialogue": "../dialogue.wav"}, "dialogue.wav"),
        ({"dialogue": {"A": "dialogue.A.wav"}}, "exactly the speakers"),
        ({"dialogue": {"A": "a.wav", "B": "dialogue.B.wav"}}, "dialogue.A.wav"),
        ({"entries": {"mine": "voice.wav"}}, "entries"),
        ({"lines": [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "x", "mood": "sad"}]}, "mood"),
    ],
)  # fmt: skip
def test_a_script_that_cannot_be_used_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        DubbingScript.model_validate({**SCRIPT, **change})


def test_one_stem_per_speaker_is_named_by_speaker():
    script = DubbingScript.model_validate(
        {**SCRIPT, "dialogue": {"B": "dialogue.B.wav", "A": "dialogue.A.wav"}}
    )
    assert script.per_speaker and script.dialogue_members == ("dialogue.A.wav", "dialogue.B.wav")
    assert dialogue_name("A") == "dialogue.A.wav"
    with pytest.raises(ScriptError):
        dialogue_name("a b")


def test_a_script_from_its_author_is_brought_to_the_bundle_form():
    raw = {
        "id": "tos",
        "language": "es",
        "lines": LINES,
        "dialogue": {"A": "stems/alice.wav", "B": "stems/bob.wav"},
        "entries": {"somebody": "dub.wav"},  # the tool's own key: voice tracks to measure
    }
    script = script_from_source(raw)
    assert script.source_language == "en"  # the tool's default, now stated
    assert script.dialogue == {"A": "dialogue.A.wav", "B": "dialogue.B.wav"}
    assert b"entries" not in script.canonical_bytes() and b"alice" not in script.canonical_bytes()
    with pytest.raises(ScriptError, match="notes"):
        script_from_source({**raw, "notes": "an unknown key is refused, not dropped"})


# --- the bundle ----------------------------------------------------------------------


def _files(tmp_path: Path) -> dict[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "s.json").write_bytes(DubbingScript.model_validate(SCRIPT).canonical_bytes())
    write_float_wav(tmp_path / "d.wav", tone(1.0, rate=44100), 44100)
    write_float_wav(tmp_path / "m.wav", tone(1.0, rate=44100, hz=110), 44100)
    return {"script.json": tmp_path / "s.json", "dialogue.wav": tmp_path / "d.wav", "mix.wav": tmp_path / "m.wav"}


def test_a_set_of_files_has_exactly_one_bundle(tmp_path):
    files = _files(tmp_path / "a")
    first = write_bundle(tmp_path / "one.tar", files)
    # other paths, other order, later: the same bytes
    copies = _files(tmp_path / "b")
    second = write_bundle(tmp_path / "two.tar", dict(reversed(list(copies.items()))))
    assert first == second == (_sha(tmp_path / "one.tar"), (tmp_path / "one.tar").stat().st_size)
    assert (tmp_path / "one.tar").read_bytes() == (tmp_path / "two.tar").read_bytes()
    members = bundle_members(tmp_path / "one.tar")
    assert list(members) == ["dialogue.wav", "mix.wav", "script.json"]
    assert member_digests(tmp_path / "one.tar") == {name: _sha(path) for name, path in sorted(files.items())}
    # one changed byte in one file is another bundle
    data = bytearray(files["mix.wav"].read_bytes())
    data[-1] ^= 1
    files["mix.wav"].write_bytes(bytes(data))
    assert write_bundle(tmp_path / "three.tar", files)[0] != first[0]


def test_an_entry_opens_the_bundle_with_tar(tmp_path):
    files = _files(tmp_path / "a")
    write_bundle(tmp_path / "item.tar", files)
    with tarfile.open(tmp_path / "item.tar") as archive:
        assert archive.getnames() == ["dialogue.wav", "mix.wav", "script.json"]
        assert all(member.isreg() and member.mtime == 0 for member in archive.getmembers())
        assert archive.extractfile("script.json").read() == files["script.json"].read_bytes()
    if shutil.which("tar"):
        out = tmp_path / "out"
        out.mkdir()
        subprocess.run(["tar", "-xf", str(tmp_path / "item.tar"), "-C", str(out)], check=True, timeout=30)
        assert sorted(p.name for p in out.iterdir()) == ["dialogue.wav", "mix.wav", "script.json"]
        assert _sha(out / "mix.wav") == _sha(files["mix.wav"])


def test_members_are_written_out_as_plain_files_once(tmp_path):
    files = _files(tmp_path / "a")
    write_bundle(tmp_path / "item.tar", files)
    got = extract_members(tmp_path / "item.tar", tmp_path / "x", ["script.json", "dialogue.wav"])
    assert sorted(got) == ["dialogue.wav", "script.json"]
    assert sorted(p.name for p in (tmp_path / "x").iterdir()) == ["dialogue.wav", "script.json"]
    assert _sha(got["dialogue.wav"]) == _sha(files["dialogue.wav"])
    with pytest.raises(FileExistsError):
        extract_members(tmp_path / "item.tar", tmp_path / "x", ["script.json"])
    with pytest.raises(BundleError, match="no member"):
        extract_members(tmp_path / "item.tar", tmp_path / "y", ["me.wav"])
    assert read_script(tmp_path / "item.tar") == DubbingScript.model_validate(SCRIPT)


def _tar_with(path: Path, entries: list[tarfile.TarInfo | tuple[str, bytes]]) -> Path:
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as archive:
        for entry in entries:
            if isinstance(entry, tarfile.TarInfo):
                archive.addfile(entry)
            else:
                import io

                info = tarfile.TarInfo(entry[0])
                info.size = len(entry[1])
                archive.addfile(info, io.BytesIO(entry[1]))
    return path


def test_only_the_canonical_form_is_a_bundle(tmp_path):
    files = _files(tmp_path / "a")
    write_bundle(tmp_path / "good.tar", files)
    good = (tmp_path / "good.tar").read_bytes()

    def refused(data: bytes, message: str) -> None:
        (tmp_path / "bad.tar").write_bytes(data)
        with pytest.raises(BundleError, match=message):
            bundle_members(tmp_path / "bad.tar")

    # another time stamp in a header: the same files, another spelling
    stamped = bytearray(good)
    stamped[136:147] = b"00000000001"
    refused(bytes(stamped), "canonical header")
    # bytes after the end, a cut file, bytes in the padding
    refused(good + b"\x00" * 10240, "does not end where")
    refused(good[:-512], "does not end where")
    refused(good[:700], "past the end")
    padded = bytearray(good)
    first = bundle_members(tmp_path / "good.tar")["dialogue.wav"]
    if first.size % 512:
        padded[first.offset + first.size] = 1
        refused(bytes(padded), "padded with zeros")
    refused(b"\x00" * 10240, "no member")

    # names that are not a member's: a folder, a way out, anything else
    for name in ("../script.json", "sub/mix.wav", "notes.txt", "dialogue..wav", "dialogue.a b.wav"):
        _tar_with(tmp_path / "bad.tar", [(name, b"x")])
        with pytest.raises(BundleError, match="not a member name"):
            bundle_members(tmp_path / "bad.tar")
    # a link is not a file (its header is not the canonical one)
    link = tarfile.TarInfo("mix.wav")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    _tar_with(tmp_path / "bad.tar", [link])
    with pytest.raises(BundleError):
        bundle_members(tmp_path / "bad.tar")
    # members out of order, and a member twice
    _tar_with(tmp_path / "bad.tar", [("mix.wav", b"x"), ("dialogue.wav", b"y")])
    with pytest.raises(BundleError):
        bundle_members(tmp_path / "bad.tar")
    with pytest.raises(BundleError, match="not a member name"):
        write_bundle(tmp_path / "w.tar", {"voice.wav": files["mix.wav"]})
    (tmp_path / "empty").write_bytes(b"")
    with pytest.raises(BundleError, match="empty"):
        write_bundle(tmp_path / "w.tar", {"mix.wav": tmp_path / "empty"})


# --- the two bundles of an item -------------------------------------------------------


def test_the_two_bundles_hold_what_each_side_needs(tmp_path):
    item = make_item(tmp_path, video=True)
    served = bundle_members(item.served_path)
    scoring = bundle_members(item.scoring_path)
    assert sorted(served) == ["dialogue.wav", "mix.wav", "script.json", "video.mp4"]
    assert sorted(scoring) == ["dialogue.wav", "handed_back.json", "me.wav", "original.json", "script.json"]
    script = read_script(item.scoring_path)
    assert served_bundle_problems(served, script) == []
    assert scoring_bundle_problems(scoring, script) == []
    assert shared_member_problems(item.served_path, item.scoring_path) == []
    assert item.served_sha256 == _sha(item.served_path) != item.scoring_sha256 == _sha(item.scoring_path)
    assert item.language == "es" and item.seconds == CLIP_SECONDS
    assert sorted(item.files) == [
        "dialogue.wav", "handed_back.json", "me.wav", "mix.wav", "original.json", "script.json", "video.mp4"
    ]  # fmt: skip
    assert item.files["dialogue.wav"] == member_digests(item.served_path)["dialogue.wav"]
    # the music-and-effects stem is the validator's: an entry is not given it
    assert served_bundle_problems([*served, "me.wav"], script) == ["me.wav does not belong here"]
    assert scoring_bundle_problems([*scoring, "mix.wav"], script) == ["mix.wav does not belong here"]
    assert served_bundle_problems(["script.json", "dialogue.wav"], script) == ["no mix.wav"]
    # the measurement of the original is the validator's too, and has to be there
    assert served_bundle_problems([*served, "original.json"], script) == [
        "original.json does not belong here"
    ]
    assert scoring_bundle_problems(["script.json", "dialogue.wav"], script) == [
        "no handed_back.json", "no original.json"
    ]  # fmt: skip


@pytest.mark.parametrize(
    "shape",
    [
        dict(per_speaker=True),
        dict(stereo_dialogue=True),
        dict(music_effects=False),
        dict(per_speaker=True, music_effects=False, video=False),  # an audio drama
    ],
)
def test_items_differ_and_all_of_them_bundle(tmp_path, shape):
    item = make_item(tmp_path, **shape)
    script = read_script(item.served_path)
    assert served_bundle_problems(bundle_members(item.served_path), script) == []
    assert scoring_bundle_problems(bundle_members(item.scoring_path), script) == []
    assert shared_member_problems(item.served_path, item.scoring_path) == []
    assert script.per_speaker == bool(shape.get("per_speaker"))
    assert ("me.wav" in bundle_members(item.scoring_path)) == shape.get("music_effects", True)
    assert item.seconds == CLIP_SECONDS
    # building it again gives the same two bundles
    again = make_item(tmp_path / "again", **shape)
    assert (again.served_sha256, again.scoring_sha256) == (item.served_sha256, item.scoring_sha256)


def test_two_bundles_that_disagree_on_the_script_or_the_dialogue_are_caught(tmp_path):
    item = make_item(tmp_path)
    other = make_item(tmp_path / "other", language="fr")
    assert shared_member_problems(other.served_path, item.scoring_path) == [
        "script.json differs between the two bundles"
    ]
    files = extract_members(item.served_path, tmp_path / "x")
    write_float_wav(tmp_path / "d2.wav", tone(CLIP_SECONDS, rate=44100, hz=300.0), 44100)
    write_bundle(tmp_path / "swapped.tar", {**files, "dialogue.wav": tmp_path / "d2.wav"})
    assert shared_member_problems(tmp_path / "swapped.tar", item.scoring_path) == [
        "dialogue.wav differs between the two bundles"
    ]


def test_an_item_that_cannot_be_measured_is_not_built(tmp_path):
    write_float_wav(tmp_path / "d.wav", tone(2.0, rate=44100), 44100)
    write_float_wav(tmp_path / "m.wav", tone(2.0, rate=44100), 44100)
    original = placeholder_original(SCRIPT)
    common = dict(mix=tmp_path / "m.wav", out_dir=tmp_path / "out", original=original,
                  handed_back=placeholder_handed_back(SCRIPT))  # fmt: skip
    with pytest.raises(ScriptError, match="after the clip"):
        build_item_bundles(script=SCRIPT, dialogue=tmp_path / "d.wav", **common)  # lines run to 5.6 s
    assert list((tmp_path / "out").iterdir()) == []  # nothing is left behind
    short = {**SCRIPT, "lines": [LINES[0]]}
    common["original"] = placeholder_original(short)
    common["handed_back"] = placeholder_handed_back(short)
    with pytest.raises(ScriptError, match="do not match"):
        build_item_bundles(script=short, dialogue={"A": tmp_path / "d.wav"}, **common)
    (tmp_path / "notwav.wav").write_bytes(b"ID3 this is not a wav")
    with pytest.raises(ScriptError, match="RIFF"):
        build_item_bundles(script=short, dialogue=tmp_path / "notwav.wav", **common)
    with pytest.raises(ScriptError, match="mix.wav"):
        build_item_bundles(script=short, dialogue=tmp_path / "d.wav", mix=tmp_path / "notwav.wav",
                           out_dir=tmp_path / "out", original=common["original"],
                           handed_back=common["handed_back"])  # fmt: skip
    # speakers' stems at two sample rates: the tool refuses them, so does the builder
    write_float_wav(tmp_path / "b.wav", tone(2.0, rate=48000), 48000)
    two = {**SCRIPT, "lines": [LINES[0], {**LINES[1], "start": 1.0, "end": 1.5}],
           "dialogue": {"A": "a", "B": "b"}}  # fmt: skip
    with pytest.raises(ScriptError, match="different sample rates"):
        build_item_bundles(script=two, dialogue={"A": tmp_path / "d.wav", "B": tmp_path / "b.wav"},
                           mix=tmp_path / "m.wav", out_dir=tmp_path / "out",
                           original=placeholder_original(two),
                           handed_back=placeholder_handed_back(two))  # fmt: skip
    # a measurement of another script's original
    with pytest.raises(ScriptError, match="the measurement of the original has 4 lines"):
        build_item_bundles(script=short, dialogue=tmp_path / "d.wav", mix=tmp_path / "m.wav",
                           out_dir=tmp_path / "out", original=original,
                           handed_back=common["handed_back"])  # fmt: skip


def test_the_clip_is_as_long_as_its_longest_stem(tmp_path):
    write_float_wav(tmp_path / "a.wav", np.zeros(44100, dtype=np.float32) + 0.1, 44100)
    write_float_wav(tmp_path / "b.wav", np.zeros(66150, dtype=np.float32) + 0.1, 44100)
    assert clip_seconds({"dialogue.A.wav": tmp_path / "a.wav", "dialogue.B.wav": tmp_path / "b.wav"}) == 1.5
    with pytest.raises(ScriptError):
        clip_seconds({})


@pytest.mark.parametrize("per_speaker", [False, True])
def test_the_measurement_tool_reads_a_bundles_script_as_it_is(tmp_path, per_speaker):
    # The scorer hands the tool the scoring bundle's script.json next to the stems. The
    # tool's own reader (vendored, unchanged) has to accept it and find the stems by the
    # names the script gives them. Only its script reader runs here: no model, no sound.
    from vidaio.scoring.dubbing_measure.clip import load_script as tool_load_script
    from vidaio.scoring.dubbing_measure.clip import problems as tool_problems

    item = make_item(tmp_path, per_speaker=per_speaker)
    files = extract_members(item.scoring_path, tmp_path / "item")
    assert tool_problems(json.loads(files["script.json"].read_text())) == []
    script = tool_load_script(files["script.json"])
    assert script["language"] == "es" and script["source_language"] == "en"
    assert script["entries"] == {}  # the tool measures only what the worker names
    stems = script["dialogue"]
    if per_speaker:
        assert sorted(stems) == ["A", "B"]
        assert all(Path(path).is_file() and Path(path).parent == tmp_path / "item" for path in stems.values())
    else:
        assert Path(stems).is_file() and Path(stems).name == "dialogue.wav"
    assert [line["nonverbal"] for line in script["lines"]] == [False, False, True, False]
    assert [(line["start"], line["end"]) for line in script["lines"]] == [
        (line["start"], line["end"]) for line in LINES
    ]


# --- the measurement of the original, sealed with the item ------------------------------


def test_the_measurement_of_the_original_has_one_canonical_form():
    data = placeholder_original(SCRIPT, runtime="a" * 64)
    doc = load_original(data)
    assert doc["schema"] == ORIGINAL_SCHEMA and doc["measure_runtime"] == "a" * 64
    assert set(doc) == {"schema", "measure_runtime", "tool_version", "clip", "lines", "original"}
    assert len(doc["lines"]) == len(doc["original"]["lines"]) == len(LINES)
    # what the tool says about the run itself (the machine, the time) is not kept: the
    # same measurement gives the same bytes
    measures = {**{k: doc[k] for k in ("clip", "lines", "original")},
                "tool": {"version": "placeholder", "seconds": {"all": 12.3}, "cpu": {"model": "x"}}}  # fmt: skip
    assert original_measurement_bytes(measures, measure_runtime="a" * 64) == data
    for bad in (
        json.dumps(json.loads(data), indent=1).encode(),  # another spelling
        data.replace(ORIGINAL_SCHEMA.encode(), b"something-else/1"),
        b"not json",
        json.dumps({**json.loads(data), "lines": []}, sort_keys=True, separators=(",", ":")).encode() + b"\n",
    ):
        with pytest.raises(ScriptError):
            load_original(bad)
    with pytest.raises(ScriptError, match="measure_runtime"):
        original_measurement_bytes(measures, measure_runtime="not a digest")
    with pytest.raises(ScriptError, match="no original block"):
        original_measurement_bytes({k: v for k, v in measures.items() if k != "original"},
                                   measure_runtime="a" * 64)  # fmt: skip


def test_the_scoring_bundle_seals_the_measurement_of_the_original(tmp_path):
    item = make_item(tmp_path)
    sealed = read_member(item.scoring_path, "original.json", max_bytes=1 << 20)
    assert sealed == placeholder_original(SCRIPT)
    # another measurement is another scoring bundle, so another item commitment
    sources = write_sources(tmp_path / "other")
    other = build_item_bundles(**sources, original=placeholder_original(SCRIPT, runtime="b" * 64),
                               handed_back=placeholder_handed_back(SCRIPT),
                               out_dir=tmp_path / "other-bundles")  # fmt: skip
    assert other.served_sha256 == item.served_sha256
    assert other.scoring_sha256 != item.scoring_sha256


# --- the checks an item has to pass -----------------------------------------------------


def test_a_built_item_passes_the_one_set_of_checks(tmp_path):
    item = make_item(tmp_path, video=True)
    checked = check_item(item.served_path, item.scoring_path)
    assert checked.script == read_script(item.scoring_path) and checked.seconds == CLIP_SECONDS
    assert checked.has_music_effects and checked.has_picture
    assert checked.original["schema"] == ORIGINAL_SCHEMA
    info = member_wav_info(item.scoring_path, "me.wav")
    assert (info.rate, info.channels, info.seconds) == (48000, 1, CLIP_SECONDS)
    plain = check_item(*(lambda i: (i.served_path, i.scoring_path))(make_item(tmp_path / "p", music_effects=False)))
    assert not plain.has_music_effects and not plain.has_picture


def _rebuilt(tmp_path: Path, bundle: Path, name: str, **replace: Path) -> Path:
    """The bundle with some members replaced (or, with ``None``, removed)."""
    files = extract_members(bundle, tmp_path / f"{name}-x")
    members = {**files, **{k: v for k, v in replace.items() if v is not None}}
    for k, v in replace.items():
        if v is None:
            members.pop(k)
    write_bundle(tmp_path / f"{name}.tar", {k.replace("__", "."): v for k, v in members.items()})
    return tmp_path / f"{name}.tar"


def test_what_is_wrong_with_an_item_says_which_bundle(tmp_path):
    item = make_item(tmp_path)

    def refused(served: Path, scoring: Path) -> ItemError:
        with pytest.raises(ItemError) as caught:
            check_item(served, scoring)
        return caught.value

    # a 5.1 music-and-effects stem: the mix is made for one or two channels
    write_float_wav(tmp_path / "wide.wav", np.zeros((48000, 6), dtype=np.float32) + 0.1)
    scoring = _rebuilt(tmp_path, item.scoring_path, "wide", **{"me.wav": tmp_path / "wide.wav"})
    error = refused(item.served_path, scoring)
    assert error.side == "scoring" and "me.wav has 6 channels: a stem has one or two" in str(error)
    # a stem without sound, and one that is not a WAV
    write_float_wav(tmp_path / "none.wav", np.zeros(0, dtype=np.float32))
    scoring = _rebuilt(tmp_path, item.scoring_path, "none", **{"me.wav": tmp_path / "none.wav"})
    assert "me.wav holds no sound" in str(refused(item.served_path, scoring))
    (tmp_path / "junk.wav").write_bytes(b"ID3 not a wav at all")
    scoring = _rebuilt(tmp_path, item.scoring_path, "junk", **{"me.wav": tmp_path / "junk.wav"})
    assert "not a RIFF/WAVE file" in str(refused(item.served_path, scoring))
    # no measurement of the original, or one of another script
    scoring = _rebuilt(tmp_path, item.scoring_path, "bare", **{"original.json": None})
    assert "no original.json" in str(refused(item.served_path, scoring))
    (tmp_path / "french.json").write_bytes(placeholder_original({**SCRIPT, "language": "fr"}))
    scoring = _rebuilt(tmp_path, item.scoring_path, "fr", **{"original.json": tmp_path / "french.json"})
    assert "the original was measured for the languages" in str(refused(item.served_path, scoring))
    (tmp_path / "short.json").write_bytes(placeholder_original({**SCRIPT, "lines": LINES[:2]}))
    scoring = _rebuilt(tmp_path, item.scoring_path, "short", **{"original.json": tmp_path / "short.json"})
    assert "has 2 lines, the script 4" in str(refused(item.served_path, scoring))
    # the served side: another script, a mix that is not a stem, a file of the other side
    other = make_item(tmp_path / "other", language="fr")
    error = refused(other.served_path, item.scoring_path)
    assert error.side == "served" and "script.json differs" in str(error)
    served = _rebuilt(tmp_path, item.served_path, "widemix", **{"mix.wav": tmp_path / "wide.wav"})
    error = refused(served, item.scoring_path)
    assert error.side == "served" and "mix.wav has 6 channels" in str(error)
    (tmp_path / "not.tar").write_bytes(b"x" * 2048)
    assert refused(tmp_path / "not.tar", item.scoring_path).side == "served"
    assert refused(item.served_path, tmp_path / "not.tar").side == "scoring"


def test_a_served_bundle_is_checked_on_its_own_when_it_has_no_scoring_bundle(tmp_path):
    # a practice item is a served bundle alone: built without the measurement tool
    item = make_item(tmp_path, video=True)
    script, seconds = check_served_bundle(item.served_path)
    assert script == read_script(item.served_path) and seconds == CLIP_SECONDS
    assert check_served_bundle(make_item(tmp_path / "apart", per_speaker=True).served_path)[1] == CLIP_SECONDS

    def refused(served: Path) -> str:
        with pytest.raises(ItemError) as caught:
            check_served_bundle(served)
        assert caught.value.side == "served"
        return str(caught.value)

    # the other side's bundle, a file that is no bundle
    assert "original.json does not belong here" in refused(item.scoring_path)
    (tmp_path / "not.tar").write_bytes(b"x" * 2048)
    assert refused(tmp_path / "not.tar").startswith("the served bundle: ")
    # a stem the worker would not read, a mix without sound, no dialogue at all
    write_float_wav(tmp_path / "wide.wav", np.zeros((48000, 6), dtype=np.float32) + 0.1)
    served = _rebuilt(tmp_path, item.served_path, "widestem", **{"dialogue.wav": tmp_path / "wide.wav"})
    assert "dialogue.wav has 6 channels: a stem has one or two" in refused(served)
    write_float_wav(tmp_path / "none.wav", np.zeros(0, dtype=np.float32))
    served = _rebuilt(tmp_path, item.served_path, "nomix", **{"mix.wav": tmp_path / "none.wav"})
    assert "mix.wav holds no sound" in refused(served)
    served = _rebuilt(tmp_path, item.served_path, "nostem", **{"dialogue.wav": None})
    assert "no dialogue.wav" in refused(served)
    # a line that ends after the clip does
    write_float_wav(tmp_path / "short.wav", tone(3.0, rate=48000))
    served = _rebuilt(tmp_path, item.served_path, "short", **{"dialogue.wav": tmp_path / "short.wav"})
    assert "line 2 ends at 3.7 s, after the clip's 3.000 s" in refused(served)


# --- what a person should look at -------------------------------------------------------


def _script(lines: list[dict]) -> DubbingScript:
    return DubbingScript.model_validate({**SCRIPT, "lines": lines})


def test_a_sound_script_has_no_problem_and_flags_what_is_worth_a_look():
    assert script_review(_script(LINES), keep_original_nonverbal=True) == ([], [])
    # a line said the same in both languages is flagged, so the operator knows it counts
    # for nothing: the score leaves it out of every aspect, by the same rule
    same = [*LINES[:1], {**LINES[1], "text": "No.", "source": "no"}, *LINES[2:]]
    problems, flags = script_review(_script(same), keep_original_nonverbal=True)
    assert problems == [] and flags == [
        "line 1 is said the same in the dub as in the original ('No.'): it is left out of "
        "every aspect, for every entry"
    ]


def test_a_script_is_reviewed_beyond_its_form():
    A = {"speaker": "A", "text": "uno", "source": "one"}
    B = {"speaker": "B", "text": "dos", "source": "two"}
    # a worded line without the original's words: nothing to read the original against
    problems, _ = script_review(_script([{**A, "start": 0.0, "end": 1.0, "source": None}]),
                                keep_original_nonverbal=True)  # fmt: skip
    assert problems == ['line 0 has no "source": the original\'s own words are what it is read against']
    # a wordless line over a worded one: the mix would lose the words while the actors'
    # wordless sounds are kept, so it is a problem then and a flag otherwise
    overlap = [{**A, "start": 0.0, "end": 2.0}, {"speaker": "B", "start": 1.0, "end": 1.5, "nonverbal": True}]
    problems, flags = script_review(_script(overlap), keep_original_nonverbal=True)
    assert problems == ["wordless line 1 overlaps worded line 0: the mix keeps the original over "
                        "the whole wordless line"]  # fmt: skip
    problems, flags = script_review(_script(overlap), keep_original_nonverbal=False)
    assert problems == [] and any("wordless line 1 overlaps worded line 0" in f for f in flags)
    assert any("1 wordless line(s) and the competition does not keep" in f for f in flags)
    # two worded lines at once, and two closer than the tool's window allows
    problems, flags = script_review(
        _script([{**A, "start": 0.0, "end": 2.0}, {**B, "start": 1.5, "end": 2.5}]),
        keep_original_nonverbal=True,
    )
    assert problems == [] and flags == ["lines 0 and 1 overlap in time"]
    close = [{**A, "start": 0.0, "end": 1.0}, {**B, "start": 1.0 + MIN_LINE_GAP_SECONDS - 0.1, "end": 2.5}]
    problems, flags = script_review(_script(close), keep_original_nonverbal=True)
    assert problems == [] and len(flags) == 1 and "line 1 starts 0.20 s after line 0 ends" in flags[0]
    apart = [{**A, "start": 0.0, "end": 1.0}, {**B, "start": 1.0 + MIN_LINE_GAP_SECONDS, "end": 2.5}]
    assert script_review(_script(apart), keep_original_nonverbal=True) == ([], [])
    # the same words in both languages, whatever the case and the punctuation
    same = [{"speaker": "A", "start": 0.0, "end": 1.0, "text": "¡OK, Celia!", "source": "ok celia"}]
    _, flags = script_review(_script(same), keep_original_nonverbal=True)
    assert len(flags) == 1 and "said the same" in flags[0]


def test_the_language_list_is_whisper_large_v3s():
    assert len(WHISPER_LANGUAGES) == 100
    assert {"en", "es", "fr", "de", "pt", "ja", "zh", "yue", "haw", "jw"} <= WHISPER_LANGUAGES
    assert not {"pt-BR", "xx", "en-GB", "cmn", ""} & WHISPER_LANGUAGES


def test_the_language_list_is_the_one_the_models_library_knows():
    # where the model's library is installed (the measurement environment, not the
    # worker's), the list is compared with what the library itself knows
    tokenizer = pytest.importorskip("faster_whisper.tokenizer")
    assert set(tokenizer._LANGUAGE_CODES) == WHISPER_LANGUAGES
